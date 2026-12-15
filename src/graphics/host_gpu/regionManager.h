#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

struct HotWatchConfig {
	uint32_t rest_ms         = 0;
	uint32_t fault_window_ms = 25;
	uint32_t fault_threshold = 3;
	uint32_t max_pages       = 128;

	[[nodiscard]] bool Enabled() const noexcept { return rest_ms != 0 && max_pages != 0; }

	static const HotWatchConfig& Get() noexcept;
	static HotWatchConfig        SetForTests(HotWatchConfig next) noexcept;
};

[[nodiscard]] uint64_t TrackerNowMs() noexcept;

class RegionManager;

struct HotRegionRegistry {
	std::atomic<uint32_t>       total_hot_pages {0};
	std::mutex                  regions_mutex;
	std::vector<RegionManager*> regions;
};

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		uint32_t   spins  = 0;
		while (m_lock.test_and_set(std::memory_order_acquire)) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
				if (spins < 2048) {
#if defined(__x86_64__) || defined(_M_X64)
					_mm_pause();
#elif defined(_M_ARM64)
					__yield();
#elif defined(__aarch64__)
					asm volatile("yield");
#endif
				} else if (spins < 4096) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
					SwitchToThread();
#else
					std::this_thread::yield();
#endif
				} else {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
					Sleep(0);
#else
					std::this_thread::yield();
#endif
				}
				if (spins < 4096) {
					++spins;
				}
			}
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_lock.clear(std::memory_order_release);
	}

private:
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return GetCurrentThreadId();
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

class RegionManager final {
public:
	static constexpr size_t CHUNK_WORDS = TRACKER_REGION_PAGES / 64;
	static_assert(CHUNK_WORDS == 16);

	struct HotPageMeta {
		uint32_t last_fault_ms   = 0;
		uint32_t hot_until_ms    = 0;
		uint8_t  rapid_faults    = 0;
		uint8_t  flags           = 0; // bit 0: hash_valid
		uint16_t reserved        = 0;
		uint32_t last_sync_epoch = 0; // submission epoch when last verified; 0 = never
		uint64_t hash64          = 0;
		uint64_t reserved2       = 0;
	};
	static_assert(sizeof(HotPageMeta) == 32);

	struct HotState {
		std::array<HotPageMeta, TRACKER_REGION_PAGES> pages {};
	};

	RegionManager(PageManager& page_manager, uint64_t cpu_addr,
	              HotRegionRegistry* hot_registry = nullptr)
	    : m_page_manager(page_manager), m_hot_registry(hot_registry), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
		m_cpu_dirty_chunks.store(0xFFFFu, std::memory_order_release);
	}

	~RegionManager() {
		if (m_hot_registry != nullptr && m_hot_page_count != 0) {
			m_hot_registry->total_hot_pages.fetch_sub(m_hot_page_count, std::memory_order_relaxed);
		}
		if (m_hot_registry != nullptr && m_registered_in_hot_list) {
			std::lock_guard reg_lock(m_hot_registry->regions_mutex);
			std::erase(m_hot_registry->regions, this);
			m_registered_in_hot_list = false;
		}
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	[[nodiscard]] uint64_t CpuAddr() const noexcept { return m_cpu_addr; }

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		if ((GetChunkSummary<source>().load(std::memory_order_acquire) & ChunkMask(start, end)) ==
		    0) {
			return false;
		}
		return GetBits<source>().Any(start, end);
	}

	[[nodiscard]] bool IsGpuWriteBack(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		if ((m_gpu_writeback_chunks.load(std::memory_order_acquire) & ChunkMask(start, end)) == 0) {
			return false;
		}
		return m_gpu_writeback.Any(start, end);
	}

	[[nodiscard]] bool HasHotPagesInRange(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		if ((m_hot_chunks.load(std::memory_order_acquire) & ChunkMask(start, end)) == 0) {
			return false;
		}
		return m_hot_pages.Any(start, end);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end) || m_gpu_writeback.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits    = GetBits<source>();
		auto&      summary = GetChunkSummary<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (enable) {
			MarkChunksNonZero(summary, start, end);
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
			RefreshChunksAfterClear(bits, summary, start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			if constexpr (enable) {
				const auto& cfg = HotWatchConfig::Get();
				if (cfg.Enabled()) {
					if (!changed.None()) {
						EnsureHotState();
						const uint32_t now32 = static_cast<uint32_t>(TrackerNowMs());
						for (const auto [first, last]: changed) {
							for (size_t p = first; p < last; ++p) {
								auto& meta = m_hot_state->pages[p];
								if (meta.last_fault_ms != 0 &&
								    static_cast<uint32_t>(now32 - meta.last_fault_ms) <=
								        cfg.fault_window_ms) {
									if (meta.rapid_faults < 255u) {
										++meta.rapid_faults;
									}
								} else {
									meta.rapid_faults = 1;
								}
								meta.last_fault_ms   = now32;
								meta.flags &= ~uint8_t {1u};
								meta.last_sync_epoch = 0;
							}
						}
					}
					if (m_hot_state != nullptr &&
					    (m_hot_chunks.load(std::memory_order_relaxed) & ChunkMask(start, end)) !=
					        0) {
						for (size_t p = start; p < end; ++p) {
							if (m_hot_pages.Get(p)) {
								m_hot_state->pages[p].flags &= ~uint8_t {1u};
								m_hot_state->pages[p].last_sync_epoch = 0;
							}
						}
					}
				}
			} else {
				EvictHotPagesLocked(start, end);
			}
			UpdateProtection<!enable, false>(changed);
		} else {
			if constexpr (enable) {
				EvictHotPagesLocked(start, end);
			}
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		auto&      summary      = GetChunkSummary<source>();
		if ((summary.load(std::memory_order_relaxed) & ChunkMask(start, end)) == 0 ||
		    !bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			if constexpr (source == DirtySource::Cpu) {
				EvictHotPagesLocked(start, end);
			}
			bits.UnsetRange(start, end);
			RefreshChunksAfterClear(bits, summary, start, end);
			if constexpr (source == DirtySource::Cpu) {
				UpdateProtection<true, false>(mask);
			} else {
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// Hot-aware read-only CPU upload pass. Caller must hold `lock`.
	// Cold/cooled pages are cleared from m_cpu_dirty and armed PAGE_READONLY before emission;
	// hot pages stay m_cpu_dirty=1 (PAGE_READWRITE) with zero VirtualProtect and are emitted
	// with is_hot=true so BufferCache can zero-copy hash-dedup off-lock. When sync_epoch != 0,
	// hot pages already verified in this submission epoch are skipped.
	template <typename Func>
	void ForEachReadModifiedRange(uint64_t offset, uint64_t size, uint64_t now_ms, Func&& func,
	                              uint32_t sync_epoch = 0) {
		const auto [start, end] = GetPageRange(offset, size);
		if ((m_cpu_dirty_chunks.load(std::memory_order_relaxed) & ChunkMask(start, end)) == 0 ||
		    !m_cpu_dirty.Any(start, end)) {
			return;
		}
		const auto& cfg = HotWatchConfig::Get();
		if (!cfg.Enabled() || (m_hot_state == nullptr && m_hot_page_count == 0)) {
			RegionBits mask(m_cpu_dirty, start, end);
			m_cpu_dirty.UnsetRange(start, end);
			RefreshChunksAfterClear(m_cpu_dirty, m_cpu_dirty_chunks, start, end);
			UpdateProtection<true, false>(mask);
			for (const auto [first, last]: mask) {
				func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE,
				     false);
			}
			return;
		}

		RegionBits     dirty(m_cpu_dirty, start, end);
		RegionBits     rearm_mask;
		RegionBits     hot_mask;
		const uint32_t now32 = static_cast<uint32_t>(now_ms);
		ClassifyDirtyPagesForReadLocked(dirty, now32, sync_epoch, cfg, rearm_mask, hot_mask);
		if (!rearm_mask.None()) {
			RefreshChunksAfterClear(m_cpu_dirty, m_cpu_dirty_chunks, start, end);
			UpdateProtection<true, false>(rearm_mask);
		}
		for (const auto [first, last]: rearm_mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE, false);
		}
		for (const auto [first, last]: hot_mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE, true);
		}
	}

	template <typename Func>
	void PrepareGpuWriteRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		EvictHotPagesLocked(start, end);
		RegionBits cpu_mask(m_cpu_dirty, start, end);
		RegionBits gpu_added(~m_gpu_dirty, start, end);
		const bool has_cpu = !cpu_mask.None();
		const bool has_gpu = !gpu_added.None();
		if (has_cpu) {
			m_cpu_dirty.UnsetRange(start, end);
			RefreshChunksAfterClear(m_cpu_dirty, m_cpu_dirty_chunks, start, end);
		}
		if (has_gpu) {
			MarkChunksNonZero(m_gpu_dirty_chunks, start, end);
			m_gpu_dirty.SetRange(start, end);
		}
		if (has_cpu && has_gpu) {
			m_page_manager.UpdateGpuWriteWatchersForRegion(m_cpu_addr, cpu_mask, gpu_added);
		} else if (has_cpu) {
			UpdateProtection<true, false>(cpu_mask);
		} else if (has_gpu) {
			UpdateProtection<true, true>(gpu_added);
		}
		if (has_cpu) {
			for (const auto [first, last]: cpu_mask) {
				func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
			}
		}
	}

	struct CpuUploadSlice {
		uint64_t offset = 0;
		uint64_t bytes  = 0;
		size_t   tag    = 0;
	};

	template <typename EmitRange>
	void ForEachCpuModifiedRangesHot(std::span<const CpuUploadSlice> slices, uint64_t now_ms,
	                                 EmitRange&& emit_range) {
		bool any_dirty = false;
		for (const auto& slice: slices) {
			const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
			if ((m_cpu_dirty_chunks.load(std::memory_order_acquire) & ChunkMask(start, end)) != 0 &&
			    m_cpu_dirty.Any(start, end)) {
				any_dirty = true;
				break;
			}
		}
		if (!any_dirty) {
			return;
		}
		RegionBits rearm_combined;
		RegionBits hot_combined;
		{
			std::scoped_lock guard(lock);
			const auto&      cfg        = HotWatchConfig::Get();
			const bool       hot_active = cfg.Enabled() && (m_hot_state != nullptr || m_hot_page_count != 0);
			const uint32_t   now32      = static_cast<uint32_t>(now_ms);
			size_t           min_start  = TRACKER_REGION_PAGES;
			size_t           max_end    = 0;

			if (!hot_active) {
				for (const auto& slice: slices) {
					const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
					if ((m_cpu_dirty_chunks.load(std::memory_order_relaxed) &
					     ChunkMask(start, end)) == 0 ||
					    !m_cpu_dirty.Any(start, end)) {
						continue;
					}
					RegionBits slice_mask(m_cpu_dirty, start, end);
					m_cpu_dirty.UnsetRange(start, end);
					min_start = std::min(min_start, start);
					max_end   = std::max(max_end, end);
					for (const auto [first, last]: slice_mask) {
						rearm_combined.SetRange(first, last);
					}
				}
				if (rearm_combined.None()) {
					return;
				}
				RefreshChunksAfterClear(m_cpu_dirty, m_cpu_dirty_chunks, min_start, max_end);
				UpdateProtection<true, false>(rearm_combined);
			} else {
				RegionBits dirty_union;
				for (const auto& slice: slices) {
					const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
					if ((m_cpu_dirty_chunks.load(std::memory_order_relaxed) &
					     ChunkMask(start, end)) == 0 ||
					    !m_cpu_dirty.Any(start, end)) {
						continue;
					}
					RegionBits slice_mask(m_cpu_dirty, start, end);
					min_start = std::min(min_start, start);
					max_end   = std::max(max_end, end);
					for (const auto [first, last]: slice_mask) {
						dirty_union.SetRange(first, last);
					}
				}
				if (dirty_union.None()) {
					return;
				}
				ClassifyDirtyPagesForReadLocked(dirty_union, now32, 0u, cfg, rearm_combined,
				                                hot_combined);
				if (!rearm_combined.None()) {
					RefreshChunksAfterClear(m_cpu_dirty, m_cpu_dirty_chunks, min_start, max_end);
					UpdateProtection<true, false>(rearm_combined);
				}
			}
		}
		for (const auto& slice: slices) {
			const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
			if (rearm_combined.Any(start, end)) {
				RegionBits slice_dirty(rearm_combined, start, end);
				rearm_combined.UnsetRange(start, end);
				for (const auto [first, last]: slice_dirty) {
					emit_range(slice.tag, m_cpu_addr + first * TRACKER_PAGE_SIZE,
					           (last - first) * TRACKER_PAGE_SIZE, false);
				}
			}
			if (hot_combined.Any(start, end)) {
				RegionBits slice_hot(hot_combined, start, end);
				hot_combined.UnsetRange(start, end);
				for (const auto [first, last]: slice_hot) {
					emit_range(slice.tag, m_cpu_addr + first * TRACKER_PAGE_SIZE,
					           (last - first) * TRACKER_PAGE_SIZE, true);
				}
			}
		}
	}

	template <typename EmitRange>
	void ForEachCpuModifiedRanges(std::span<const CpuUploadSlice> slices, EmitRange&& emit_range) {
		ForEachCpuModifiedRangesHot(
		    slices, TrackerNowMs(),
		    [&](size_t tag, uint64_t addr, uint64_t bytes, bool /*is_hot*/) noexcept {
			    emit_range(tag, addr, bytes);
		    });
	}

	// Sweeps all hot-resting pages in this region: cools expired pages (re-arming PAGE_READONLY)
	// and emits active hot ranges off-lock. When sync_epoch != 0, active hot pages already
	// verified in this submission epoch are skipped.
	template <typename EmitHot, typename EmitCooled>
	void SweepHotPages(uint64_t now_ms, EmitHot&& emit_hot, EmitCooled&& emit_cooled,
	                   uint32_t sync_epoch = 0) {
		if (m_hot_chunks.load(std::memory_order_acquire) == 0) {
			return;
		}
		RegionBits active_mask;
		RegionBits cooled_mask;
		{
			std::scoped_lock guard(lock);
			if (m_hot_page_count == 0 || m_hot_state == nullptr) {
				return;
			}
			const uint32_t now32      = static_cast<uint32_t>(now_ms);
			const uint16_t prev_count = m_hot_page_count;
			uint16_t       cooled_cnt = 0;
			size_t         min_cooled = TRACKER_REGION_PAGES;
			size_t         max_cooled = 0;
			RegionBits     hot_snapshot(m_hot_pages);
			for (const auto [first, last]: hot_snapshot) {
				for (size_t p = first; p < last; ++p) {
					auto& meta = m_hot_state->pages[p];
					if (static_cast<int32_t>(now32 - meta.hot_until_ms) >= 0) {
						m_hot_pages.Unset(p);
						meta.rapid_faults    = 0;
						meta.hot_until_ms    = 0;
						meta.flags &= ~uint8_t {1u};
						meta.last_sync_epoch = 0;
						++cooled_cnt;
						m_cpu_dirty.Unset(p);
						cooled_mask.Set(p);
						min_cooled = std::min(min_cooled, p);
						max_cooled = std::max(max_cooled, p + 1);
					} else if (sync_epoch == 0 || (meta.flags & 1u) == 0 ||
					           meta.last_sync_epoch != sync_epoch) {
						active_mask.Set(p);
					}
				}
			}
			if (cooled_cnt != 0) {
				m_hot_page_count -= cooled_cnt;
				if (m_hot_registry != nullptr) {
					m_hot_registry->total_hot_pages.fetch_sub(cooled_cnt,
					                                          std::memory_order_relaxed);
				}
				RefreshChunksAfterClear(m_hot_pages, m_hot_chunks, min_cooled, max_cooled);
				RefreshChunksAfterClear(m_cpu_dirty, m_cpu_dirty_chunks, min_cooled, max_cooled);
				SyncHotRegistryLocked(prev_count);
				UpdateProtection<true, false>(cooled_mask);
			}
		}
		for (const auto [first, last]: cooled_mask) {
			emit_cooled(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
		for (const auto [first, last]: active_mask) {
			emit_hot(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// Returns true if the page content changed (or is no longer hot / had no cached hash) and
	// must be uploaded; returns false if the page is hot and its 64-bit hash is identical.
	[[nodiscard]] bool CompareAndUpdateHotHash(uint64_t offset, uint64_t hash64, uint64_t now_ms,
	                                           uint32_t sync_epoch = 0) {
		const size_t     page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		std::scoped_lock guard(lock);
		if (m_hot_state == nullptr || !m_hot_pages.Get(page)) {
			return true;
		}
		auto& meta = m_hot_state->pages[page];
		if ((meta.flags & 1u) != 0 && meta.hash64 == hash64) {
			if (sync_epoch != 0) {
				meta.last_sync_epoch = sync_epoch;
			}
			return false;
		}
		meta.hash64 = hash64;
		meta.flags |= uint8_t {1u};
		if (sync_epoch != 0) {
			meta.last_sync_epoch = sync_epoch;
		}
		const auto& cfg   = HotWatchConfig::Get();
		const auto  now32 = static_cast<uint32_t>(now_ms);
		meta.hot_until_ms = now32 + cfg.rest_ms;
		return true;
	}

	// Batched hash check/update for a contiguous slice within this region under one lock.
	// Appends relative indices (base_index + i) of changed/non-hot pages to out_changed_indices.
	void FilterAndUpdateHotSliceHashes(uint64_t offset, std::span<const uint64_t> hashes,
	                                   uint64_t now_ms, uint32_t sync_epoch, uint32_t base_index,
	                                   std::vector<uint32_t>& out_changed_indices) {
		if (hashes.empty()) {
			return;
		}
		const size_t     first_page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto&      cfg        = HotWatchConfig::Get();
		const uint32_t   now32      = static_cast<uint32_t>(now_ms);
		std::scoped_lock guard(lock);
		if (m_hot_state == nullptr) {
			for (uint32_t i = 0; i < static_cast<uint32_t>(hashes.size()); ++i) {
				out_changed_indices.push_back(base_index + i);
			}
			return;
		}
		for (uint32_t i = 0; i < static_cast<uint32_t>(hashes.size()); ++i) {
			const size_t p = first_page + i;
			if (!m_hot_pages.Get(p)) {
				out_changed_indices.push_back(base_index + i);
				continue;
			}
			auto& meta = m_hot_state->pages[p];
			if ((meta.flags & 1u) != 0 && meta.hash64 == hashes[i]) {
				if (sync_epoch != 0) {
					meta.last_sync_epoch = sync_epoch;
				}
				continue;
			}
			meta.hash64 = hashes[i];
			meta.flags |= uint8_t {1u};
			if (sync_epoch != 0) {
				meta.last_sync_epoch = sync_epoch;
			}
			meta.hot_until_ms = now32 + cfg.rest_ms;
			out_changed_indices.push_back(base_index + i);
		}
	}

	void UpdateHotHashIfHot(uint64_t offset, uint64_t hash64, uint64_t now_ms,
	                        uint32_t sync_epoch = 0) {
		const size_t     page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		std::scoped_lock guard(lock);
		if (m_hot_state == nullptr || !m_hot_pages.Get(page)) {
			return;
		}
		auto& meta  = m_hot_state->pages[page];
		meta.hash64 = hash64;
		meta.flags |= uint8_t {1u};
		if (sync_epoch != 0) {
			meta.last_sync_epoch = sync_epoch;
		}
		const auto& cfg   = HotWatchConfig::Get();
		const auto  now32 = static_cast<uint32_t>(now_ms);
		meta.hot_until_ms = now32 + cfg.rest_ms;
	}

	void InvalidateHotHashes(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if ((m_hot_chunks.load(std::memory_order_acquire) & ChunkMask(start, end)) == 0) {
			return;
		}
		std::scoped_lock guard(lock);
		if (m_hot_state == nullptr || m_hot_page_count == 0) {
			return;
		}
		for (size_t p = start; p < end; ++p) {
			if (m_hot_pages.Get(p)) {
				m_hot_state->pages[p].flags &= ~uint8_t {1u};
				m_hot_state->pages[p].last_sync_epoch = 0;
			}
		}
	}

	void EvictHotPages(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		std::scoped_lock guard(lock);
		if (m_hot_state == nullptr &&
		    (m_hot_chunks.load(std::memory_order_relaxed) & ChunkMask(start, end)) == 0) {
			return;
		}
		EvictHotPagesLocked(start, end);
		if (m_hot_state != nullptr) {
			for (size_t p = start; p < end; ++p) {
				auto& meta           = m_hot_state->pages[p];
				meta.rapid_faults    = 0;
				meta.last_fault_ms   = 0;
				meta.hot_until_ms    = 0;
				meta.flags           = 0;
				meta.last_sync_epoch = 0;
			}
		}
	}

	template <typename Func>
	void ForEachAsyncDownloadCandidate(uint64_t offset, uint64_t size, Func&& func) const {
		const auto [start, end] = GetPageRange(offset, size);
		if ((m_gpu_dirty_chunks.load(std::memory_order_relaxed) & ChunkMask(start, end)) == 0 ||
		    !m_gpu_dirty.Any(start, end)) {
			return;
		}
		RegionBits mask(m_gpu_dirty, start, end);
		if ((m_gpu_writeback_chunks.load(std::memory_order_relaxed) & ChunkMask(start, end)) != 0 &&
		    m_gpu_writeback.Any(start, end)) {
			for (const auto [first, last]: RegionBits(m_gpu_writeback, start, end)) {
				mask.UnsetRange(first, last);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	void BeginAsyncDownload(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		// Every page in [start, end) was selected as GPU-dirty and not already in write-back.
		// Moving ownership 1-for-1 from m_gpu_dirty to m_gpu_writeback keeps PageManager's
		// read-watcher refcount unchanged, avoiding redundant protection updates on the GPU thread.
		RegionBits missing(~m_gpu_dirty, start, end);
		EXIT_IF(!missing.None() || m_gpu_writeback.Any(start, end));
		MarkChunksNonZero(m_gpu_writeback_chunks, start, end);
		m_gpu_writeback.SetRange(start, end);
		m_gpu_dirty.UnsetRange(start, end);
		RefreshChunksAfterClear(m_gpu_dirty, m_gpu_dirty_chunks, start, end);
	}

	void FinishAsyncDownload(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		RegionBits changed(m_gpu_writeback, start, end);
		if (changed.None()) {
			return;
		}
		m_gpu_writeback.UnsetRange(start, end);
		RefreshChunksAfterClear(m_gpu_writeback, m_gpu_writeback_chunks, start, end);
		UpdateProtection<false, true>(changed);
	}

	TrackingSpinLock lock;

private:
	static constexpr uint16_t ChunkMask(size_t start, size_t end) noexcept {
		const size_t w0 = start >> 6u;
		const size_t w1 = (end - 1u) >> 6u;
		return static_cast<uint16_t>((((uint32_t {1} << (w1 - w0 + 1u)) - 1u) << w0) & 0xFFFFu);
	}

	static void MarkChunksNonZero(std::atomic<uint16_t>& summary, size_t start,
	                              size_t end) noexcept {
		summary.fetch_or(ChunkMask(start, end), std::memory_order_release);
	}

	static void RefreshChunksAfterClear(const RegionBits& bits, std::atomic<uint16_t>& summary,
	                                    size_t start, size_t end) noexcept {
		const size_t w0         = start >> 6u;
		const size_t w1         = (end - 1u) >> 6u;
		uint16_t     clear_mask = 0;
		for (size_t w = w0; w <= w1; ++w) {
			if (!bits.Any(w * 64, w * 64 + 64)) {
				clear_mask |= static_cast<uint16_t>(1u << w);
			}
		}
		if (clear_mask != 0) {
			summary.fetch_and(static_cast<uint16_t>(~clear_mask), std::memory_order_release);
		}
	}

	void EnsureHotState() {
		if (m_hot_state == nullptr) {
			m_hot_state = std::make_unique<HotState>();
		}
	}

	void SyncHotRegistryLocked(uint16_t prev_count) {
		if (m_hot_registry == nullptr) {
			return;
		}
		if (prev_count == 0 && m_hot_page_count > 0 && !m_registered_in_hot_list) {
			std::lock_guard reg_lock(m_hot_registry->regions_mutex);
			m_hot_registry->regions.push_back(this);
			m_registered_in_hot_list = true;
		} else if (prev_count > 0 && m_hot_page_count == 0 && m_registered_in_hot_list) {
			std::lock_guard reg_lock(m_hot_registry->regions_mutex);
			std::erase(m_hot_registry->regions, this);
			m_registered_in_hot_list = false;
		}
	}

	void EvictHotPagesLocked(size_t start, size_t end) {
		if (m_hot_page_count == 0 ||
		    (m_hot_chunks.load(std::memory_order_relaxed) & ChunkMask(start, end)) == 0) {
			return;
		}
		RegionBits to_evict(m_hot_pages, start, end);
		if (to_evict.None()) {
			return;
		}
		const uint16_t prev_count = m_hot_page_count;
		uint16_t       evicted    = 0;
		for (const auto [first, last]: to_evict) {
			for (size_t p = first; p < last; ++p) {
				m_hot_pages.Unset(p);
				if (m_hot_state != nullptr) {
					auto& meta           = m_hot_state->pages[p];
					meta.rapid_faults    = 0;
					meta.hot_until_ms    = 0;
					meta.flags &= ~uint8_t {1u};
					meta.last_sync_epoch = 0;
				}
				++evicted;
			}
		}
		if (evicted != 0) {
			m_hot_page_count -= evicted;
			if (m_hot_registry != nullptr) {
				m_hot_registry->total_hot_pages.fetch_sub(evicted, std::memory_order_relaxed);
			}
			RefreshChunksAfterClear(m_hot_pages, m_hot_chunks, start, end);
			SyncHotRegistryLocked(prev_count);
		}
	}

	void ClassifyDirtyPagesForReadLocked(const RegionBits& dirty, uint32_t now32,
	                                     uint32_t sync_epoch, const HotWatchConfig& cfg,
	                                     RegionBits& rearm_mask, RegionBits& hot_mask) {
		const uint16_t prev_count = m_hot_page_count;
		uint16_t       added      = 0;
		uint16_t       removed    = 0;
		size_t         min_hot_ch = TRACKER_REGION_PAGES;
		size_t         max_hot_ch = 0;
		size_t         min_hot_st = TRACKER_REGION_PAGES;
		size_t         max_hot_st = 0;

		for (const auto [first, last]: dirty) {
			for (size_t p = first; p < last; ++p) {
				if (m_hot_pages.Get(p)) {
					auto& meta = m_hot_state->pages[p];
					if (static_cast<int32_t>(now32 - meta.hot_until_ms) >= 0) {
						m_hot_pages.Unset(p);
						meta.rapid_faults    = 0;
						meta.hot_until_ms    = 0;
						meta.flags &= ~uint8_t {1u};
						meta.last_sync_epoch = 0;
						++removed;
						min_hot_ch = std::min(min_hot_ch, p);
						max_hot_ch = std::max(max_hot_ch, p + 1);
						m_cpu_dirty.Unset(p);
						rearm_mask.Set(p);
					} else if (sync_epoch == 0 || (meta.flags & 1u) == 0 ||
					           meta.last_sync_epoch != sync_epoch) {
						hot_mask.Set(p);
					}
				} else if (m_hot_state != nullptr &&
				           m_hot_state->pages[p].rapid_faults >= cfg.fault_threshold &&
				           (m_hot_registry == nullptr ||
				            m_hot_registry->total_hot_pages.load(std::memory_order_relaxed) +
				                    added <
				                cfg.max_pages + removed)) {
					auto& meta           = m_hot_state->pages[p];
					meta.hot_until_ms    = now32 + cfg.rest_ms;
					meta.flags &= ~uint8_t {1u};
					meta.last_sync_epoch = 0;
					m_hot_pages.Set(p);
					++added;
					min_hot_st = std::min(min_hot_st, p);
					max_hot_st = std::max(max_hot_st, p + 1);
					hot_mask.Set(p);
				} else {
					m_cpu_dirty.Unset(p);
					rearm_mask.Set(p);
				}
			}
		}

		if (min_hot_st < max_hot_st) {
			MarkChunksNonZero(m_hot_chunks, min_hot_st, max_hot_st);
		}
		if (min_hot_ch < max_hot_ch) {
			RefreshChunksAfterClear(m_hot_pages, m_hot_chunks, min_hot_ch, max_hot_ch);
		}
		if (added != removed) {
			if (added > removed) {
				const uint16_t delta = added - removed;
				m_hot_page_count += delta;
				if (m_hot_registry != nullptr) {
					m_hot_registry->total_hot_pages.fetch_add(delta, std::memory_order_relaxed);
				}
			} else {
				const uint16_t delta = removed - added;
				m_hot_page_count -= delta;
				if (m_hot_registry != nullptr) {
					m_hot_registry->total_hot_pages.fetch_sub(delta, std::memory_order_relaxed);
				}
			}
			SyncHotRegistryLocked(prev_count);
		}
	}

	// CPU-dirty pages are not write-watched; GPU-dirty pages are read-watched.
	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (!changed.None()) {
			m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
		}
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	std::atomic<uint16_t>& GetChunkSummary() noexcept {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty_chunks;
		} else {
			return m_gpu_dirty_chunks;
		}
	}

	template <DirtySource source>
	const std::atomic<uint16_t>& GetChunkSummary() const noexcept {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty_chunks;
		} else {
			return m_gpu_dirty_chunks;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager&               m_page_manager;
	HotRegionRegistry*         m_hot_registry = nullptr;
	uint64_t                   m_cpu_addr     = 0;
	RegionBits                 m_cpu_dirty;
	RegionBits                 m_gpu_dirty;
	RegionBits                 m_gpu_writeback;
	RegionBits                 m_hot_pages;
	std::atomic<uint16_t>      m_cpu_dirty_chunks {0xFFFFu};
	std::atomic<uint16_t>      m_gpu_dirty_chunks {0};
	std::atomic<uint16_t>      m_gpu_writeback_chunks {0};
	std::atomic<uint16_t>      m_hot_chunks {0};
	uint16_t                   m_hot_page_count         = 0;
	bool                       m_registered_in_hot_list = false;
	std::unique_ptr<HotState>  m_hot_state;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
