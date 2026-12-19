#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/assert.h"
#include "common/fastHash.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionManager.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct MemoryTrackerTestAccess;

class MemoryTracker final {
public:
	explicit MemoryTracker(PageManager& page_manager);
	~MemoryTracker();

	KYTY_CLASS_NO_COPY(MemoryTracker);

	struct RegionDirtyState {
		bool cpu_modified  = false;
		bool gpu_modified  = false;
		bool gpu_writeback = false;
	};

	[[nodiscard]] RegionDirtyState QueryRegionDirtyState(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool             IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuWriteBack(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionHotCpuTracked(uint64_t vaddr, uint64_t size);
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	void               BeginAsyncDownload(uint64_t vaddr, uint64_t size);
	void               FinishAsyncDownload(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasHotCpuPages() const noexcept {
		return m_hot_registry.total_hot_pages.load(std::memory_order_acquire) != 0;
	}
	[[nodiscard]] uint32_t HotCpuPageCount() const noexcept {
		return m_hot_registry.total_hot_pages.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool CompareAndUpdateHotHash(uint64_t page_addr, uint64_t hash64, uint64_t now_ms,
	                                           uint32_t sync_epoch = 0);
	void FilterAndUpdateHotSliceHashes(uint64_t slice_addr, std::span<const uint64_t> hashes,
	                                   uint64_t now_ms, uint32_t sync_epoch,
	                                   std::vector<uint32_t>& out_changed_indices);
	void UpdateHotHashIfHot(uint64_t page_addr, uint64_t hash64, uint64_t now_ms,
	                        uint32_t sync_epoch = 0);
	void InvalidateHotHashes(uint64_t vaddr, uint64_t size);
	void EvictHotPages(uint64_t vaddr, uint64_t size);
	// Removes protection from a range and flushes GPU-owned data when required.
	template <typename Flush, typename WaitWriteBack>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush,
	                      WaitWriteBack&& on_wait_writeback) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		static_assert(std::is_invocable_v<WaitWriteBack&>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			for (;;) {
				enum class Action { Done, FlushGpu, WaitPending };
				const Action action = [&] {
					// Perform both the GPU state check and CPU state change with the lock in
					// case the GPU thread is racing to mark the page modified or start write-back.
					std::scoped_lock lock(manager->lock);
					if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
						return Action::FlushGpu;
					}
					if (manager->IsGpuWriteBack(offset, bytes)) {
						return Action::WaitPending;
					}
					manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
					BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
					return Action::Done;
				}();
				if (action == Action::Done) {
					return;
				}
				if (action == Action::FlushGpu) {
					on_flush();
					return;
				}
				on_wait_writeback();
			}
		});
	}
	template <typename Flush>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			const bool should_flush = [&] {
				std::scoped_lock lock(manager->lock);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes) ||
				    manager->IsGpuWriteBack(offset, bytes)) {
					return true;
				}
				manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
				BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
				return false;
			}();
			if (should_flush) {
				on_flush();
			}
		});
	}
#if KYTY_BUILD == KYTY_BUILD_DEBUG
	void ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                           const char* operation) const noexcept;
	void ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                               const char* operation);
#else
	void ValidateGpuDirtyPages(const RangeSet&, uint64_t, uint64_t, const char*) const noexcept {}
	void ValidateGpuDirtyOwnership(const RangeSet&, uint64_t, uint64_t, const char*) {}
#endif

	template <typename Func>
	void ForEachAsyncDownloadCandidate(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			manager->ForEachAsyncDownloadCandidate(offset, bytes, func);
		});
	}

	template <bool clear, typename Func>
	void ForEachDownloadRange(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			manager->ForEachModifiedRange<DirtySource::Gpu, false>(offset, bytes, func);
			if constexpr (clear) {
				manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
				BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
			}
		});
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		const uint64_t now_ms =
		    (!is_written && HotWatchConfig::Get().Enabled()) ? TrackerNowMs() : 0u;
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!is_written && !manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			manager->lock.lock();
			if (is_written) {
				manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
			} else {
				manager->ForEachReadModifiedRange(
				    offset, bytes, now_ms,
				    [&](uint64_t addr, uint64_t len, bool /*is_hot*/) noexcept {
					    range_func(addr, len);
				    });
				manager->lock.unlock();
			}
		});
		upload_func();
		if (is_written) {
			Iterate<false>(vaddr, size,
			               [this](RegionManager* manager, uint64_t offset, uint64_t bytes) {
				               manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
				               BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
				               manager->lock.unlock();
			               });
		}
	}

	// Hot-aware read-only upload path: emits (address, bytes, is_hot) so callers can snapshot +
	// hash-dedup hot pages after RegionManager::lock is released. When sync_epoch != 0, active hot
	// pages already verified in this submission epoch are skipped.
	template <typename RangeFunc, typename UploadFunc>
	void ForEachReadUploadRange(uint64_t vaddr, uint64_t size, uint64_t now_ms,
	                            RangeFunc&& range_func, UploadFunc&& upload_func,
	                            uint32_t sync_epoch = 0) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t, bool>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			std::scoped_lock lock(manager->lock);
			manager->ForEachReadModifiedRange(offset, bytes, now_ms, range_func, sync_epoch);
		});
		upload_func();
	}

	// Fused CPU->GPU write upload path: transitions CPU-dirty pages directly to NoAccess
	// (write_watchers+1, access_watchers+1) in a single PageManager pass before upload_func.
	// Callers must read guest bytes from the backing store (from_backing = true) inside upload_func.
	template <typename RangeFunc, typename UploadFunc>
	void ForEachGpuWriteUploadRange(uint64_t vaddr, uint64_t size, RangeFunc&& range_func,
	                                UploadFunc&& upload_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			manager->lock.lock();
			manager->PrepareGpuWriteRange(offset, bytes, range_func);
			BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
		});
		upload_func();
		Iterate<false>(vaddr, size,
		               [](RegionManager* manager, uint64_t, uint64_t) { manager->lock.unlock(); });
	}

	// Hot-aware batched read-only CPU-dirty upload path for ascending ranges: coalesces region
	// locks and PageManager::UpdatePageWatchersForRegion calls per TRACKER_REGION_SIZE region.
	template <typename EmitRange>
	void ForEachCpuUploadSlicesHot(std::span<const std::pair<uint64_t, uint64_t>> ranges,
	                               uint64_t now_ms, EmitRange&& emit_range) {
		static_assert(std::is_nothrow_invocable_v<EmitRange&, size_t, uint64_t, uint64_t, bool>);
		if (ranges.empty()) {
			return;
		}
		std::array<RegionManager::CpuUploadSlice, 64> batch;
		size_t                                        batch_count  = 0;
		uint64_t                                      batch_region = UINT64_MAX;
		const auto                                    flush_batch  = [&] {
			if (batch_count == 0) {
				return;
			}
			auto* manager = m_regions[batch_region].load(std::memory_order_acquire);
			if (manager == nullptr) {
				manager = GetOrCreateRegion(batch_region);
			}
			manager->ForEachCpuModifiedRangesHot(std::span(batch.data(), batch_count), now_ms,
			                                     emit_range);
			batch_count = 0;
		};
		for (size_t i = 0; i < ranges.size(); ++i) {
			const auto [vaddr, size] = ranges[i];
			ValidateRange(vaddr, size);
			uint64_t remaining = size;
			uint64_t index     = vaddr / TRACKER_REGION_SIZE;
			uint64_t offset    = vaddr % TRACKER_REGION_SIZE;
			while (remaining != 0) {
				const auto bytes = std::min(TRACKER_REGION_SIZE - offset, remaining);
				if (batch_count != 0 && (index != batch_region || batch_count == batch.size())) {
					flush_batch();
				}
				batch_region         = index;
				batch[batch_count++] = {offset, bytes, i};
				remaining -= bytes;
				offset = 0;
				++index;
			}
		}
		flush_batch();
	}

	template <typename EmitRange>
	void ForEachCpuUploadSlices(std::span<const std::pair<uint64_t, uint64_t>> ranges,
	                            EmitRange&&                                    emit_range) {
		static_assert(std::is_nothrow_invocable_v<EmitRange&, size_t, uint64_t, uint64_t>);
		ForEachCpuUploadSlicesHot(
		    ranges, TrackerNowMs(),
		    [&](size_t tag, uint64_t addr, uint64_t bytes, bool /*is_hot*/) noexcept {
			    emit_range(tag, addr, bytes);
		    });
	}

	// Sweeps all regions currently holding hot CPU pages: cools expired pages (re-arming
	// PAGE_READONLY and emitting to emit_cooled) and emits active hot ranges to emit_hot.
	// GPU-thread-only: reuses m_hot_regions_scratch to avoid per-sweep heap allocation.
	template <typename EmitHot, typename EmitCooled>
	void ForEachHotCpuPage(uint64_t now_ms, uint32_t sync_epoch, EmitHot&& emit_hot,
	                       EmitCooled&& emit_cooled) {
		if (!HasHotCpuPages()) {
			return;
		}
		m_hot_regions_scratch.clear();
		{
			std::lock_guard lock(m_hot_registry.regions_mutex);
			m_hot_regions_scratch.assign(m_hot_registry.regions.begin(),
			                             m_hot_registry.regions.end());
		}
		for (auto* manager: m_hot_regions_scratch) {
			manager->SweepHotPages(now_ms, emit_hot, emit_cooled, sync_epoch);
		}
	}

	template <typename EmitHot, typename EmitCooled>
	void ForEachHotCpuPage(uint64_t now_ms, EmitHot&& emit_hot, EmitCooled&& emit_cooled) {
		ForEachHotCpuPage(now_ms, 0u, std::forward<EmitHot>(emit_hot),
		                  std::forward<EmitCooled>(emit_cooled));
	}

private:
	friend struct MemoryTrackerTestAccess;

	static constexpr size_t   REGION_COUNT      = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;
	static constexpr uint32_t EpochShift        = 16u; // 64 KiB epoch buckets
	static constexpr size_t   EpochBuckets      = size_t {1} << 20u; // 1M slots = 64 GiB before wrap
	static constexpr size_t   CleanSpanSets     = 4096u;
	static constexpr size_t   CleanSpanWays     = 2u;
	static constexpr uint64_t CleanSpanMaxBytes = uint64_t {4} << 20u; // 4 MiB

	struct CleanSpanEntry {
		uint64_t vaddr = 0;
		uint64_t size  = 0;
		uint64_t epoch = 0;
		bool     valid = false;
	};
	struct CleanSpanSet {
		std::array<CleanSpanEntry, CleanSpanWays> ways {};
		uint8_t                                   next = 0;
	};

	void BumpRegionEpochs(uint64_t vaddr, uint64_t size) noexcept {
		if (size == 0) {
			return;
		}
		const uint64_t first = vaddr >> EpochShift;
		const uint64_t last  = (vaddr + size - 1u) >> EpochShift;
		if (last - first >= EpochBuckets) {
			m_global_epoch.fetch_add(1u, std::memory_order_release);
			return;
		}
		constexpr uint64_t mask = EpochBuckets - 1u;
		for (uint64_t b = first; b <= last; ++b) {
			m_region_epochs[b & mask].fetch_add(1u, std::memory_order_release);
		}
	}

	[[nodiscard]] uint64_t ReadRegionEpoch(uint64_t vaddr, uint64_t size) const noexcept {
		uint64_t h = m_global_epoch.load(std::memory_order_acquire);
		if (size == 0) {
			return h;
		}
		const uint64_t     first = vaddr >> EpochShift;
		const uint64_t     last  = (vaddr + size - 1u) >> EpochShift;
		constexpr uint64_t mask  = EpochBuckets - 1u;
		for (uint64_t b = first; b <= last; ++b) {
			h = h * Common::kFastHashMul +
			    m_region_epochs[b & mask].load(std::memory_order_acquire);
		}
		return h;
	}

	template <bool create, typename Func>
	bool Iterate(uint64_t vaddr, uint64_t size, Func&& func) {
		ValidateRange(vaddr, size);
		using Result = std::invoke_result_t<Func, RegionManager*, uint64_t, uint64_t>;
		constexpr bool returns_bool = std::is_same_v<Result, bool>;
		uint64_t       remaining    = size;
		uint64_t       index        = vaddr / TRACKER_REGION_SIZE;
		uint64_t       offset       = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr && create) {
				manager = GetOrCreateRegion(index);
			}
			if (manager != nullptr) {
				if constexpr (returns_bool) {
					if (func(manager, offset, bytes)) {
						return true;
					}
				} else {
					func(manager, offset, bytes);
				}
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return false;
	}

	static void    ValidateRange(uint64_t vaddr, uint64_t size);
	RegionManager* GetOrCreateRegion(uint64_t index);

	// Declared before m_region_storage so it outlives all RegionManager destructors.
	HotRegionRegistry                              m_hot_registry;
	std::vector<RegionManager*>                    m_hot_regions_scratch;
	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::unique_ptr<std::atomic<uint64_t>[]>       m_region_epochs;
	std::atomic<uint64_t>                          m_global_epoch {1u};
	std::unique_ptr<CleanSpanSet[]>                m_clean_spans;
	uint64_t                                       m_clean_span_hits = 0;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	PageManager&                                   m_page_manager;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
