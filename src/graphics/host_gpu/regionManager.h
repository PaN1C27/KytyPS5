#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <atomic>
#include <mutex>
#include <span>
#include <utility>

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

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		while (m_lock.test_and_set(std::memory_order_acquire)) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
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
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	[[nodiscard]] bool IsGpuWriteBack(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return m_gpu_writeback.Any(start, end);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end) || m_gpu_writeback.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			UpdateProtection<!enable, false>(changed);
		} else {
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			bits.UnsetRange(start, end);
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

	template <typename Func>
	void PrepareGpuWriteRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		RegionBits cpu_mask(m_cpu_dirty, start, end);
		RegionBits gpu_added(~m_gpu_dirty, start, end);
		const bool has_cpu = !cpu_mask.None();
		const bool has_gpu = !gpu_added.None();
		if (has_cpu) {
			m_cpu_dirty.UnsetRange(start, end);
		}
		if (has_gpu) {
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
	void ForEachCpuModifiedRanges(std::span<const CpuUploadSlice> slices, EmitRange&& emit_range) {
		bool any_dirty = false;
		for (const auto& slice: slices) {
			const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
			if (m_cpu_dirty.Any(start, end)) {
				any_dirty = true;
				break;
			}
		}
		if (!any_dirty) {
			return;
		}
		RegionBits combined;
		{
			std::scoped_lock guard(lock);
			for (const auto& slice: slices) {
				const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
				if (!m_cpu_dirty.Any(start, end)) {
					continue;
				}
				RegionBits slice_mask(m_cpu_dirty, start, end);
				m_cpu_dirty.UnsetRange(start, end);
				for (const auto [first, last]: slice_mask) {
					combined.SetRange(first, last);
				}
			}
			if (combined.None()) {
				return;
			}
			UpdateProtection<true, false>(combined);
		}
		for (const auto& slice: slices) {
			const auto [start, end] = GetPageRange(slice.offset, slice.bytes);
			if (!combined.Any(start, end)) {
				continue;
			}
			RegionBits slice_dirty(combined, start, end);
			combined.UnsetRange(start, end);
			for (const auto [first, last]: slice_dirty) {
				emit_range(slice.tag, m_cpu_addr + first * TRACKER_PAGE_SIZE,
				           (last - first) * TRACKER_PAGE_SIZE);
			}
		}
	}

	template <typename Func>
	void ForEachAsyncDownloadCandidate(uint64_t offset, uint64_t size, Func&& func) const {
		const auto [start, end] = GetPageRange(offset, size);
		if (!m_gpu_dirty.Any(start, end)) {
			return;
		}
		RegionBits mask(m_gpu_dirty, start, end);
		if (m_gpu_writeback.Any(start, end)) {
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
		m_gpu_dirty.UnsetRange(start, end);
		m_gpu_writeback.SetRange(start, end);
	}

	void FinishAsyncDownload(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		RegionBits changed(m_gpu_writeback, start, end);
		if (changed.None()) {
			return;
		}
		m_gpu_writeback.UnsetRange(start, end);
		UpdateProtection<false, true>(changed);
	}

	TrackingSpinLock lock;

private:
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

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	RegionBits   m_gpu_dirty;
	RegionBits   m_gpu_writeback;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
