#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/assert.h"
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
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	void               BeginAsyncDownload(uint64_t vaddr, uint64_t size);
	void               FinishAsyncDownload(uint64_t vaddr, uint64_t size);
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
			}
		});
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			if (!is_written && !manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				return;
			}
			manager->lock.lock();
			manager->ForEachModifiedRange<DirtySource::Cpu, true>(offset, bytes, range_func);
			if (!is_written) {
				manager->lock.unlock();
			}
		});
		upload_func();
		if (is_written) {
			Iterate<false>(vaddr, size,
			               [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
				               manager->ChangeState<DirtySource::Gpu, true>(offset, bytes);
				               manager->lock.unlock();
			               });
		}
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
		});
		upload_func();
		Iterate<false>(vaddr, size,
		               [](RegionManager* manager, uint64_t, uint64_t) { manager->lock.unlock(); });
	}

	// Batched read-only CPU-dirty upload path for ascending ranges: coalesces region locks
	// and PageManager::UpdatePageWatchersForRegion calls per TRACKER_REGION_SIZE region.
	template <typename EmitRange>
	void ForEachCpuUploadSlices(std::span<const std::pair<uint64_t, uint64_t>> ranges,
	                            EmitRange&&                                    emit_range) {
		static_assert(std::is_nothrow_invocable_v<EmitRange&, size_t, uint64_t, uint64_t>);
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
			manager->ForEachCpuModifiedRanges(std::span(batch.data(), batch_count), emit_range);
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

private:
	static constexpr size_t REGION_COUNT = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;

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

	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	PageManager&                                   m_page_manager;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
