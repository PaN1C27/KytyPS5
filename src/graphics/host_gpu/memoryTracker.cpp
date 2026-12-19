#include "graphics/host_gpu/memoryTracker.h"

#include "common/alignment.h"
#include "common/assert.h"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <utility>

namespace Libs::Graphics {

static_assert(std::atomic<void*>::is_always_lock_free);

namespace {

uint32_t ParseEnvU32(const char* name, uint32_t fallback) noexcept {
	const char* env = std::getenv(name);
	if (env == nullptr || env[0] == '\0') {
		return fallback;
	}
	char*               end = nullptr;
	const unsigned long val = std::strtoul(env, &end, 10);
	if (end == env) {
		return fallback;
	}
	return static_cast<uint32_t>(val);
}

uint32_t DefaultHotUnguardMs() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
	    ntdll != nullptr && GetProcAddress(ntdll, "wine_get_version") != nullptr) {
		return 20u;
	}
	return 0u;
#else
	return 20u;
#endif
}

HotWatchConfig& HotWatchConfigStorage() noexcept {
	static HotWatchConfig cfg = [] {
		HotWatchConfig out {};
		out.rest_ms         = ParseEnvU32("KYTY_HOT_UNGUARD_MS", DefaultHotUnguardMs());
		out.fault_window_ms = ParseEnvU32("KYTY_HOT_FAULT_WINDOW_MS", 25u);
		out.fault_threshold = std::max<uint32_t>(1u, ParseEnvU32("KYTY_HOT_FAULT_THRESHOLD", 3u));
		out.max_pages       = ParseEnvU32("KYTY_HOT_MAX_PAGES", 128u);
		return out;
	}();
	return cfg;
}

} // namespace

const HotWatchConfig& HotWatchConfig::Get() noexcept {
	return HotWatchConfigStorage();
}

HotWatchConfig HotWatchConfig::SetForTests(HotWatchConfig next) noexcept {
	return std::exchange(HotWatchConfigStorage(), next);
}

uint64_t TrackerNowMs() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return static_cast<uint64_t>(GetTickCount64());
#elif defined(__linux__)
	timespec ts {};
	clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
	return static_cast<uint64_t>(ts.tv_sec) * 1000ull +
	       static_cast<uint64_t>(ts.tv_nsec) / 1'000'000ull;
#else
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
#endif
}

MemoryTracker::MemoryTracker(PageManager& page_manager): m_page_manager(page_manager) {
	m_regions       = std::make_unique<std::atomic<RegionManager*>[]>(REGION_COUNT);
	m_region_epochs = std::make_unique<std::atomic<uint64_t>[]>(EpochBuckets);
	m_clean_spans   = std::make_unique<CleanSpanSet[]>(CleanSpanSets);
}

MemoryTracker::~MemoryTracker() = default;

#if KYTY_BUILD == KYTY_BUILD_DEBUG
void MemoryTracker::ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
                                          const char* operation) const noexcept {
	if (!GuestRange {vaddr, size}.Valid() || (vaddr & (TRACKER_PAGE_SIZE - 1)) != 0 ||
	    (size & (TRACKER_PAGE_SIZE - 1)) != 0) {
		EXIT("MemoryTracker: invalid dirty-page validation range\n");
	}
	for (auto page = vaddr; page < vaddr + size; page += TRACKER_PAGE_SIZE) {
		if (!dirty.Intersects(page, TRACKER_PAGE_SIZE)) {
			EXIT("MemoryTracker: GPU-dirty tracker page has no dirty bytes, operation=%s "
			     "addr=0x%016" PRIx64 "\n",
			     operation, page);
		}
	}
}

void MemoryTracker::ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
                                              const char* operation) {
	ValidateRange(vaddr, size);
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = begin; page < end; page += TRACKER_PAGE_SIZE) {
		const bool has_dirty_bytes = dirty.Intersects(page, TRACKER_PAGE_SIZE);
		if (IsRegionGpuModified(page, TRACKER_PAGE_SIZE) != has_dirty_bytes) {
			EXIT("MemoryTracker: tracker and byte ownership disagree, operation=%s "
			     "addr=0x%016" PRIx64 "\n",
			     operation, page);
		}
	}
}
#endif

void MemoryTracker::ValidateRange(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("invalid memory tracker range\n");
	}
}

RegionManager* MemoryTracker::GetOrCreateRegion(uint64_t index) {
	if (auto* manager = m_regions[index].load(std::memory_order_acquire); manager != nullptr) {
		return manager;
	}
	std::lock_guard lock(m_region_mutex);
	if (auto* manager = m_regions[index].load(std::memory_order_acquire); manager != nullptr) {
		return manager;
	}
	auto  manager =
	    std::make_unique<RegionManager>(m_page_manager, index * TRACKER_REGION_SIZE, &m_hot_registry);
	auto* ptr     = manager.get();
	m_region_storage.push_back(std::move(manager));
	m_regions[index].store(ptr, std::memory_order_release);
	return ptr;
}

// Queries take no lock: dirty words are read atomically, and a query runs on the GPU thread, which
// alone writes GPU-dirty bits while other threads only set CPU-dirty ones, so it sees one instant.
MemoryTracker::RegionDirtyState MemoryTracker::QueryRegionDirtyState(uint64_t vaddr,
                                                                     uint64_t size) {
	ValidateRange(vaddr, size);
	const bool     cacheable = size != 0 && size <= CleanSpanMaxBytes;
	size_t         set_idx   = 0;
	uint64_t       ep0       = 0;
	if (cacheable) {
		set_idx = static_cast<size_t>(Common::FastHash64(vaddr, size)) & (CleanSpanSets - 1u);
		ep0     = ReadRegionEpoch(vaddr, size);
		const auto& set = m_clean_spans[set_idx];
		for (const auto& way: set.ways) {
			if (way.valid && way.vaddr == vaddr && way.size == size && way.epoch == ep0) {
				++m_clean_span_hits;
				return {};
			}
		}
	}
	RegionDirtyState state {};
	uint64_t         remaining = size;
	uint64_t         index     = vaddr / TRACKER_REGION_SIZE;
	uint64_t         offset    = vaddr % TRACKER_REGION_SIZE;
	while (remaining != 0) {
		const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
		auto*      manager = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr) {
			state.cpu_modified = true;
		} else {
			if (!state.cpu_modified && manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
				state.cpu_modified = true;
			}
			if (!state.gpu_modified && manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
				state.gpu_modified = true;
			}
			if (!state.gpu_writeback && manager->IsGpuWriteBack(offset, bytes)) {
				state.gpu_writeback = true;
			}
		}
		if (state.cpu_modified && state.gpu_modified && state.gpu_writeback) {
			break;
		}
		remaining -= bytes;
		offset = 0;
		index++;
	}
	if (cacheable && !state.cpu_modified && !state.gpu_modified && !state.gpu_writeback) {
		const uint64_t ep1 = ReadRegionEpoch(vaddr, size);
		if (ep1 == ep0) {
			auto& set     = m_clean_spans[set_idx];
			bool  updated = false;
			for (auto& way: set.ways) {
				if (way.valid && way.vaddr == vaddr && way.size == size) {
					way.epoch = ep0;
					updated   = true;
					break;
				}
			}
			if (!updated) {
				set.ways[set.next] = {vaddr, size, ep0, true};
				set.next           = static_cast<uint8_t>((set.next + 1u) % CleanSpanWays);
			}
		}
	}
	return state;
}

bool MemoryTracker::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	ValidateRange(vaddr, size);
	uint64_t remaining = size;
	uint64_t index     = vaddr / TRACKER_REGION_SIZE;
	uint64_t offset    = vaddr % TRACKER_REGION_SIZE;
	while (remaining != 0) {
		const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
		auto*      manager = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr || manager->IsModified<DirtySource::Cpu>(offset, bytes)) {
			return true;
		}
		remaining -= bytes;
		offset = 0;
		++index;
	}
	return false;
}

bool MemoryTracker::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		return manager->IsModified<DirtySource::Gpu>(offset, bytes);
	});
}

bool MemoryTracker::IsRegionGpuWriteBack(uint64_t vaddr, uint64_t size) {
	return Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		return manager->IsGpuWriteBack(offset, bytes);
	});
}

bool MemoryTracker::IsRegionHotCpuTracked(uint64_t vaddr, uint64_t size) {
	if (!HasHotCpuPages()) {
		return false;
	}
	return Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		return manager->HasHotPagesInRange(offset, bytes);
	});
}

void MemoryTracker::MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [this](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		manager->ChangeState<DirtySource::Cpu, true>(offset, bytes);
		BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
	});
}

void MemoryTracker::UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [this](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		manager->ChangeState<DirtySource::Gpu, false>(offset, bytes);
		BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
	});
}

void MemoryTracker::BeginAsyncDownload(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [this](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		manager->BeginAsyncDownload(offset, bytes);
		BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
	});
}

void MemoryTracker::FinishAsyncDownload(uint64_t vaddr, uint64_t size) {
	Iterate<false>(vaddr, size, [this](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		std::scoped_lock lock(manager->lock);
		manager->FinishAsyncDownload(offset, bytes);
		BumpRegionEpochs(manager->CpuAddr() + offset, bytes);
	});
}

bool MemoryTracker::CompareAndUpdateHotHash(uint64_t page_addr, uint64_t hash64, uint64_t now_ms,
                                            uint32_t sync_epoch) {
	ValidateRange(page_addr, TRACKER_PAGE_SIZE);
	const uint64_t index   = page_addr / TRACKER_REGION_SIZE;
	const uint64_t offset  = page_addr % TRACKER_REGION_SIZE;
	auto*          manager = m_regions[index].load(std::memory_order_acquire);
	if (manager == nullptr) {
		return true;
	}
	return manager->CompareAndUpdateHotHash(offset, hash64, now_ms, sync_epoch);
}

void MemoryTracker::FilterAndUpdateHotSliceHashes(uint64_t                  slice_addr,
                                                  std::span<const uint64_t> hashes, uint64_t now_ms,
                                                  uint32_t               sync_epoch,
                                                  std::vector<uint32_t>& out_changed_indices) {
	out_changed_indices.clear();
	if (hashes.empty()) {
		return;
	}
	const uint64_t total_bytes = static_cast<uint64_t>(hashes.size()) * TRACKER_PAGE_SIZE;
	ValidateRange(slice_addr, total_bytes);
	size_t   done      = 0;
	uint64_t cur_addr  = slice_addr;
	while (done < hashes.size()) {
		const uint64_t index      = cur_addr / TRACKER_REGION_SIZE;
		const uint64_t offset     = cur_addr % TRACKER_REGION_SIZE;
		const size_t   reg_pages  = static_cast<size_t>((TRACKER_REGION_SIZE - offset) / TRACKER_PAGE_SIZE);
		const size_t   chunk_cnt  = std::min(hashes.size() - done, reg_pages);
		auto*          manager    = m_regions[index].load(std::memory_order_acquire);
		if (manager == nullptr) {
			for (size_t i = 0; i < chunk_cnt; ++i) {
				out_changed_indices.push_back(static_cast<uint32_t>(done + i));
			}
		} else {
			manager->FilterAndUpdateHotSliceHashes(offset, hashes.subspan(done, chunk_cnt), now_ms,
			                                       sync_epoch, static_cast<uint32_t>(done),
			                                       out_changed_indices);
		}
		done += chunk_cnt;
		cur_addr += static_cast<uint64_t>(chunk_cnt) * TRACKER_PAGE_SIZE;
	}
}

void MemoryTracker::UpdateHotHashIfHot(uint64_t page_addr, uint64_t hash64, uint64_t now_ms,
                                       uint32_t sync_epoch) {
	ValidateRange(page_addr, TRACKER_PAGE_SIZE);
	const uint64_t index   = page_addr / TRACKER_REGION_SIZE;
	const uint64_t offset  = page_addr % TRACKER_REGION_SIZE;
	auto*          manager = m_regions[index].load(std::memory_order_acquire);
	if (manager != nullptr) {
		manager->UpdateHotHashIfHot(offset, hash64, now_ms, sync_epoch);
	}
}

void MemoryTracker::InvalidateHotHashes(uint64_t vaddr, uint64_t size) {
	if (!HasHotCpuPages() || size == 0) {
		return;
	}
	Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		manager->InvalidateHotHashes(offset, bytes);
	});
}

void MemoryTracker::EvictHotPages(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	Iterate<false>(vaddr, size, [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
		manager->EvictHotPages(offset, bytes);
	});
}

} // namespace Libs::Graphics
