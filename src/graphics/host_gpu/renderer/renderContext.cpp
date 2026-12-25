#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/stallWatchdog.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/presentation/videoOut.h"
#include "libs/errno.h"

#include <algorithm>
#include <cstring>

namespace Libs::Graphics {

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store)
    : m_graphics(graphics), m_render_executor(*this), m_command_scheduler(*this, graphics),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_resolve_cache(*this), m_texture_cache(graphics, m_command_scheduler, m_page_manager,
	                                          m_buffer_cache, m_resolve_cache),
      m_image_heap(*this, m_page_manager),
      m_pipeline_cache(graphics, &m_image_heap, shader_store, this),
      m_occlusion_queries(graphics, m_command_scheduler) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	if (graphics.ray_query_enabled) {
		m_ray_tracing = std::make_unique<RayTracing>(*this);
	}
	m_driver_cache_trimmer.Start(graphics.physical_device_properties.vendorID);
	Common::StallWatchdog::Start();
}

RenderContext::~RenderContext() {
	Common::StallWatchdog::Stop();
	m_driver_cache_trimmer.Stop();
	ShutdownGpu();
	m_command_scheduler.Shutdown();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
}

void RenderContext::ShutdownGpu() {
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
		m_gpu.reset();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
		m_command_scheduler.DrainPriorityOperations();
		m_video_out = nullptr;
	}
}

bool RenderContext::HasGpu() const noexcept {
	return m_gpu != nullptr && !m_gpu->IsStopping();
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	// The host reports the faulting byte, not the instruction's access width. Both caches
	// resolve its page; guessing a width can cross the end of a valid guest mapping.
	constexpr uint64_t fault_size = 1;
	if (!IsMapped(fault_vaddr, fault_size)) {
		return false;
	}
	// The access retries once the image write-backs over its page land.
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	if (access == PageFaultAccess::Write) {
		m_buffer_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
	} else {
		if (!m_texture_cache.ReadMemory(fault_vaddr, fault_size) ||
		    m_buffer_cache.IsRegionGpuModified(fault_vaddr, fault_size) ||
		    m_buffer_cache.WriteBackTick(fault_vaddr, fault_size) != 0) {
			m_buffer_cache.ReadMemory(fault_vaddr, fault_size);
		}
	}
	return true;
}

bool RenderContext::TryReadCleanBufferMemory(uint64_t vaddr, void* data, uint64_t size) noexcept {
	if (data == nullptr || size == 0 || size > 64 || !(GuestRange {vaddr, size}.Valid())) {
		return false;
	}
	if ((vaddr >> BufferCache::CACHING_PAGEBITS) !=
	    ((vaddr + size - 1u) >> BufferCache::CACHING_PAGEBITS)) {
		return false;
	}
	const bool buffer_watched = m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
	                            m_buffer_cache.WriteBackTick(vaddr, size) != 0;
	if (!IsMapped(vaddr, size) || !buffer_watched) {
		return false;
	}
	if (m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
	    m_texture_cache.HasReadTrackedImage(vaddr, size)) {
		return false;
	}
	if (!m_buffer_cache.TryReadCleanSubpage(vaddr, data, size)) {
		return false;
	}
	if (m_inflight_subpage_count.load(std::memory_order_acquire) != 0u) {
		std::scoped_lock lock(m_inflight_subpage_mutex);
		const uint64_t   read_end = vaddr + size;
		auto*            dst      = static_cast<uint8_t*>(data);
		for (const auto& entry: m_inflight_subpage_writes) {
			const uint64_t entry_end = entry.vaddr + entry.size;
			const uint64_t lo        = std::max(vaddr, entry.vaddr);
			const uint64_t hi        = std::min(read_end, entry_end);
			if (lo < hi) {
				std::memcpy(dst + (lo - vaddr), entry.data.data() + (lo - entry.vaddr), hi - lo);
			}
		}
	}
	return true;
}

void RenderContext::ApplyInflightSubpageEntry(const InflightSubpageWrite& entry) {
	if (!IsMapped(entry.vaddr, entry.size)) {
		return;
	}
	if (m_texture_cache.WriteBackTick(entry.vaddr, entry.size) != 0 ||
	    m_texture_cache.IsRegionRegistered(entry.vaddr, entry.size)) {
		m_texture_cache.InvalidateMemory(entry.vaddr, entry.size);
	}
	const bool watched = m_buffer_cache.IsRegionGpuModified(entry.vaddr, entry.size) ||
	                     m_buffer_cache.WriteBackTick(entry.vaddr, entry.size) != 0;
	if (watched) {
		if (m_buffer_cache.WriteCleanSubpageOnGpuThread(entry.vaddr, entry.data.data(),
		                                                entry.size)) {
			m_image_heap.InvalidateMemory(entry.vaddr, entry.size);
			NotifyRayTracingMemoryWrite(entry.vaddr, entry.size);
		} else {
			if (m_buffer_cache.WriteBackTick(entry.vaddr, entry.size) != 0) {
				(void)m_buffer_cache.WaitWriteBack(entry.vaddr, entry.size);
			}
			m_buffer_cache.WriteData(entry.vaddr, entry.data.data(), entry.size);
			m_image_heap.InvalidateMemory(entry.vaddr, entry.size);
			NotifyRayTracingMemoryWrite(entry.vaddr, entry.size);
		}
	} else if (LibKernel::Memory::TryWriteBacked(entry.vaddr, entry.data.data(), entry.size)) {
		m_buffer_cache.WriteRegisteredBuffers(entry.vaddr, entry.data.data(), entry.size);
		m_image_heap.InvalidateMemory(entry.vaddr, entry.size);
		NotifyRayTracingMemoryWrite(entry.vaddr, entry.size);
	}
}

void RenderContext::ApplyInflightSubpageWrite(uint64_t seq) {
	InflightSubpageWrite entry {};
	{
		std::scoped_lock lock(m_inflight_subpage_mutex);
		const auto it = std::find_if(m_inflight_subpage_writes.begin(),
		                             m_inflight_subpage_writes.end(),
		                             [seq](const auto& e) { return e.seq == seq; });
		if (it == m_inflight_subpage_writes.end()) {
			return;
		}
		entry = *it;
	}
	ApplyInflightSubpageEntry(entry);
	{
		std::scoped_lock lock(m_inflight_subpage_mutex);
		const auto it = std::find_if(m_inflight_subpage_writes.begin(),
		                             m_inflight_subpage_writes.end(),
		                             [seq](const auto& e) { return e.seq == seq; });
		if (it != m_inflight_subpage_writes.end()) {
			m_inflight_subpage_writes.erase(it);
			m_inflight_subpage_count.fetch_sub(1u, std::memory_order_release);
		}
	}
}

void RenderContext::DrainInflightSubpageWritesForRange(uint64_t vaddr, uint64_t size) {
	if (size == 0u || m_inflight_subpage_count.load(std::memory_order_acquire) == 0u) {
		return;
	}
	const uint64_t end = size <= UINT64_MAX - vaddr ? vaddr + size : UINT64_MAX;
	Common::SmallVector<uint64_t, 8> matching_seqs;
	{
		std::scoped_lock lock(m_inflight_subpage_mutex);
		for (const auto& entry: m_inflight_subpage_writes) {
			if (entry.vaddr < end && vaddr < entry.vaddr + entry.size) {
				matching_seqs.push_back(entry.seq);
			}
		}
	}
	for (const uint64_t seq: matching_seqs) {
		ApplyInflightSubpageWrite(seq);
	}
}

bool RenderContext::HasInflightSubpageWritesForRanges(std::span<const GuestRange> ranges) noexcept {
	if (ranges.empty() || m_inflight_subpage_count.load(std::memory_order_acquire) == 0u) {
		return false;
	}
	std::scoped_lock lock(m_inflight_subpage_mutex);
	for (const auto& entry: m_inflight_subpage_writes) {
		const uint64_t entry_end = entry.vaddr + entry.size;
		for (const auto& range: ranges) {
			if (entry.vaddr < range.End() && range.address < entry_end) {
				return true;
			}
		}
	}
	return false;
}

bool RenderContext::TryWriteCleanBufferMemory(uint64_t vaddr, const void* data,
                                              uint64_t size) noexcept {
	if (data == nullptr || size == 0 || size > 32 || !(GuestRange {vaddr, size}.Valid())) {
		return false;
	}
	if (((vaddr ^ (vaddr + size - 1u)) & ~(TRACKER_PAGE_SIZE - 1u)) != 0u) {
		return false;
	}
	if (!HasGpu() || GuestGpu::IsGpuThread() || CommandScheduler::InDeferredOperation()) {
		return false;
	}
	const uint64_t wb_tick        = m_buffer_cache.WriteBackTick(vaddr, size);
	const bool     buffer_watched = m_buffer_cache.IsRegionGpuModified(vaddr, size) || wb_tick != 0;
	if (!IsMapped(vaddr, size) || !buffer_watched ||
	    m_buffer_cache.HasGpuDirtyBytes(vaddr, size) ||
	    m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
	    m_texture_cache.IsRegionRegistered(vaddr, size)) {
		return false;
	}
	// Fast ordered async path when no proactive writeback is active on this page:
	// avoids blocking the guest thread and eliminates the GpuThread wakeup syscall while
	// keeping FIFO command-queue order and immediate CPU readback visibility.
	if (wb_tick == 0 &&
	    m_inflight_subpage_count.load(std::memory_order_relaxed) < kMaxInflightSubpageWrites) {
		std::scoped_lock lock(m_inflight_subpage_mutex);
		const uint64_t   page_base = Common::AlignDown(vaddr, BufferCache::CACHING_PAGESIZE);
		if (m_buffer_cache.WriteBackTick(vaddr, size) == 0 &&
		    m_buffer_cache.HasGpuDirtyBytes(page_base, BufferCache::CACHING_PAGESIZE) &&
		    !m_buffer_cache.HasGpuDirtyBytes(vaddr, size) &&
		    m_inflight_subpage_writes.size() < kMaxInflightSubpageWrites) {
			InflightSubpageWrite entry {};
			entry.seq   = ++m_next_inflight_subpage_seq;
			entry.vaddr = vaddr;
			entry.size  = static_cast<uint32_t>(size);
			std::memcpy(entry.data.data(), data, size);
			const uint64_t seq = entry.seq;
			m_inflight_subpage_writes.push_back(entry);
			m_inflight_subpage_count.fetch_add(1u, std::memory_order_release);
			GetGpu().SendCommand([this, seq] { ApplyInflightSubpageWrite(seq); });
			return true;
		}
	}
	// Serialize the clean sub-page write with GuestGpu's command queue so it cannot overtake
	// earlier submitted command buffers, without waiting on host GPU hardware or downloading
	// GPU-dirty bytes on the same page.
	bool ok = false;
	GetGpu().SendCommandSync([this, vaddr, data, size, &ok] {
		const bool watched_on_gpu = m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
		                            m_buffer_cache.WriteBackTick(vaddr, size) != 0;
		if (!IsMapped(vaddr, size) || !watched_on_gpu ||
		    m_texture_cache.WriteBackTick(vaddr, size) != 0 ||
		    m_texture_cache.IsRegionRegistered(vaddr, size)) {
			return;
		}
		if (!m_buffer_cache.WriteCleanSubpageOnGpuThread(vaddr, data, size)) {
			return;
		}
		m_image_heap.InvalidateMemory(vaddr, size);
		NotifyRayTracingMemoryWrite(vaddr, size);
		ok = true;
	});
	return ok;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = std::max(m_texture_cache.WriteBackTick(vaddr, size),
	                           m_buffer_cache.WriteBackTick(vaddr, size));
	if (tick == 0) {
		return false;
	}
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	if (GuestGpu::IsGpuThread() || !HasGpu()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] {
			if (tick == m_command_scheduler.CurrentTick()) {
				m_command_scheduler.Flush();
			}
		});
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard lock(m_mapped_ranges_mutex);
	m_mapped_ranges.Add(vaddr, size);
	m_mapping_epoch.fetch_add(1u, std::memory_order_release);
	m_buffer_cache.QueueBdaSync(vaddr, size);
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto unmap = [this, vaddr, size] {
		// Check cache ownership on the GPU thread. Guest-memory callbacks can still
		// access a range with no cached data, so they must finish before it is unmapped.
		if (m_command_scheduler.Active() &&
		    (m_buffer_cache.IsRegionRegistered(vaddr, size) ||
		     m_texture_cache.IsRegionRegistered(vaddr, size) ||
		     m_command_scheduler.HasPendingPriorityOperations())) {
			const auto tick = m_command_scheduler.CurrentTick();
			m_command_scheduler.Finish();
			m_command_scheduler.WaitPriorityOperations(tick);
		}
		m_buffer_cache.InvalidateMemory(vaddr, size);
		m_buffer_cache.OnUnmapMemory(vaddr, size);
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		{
			std::lock_guard lock(m_mapped_ranges_mutex);
			m_mapped_ranges.Subtract(vaddr, size);
		}
		m_mapping_epoch.fetch_add(1u, std::memory_order_release);
		m_buffer_cache.DiscardPendingSubpageWrites(vaddr, size);
		{
			std::scoped_lock lock(m_inflight_subpage_mutex);
			const uint64_t   end = size <= UINT64_MAX - vaddr ? vaddr + size : UINT64_MAX;
			std::erase_if(m_inflight_subpage_writes, [vaddr, end](const auto& entry) {
				return entry.vaddr < end && vaddr < entry.vaddr + entry.size;
			});
			m_inflight_subpage_count.store(
			    static_cast<uint32_t>(m_inflight_subpage_writes.size()),
			    std::memory_order_release);
		}
		m_buffer_cache.ForgetHotReadbackRange(vaddr, size);
	};
	// Shutdown still owns the GPU while queued rendering drains, but its command lane no
	// longer accepts external work. Use the guest GPU's state for the teardown route.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendCommandSync(unmap);
}

void RenderContext::PrepareBda(vk::PipelineStageFlags2 stages) {
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	if (m_buffer_cache.HasPendingBdaSync()) {
		std::shared_lock lock(m_mapped_ranges_mutex);
		m_buffer_cache.SynchronizeBda(m_mapped_ranges);
	}
	m_buffer_cache.MarkBdaAccess(stages);
	m_fault_process_pending = true;
}

void RenderContext::RegisterRayTracing(RayTracing* rt) {
	if (rt == nullptr) {
		return;
	}
	std::unique_lock lock(m_ray_tracing_observers_mutex);
	m_ray_tracing_observers.push_back(rt);
	m_has_ray_tracing_observers.store(true, std::memory_order_release);
}

void RenderContext::UnregisterRayTracing(RayTracing* rt) {
	if (rt == nullptr) {
		return;
	}
	std::unique_lock lock(m_ray_tracing_observers_mutex);
	std::erase(m_ray_tracing_observers, rt);
	const bool has_any = !m_ray_tracing_observers.empty();
	m_has_ray_tracing_observers.store(has_any, std::memory_order_release);
	if (!has_any) {
		m_rt_tracked_min.store(UINT64_MAX, std::memory_order_release);
		m_rt_tracked_max.store(0, std::memory_order_release);
		for (auto& word: m_rt_tracked_bloom) {
			word.store(0, std::memory_order_release);
		}
	}
}

void RenderContext::ExpandRayTracingTrackedRange(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	const uint64_t end = size <= UINT64_MAX - vaddr ? vaddr + size : UINT64_MAX;
	const uint64_t p0  = vaddr >> kRtBloomPageBits;
	const uint64_t p1  = (end - 1u) >> kRtBloomPageBits;
	if (p1 - p0 >= kRtBloomBits) {
		for (auto& word: m_rt_tracked_bloom) {
			word.store(~uint64_t {0}, std::memory_order_release);
		}
	} else {
		for (uint64_t p = p0; p <= p1; ++p) {
			const uint32_t bit = RtBloomBit(p);
			m_rt_tracked_bloom[bit >> 6].fetch_or(uint64_t {1} << (bit & 63u),
			                                      std::memory_order_release);
		}
	}
	uint64_t cur_min = m_rt_tracked_min.load(std::memory_order_relaxed);
	while (vaddr < cur_min && !m_rt_tracked_min.compare_exchange_weak(
	                              cur_min, vaddr, std::memory_order_release,
	                              std::memory_order_relaxed)) {
	}
	uint64_t cur_max = m_rt_tracked_max.load(std::memory_order_relaxed);
	while (end > cur_max && !m_rt_tracked_max.compare_exchange_weak(
	                            cur_max, end, std::memory_order_release,
	                            std::memory_order_relaxed)) {
	}
}

void RenderContext::NotifyRayTracingMemoryWriteSlow(uint64_t vaddr, uint64_t size) {
	if (!m_has_ray_tracing_observers.load(std::memory_order_acquire) || size == 0) {
		return;
	}
	std::shared_lock lock(m_ray_tracing_observers_mutex);
	for (auto* rt: m_ray_tracing_observers) {
		rt->OnMemoryWrite(vaddr, size);
	}
}

void RenderContext::NotifyRayTracingUntrackedWrite() {
	if (!m_has_ray_tracing_observers.load(std::memory_order_acquire)) {
		return;
	}
	std::shared_lock lock(m_ray_tracing_observers_mutex);
	for (auto* rt: m_ray_tracing_observers) {
		rt->OnUntrackedWrite();
	}
}

void RenderContext::RunGarbageCollector() {
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_image_heap.RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	m_buffer_cache.RunGarbageCollector();
	if (m_ray_tracing) {
		m_ray_tracing->RunGarbageCollector();
	}
	m_render_executor.TrimUpscalerResources();
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	const auto ident = static_cast<uintptr_t>(event_id);
	auto*      data  = reinterpret_cast<void*>((static_cast<uintptr_t>(context_id) << 16u) | ident);
	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, ident, LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, data);
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

} // namespace Libs::Graphics
