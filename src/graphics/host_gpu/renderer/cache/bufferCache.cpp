#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/fastHash.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 8 * MiB;

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferRelease([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

void BufferCache::MarkBdaAccess(vk::PipelineStageFlags2 stages) noexcept {
	const uint64_t tick   = m_scheduler.CurrentTick();
	const uint64_t waited = m_scheduler.GetMasterSemaphore().WaitedTick();
	if (m_bda_access_tick <= waited) {
		m_bda_access_tick   = tick;
		m_bda_access_stages = stages;
	} else {
		if (tick > m_bda_access_tick) {
			m_bda_access_tick = tick;
		}
		m_bda_access_stages |= stages;
	}
}

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		auto&          command      = m_scheduler.Current();
		command.EndRendering();
		const uint64_t current_tick = m_scheduler.CurrentTick();
		const uint64_t waited_tick  = m_scheduler.GetMasterSemaphore().WaitedTick();
		vk::PipelineStageFlags2 prior_stages {};
		if (buffer.gpu_access_tick > waited_tick) {
			prior_stages |= buffer.gpu_access_stages;
		}
		if (m_bda_access_tick > waited_tick) {
			prior_stages |= m_bda_access_stages;
		}
		vk::BufferMemoryBarrier2 barrier {};
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.buffer              = buffer.Handle();
		barrier.offset              = destination_offset;
		barrier.size                = chunk;
		if (prior_stages) {
			barrier.srcStageMask  = prior_stages;
			barrier.srcAccessMask =
			    vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
			barrier.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
			barrier.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
			command.QueueBufferBarrier(barrier);
		}
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.Handle().copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		barrier.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		barrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		barrier.dstAccessMask =
		    vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		command.QueueBufferBarrier(barrier);
		buffer.MarkGpuAccess(current_tick, vk::PipelineStageFlagBits2::eTransfer, waited_tick);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	const auto size_pages   = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id   = m_lru_cache.Insert(id, m_gc_tick);
		buffer.lru_tick = m_gc_tick;
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset, addresses.data(),
		                addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
		m_scheduler.Context().NotifyRayTracingMemoryWrite(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		m_scheduler.Context().NotifyRayTracingMemoryWrite(buffer.CpuAddress(), buffer.Size());
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(Buffer& buffer) {
	if (buffer.lru_tick >= m_gc_tick) {
		return;
	}
	buffer.lru_tick = m_gc_tick;
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] {
			auto handles = m_slot_buffers[id].DetachGpuHandles();
			m_slot_buffers.erase(id);
			if (handles.buffer != nullptr) {
				m_scheduler.EnqueueCompletedRelease([handles]() mutable { handles.Destroy(); });
			}
		});
	} else {
		m_slot_buffers.erase(id);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	std::vector<vk::BufferCopy>                copies;
	std::vector<std::pair<uint64_t, uint64_t>> downloaded_ranges;
	uint64_t                                   total_size     = 0;
	const auto                                 buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    {
			    std::unique_lock lock(m_gpu_modified_mutex);
			    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
			                                           "buffer download");
			    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
				    const auto range_size = end - start;
				    copies.emplace_back(start - buffer_address, total_size, range_size);
				    downloaded_ranges.emplace_back(start, range_size);
				    m_gpu_downloading_ranges.Add(start, range_size);
				    // Start each packed range on its own 64-byte cache line.
				    total_size += Common::AlignUp(range_size, 64);
			    });
			    m_gpu_modified_ranges.Subtract(address, bytes);
		    }
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = m_scheduler.Current();
	if (m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	command.EndRendering();
	const uint64_t current_tick = m_scheduler.CurrentTick();
	const uint64_t waited_tick  = m_scheduler.GetMasterSemaphore().WaitedTick();
	vk::PipelineStageFlags2 prior_stages {};
	if (buffer.gpu_access_tick > waited_tick) {
		prior_stages |= buffer.gpu_access_stages;
	}
	if (m_bda_access_tick > waited_tick) {
		prior_stages |= m_bda_access_stages;
	}
	if (prior_stages) {
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask        = prior_stages;
		before.srcAccessMask       =
		    vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask        = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask       = vk::AccessFlagBits2::eTransferRead;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = 0;
		before.size                = buffer.Size();
		command.QueueBufferBarrier(before);
	}
	command.Handle().copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                            static_cast<uint32_t>(copies.size()), copies.data());
	buffer.SetGpuTransferAccess(current_tick);

	vk::BufferMemoryBarrier2 after {};
	after.srcStageMask        = vk::PipelineStageFlagBits2::eTransfer;
	after.srcAccessMask       = vk::AccessFlagBits2::eTransferWrite;
	after.dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands |
	                            vk::PipelineStageFlagBits2::eHost;
	after.dstAccessMask       = vk::AccessFlagBits2::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = download.buffer->Handle();
	after.offset              = download.offset;
	after.size                = total_size;
	command.QueueBufferBarrier(after);
	auto publish = [this, total_size, buffer_address, copies = std::move(copies),
	                downloaded_ranges = std::move(downloaded_ranges),
	                download          = std::move(download)] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			Libs::LibKernel::Memory::WriteBackingDiff(
			    buffer_address + copy.srcOffset,
			    download.mapped + (copy.dstOffset - download.offset), copy.size);
		}
		std::unique_lock lock(m_gpu_modified_mutex);
		for (const auto& [start, range_size]: downloaded_ranges) {
			m_gpu_downloading_ranges.Subtract(start, range_size);
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish));
	} else {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	if (!m_gpu_modified_ranges.Empty() || !m_gpu_downloading_ranges.Empty() ||
	    !m_write_backs.empty() || m_pending_write_backs.load(std::memory_order_acquire) != 0) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size()) ||
		    m_memory_tracker.IsRegionGpuWriteBack(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

uint64_t BufferCache::WriteBackTick(uint64_t address, uint64_t size) const {
	if (m_pending_write_backs.load(std::memory_order_acquire) == 0 || size == 0) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock lock(m_write_back_mutex);
	for (const auto& write_back: m_write_backs) {
		if (write_back.min_address >= end || begin >= write_back.max_end) {
			continue;
		}
		for (const auto& range: write_back.ranges) {
			if (range.address < end && begin < range.End()) {
				tick = std::max(tick, write_back.tick);
				break;
			}
		}
	}
	return tick;
}

bool BufferCache::WaitWriteBack(uint64_t address, uint64_t size) {
	const auto tick = WriteBackTick(address, size);
	if (tick == 0) {
		return false;
	}
	if (GuestGpu::IsGpuThread() || !m_scheduler.Context().HasGpu()) {
		m_scheduler.Wait(tick);
	} else if (tick == m_scheduler.CurrentTick()) {
		m_scheduler.Context().GetGpu().SendCommandSync([this, tick] {
			if (tick == m_scheduler.CurrentTick()) {
				m_scheduler.Flush();
			}
		});
	}
	m_scheduler.WaitPriorityOperations(tick);
	return true;
}

void BufferCache::RecordHotReadbackRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !(GuestRange {vaddr, size}.Valid())) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, HotBlockSize);
	const auto end   = Common::AlignUp(vaddr + size, HotBlockSize);
	if (end <= begin || (end - begin) > MaxProactiveDownloadPerFlush) {
		return;
	}
	for (auto block = begin; block < end; block += HotBlockSize) {
		if (auto it = m_hot_readback_blocks.find(block); it != m_hot_readback_blocks.end()) {
			it->second = m_writeback_epoch;
			continue;
		}
		if (m_hot_readback_blocks.size() >= MaxHotReadbackBlocks) {
			for (auto it = m_hot_readback_blocks.begin(); it != m_hot_readback_blocks.end();) {
				if (m_writeback_epoch - it->second > HotBlockTtlEpochs) {
					it = m_hot_readback_blocks.erase(it);
				} else {
					++it;
				}
			}
		}
		if (m_hot_readback_blocks.size() >= MaxHotReadbackBlocks) {
			auto oldest = m_hot_readback_blocks.begin();
			for (auto it = std::next(oldest); it != m_hot_readback_blocks.end(); ++it) {
				if (it->second < oldest->second) {
					oldest = it;
				}
			}
			m_hot_readback_blocks.erase(oldest);
		}
		m_hot_readback_blocks.emplace(block, m_writeback_epoch);
	}
}

void BufferCache::TouchHotReadbackRange(uint64_t vaddr, uint64_t size) {
	if (m_hot_readback_blocks.empty() || size == 0 || !(GuestRange {vaddr, size}.Valid())) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, HotBlockSize);
	const auto end   = Common::AlignUp(vaddr + size, HotBlockSize);
	for (auto it = m_hot_readback_blocks.lower_bound(begin);
	     it != m_hot_readback_blocks.end() && it->first < end; ++it) {
		it->second = m_writeback_epoch;
	}
}

void BufferCache::ForgetHotReadbackRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || !(GuestRange {vaddr, size}.Valid())) {
		return;
	}
	if (!m_hot_sync_ranges.empty()) {
		const auto end = vaddr + size;
		std::erase_if(m_hot_sync_ranges, [&](const HotSyncRange& entry) {
			return entry.addr < end && vaddr < entry.addr + entry.size;
		});
	}
	if (m_hot_readback_blocks.empty()) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, HotBlockSize);
	const auto end   = Common::AlignUp(vaddr + size, HotBlockSize);
	for (auto it = m_hot_readback_blocks.lower_bound(begin);
	     it != m_hot_readback_blocks.end() && it->first < end;) {
		it = m_hot_readback_blocks.erase(it);
	}
}

void BufferCache::RecordHotSyncRange(uint64_t vaddr, uint64_t size, uint32_t min_hits) {
	if (!GuestGpu::IsGpuThread() || size == 0 || !(GuestRange {vaddr, size}.Valid())) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, HotSyncAlign);
	const auto end   = Common::AlignUp(vaddr + size, HotSyncAlign);
	if (end <= begin || (end - begin) > TRACKER_PAGE_SIZE) {
		return;
	}
	const uint64_t aligned_size = end - begin;
	for (auto& entry: m_hot_sync_ranges) {
		if (entry.addr == begin && entry.size == aligned_size) {
			if (entry.last_hit_epoch != m_writeback_epoch) {
				++entry.hits;
				entry.last_hit_epoch = m_writeback_epoch;
			}
			if (entry.hits >= min_hits) {
				entry.armed = true;
			}
			return;
		}
	}
	if (m_hot_sync_ranges.size() >= MaxHotSyncRanges) {
		std::erase_if(m_hot_sync_ranges, [this](const HotSyncRange& entry) {
			return m_writeback_epoch - entry.last_hit_epoch > HotSyncTtlEpochs;
		});
	}
	if (m_hot_sync_ranges.size() >= MaxHotSyncRanges) {
		auto victim = m_hot_sync_ranges.end();
		for (auto it = m_hot_sync_ranges.begin(); it != m_hot_sync_ranges.end(); ++it) {
			if (!it->armed &&
			    (victim == m_hot_sync_ranges.end() || it->last_hit_epoch < victim->last_hit_epoch)) {
				victim = it;
			}
		}
		if (victim == m_hot_sync_ranges.end()) {
			victim = std::ranges::min_element(m_hot_sync_ranges, {}, &HotSyncRange::last_hit_epoch);
		}
		m_hot_sync_ranges.erase(victim);
	}
	m_hot_sync_ranges.push_back(
	    {begin, aligned_size, UINT64_MAX, m_writeback_epoch, 1u, min_hits <= 1u});
}

void BufferCache::TouchHotSyncRange(uint64_t vaddr, uint64_t size) {
	if (m_hot_sync_ranges.empty() || !GuestGpu::IsGpuThread() || size == 0 ||
	    !(GuestRange {vaddr, size}.Valid())) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, HotSyncAlign);
	const auto end   = Common::AlignUp(vaddr + size, HotSyncAlign);
	if (end <= begin || (end - begin) > TRACKER_PAGE_SIZE) {
		return;
	}
	const uint64_t aligned_size = end - begin;
	for (auto& entry: m_hot_sync_ranges) {
		if (entry.addr == begin && entry.size == aligned_size) {
			entry.last_hit_epoch = m_writeback_epoch;
			return;
		}
	}
}

bool BufferCache::MaybeWriteBackHotSyncRanges(
    std::span<const std::pair<uint64_t, uint64_t>> written_ranges) {
	if (m_hot_sync_ranges.empty() || written_ranges.empty() || !m_scheduler.Active()) {
		return false;
	}
	bool any_match = false;
	for (size_t i = 0; i < m_hot_sync_ranges.size();) {
		const auto& entry = m_hot_sync_ranges[i];
		if (m_writeback_epoch - entry.last_hit_epoch > HotSyncTtlEpochs) {
			m_hot_sync_ranges.erase(m_hot_sync_ranges.begin() + static_cast<ptrdiff_t>(i));
			continue;
		}
		if (entry.armed && entry.last_flush_epoch != m_writeback_epoch) {
			for (const auto& [written_addr, written_size]: written_ranges) {
				if (written_size == 0 || !(GuestRange {written_addr, written_size}.Valid())) {
					continue;
				}
				if (entry.addr < written_addr + written_size &&
				    written_addr < entry.addr + entry.size) {
					any_match = true;
					break;
				}
			}
		}
		++i;
		if (any_match) {
			break;
		}
	}
	if (!any_match) {
		return false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	std::vector<size_t>                        matched_indices;
	for (size_t i = 0; i < m_hot_sync_ranges.size();) {
		auto& entry = m_hot_sync_ranges[i];
		if (m_writeback_epoch - entry.last_hit_epoch > HotSyncTtlEpochs) {
			m_hot_sync_ranges.erase(m_hot_sync_ranges.begin() + static_cast<ptrdiff_t>(i));
			continue;
		}
		if (entry.armed && entry.last_flush_epoch != m_writeback_epoch) {
			bool matched = false;
			for (const auto& [written_addr, written_size]: written_ranges) {
				if (written_size == 0 || !(GuestRange {written_addr, written_size}.Valid())) {
					continue;
				}
				const uint64_t written_end = written_addr + written_size;
				if (entry.addr < written_end && written_addr < entry.addr + entry.size) {
					matched = true;
					break;
				}
			}
			if (matched) {
				const auto page_begin = Common::AlignDown(entry.addr, TRACKER_PAGE_SIZE);
				const auto page_end   = Common::AlignUp(entry.addr + entry.size, TRACKER_PAGE_SIZE);
				runs.emplace_back(page_begin, page_end);
				matched_indices.push_back(i);
			}
		}
		++i;
	}
	if (runs.empty()) {
		return false;
	}
	std::ranges::sort(runs);
	std::vector<std::pair<uint64_t, uint64_t>> merged;
	merged.reserve(runs.size());
	for (const auto& [b, e]: runs) {
		if (!merged.empty() && b <= merged.back().second) {
			merged.back().second = std::max(merged.back().second, e);
		} else {
			merged.emplace_back(b, e);
		}
	}
	if (!WriteBackRunsAsync(merged)) {
		return false;
	}
	for (const size_t idx: matched_indices) {
		m_hot_sync_ranges[idx].last_flush_epoch = m_writeback_epoch;
	}
	m_scheduler.Flush();
	return true;
}

bool BufferCache::WriteBackHotBuffers() {
	if (m_hot_readback_blocks.empty() || !m_scheduler.Active()) {
		return false;
	}
	{
		std::shared_lock lock(m_gpu_modified_mutex);
		if (m_gpu_modified_ranges.Empty()) {
			return false;
		}
	}

	std::vector<std::pair<uint64_t, uint64_t>> hot_runs;
	hot_runs.reserve(m_hot_readback_blocks.size());
	for (auto it = m_hot_readback_blocks.begin(); it != m_hot_readback_blocks.end();) {
		if (m_writeback_epoch - it->second > HotBlockTtlEpochs) {
			it = m_hot_readback_blocks.erase(it);
			continue;
		}
		const auto block_begin = it->first;
		const auto block_end   = block_begin + HotBlockSize;
		if (!hot_runs.empty() && hot_runs.back().second == block_begin) {
			hot_runs.back().second = block_end;
		} else {
			hot_runs.emplace_back(block_begin, block_end);
		}
		++it;
	}
	if (hot_runs.empty()) {
		return false;
	}
	return WriteBackRunsAsync(hot_runs);
}

bool BufferCache::WriteBackRunsAsync(std::span<const std::pair<uint64_t, uint64_t>> hot_runs) {
	if (hot_runs.empty() || !m_scheduler.Active()) {
		return false;
	}
	{
		std::shared_lock lock(m_gpu_modified_mutex);
		if (m_gpu_modified_ranges.Empty()) {
			return false;
		}
	}

	struct PublishCopy {
		uint64_t guest_addr     = 0;
		uint64_t staging_offset = 0;
		uint64_t size           = 0;
	};

	auto& batches = m_wb_batches_scratch;
	for (auto& batch: batches) {
		Common::ReuseContainer(batch.copies);
	}
	Common::ReuseContainer(batches);
	auto&                                      run_ranges = m_wb_run_ranges_scratch;
	std::vector<PublishCopy>                   publish_copies;
	std::vector<std::pair<uint64_t, uint64_t>> downloaded_ranges;
	std::vector<GuestRange>                    watched_ranges;
	uint64_t                                   total_size     = 0;
	bool                                       budget_reached = false;

	for (const auto& [run_begin, run_end]: hot_runs) {
		if (budget_reached) {
			break;
		}
		m_scheduler.Context().DrainInflightSubpageWritesForRange(run_begin, run_end - run_begin);
		{
			std::shared_lock lock(m_gpu_modified_mutex);
			if (!m_gpu_modified_ranges.Intersects(run_begin, run_end - run_begin)) {
				continue;
			}
		}
		auto it = m_buffers.upper_bound(run_begin);
		if (it != m_buffers.begin()) {
			--it;
		}
		for (; it != m_buffers.end() && it->first < run_end && !budget_reached; ++it) {
			auto&      buffer    = m_slot_buffers[it->second];
			const auto buf_begin = buffer.CpuAddress();
			const auto buf_end   = buf_begin + buffer.Size();
			if (buf_end <= run_begin) {
				continue;
			}
			const auto seg_begin = std::max(run_begin, buf_begin);
			const auto seg_end   = std::min(run_end, buf_end);
			if (seg_begin >= seg_end) {
				continue;
			}
			m_memory_tracker.ForEachAsyncDownloadCandidate(
			    seg_begin, seg_end - seg_begin,
			    [&](uint64_t page_addr, uint64_t page_bytes) noexcept {
				    if (budget_reached) {
					    return;
				    }
				    run_ranges.clear();
				    uint64_t run_bytes = 0;
				    {
					    std::shared_lock lock(m_gpu_modified_mutex);
					    m_memory_tracker.ValidateGpuDirtyPages(
					        m_gpu_modified_ranges, page_addr, page_bytes,
					        "proactive buffer download");
					    m_gpu_modified_ranges.ForEachInRange(
					        page_addr, page_bytes, [&](uint64_t start, uint64_t end) {
						        const auto range_size = end - start;
						        run_ranges.emplace_back(start, range_size);
						        run_bytes += Common::AlignUp(range_size, 64);
					        });
				    }
				    if (run_ranges.empty()) {
					    return;
				    }
				    if (total_size + run_bytes > MaxProactiveDownloadPerFlush) {
					    if (total_size > 0) {
						    budget_reached = true;
					    }
					    return;
				    }
				    if (batches.empty() || batches.back().buffer != &buffer) {
					    batches.push_back({.buffer = &buffer});
				    }
				    auto& batch = batches.back();
				    for (const auto& [start, range_size]: run_ranges) {
					    const auto src_offset = start - buf_begin;
					    batch.min_src_offset  = std::min(batch.min_src_offset, src_offset);
					    batch.max_src_end     = std::max(batch.max_src_end, src_offset + range_size);
					    batch.copies.emplace_back(src_offset, total_size, range_size);
					    publish_copies.push_back({start, total_size, range_size});
					    downloaded_ranges.emplace_back(start, range_size);
					    total_size += Common::AlignUp(range_size, 64);
				    }
				    watched_ranges.push_back({page_addr, page_bytes});
			    });
		}
	}
	Common::ReuseContainer(run_ranges);
	if (batches.empty() || total_size == 0) {
		return false;
	}

	// Coalesce contiguous/overlapping watched ranges to minimize RegionManager locks and VirtualProtect calls.
	if (watched_ranges.size() > 1u) {
		std::sort(watched_ranges.begin(), watched_ranges.end(),
		          [](const GuestRange& a, const GuestRange& b) {
			          return a.address < b.address;
		          });
		size_t merged = 0;
		for (size_t i = 1; i < watched_ranges.size(); ++i) {
			if (watched_ranges[i].address <= watched_ranges[merged].End()) {
				const uint64_t new_end =
				    std::max(watched_ranges[merged].End(), watched_ranges[i].End());
				watched_ranges[merged].size = new_end - watched_ranges[merged].address;
			} else {
				watched_ranges[++merged] = watched_ranges[i];
			}
		}
		watched_ranges.resize(merged + 1u);
	}

	const auto [mapped, download_offset] = m_download_buffer.Map(total_size, 64, false);
	if (mapped == nullptr) {
		return false;
	}
	m_download_buffer.Commit();

	const auto tick  = m_scheduler.CurrentTick();
	const auto wb_id = ++m_next_write_back_id;
	uint64_t   min_address = UINT64_MAX;
	uint64_t   max_end     = 0;
	for (const auto& range: watched_ranges) {
		min_address = std::min(min_address, range.address);
		max_end     = std::max(max_end, range.End());
	}
	{
		std::scoped_lock lock(m_write_back_mutex);
		m_write_backs.push_back({wb_id, tick, min_address, max_end, watched_ranges});
		m_pending_write_backs.fetch_add(1, std::memory_order_release);
	}
	if (m_scheduler.Context().HasInflightSubpageWritesForRanges(watched_ranges)) {
		std::scoped_lock lock(m_write_back_mutex);
		EXIT_IF(m_write_backs.empty() || m_write_backs.back().id != wb_id);
		m_write_backs.pop_back();
		m_pending_write_backs.fetch_sub(1, std::memory_order_release);
		return false;
	}
	{
		std::unique_lock lock(m_gpu_modified_mutex);
		for (const auto& [start, range_size]: downloaded_ranges) {
			m_gpu_downloading_ranges.Add(start, range_size);
		}
		for (const auto& range: watched_ranges) {
			m_gpu_modified_ranges.Subtract(range.address, range.size);
		}
	}
	for (const auto& range: watched_ranges) {
		m_memory_tracker.BeginAsyncDownload(range.address, range.size);
		ForgetColorMetadataChecks(range.address, range.size);
	}

	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);

	auto& before_barriers = m_wb_before_barriers_scratch;
	Common::ReuseContainer(before_barriers);
	before_barriers.reserve(batches.size());
	for (auto& batch: batches) {
		for (auto& copy: batch.copies) {
			copy.dstOffset += download_offset;
		}
		before_barriers.push_back(vk::BufferMemoryBarrier2 {
		    .srcStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
		    .srcAccessMask       = vk::AccessFlagBits2::eMemoryRead |
		                           vk::AccessFlagBits2::eMemoryWrite,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eTransfer,
		    .dstAccessMask       = vk::AccessFlagBits2::eTransferRead,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = batch.buffer->Handle(),
		    .offset              = batch.min_src_offset,
		    .size                = batch.max_src_end - batch.min_src_offset,
		});
	}

	auto& command = m_scheduler.Current();
	if (m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	command.EndRendering();
	command.QueueBufferBarriers(before_barriers);
	const auto     native        = command.Handle();
	const uint64_t transfer_tick = m_scheduler.CurrentTick();
	for (const auto& batch: batches) {
		native.copyBuffer(batch.buffer->Handle(), m_download_buffer.Handle(),
		                  static_cast<uint32_t>(batch.copies.size()), batch.copies.data());
		batch.buffer->MarkGpuAccess(transfer_tick, vk::PipelineStageFlagBits2::eTransfer,
		                            m_scheduler.GetMasterSemaphore().WaitedTick());
	}

	auto& after_barriers = m_wb_after_barriers_scratch;
	Common::ReuseContainer(after_barriers);
	after_barriers.reserve(batches.size() + 1);
	after_barriers.push_back(vk::BufferMemoryBarrier2 {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eTransfer,
	    .srcAccessMask       = vk::AccessFlagBits2::eTransferWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands |
	                           vk::PipelineStageFlagBits2::eHost,
	    .dstAccessMask       = vk::AccessFlagBits2::eHostRead,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .buffer              = m_download_buffer.Handle(),
	    .offset              = download_offset,
	    .size                = total_size,
	});
	for (const auto& batch: batches) {
		after_barriers.push_back(vk::BufferMemoryBarrier2 {
		    .srcStageMask        = vk::PipelineStageFlagBits2::eTransfer,
		    .srcAccessMask       = vk::AccessFlagBits2::eTransferRead,
		    .dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands |
		                           vk::PipelineStageFlagBits2::eHost,
		    .dstAccessMask       = vk::AccessFlagBits2::eMemoryRead |
		                           vk::AccessFlagBits2::eMemoryWrite,
		    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		    .buffer              = batch.buffer->Handle(),
		    .offset              = batch.min_src_offset,
		    .size                = batch.max_src_end - batch.min_src_offset,
		});
	}
	command.QueueBufferBarriers(after_barriers);

	m_scheduler.DeferPriorityOperation(
	    [this, wb_id, mapped, download_offset, total_size,
	     publish_copies    = std::move(publish_copies),
	     downloaded_ranges = std::move(downloaded_ranges),
	     watched_ranges    = std::move(watched_ranges)] {
		    m_download_buffer.Invalidate(download_offset, total_size);
		    for (const auto& copy: publish_copies) {
			    Libs::LibKernel::Memory::WriteBackingDiff(copy.guest_addr,
			                                              mapped + copy.staging_offset, copy.size);
		    }
		    {
			    std::unique_lock lock(m_gpu_modified_mutex);
			    for (const auto& [start, range_size]: downloaded_ranges) {
				    m_gpu_downloading_ranges.Subtract(start, range_size);
			    }
		    }
		    for (const auto& range: watched_ranges) {
			    m_memory_tracker.FinishAsyncDownload(range.address, range.size);
		    }
		    {
			    std::scoped_lock lock(m_write_back_mutex);
			    EXIT_IF(m_write_backs.empty() || m_write_backs.front().id != wb_id);
			    m_write_backs.pop_front();
			    m_pending_write_backs.fetch_sub(1, std::memory_order_release);
		    }
	    });
	return true;
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.InvalidateRegion(
	    vaddr, size, [this, vaddr, size] { ReadMemory(vaddr, size, true); },
	    [this, vaddr, size] { (void)WaitWriteBack(vaddr, size); });
	QueueBdaSync(vaddr, size);
	if (size != 0 && size <= UINT64_MAX - vaddr) {
		const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
		if (end > begin) {
			m_scheduler.Context().NotifyRayTracingMemoryWrite(begin, end - begin);
		}
	}
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	m_scheduler.Context().GetGpu().SendCommandSync([this, vaddr, size, is_write] {
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		if (const auto wb_tick = WriteBackTick(vaddr, size); wb_tick != 0) {
			RecordHotReadbackRange(vaddr, size);
			m_scheduler.Wait(wb_tick);
			m_scheduler.WaitPriorityOperations(wb_tick);
		}
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		if (IsRegionGpuModified(vaddr, size)) {
			RecordHotReadbackRange(vaddr, size);
			const auto start =
			    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
			const auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size),
			                          buffer.CpuAddress() + buffer.Size());
			if (const auto win_wb_tick = WriteBackTick(start, end - start); win_wb_tick != 0) {
				m_scheduler.Wait(win_wb_tick);
				m_scheduler.WaitPriorityOperations(win_wb_tick);
			}
			if (IsRegionGpuModified(start, end - start) &&
			    DownloadBufferMemory<false>(buffer, start, end - start)) {
				m_scheduler.Context().DrainInflightSubpageWritesForRange(start, end - start);
				m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
			}
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			QueueBdaSync(vaddr, size);
		}
	});
}

void BufferCache::ReadMemoryExactPages(uint64_t vaddr, uint64_t size) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	m_scheduler.Context().GetGpu().SendCommandSync([this, vaddr, size] {
		auto&      buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		const auto start =
		    std::max(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), buffer.CpuAddress());
		const auto end = std::min(Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE),
		                          buffer.CpuAddress() + buffer.Size());
		if (const auto wb_tick = WriteBackTick(start, end - start); wb_tick != 0) {
			RecordHotReadbackRange(start, end - start);
			m_scheduler.Wait(wb_tick);
			m_scheduler.WaitPriorityOperations(wb_tick);
		}
		if (IsRegionGpuModified(start, end - start)) {
			RecordHotReadbackRange(start, end - start);
			if (DownloadBufferMemory<false>(buffer, start, end - start)) {
				m_scheduler.Context().DrainInflightSubpageWritesForRange(start, end - start);
				m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
			}
		}
		if (HasGpuDirtyBytes(vaddr, size)) {
			const auto tick = m_scheduler.CurrentTick();
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
		}
	});
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	m_memory_tracker.InvalidateHotHashes(overlap.begin, overlap.end - overlap.begin);
	return id;
}

bool BufferCache::ShouldSweepHotBdaPages() const noexcept {
	return m_last_hot_bda_synced_epoch != m_hot_bda_sync_epoch &&
	       m_memory_tracker.HasHotCpuPages();
}

void BufferCache::OnUnmapMemory(uint64_t vaddr, uint64_t size) {
	m_memory_tracker.EvictHotPages(vaddr, size);
}

void BufferCache::ProcessHotSliceWithDedup(Buffer* buffer, uint64_t address, uint64_t bytes,
                                           uint64_t now_ms, uint32_t sync_epoch,
                                           RangeSet*                    pending_subpage,
                                           std::vector<BufferUpload>&   uploads,
                                           std::vector<vk::BufferCopy>& copies,
                                           uint64_t&                    total_size) {
	if (bytes == 0) {
		return;
	}
	static constexpr uint32_t kFallbackNone = UINT32_MAX;
	static constexpr uint32_t kFallbackSkip = UINT32_MAX - 1u;

	const uint64_t end        = address + bytes;
	const size_t   page_count = static_cast<size_t>((bytes + TRACKER_PAGE_SIZE - 1u) /
	                                                TRACKER_PAGE_SIZE);
	m_hot_hashes_scratch.clear();
	m_hot_direct_ptrs_scratch.clear();
	m_hot_fallback_scratch.clear();
	m_hot_fallback_offsets_scratch.clear();
	m_hot_changed_indices_scratch.clear();
	m_hot_hashes_scratch.reserve(page_count);
	m_hot_direct_ptrs_scratch.reserve(page_count);
	m_hot_fallback_offsets_scratch.reserve(page_count);

	// Pass 1: zero-copy XXH3_64bits directly from permanent RW guest backing store (16 KiB cached).
	uint64_t cached_lo      = 0;
	uint64_t cached_hi      = 0;
	uint64_t cached_backing = 0;
	for (uint64_t p = address; p < end; p += TRACKER_PAGE_SIZE) {
		const uint64_t chunk = std::min<uint64_t>(TRACKER_PAGE_SIZE, end - p);
		if (chunk == TRACKER_PAGE_SIZE &&
		    ((p >= cached_lo && p + TRACKER_PAGE_SIZE <= cached_hi) ||
		     (LibKernel::Memory::TryGetBackingPage(p, cached_lo, cached_hi, cached_backing) &&
		      p >= cached_lo && p + TRACKER_PAGE_SIZE <= cached_hi))) {
			const auto* ptr = reinterpret_cast<const uint8_t*>(cached_backing + (p - cached_lo));
			m_hot_hashes_scratch.push_back(XXH3_64bits(ptr, TRACKER_PAGE_SIZE));
			m_hot_direct_ptrs_scratch.push_back(ptr);
			m_hot_fallback_offsets_scratch.push_back(kFallbackNone);
			continue;
		}
		const uint32_t fb_off = static_cast<uint32_t>(m_hot_fallback_scratch.size());
		m_hot_fallback_scratch.resize(static_cast<size_t>(fb_off) + TRACKER_PAGE_SIZE);
		uint8_t* dst = m_hot_fallback_scratch.data() + fb_off;
		if (!LibKernel::Memory::CopySparseMemory(p, dst, chunk)) {
			m_hot_fallback_scratch.resize(fb_off);
			m_hot_hashes_scratch.push_back(0);
			m_hot_direct_ptrs_scratch.push_back(nullptr);
			m_hot_fallback_offsets_scratch.push_back(kFallbackSkip);
			continue;
		}
		if (chunk < TRACKER_PAGE_SIZE) {
			std::memset(dst + chunk, 0, TRACKER_PAGE_SIZE - chunk);
		}
		m_hot_hashes_scratch.push_back(XXH3_64bits(dst, TRACKER_PAGE_SIZE));
		m_hot_direct_ptrs_scratch.push_back(nullptr);
		m_hot_fallback_offsets_scratch.push_back(fb_off);
	}

	// Pass 2: single batched region-lock check/update for the entire contiguous slice.
	m_memory_tracker.FilterAndUpdateHotSliceHashes(address, m_hot_hashes_scratch, now_ms,
	                                               sync_epoch, m_hot_changed_indices_scratch);

	// Pass 3: snapshot + coalesce ONLY pages whose content actually changed.
	for (const uint32_t idx: m_hot_changed_indices_scratch) {
		const uint32_t fb_off = m_hot_fallback_offsets_scratch[idx];
		if (fb_off == kFallbackSkip) {
			continue;
		}
		const uint64_t p     = address + static_cast<uint64_t>(idx) * TRACKER_PAGE_SIZE;
		const uint64_t chunk = std::min<uint64_t>(TRACKER_PAGE_SIZE, end - p);
		const uint64_t snap_offset = m_hot_snapshot_scratch.size();
		m_hot_snapshot_scratch.resize(static_cast<size_t>(snap_offset + chunk));
		uint8_t* snap_dst = m_hot_snapshot_scratch.data() + snap_offset;
		if (const uint8_t* direct_ptr = m_hot_direct_ptrs_scratch[idx]; direct_ptr != nullptr) {
			std::memcpy(snap_dst, direct_ptr, static_cast<size_t>(chunk));
			const uint64_t snap_h = XXH3_64bits(snap_dst, TRACKER_PAGE_SIZE);
			if (snap_h != m_hot_hashes_scratch[idx]) {
				m_memory_tracker.UpdateHotHashIfHot(p, snap_h, now_ms, sync_epoch);
			}
		} else {
			std::memcpy(snap_dst, m_hot_fallback_scratch.data() + fb_off,
			            static_cast<size_t>(chunk));
		}
		if (pending_subpage != nullptr && !pending_subpage->Empty() &&
		    pending_subpage->Intersects(p, chunk)) {
			ForgetColorMetadataChecks(p, chunk);
			pending_subpage->Subtract(p, chunk);
		}
		const uint64_t dst_offset = buffer->Offset(p);
		if (!uploads.empty() && uploads.back().buffer == buffer && !copies.empty() &&
		    !m_upload_snapshot_offsets_scratch.empty() &&
		    m_upload_snapshot_offsets_scratch.back() != UINT64_MAX &&
		    copies.back().dstOffset + copies.back().size == dst_offset &&
		    m_upload_snapshot_offsets_scratch.back() + copies.back().size == snap_offset) {
			copies.back().size += chunk;
			total_size += chunk;
			continue;
		}
		if (uploads.empty() || uploads.back().buffer != buffer) {
			uploads.push_back({buffer, 0});
		}
		copies.emplace_back(total_size, dst_offset, chunk);
		m_upload_snapshot_offsets_scratch.push_back(snap_offset);
		uploads.back().end = copies.size();
		total_size += chunk;
	}
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer, bool known_cpu_clean) {
	if (!is_written && known_cpu_clean) {
		if (is_texel_buffer) {
			const bool synced = SynchronizeBufferFromImage(buffer, vaddr, size);
			if (synced) {
				m_memory_tracker.InvalidateHotHashes(vaddr, size);
			}
			return synced;
		}
		return false;
	}
	auto&    copies     = m_upload_copies_scratch;
	uint64_t total_size = 0;
	copies.clear();
	if (is_written) {
		const auto on_range = [&](uint64_t address, uint64_t bytes) noexcept {
			copies.emplace_back(total_size, buffer.Offset(address), bytes);
			total_size += bytes;
		};
		m_memory_tracker.ForEachGpuWriteUploadRange(
		    vaddr, size, on_range, [&]() noexcept {
			    const BufferUpload upload {&buffer, copies.size()};
			    UploadCopies({&upload, 1}, copies, total_size, true);
		    });
	} else {
		auto& uploads = m_uploads_scratch;
		uploads.clear();
		m_pending_hot_slices_scratch.clear();
		m_hot_snapshot_scratch.clear();
		m_upload_snapshot_offsets_scratch.clear();
		const uint64_t now_ms     = HotWatchConfig::Get().Enabled() ? TrackerNowMs() : 0u;
		const uint32_t sync_epoch = m_hot_bda_sync_epoch;
		m_memory_tracker.ForEachReadUploadRange(
		    vaddr, size, now_ms,
		    [&](uint64_t address, uint64_t bytes, bool is_hot) noexcept {
			    if (is_hot) {
				    m_pending_hot_slices_scratch.push_back({&buffer, address, bytes});
				    return;
			    }
			    if (uploads.empty() || uploads.back().buffer != &buffer) {
				    uploads.push_back({&buffer, 0});
			    }
			    copies.emplace_back(total_size, buffer.Offset(address), bytes);
			    m_upload_snapshot_offsets_scratch.push_back(UINT64_MAX);
			    uploads.back().end = copies.size();
			    total_size += bytes;
		    },
		    [&]() noexcept {
			    for (const auto& slice: m_pending_hot_slices_scratch) {
				    ProcessHotSliceWithDedup(slice.buffer, slice.address, slice.bytes, now_ms,
				                             sync_epoch, nullptr, uploads, copies, total_size);
			    }
			    UploadCopies(uploads, copies, total_size, false, m_upload_snapshot_offsets_scratch,
			                 m_hot_snapshot_scratch);
		    },
		    sync_epoch);
	}
	if (is_written && total_size != 0) {
		TouchHotReadbackRange(vaddr, size);
	}
	if (is_texel_buffer && !is_written) {
		const bool synced = SynchronizeBufferFromImage(buffer, vaddr, size);
		if (synced) {
			m_memory_tracker.InvalidateHotHashes(vaddr, size);
		}
		return synced;
	}
	return false;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size,
                               bool from_backing, std::span<const uint64_t> snapshot_offsets,
                               std::span<const uint8_t> snapshot_bytes) {
	if (copies.empty()) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (size_t i = first; i < upload.end; ++i) {
				    auto& copy = copies[i];
				    if (i < snapshot_offsets.size() && snapshot_offsets[i] != UINT64_MAX) {
					    std::memcpy(mapped + copy.srcOffset,
					                snapshot_bytes.data() + snapshot_offsets[i], copy.size);
				    } else {
					    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
					    const bool copied =
					        from_backing
					            ? LibKernel::Memory::TryReadSparseBacking(
					                  address, mapped + copy.srcOffset, copy.size)
					            : LibKernel::Memory::CopySparseMemory(
					                  address, mapped + copy.srcOffset, copy.size);
					    if (!copied) {
						    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
					    }
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	auto& command = m_scheduler.Current();
	if (m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	command.EndRendering();
	const uint64_t current_tick = m_scheduler.CurrentTick();
	const uint64_t waited_tick  = m_scheduler.GetMasterSemaphore().WaitedTick();
	const bool     bda_active   = m_bda_access_tick > waited_tick;
	auto&          before_barriers = m_upload_before_barriers_scratch;
	auto&          after_barriers  = m_upload_after_barriers_scratch;
	Common::ReuseContainer(before_barriers);
	Common::ReuseContainer(after_barriers);
	before_barriers.reserve(uploads.size());
	after_barriers.reserve(uploads.size());
	{
		size_t first = 0;
		for (const auto& upload: uploads) {
			uint64_t min_offset = UINT64_MAX;
			uint64_t max_end    = 0;
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				min_offset = std::min(min_offset, copy.dstOffset);
				max_end    = std::max(max_end, copy.dstOffset + copy.size);
			}
			first = upload.end;
			if (min_offset >= max_end) {
				continue;
			}
			const auto handle = upload.buffer->Handle();
			vk::PipelineStageFlags2 prior_stages {};
			if (upload.buffer->gpu_access_tick > waited_tick) {
				prior_stages |= upload.buffer->gpu_access_stages;
			}
			if (bda_active) {
				prior_stages |= m_bda_access_stages;
			}
			if (prior_stages) {
				bool merged = false;
				for (auto& barrier: before_barriers) {
					if (barrier.buffer == handle) {
						const uint64_t merged_begin = std::min(barrier.offset, min_offset);
						const uint64_t merged_end   = std::max(barrier.offset + barrier.size, max_end);
						barrier.offset              = merged_begin;
						barrier.size                = merged_end - merged_begin;
						barrier.srcStageMask |= prior_stages;
						merged = true;
						break;
					}
				}
				if (!merged) {
					before_barriers.push_back(vk::BufferMemoryBarrier2 {
					    .srcStageMask        = prior_stages,
					    .srcAccessMask       = vk::AccessFlagBits2::eMemoryRead |
					                           vk::AccessFlagBits2::eMemoryWrite,
					    .dstStageMask        = vk::PipelineStageFlagBits2::eTransfer,
					    .dstAccessMask       = vk::AccessFlagBits2::eTransferWrite,
					    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
					    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
					    .buffer              = handle,
					    .offset              = min_offset,
					    .size                = max_end - min_offset,
					});
				}
			}
			bool after_merged = false;
			for (auto& barrier: after_barriers) {
				if (barrier.buffer == handle) {
					const uint64_t merged_begin = std::min(barrier.offset, min_offset);
					const uint64_t merged_end   = std::max(barrier.offset + barrier.size, max_end);
					barrier.offset              = merged_begin;
					barrier.size                = merged_end - merged_begin;
					after_merged                = true;
					break;
				}
			}
			if (!after_merged) {
				after_barriers.push_back(vk::BufferMemoryBarrier2 {
				    .srcStageMask        = vk::PipelineStageFlagBits2::eTransfer,
				    .srcAccessMask       = vk::AccessFlagBits2::eTransferWrite,
				    .dstStageMask        = vk::PipelineStageFlagBits2::eAllCommands,
				    .dstAccessMask       = vk::AccessFlagBits2::eMemoryRead |
				                           vk::AccessFlagBits2::eMemoryWrite,
				    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
				    .buffer              = handle,
				    .offset              = min_offset,
				    .size                = max_end - min_offset,
				});
			}
		}
	}
	if (!before_barriers.empty()) {
		command.QueueBufferBarriers(before_barriers);
	}
	const auto native = command.Handle();
	size_t     first  = 0;
	for (const auto& upload: uploads) {
		native.copyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		upload.buffer->MarkGpuAccess(current_tick, vk::PipelineStageFlagBits2::eTransfer,
		                             waited_tick);
		if (m_scheduler.Context().MayOverlapRayTracing(upload.buffer->CpuAddress(),
		                                               upload.buffer->Size())) {
			for (const auto& copy: copies.subspan(first, upload.end - first)) {
				m_scheduler.Context().NotifyRayTracingMemoryWrite(
				    upload.buffer->CpuAddress() + copy.dstOffset, copy.size);
			}
		}
		first = upload.end;
	}
	if (!after_barriers.empty()) {
		command.QueueBufferBarriers(after_barriers);
	}
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id,
                                                       vk::PipelineStageFlags2 access_stages) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));

	bool known_cpu_clean = false;
	if (!is_written) {
		const auto dirty = m_memory_tracker.QueryRegionDirtyState(vaddr, size);
		known_cpu_clean  = !dirty.cpu_modified;
		if (size <= CACHING_PAGESIZE && !dirty.gpu_modified && !dirty.gpu_writeback &&
		    dirty.cpu_modified) {
			// Within one draw window the guest has no signal to rewrite the range. A copy made in this
			// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
			// fresh copy, even if the draw's preparation submits the tick.
			auto& copy =
			    m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
			const auto tick = m_scheduler.CurrentTick();
			if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
			    copy.tick == tick &&
			    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
				return {&m_stream_buffer, copy.offset};
			}
			const auto alignment = std::max<uint64_t>(
			    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
			auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
			if (mapped != nullptr) {
				if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
					EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				}
				m_stream_buffer.Commit();
				copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
				return {&m_stream_buffer, offset};
			}
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	FlushPendingSubpageWrites(vaddr, size);
	if (is_written) {
		{
			std::unique_lock lock(m_gpu_modified_mutex);
			m_gpu_modified_ranges.Add(vaddr, size);
		}
		ShaderRecompiler::IR::InvalidateSrtCleanBackingRange(vaddr, size);
		ForgetColorMetadataChecks(vaddr, size);
		m_scheduler.Context().NotifyRayTracingMemoryWrite(vaddr, size);
	}
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer, known_cpu_clean);
	buffer.MarkGpuAccess(m_scheduler.CurrentTick(), access_stages,
	                     m_scheduler.GetMasterSemaphore().WaitedTick());
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			FlushPendingSubpageWrites(vaddr, size);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			buffer.MarkGpuAccess(m_scheduler.CurrentTick(),
			                     vk::PipelineStageFlagBits2::eTransfer |
			                         vk::PipelineStageFlagBits2::eComputeShader,
			                     m_scheduler.GetMasterSemaphore().WaitedTick());
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size) || m_memory_tracker.IsRegionGpuWriteBack(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

bool BufferCache::CanStageImageFromHostBacking(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
	const uint64_t end = vaddr + size;
	auto           it  = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() > vaddr) {
			return false;
		}
	}
	return !IsRegionGpuModified(vaddr, size) && !m_memory_tracker.IsRegionGpuWriteBack(vaddr, size) &&
	       !HasGpuDirtyBytes(vaddr, size);
}

std::pair<Buffer*, uint64_t> BufferCache::StageCpuImageData(std::span<const uint8_t> data) {
	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, data.size(), 16,
	                    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t) {
		                    std::memcpy(mapped, data.data(), data.size());
	                    });
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	(void)m_texture_cache.ClearMeta(vaddr);
	if (!IsRegionGpuModified(vaddr, size) && !m_memory_tracker.IsRegionGpuWriteBack(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		return;
	}

	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true, {},
	                                      vk::PipelineStageFlagBits2::eTransfer);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::WriteData(uint64_t vaddr, const void* source, uint64_t size) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || source == nullptr);
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true, {},
	                                      vk::PipelineStageFlagBits2::eTransfer);
	(void)dst_offset;
	WriteDataBuffer(*dst, vaddr, source, size);
}

void BufferCache::WriteRegisteredBuffers(uint64_t vaddr, const void* source, uint64_t size) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || source == nullptr);
	DiscardPendingSubpageWrites(vaddr, size);
	const auto* bytes = static_cast<const uint8_t*>(source);
	const auto  end   = vaddr + size;
	auto        it    = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		auto&      buffer    = m_slot_buffers[it->second];
		const auto buf_begin = buffer.CpuAddress();
		const auto buf_end   = buf_begin + buffer.Size();
		if (buf_end <= vaddr) {
			continue;
		}
		const auto seg_begin = std::max(vaddr, buf_begin);
		const auto seg_end   = std::min(end, buf_end);
		TouchBuffer(buffer);
		WriteDataBuffer(buffer, seg_begin, bytes + (seg_begin - vaddr), seg_end - seg_begin);
		m_memory_tracker.InvalidateHotHashes(seg_begin, seg_end - seg_begin);
		m_scheduler.Context().NotifyRayTracingMemoryWrite(seg_begin, seg_end - seg_begin);
	}
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) &&
	    !m_memory_tracker.IsRegionGpuWriteBack(dst_vaddr, size) &&
	    !m_memory_tracker.IsRegionGpuWriteBack(src_vaddr, size) &&
	    !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		m_scheduler.Context().NotifyRayTracingMemoryWrite(dst_vaddr, size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory
	                             ? ObtainBuffer(src_vaddr, size, false, true, src_id,
	                                            vk::PipelineStageFlagBits2::eTransfer)
	                             : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory
	                             ? ObtainBuffer(dst_vaddr, size, true, true, dst_id,
	                                            vk::PipelineStageFlagBits2::eTransfer)
	                             : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
			m_checked_color_metadata_mask |= static_cast<uint8_t>(1u << slot);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	uint8_t mask = m_checked_color_metadata_mask;
	if (mask == 0) {
		return;
	}
	while (mask != 0) {
		const uint32_t slot = static_cast<uint32_t>(std::countr_zero(mask));
		mask &= static_cast<uint8_t>(mask - 1u);
		auto& checked = m_checked_color_metadata[slot];
		checked.Subtract(vaddr, size);
		if (checked.Empty()) {
			m_checked_color_metadata_mask &= static_cast<uint8_t>(~(1u << slot));
		}
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

bool BufferCache::IsRegionHotCpuTracked(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionHotCpuTracked(vaddr, size);
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	std::shared_lock lock(m_gpu_modified_mutex);
	return m_gpu_modified_ranges.Intersects(vaddr, size) ||
	       m_gpu_downloading_ranges.Intersects(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	std::shared_lock lock(m_gpu_modified_mutex);
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::FindCleanRange(uint64_t vaddr, uint64_t size, uint64_t bound_lo,
                                 uint64_t bound_hi, uint64_t& out_lo, uint64_t& out_hi) const {
	std::shared_lock lock(m_gpu_modified_mutex);
	if (!m_gpu_modified_ranges.FindGapContaining(vaddr, size, bound_lo, bound_hi, out_lo, out_hi)) {
		return false;
	}
	if (!m_gpu_downloading_ranges.Empty()) {
		return m_gpu_downloading_ranges.FindGapContaining(vaddr, size, out_lo, out_hi, out_lo,
		                                                  out_hi);
	}
	return true;
}

bool BufferCache::TryReadCleanSubpage(uint64_t vaddr, void* data, uint64_t size) const {
	std::shared_lock lock(m_gpu_modified_mutex);
	if (m_gpu_modified_ranges.Intersects(vaddr, size) ||
	    m_gpu_downloading_ranges.Intersects(vaddr, size)) {
		return false;
	}
	return LibKernel::Memory::TryReadBacking(vaddr, data, size);
}

void BufferCache::RefreshPendingSubpageBounds() noexcept {
	m_has_pending_subpage_writes = !m_pending_subpage_writes.Empty();
	m_pending_subpage_min        = m_pending_subpage_writes.MinAddress();
	m_pending_subpage_max        = m_pending_subpage_writes.MaxEnd();
}

bool BufferCache::WriteCleanSubpageOnGpuThread(uint64_t vaddr, const void* data, uint64_t size) {
	if (HasGpuDirtyBytes(vaddr, size)) {
		return false;
	}
	if (!LibKernel::Memory::TryWriteBacked(vaddr, data, size)) {
		return false;
	}
	m_pending_subpage_writes.Add(vaddr, size);
	RefreshPendingSubpageBounds();
	return true;
}

void BufferCache::DiscardPendingSubpageWrites(uint64_t vaddr, uint64_t size) {
	if (!m_has_pending_subpage_writes) {
		return;
	}
	m_pending_subpage_writes.Subtract(vaddr, size);
	RefreshPendingSubpageBounds();
}

void BufferCache::UploadSubpageWrites(const RangeSet& pending) {
	if (pending.Empty()) {
		return;
	}
	auto&    copies     = m_upload_copies_scratch;
	auto&    uploads    = m_uploads_scratch;
	uint64_t total_size = 0;
	copies.clear();
	uploads.clear();
	pending.ForEach([&](uint64_t start, uint64_t finish) {
		ForgetColorMetadataChecks(start, finish - start);
		auto it = m_buffers.upper_bound(start);
		if (it != m_buffers.begin()) {
			--it;
		}
		for (; it != m_buffers.end() && it->first < finish; ++it) {
			auto&      buffer = m_slot_buffers[it->second];
			const auto first  = std::max(buffer.CpuAddress(), start);
			const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
			if (first < last) {
				TouchBuffer(buffer);
				if (uploads.empty() || uploads.back().buffer != &buffer) {
					uploads.push_back({&buffer, 0});
				}
				copies.emplace_back(total_size, buffer.Offset(first), last - first);
				uploads.back().end = copies.size();
				total_size += last - first;
			}
		}
	});
	UploadCopies(uploads, copies, total_size, true);
}

void BufferCache::FlushPendingSubpageWrites() {
	if (!m_has_pending_subpage_writes) {
		return;
	}
	m_has_pending_subpage_writes = false;
	m_pending_subpage_min        = UINT64_MAX;
	m_pending_subpage_max        = 0;
	const auto pending           = std::exchange(m_pending_subpage_writes, {});
	UploadSubpageWrites(pending);
}

void BufferCache::FlushPendingSubpageWrites(uint64_t vaddr, uint64_t size) {
	if (!m_has_pending_subpage_writes || size == 0 || vaddr >= m_pending_subpage_max ||
	    vaddr + size <= m_pending_subpage_min) {
		return;
	}
	if (!m_pending_subpage_writes.Intersects(vaddr, size)) {
		return;
	}
	RangeSet matched;
	m_pending_subpage_writes.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) {
		matched.Add(begin, end - begin);
	});
	m_pending_subpage_writes.Subtract(vaddr, size);
	RefreshPendingSubpageBounds();
	UploadSubpageWrites(matched);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::RunGarbageCollector() {
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		if (const auto wb_tick = WriteBackTick(buffer.CpuAddress(), buffer.Size()); wb_tick != 0) {
			if (!aggressive) {
				return false;
			}
			m_scheduler.Wait(wb_tick);
			m_scheduler.WaitPriorityOperations(wb_tick);
		}
		{
			std::shared_lock lock(m_gpu_modified_mutex);
			m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
			                                           buffer.Size(), "garbage collection");
		}
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			m_memory_tracker.EvictHotPages(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.EvictHotPages(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Add(begin, end - begin);
	m_bda_sync_pending.store(true, std::memory_order_release);
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	const auto queued = [this] {
		std::lock_guard lock(m_bda_sync_mutex);
		m_bda_sync_pending.store(false, std::memory_order_relaxed);
		return std::exchange(m_bda_sync, {});
	}();
	RangeSet pending;
	if (m_has_pending_subpage_writes) {
		m_has_pending_subpage_writes = false;
		m_pending_subpage_min        = UINT64_MAX;
		m_pending_subpage_max        = 0;
		pending                      = std::exchange(m_pending_subpage_writes, {});
	}
	const bool do_hot_sweep = ShouldSweepHotBdaPages();
	if (queued.Empty() && pending.Empty() && !do_hot_sweep) {
		return;
	}
	auto&          copies     = m_upload_copies_scratch;
	auto&          uploads    = m_uploads_scratch;
	uint64_t       total_size = 0;
	const uint64_t now_ms     = HotWatchConfig::Get().Enabled() ? TrackerNowMs() : 0u;
	copies.clear();
	uploads.clear();
	m_pending_hot_slices_scratch.clear();
	m_hot_snapshot_scratch.clear();
	m_upload_snapshot_offsets_scratch.clear();

	const auto append_cold_range = [&](Buffer* buffer, uint64_t address, uint64_t bytes) noexcept {
		if (!pending.Empty() && pending.Intersects(address, bytes)) {
			ForgetColorMetadataChecks(address, bytes);
			pending.Subtract(address, bytes);
		}
		if (uploads.empty() || uploads.back().buffer != buffer) {
			uploads.push_back({buffer, 0});
		}
		copies.emplace_back(total_size, buffer->Offset(address), bytes);
		m_upload_snapshot_offsets_scratch.push_back(UINT64_MAX);
		uploads.back().end = copies.size();
		total_size += bytes;
	};

	Buffer*    cached_buffer = nullptr;
	const auto for_each_mapped_buffer = [&](uint64_t begin, uint64_t bytes, const auto& fn) {
		mapped.ForEachInRange(begin, bytes, [&](uint64_t start, uint64_t finish) {
			const uint64_t len = finish - start;
			if (cached_buffer != nullptr && cached_buffer->IsInBounds(start, len)) {
				fn(cached_buffer, start, len);
				return;
			}
			if (const auto* owner = m_page_table.Find(start >> PageTable::kPageBits);
			    owner != nullptr && *owner) {
				auto& buffer = m_slot_buffers[*owner];
				if (buffer.IsInBounds(start, len)) {
					cached_buffer = &buffer;
					fn(&buffer, start, len);
					return;
				}
			}
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last) {
					cached_buffer = &buffer;
					fn(&buffer, first, last - first);
				}
			}
		});
	};

	if (!queued.Empty()) {
		auto& sync_ranges  = m_bda_sync_ranges_scratch;
		auto& sync_buffers = m_bda_sync_buffers_scratch;
		sync_ranges.clear();
		sync_buffers.clear();
		queued.ForEach([&](uint64_t begin, uint64_t end) {
			for_each_mapped_buffer(begin, end - begin,
			                       [&](Buffer* buffer, uint64_t start, uint64_t len) {
				                       sync_ranges.emplace_back(start, len);
				                       sync_buffers.push_back(buffer);
			                       });
		});
		if (!sync_ranges.empty()) {
			// Reads follow every range's protection; a write in between re-queues its page.
			m_memory_tracker.ForEachCpuUploadSlicesHot(
			    sync_ranges, now_ms,
			    [&](size_t slice_index, uint64_t address, uint64_t bytes, bool is_hot) noexcept {
				    auto* buffer = sync_buffers[slice_index];
				    if (is_hot) {
					    // If do_hot_sweep is true, ForEachHotCpuPage below visits all hot pages.
					    if (!do_hot_sweep) {
						    m_pending_hot_slices_scratch.push_back({buffer, address, bytes});
					    }
					    return;
				    }
				    append_cold_range(buffer, address, bytes);
			    });
		}
	}
	const uint32_t sync_epoch = m_hot_bda_sync_epoch;
	for (const auto& slice: m_pending_hot_slices_scratch) {
		ProcessHotSliceWithDedup(slice.buffer, slice.address, slice.bytes, now_ms, sync_epoch,
		                         &pending, uploads, copies, total_size);
	}
	if (do_hot_sweep) {
		m_last_hot_bda_synced_epoch = sync_epoch;
		m_memory_tracker.ForEachHotCpuPage(
		    now_ms, sync_epoch,
		    [&](uint64_t address, uint64_t bytes) {
			    for_each_mapped_buffer(address, bytes,
			                           [&](Buffer* buffer, uint64_t start, uint64_t len) {
				                           ProcessHotSliceWithDedup(buffer, start, len, now_ms,
				                                                    sync_epoch, &pending, uploads,
				                                                    copies, total_size);
			                           });
		    },
		    [&](uint64_t address, uint64_t bytes) {
			    for_each_mapped_buffer(address, bytes,
			                           [&](Buffer* buffer, uint64_t start, uint64_t len) {
				                           append_cold_range(buffer, start, len);
			                           });
		    });
	}
	if (!pending.Empty()) {
		pending.ForEach([&](uint64_t start, uint64_t finish) {
			ForgetColorMetadataChecks(start, finish - start);
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last) {
					TouchBuffer(buffer);
					if (uploads.empty() || uploads.back().buffer != &buffer) {
						uploads.push_back({&buffer, 0});
					}
					copies.emplace_back(total_size, buffer.Offset(first), last - first);
					m_upload_snapshot_offsets_scratch.push_back(UINT64_MAX);
					uploads.back().end = copies.size();
					total_size += last - first;
				}
			}
		});
	}
	UploadCopies(uploads, copies, total_size, false, m_upload_snapshot_offsets_scratch,
	             m_hot_snapshot_scratch);
}

} // namespace Libs::Graphics
