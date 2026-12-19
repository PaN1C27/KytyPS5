#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <array>
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS   = 14;
	static constexpr uint64_t CACHING_PAGESIZE   = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES   = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE = CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false);
	void                   ReadMemoryExactPages(uint64_t vaddr, uint64_t size);
	// Ends the draw window, whose draws share the stream copies of CPU-written ranges.
	void                   EndDrawWindow() noexcept { m_draw_window++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	[[nodiscard]] bool     IsPageCached(uint64_t vaddr) const noexcept {
		const auto* id = m_page_table.Find(vaddr >> PageTable::kPageBits);
		return id != nullptr && *id && !m_slot_buffers[*id].is_deleted;
	}
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(
	    uint64_t vaddr, uint64_t size, bool is_written, bool is_texel_buffer = false,
	    BufferId id = {},
	    vk::PipelineStageFlags2 access_stages = vk::PipelineStageFlagBits2::eAllCommands);
	void MarkBdaAccess(vk::PipelineStageFlags2 stages) noexcept;
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool                         CanStageImageFromHostBacking(uint64_t vaddr,
	                                                                        uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> StageCpuImageData(std::span<const uint8_t> data);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	void WriteData(uint64_t vaddr, const void* source, uint64_t size);
	void WriteRegisteredBuffers(uint64_t vaddr, const void* source, uint64_t size);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	template <typename Func>
	void ForEachGpuDirtyRange(uint64_t vaddr, uint64_t size, Func&& func) const {
		std::shared_lock lock(m_gpu_modified_mutex);
		m_gpu_modified_ranges.ForEachInRange(vaddr, size, func);
		if (!m_gpu_downloading_ranges.Empty()) {
			m_gpu_downloading_ranges.ForEachInRange(vaddr, size, func);
		}
	}
	[[nodiscard]] bool FindCleanRange(uint64_t vaddr, uint64_t size, uint64_t bound_lo,
	                                  uint64_t bound_hi, uint64_t& out_lo,
	                                  uint64_t& out_hi) const;
	// Thread-safe clean sub-page read; GPU-thread-serialized clean sub-page write.
	[[nodiscard]] bool TryReadCleanSubpage(uint64_t vaddr, void* data, uint64_t size) const;
	[[nodiscard]] bool WriteCleanSubpageOnGpuThread(uint64_t vaddr, const void* data,
	                                                uint64_t size);
	void               FlushPendingSubpageWrites();
	void               FlushPendingSubpageWrites(uint64_t vaddr, uint64_t size);
	void               DiscardPendingSubpageWrites(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasPendingBdaSync() const noexcept {
		return m_bda_sync_pending.load(std::memory_order_acquire) || m_has_pending_subpage_writes ||
		       (m_last_hot_bda_synced_epoch != m_hot_bda_sync_epoch &&
		        m_memory_tracker.HasHotCpuPages());
	}
	void MarkHotBdaSyncNeeded() noexcept {
		if (++m_hot_bda_sync_epoch == 0u) {
			m_hot_bda_sync_epoch = 1u;
		}
	}
	void               OnUnmapMemory(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionHotCpuTracked(uint64_t vaddr, uint64_t size);
	// The tick of the latest async buffer write-back pending over the range's pages, or 0.
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size) const;
	bool                   WaitWriteBack(uint64_t address, uint64_t size);
	// Proactively records async downloads for GPU-dirty bytes in hot CPU-accessed blocks.
	[[nodiscard]] bool     WriteBackHotBuffers();
	void                   RecordHotSyncRange(uint64_t vaddr, uint64_t size, uint32_t min_hits = 1);
	void                   TouchHotSyncRange(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool     HasHotSyncRanges() const noexcept { return !m_hot_sync_ranges.empty(); }
	[[nodiscard]] bool     MaybeWriteBackHotSyncRanges(
	    std::span<const std::pair<uint64_t, uint64_t>> written_ranges);
	void                   AdvanceWriteBackEpoch() noexcept { ++m_writeback_epoch; }
	void                   ForgetHotReadbackRange(uint64_t vaddr, uint64_t size);
	// Color metadata the GPU found free of the clear keys in `keys` (bits of code >> 5) stays so
	// until a GPU write or download.
	void               MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys);
	[[nodiscard]] bool IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const;
	void               ProcessFaultBuffer();
	// Uploads the CPU-dirty bytes of the queued ranges `mapped` covers behind one barrier pair.
	void SynchronizeBda(const RangeSet& mapped);
	// Queue after the range's state change becomes visible, or a drain could consume it first.
	void               QueueBdaSync(uint64_t vaddr, uint64_t size);
	void               RunGarbageCollector();

private:
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const { return !id || m_slot_buffers[id].is_deleted; }

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};

	// The stream copy of a CPU-written range, in a slot picked by its address.
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;
	static constexpr uint64_t HotBlockSize = 256 * 1024;
	static constexpr size_t   MaxHotReadbackBlocks = 512;
	static constexpr uint64_t HotBlockTtlEpochs = 600;
	static constexpr uint64_t HotSyncTtlEpochs  = 300;
	static constexpr uint64_t MaxProactiveDownloadPerFlush = 16 * 1024 * 1024;
	static constexpr size_t   MaxHotSyncRanges = 64;
	static constexpr uint64_t HotSyncAlign     = 64;

	struct HotSyncRange {
		uint64_t addr             = 0;
		uint64_t size             = 0;
		uint64_t last_flush_epoch = UINT64_MAX;
		uint64_t last_hit_epoch   = 0;
		uint32_t hits             = 0;
		bool     armed            = false;
	};

	struct WriteBack {
		uint64_t                id          = 0;
		uint64_t                tick        = 0;
		uint64_t                min_address = 0;
		uint64_t                max_end     = 0;
		std::vector<GuestRange> ranges;
	};

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(Buffer& buffer);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer,
	                                     bool known_cpu_clean = false);
	void UploadCopies(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                  uint64_t total_size, bool from_backing = false,
	                  std::span<const uint64_t> snapshot_offsets = {},
	                  std::span<const uint8_t>  snapshot_bytes   = {});
	[[nodiscard]] bool ShouldSweepHotBdaPages() const noexcept;
	void ProcessHotSliceWithDedup(Buffer* buffer, uint64_t address, uint64_t bytes,
	                              uint64_t now_ms, uint32_t sync_epoch, RangeSet* pending_subpage,
	                              std::vector<BufferUpload>&   uploads,
	                              std::vector<vk::BufferCopy>& copies, uint64_t& total_size);
	void UploadSubpageWrites(const RangeSet& pending);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size);
	void               ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size);
	void               RefreshPendingSubpageBounds() noexcept;
	void               RecordHotReadbackRange(uint64_t vaddr, uint64_t size);
	void               TouchHotReadbackRange(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool WriteBackRunsAsync(std::span<const std::pair<uint64_t, uint64_t>> runs);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	mutable std::shared_mutex                         m_gpu_modified_mutex;
	RangeSet                                          m_gpu_modified_ranges;
	RangeSet                                          m_gpu_downloading_ranges;
	mutable std::mutex                                m_write_back_mutex;
	std::deque<WriteBack>                             m_write_backs;
	std::atomic<uint32_t>                             m_pending_write_backs {0};
	uint64_t                                          m_next_write_back_id = 0;
	// GPU-thread-only map of 256 KiB blocks recently faulted by the CPU -> last confirmed epoch.
	std::map<uint64_t, uint64_t>                      m_hot_readback_blocks;
	std::vector<HotSyncRange>                         m_hot_sync_ranges;
	uint64_t                                          m_writeback_epoch = 0;
	// GPU-thread-only clean sub-page guest writes pending batched upload to registered buffers.
	RangeSet                                          m_pending_subpage_writes;
	bool                                              m_has_pending_subpage_writes = false;
	uint64_t                                          m_pending_subpage_min        = UINT64_MAX;
	uint64_t                                          m_pending_subpage_max        = 0;
	// One per TileManager::ColorClearSlots key slot.
	std::array<RangeSet, 8>                           m_checked_color_metadata;
	uint8_t                                           m_checked_color_metadata_mask = 0;
	struct WriteBackBatch {
		Buffer*                     buffer         = nullptr;
		uint64_t                    min_src_offset = UINT64_MAX;
		uint64_t                    max_src_end    = 0;
		std::vector<vk::BufferCopy> copies;
	};
	std::vector<WriteBackBatch>                       m_wb_batches_scratch;
	std::vector<vk::BufferMemoryBarrier2>             m_wb_before_barriers_scratch;
	std::vector<vk::BufferMemoryBarrier2>             m_wb_after_barriers_scratch;
	std::vector<std::pair<uint64_t, uint64_t>>        m_wb_run_ranges_scratch;
	std::vector<vk::BufferCopy>                       m_upload_copies_scratch;
	std::vector<BufferUpload>                         m_uploads_scratch;
	std::vector<vk::BufferMemoryBarrier2>             m_upload_before_barriers_scratch;
	std::vector<vk::BufferMemoryBarrier2>             m_upload_after_barriers_scratch;
	std::vector<std::pair<uint64_t, uint64_t>>        m_bda_sync_ranges_scratch;
	std::vector<Buffer*>                              m_bda_sync_buffers_scratch;
	struct PendingHotSlice {
		Buffer*  buffer  = nullptr;
		uint64_t address = 0;
		uint64_t bytes   = 0;
	};
	std::vector<PendingHotSlice>                      m_pending_hot_slices_scratch;
	std::vector<uint8_t>                              m_hot_snapshot_scratch;
	std::vector<uint64_t>                             m_upload_snapshot_offsets_scratch;
	std::vector<uint64_t>                             m_hot_hashes_scratch;
	std::vector<const uint8_t*>                       m_hot_direct_ptrs_scratch;
	std::vector<uint32_t>                             m_hot_changed_indices_scratch;
	std::vector<uint8_t>                              m_hot_fallback_scratch;
	std::vector<uint32_t>                             m_hot_fallback_offsets_scratch;
	uint32_t                                          m_hot_bda_sync_epoch        = 1u;
	uint32_t                                          m_last_hot_bda_synced_epoch = 0u;
	uint64_t                                          m_bda_access_tick = 0;
	vk::PipelineStageFlags2                           m_bda_access_stages {};
	MemoryTracker                                     m_memory_tracker;
	std::mutex                                        m_bda_sync_mutex;
	RangeSet                                          m_bda_sync;
	std::atomic<bool>                                 m_bda_sync_pending {false};
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	std::array<StreamCopy, 1u << STREAM_COPY_BITS>    m_stream_copies {};
	uint64_t                                          m_draw_window = 0;
	TextureCache&                                     m_texture_cache;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
