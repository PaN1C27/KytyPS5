#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/samplerCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/driverCacheTrim.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "kernel/eventQueue.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <vector>

namespace Libs::VideoOut {
class VideoOutDriver;
}

namespace Libs::Graphics {

class GuestGpu;

class RenderContext {
public:
	explicit RenderContext(GraphicContext&              graphics,
	                       const std::filesystem::path& shader_store = ShaderStorePath());
	~RenderContext();
	KYTY_CLASS_NO_COPY(RenderContext);

	[[nodiscard]] GraphicContext&           GetGraphics() const noexcept { return m_graphics; }
	void                                    InitializeGpu(VideoOut::VideoOutDriver* video_out);
	void                                    ShutdownGpu();
	[[nodiscard]] bool                      HasGpu() const noexcept;
	[[nodiscard]] GuestGpu&                 GetGpu() const;
	[[nodiscard]] VideoOut::VideoOutDriver& GetVideoOut() const;

	Common::Mutex&      GetMutex() { return m_mutex; }
	CommandScheduler&   GetCommandScheduler() { return m_command_scheduler; }
	PipelineCache&      GetPipelineCache() { return m_pipeline_cache; }
	DescriptorHeap&     GetDescriptorHeap() { return m_descriptor_heap; }
	ImageHeap&          GetImageHeap() { return m_image_heap; }
	SamplerCache&       GetSamplerCache() { return m_sampler_cache; }
	BufferCache&        GetBufferCache() { return m_buffer_cache; }
	TextureCache&       GetTextureCache() { return m_texture_cache; }
	ResolveCache&       GetResolveCache() { return m_resolve_cache; }
	RenderExecutor&     GetRenderExecutor() { return m_render_executor; }
	OcclusionQueries&   GetOcclusionQueries() { return m_occlusion_queries; }
	RayTracing*         GetRayTracing() { return m_ray_tracing.get(); } // With ray queries only.
	void                RegisterRayTracing(RayTracing* rt);
	void                UnregisterRayTracing(RayTracing* rt);
	void                ExpandRayTracingTrackedRange(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool  MayOverlapRayTracing(uint64_t vaddr, uint64_t size) const noexcept {
		if (size == 0) {
			return false;
		}
		const uint64_t min_addr = m_rt_tracked_min.load(std::memory_order_acquire);
		const uint64_t max_addr = m_rt_tracked_max.load(std::memory_order_acquire);
		if (min_addr >= max_addr) {
			return false;
		}
		const uint64_t end = size <= UINT64_MAX - vaddr ? vaddr + size : UINT64_MAX;
		return end > min_addr && vaddr < max_addr;
	}
	void NotifyRayTracingMemoryWrite(uint64_t vaddr, uint64_t size) {
		if (size == 0) {
			return;
		}
		const uint64_t min_addr = m_rt_tracked_min.load(std::memory_order_acquire);
		const uint64_t max_addr = m_rt_tracked_max.load(std::memory_order_acquire);
		if (min_addr >= max_addr) {
			return;
		}
		const uint64_t end = size <= UINT64_MAX - vaddr ? vaddr + size : UINT64_MAX;
		if (end <= min_addr || vaddr >= max_addr) {
			return;
		}
		const uint64_t p0 = std::max(vaddr, min_addr) >> kRtBloomPageBits;
		const uint64_t p1 = (std::min(end, max_addr) - 1u) >> kRtBloomPageBits;
		if (p1 - p0 < kRtBloomMaxPages) {
			bool hit = false;
			for (uint64_t p = p0; p <= p1; ++p) {
				const uint32_t bit = RtBloomBit(p);
				if ((m_rt_tracked_bloom[bit >> 6].load(std::memory_order_acquire) &
				     (uint64_t {1} << (bit & 63u))) != 0) {
					hit = true;
					break;
				}
			}
			if (!hit) {
				return;
			}
		}
		NotifyRayTracingMemoryWriteSlow(vaddr, size);
	}
	void                NotifyRayTracingUntrackedWrite();

	[[nodiscard]] bool HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept;
	[[nodiscard]] bool TryReadCleanBufferMemory(uint64_t vaddr, void* data, uint64_t size) noexcept;
	[[nodiscard]] bool TryWriteCleanBufferMemory(uint64_t vaddr, const void* data,
	                                             uint64_t size) noexcept;
	void               DrainInflightSubpageWritesForRange(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasInflightSubpageWritesForRanges(
	    std::span<const GuestRange> ranges) noexcept;
	[[nodiscard]] bool InvalidateMemory(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsMapped(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] bool CanBindSpeculativeSnapshot(
	    const ShaderRecompiler::IR::ResourcePlan&           plan,
	    const ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
	    const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	    bool                                                deferred_control = true);
	void               MapMemory(uint64_t vaddr, uint64_t size);
	void               UnmapMemory(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t MappingEpoch() const noexcept {
		return m_mapping_epoch.load(std::memory_order_acquire);
	}
	void               PrepareBda(
	    vk::PipelineStageFlags2 stages = vk::PipelineStageFlagBits2::eAllCommands);
	void               RunGarbageCollector();

	void AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void TriggerInterrupt(int event_id, uint32_t context_id);

private:
	struct InterruptEqRegistration {
		LibKernel::EventQueue::KernelEqueue eq       = LibKernel::EventQueue::KERNEL_EQUEUE_INVALID;
		int                                 event_id = 0;
	};

	struct InflightSubpageWrite {
		uint64_t                seq   = 0;
		uint64_t                vaddr = 0;
		uint32_t                size  = 0;
		std::array<uint8_t, 32> data {};
	};
	static constexpr uint32_t kMaxInflightSubpageWrites = 64u;
	void ApplyInflightSubpageWrite(uint64_t seq);
	void ApplyInflightSubpageEntry(const InflightSubpageWrite& entry);

	// Waits for the image write-backs over the range's pages; returns whether any overlapped.
	bool WaitWriteBacks(uint64_t vaddr, uint64_t size);

	static constexpr uint32_t kRtBloomPageBits = 16;   // 64 KiB pages
	static constexpr uint32_t kRtBloomWords    = 256;  // 16,384 bits (2 KiB)
	static constexpr uint32_t kRtBloomBits     = kRtBloomWords * 64;
	static constexpr uint32_t kRtBloomMaxPages = 64;   // > 4 MiB bypasses bloom loop
	static constexpr uint32_t RtBloomBit(uint64_t page) noexcept {
		return static_cast<uint32_t>((page * 0x9e3779b97f4a7c15ull) >> 50);
	}
	void NotifyRayTracingMemoryWriteSlow(uint64_t vaddr, uint64_t size);

	GraphicContext&           m_graphics;
	Common::Mutex             m_mutex;
	RenderExecutor            m_render_executor;
	CommandScheduler          m_command_scheduler;
	DescriptorHeap            m_descriptor_heap;
	SamplerCache              m_sampler_cache;
	PageManager               m_page_manager;
	BufferCache               m_buffer_cache;
	ResolveCache              m_resolve_cache;
	TextureCache              m_texture_cache;
	ImageHeap                 m_image_heap;
	PipelineCache             m_pipeline_cache; // Warm-up needs the image heap's descriptor layout.
	OcclusionQueries          m_occlusion_queries;
	mutable std::shared_mutex m_mapped_ranges_mutex;
	RangeSet                  m_mapped_ranges;
	std::atomic<uint64_t>     m_mapping_epoch {1};
	std::unique_ptr<GuestGpu> m_gpu;
	VideoOut::VideoOutDriver* m_video_out = nullptr;
	bool                      m_fault_process_pending = false;

	std::atomic<uint64_t>                            m_rt_tracked_min {UINT64_MAX};
	std::atomic<uint64_t>                            m_rt_tracked_max {0};
	std::array<std::atomic<uint64_t>, kRtBloomWords> m_rt_tracked_bloom {};
	std::atomic<bool>                                m_has_ray_tracing_observers {false};
	mutable std::shared_mutex                        m_ray_tracing_observers_mutex;
	std::vector<RayTracing*>                         m_ray_tracing_observers;
	std::unique_ptr<RayTracing>                      m_ray_tracing;

	Common::Mutex                        m_interrupt_mutex;
	std::vector<InterruptEqRegistration> m_interrupt_eqs;
	DriverCacheTrimmer                   m_driver_cache_trimmer;
	std::mutex                           m_inflight_subpage_mutex;
	std::deque<InflightSubpageWrite>     m_inflight_subpage_writes;
	std::atomic<uint32_t>                m_inflight_subpage_count {0};
	uint64_t                             m_next_inflight_subpage_seq = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
