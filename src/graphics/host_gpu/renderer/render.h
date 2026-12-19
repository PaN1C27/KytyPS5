#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/renderer/barrierBatch.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/renderer/upscaler/upscaler.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <array>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

struct GraphicContext;
struct VulkanImage;
struct DrawCallInfo;
struct DrawEmitInfo;
struct DrawIndexBufferSource;
class RenderContext;
class CommandScheduler;
struct RenderExecutorTestAccess;

enum class DrawOffsetSource : uint8_t {
	DrawState,
	IndirectArgs,
};

// Nonzero address: the GPU reads up to count Vulkan indirect draw records, stride bytes apart.
// Nonzero count_address: the GPU clamps the draw count using the uint32_t at count_address.
struct DrawIndirectArgs {
	uint64_t              address       = 0;
	uint64_t              count_address = 0;
	uint32_t              count         = 0;
	uint32_t              stride        = 0;
	ShaderIndirectOffsets offsets;
};

struct DrawIndexArgs {
	uint32_t         index_count         = 0;
	const void*      index_addr          = nullptr;
	uint32_t         instance_count      = 0;
	uint32_t         index_type_and_size = 0;
	int32_t          base_vertex         = 0;
	uint32_t         first_instance      = 0;
	DrawOffsetSource offset_source       = DrawOffsetSource::DrawState;
	// With indirect records, index_count is INDEX_BUFFER_SIZE.
	DrawIndirectArgs indirect;
};

struct DrawAutoArgs {
	uint32_t         vertex_count   = 0;
	uint32_t         instance_count = 0;
	uint32_t         first_vertex   = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source  = DrawOffsetSource::DrawState;
	DrawIndirectArgs indirect;
};

struct SubmitInfo {
	static constexpr uint32_t MaxSemaphores = 3;

	std::array<vk::Semaphore, MaxSemaphores>          wait_semaphores {};
	std::array<uint64_t, MaxSemaphores>               wait_ticks {};
	std::array<vk::PipelineStageFlags, MaxSemaphores> wait_stages {};
	std::array<vk::Semaphore, MaxSemaphores>          signal_semaphores {};
	std::array<uint64_t, MaxSemaphores>               signal_ticks {};
	uint32_t                                          num_wait_semaphores   = 0;
	uint32_t                                          num_signal_semaphores = 0;

	void AddWait(vk::Semaphore semaphore, uint64_t tick = 1,
	             vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands) {
		EXIT_IF(semaphore == nullptr || num_wait_semaphores >= MaxSemaphores);
		wait_semaphores[num_wait_semaphores] = semaphore;
		wait_ticks[num_wait_semaphores]      = tick;
		wait_stages[num_wait_semaphores++]   = stage;
	}

	void AddSignal(vk::Semaphore semaphore, uint64_t tick = 1) {
		EXIT_IF(semaphore == nullptr || num_signal_semaphores >= MaxSemaphores);
		signal_semaphores[num_signal_semaphores] = semaphore;
		signal_ticks[num_signal_semaphores++]    = tick;
	}
};

class CommandBuffer {
public:
	~CommandBuffer() = default;

	KYTY_CLASS_NO_COPY(CommandBuffer);

	[[nodiscard]] bool IsInvalid() const noexcept { return m_buffer == nullptr; }

	void BeginRendering(const RenderState& state) const;
	void EndRendering() const;
	void BindPipeline(vk::PipelineBindPoint point, vk::Pipeline pipeline) const {
		auto& bound = point == vk::PipelineBindPoint::eCompute ? m_bound_compute_pipeline
		                                                       : m_bound_graphics_pipeline;
		if (bound == pipeline) {
			return;
		}
		bound = pipeline;
		m_buffer.bindPipeline(point, pipeline);
	}
	void InvalidateBoundPipeline(vk::PipelineBindPoint point) const noexcept {
		if (point == vk::PipelineBindPoint::eCompute) {
			m_bound_compute_pipeline = nullptr;
		} else {
			m_bound_graphics_pipeline = nullptr;
		}
	}

	void QueueMemoryBarrier(const vk::MemoryBarrier2& barrier) const {
		if (barrier.srcStageMask == vk::PipelineStageFlags2 {} &&
		    barrier.dstStageMask == vk::PipelineStageFlags2 {}) {
			return;
		}
		EndRendering();
		m_barrier_batch.QueueMemoryBarrier(barrier);
	}
	void QueueBufferBarrier(const vk::BufferMemoryBarrier2& barrier) const {
		if (barrier.size == 0) {
			return;
		}
		EndRendering();
		m_barrier_batch.QueueBufferBarrier(barrier);
	}
	void QueueBufferBarriers(std::span<const vk::BufferMemoryBarrier2> barriers) const {
		if (barriers.empty()) {
			return;
		}
		EndRendering();
		for (const auto& barrier: barriers) {
			m_barrier_batch.QueueBufferBarrier(barrier);
		}
	}
	void QueueImageBarriers(std::span<const vk::ImageMemoryBarrier2> barriers) const {
		if (barriers.empty()) {
			return;
		}
		EndRendering();
		(void)m_barrier_batch.QueueImageBarriers(barriers, m_buffer);
	}
	void FlushBarriers() const {
		if (m_barrier_batch.Empty()) {
			return;
		}
		EndRendering();
		m_barrier_batch.Flush(m_buffer);
	}
	[[nodiscard]] bool HasPendingBarriers() const noexcept { return !m_barrier_batch.Empty(); }

	// Automatically flushes pending barriers before returning the native command buffer so no GPU
	// action command can run ahead of queued barriers.
	[[nodiscard]] vk::CommandBuffer Handle() const {
		FlushBarriers();
		return m_buffer;
	}
	// Non-flushing accessor strictly for state-setting commands (descriptors, push constants,
	// vertex/index bindings, dynamic state) that do not read/write GPU memory or start a pass.
	[[nodiscard]] vk::CommandBuffer StateHandle() const noexcept { return m_buffer; }
	[[nodiscard]] GraphicContext&   GetGraphics() const noexcept { return m_graphics; }
	[[nodiscard]] RenderContext&    GetContext() const noexcept { return m_context; }
	[[nodiscard]] HW::Context&      GetRegisters() const noexcept { return *m_registers; }
	[[nodiscard]] HW::UserConfig&   GetUserConfig() const noexcept { return *m_user_config; }
	[[nodiscard]] HW::Shader&       GetShaders() const noexcept { return *m_shaders; }

private:
	explicit CommandBuffer(CommandScheduler& scheduler);
	void Bind(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders) noexcept {
		m_registers   = &registers;
		m_user_config = &user_config;
		m_shaders     = &shaders;
	}

	void Begin();
	void End() const;

	RenderContext&      m_context;
	GraphicContext&     m_graphics;
	vk::CommandBuffer   m_buffer = nullptr;
	mutable RenderState  m_render_state;
	mutable bool         m_rendering               = false;
	mutable vk::Pipeline m_bound_graphics_pipeline = nullptr;
	mutable vk::Pipeline m_bound_compute_pipeline  = nullptr;
	mutable BarrierBatch m_barrier_batch;
	HW::Context*        m_registers   = nullptr;
	HW::UserConfig*     m_user_config = nullptr;
	HW::Shader*         m_shaders     = nullptr;

	friend class CommandScheduler;
};

namespace Pssr {
struct Request;
}

class RenderExecutor {
public:
	explicit RenderExecutor(RenderContext& context)
	    : m_context(context), m_texture_resolve_cache(TextureResolveCacheSize) {}
	~RenderExecutor();
	KYTY_CLASS_NO_COPY(RenderExecutor);

	void DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x, uint32_t thread_group_y,
	                    uint32_t thread_group_z, uint32_t mode, bool async_compute);
	void DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
	                      bool async_compute);
	void ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request);
	void TrimUpscalerResources();
	[[nodiscard]] bool HasPendingComputeSync() const noexcept {
		return m_compute_sync.sync_pending || !m_pending_indirect_dispatches.empty();
	}
	[[nodiscard]] bool HasPendingIndirectDispatches() const noexcept {
		return !m_pending_indirect_dispatches.empty();
	}
	void FlushPendingIndirectDispatches(const CommandBuffer& buffer);
	void SyncCompute(CommandBuffer& buffer);
	void FlushPendingCompute(const CommandBuffer& buffer, bool require_all = true);
	void ResetComputeSyncState() noexcept { m_compute_sync.ResetAll(); }
	void NoteNonComputeWork() noexcept { m_compute_sync.non_compute_active = true; }

	void PrepareBindings(const ShaderStageRuntime& runtime, PreparedBindings& prepared);
	void                           FindBuffers(std::span<PreparedBindings* const> stages);
	void                           RebindBuffers(PreparedBindings& bindings);
	void                           RebindImages(PreparedBindings& bindings);
	struct DispatchThreadEntry {
		uint64_t src_address = 0;
		uint64_t dst_address = 0;
		uint32_t group_size[3] {};
		uint32_t reserved = 0;
	};
	static_assert(sizeof(DispatchThreadEntry) == 32);

	struct PendingPushWrite {
		uint32_t           dst_binding = 0;
		vk::DescriptorType type        = vk::DescriptorType::eStorageBuffer;
		uint32_t           count       = 0;
		uint32_t           info_offset = 0;
		bool               is_image    = false;
	};

	struct PendingIndirectDispatch {
		DispatchThreadEntry                   entry {};
		uint64_t                              indirect_offset       = 0;
		vk::Pipeline                          pipeline              = nullptr;
		vk::PipelineLayout                    pipeline_layout       = nullptr;
		vk::ShaderStageFlags                  push_stages {};
		ShaderRecompiler::IR::PushData        push_data {};
		bool                                  has_push_data         = false;
		bool                                  uses_image_heap       = false;
		vk::DescriptorSet                     descriptor_set        = nullptr;
		bool                                  uses_push_descriptors = false;
		std::vector<PendingPushWrite>         push_writes;
		std::vector<vk::DescriptorBufferInfo> push_buffer_infos;
		std::vector<vk::DescriptorImageInfo>  push_image_infos;
		uint64_t                              shader_hash           = 0;
		uint64_t                              data_addr             = 0;
		uint64_t                              args_addr             = 0;
		uint32_t                              mode                  = 0;
	};

	void CommitBindings(CommandBuffer& buffer, vk::PipelineBindPoint pipeline_bind_point,
	                    const PipelineCache::Pipeline&     pipeline,
	                    std::span<PreparedBindings* const> bindings,
	                    PendingIndirectDispatch*           deferred = nullptr);
	[[nodiscard]] TextureBinding ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
	                                            const ShaderRecompiler::IR::DescriptorValue& value,
	                                            bool allow_stencil_clear_target = false);

private:
	// False, with nothing drawn, when the draw's indirect records need CPU counts.
	bool DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args);
	bool DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args);

	struct GraphicsBindings {
		std::array<PreparedBindings, 3> vertex;
		PreparedBindings                pixel;
	};

	void PrepareGraphicsBindings(std::span<PreparedBindings* const> stages, DrawTargets& targets);
	void ResolveRenderColorTarget(CommandBuffer& buffer, RenderColorInfo& target,
	                              uint32_t render_target_slot, bool ignore_target_mask = false,
	                              bool exact_format = false);
	void ResolveRenderDepthTarget(CommandBuffer& buffer, RenderDepthInfo& target);
	[[nodiscard]] bool DepthStencilCopy(CommandBuffer& buffer);
	[[nodiscard]] bool CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                    const DrawEmitInfo& emit, const DrawRenderState& state);
	[[nodiscard]] bool PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                          DrawRenderState& state);
	void               ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
	                                       const DrawRenderState& state, const DrawEmitInfo& emit,
	                                       const DrawIndexBufferSource& index_source);
	[[nodiscard]] RenderState AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
	                                               uint32_t color_count, RenderDepthInfo& depth,
	                                               vk::ImageAspectFlags& feedback_aspects,
	                                               std::span<PreparedBindings* const> stages = {});
	[[nodiscard]] bool        ResolveColorTargets(CommandBuffer& buffer);
	[[nodiscard]] bool        ConsumeMetadataColorOperation(CommandBuffer& buffer);
	void                      BindImage(ImageId id, bool storage);
	void                      BindRenderTarget(ImageId id);
	void                      ResetBindings();
	[[nodiscard]] bool        TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
	                                                     const CommandBuffer&          buffer,
	                                                     uint32_t group_x = 0, uint32_t group_y = 0,
	                                                     uint32_t group_z = 0, uint32_t mode = 0);
	[[nodiscard]] bool TryConsumeComputeFill(const ShaderComputeInputInfo& input,
	                                        CommandBuffer& command, uint32_t group_x,
	                                        uint32_t group_y, uint32_t group_z, uint32_t mode);
	[[nodiscard]] bool TryConsumeComputeCopy(const ShaderComputeInputInfo& input,
	                                        CommandBuffer& command, uint32_t group_x,
	                                        uint32_t group_y, uint32_t group_z, uint32_t mode);
	[[nodiscard]] bool        Upscale(CommandBuffer& buffer, const Pssr::Request& request,
	                                  Dlss::Inputs& inputs);
	void                      EmitComputePreBarrier(const CommandBuffer&          buffer,
	                                                const ShaderComputeInputInfo& input_info,
	                                                const PreparedBindings&       bindings);
	void                      RecordComputeDispatch(const CommandBuffer&          buffer,
	                                                const ShaderComputeInputInfo& input_info,
	                                                const PreparedBindings&       bindings,
	                                                bool                          indirect_dispatch);

	struct ComputeSyncState {
		static constexpr size_t MaxTrackedWriteRanges = 64;

		bool sync_pending            = false;
		bool pending_in_cmdbuf       = false;
		bool has_buffer_writes       = false;
		bool used_shared_memory      = false;
		bool read_indirect           = false;
		bool untracked_write         = false;
		bool non_compute_active      = false;
		bool written_ranges_overflow = false;
		std::vector<std::pair<uint64_t, uint64_t>> written_ranges;
		uint64_t compute_sync_barriers  = 0;
		uint64_t compute_flush_barriers = 0;
		uint64_t write_hazard_barriers  = 0;

		void RecordWriteRange(uint64_t address, uint64_t size) {
			if (address == 0 || size == 0 || written_ranges_overflow) {
				return;
			}
			const uint64_t end = address + size;
			for (auto& [lo, hi]: written_ranges) {
				if (address <= hi && lo <= end) {
					lo = std::min(lo, address);
					hi = std::max(hi, end);
					return;
				}
			}
			if (written_ranges.size() >= MaxTrackedWriteRanges) {
				written_ranges_overflow = true;
				written_ranges.clear();
				return;
			}
			written_ranges.emplace_back(address, end);
		}

		[[nodiscard]] bool OverlapsWrittenRange(uint64_t address, uint64_t size) const noexcept {
			if (size == 0) {
				return false;
			}
			if (written_ranges_overflow || untracked_write) {
				return true;
			}
			const uint64_t end = address + size;
			for (const auto& [lo, hi]: written_ranges) {
				if (address < hi && lo < end) {
					return true;
				}
			}
			return false;
		}

		void ClearBatch() noexcept {
			sync_pending            = false;
			used_shared_memory      = false;
			read_indirect           = false;
			untracked_write         = false;
			written_ranges_overflow = false;
			written_ranges.clear();
		}

		void ResetAll() noexcept {
			ClearBatch();
			pending_in_cmdbuf  = false;
			has_buffer_writes  = false;
			non_compute_active = false;
		}
	};

	// A null feature with refused=true is one the upscaler refused or failed.
	struct UpscalerContext {
		uint64_t                              context = 0;
		Dlss::Creation                        creation {};
		std::unique_ptr<Upscaler::Feature>    feature;
		bool                                  refused           = false;
		uint64_t                              last_used_gc_tick = 0;
		std::chrono::steady_clock::time_point last_used_time {};
	};

	// GET_LOD_STATS counters since their last reset. With --lod-stats a bound T# with counting
	// enabled counts as sampled at its BASE_LEVEL, clamped when its MIN_LOD lies above that level.
	struct MipStatsCounter {
		uint8_t finest_level = 15; // no samples
		bool    clamped      = false;
		bool    unclamped    = false;
	};

	struct TextureResolveCacheEntry {
		uint64_t                              resource_key = 0;
		ShaderRecompiler::IR::DescriptorValue value {};
		ImageId                               image_id {};
		TextureCache::ImageDesc               desc {};
		vk::ImageLayout                       layout = vk::ImageLayout::eUndefined;
	};
	static constexpr size_t TextureResolveCacheSize = 1024;

	RenderContext&                        m_context;
	bool                                  m_lod_stats = Config::LodStatsEnabled();
	GraphicsBindings                     m_graphics_bindings;
	// The current draw's targets; PrepareDrawRenderState resolves them again for each draw.
	DrawTargets                           m_targets;
	PreparedBindings                     m_compute_bindings;
	std::vector<ImageId>                  m_bound_images;
	std::vector<vk::DescriptorImageInfo>  m_descriptor_images;
	std::vector<vk::WriteDescriptorSet>   m_descriptor_writes;
	std::vector<vk::ImageMemoryBarrier2>  m_pending_image_barriers;
	std::vector<uint32_t>                 m_rebind_slot_of;
	std::vector<TextureResolveCacheEntry> m_texture_resolve_cache;
	void EnsurePssrDescriptorLayout();
	bool EnsurePssrSharpenScratch(vk::Format format, uint32_t width, uint32_t height);
	void ReleasePssrSharpenScratch(bool defer);
	void DispatchPssrSharpen(CommandBuffer& buffer, vk::ImageView source_view,
	                         vk::ImageView dest_view, vk::Format output_format, uint32_t width,
	                         uint32_t height, float strength, Config::PssrSharpenMode mode,
	                         const uint32_t (&output_channels)[4]);

	vk::DescriptorSetLayout               m_pssr_descriptor_layout = nullptr;
	vk::PipelineLayout                    m_pssr_pipeline_layout   = nullptr;
	vk::Pipeline                          m_pssr_pipeline          = nullptr;
	vk::PipelineLayout                    m_pssr_sharpen_pipeline_layout = nullptr;
	std::array<vk::Pipeline, 4>           m_pssr_sharpen_pipelines {};
	std::unique_ptr<VulkanImage>          m_pssr_sharpen_scratch;
	vk::ImageView                         m_pssr_sharpen_scratch_view = nullptr;
	uint64_t                              m_pssr_sharpen_last_used_gc_tick = 0;
	uint64_t                              m_upscaler_gc_tick = 0;
	Upscaler::BudgetPolicy                m_upscaler_budget;
	vk::PipelineLayout                    m_dispatch_threads_pipeline_layout = nullptr;
	vk::Pipeline                          m_dispatch_threads_pipeline        = nullptr;
	std::unique_ptr<StreamBuffer>         m_indirect_dispatch_buffer;
	std::unique_ptr<StreamBuffer>         m_indirect_entries_buffer;
	std::vector<PendingIndirectDispatch>  m_pending_indirect_dispatches;
	std::vector<ImageId>                  m_pending_indirect_images;
	std::vector<ImageId>                  m_pending_indirect_written_images;
	std::vector<UpscalerContext>          m_upscaler_contexts;
	std::array<MipStatsCounter, 256>      m_mip_stats {};
	ComputeSyncState                      m_compute_sync;

	friend class CommandProcessor;
	friend struct RenderExecutorTestAccess;
};

[[nodiscard]] bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                                            uint32_t group_y, uint32_t group_z, uint32_t mode,
                                            ShaderBufferResource& descriptor,
                                            uint32_t& packed_clear, uint64_t& size,
                                            uint32_t* keep_mask = nullptr);

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRENDER_H_ */
