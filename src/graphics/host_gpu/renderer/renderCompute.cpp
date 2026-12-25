#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "gpu_blit_shaders/gpu_dispatch_indirect_threads_spv.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {
static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

static vk::ImageAspectFlags DecodeHtileClearAspects(uint32_t keep_mask, uint32_t packed_clear) {
	// AMD GFX10 / PS5 HTile 32-bit dword layout:
	//   bits [31:12] (0xfffff000): ZMAX/ZBASE + ZMIN/ZDELTA
	//   bits [3:0]   (0x0000000f): ZMASK (0 = fast-cleared to DB_DEPTH_CLEAR, 0xf = expanded)
	//   bits [9:8]   (0x00000300): SMEM (0 = fast-cleared stencil, 0x3 = uncompressed stencil)
	//   bits [5:4]   (0x00000030): SR0 stencil metadata (VRS uses bits [11:10] and [7:6])
	constexpr uint32_t HtileDepthBits   = 0xfffff00fu;
	constexpr uint32_t HtileZMaskBits   = 0x0000000fu;
	constexpr uint32_t HtileStencilBits = 0x00000330u;
	constexpr uint32_t HtileSMemBits    = 0x00000300u;
	const uint32_t     effective_keep   = keep_mask & ~packed_clear;
	const bool         zmask_nonzero =
	    (effective_keep & HtileZMaskBits) == 0u && (packed_clear & HtileZMaskBits) != 0u;
	vk::ImageAspectFlags aspects {};
	if ((effective_keep & HtileDepthBits) == 0u && (packed_clear & HtileZMaskBits) == 0u) {
		aspects |= vk::ImageAspectFlagBits::eDepth;
	}
	if (!zmask_nonzero && (effective_keep & HtileStencilBits) == 0u &&
	    (packed_clear & HtileSMemBits) == 0u) {
		aspects |= vk::ImageAspectFlagBits::eStencil;
	}
	return aspects;
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer,
                                                uint32_t group_x, uint32_t group_y,
                                                uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	// Image, address, and indirect-buffer writes reach memory other than metadata.
	if (program.has_address_writes || program.has_indirect_buffer_writes ||
	    std::ranges::any_of(program.info.images, [](const auto& image) { return image.written; })) {
		return false;
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	if (group_x != 0 &&
	    resources.uniform_fill.kind == ShaderRecompiler::IR::UniformFillKind::Buffer) {
		bool writes_other_buffer = false;
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			if (i != resources.uniform_fill.resource && program.info.buffers[i].written) {
				writes_other_buffer = true;
				break;
			}
		}
		if (!writes_other_buffer) {
			ShaderBufferResource descriptor;
			uint32_t             packed_clear = 0;
			uint32_t             keep_mask    = 0;
			uint64_t             size         = 0;
			if (ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor,
			                             packed_clear, size, &keep_mask) &&
			    cache.IsMeta(descriptor.Base48())) {
				const auto aspects = DecodeHtileClearAspects(keep_mask, packed_clear);
				if (aspects && cache.ClearMeta(descriptor.Base48(), aspects, size)) {
					static std::atomic<uint32_t> logged_htile_clears {0};
					if (logged_htile_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
						LOGF("GraphicsRenderDispatchDirect: compute htile clear "
						     "shader=0x%016" PRIx64 " addr=0x%016" PRIx64
						     " size=0x%016" PRIx64 " keep=0x%08" PRIx32 " value=0x%08" PRIx32
						     " aspects=0x%x\n",
						     program.shader_hash, descriptor.Base48(), size, keep_mask,
						     packed_clear, static_cast<uint32_t>(aspects));
					}
					return true;
				}
				return false;
			}
		}
	}
	// A whole-surface clear needs no XOR-swizzled tile addresses.
	if (program.info.has_bitwise_xor) {
		return false;
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		const bool  meta       = cache.IsMeta(descriptor.Base48());
		// Only write-only metadata becomes a clear: metadata that is also read is not proven to be
		// fully overwritten, and writes to other memory must still happen.
		if (resource.written != meta || (meta && resource.read)) {
			return false;
		}
	}

	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource = program.info.buffers[i];
		if (resource.written) {
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			if (cache.ClearMeta(descriptor.Base48())) {
				return true;
			}
		}
	}
	return false;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size, uint32_t* resolved_keep_mask) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	if (resolved_keep_mask == nullptr && (fill.keep_mask & ~fill.value) != 0u) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	// Offset-or-swizzle bounds do not describe the element range proved by the shader.
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto elements = descriptor.NumRecords();
	const bool covered = fill.bounded_elements != 0
	                         ? fill.bounded_elements == elements && invocations >= elements
	                         : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	if (resolved_keep_mask != nullptr) {
		*resolved_keep_mask = fill.keep_mask;
	}
	return true;
}

bool RenderExecutor::TryConsumeComputeFill(const ShaderComputeInputInfo& input,
                                          CommandBuffer& command, uint32_t group_x,
                                          uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0], true);
		if (!binding.image_id) return false;
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint32_t             keep_mask    = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size, &keep_mask) ||
	    (keep_mask & ~packed_clear) != 0u) {
		return false;
	}
	const bool image_clear =
	    cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear);
	if (!image_clear) {
		// CPU fills invalidate overlapping cached images. Preserve the native dispatch for
		// partial or ambiguous image backings, including pooled metadata aliases.
		if ((descriptor.Base48() & 3u) != 0 ||
		    !m_context.IsMapped(descriptor.Base48(), size) ||
		    cache.IsRegionRegistered(descriptor.Base48(), size)) {
			return false;
		}
		// Metadata need not have an image backing yet. Keep proven fills in guest memory
		// when CPU-owned, so color-clear discovery can read them without a GPU download.
		m_context.GetBufferCache().FillBuffer(descriptor.Base48(), size, packed_clear, false);
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute %s shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     image_clear ? "image clear" : "buffer fill", input.stage.module->info.shader_hash,
		     descriptor.Base48(), size, packed_clear);
	}
	return true;
}

bool RenderExecutor::TryConsumeComputeCopy(const ShaderComputeInputInfo& input,
                                           CommandBuffer& command, uint32_t group_x,
                                           uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& resources = *input.stage.resources;
	const auto& copy      = resources.uniform_copy;
	if (copy.words == 0 || copy.words > 4 || copy.src_resource >= resources.buffers.size() ||
	    copy.dst_resource >= resources.buffers.size() || copy.src_resource == copy.dst_resource) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != copy.group_stride ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	if (input.dispatch_thread_dimensions &&
	    (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	     input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? uint64_t {group_x}
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	if (invocations == 0 || invocations > uint64_t {UINT32_MAX} + 1) {
		return false;
	}
	const auto element_size = copy.words * sizeof(uint32_t);
	const auto src_desc =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[copy.src_resource]);
	const auto dst_desc =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[copy.dst_resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	const auto valid_desc = [&](const ShaderBufferResource& d) {
		if (d.Base48() == 0 || d.Stride() != element_size || d.SwizzleEnabled() ||
		    d.IndexStride() != 0 || d.AddTid() || d.OutOfBounds() == 3 ||
		    d.NumRecords() != invocations) {
			return false;
		}
		if (copy.formatted && d.Format() != formats[copy.words - 1]) {
			return false;
		}
		return true;
	};
	if (!valid_desc(src_desc) || !valid_desc(dst_desc)) {
		return false;
	}
	const uint64_t src_addr = src_desc.Base48();
	const uint64_t dst_addr = dst_desc.Base48();
	const uint64_t size     = src_desc.GetSize();
	if (size == 0 || size != dst_desc.GetSize() || size != invocations * element_size ||
	    !GuestRange {src_addr, size}.Valid() || !GuestRange {dst_addr, size}.Valid() ||
	    (src_addr < dst_addr + size && dst_addr < src_addr + size)) {
		return false;
	}
	FlushPendingIndirectDispatches(command);
	FlushPendingCompute(command, true);
	if (!command.GetContext().GetTextureCache().CopyImageFromBuffer(command, dst_addr, src_addr,
	                                                                size)) {
		return false;
	}
	NoteNonComputeWork();
	static std::atomic<uint32_t> logged_copies {0};
	if (logged_copies.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute image copy shader=0x%016" PRIx64
		     " src=0x%016" PRIx64 " dst=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     input.stage.module->info.shader_hash, src_addr, dst_addr, size);
	}
	return true;
}

// Recognized traversals trace the mirror of the TLAS whose header address the shader loads from
// scalar data.
static void PrepareRayQuery(RenderContext& context, const ShaderStageRuntime& stage,
                            PreparedBindings& bindings) {
	const auto& program = stage.module->info;
	const auto  dword   = program.bindings.ray_query_dword;
	if (dword == ShaderRecompiler::IR::PushData::NoStart) return;
	context.PrepareBda();
	const auto& flat       = stage.resources->flattened_srt;
	const auto [low, high] = program.info.ray_query_tlas;
	const auto address = context.GetRayTracing()->Prepare(flat[low] | uint64_t {flat[high]} << 32u);
	bindings.shader_data[dword]     = static_cast<uint32_t>(address);
	bindings.shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.module->info.bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	// LDS has no contents to preserve between dispatches. The existing shader hazard
	// barriers also order other users of this GPU-only utility buffer.
	auto& storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(),
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (indirect_args != 0) {
		// Avoid synchronous readback of GPU-written indirect dispatch dimensions; bind the full
		// scratch range up to the storage buffer limit.
		size = limit;
	} else if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

static bool HasBufferOrSharedWrites(const ShaderComputeInputInfo& input_info,
                                    const PreparedBindings&       bindings) {
	return bindings.shared_memory.buffer != nullptr || HasShaderBufferWrites(input_info.stage);
}

static void ClampComputeWorkGroupCounts(const GraphicContext& graphics, uint32_t& x, uint32_t& y,
                                        uint32_t& z, uint64_t shader_hash) {
	const auto&    limits    = graphics.GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount;
	const uint32_t clamped_x = std::min(x, limits[0]);
	const uint32_t clamped_y = std::min(y, limits[1]);
	const uint32_t clamped_z = std::min(z, limits[2]);
	if (clamped_x != x || clamped_y != y || clamped_z != z) {
		static std::atomic<uint32_t> logged_clamps {0};
		if (logged_clamps.fetch_add(1, std::memory_order_relaxed) < 16) {
			LOGF("GraphicsRenderCompute: clamping dispatch workgroups shader=0x%016" PRIx64
			     " requested=%ux%ux%u clamped=%ux%ux%u limits=%ux%ux%u\n",
			     shader_hash, x, y, z, clamped_x, clamped_y, clamped_z, limits[0], limits[1],
			     limits[2]);
		}
		x = clamped_x;
		y = clamped_y;
		z = clamped_z;
	}
}

void RenderExecutor::FlushPendingIndirectDispatches(const CommandBuffer& buffer) {
	if (m_pending_indirect_dispatches.empty()) {
		return;
	}
	auto pending = std::move(m_pending_indirect_dispatches);
	m_pending_indirect_dispatches.clear();
	m_pending_indirect_images.clear();
	m_pending_indirect_written_images.clear();

	const uint32_t count = static_cast<uint32_t>(pending.size());
	const uint64_t bytes = uint64_t {count} * sizeof(DispatchThreadEntry);
	auto&          graphics  = m_context.GetGraphics();
	auto&          scheduler = m_context.GetCommandScheduler();
	if (m_indirect_entries_buffer == nullptr) {
		m_indirect_entries_buffer =
		    std::make_unique<StreamBuffer>(graphics, scheduler, MemoryUsage::Stream, 1024 * 1024);
	}
	vk::DeviceAddress entries_address = 0;
	auto [mapped, offset] = m_indirect_entries_buffer->Map(bytes, 8, false);
	if (mapped != nullptr) {
		auto* dst = reinterpret_cast<DispatchThreadEntry*>(mapped);
		for (uint32_t i = 0; i < count; ++i) {
			dst[i] = pending[i].entry;
		}
		m_indirect_entries_buffer->Commit();
		entries_address = m_indirect_entries_buffer->BufferDeviceAddress() + offset;
	} else {
		auto temporary = std::make_unique<Buffer>(
		    graphics, scheduler, MemoryUsage::Upload, 0,
		    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, bytes);
		auto* dst = reinterpret_cast<DispatchThreadEntry*>(temporary->Mapped().data());
		for (uint32_t i = 0; i < count; ++i) {
			dst[i] = pending[i].entry;
		}
		temporary->Flush(0, bytes);
		entries_address = temporary->BufferDeviceAddress();
		scheduler.DeferRelease([owner = std::move(temporary)]() mutable { owner.reset(); });
	}

	struct DispatchThreadBatchParams {
		uint64_t entries_address;
		uint32_t count;
		uint32_t max_x;
		uint32_t max_y;
		uint32_t max_z;
		uint32_t reserved0;
		uint32_t reserved1;
	};
	static_assert(sizeof(DispatchThreadBatchParams) == 32);

	buffer.EndRendering();
	const auto& max_workgroups =
	    graphics.GetPhysicalDeviceProperties().limits.maxComputeWorkGroupCount;
	const DispatchThreadBatchParams params {
	    .entries_address = entries_address,
	    .count           = count,
	    .max_x           = max_workgroups[0],
	    .max_y           = max_workgroups[1],
	    .max_z           = max_workgroups[2],
	    .reserved0       = 0,
	    .reserved1       = 0,
	};
	buffer.BindPipeline(vk::PipelineBindPoint::eCompute, m_dispatch_threads_pipeline);
	buffer.StateHandle().pushConstants(m_dispatch_threads_pipeline_layout,
	                                   vk::ShaderStageFlagBits::eCompute, 0, sizeof(params),
	                                   &params);
	const auto vk_buffer = buffer.Handle();
	vk_buffer.dispatch((count + 63u) / 64u, 1, 1);

	uint64_t min_offset = UINT64_MAX;
	uint64_t max_end    = 0;
	for (const auto& d: pending) {
		min_offset = std::min(min_offset, d.indirect_offset);
		max_end    = std::max(max_end, d.indirect_offset + sizeof(vk::DispatchIndirectCommand));
	}
	vk::BufferMemoryBarrier2 indirect_barrier {};
	indirect_barrier.srcStageMask        = vk::PipelineStageFlagBits2::eComputeShader;
	indirect_barrier.srcAccessMask       = vk::AccessFlagBits2::eShaderWrite;
	indirect_barrier.dstStageMask        = vk::PipelineStageFlagBits2::eDrawIndirect;
	indirect_barrier.dstAccessMask       = vk::AccessFlagBits2::eIndirectCommandRead;
	indirect_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	indirect_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	indirect_barrier.buffer              = m_indirect_dispatch_buffer->Handle();
	indirect_barrier.offset              = min_offset;
	indirect_barrier.size                = max_end - min_offset;
	buffer.QueueBufferBarrier(indirect_barrier);
	buffer.FlushBarriers();

	const uint64_t current_tick = scheduler.CurrentTick();
	const auto     indirect_handle = m_indirect_dispatch_buffer->Handle();
	std::vector<vk::WriteDescriptorSet> writes;
	for (const auto& d: pending) {
		if (d.uses_image_heap) {
			m_context.GetImageHeap().BindSet(vk_buffer, vk::PipelineBindPoint::eCompute,
			                                 d.pipeline_layout);
		}
		if (d.has_push_data) {
			vk_buffer.pushConstants(d.pipeline_layout, d.push_stages, 0, sizeof(d.push_data),
			                        d.push_data.dwords.data());
		}
		if (d.uses_push_descriptors) {
			if (!d.push_writes.empty()) {
				writes.clear();
				writes.reserve(d.push_writes.size());
				for (const auto& pw: d.push_writes) {
					vk::WriteDescriptorSet w {};
					w.dstBinding      = pw.dst_binding;
					w.descriptorType  = pw.type;
					w.descriptorCount = pw.count;
					if (pw.is_image) {
						w.pImageInfo = d.push_image_infos.data() + pw.info_offset;
					} else {
						w.pBufferInfo = d.push_buffer_infos.data() + pw.info_offset;
					}
					writes.push_back(w);
				}
				vk_buffer.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, d.pipeline_layout,
				                               0, static_cast<uint32_t>(writes.size()),
				                               writes.data());
			}
		} else if (d.descriptor_set != nullptr) {
			vk_buffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, d.pipeline_layout, 0, 1,
			                             &d.descriptor_set, 0, nullptr);
		}
		buffer.BindPipeline(vk::PipelineBindPoint::eCompute, d.pipeline);
		graphics.RecordDeviceCheckpoint(
		    vk_buffer, {
		                   .tick           = current_tick,
		                   .primary_hash   = d.shader_hash,
		                   .secondary_hash = d.data_addr,
		                   .kind           = GraphicContext::DeviceCheckpointKind::ComputeIndirect,
		                   .arg0           = static_cast<uint32_t>(d.args_addr),
		                   .arg1           = static_cast<uint32_t>(d.args_addr >> 32u),
		                   .arg2           = d.mode,
		               });
		vk_buffer.dispatchIndirect(indirect_handle, d.indirect_offset);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	}
}

void RenderExecutor::SyncCompute(CommandBuffer& buffer) {
	FlushPendingIndirectDispatches(buffer);
	if (!m_compute_sync.sync_pending) {
		return;
	}
	ComputeSyncBarrier(buffer, m_compute_sync.read_indirect);
	++m_compute_sync.compute_sync_barriers;
	m_compute_sync.ClearBatch();
}

void RenderExecutor::FlushPendingCompute(const CommandBuffer& buffer, bool require_all) {
	if (require_all ? !m_compute_sync.pending_in_cmdbuf : !m_compute_sync.has_buffer_writes) {
		return;
	}
	ComputeFlushBarrier(buffer, m_compute_sync.read_indirect);
	++m_compute_sync.compute_flush_barriers;
	m_compute_sync.ClearBatch();
	m_compute_sync.pending_in_cmdbuf = false;
	m_compute_sync.has_buffer_writes = false;
}

void RenderExecutor::EmitComputePreBarrier(const CommandBuffer&          buffer,
                                           const ShaderComputeInputInfo& input_info,
                                           const PreparedBindings&       bindings) {
	const bool uses_shared_memory   = bindings.shared_memory.buffer != nullptr;
	const bool writes_buffers       = HasBufferOrSharedWrites(input_info, bindings);
	const bool has_untracked_writes = input_info.stage.module->info.has_address_writes ||
	                                  input_info.stage.module->info.has_indirect_buffer_writes;
	bool       indirect_read_overlap = false;
	if (m_compute_sync.sync_pending && input_info.stage.indirect_read_ranges != nullptr) {
		for (const auto& [begin, size]: *input_info.stage.indirect_read_ranges) {
			if (size != 0 && m_compute_sync.OverlapsWrittenRange(begin, size)) {
				indirect_read_overlap = true;
				break;
			}
		}
	}
	if (!indirect_read_overlap && m_compute_sync.sync_pending &&
	    input_info.stage.module->info.info.uses_dma && input_info.stage.resources != nullptr) {
		const auto& info = input_info.stage.module->info.info;
		const auto& flat = input_info.stage.resources->flattened_srt;
		const auto& user = input_info.stage.resources->user_data;
		for (size_t i = 0; i < info.address_bases.size() && !indirect_read_overlap; ++i) {
			const auto [lo, hi] = info.address_bases[i];
			if (lo < flat.size() && hi < flat.size()) {
				const uint64_t base = flat[lo] | (uint64_t {flat[hi]} << 32u);
				const uint32_t ext =
				    i < info.address_base_extents.size() ? info.address_base_extents[i] : 32768u;
				if (base != 0 && m_compute_sync.OverlapsWrittenRange(base, ext)) {
					indirect_read_overlap = true;
				}
			}
		}
		for (size_t i = 0; i < info.user_address_bases.size() && !indirect_read_overlap; ++i) {
			const auto [lo, hi] = info.user_address_bases[i];
			if (lo < user.size() && hi < user.size()) {
				const uint64_t base = user[lo] | (uint64_t {user[hi]} << 32u);
				const uint32_t ext  = i < info.user_address_base_extents.size()
				                          ? info.user_address_base_extents[i]
				                          : 32768u;
				if (base != 0 && m_compute_sync.OverlapsWrittenRange(base, ext)) {
					indirect_read_overlap = true;
				}
			}
		}
	}
	if (writes_buffers && m_compute_sync.non_compute_active) {
		ShaderWriteHazardBarrier(buffer, vk::PipelineStageFlagBits2::eComputeShader);
		++m_compute_sync.write_hazard_barriers;
		m_compute_sync.non_compute_active = false;
		m_compute_sync.ClearBatch();
	} else if ((uses_shared_memory && m_compute_sync.used_shared_memory) ||
	           m_compute_sync.untracked_write || has_untracked_writes ||
	           indirect_read_overlap) {
		ComputeSyncBarrier(buffer, m_compute_sync.read_indirect);
		++m_compute_sync.compute_sync_barriers;
		m_compute_sync.ClearBatch();
	}
}

void RenderExecutor::RecordComputeDispatch(const CommandBuffer&          buffer,
                                           const ShaderComputeInputInfo& input_info,
                                           const PreparedBindings&       bindings,
                                           bool                          indirect_dispatch) {
	m_compute_sync.sync_pending      = true;
	m_compute_sync.pending_in_cmdbuf = true;
	m_compute_sync.read_indirect |= indirect_dispatch;

	const auto& program = input_info.stage.module->info;
	const auto& layout  = program.bindings;
	const auto& spec    = input_info.stage.specialization != nullptr
	                          ? *input_info.stage.specialization
	                          : input_info.stage.module->specialization;
	const auto total_resources =
	    layout.dynamic_indirect_buffers ? input_info.stage.resources->buffers.size()
	                                    : program.info.buffers.size();
	uint32_t next_child_slot = layout.live_base_buffer_count;
	const bool check_hot_sync = m_context.GetBufferCache().HasHotSyncRanges();
	std::array<std::pair<uint64_t, uint64_t>, 64> hot_sync_writes {};
	size_t                                        hot_sync_write_count = 0;
	for (uint32_t resource = 0; resource < total_resources; ++resource) {
		const uint32_t meta_index =
		    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
		        ? resource
		        : spec.buffers[resource].indirect_root;
		const auto&    metadata = program.info.buffers[meta_index];
		const uint32_t slot =
		    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
		        ? metadata.descriptor_index
		        : (metadata.live ? next_child_slot++ : UINT32_MAX);
		if (slot == UINT32_MAX || !metadata.written) {
			continue;
		}
		EXIT_IF(slot >= bindings.buffer_sources.size());
		const auto& source = bindings.buffer_sources[slot];
		if (source.address != 0 && source.size != 0) {
			m_compute_sync.RecordWriteRange(source.address, source.size);
			m_compute_sync.has_buffer_writes = true;
			if (check_hot_sync && hot_sync_write_count < hot_sync_writes.size()) {
				hot_sync_writes[hot_sync_write_count++] = {source.address, source.size};
			}
		}
	}
	if (program.has_indirect_buffer_writes && input_info.stage.indirect_write_ranges != nullptr) {
		for (const auto& [begin, size]: *input_info.stage.indirect_write_ranges) {
			if (begin == 0 || size == 0) continue;
			m_compute_sync.RecordWriteRange(begin, size);
			m_compute_sync.has_buffer_writes = true;
			if (check_hot_sync && hot_sync_write_count < hot_sync_writes.size()) {
				hot_sync_writes[hot_sync_write_count++] = {begin, size};
			}
		}
	}
	const bool flushed_hot_sync =
	    hot_sync_write_count != 0 &&
	    m_context.GetBufferCache().MaybeWriteBackHotSyncRanges(
	        std::span {hot_sync_writes.data(), hot_sync_write_count});
	if (bindings.shared_memory.buffer != nullptr) {
		m_compute_sync.used_shared_memory = true;
		m_compute_sync.has_buffer_writes  = true;
	}
	if (program.has_address_writes) {
		m_compute_sync.untracked_write   = true;
		m_compute_sync.has_buffer_writes = true;
		m_context.NotifyRayTracingUntrackedWrite();
		if (!flushed_hot_sync) {
			ComputeSyncBarrier(buffer, m_compute_sync.read_indirect);
			++m_compute_sync.compute_sync_barriers;
			m_compute_sync.ClearBatch();
		}
	} else if (program.has_indirect_buffer_writes) {
		m_compute_sync.untracked_write   = true;
		m_compute_sync.has_buffer_writes = true;
		if (!flushed_hot_sync) {
			ComputeSyncBarrier(buffer, m_compute_sync.read_indirect);
			++m_compute_sync.compute_sync_barriers;
			m_compute_sync.ClearBatch();
		}
	}
	if (flushed_hot_sync) {
		m_compute_sync.ResetAll();
	}
}

void RenderExecutor::DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x,
                                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
                                    bool async_compute) {
	m_context.GetCommandScheduler().PopPendingOperations(false);
	auto& sh_ctx = buffer.GetShaders();

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}
	FlushPendingIndirectDispatches(buffer);

	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS     = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0]        = thread_group_x;
	input_info.workgroup_counts[1]        = thread_group_y;
	input_info.workgroup_counts[2]        = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			const auto threads = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	m_context.GetImageHeap().BeginDraw();
	if (!m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info)) return;
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0]    = thread_group_x;
		input_info.dispatch_threads_num[1]    = thread_group_y;
		input_info.dispatch_threads_num[2]    = thread_group_z;
	}

	const auto& program   = input_info.stage.module->info;
	const auto& resources = *input_info.stage.resources;
	if (resources.specialization_reads.empty() &&
	    (TryConsumeComputeMetaClear(input_info, buffer, thread_group_x, thread_group_y,
	                                thread_group_z, mode) ||
	     TryConsumeComputeFill(input_info, buffer, thread_group_x, thread_group_y,
	                           thread_group_z, mode) ||
	     TryConsumeComputeCopy(input_info, buffer, thread_group_x, thread_group_y,
	                           thread_group_z, mode))) {
		ResetBindings();
		return;
	}

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}
	ClampComputeWorkGroupCounts(m_context.GetGraphics(), thread_group_x, thread_group_y,
	                            thread_group_z, program.shader_hash);
	input_info.workgroup_counts[0] = thread_group_x;
	input_info.workgroup_counts[1] = thread_group_y;
	input_info.workgroup_counts[2] = thread_group_z;

	buffer.EndRendering();
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		std::copy(std::begin(input_info.dispatch_threads_num), std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
		bindings.shader_data[program.bindings.dispatch_thread_dword + 3] = 0;
	}
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	PreOwnIndirectBufferRanges(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	if (program.info.uses_dma) {
		m_context.PrepareBda(vk::PipelineStageFlagBits2::eComputeShader);
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	BindSharedMemory(m_context, input_info, bindings);
	RebindBuffers(bindings);

	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().FlushUploads(buffer);
	}

	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	EmitComputePreBarrier(buffer, input_info, bindings);
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
		     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
		     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
		     thread_group_x, thread_group_y, thread_group_z, mode,
		     input_info.threads_num[0], input_info.threads_num[1],
		     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
		     sampled_images, program.info.images.size() - sampled_images,
		     program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			const auto  max_mip = image.r128 ? r.LastLevel() : r.MaxMip();
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(max_mip) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}

	buffer.BindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	const auto vk_buffer = buffer.Handle();
	m_context.GetGraphics().RecordDeviceCheckpoint(
	    vk_buffer, {
	                   .tick           = m_context.GetCommandScheduler().CurrentTick(),
	                   .primary_hash   = program.shader_hash,
	                   .secondary_hash = cs_regs.cs_regs.data_addr,
	                   .kind           = GraphicContext::DeviceCheckpointKind::ComputeDirect,
	                   .arg0           = thread_group_x,
	                   .arg1           = thread_group_y,
	                   .arg2           = thread_group_z,
	               });
	constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
	const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
	                                   std::max(input_info.threads_num[1], 1u) *
	                                   std::max(input_info.threads_num[2], 1u);
	if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 && program.info.uses_gds &&
	    group_threads <= input_info.wave_size && !input_info.lds_storage) {
		// A single guest wave per group can run in launch order without a device-wide
		// spinlock. Keep the guest workgroup IDs when splitting the dispatch.
		for (uint32_t z = 0; z < thread_group_z; ++z) {
			for (uint32_t y = 0; y < thread_group_y; ++y) {
				for (uint32_t x = 0; x < thread_group_x; ++x) {
					if ((x | y | z) != 0u) {
						ComputeSyncBarrier(buffer, false);
					}
					buffer.Handle().dispatchBase(x, y, z, 1, 1, 1);
				}
			}
		}
	} else {
		vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);

	RecordComputeDispatch(buffer, input_info, bindings, false);
	ResetBindings();
}

void RenderExecutor::DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
                                      bool async_compute) {
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0);
	m_context.GetCommandScheduler().PopPendingOperations(false);
	Common::LockGuard lock(m_context.GetMutex());
	vk::DispatchIndirectCommand args {};
	const bool cpu_known = !m_compute_sync.untracked_write &&
	                       !m_compute_sync.OverlapsWrittenRange(args_addr, sizeof(args)) &&
	                       !m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	                       LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args));
	if (cpu_known && (args.x == 0 || args.y == 0 || args.z == 0)) {
		return;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	if (cpu_known) {
		input_info.workgroup_counts[0] = args.x;
		input_info.workgroup_counts[1] = args.y;
		input_info.workgroup_counts[2] = args.z;
		if (use_thread_dimensions) {
			const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x,
			                                cs_regs.cs_regs.num_thread_y,
			                                cs_regs.cs_regs.num_thread_z};
			for (uint32_t axis = 0; axis < 3u; ++axis) {
				const auto size    = std::max(group_sizes[axis], 1u);
				const auto threads = input_info.workgroup_counts[axis];
				input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
			}
		}
		input_info.indirect_args_address = 0;
	} else {
		input_info.indirect_args_address = args_addr;
	}
	m_context.GetImageHeap().BeginDraw();
	if (!m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info)) return;
	if (cpu_known && use_thread_dimensions) {
		input_info.dispatch_threads_num[0] = args.x;
		input_info.dispatch_threads_num[1] = args.y;
		input_info.dispatch_threads_num[2] = args.z;
	}
	const auto& program   = input_info.stage.module->info;
	const auto& resources = *input_info.stage.resources;
	constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
	if (use_thread_dimensions) {
		const uint64_t group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
		                               std::max(input_info.threads_num[1], 1u) *
		                               std::max(input_info.threads_num[2], 1u);
		if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 && program.info.uses_gds &&
		    group_threads <= input_info.wave_size && !input_info.lds_storage) {
			FlushPendingIndirectDispatches(buffer);
			if (!cpu_known) {
				LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
			}
			DispatchDirect(buffer, args.x, args.y, args.z, mode, async_compute);
			return;
		}
		if (cpu_known) {
			if (resources.specialization_reads.empty()) {
				FlushPendingIndirectDispatches(buffer);
				if (TryConsumeComputeMetaClear(input_info, buffer, args.x, args.y, args.z, mode) ||
				    TryConsumeComputeFill(input_info, buffer, args.x, args.y, args.z, mode) ||
				    TryConsumeComputeCopy(input_info, buffer, args.x, args.y, args.z, mode)) {
					ResetBindings();
					return;
				}
			}
		}
	}
	if (cpu_known) {
		ClampComputeWorkGroupCounts(m_context.GetGraphics(), input_info.workgroup_counts[0],
		                            input_info.workgroup_counts[1], input_info.workgroup_counts[2],
		                            program.shader_hash);
		FlushPendingIndirectDispatches(buffer);
		buffer.EndRendering();
		auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
		auto& bindings = m_compute_bindings;
		PrepareBindings(input_info.stage, bindings);
		if (use_thread_dimensions &&
		    program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
			std::copy(std::begin(input_info.dispatch_threads_num),
			          std::end(input_info.dispatch_threads_num),
			          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
			bindings.shader_data[program.bindings.dispatch_thread_dword + 3] = 0;
		}
		PreparedBindings* descriptor_stage = &bindings;
		CacheDmaBases(m_context, input_info.stage);
		PreOwnIndirectBufferRanges(m_context, input_info.stage);
		FindBuffers(std::span {&descriptor_stage, 1u});
		if (program.info.uses_dma) {
			m_context.PrepareBda(vk::PipelineStageFlagBits2::eComputeShader);
		}
		PrepareRayQuery(m_context, input_info.stage, bindings);
		if (program.info.uses_image_heap) {
			m_context.GetImageHeap().Rebind(*this);
		}
		RebindImages(bindings);
		BindSharedMemory(m_context, input_info, bindings, 0);
		RebindBuffers(bindings);
		if (pipeline.uses_image_heap) {
			m_context.GetImageHeap().FlushUploads(buffer);
		}
		CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
		               std::span {&descriptor_stage, 1u});
		EmitComputePreBarrier(buffer, input_info, bindings);
		buffer.BindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
		const auto vk_buffer = buffer.Handle();
		m_context.GetGraphics().RecordDeviceCheckpoint(
		    vk_buffer, {
		                   .tick           = m_context.GetCommandScheduler().CurrentTick(),
		                   .primary_hash   = program.shader_hash,
		                   .secondary_hash = cs_regs.cs_regs.data_addr,
		                   .kind           = GraphicContext::DeviceCheckpointKind::ComputeDirect,
		                   .arg0           = input_info.workgroup_counts[0],
		                   .arg1           = input_info.workgroup_counts[1],
		                   .arg2           = input_info.workgroup_counts[2],
		               });
		vk_buffer.dispatch(input_info.workgroup_counts[0], input_info.workgroup_counts[1],
		                   input_info.workgroup_counts[2]);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		RecordComputeDispatch(buffer, input_info, bindings, false);
		ResetBindings();
		return;
	}
	buffer.EndRendering();
	auto& pipeline = m_context.GetPipelineCache().GetComputePipeline(input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	PreOwnIndirectBufferRanges(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	if (program.info.uses_dma) {
		m_context.PrepareBda(vk::PipelineStageFlagBits2::eComputeShader);
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	BindSharedMemory(m_context, input_info, bindings, args_addr);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	const auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
	    args_addr, sizeof(vk::DispatchIndirectCommand), false, false, {},
	    vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eComputeShader);
	EXIT_IF((args_offset & 3u) != 0);
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		const uint64_t thread_args_addr = args_buffer->BufferDeviceAddress() + args_offset;
		const auto     dword            = program.bindings.dispatch_thread_dword;
		bindings.shader_data[dword]     = static_cast<uint32_t>(thread_args_addr);
		bindings.shader_data[dword + 1] = static_cast<uint32_t>(thread_args_addr >> 32u);
		bindings.shader_data[dword + 2] = 0;
		bindings.shader_data[dword + 3] = 1;
	}
	RebindBuffers(bindings);
	uint64_t dispatch_offset = 0;
	if (use_thread_dimensions) {
		auto& graphics = m_context.GetGraphics();
		if (m_dispatch_threads_pipeline == nullptr) {
			const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, 32u};
			vk::PipelineLayoutCreateInfo layout_info {};
			layout_info.pushConstantRangeCount = 1;
			layout_info.pPushConstantRanges    = &push;
			RequireVulkanSuccess(graphics.device.createPipelineLayout(
			                         &layout_info, nullptr, &m_dispatch_threads_pipeline_layout),
			                     "create indirect thread-dimension pipeline layout");
			m_dispatch_threads_pipeline = CreateComputePipeline(
			    graphics.device, GPU_DISPATCH_INDIRECT_THREADS_SPV,
			    m_dispatch_threads_pipeline_layout, "create indirect thread-dimension pipeline");
		}
		if (m_indirect_dispatch_buffer == nullptr) {
			m_indirect_dispatch_buffer = std::make_unique<StreamBuffer>(
			    graphics, m_context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 256 * 1024);
		}
		// Reserve before capturing vk_buffer in case wrapping submits and starts a new buffer.
		dispatch_offset =
		    m_indirect_dispatch_buffer->Reserve(sizeof(vk::DispatchIndirectCommand), 4);
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().FlushUploads(buffer);
	}
	if (!use_thread_dimensions) {
		FlushPendingIndirectDispatches(buffer);
		if (m_compute_sync.OverlapsWrittenRange(args_addr, sizeof(vk::DispatchIndirectCommand))) {
			ComputeSyncBarrier(buffer, m_compute_sync.read_indirect);
			++m_compute_sync.compute_sync_barriers;
			m_compute_sync.ClearBatch();
		}
		CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
		               std::span {&descriptor_stage, 1u});
		EmitComputePreBarrier(buffer, input_info, bindings);
		buffer.BindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
		const auto vk_buffer = buffer.Handle();
		m_context.GetGraphics().RecordDeviceCheckpoint(
		    vk_buffer, {
		                   .tick           = m_context.GetCommandScheduler().CurrentTick(),
		                   .primary_hash   = program.shader_hash,
		                   .secondary_hash = cs_regs.cs_regs.data_addr,
		                   .kind           = GraphicContext::DeviceCheckpointKind::ComputeIndirect,
		                   .arg0           = static_cast<uint32_t>(args_addr),
		                   .arg1           = static_cast<uint32_t>(args_addr >> 32u),
		                   .arg2           = mode,
		               });
		vk_buffer.dispatchIndirect(args_buffer->Handle(), args_offset);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
		RecordComputeDispatch(buffer, input_info, bindings, true);
		ResetBindings();
		return;
	}

	// Batched USE_THREAD_DIMENSIONS indirect dispatch path.
	constexpr size_t MaxPendingIndirectDispatches = 128;
	const bool       uses_shared_memory   = bindings.shared_memory.buffer != nullptr;
	const bool       uses_gds             = bindings.gds.buffer != nullptr;
	const bool       writes_buffers       = HasBufferOrSharedWrites(input_info, bindings);
	const bool       has_untracked_writes =
	    program.has_address_writes || program.has_indirect_buffer_writes;
	const bool args_overlap =
	    m_compute_sync.OverlapsWrittenRange(args_addr, sizeof(vk::DispatchIndirectCommand));
	bool indirect_read_overlap = false;
	if (m_compute_sync.sync_pending && input_info.stage.indirect_read_ranges != nullptr) {
		for (const auto& [begin, size]: *input_info.stage.indirect_read_ranges) {
			if (size != 0 && m_compute_sync.OverlapsWrittenRange(begin, size)) {
				indirect_read_overlap = true;
				break;
			}
		}
	}
	if (!indirect_read_overlap && m_compute_sync.sync_pending &&
	    input_info.stage.module->info.info.uses_dma && input_info.stage.resources != nullptr) {
		const auto& info = input_info.stage.module->info.info;
		const auto& flat = input_info.stage.resources->flattened_srt;
		const auto& user = input_info.stage.resources->user_data;
		for (size_t i = 0; i < info.address_bases.size() && !indirect_read_overlap; ++i) {
			const auto [lo, hi] = info.address_bases[i];
			if (lo < flat.size() && hi < flat.size()) {
				const uint64_t base = flat[lo] | (uint64_t {flat[hi]} << 32u);
				const uint32_t ext =
				    i < info.address_base_extents.size() ? info.address_base_extents[i] : 32768u;
				if (base != 0 && m_compute_sync.OverlapsWrittenRange(base, ext)) {
					indirect_read_overlap = true;
				}
			}
		}
		for (size_t i = 0; i < info.user_address_bases.size() && !indirect_read_overlap; ++i) {
			const auto [lo, hi] = info.user_address_bases[i];
			if (lo < user.size() && hi < user.size()) {
				const uint64_t base = user[lo] | (uint64_t {user[hi]} << 32u);
				const uint32_t ext  = i < info.user_address_base_extents.size()
				                          ? info.user_address_base_extents[i]
				                          : 32768u;
				if (base != 0 && m_compute_sync.OverlapsWrittenRange(base, ext)) {
					indirect_read_overlap = true;
				}
			}
		}
	}

	bool image_conflict = false;
	if (!m_pending_indirect_dispatches.empty()) {
		const bool pending_uses_image_heap = std::ranges::any_of(
		    m_pending_indirect_dispatches, [](const auto& d) { return d.uses_image_heap; });
		if ((pipeline.uses_image_heap && !m_pending_indirect_images.empty()) ||
		    (pending_uses_image_heap && !program.info.images.empty())) {
			image_conflict = true;
		}
		for (uint32_t i = 0; !image_conflict && i < program.info.images.size(); ++i) {
			const auto& binding = bindings.images[i];
			if (!binding.image_id) continue;
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (std::ranges::find(m_pending_indirect_written_images, binding.image_id) !=
			    m_pending_indirect_written_images.end()) {
				image_conflict = true;
			} else if (storage &&
			           std::ranges::find(m_pending_indirect_images, binding.image_id) !=
			               m_pending_indirect_images.end()) {
				image_conflict = true;
			}
		}
	}

	const bool needs_pre_flush =
	    !m_pending_indirect_dispatches.empty() &&
	    (m_pending_indirect_dispatches.size() >= MaxPendingIndirectDispatches || args_overlap ||
	     indirect_read_overlap || image_conflict || uses_shared_memory || uses_gds ||
	     has_untracked_writes || (writes_buffers && m_compute_sync.non_compute_active) ||
	     m_compute_sync.untracked_write);
	if (needs_pre_flush) {
		FlushPendingIndirectDispatches(buffer);
	}

	if (args_overlap) {
		ComputeSyncBarrier(buffer, m_compute_sync.read_indirect);
		++m_compute_sync.compute_sync_barriers;
		m_compute_sync.ClearBatch();
	}
	EmitComputePreBarrier(buffer, input_info, bindings);

	PendingIndirectDispatch queued {};
	queued.entry = {
	    .src_address = args_buffer->BufferDeviceAddress() + args_offset,
	    .dst_address = m_indirect_dispatch_buffer->BufferDeviceAddress() + dispatch_offset,
	    .group_size  = {std::max(input_info.threads_num[0], 1u),
	                    std::max(input_info.threads_num[1], 1u),
	                    std::max(input_info.threads_num[2], 1u)},
	    .reserved    = 0,
	};
	queued.indirect_offset = dispatch_offset;
	queued.pipeline        = pipeline.pipeline;
	queued.pipeline_layout = pipeline.pipeline_layout;
	queued.push_stages     = pipeline.push_stages;
	queued.shader_hash     = program.shader_hash;
	queued.data_addr       = cs_regs.cs_regs.data_addr;
	queued.args_addr       = args_addr;
	queued.mode            = mode;

	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u}, &queued);

	for (uint32_t i = 0; i < program.info.images.size(); ++i) {
		const auto& binding = bindings.images[i];
		if (!binding.image_id) continue;
		m_pending_indirect_images.push_back(binding.image_id);
		if (binding.desc.type == TextureCache::BindingType::Storage) {
			m_pending_indirect_written_images.push_back(binding.image_id);
		}
	}
	m_pending_indirect_dispatches.push_back(std::move(queued));

	const bool must_flush_after =
	    uses_shared_memory || uses_gds || has_untracked_writes ||
	    m_context.GetBufferCache().HasHotSyncRanges();
	if (must_flush_after) {
		FlushPendingIndirectDispatches(buffer);
		RecordComputeDispatch(buffer, input_info, bindings, true);
	} else {
		// Record written ranges immediately so later dispatches in this batch detect RAW hazards.
		m_compute_sync.sync_pending      = true;
		m_compute_sync.pending_in_cmdbuf = true;
		m_compute_sync.read_indirect     = true;
		const auto& layout = program.bindings;
		const auto& spec   = input_info.stage.specialization != nullptr
		                         ? *input_info.stage.specialization
		                         : input_info.stage.module->specialization;
		const auto total_resources =
		    layout.dynamic_indirect_buffers ? input_info.stage.resources->buffers.size()
		                                    : program.info.buffers.size();
		uint32_t next_child_slot = layout.live_base_buffer_count;
		for (uint32_t resource = 0; resource < total_resources; ++resource) {
			const uint32_t meta_index =
			    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
			        ? resource
			        : spec.buffers[resource].indirect_root;
			const auto&    metadata = program.info.buffers[meta_index];
			const uint32_t slot =
			    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
			        ? metadata.descriptor_index
			        : (metadata.live ? next_child_slot++ : UINT32_MAX);
			if (slot == UINT32_MAX || !metadata.written) {
				continue;
			}
			EXIT_IF(slot >= bindings.buffer_sources.size());
			const auto& source = bindings.buffer_sources[slot];
			if (source.address != 0 && source.size != 0) {
				m_compute_sync.RecordWriteRange(source.address, source.size);
				m_compute_sync.has_buffer_writes = true;
			}
		}
	}
	ResetBindings();
}

} // namespace Libs::Graphics
