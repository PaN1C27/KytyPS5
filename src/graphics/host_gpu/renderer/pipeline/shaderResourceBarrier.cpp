#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"

#include "common/assert.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"

#include <cstring>

namespace Libs::Graphics {

vk::ShaderStageFlagBits NativeShaderStage(ShaderType stage) {
	switch (stage) {
		case ShaderType::Local:
		case ShaderType::Vertex: return vk::ShaderStageFlagBits::eVertex;
		case ShaderType::Mesh: return vk::ShaderStageFlagBits::eMeshEXT;
		case ShaderType::TessellationControl: return vk::ShaderStageFlagBits::eTessellationControl;
		case ShaderType::TessellationEvaluation:
			return vk::ShaderStageFlagBits::eTessellationEvaluation;
		case ShaderType::Pixel: return vk::ShaderStageFlagBits::eFragment;
		case ShaderType::Compute: return vk::ShaderStageFlagBits::eCompute;
		default: EXIT("unknown native shader stage\n");
	}
}

vk::PipelineStageFlags ShaderPipelineStages(vk::ShaderStageFlags stages) {
	vk::PipelineStageFlags result = {};
	if (stages & vk::ShaderStageFlagBits::eVertex) {
		result |= vk::PipelineStageFlagBits::eVertexShader;
	}
	if (stages & vk::ShaderStageFlagBits::eMeshEXT) {
		result |= vk::PipelineStageFlagBits::eMeshShaderEXT;
	}
	if (stages & vk::ShaderStageFlagBits::eTessellationControl) {
		result |= vk::PipelineStageFlagBits::eTessellationControlShader;
	}
	if (stages & vk::ShaderStageFlagBits::eTessellationEvaluation) {
		result |= vk::PipelineStageFlagBits::eTessellationEvaluationShader;
	}
	if (stages & vk::ShaderStageFlagBits::eFragment) {
		result |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	if (stages & vk::ShaderStageFlagBits::eCompute) {
		result |= vk::PipelineStageFlagBits::eComputeShader;
	}
	return result;
}

vk::PipelineStageFlags2 ShaderPipelineStages2(vk::ShaderStageFlags stages) {
	vk::PipelineStageFlags2 result = {};
	if (stages & vk::ShaderStageFlagBits::eVertex) {
		result |= vk::PipelineStageFlagBits2::eVertexShader;
	}
	if (stages & vk::ShaderStageFlagBits::eMeshEXT) {
		result |= vk::PipelineStageFlagBits2::eMeshShaderEXT;
	}
	if (stages & vk::ShaderStageFlagBits::eTessellationControl) {
		result |= vk::PipelineStageFlagBits2::eTessellationControlShader;
	}
	if (stages & vk::ShaderStageFlagBits::eTessellationEvaluation) {
		result |= vk::PipelineStageFlagBits2::eTessellationEvaluationShader;
	}
	if (stages & vk::ShaderStageFlagBits::eFragment) {
		result |= vk::PipelineStageFlagBits2::eFragmentShader;
	}
	if (stages & vk::ShaderStageFlagBits::eCompute) {
		result |= vk::PipelineStageFlagBits2::eComputeShader;
	}
	return result;
}

vk::MemoryBarrier MakeShaderWriteDependency() {
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
	                        vk::AccessFlagBits::eVertexAttributeRead |
	                        vk::AccessFlagBits::eIndexRead | vk::AccessFlagBits::eUniformRead |
	                        vk::AccessFlagBits::eIndirectCommandRead |
	                        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eColorAttachmentRead |
	                        vk::AccessFlagBits::eColorAttachmentWrite;
	return barrier;
}

vk::BufferMemoryBarrier MakeGdsDependency(vk::Buffer buffer) {
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eHostWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = buffer;
	barrier.offset              = 0;
	barrier.size                = VK_WHOLE_SIZE;
	return barrier;
}

vk::BufferMemoryBarrier2 MakeGdsDependency2(vk::Buffer buffer, vk::PipelineStageFlags2 dst_stages) {
	vk::BufferMemoryBarrier2 barrier {};
	barrier.srcStageMask = vk::PipelineStageFlagBits2::eHost |
	                       vk::PipelineStageFlagBits2::eTransfer |
	                       vk::PipelineStageFlagBits2::eAllGraphics |
	                       vk::PipelineStageFlagBits2::eComputeShader;
	barrier.srcAccessMask = vk::AccessFlagBits2::eHostWrite |
	                        vk::AccessFlagBits2::eTransferWrite |
	                        vk::AccessFlagBits2::eShaderWrite;
	barrier.dstStageMask        = dst_stages;
	barrier.dstAccessMask       = vk::AccessFlagBits2::eShaderRead |
	                              vk::AccessFlagBits2::eShaderWrite;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = buffer;
	barrier.offset              = 0;
	barrier.size                = VK_WHOLE_SIZE;
	return barrier;
}

bool HasShaderBufferWrites(const ShaderStageRuntime& runtime) {
	const auto& program   = runtime.module->info;
	const auto& resources = *runtime.resources;
	const auto& spec =
	    runtime.specialization != nullptr ? *runtime.specialization : runtime.module->specialization;
	if (!program.bindings.dynamic_indirect_buffers) {
		EXIT_IF(resources.buffers.size() != program.info.buffers.size());
	} else {
		EXIT_IF(resources.buffers.size() != spec.buffers.size() ||
		        resources.buffers.size() < program.bindings.base_buffer_count);
	}
	// Address and indirect-buffer writes reach memory outside the bound buffer descriptors.
	bool has_writes = program.has_address_writes || program.has_indirect_buffer_writes;
	for (uint32_t i = 0; i < resources.buffers.size(); i++) {
		const uint32_t meta_index =
		    (!program.bindings.dynamic_indirect_buffers || i < program.bindings.base_buffer_count)
		        ? i
		        : spec.buffers[i].indirect_root;
		if (!program.info.buffers[meta_index].written) {
			continue;
		}
		const auto&          value = resources.buffers[i];
		ShaderBufferResource descriptor;
		std::memcpy(descriptor.fields, value.dwords.data(), sizeof(descriptor.fields));
		// A zero stride means byte addressing. For either addressing mode a nonzero record
		// count is exactly the condition for a nonempty descriptor range.
		has_writes |= descriptor.Base48() != 0 && descriptor.NumRecords() != 0;
	}
	return has_writes;
}

void ShaderAccessBarrier(vk::CommandBuffer vk_buffer, vk::PipelineStageFlags source_stages) {
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
	    .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
	vk_buffer.pipelineBarrier(source_stages, vk::PipelineStageFlagBits::eAllCommands,
	                          vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
}

void ShaderAccessBarrier(const CommandBuffer& buffer, vk::PipelineStageFlags2 source_stages) {
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = source_stages,
	    .srcAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	    .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite};
	buffer.QueueMemoryBarrier(barrier);
}

void ShaderWriteHazardBarrier(vk::CommandBuffer      vk_buffer,
                              vk::PipelineStageFlags destination_stages) {
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite};
	vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, destination_stages,
	                          vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
}

void ShaderWriteHazardBarrier(const CommandBuffer&    buffer,
                              vk::PipelineStageFlags2 destination_stages) {
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	    .srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
	    .dstStageMask  = destination_stages,
	    .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite};
	buffer.QueueMemoryBarrier(barrier);
}

void ShaderWriteBarrier(vk::CommandBuffer vk_buffer, vk::PipelineStageFlags source_stages) {
	const auto barrier = MakeShaderWriteDependency();
	vk_buffer.pipelineBarrier(source_stages,
	                          vk::PipelineStageFlagBits::eComputeShader |
	                              vk::PipelineStageFlagBits::eAllGraphics |
	                              vk::PipelineStageFlagBits::eTransfer,
	                          vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
}

void ShaderWriteBarrier(const CommandBuffer& buffer, vk::PipelineStageFlags2 source_stages) {
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = source_stages,
	    .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader |
	                     vk::PipelineStageFlagBits2::eAllGraphics |
	                     vk::PipelineStageFlagBits2::eTransfer,
	    .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
	                     vk::AccessFlagBits2::eVertexAttributeRead |
	                     vk::AccessFlagBits2::eIndexRead | vk::AccessFlagBits2::eUniformRead |
	                     vk::AccessFlagBits2::eIndirectCommandRead |
	                     vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite |
	                     vk::AccessFlagBits2::eColorAttachmentRead |
	                     vk::AccessFlagBits2::eColorAttachmentWrite};
	buffer.QueueMemoryBarrier(barrier);
}

void ComputeSyncBarrier(vk::CommandBuffer vk_buffer, bool include_indirect_src) {
	vk::PipelineStageFlags src_stages = vk::PipelineStageFlagBits::eComputeShader;
	vk::AccessFlags        src_access =
	    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	if (include_indirect_src) {
		src_stages |= vk::PipelineStageFlagBits::eDrawIndirect;
		src_access |= vk::AccessFlagBits::eIndirectCommandRead;
	}
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = src_access,
	    .dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
	                     vk::AccessFlagBits::eIndirectCommandRead};
	vk_buffer.pipelineBarrier(
	    src_stages,
	    vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eDrawIndirect,
	    vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
}

void ComputeSyncBarrier(const CommandBuffer& buffer, bool include_indirect_src) {
	vk::PipelineStageFlags2 src_stages = vk::PipelineStageFlagBits2::eComputeShader;
	vk::AccessFlags2        src_access =
	    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	if (include_indirect_src) {
		src_stages |= vk::PipelineStageFlagBits2::eDrawIndirect;
		src_access |= vk::AccessFlagBits2::eIndirectCommandRead;
	}
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = src_stages,
	    .srcAccessMask = src_access,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader |
	                     vk::PipelineStageFlagBits2::eDrawIndirect,
	    .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
	                     vk::AccessFlagBits2::eIndirectCommandRead};
	buffer.QueueMemoryBarrier(barrier);
}

void ComputeFlushBarrier(vk::CommandBuffer vk_buffer, bool include_indirect_src) {
	vk::PipelineStageFlags src_stages = vk::PipelineStageFlagBits::eComputeShader;
	vk::AccessFlags        src_access =
	    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	if (include_indirect_src) {
		src_stages |= vk::PipelineStageFlagBits::eDrawIndirect;
		src_access |= vk::AccessFlagBits::eIndirectCommandRead;
	}
	const vk::MemoryBarrier barrier {
	    .srcAccessMask = src_access,
	    .dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
	vk_buffer.pipelineBarrier(src_stages, vk::PipelineStageFlagBits::eAllCommands,
	                          vk::DependencyFlags {}, 1, &barrier, 0, nullptr, 0, nullptr);
}

void ComputeFlushBarrier(const CommandBuffer& buffer, bool include_indirect_src) {
	vk::PipelineStageFlags2 src_stages = vk::PipelineStageFlagBits2::eComputeShader;
	vk::AccessFlags2        src_access =
	    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite;
	if (include_indirect_src) {
		src_stages |= vk::PipelineStageFlagBits2::eDrawIndirect;
		src_access |= vk::AccessFlagBits2::eIndirectCommandRead;
	}
	const vk::MemoryBarrier2 barrier {
	    .srcStageMask  = src_stages,
	    .srcAccessMask = src_access,
	    .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	    .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite};
	buffer.QueueMemoryBarrier(barrier);
}

} // namespace Libs::Graphics
