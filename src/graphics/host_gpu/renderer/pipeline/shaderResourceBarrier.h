#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_

#include "graphics/host_gpu/graphicContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"

namespace Libs::Graphics {

class CommandBuffer;
struct ShaderStageRuntime;

vk::ShaderStageFlagBits  NativeShaderStage(ShaderType stage);
vk::PipelineStageFlags   ShaderPipelineStages(vk::ShaderStageFlags stages);
vk::PipelineStageFlags2  ShaderPipelineStages2(vk::ShaderStageFlags stages);
vk::MemoryBarrier        MakeShaderWriteDependency();
vk::BufferMemoryBarrier  MakeGdsDependency(vk::Buffer buffer);
vk::BufferMemoryBarrier2 MakeGdsDependency2(vk::Buffer buffer, vk::PipelineStageFlags2 dst_stages);
bool HasShaderBufferWrites(const ShaderStageRuntime& runtime);
void ShaderAccessBarrier(vk::CommandBuffer vk_buffer, vk::PipelineStageFlags source_stages);
void ShaderAccessBarrier(const CommandBuffer& buffer, vk::PipelineStageFlags2 source_stages);
void ShaderWriteHazardBarrier(vk::CommandBuffer      vk_buffer,
                              vk::PipelineStageFlags destination_stages);
void ShaderWriteHazardBarrier(const CommandBuffer&    buffer,
                              vk::PipelineStageFlags2 destination_stages);
void ShaderWriteBarrier(vk::CommandBuffer vk_buffer, vk::PipelineStageFlags source_stages);
void ShaderWriteBarrier(const CommandBuffer& buffer, vk::PipelineStageFlags2 source_stages);
void ComputeSyncBarrier(vk::CommandBuffer vk_buffer, bool include_indirect_src);
void ComputeSyncBarrier(const CommandBuffer& buffer, bool include_indirect_src);
void ComputeFlushBarrier(vk::CommandBuffer vk_buffer, bool include_indirect_src);
void ComputeFlushBarrier(const CommandBuffer& buffer, bool include_indirect_src);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERRESOURCEBARRIER_H_
