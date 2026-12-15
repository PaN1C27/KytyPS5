#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINECOMPILERGUARD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINECOMPILERGUARD_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

struct PipelineGuardContext {
	const char*             kind = "unknown";
	std::array<uint64_t, 4> stage_ids {};
};

vk::Result CreateGraphicsPipelineGuarded(vk::Device device, vk::PipelineCache driver_cache,
                                         const vk::GraphicsPipelineCreateInfo& info,
                                         vk::Pipeline*                         out_pipeline,
                                         const PipelineGuardContext&           ctx);

vk::Result CreateComputePipelineGuarded(vk::Device device, vk::PipelineCache driver_cache,
                                        const vk::ComputePipelineCreateInfo& info,
                                        vk::Pipeline*                        out_pipeline,
                                        const PipelineGuardContext&          ctx);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINECOMPILERGUARD_H_
