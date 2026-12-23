#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/threads.h"
#include "gpu_blit_shaders/gpu_pssr_linear_spv.h"
#include "gpu_blit_shaders/gpu_pssr_sharpen_cas_hdr_spv.h"
#include "gpu_blit_shaders/gpu_pssr_sharpen_cas_sdr_spv.h"
#include "gpu_blit_shaders/gpu_pssr_sharpen_rcas_hdr_spv.h"
#include "gpu_blit_shaders/gpu_pssr_sharpen_rcas_sdr_spv.h"
#include "graphics/guest_gpu/pssr.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/upscaler/fsr.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {
namespace {

struct PssrParameters {
	uint32_t input_offset[2];
	uint32_t input_size[2];
	uint32_t output_size[2];
	uint32_t reserved[2];
	uint32_t output_channels[4];
};
static_assert(sizeof(PssrParameters) == 48);

struct PssrSharpenParameters {
	uint32_t size[2];
	float    strength;
	uint32_t reserved;
	uint32_t output_channels[4];
};
static_assert(sizeof(PssrSharpenParameters) == 32);

float EffectivePssrSharpness() {
	if (const char* env = std::getenv("KYTY_PSSR_SHARPNESS"); env != nullptr && env[0] != '\0') {
		char*       end = nullptr;
		const float val = std::strtof(env, &end);
		if (end != env && *end == '\0' && std::isfinite(val) && val > 0.0f) {
			return std::clamp(val, 0.0f, 1.0f);
		}
		return 0.0f;
	}
	return Config::GetPssrSharpness();
}

Config::PssrSharpenMode EffectivePssrSharpenMode() {
	if (const char* env = std::getenv("KYTY_PSSR_SHARPEN_MODE"); env != nullptr && env[0] != '\0') {
		std::string lower(env);
		for (char& ch: lower) {
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		}
		if (lower == "cas") {
			return Config::PssrSharpenMode::Cas;
		}
		if (lower == "rcas") {
			return Config::PssrSharpenMode::Rcas;
		}
	}
	return Config::GetPssrSharpenMode();
}

// Upscalers read and write with stages and accesses of their own.
void MemoryBarrier(const CommandBuffer& command) {
	const vk::MemoryBarrier2 barrier {.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                  .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	                                  .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                  .dstAccessMask = vk::AccessFlagBits2::eMemoryRead |
	                                                   vk::AccessFlagBits2::eMemoryWrite};
	command.QueueMemoryBarrier(barrier);
}

void TransitScratchForWrite(const CommandBuffer& command, VulkanImage& scratch, bool for_upscaler) {
	const bool first_use = scratch.state.layout == vk::ImageLayout::eUndefined;
	const vk::ImageMemoryBarrier2 barrier {
	    .srcStageMask = first_use ? vk::PipelineStageFlagBits2::eNone
	                              : vk::PipelineStageFlagBits2::eComputeShader,
	    .srcAccessMask = first_use ? vk::AccessFlagBits2::eNone
	                               : vk::AccessFlagBits2::eShaderRead,
	    .dstStageMask = for_upscaler ? vk::PipelineStageFlagBits2::eAllCommands
	                                 : vk::PipelineStageFlagBits2::eComputeShader,
	    .dstAccessMask = for_upscaler ? vk::AccessFlagBits2::eMemoryWrite
	                                  : vk::AccessFlagBits2::eShaderWrite,
	    .oldLayout           = scratch.state.layout,
	    .newLayout           = vk::ImageLayout::eGeneral,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .image               = scratch.image,
	    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
	};
	command.QueueImageBarriers(std::span(&barrier, 1));
	scratch.state.layout = vk::ImageLayout::eGeneral;
}

void TransitScratchForSharpenRead(const CommandBuffer& command, VulkanImage& scratch) {
	const vk::ImageMemoryBarrier2 barrier {
	    .srcStageMask        = vk::PipelineStageFlagBits2::eComputeShader,
	    .srcAccessMask       = vk::AccessFlagBits2::eShaderWrite,
	    .dstStageMask        = vk::PipelineStageFlagBits2::eComputeShader,
	    .dstAccessMask       = vk::AccessFlagBits2::eShaderRead,
	    .oldLayout           = vk::ImageLayout::eGeneral,
	    .newLayout           = vk::ImageLayout::eGeneral,
	    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	    .image               = scratch.image,
	    .subresourceRange    = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
	};
	command.QueueImageBarriers(std::span(&barrier, 1));
}

} // namespace

RenderExecutor::~RenderExecutor() {
	m_upscaler_contexts.clear();
	ReleasePssrSharpenScratch(false);
	m_indirect_entries_buffer.reset();
	m_indirect_dispatch_buffer.reset();
	const auto device = m_context.GetGraphics().device;
	device.destroyPipeline(m_dispatch_threads_pipeline, nullptr);
	device.destroyPipelineLayout(m_dispatch_threads_pipeline_layout, nullptr);
	for (auto& pipeline: m_pssr_sharpen_pipelines) {
		device.destroyPipeline(pipeline, nullptr);
		pipeline = nullptr;
	}
	device.destroyPipelineLayout(m_pssr_sharpen_pipeline_layout, nullptr);
	device.destroyPipeline(m_pssr_pipeline, nullptr);
	device.destroyPipelineLayout(m_pssr_pipeline_layout, nullptr);
	device.destroyDescriptorSetLayout(m_pssr_descriptor_layout, nullptr);
}

void RenderExecutor::EnsurePssrDescriptorLayout() {
	if (m_pssr_descriptor_layout != nullptr) {
		return;
	}
	auto& graphics = m_context.GetGraphics();
	const std::array bindings {
	    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eSampledImage, 1,
	                                    vk::ShaderStageFlagBits::eCompute},
	    vk::DescriptorSetLayoutBinding {1, vk::DescriptorType::eStorageImage, 1,
	                                    vk::ShaderStageFlagBits::eCompute}};
	vk::DescriptorSetLayoutCreateInfo descriptor_info {};
	descriptor_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	descriptor_info.bindingCount = static_cast<uint32_t>(bindings.size());
	descriptor_info.pBindings    = bindings.data();
	RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(
	                         &descriptor_info, nullptr, &m_pssr_descriptor_layout),
	                     "create upscaling descriptor layout");
}

void RenderExecutor::ReleasePssrSharpenScratch(bool defer) {
	if (m_pssr_sharpen_scratch == nullptr && m_pssr_sharpen_scratch_view == nullptr) {
		return;
	}
	auto scratch = std::move(m_pssr_sharpen_scratch);
	auto view    = std::exchange(m_pssr_sharpen_scratch_view, nullptr);
	if (defer) {
		m_context.GetCommandScheduler().DeferRelease(
		    [&graphics = m_context.GetGraphics(), scratch = std::move(scratch), view]() mutable {
			    if (view != nullptr) {
				    graphics.device.destroyImageView(view, nullptr);
			    }
			    if (scratch != nullptr && scratch->image != nullptr) {
				    graphics.DeleteImage(*scratch);
			    }
		    });
	} else {
		auto& graphics = m_context.GetGraphics();
		if (view != nullptr) {
			graphics.device.destroyImageView(view, nullptr);
		}
		if (scratch != nullptr && scratch->image != nullptr) {
			graphics.DeleteImage(*scratch);
		}
	}
}

bool RenderExecutor::EnsurePssrSharpenScratch(vk::Format format, uint32_t width, uint32_t height) {
	if (m_pssr_sharpen_scratch != nullptr && m_pssr_sharpen_scratch_view != nullptr &&
	    m_pssr_sharpen_scratch->format == format &&
	    m_pssr_sharpen_scratch->extent.width == width &&
	    m_pssr_sharpen_scratch->extent.height == height) {
		return true;
	}
	auto& graphics = m_context.GetGraphics();
	constexpr vk::FormatFeatureFlags required =
	    vk::FormatFeatureFlagBits::eSampledImage | vk::FormatFeatureFlagBits::eStorageImage;
	if ((graphics.GetFormatProperties(format).optimalTilingFeatures & required) != required) {
		return false;
	}
	ReleasePssrSharpenScratch(true);
	auto                scratch = std::make_unique<VulkanImage>();
	vk::ImageCreateInfo info {};
	info.imageType     = vk::ImageType::e2D;
	info.format        = format;
	info.extent        = vk::Extent3D {width, height, 1};
	info.mipLevels     = 1;
	info.arrayLayers   = 1;
	info.samples       = vk::SampleCountFlagBits::e1;
	info.tiling        = vk::ImageTiling::eOptimal;
	info.usage         = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled;
	info.sharingMode   = vk::SharingMode::eExclusive;
	info.initialLayout = vk::ImageLayout::eUndefined;
	if (!graphics.CreateImage(info, *scratch)) {
		return false;
	}
	// Do not stash released sharpen scratch in GraphicContext's image pool so disabling or
	// trimming sharpening returns VRAM to VMA immediately.
	scratch->poolable = false;

	vk::ImageViewCreateInfo view_info {};
	view_info.image            = scratch->image;
	view_info.viewType         = vk::ImageViewType::e2D;
	view_info.format           = format;
	view_info.subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	vk::ImageView view         = nullptr;
	if (graphics.device.createImageView(&view_info, nullptr, &view) != vk::Result::eSuccess) {
		graphics.DeleteImage(*scratch);
		return false;
	}
	m_pssr_sharpen_scratch      = std::move(scratch);
	m_pssr_sharpen_scratch_view = view;
	return true;
}

void RenderExecutor::DispatchPssrSharpen(CommandBuffer& buffer, vk::ImageView source_view,
                                         vk::ImageView dest_view, vk::Format output_format,
                                         uint32_t width, uint32_t height, float strength,
                                         Config::PssrSharpenMode mode,
                                         const uint32_t (&output_channels)[4]) {
	EnsurePssrDescriptorLayout();
	auto& graphics = m_context.GetGraphics();
	if (m_pssr_sharpen_pipeline_layout == nullptr) {
		const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0,
		                                  sizeof(PssrSharpenParameters)};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.setLayoutCount         = 1;
		layout_info.pSetLayouts            = &m_pssr_descriptor_layout;
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(
		                         &layout_info, nullptr, &m_pssr_sharpen_pipeline_layout),
		                     "create PSSR sharpen pipeline layout");
	}
	const std::string_view numeric = vk::componentNumericFormat(output_format, 0);
	const bool             is_hdr  = (numeric == "SFLOAT" || numeric == "UFLOAT");
	const bool             is_cas  = (mode == Config::PssrSharpenMode::Cas);
	const size_t           variant = (is_hdr ? 0u : 2u) + (is_cas ? 1u : 0u);
	if (m_pssr_sharpen_pipelines[variant] == nullptr) {
		std::span<const uint32_t> spv;
		switch (variant) {
			case 0: spv = GPU_PSSR_SHARPEN_RCAS_HDR_SPV; break;
			case 1: spv = GPU_PSSR_SHARPEN_CAS_HDR_SPV; break;
			case 2: spv = GPU_PSSR_SHARPEN_RCAS_SDR_SPV; break;
			default: spv = GPU_PSSR_SHARPEN_CAS_SDR_SPV; break;
		}
		m_pssr_sharpen_pipelines[variant] = CreateComputePipeline(
		    graphics.device, spv, m_pssr_sharpen_pipeline_layout, "create PSSR sharpen pipeline");
	}

	const std::array images {
	    vk::DescriptorImageInfo {nullptr, source_view, vk::ImageLayout::eGeneral},
	    vk::DescriptorImageInfo {nullptr, dest_view, vk::ImageLayout::eGeneral}};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding      = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType  = i == 0 ? vk::DescriptorType::eSampledImage
		                                   : vk::DescriptorType::eStorageImage;
		writes[i].pImageInfo      = &images[i];
	}
	PssrSharpenParameters params {{width, height},
	                              std::clamp(strength, 0.0f, 1.0f),
	                              0u,
	                              {output_channels[0], output_channels[1], output_channels[2],
	                               output_channels[3]}};
	const auto state_cmd = buffer.StateHandle();
	state_cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pssr_sharpen_pipeline_layout,
	                               0, static_cast<uint32_t>(writes.size()), writes.data());
	buffer.BindPipeline(vk::PipelineBindPoint::eCompute, m_pssr_sharpen_pipelines[variant]);
	state_cmd.pushConstants(m_pssr_sharpen_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
	                        sizeof(params), &params);
	buffer.Handle().dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
}

void RenderExecutor::TrimUpscalerResources() {
	++m_upscaler_gc_tick;
	auto& graphics = m_context.GetGraphics();
	graphics.TrimImagePoolForSystemMemoryPressure();
	const auto pressure = graphics.CanReportMemoryUsage()
	                          ? Upscaler::BudgetPolicy::ClassifyPressure(
	                                graphics.GetTotalMemoryBudget(),
	                                graphics.GetDeviceMemoryUsage())
	                          : Upscaler::BudgetPolicy::Pressure::Normal;

	if (m_pssr_sharpen_scratch != nullptr) {
		const uint64_t idle_ticks = m_upscaler_gc_tick - m_pssr_sharpen_last_used_gc_tick;
		const bool     disabled   = EffectivePssrSharpness() <= 0.0f;
		const bool     over       = pressure == Upscaler::BudgetPolicy::Pressure::OverBudget &&
		                            idle_ticks >= Upscaler::BudgetPolicy::kOverBudgetIdleGcTicks;
		const bool     stale      = idle_ticks >= Upscaler::BudgetPolicy::kPressureIdleGcTicks;
		if (disabled || over || stale) {
			ReleasePssrSharpenScratch(true);
		}
	}

	if (m_upscaler_contexts.empty()) {
		return;
	}
	const auto now = std::chrono::steady_clock::now();
	for (auto it = m_upscaler_contexts.begin(); it != m_upscaler_contexts.end();) {
		if (it->feature == nullptr) {
			++it;
			continue;
		}
		const uint64_t idle_ticks = m_upscaler_gc_tick - it->last_used_gc_tick;
		const auto     idle_time  = (now >= it->last_used_time)
		                                ? std::chrono::duration_cast<std::chrono::milliseconds>(
                                          now - it->last_used_time)
		                                : std::chrono::milliseconds {0};
		if (m_upscaler_budget.ShouldEvict(pressure, idle_ticks, idle_time)) {
			auto feature = std::move(it->feature);
			m_context.GetCommandScheduler().DeferOperation(
			    [feature = std::move(feature)]() mutable { feature.reset(); });
			m_upscaler_budget.RecordEviction(it->context, it->creation, now);
			it = m_upscaler_contexts.erase(it);
		} else {
			++it;
		}
	}
}

bool RenderExecutor::Upscale(CommandBuffer& buffer, const Pssr::Request& request,
                             Dlss::Inputs& inputs) {
	const auto now     = std::chrono::steady_clock::now();
	const auto release = [&](std::unique_ptr<Upscaler::Feature>& feature) {
		if (feature != nullptr) {
			m_context.GetCommandScheduler().DeferOperation(
			    [feature = std::move(feature)]() mutable { feature.reset(); });
		}
	};
	auto context =
	    std::ranges::find(m_upscaler_contexts, request.context, &UpscalerContext::context);
	bool reset = (request.flags & Pssr::kReset) != 0;
	if (context != m_upscaler_contexts.end() && Dlss::Takes(context->creation, request, inputs)) {
		context->last_used_gc_tick = m_upscaler_gc_tick;
		context->last_used_time    = now;
		if (context->refused) {
			return false;
		}
	}
	if (context == m_upscaler_contexts.end() || !Dlss::Takes(context->creation, request, inputs)) {
		// A render size the upscaler can't take scales linearly.
		const auto creation = Upscaler::Choose(request, inputs);
		if (!creation) {
			return false;
		}
		if (m_upscaler_budget.NoteCreation(request.context, *creation, now)) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "Upscaler: rapid re-creation after idle trim; extending idle hold to {} s\n",
			    m_upscaler_budget.HoldBackoff().count() / 1000));
		}
		if (context != m_upscaler_contexts.end()) {
			release(context->feature);
		} else {
			// A library has at most four contexts.
			if (m_upscaler_contexts.size() == 4) {
				release(m_upscaler_contexts.front().feature);
				m_upscaler_contexts.erase(m_upscaler_contexts.begin());
			}
			context = m_upscaler_contexts.insert(
			    m_upscaler_contexts.end(),
			    {request.context, {}, nullptr, false, m_upscaler_gc_tick, now});
		}
		context->creation          = *creation;
		context->feature           = Upscaler::Create(buffer.Handle(), *creation);
		context->refused           = (context->feature == nullptr);
		context->last_used_gc_tick = m_upscaler_gc_tick;
		context->last_used_time    = now;
		reset                      = true;
	}
	if (context->feature == nullptr) {
		return false;
	}
	MemoryBarrier(buffer);
	if (!context->feature->Evaluate(buffer.Handle(), request, inputs, reset)) {
		release(context->feature);
		context->refused = true;
		return false;
	}
	MemoryBarrier(buffer);
	return true;
}

void RenderExecutor::ProcessPssr(CommandBuffer& buffer, const Pssr::Request& request) {
	m_context.GetCommandScheduler().PopPendingOperations(false);
	Common::LockGuard lock(m_context.GetMutex());
	ShaderTextureResource input_descriptor {}, output_descriptor {};
	std::copy_n(request.input, 8, input_descriptor.fields);
	std::copy_n(request.output, 8, output_descriptor.fields);
	const auto is_2d = [](const ShaderTextureResource& descriptor) {
		return !descriptor.IsNull() &&
		       (descriptor.Type() == Prospero::ImageType::kColor2D ||
		        descriptor.Type() == Prospero::ImageType::kColor2DArray) &&
		       descriptor.TileMode() != Prospero::TileMode::kDepth;
	};
	EXIT_IF(!is_2d(input_descriptor) || !is_2d(output_descriptor) ||
	        !Pssr::IsColorFormat(input_descriptor.Format()) ||
	        !Pssr::IsColorFormat(output_descriptor.Format()) ||
	        output_descriptor.BaseLevel() != 0 || output_descriptor.LastLevel() != 0 ||
	        output_descriptor.BaseArray5() != 0 || output_descriptor.Depth() != 0 ||
	        request.width == 0 || request.height == 0);
	const auto input_width = std::max(1u, (input_descriptor.Width5() + 1u) >>
	                                         input_descriptor.BaseLevel());
	const auto input_height = std::max(1u, (input_descriptor.Height5() + 1u) >>
	                                          input_descriptor.BaseLevel());
	EXIT_IF(request.x >= input_width || request.width > input_width - request.x ||
	        request.y >= input_height || request.height > input_height - request.y);
	const auto     output_surface = TextureGetSurfaceFormatInfo(output_descriptor.Format());
	PssrParameters parameters {{request.x, request.y},
	                           {request.width, request.height},
	                           {output_descriptor.Width5() + 1u, output_descriptor.Height5() + 1u},
	                           {},
	                           {4, 4, 4, 4}};
	for (uint32_t host_component = 0; host_component < 4; ++host_component) {
		const uint32_t guest_component = output_surface.host_to_storage.Map(host_component);
		for (uint32_t source = 0; source < 4; ++source) {
			if (GetDstSel(output_descriptor.DstSelXYZW(), source) == 4u + guest_component) {
				parameters.output_channels[host_component] = source;
				break;
			}
		}
	}
	const auto resolve = [&](const uint32_t* words, bool output) {
		ShaderRecompiler::IR::ImageResource resource {};
		resource.resource_class = output ? ShaderRecompiler::IR::ImageResourceClass::Storage
		                                 : ShaderRecompiler::IR::ImageResourceClass::Sampled;
		resource.numeric_class = Prospero::TextureNumericClass::Float;
		resource.dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
		resource.read = !output;
		resource.written = output;
		ShaderRecompiler::IR::DescriptorValue value {};
		std::copy_n(words, 8, value.dwords.begin());
		value.dword_count = 8;
		auto binding = ResolveTexture(resource, value);
		binding.desc.view_info.level_count = 1;
		binding.desc.view_info.min_lod = 0;
		return binding;
	};
	auto& cache = m_context.GetTextureCache();
	auto input = resolve(request.input, false);
	BindImage(input.image_id, false);
	auto output = resolve(request.output, true);
	BindImage(output.image_id, true);
	EXIT_IF(input.desc.info.data.address < output.desc.info.data.End() &&
	        output.desc.info.data.address < input.desc.info.data.End());
	// Depth, motion vectors and exposure for DLSS or FSR, which write the output unswizzled.
	const std::array<const uint32_t*, 3>         dlss_words {request.depth, request.motion,
	                                                         request.exposure};
	std::array<std::optional<TextureBinding>, 3> dlss_bindings;
	const bool unswizzled_output =
	    parameters.output_channels[0] == 0 && parameters.output_channels[1] == 1 &&
	    parameters.output_channels[2] == 2 &&
	    (output_descriptor.Format() != Prospero::BufferFormat::k16_16_16_16Float ||
	     parameters.output_channels[3] >= 3);
	if (Upscaler::Enabled() && Dlss::Accepts(request) && unswizzled_output) {
		for (size_t i = 0; i < dlss_words.size(); ++i) {
			ShaderTextureResource descriptor {};
			std::copy_n(dlss_words[i], 8, descriptor.fields);
			if (!descriptor.IsNull()) {
				dlss_bindings[i] = resolve(dlss_words[i], false);
				BindImage(dlss_bindings[i]->image_id, false);
			}
		}
	}
	const auto acquire = [&](TextureBinding& binding, const uint32_t* words, bool storage,
	                         bool allow_discard = false) {
		auto& previous = cache.GetImage(binding.image_id);
		if (!previous.registered || previous.binding.needs_rebind) {
			previous.binding = {};
			binding = resolve(words, storage);
			BindImage(binding.image_id, storage);
		}
		const auto& target_image = cache.GetImage(binding.image_id);
		const auto& target_view  = binding.desc.view_info;
		const bool  discard =
		    storage && allow_discard && !target_image.info.IsDepth() &&
		    target_image.info.metadata.compression == VideoOutCompression::Uncompressed &&
		    target_view.base_level == 0 &&
		    target_view.level_count == target_image.backing.mip_levels &&
		    target_view.base_layer == 0 &&
		    target_view.layer_count == target_image.backing.layers &&
		    target_image.backing.extent.width == parameters.output_size[0] &&
		    target_image.backing.extent.height == parameters.output_size[1] &&
		    target_image.backing.extent.depth == 1;
		binding.image_view = cache.FindTexture(binding.image_id, binding.desc, discard);
	};
	for (size_t i = 0; i < dlss_words.size(); ++i) {
		if (dlss_bindings[i]) {
			acquire(*dlss_bindings[i], dlss_words[i], false);
		}
	}
	acquire(input, request.input, false);
	acquire(output, request.output, true, true);
	auto& source = cache.GetImage(input.image_id);
	auto& destination = cache.GetImage(output.image_id);
	const auto& source_view = input.desc.view_info;
	const auto& destination_view = output.desc.view_info;
	EXIT_IF(source.info.IsDepth() || destination.info.IsDepth() ||
	        source.backing.samples != 1 || destination.backing.samples != 1 ||
	        (input.image_id == output.image_id &&
	         source_view.base_level == destination_view.base_level &&
	         source_view.base_layer == destination_view.base_layer));

	buffer.EndRendering();
	FlushPendingIndirectDispatches(buffer);
	FlushPendingCompute(buffer, true);
	const auto range = [](const ImageViewInfo& view) {
		return ImageSubresourceRange {view.base_level, 1, view.base_layer, 1};
	};
	source.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead, range(source_view),
	               buffer);
	destination.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderWrite,
	                    range(destination_view), buffer);

	const float                   sharpness    = EffectivePssrSharpness();
	const Config::PssrSharpenMode sharpen_mode = EffectivePssrSharpenMode();
	bool                          use_sharpen  = false;
	if (sharpness <= 0.0f) {
		if (m_pssr_sharpen_scratch != nullptr) {
			ReleasePssrSharpenScratch(true);
		}
	} else {
		use_sharpen = EnsurePssrSharpenScratch(destination_view.format, parameters.output_size[0],
		                                       parameters.output_size[1]);
		if (use_sharpen) {
			m_pssr_sharpen_last_used_gc_tick = m_upscaler_gc_tick;
		}
	}

	if (dlss_bindings[0]) {
		// Whether a binding is a whole one-level, one-layer image, unswizzled in its channels.
		const auto raw = [&](const TextureBinding& binding, uint32_t channels) {
			const auto&      image  = cache.GetImage(binding.image_id);
			const auto&      view   = binding.desc.view_info;
			const auto       extent = binding.desc.info.MipExtent(view.base_level);
			const std::array swizzles {view.mapping.r, view.mapping.g, view.mapping.b};
			for (uint32_t i = 0; i < channels; ++i) {
				if (swizzles[i] != vk::ComponentSwizzle::eIdentity &&
				    swizzles[i] != static_cast<vk::ComponentSwizzle>(VK_COMPONENT_SWIZZLE_R + i)) {
					return false;
				}
			}
			return view.base_level == 0 && view.base_layer == 0 && image.backing.layers == 1 &&
			       image.backing.mip_levels == 1 && image.backing.samples == 1 &&
			       image.backing.extent.width == extent.width &&
			       image.backing.extent.height == extent.height;
		};
		const auto resource = [&](const TextureBinding& binding, bool write) {
			const auto& image  = cache.GetImage(binding.image_id);
			const auto& view   = binding.desc.view_info;
			const auto  extent = binding.desc.info.MipExtent(view.base_level);
			// Upscalers take a depth image in its backing format and depth aspect.
			const bool depth  = image.info.IsDepth();
			const auto aspect = depth ? vk::ImageAspectFlagBits::eDepth : view.aspect;
			return Dlss::Resource {
			    .view       = static_cast<VkImageView>(binding.image_view),
			    .image      = static_cast<VkImage>(image.backing.image),
			    .range      = {static_cast<VkImageAspectFlags>(aspect), view.base_level, 1,
			                   view.base_layer, 1},
			    .format     = static_cast<VkFormat>(depth ? image.backing.format : view.format),
			    .width      = extent.width,
			    .height     = extent.height,
			    .read_write = write};
		};
		for (const auto& binding: dlss_bindings) {
			if (binding) {
				cache.GetImage(binding->image_id)
				    .Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead,
				             range(binding->desc.view_info), buffer);
			}
		}
		auto exposure       = dlss_bindings[2] ? resource(*dlss_bindings[2], false) : Dlss::Resource {};
		auto output_target  = resource(output, true);
		if (use_sharpen) {
			output_target = Dlss::Resource {
			    .view       = static_cast<VkImageView>(m_pssr_sharpen_scratch_view),
			    .image      = static_cast<VkImage>(m_pssr_sharpen_scratch->image),
			    .range      = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
			    .format     = static_cast<VkFormat>(destination_view.format),
			    .width      = parameters.output_size[0],
			    .height     = parameters.output_size[1],
			    .read_write = 1};
		}
		Dlss::Inputs inputs {resource(input, false), resource(*dlss_bindings[0], false),
		                     resource(*dlss_bindings[1], false),
		                     dlss_bindings[2] ? &exposure : nullptr, output_target};
		const bool   readable =
		    !Fsr::Enabled() || (Fsr::Reads(request, inputs) && raw(input, 3) &&
		                        raw(*dlss_bindings[0], 1) && raw(*dlss_bindings[1], 2) &&
		                        (!dlss_bindings[2] || raw(*dlss_bindings[2], 1)) &&
		                        (use_sharpen || raw(output, 3)));
		if (readable) {
			if (use_sharpen) {
				TransitScratchForWrite(buffer, *m_pssr_sharpen_scratch, true);
			}
			if (Upscale(buffer, request, inputs)) {
				buffer.InvalidateBoundPipeline(vk::PipelineBindPoint::eCompute);
				buffer.InvalidateBoundPipeline(vk::PipelineBindPoint::eGraphics);
				if (use_sharpen) {
					DispatchPssrSharpen(buffer, m_pssr_sharpen_scratch_view, output.image_view,
					                    destination_view.format, parameters.output_size[0],
					                    parameters.output_size[1], sharpness, sharpen_mode,
					                    parameters.output_channels);
					ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits2::eComputeShader);
				}
				ResetBindings();
				return;
			}
		}
	}
	auto& graphics = m_context.GetGraphics();
	if (m_pssr_pipeline == nullptr) {
		EnsurePssrDescriptorLayout();
		const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0,
		                                  sizeof(PssrParameters)};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.setLayoutCount         = 1;
		layout_info.pSetLayouts            = &m_pssr_descriptor_layout;
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(
		                         &layout_info, nullptr, &m_pssr_pipeline_layout),
		                     "create upscaling pipeline layout");
		m_pssr_pipeline =
		    CreateComputePipeline(graphics.device, GPU_PSSR_LINEAR_SPV, m_pssr_pipeline_layout,
		                          "create upscaling pipeline");
	}
	PssrParameters linear_params = parameters;
	vk::ImageView  linear_dest   = output.image_view;
	if (use_sharpen) {
		TransitScratchForWrite(buffer, *m_pssr_sharpen_scratch, false);
		linear_dest                      = m_pssr_sharpen_scratch_view;
		linear_params.output_channels[0] = 0;
		linear_params.output_channels[1] = 1;
		linear_params.output_channels[2] = 2;
		linear_params.output_channels[3] = 3;
	}
	const std::array images {
	    vk::DescriptorImageInfo {nullptr, input.image_view, vk::ImageLayout::eGeneral},
	    vk::DescriptorImageInfo {nullptr, linear_dest, vk::ImageLayout::eGeneral}};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t i = 0; i < writes.size(); ++i) {
		writes[i].dstBinding      = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType  = i == 0 ? vk::DescriptorType::eSampledImage
		                                   : vk::DescriptorType::eStorageImage;
		writes[i].pImageInfo      = &images[i];
	}
	const auto state_cmd = buffer.StateHandle();
	state_cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_pssr_pipeline_layout,
	                               0, static_cast<uint32_t>(writes.size()), writes.data());
	buffer.BindPipeline(vk::PipelineBindPoint::eCompute, m_pssr_pipeline);
	state_cmd.pushConstants(m_pssr_pipeline_layout, vk::ShaderStageFlagBits::eCompute,
	                        0, sizeof(linear_params), &linear_params);
	buffer.Handle().dispatch((parameters.output_size[0] + 7) / 8,
	                         (parameters.output_size[1] + 7) / 8, 1);
	if (use_sharpen) {
		TransitScratchForSharpenRead(buffer, *m_pssr_sharpen_scratch);
		DispatchPssrSharpen(buffer, m_pssr_sharpen_scratch_view, output.image_view,
		                    destination_view.format, parameters.output_size[0],
		                    parameters.output_size[1], sharpness, sharpen_mode,
		                    parameters.output_channels);
	}
	ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits2::eComputeShader);
	ResetBindings();
}

} // namespace Libs::Graphics
