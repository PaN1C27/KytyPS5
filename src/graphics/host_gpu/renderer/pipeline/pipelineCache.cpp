#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <ranges>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <unordered_set>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n",
	                   properties.vendorID, properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

struct ShaderGuestReadContext {
	RenderContext* context             = nullptr;
	uint64_t       clean_backing_epoch = 0;
	bool           hit_gpu_dirty       = false;
	uint64_t       clean_lo            = 0;
	uint64_t       clean_hi            = 0;
	uint64_t       backing_lo          = 0;
};

bool ReadShaderGuestMemory(void* userdata, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	if (values.empty()) {
		return false;
	}
	const auto bytes = values.size_bytes();
	auto*      state = static_cast<ShaderGuestReadContext*>(userdata);
	if (state != nullptr) {
		if (address >= state->clean_lo && bytes <= state->clean_hi - state->clean_lo &&
		    address - state->clean_lo <= (state->clean_hi - state->clean_lo) - bytes) {
			std::memcpy(values.data(),
			            reinterpret_cast<const void*>(state->backing_lo +
			                                          (address - state->clean_lo)),
			            bytes);
			return true;
		}
		if (state->clean_backing_epoch != 0u &&
		    ShaderRecompiler::IR::TryReadSrtCleanBacking(state->clean_backing_epoch, address,
		                                                 values)) {
			return true;
		}
		uint64_t lo = 0, hi = 0, backing = 0;
		if (Libs::LibKernel::Memory::TryGetCleanBufferBackingWindow(address, bytes, lo, hi,
		                                                            backing)) {
			state->clean_lo   = lo;
			state->clean_hi   = hi;
			state->backing_lo = backing;
			if (state->clean_backing_epoch != 0u) {
				ShaderRecompiler::IR::PopulateSrtCleanBackingSlotForEpoch(
				    state->clean_backing_epoch, lo, hi, backing);
			}
			std::memcpy(values.data(), reinterpret_cast<const void*>(backing + (address - lo)),
			            bytes);
			return true;
		}
		if (state->context != nullptr && !state->hit_gpu_dirty &&
		    state->context->GetBufferCache().HasGpuDirtyBytes(address, bytes)) {
			state->hit_gpu_dirty = true;
		}
	}
	return Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), bytes);
}

bool HasShaderGuestGpuDirtyMemory(void* userdata, uint64_t address, uint64_t size) {
	auto* state = static_cast<ShaderGuestReadContext*>(userdata);
	return state != nullptr && state->context != nullptr &&
	       state->context->GetBufferCache().HasGpuDirtyBytes(address, size);
}

bool ValidateSpeculativeResources(void* userdata, const ShaderRecompiler::IR::ResourcePlan& plan,
                                  const ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
                                  const ShaderRecompiler::IR::ResourceSpecialization& specialization,
                                  bool                                                deferred_control) {
	auto* state   = static_cast<ShaderGuestReadContext*>(userdata);
	auto* context = state != nullptr ? state->context : nullptr;
	return context != nullptr &&
	       context->CanBindSpeculativeSnapshot(plan, snapshot, specialization, deferred_control);
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

} // namespace

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0.
	return {.maintenance8             = graphics.maintenance8_enabled,
	        .native_float_min_max     = graphics.physical_device_properties.vendorID == 0x1002u,
	        .device_clock_period_ps   = graphics.device_clock_period_ps,
	        .robust_buffer_access     = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views            = graphics.r8_srgb_views,
	        .r8g8_srgb_views          = graphics.r8g8_srgb_views,
	        .relaxed_float            = Config::RelaxedShaderFloatEnabled(),
	        .ray_query                       = graphics.ray_query_enabled,
	        .ray_traversal_primitive_culling = graphics.ray_traversal_primitive_culling_enabled,
	        .dynamic_indirect_buffers = true};
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") / (title_id + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

namespace {

ShaderRecompiler::IR::ResourcePlan::DirectBufferUsage GetDirectBufferUsage(
    const ShaderRecompiler::IR::ResourcePlan& resource_plan, uint32_t resource) {
	if (resource < resource_plan.direct_buffer_usage.size()) {
		return resource_plan.direct_buffer_usage[resource];
	}
	ShaderRecompiler::IR::ResourcePlan::DirectBufferUsage usage {};
	for (const auto& m : resource_plan.memory_info) {
		if (m.planning_only || m.resource != resource) continue;
		if (m.kind == ShaderRecompiler::IR::ResourceKind::ScalarBuffer) {
			usage.has_scalar_use = 1;
		} else if (m.kind == ShaderRecompiler::IR::ResourceKind::Buffer) {
			usage.has_vector_use = 1;
			if (m.formatted && !m.typed) {
				usage.has_untyped_formatted_use = 1;
			} else {
				usage.has_raw_or_typed_use = 1;
			}
		}
	}
	if (resource < resource_plan.info.buffers.size()) {
		const auto source = resource_plan.info.buffers[resource].source;
		if (source < resource_plan.descriptor_sources.size() &&
		    resource_plan.descriptor_sources[source].indirect_descriptor.has_value()) {
			usage.has_indirect_descriptor = 1;
		}
	}
	return usage;
}

ShaderRecompiler::IR::ResourceSpecialization CanonicalizeModuleSpecialization(
    const ShaderRecompiler::IR::ResourcePlan& resource_plan,
    std::span<const ShaderModule> existing_modules,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization, bool dynamic_buffers) {
	auto canonical = specialization;
	if (!dynamic_buffers) return canonical;
	const size_t base_count =
	    std::min(resource_plan.info.buffers.size(), canonical.buffers.size());
	for (uint32_t i = 0; i < base_count; ++i) {
		const auto usage = GetDirectBufferUsage(resource_plan, i);
		if (usage.has_indirect_descriptor ||
		    canonical.buffers[i].indirect_root !=
		        ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
			continue;
		}
		if (!usage.has_vector_use) {
			canonical.buffers[i] = {};
			continue;
		}
		canonical.buffers[i].packed_stride &= ~0x3fffu;
		canonical.buffers[i].scalar_empty = false;
		if (usage.has_scalar_use ||
		    (usage.has_untyped_formatted_use && usage.has_raw_or_typed_use)) {
			continue;
		}
		if (usage.has_untyped_formatted_use &&
		    canonical.buffers[i].descriptor_format == Prospero::BufferFormat::kInvalid) {
			for (const auto& existing : std::views::reverse(existing_modules)) {
				if (i >= existing.specialization.buffers.size()) continue;
				const auto& prev = existing.specialization.buffers[i];
				if (prev.indirect_root == ShaderRecompiler::IR::BufferResource::NoIndirectBuffer &&
				    prev.descriptor_format != Prospero::BufferFormat::kInvalid) {
					canonical.buffers[i].packed_stride      = prev.packed_stride & ~0x3fffu;
					canonical.buffers[i].descriptor_format  = prev.descriptor_format;
					canonical.buffers[i].descriptor_swizzle = prev.descriptor_swizzle;
					break;
				}
			}
		}
		if (!usage.has_untyped_formatted_use) {
			canonical.buffers[i].descriptor_format  = Prospero::BufferFormat::kInvalid;
			canonical.buffers[i].descriptor_swizzle = DstSel(4, 5, 6, 7);
			canonical.buffers[i].zero_stride_oob    = false;
		} else if (canonical.buffers[i].descriptor_format != Prospero::BufferFormat::kInvalid) {
			canonical.buffers[i].zero_stride_oob = false;
		} else {
			canonical.buffers[i].packed_stride      = 0u;
			canonical.buffers[i].descriptor_swizzle = 0u;
			canonical.buffers[i].zero_stride_oob    = true;
		}
	}
	for (uint32_t i = 0; i < canonical.images.size(); ++i) {
		auto& img = canonical.images[i];
		if (img.fmask || img.indirect_root != i || img.indirect_search_iterations > 17u) {
			continue;
		}
		bool has_child = false;
		for (uint32_t j = 0; j < canonical.images.size(); ++j) {
			if (j != i && !canonical.images[j].fmask && canonical.images[j].indirect_root == i) {
				has_child = true;
				break;
			}
		}
		if (!has_child) continue;
		img.indirect_mapping_offset = 0u;
		if (img.indirect_search_iterations > 0u) {
			img.indirect_search_iterations = 1u;
		}
	}
	for (uint32_t s = 0; s < canonical.samplers.size(); ++s) {
		auto& smp = canonical.samplers[s];
		if (smp.indirect_root != s || smp.indirect_search_iterations > 17u) continue;
		smp.indirect_mapping_offset = 0u;
		if (smp.indirect_search_iterations > 0u) {
			smp.indirect_search_iterations = 1u;
		}
	}
	return canonical;
}

bool IsCompatibleModuleSpecialization(
    const ShaderRecompiler::IR::ResourcePlan& resource_plan, const ShaderModule& candidate,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
	const auto& layout = candidate.info.bindings;
	if (!candidate.compat.ready && candidate.specialization == specialization) return true;
	if (candidate.specialization.images.size() != specialization.images.size() ||
	    candidate.specialization.samplers.size() != specialization.samplers.size()) {
		return false;
	}
	const uint32_t base_count =
	    candidate.compat.ready
	        ? candidate.compat.base_count
	        : (layout.dynamic_indirect_buffers
	               ? layout.base_buffer_count
	               : static_cast<uint32_t>(candidate.info.info.buffers.size()));
	if (base_count != resource_plan.info.buffers.size() ||
	    specialization.buffers.size() < base_count) {
		return false;
	}
	if (!layout.dynamic_indirect_buffers && specialization.buffers.size() != base_count) {
		return false;
	}
	const auto find_indirect_root = [](const auto& roots, uint32_t resource) {
		return std::ranges::find_if(roots, [resource](const ShaderRecompiler::IR::IndirectBufferRoot& entry) {
			return entry.resource == resource;
		});
	};
	if (layout.indirect_image_roots.empty()) {
		if (candidate.specialization.images != specialization.images) {
			return false;
		}
	} else {
		const auto& root_states = candidate.compat.indirect_image_root_state;
		for (uint32_t i = 0, compacted = 0u; i < specialization.images.size(); ++i) {
			const auto& cand_img = candidate.specialization.images[i];
			const auto& spec_img = specialization.images[i];
			if (cand_img.fmask != spec_img.fmask) return false;
			if (spec_img.fmask) {
				if (cand_img != spec_img) return false;
				continue;
			}
			const uint32_t comp_idx = compacted++;
			if (cand_img == spec_img) continue;
			if (cand_img.indirect_root != i || spec_img.indirect_root != i ||
			    (cand_img.indirect_search_iterations > 0u) !=
			        (spec_img.indirect_search_iterations > 0u) ||
			    spec_img.indirect_search_iterations > 17u) {
				return false;
			}
			auto cand_norm = cand_img;
			auto spec_norm = spec_img;
			cand_norm.indirect_mapping_offset = spec_norm.indirect_mapping_offset = 0u;
			cand_norm.indirect_search_iterations = spec_norm.indirect_search_iterations = 0u;
			if (cand_norm != spec_norm) return false;
			if (candidate.compat.ready) {
				const uint8_t expected_state = spec_img.indirect_search_iterations > 0u ? 2u : 1u;
				if (comp_idx >= root_states.size() || root_states[comp_idx] != expected_state) {
					return false;
				}
			} else {
				const auto root = find_indirect_root(layout.indirect_image_roots, comp_idx);
				if (root == layout.indirect_image_roots.end() ||
				    root->binary_search != (spec_img.indirect_search_iterations > 0u)) {
					return false;
				}
			}
		}
	}
	if (layout.indirect_sampler_roots.empty()) {
		if (candidate.specialization.samplers != specialization.samplers) {
			return false;
		}
	} else {
		const auto& root_states = candidate.compat.indirect_sampler_root_state;
		for (uint32_t s = 0; s < specialization.samplers.size(); ++s) {
			const auto& cand_smp = candidate.specialization.samplers[s];
			const auto& spec_smp = specialization.samplers[s];
			if (cand_smp == spec_smp) continue;
			if (cand_smp.indirect_root != s || spec_smp.indirect_root != s ||
			    cand_smp.unnormalized_coords != spec_smp.unnormalized_coords ||
			    cand_smp.depth_compare_func != spec_smp.depth_compare_func ||
			    cand_smp.emulated_depth_compare_linear != spec_smp.emulated_depth_compare_linear ||
			    (cand_smp.indirect_search_iterations > 0u) !=
			        (spec_smp.indirect_search_iterations > 0u) ||
			    spec_smp.indirect_search_iterations > 17u) {
				return false;
			}
			if (candidate.compat.ready) {
				const uint8_t expected_state = spec_smp.indirect_search_iterations > 0u ? 2u : 1u;
				if (s >= root_states.size() || root_states[s] != expected_state) {
					return false;
				}
			} else {
				const auto root = find_indirect_root(layout.indirect_sampler_roots, s);
				if (root == layout.indirect_sampler_roots.end() ||
				    root->binary_search != (spec_smp.indirect_search_iterations > 0u)) {
					return false;
				}
			}
		}
	}
	if (candidate.compat.ready) {
		using Mode = ModuleCompatCache::DirectBufferMode;
		for (const auto& check : candidate.compat.direct_buffer_checks) {
			const auto& spec_buf = specialization.buffers[check.index];
			switch (check.mode) {
				case Mode::ExactMatch:
					if (spec_buf != candidate.specialization.buffers[check.index]) return false;
					break;
				case Mode::RequireScalarEmpty:
					if (spec_buf.indirect_root !=
					        ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
					    !spec_buf.scalar_empty) {
						return false;
					}
					break;
				case Mode::RequireInvalidFormat:
					if (spec_buf.indirect_root !=
					        ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
					    spec_buf.descriptor_format != Prospero::BufferFormat::kInvalid) {
						return false;
					}
					break;
				case Mode::DynamicPlain:
					if (spec_buf.indirect_root !=
					        ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
					    (spec_buf.packed_stride & ~0x3fffu) != check.expected_packed_high) {
						return false;
					}
					break;
				case Mode::DynamicUntypedFormatted:
					if (spec_buf.indirect_root !=
					    ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
						return false;
					}
					if (spec_buf.descriptor_format != Prospero::BufferFormat::kInvalid &&
					    ((spec_buf.packed_stride & ~0x3fffu) != check.expected_packed_high ||
					     spec_buf.descriptor_format != check.expected_format ||
					     spec_buf.descriptor_swizzle != check.expected_swizzle)) {
						return false;
					}
					break;
				case Mode::DynamicStrict:
					if (spec_buf.indirect_root !=
					        ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
					    (spec_buf.packed_stride & ~0x3fffu) != check.expected_packed_high ||
					    spec_buf.zero_stride_oob != check.expected_zero_oob ||
					    (spec_buf.descriptor_format == Prospero::BufferFormat::kInvalid) !=
					        check.expected_format_null ||
					    (check.check_untyped_fmt &&
					     (spec_buf.descriptor_format != check.expected_format ||
					      spec_buf.descriptor_swizzle != check.expected_swizzle))) {
						return false;
					}
					break;
			}
		}
		for (const auto& check : candidate.compat.indirect_base_checks) {
			const auto& spec_buf    = specialization.buffers[check.index];
			const bool  spec_active = spec_buf.indirect_root == check.index;
			if (!layout.dynamic_indirect_buffers) {
				if (check.cand_active || spec_active ||
				    candidate.specialization.buffers[check.index] != spec_buf) {
					return false;
				}
				continue;
			}
			if (check.cand_active != spec_active) return false;
			if (!spec_active) {
				if (candidate.specialization.buffers[check.index] != spec_buf) return false;
				continue;
			}
			if (check.live) {
				if (!check.has_root ||
				    check.binary_search != (spec_buf.indirect_search_iterations > 0u) ||
				    spec_buf.indirect_search_iterations > 17u) {
					return false;
				}
			}
		}
	} else {
		for (uint32_t i = 0; i < base_count; ++i) {
			const auto& base_info = candidate.info.info.buffers[i];
			const auto  usage     = GetDirectBufferUsage(resource_plan, i);
			if (!usage.has_indirect_descriptor) {
				const auto& cand_buf = candidate.specialization.buffers[i];
				const auto& spec_buf = specialization.buffers[i];
				if (cand_buf == spec_buf) continue;
				if (cand_buf.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
				    spec_buf.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
					return false;
				}
				if (!usage.has_vector_use) {
					if (usage.has_scalar_use && !base_info.live && cand_buf.scalar_empty &&
					    !spec_buf.scalar_empty) {
						return false;
					}
					continue;
				}
				if (usage.has_untyped_formatted_use && !usage.has_scalar_use &&
				    !usage.has_raw_or_typed_use &&
				    cand_buf.descriptor_format == Prospero::BufferFormat::kInvalid) {
					if (spec_buf.descriptor_format != Prospero::BufferFormat::kInvalid) return false;
					continue;
				}
				if (!base_info.live) {
					if (cand_buf.zero_stride_oob || (usage.has_scalar_use && cand_buf.scalar_empty)) {
						return false;
					}
					continue;
				}
				if (!layout.dynamic_buffer_strides) return false;
				if (usage.has_untyped_formatted_use && !usage.has_scalar_use &&
				    !usage.has_raw_or_typed_use &&
				    spec_buf.descriptor_format == Prospero::BufferFormat::kInvalid) {
					continue;
				}
				if ((cand_buf.packed_stride & ~0x3fffu) != (spec_buf.packed_stride & ~0x3fffu)) {
					return false;
				}
				if ((usage.has_scalar_use ||
				     (usage.has_untyped_formatted_use && usage.has_raw_or_typed_use)) &&
				    (cand_buf.zero_stride_oob != spec_buf.zero_stride_oob ||
				     (cand_buf.descriptor_format == Prospero::BufferFormat::kInvalid) !=
				         (spec_buf.descriptor_format == Prospero::BufferFormat::kInvalid))) {
					return false;
				}
				if (usage.has_untyped_formatted_use) {
					if (spec_buf.descriptor_format != cand_buf.descriptor_format ||
					    spec_buf.descriptor_swizzle != cand_buf.descriptor_swizzle) {
						return false;
					}
				}
				continue;
			}
			const bool cand_active = candidate.specialization.buffers[i].indirect_root == i;
			const bool spec_active = specialization.buffers[i].indirect_root == i;
			if (!layout.dynamic_indirect_buffers) {
				if (cand_active || spec_active ||
				    candidate.specialization.buffers[i] != specialization.buffers[i]) {
					return false;
				}
				continue;
			}
			if (cand_active != spec_active) return false;
			if (!spec_active) {
				if (candidate.specialization.buffers[i] != specialization.buffers[i]) return false;
				continue;
			}
			if (base_info.live) {
				const auto root = std::ranges::find_if(
				    layout.indirect_buffer_roots,
				    [i](const ShaderRecompiler::IR::IndirectBufferRoot& entry) {
					    return entry.resource == i;
				    });
				if (root == layout.indirect_buffer_roots.end()) return false;
				if (root->binary_search != (specialization.buffers[i].indirect_search_iterations > 0u) ||
				    specialization.buffers[i].indirect_search_iterations > 17u) {
					return false;
				}
			}
		}
	}
	if (!layout.dynamic_indirect_buffers) return true;
	const uint32_t buffer_capacity =
	    layout.descriptor_counts[static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::Buffers)];
	if (specialization.buffers.size() == base_count && layout.indirect_buffer_tables.empty()) {
		return layout.live_base_buffer_count <= buffer_capacity;
	}
	uint32_t live_children = 0u;
	std::array<uint32_t, ShaderRecompiler::IR::ShaderInfo::MaxBufferRoots> root_children {};
	for (size_t c = base_count; c < specialization.buffers.size(); ++c) {
		const uint32_t r = specialization.buffers[c].indirect_root;
		if (r >= base_count || specialization.buffers[r].indirect_root != r) return false;
		if (candidate.info.info.buffers[r].live) {
			++live_children;
			++root_children[r];
		}
	}
	if (layout.live_base_buffer_count + live_children > buffer_capacity) {
		return false;
	}
	const auto has_group = [](const ShaderRecompiler::IR::IndirectBufferTable& table,
	                          const ShaderRecompiler::IR::ResourceSpecialization::Buffer& buf) {
		const auto key = ShaderRecompiler::IR::MakeIndirectBufferGroup(
		    buf.packed_stride, buf.descriptor_format, buf.descriptor_swizzle,
		    table.check_format_swizzle);
		return std::ranges::find(table.groups, key) != table.groups.end();
	};
	for (const auto& table : layout.indirect_buffer_tables) {
		const uint32_t r = table.root_resource;
		if (1u + root_children[r] > table.map_capacity) return false;
		if (!has_group(table, specialization.buffers[r])) return false;
	}
	for (size_t c = base_count; c < specialization.buffers.size(); ++c) {
		const uint32_t r = specialization.buffers[c].indirect_root;
		for (const auto& table : layout.indirect_buffer_tables) {
			if (table.root_resource == r && !has_group(table, specialization.buffers[c])) {
				return false;
			}
		}
	}
	return true;
}

} // namespace

void PrepareModuleCompatCache(const ShaderRecompiler::IR::ResourcePlan& resource_plan,
                              ShaderModule&                             module) {
	auto& compat = module.compat;
	compat       = {};
	const auto& layout     = module.info.bindings;
	const uint32_t base_count = layout.dynamic_indirect_buffers
	                                ? layout.base_buffer_count
	                                : static_cast<uint32_t>(module.info.info.buffers.size());
	if (base_count != resource_plan.info.buffers.size() ||
	    module.specialization.buffers.size() < base_count ||
	    module.info.info.buffers.size() < base_count) {
		return;
	}
	compat.base_count = base_count;
	if (!layout.indirect_image_roots.empty()) {
		uint32_t compacted_count = 0u;
		for (const auto& img : module.specialization.images) {
			if (!img.fmask) ++compacted_count;
		}
		compat.indirect_image_root_state.assign(compacted_count, 0u);
		for (const auto& root : layout.indirect_image_roots) {
			if (root.resource < compat.indirect_image_root_state.size()) {
				compat.indirect_image_root_state[root.resource] = root.binary_search ? 2u : 1u;
			}
		}
	}
	if (!layout.indirect_sampler_roots.empty()) {
		compat.indirect_sampler_root_state.assign(module.specialization.samplers.size(), 0u);
		for (const auto& root : layout.indirect_sampler_roots) {
			if (root.resource < compat.indirect_sampler_root_state.size()) {
				compat.indirect_sampler_root_state[root.resource] = root.binary_search ? 2u : 1u;
			}
		}
	}
	using Mode = ModuleCompatCache::DirectBufferMode;
	for (uint32_t i = 0; i < base_count; ++i) {
		const auto& base_info = module.info.info.buffers[i];
		const auto  usage     = GetDirectBufferUsage(resource_plan, i);
		const auto& cand_buf  = module.specialization.buffers[i];
		if (usage.has_indirect_descriptor) {
			const auto root = std::ranges::find_if(
			    layout.indirect_buffer_roots,
			    [i](const ShaderRecompiler::IR::IndirectBufferRoot& entry) {
				    return entry.resource == i;
			    });
			const bool found = root != layout.indirect_buffer_roots.end();
			compat.indirect_base_checks.push_back({
			    .index         = i,
			    .cand_active   = cand_buf.indirect_root == i,
			    .live          = base_info.live,
			    .has_root      = found,
			    .binary_search = found && root->binary_search,
			});
			continue;
		}
		if (cand_buf.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer) {
			compat.direct_buffer_checks.push_back({.index = i, .mode = Mode::ExactMatch});
			continue;
		}
		if (!usage.has_vector_use) {
			if (usage.has_scalar_use && !base_info.live && cand_buf.scalar_empty) {
				compat.direct_buffer_checks.push_back(
				    {.index = i, .mode = Mode::RequireScalarEmpty});
			}
			continue;
		}
		if (usage.has_untyped_formatted_use && !usage.has_scalar_use &&
		    !usage.has_raw_or_typed_use &&
		    cand_buf.descriptor_format == Prospero::BufferFormat::kInvalid) {
			compat.direct_buffer_checks.push_back(
			    {.index = i, .mode = Mode::RequireInvalidFormat});
			continue;
		}
		if (!base_info.live) {
			if (cand_buf.zero_stride_oob || (usage.has_scalar_use && cand_buf.scalar_empty)) {
				compat.direct_buffer_checks.push_back({.index = i, .mode = Mode::ExactMatch});
			}
			continue;
		}
		if (!layout.dynamic_buffer_strides) {
			compat.direct_buffer_checks.push_back({.index = i, .mode = Mode::ExactMatch});
			continue;
		}
		if (usage.has_untyped_formatted_use && !usage.has_scalar_use &&
		    !usage.has_raw_or_typed_use) {
			compat.direct_buffer_checks.push_back({
			    .index                = i,
			    .mode                 = Mode::DynamicUntypedFormatted,
			    .expected_packed_high = cand_buf.packed_stride & ~0x3fffu,
			    .expected_format      = cand_buf.descriptor_format,
			    .expected_swizzle     = cand_buf.descriptor_swizzle,
			});
			continue;
		}
		if (usage.has_scalar_use ||
		    (usage.has_untyped_formatted_use && usage.has_raw_or_typed_use)) {
			compat.direct_buffer_checks.push_back({
			    .index                = i,
			    .mode                 = Mode::DynamicStrict,
			    .check_untyped_fmt    = usage.has_untyped_formatted_use != 0,
			    .expected_packed_high = cand_buf.packed_stride & ~0x3fffu,
			    .expected_format      = cand_buf.descriptor_format,
			    .expected_swizzle     = cand_buf.descriptor_swizzle,
			    .expected_zero_oob    = cand_buf.zero_stride_oob,
			    .expected_format_null =
			        cand_buf.descriptor_format == Prospero::BufferFormat::kInvalid,
			});
			continue;
		}
		compat.direct_buffer_checks.push_back({
		    .index                = i,
		    .mode                 = Mode::DynamicPlain,
		    .expected_packed_high = cand_buf.packed_stride & ~0x3fffu,
		});
	}
	compat.ready = true;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 ShaderRecompiler::IR::PushData::Window  push_data,
                                                 bool use_promoted) {
	auto& plan    = use_promoted ? promoted.resource_plan : resource_plan;
	auto& res     = use_promoted ? promoted.resources : resources;
	auto& spec    = use_promoted ? promoted.specialization : specialization;
	auto& mods    = use_promoted ? promoted.modules : modules;
	auto& last_ix = use_promoted ? promoted.last_module_index : last_module_index;
	EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(plan, runtime, res, spec));
	const auto matches = [&](ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    !IsCompatibleModuleSpecialization(plan, candidate, spec)) {
			return false;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, FunctionCode())) return false;
		}
		return true;
	};
	if (last_ix < mods.size() && matches(mods[last_ix])) {
		return &mods[last_ix];
	}
	for (size_t idx = mods.size(); idx-- > 0;) {
		if (idx == last_ix) continue;
		if (matches(mods[idx])) {
			last_ix = idx;
			return &mods[idx];
		}
	}
	return nullptr;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data,
                                           bool                                   use_promoted) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	auto&      plan    = use_promoted ? program.promoted.resource_plan : program.resource_plan;
	auto&      spec    = use_promoted ? program.promoted.specialization : program.specialization;
	auto&      mods    = use_promoted ? program.promoted.modules : program.modules;
	auto&      last_ix = use_promoted ? program.promoted.last_module_index : program.last_module_index;
	const auto profile = SpirvProfile(m_graphics);
	options.profile    = &profile;
	const auto compile_spec =
	    CanonicalizeModuleSpecialization(plan, mods, spec, profile.dynamic_indirect_buffers);
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
	                                               compile_spec, push_data);
	auto info = std::move(result.program).TakeCompiledInfo();

	// The same inputs give the same module id across runs.
	const auto function_code = program.FunctionCode();
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            info.bindings.push_data_start_dword, compile_spec,
	                            plan.keep_payload_scalar_reads_on_gpu,
	                            plan.keep_raw_buffers_on_gpu);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	const auto id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	const auto* stage = ShaderRecompiler::StageName(key.stage);
	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage, key.hash, id));
	ValidateShaderSpirv(stage, key.hash, result.spirv, profile.maintenance8);
	auto& module = mods.emplace_back(ShaderModule {
	    .id             = id,
	    .module         = CompileSPV(result.spirv, m_graphics.device),
	    .info           = std::move(info),
	    .specialization = compile_spec,
	    .function_code  = {function_code.begin(), function_code.end()},
	});
	PrepareModuleCompatCache(plan, module);
	last_ix = mods.size() - 1u;
	m_compiled[static_cast<size_t>(key.stage)]++;
	// Guest geometry shaders are compiled through the host mesh stage.
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	// Programs with GPU-selected calls depend on their callees' current code, and
	// raw-buffer BDA promotions bind run-specific observed guest write ranges.
	if (program.call_source == nullptr && !use_promoted && !plan.keep_raw_buffers_on_gpu) {
		StoreModule(key, program, module, result.spirv);
	}
	return module;
}

namespace {

bool SourceHasMemoryRead(const ShaderRecompiler::IR::ResourcePlan& plan, uint32_t source_index) {
	if (source_index >= plan.descriptor_sources.size()) {
		return false;
	}
	const auto&                                            source = plan.descriptor_sources[source_index];
	std::vector<ShaderRecompiler::IR::Value>               work;
	std::unordered_set<const ShaderRecompiler::IR::Inst*>  visited;
	work.reserve(source.dword_count);
	for (uint32_t w = 0; w < source.dword_count; ++w) {
		work.push_back(source.dwords[w]);
	}
	while (!work.empty()) {
		const auto v = work.back().Resolve();
		work.pop_back();
		if (v.IsImmediate()) continue;
		const auto* inst = v.TryInstruction();
		if (inst == nullptr || !visited.insert(inst).second) continue;
		const auto op = inst->GetOpcode();
		if (op == ShaderRecompiler::IR::ValueOpcode::LoadAddressU32 ||
		    op == ShaderRecompiler::IR::ValueOpcode::ReadConstBuffer ||
		    op == ShaderRecompiler::IR::ValueOpcode::ReadConst) {
			return true;
		}
		for (size_t i = 0; i < inst->NumArgs(); ++i) {
			work.push_back(inst->Arg(i));
		}
	}
	return false;
}

void CoalesceGuestRanges(std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	if (ranges.size() <= 1u) return;
	std::ranges::sort(ranges, [](const auto& a, const auto& b) {
		return a.first != b.first ? a.first < b.first : a.second < b.second;
	});
	size_t out = 0;
	for (size_t i = 1; i < ranges.size(); ++i) {
		const uint64_t prev_end = ranges[out].first + ranges[out].second;
		const uint64_t cur_end  = ranges[i].first + ranges[i].second;
		if (ranges[i].first <= prev_end) {
			if (cur_end > prev_end) {
				ranges[out].second = cur_end - ranges[out].first;
			}
		} else {
			ranges[++out] = ranges[i];
		}
	}
	ranges.resize(out + 1u);
}

uint32_t ComputeSrtUserDataMask(const ShaderRecompiler::IR::ResourcePlan& plan) {
	std::vector<ShaderRecompiler::IR::Value>              work;
	std::unordered_set<const ShaderRecompiler::IR::Inst*> visited;
	for (const auto& read: plan.srt_reads) {
		if (!read.value.IsEmpty()) {
			work.push_back(read.value);
		}
	}
	for (const auto& buf: plan.info.buffers) {
		if (!SourceHasMemoryRead(plan, buf.source)) continue;
		const auto& source = plan.descriptor_sources[buf.source];
		for (uint32_t w = 0; w < source.dword_count; ++w) {
			if (!source.dwords[w].IsEmpty()) {
				work.push_back(source.dwords[w]);
			}
		}
	}
	for (const auto& block: plan.control_flow) {
		if (!block.condition.IsEmpty()) {
			work.push_back(block.condition);
		}
	}
	uint32_t mask = 0u;
	while (!work.empty()) {
		const auto v = work.back().Resolve();
		work.pop_back();
		if (v.IsEmpty() || v.IsImmediate()) continue;
		const auto* inst = v.TryInstruction();
		if (inst == nullptr || !visited.insert(inst).second) continue;
		if (inst->GetOpcode() == ShaderRecompiler::IR::ValueOpcode::GetUserData) {
			const uint32_t reg = ShaderRecompiler::IR::RegIndex(inst->Arg(0).ScalarRegister());
			if (reg >= plan.user_data_base && reg - plan.user_data_base < 32u) {
				mask |= 1u << (reg - plan.user_data_base);
			}
			continue;
		}
		for (size_t i = 0; i < inst->NumArgs(); ++i) {
			if (!inst->Arg(i).IsEmpty()) {
				work.push_back(inst->Arg(i));
			}
		}
	}
	return mask;
}

uint64_t HashMaskedUserData(std::span<const uint32_t> user_data, uint32_t mask) {
	uint64_t h    = 0xcbf29ce484222325ull ^ mask;
	uint32_t bits = mask;
	while (bits != 0u) {
		const uint32_t slot = static_cast<uint32_t>(std::countr_zero(bits));
		bits &= bits - 1u;
		const uint32_t val = slot < user_data.size() ? user_data[slot] : 0u;
		h ^= val;
		h *= 0x100000001b3ull;
	}
	return h;
}

bool AreObservedWriteRangesMapped(const RenderContext&                              context,
                                  const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	for (const auto& [begin, size]: ranges) {
		if (size == 0u || !context.IsMapped(begin, size)) {
			return false;
		}
	}
	return true;
}

} // namespace

bool PipelineCache::RecordObservedRawSrtBuffers(
    const ShaderRecompiler::IR::ResourcePlan&     plan,
    const ShaderRecompiler::IR::ResourceSnapshot& resources,
    Program::RawSrtObservation&                   obs_state) {
	const auto&  buffers = plan.info.buffers;
	const size_t count   = std::min(buffers.size(), resources.buffers.size());
	if (obs_state.buffers.size() < buffers.size()) {
		obs_state.buffers.resize(buffers.size());
	}
	bool changed = false;
	for (size_t i = 0; i < count; ++i) {
		const auto& meta = buffers[i];
		auto&       obs  = obs_state.buffers[i];
		obs.written |= meta.written;
		const auto desc = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if (desc.Type() != 0u) continue;
		const uint64_t addr = desc.Base48();
		const uint64_t size = ShaderRecompiler::IR::BufferBindingSize(meta, desc);
		if (addr == 0 || size == 0 || UINT64_MAX - addr < size) continue;
		if (desc.NumRecords() == UINT32_MAX || size >= (uint64_t {1} << 30u)) {
			if (!obs.sentinel) {
				obs.sentinel = true;
				changed      = true;
			}
			continue;
		}
		const uint64_t end = addr + size;
		if (obs.samples > 0 && (addr != obs.last_addr || size != obs.last_size)) {
			obs.moved = true;
		}
		obs.min_addr  = std::min(obs.min_addr, addr);
		obs.max_end   = std::max(obs.max_end, end);
		obs.last_addr = addr;
		obs.last_size = size;
		if (obs.samples == 0) {
			changed = true;
		}
		++obs.samples;
		if (!obs.overflowed) {
			bool covered = false;
			for (const auto& [r_begin, r_size]: obs.discrete_ranges) {
				if (addr >= r_begin && end <= r_begin + r_size) {
					covered = true;
					break;
				}
			}
			if (!covered) {
				obs.discrete_ranges.emplace_back(addr, size);
				CoalesceGuestRanges(obs.discrete_ranges);
				changed = true;
				if (obs.discrete_ranges.size() > Program::ObservedBufferRange::kMaxDiscreteRanges) {
					obs.overflowed = true;
					obs.discrete_ranges.clear();
				}
			}
		}
	}
	if (changed) {
		obs_state.ranges_dirty = true;
	}
	return changed;
}

bool PipelineCache::TryBuildObservedIndirectRanges(RenderContext&                            context,
                                                   const ShaderRecompiler::IR::ResourcePlan& plan,
                                                   Program::RawSrtObservation& obs_state,
                                                   std::string*                reject_reason) {
	constexpr uint64_t kMaxObservedStaticBytes = 16ull * 1024 * 1024;
	constexpr uint64_t kMaxObservedPoolBytes   = 32ull * 1024 * 1024;
	const auto&        buffers                 = plan.info.buffers;
	auto&              cache                   = context.GetBufferCache();
	obs_state.ranges_dirty                     = false;
	std::vector<std::pair<uint64_t, uint64_t>> write_ranges;
	std::vector<std::pair<uint64_t, uint64_t>> read_ranges;

	for (size_t i = 0; i < buffers.size() && i < obs_state.buffers.size(); ++i) {
		if (!SourceHasMemoryRead(plan, buffers[i].source)) {
			continue;
		}
		const auto& obs = obs_state.buffers[i];
		if (obs.written) {
			if (obs.samples == 0) {
				if (reject_reason != nullptr) {
					*reject_reason = fmt::format("buf[{}]_samples=0", i);
				}
				return false;
			}
			if (obs.sentinel || obs.min_addr >= obs.max_end) {
				obs_state.rejected = true;
				if (reject_reason != nullptr) {
					*reject_reason = fmt::format("buf[{}]_sentinel", i);
				}
				return false;
			}
			if (!obs.overflowed && !obs.discrete_ranges.empty()) {
				uint64_t total_bytes = 0;
				for (const auto& [b, s]: obs.discrete_ranges) {
					if (s == 0 || !context.IsMapped(b, s)) {
						obs_state.rejected = true;
						if (reject_reason != nullptr) {
							*reject_reason = fmt::format("buf[{}]_discrete_unmapped", i);
						}
						return false;
					}
					total_bytes += s;
				}
				if (total_bytes > kMaxObservedStaticBytes) {
					obs_state.rejected = true;
					if (reject_reason != nullptr) {
						*reject_reason = fmt::format("buf[{}]_discrete_too_large_{}MB", i,
						                             total_bytes / (1024 * 1024));
					}
					return false;
				}
				for (const auto& range: obs.discrete_ranges) {
					write_ranges.push_back(range);
				}
			} else {
				const uint64_t begin = Common::AlignDown(obs.min_addr, BufferCache::CACHING_PAGESIZE);
				const uint64_t end   = Common::AlignUp(obs.max_end, BufferCache::CACHING_PAGESIZE);
				if (end > begin && end - begin <= kMaxObservedStaticBytes &&
				    !cache.IsRegionCpuModified(begin, end - begin) &&
				    context.IsMapped(begin, end - begin)) {
					write_ranges.emplace_back(begin, end - begin);
				} else {
					obs_state.rejected = true;
					if (reject_reason != nullptr) {
						const uint64_t span    = end > begin ? (end - begin) : 0u;
						const bool     mapped  = span > 0 && context.IsMapped(begin, span);
						const bool     cpu_mod = span > 0 && cache.IsRegionCpuModified(begin, span);
						*reject_reason = fmt::format("buf[{}]_overflow_span={}MB_cpuMod={}_mapped={}",
						                             i, span / (1024 * 1024), cpu_mod ? 1 : 0,
						                             mapped ? 1 : 0);
					}
					return false;
				}
			}
		} else if (obs.samples > 0 && !obs.sentinel && obs.min_addr < obs.max_end) {
			if (!obs.overflowed && !obs.discrete_ranges.empty()) {
				for (const auto& [b, s]: obs.discrete_ranges) {
					if (s <= kMaxObservedPoolBytes && context.IsMapped(b, s)) {
						read_ranges.emplace_back(b, s);
					}
				}
			} else {
				const uint64_t size = obs.max_end - obs.min_addr;
				if (size <= kMaxObservedPoolBytes && context.IsMapped(obs.min_addr, size)) {
					read_ranges.emplace_back(obs.min_addr, size);
				}
			}
		}
	}

	CoalesceGuestRanges(write_ranges);
	CoalesceGuestRanges(read_ranges);
	obs_state.write_ranges = std::move(write_ranges);
	obs_state.read_ranges  = std::move(read_ranges);
	return true;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const auto     user_data = std::span(params.user_data).first(params.user_data_count);
	const uint64_t clean_backing_epoch =
	    m_context != nullptr ? Libs::LibKernel::Memory::GetBackingMappingEpoch() : 0u;
	ShaderGuestReadContext read_context {.context             = m_context,
	                                     .clean_backing_epoch = clean_backing_epoch};
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .userdata                   = &read_context,
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .has_gpu_dirty_memory       = m_context != nullptr ? HasShaderGuestGpuDirtyMemory : nullptr,
	    .image_heap                 = m_image_heap,
	    .validate_speculative =
	        m_context != nullptr ? ValidateSpeculativeResources : nullptr,
	    .clean_backing_epoch = clean_backing_epoch,
	};
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage            = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base   = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
		runtime.workgroup_counts           = input_info.workgroup_counts;
		runtime.workgroup_sizes            = input_info.threads_num;
		runtime.indirect_args_address      = input_info.indirect_args_address;
		runtime.dispatch_thread_dimensions = input_info.dispatch_thread_dimensions;
	}
	m_lookup_key.stage           = options.stage;
	m_lookup_key.hash            = params.hash;
	m_lookup_key.user_data_count = params.user_data_count;
	BuildStageStaticKey(input_info, m_lookup_key.static_state);
	auto entry = m_program_cache.find(m_lookup_key);
	const auto bind = [&](const ShaderModule&                               module,
	                      const ShaderRecompiler::IR::ResourceSnapshot&     res,
	                      const ShaderRecompiler::IR::ResourceSpecialization& spec,
	                      const std::vector<std::pair<uint64_t, uint64_t>>* write_ranges = nullptr,
	                      const std::vector<std::pair<uint64_t, uint64_t>>* read_ranges = nullptr) {
		input_info.stage = {.module                = &module,
		                    .resources             = &res,
		                    .specialization        = &spec,
		                    .indirect_write_ranges = write_ranges,
		                    .indirect_read_ranges  = read_ranges};
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	bool                        source_changed           = false;
	bool                        promote_gpu_scalar_reads = false;
	bool                        promote_raw_buffers      = false;
	bool                        compile_promoted_variant = false;
	Program::RawSrtObservation* obs_state                = nullptr;
	if (entry != m_program_cache.end()) {
		auto& cached = entry->second;
		if (cached.skip_dispatch) return nullptr;
		uint64_t cur_map_epoch = 0;
		if (options.stage == ShaderType::Compute && m_context != nullptr && !cached.call_source &&
		    cached.resource_plan.has_promotable_raw_buffer_srt) {
			if (!cached.srt_mask_computed) {
				cached.srt_user_data_mask = ComputeSrtUserDataMask(cached.resource_plan);
				cached.srt_mask_computed  = true;
			}
			cur_map_epoch = m_context->MappingEpoch();
			if (cached.sig_map_epoch != cur_map_epoch) {
				cached.sig_map_epoch              = cur_map_epoch;
				cached.sig_observations.clear();
				cached.global_observation         = {};
				cached.use_global_srt_observation = false;
			}
			const uint64_t srt_sig = HashMaskedUserData(user_data, cached.srt_user_data_mask);
			if (!cached.use_global_srt_observation) {
				auto it = cached.sig_observations.find(srt_sig);
				if (it == cached.sig_observations.end()) {
					const size_t sz           = cached.sig_observations.size();
					bool         any_repeated = false;
					bool         any_hot_or_ready = false;
					for (const auto& [k, v]: cached.sig_observations) {
						if (v.seen_hits >= 2u || v.gpu_dirty_hits >= 2u || v.ranges_ready) {
							any_repeated = true;
						}
						if (v.ranges_ready || v.seen_hits >= 4u || v.gpu_dirty_hits >= 4u) {
							any_hot_or_ready = true;
						}
					}
					if (sz >= Program::kFastRingSrtThreshold && !any_repeated) {
						cached.use_global_srt_observation = true;
						cached.sig_observations.clear();
						cached.global_observation = {};
						obs_state                 = &cached.global_observation;
					} else if (sz >= Program::kMaxTrackedSrtSignatures) {
						auto cold_it = cached.sig_observations.end();
						if (any_hot_or_ready) {
							for (auto cand = cached.sig_observations.begin();
							     cand != cached.sig_observations.end(); ++cand) {
								if (!cand->second.ranges_ready && cand->second.seen_hits <= 1u &&
								    cand->second.gpu_dirty_hits <= 1u) {
									cold_it = cand;
									break;
								}
							}
						}
						if (cold_it != cached.sig_observations.end()) {
							cached.sig_observations.erase(cold_it);
							obs_state = &cached.sig_observations[srt_sig];
						} else {
							cached.use_global_srt_observation = true;
							cached.sig_observations.clear();
							cached.global_observation = {};
							obs_state                 = &cached.global_observation;
						}
					} else {
						obs_state = &cached.sig_observations[srt_sig];
					}
				} else {
					obs_state = &it->second;
				}
			} else {
				obs_state = &cached.global_observation;
			}
			if (obs_state->ranges_ready &&
			    !AreObservedWriteRangesMapped(*m_context, obs_state->write_ranges)) {
				*obs_state = {};
			}
			if (cached.promoted.compiled && obs_state->ranges_ready) {
				if (ShaderModule* pmod = cached.FindModule<false>(runtime, push_data, true)) {
					return bind(*pmod, cached.promoted.resources, cached.promoted.specialization,
					            &obs_state->write_ranges, &obs_state->read_ranges);
				}
				compile_promoted_variant = true;
			}
		}

		if (!compile_promoted_variant) {
			ShaderModule*  module = nullptr;
			const uint64_t srt_gpu_dirty_before = ShaderRecompiler::IR::SrtWalkerGpuDirtyReadCount();
			if (cached.call_source) {
				source_changed = cached.RefreshCallSource(runtime);
				if (!source_changed) module = cached.FindModule<true>(runtime, push_data, false);
			} else {
				module = cached.FindModule<false>(runtime, push_data, false);
			}
			if (module != nullptr && obs_state != nullptr) {
				++obs_state->seen_hits;
				if (!obs_state->rejected) {
					(void)RecordObservedRawSrtBuffers(cached.resource_plan, cached.resources,
					                                  *obs_state);
				}
			}
			const bool hit_gpu_dirty =
			    read_context.hit_gpu_dirty ||
			    ShaderRecompiler::IR::SrtWalkerGpuDirtyReadCount() != srt_gpu_dirty_before;
			if (obs_state != nullptr && !obs_state->rejected &&
			    (hit_gpu_dirty || cached.promoted.compiled) &&
			    (module == nullptr ||
			     (!module->info.info.ray_query && !module->info.info.bvh &&
			      !module->info.info.bvh8))) {
				if (obs_state->gpu_dirty_hits == 0) {
					obs_state->mapping_epoch = cur_map_epoch;
				}
				++obs_state->gpu_dirty_hits;
				const uint64_t cur_frame =
				    m_context->HasGpu() ? m_context->GetGpu().GetFrameNum()
				                        : obs_state->gpu_dirty_hits;
				if (cur_frame != obs_state->last_frame) {
					obs_state->last_frame = cur_frame;
					++obs_state->gpu_dirty_frames;
				}
				const uint32_t min_req = cached.promoted.compiled ? 2u : 4u;
				if (obs_state->gpu_dirty_hits >= min_req &&
				    obs_state->gpu_dirty_frames >= min_req && obs_state->ranges_dirty) {
					std::string reason;
					if (TryBuildObservedIndirectRanges(*m_context, cached.resource_plan, *obs_state,
					                                   &reason)) {
						obs_state->mapping_epoch = cur_map_epoch;
						obs_state->ranges_ready  = true;
						if (!cached.promoted.compiled) {
							promote_raw_buffers = true;
						}
					} else {
						if (!cached.promo_skip_logged) {
							cached.promo_skip_logged = true;
							PipelineCacheLog(
							    "PipelineCache: raw/scalar SRT promotion skipped shader=0x{:016x} "
							    "reason={} mode={} sigs={}",
							    params.hash, reason,
							    cached.use_global_srt_observation ? "global" : "per_sig",
							    cached.sig_observations.size());
						}
					}
				}
			}
			if (hit_gpu_dirty && options.stage == ShaderType::Compute && m_context != nullptr &&
			    !cached.resource_plan.has_promotable_raw_buffer_srt && !cached.promo_skip_logged) {
				if (!cached.resource_plan.has_payload_scalar_reads) {
					++cached.gpu_dirty_srt_hits;
				}
				if (cached.gpu_dirty_srt_hits >= 3u) {
					cached.promo_skip_logged = true;
					PipelineCacheLog(
					    "PipelineCache: raw/scalar SRT not promotable in IR shader=0x{:016x} "
					    "imgs={} samps={} rt={}/{}/{}",
					    params.hash, cached.resource_plan.info.images.size(),
					    cached.resource_plan.info.samplers.size(),
					    module != nullptr && module->info.info.ray_query ? 1 : 0,
					    module != nullptr && module->info.info.bvh ? 1 : 0,
					    module != nullptr && module->info.info.bvh8 ? 1 : 0);
				}
			}
			if (!promote_raw_buffers && hit_gpu_dirty &&
			    cached.resource_plan.has_payload_scalar_reads &&
			    !cached.resource_plan.keep_payload_scalar_reads_on_gpu &&
			    (module == nullptr ||
			     (!module->info.info.bvh &&
			      (!module->info.info.ray_query || module->info.info.bvh8)))) {
				if (++cached.gpu_dirty_srt_hits >= 2u) {
					promote_gpu_scalar_reads = true;
				}
			}
			if (module != nullptr && !promote_gpu_scalar_reads && !promote_raw_buffers) {
				return bind(*module, cached.resources, cached.specialization);
			}
		}
	}

	const bool compiling_promoted = promote_raw_buffers || compile_promoted_variant;
	options.shader_hash     = params.hash;
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	options.dump_ir         = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	options.keep_payload_scalar_reads_on_gpu =
	    promote_gpu_scalar_reads || compiling_promoted ||
	    (entry != m_program_cache.end() &&
	     entry->second.resource_plan.keep_payload_scalar_reads_on_gpu);
	options.keep_raw_buffers_on_gpu = compiling_promoted;
	ShaderRecompiler::ShaderSource source;
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
			return nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (!current->calls.empty()) {
			if (entry == m_program_cache.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == m_program_cache.end()) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		}).first;
		auto& program = entry->second;
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization));
	} else if (promote_raw_buffers) {
		auto& program = entry->second;
		program.promoted.resource_plan =
		    ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.promoted.resource_plan, runtime, program.promoted.resources,
		    program.promoted.specialization));
		program.promoted.compiled = true;
		PipelineCacheLog(
		    "PipelineCache: promoted raw/scalar SRT buffers to GPU BDA "
		    "shader=0x{:016x} mode={} write_ranges={} read_ranges={} srt_reads_after={}",
		    params.hash, program.use_global_srt_observation ? "global" : "per_sig",
		    obs_state->write_ranges.size(), obs_state->read_ranges.size(),
		    program.promoted.resource_plan.srt_reads.size());
		return bind(CompileModule(program, entry->first, options, std::move(translated), push_data,
		                          true),
		            program.promoted.resources, program.promoted.specialization,
		            &obs_state->write_ranges, &obs_state->read_ranges);
	} else if (compile_promoted_variant) {
		auto& program = entry->second;
		return bind(CompileModule(program, entry->first, options, std::move(translated), push_data,
		                          true),
		            program.promoted.resources, program.promoted.specialization,
		            &obs_state->write_ranges, &obs_state->read_ranges);
	} else if (promote_gpu_scalar_reads) {
		auto& program = entry->second;
		for (const auto& old_module: program.modules) {
			m_retired_modules.push_back(old_module.module);
		}
		program.modules.clear();
		program.last_module_index = 0;
		program.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		program.srt_mask_computed          = false;
		program.use_global_srt_observation = false;
		program.sig_observations.clear();
		program.global_observation = {};
		EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization));
	} else if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		for (auto& mod : entry->second.modules) {
			PrepareModuleCompatCache(entry->second.resource_plan, mod);
		}
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data, false)) {
			return bind(*module, entry->second.resources, entry->second.specialization);
		}
	}
	return bind(CompileModule(entry->second, entry->first, options, std::move(translated),
	                          push_data, false),
	            entry->second.resources, entry->second.specialization);
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store,
                             RenderContext*                         context)
    : m_graphics(graphics), m_image_heap(image_heap), m_context(context),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	InitializeDriverCache();
	WarmUp(shader_store);
}

PipelineCache::~PipelineCache() {
	Save();
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
		for (const auto& module: program.promoted.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	for (const auto module: m_retired_modules) {
		m_graphics.device.destroyShaderModule(module, nullptr);
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		if (file_size >= signature.size() + sizeof(uint64_t) &&
		    file_size <= std::numeric_limits<uint32_t>::max()) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size()) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	if (m_driver_cache_dirty) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state) {
	const auto& context           = command.GetRegisters();
	const auto& user_config       = command.GetUserConfig();
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = command.GetShaders().GetVs();
	const auto& pixel_regs        = command.GetShaders().GetPs();
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records.
		if (state.indirect_draw &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		pixel_info.object_primitive_id = object_primitive_id;
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	if (pixel_active) {
		const auto& pixel_module = *GetProgram(pixel_params, pixel_info, push_data);
		for (const auto& output: pixel_module.info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	bool       hs_reads_patched_sgpr = false;
	const bool check_hs_patched =
	    tess_active && vertex_info[0].indirect_draw &&
	    state.indirect_offsets != ShaderIndirectOffsets {};
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		GetProgram(vertex_params[i], vertex_info[i], push_data);
		if (i == 1u && check_hs_patched && vertex_info[1].stage.module != nullptr) {
			const auto  hs_entry = m_program_cache.find(m_lookup_key);
			const auto& hs_regs  = vertex_info[1].stage.module->info.info.user_data_registers;
			const auto  hs_uses_slot = [&](uint8_t slot) {
				if (slot == ShaderIndirectOffsets::None) {
					return false;
				}
				const uint32_t reg = 8u + slot;
				if (std::ranges::find(hs_regs, reg) != hs_regs.end()) {
					return true;
				}
				if (hs_entry != m_program_cache.end()) {
					for (const auto& inst: hs_entry->second.resource_plan.value_storage) {
						if (inst.GetOpcode() == ShaderRecompiler::IR::ValueOpcode::GetUserData &&
						    ShaderRecompiler::IR::RegIndex(inst.Arg(0).ScalarRegister()) == reg) {
							return true;
						}
					}
				}
				return false;
			};
			hs_reads_patched_sgpr = hs_uses_slot(state.indirect_offsets.vertex) ||
			                        hs_uses_slot(state.indirect_offsets.instance) ||
			                        hs_uses_slot(state.indirect_offsets.draw_index);
		}
	}
	if (hs_reads_patched_sgpr) {
		vertex_info[0].indirect_draw = false;
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const auto* module = GetProgram(params, input_info, push_data);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
	auto& pipeline        = iter->second;
	if (!inserted) {
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	}
	StorePipeline(key);
	CheckpointDriverCache();

	return pipeline;
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	const auto& module = *input_info.stage.module;

	auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
	auto& pipeline        = iter->second;
	if (!inserted) {
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, module, m_driver_cache);
	}
	CheckpointDriverCache();

	return pipeline;
}
} // namespace Libs::Graphics
