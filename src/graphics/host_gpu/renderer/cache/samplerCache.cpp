#include "graphics/host_gpu/renderer/cache/samplerCache.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

namespace Libs::Graphics {

bool SamplerCache::ParseForceAniso16Env(const char* env_value, bool default_value) noexcept {
	if (env_value == nullptr) {
		return default_value;
	}
	const char* begin = env_value;
	while (*begin != '\0' && std::isspace(static_cast<unsigned char>(*begin)) != 0) {
		++begin;
	}
	const char* end = begin;
	while (*end != '\0') {
		++end;
	}
	while (end > begin && std::isspace(static_cast<unsigned char>(*(end - 1))) != 0) {
		--end;
	}
	if (begin == end) {
		return default_value;
	}
	std::string lower;
	lower.reserve(static_cast<size_t>(end - begin));
	for (const char* p = begin; p < end; ++p) {
		lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
	}
	if (lower == "1" || lower == "on" || lower == "true" || lower == "yes") {
		return true;
	}
	if (lower == "0" || lower == "off" || lower == "false" || lower == "no") {
		return false;
	}
	return default_value;
}

float SamplerCache::ResolveAnisoRatio(bool aniso_enabled, bool compare_enabled, float guest_ratio,
                                      float max_device_aniso, bool force_aniso_16) noexcept {
	if (!aniso_enabled) {
		return 1.0f;
	}
	float ratio = guest_ratio;
	if (force_aniso_16 && !compare_enabled) {
		ratio = std::max(ratio, 16.0f);
	}
	return std::clamp(ratio, 1.0f, std::max(1.0f, max_device_aniso));
}

SamplerCache::SamplerCache(GraphicContext& graphics): m_graphics(graphics) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	if (const char* env = std::getenv("KYTY_ANISO_16"); env != nullptr) {
		const bool if_false = ParseForceAniso16Env(env, false);
		const bool if_true  = ParseForceAniso16Env(env, true);
		if (if_false == if_true) {
			m_env_force_aniso_16 = if_false;
		}
	}
}

SamplerCache::~SamplerCache() {
	for (const auto& [key, sampler]: m_samplers) {
		(void)key;
		m_graphics.device.destroySampler(sampler, nullptr);
	}
}

vk::Sampler SamplerCache::GetSampler(const ShaderSamplerResource& r, bool integer_border,
                                     bool force_depth_compare) {
	const bool     compare = force_depth_compare || r.DepthCompareFunc() != 0;
	const bool     force_aniso_16 = m_env_force_aniso_16.value_or(Config::ForceAniso16Enabled());
	const uint32_t flags = (integer_border ? 1u : 0u) | (compare ? 2u : 0u) |
	                       (force_aniso_16 ? 4u : 0u);
	const SamplerKey key {r.fields[0] & ~(1u << 15u), r.fields[1], r.fields[2], r.fields[3], flags};
	if (auto iter = m_samplers.find(key); iter != m_samplers.end()) {
		return iter->second;
	}

	float      aniso_ratio = 1.0f;
	const auto mag_filter  = r.XyMagFilter();
	const auto min_filter  = r.XyMinFilter();

	auto is_aniso_filter = [](uint8_t filter) {
		switch (static_cast<Prospero::SamplerFilter>(filter)) {
			case Prospero::SamplerFilter::kAnisoPoint:
			case Prospero::SamplerFilter::kAnisoLinear: return true;
			case Prospero::SamplerFilter::kPoint:
			case Prospero::SamplerFilter::kBilinear: return false;
			default: EXIT("unknown sampler filter: %u\n", filter);
		}
		return false;
	};

	auto to_vk_filter = [](uint8_t filter) {
		switch (static_cast<Prospero::SamplerFilter>(filter)) {
			case Prospero::SamplerFilter::kPoint:
			case Prospero::SamplerFilter::kAnisoPoint: return vk::Filter::eNearest;
			case Prospero::SamplerFilter::kBilinear:
			case Prospero::SamplerFilter::kAnisoLinear: return vk::Filter::eLinear;
			default: EXIT("unknown sampler filter: %u\n", filter);
		}
		return vk::Filter::eNearest;
	};

	const bool aniso = is_aniso_filter(mag_filter) || is_aniso_filter(min_filter);
	if (aniso) {
		switch (static_cast<Prospero::SamplerAnisoRatio>(r.MaxAnisoRatio())) {
			case Prospero::SamplerAnisoRatio::kOne: aniso_ratio = 1.0f; break;
			case Prospero::SamplerAnisoRatio::kTwo: aniso_ratio = 2.0f; break;
			case Prospero::SamplerAnisoRatio::kFour: aniso_ratio = 4.0f; break;
			case Prospero::SamplerAnisoRatio::kEight: aniso_ratio = 8.0f; break;
			case Prospero::SamplerAnisoRatio::kSixteen:
			// Reserved encodings 5-7 fall back to the maximum ratio.
			default: aniso_ratio = 16.0f; break;
		}
		const float max_device_aniso =
		    m_graphics.GetPhysicalDeviceProperties().limits.maxSamplerAnisotropy;
		aniso_ratio = ResolveAnisoRatio(true, compare, aniso_ratio, max_device_aniso,
		                                force_aniso_16);
	}

	const auto mip_filter = r.MipFilter();
	float      min_lod    = 0.0f;
	float      max_lod    = 0.0f;
	if (static_cast<Prospero::SamplerMipFilter>(mip_filter) != Prospero::SamplerMipFilter::kNone) {
		min_lod = static_cast<float>(r.MinLod()) / 256.0f;
		max_lod = static_cast<float>(r.MaxLod()) / 256.0f;
	}

	vk::SamplerCreateInfo sampler_info {};

	auto to_vk_address_mode = [](uint8_t clamp) {
		switch (static_cast<Prospero::SamplerClampMode>(clamp)) {
			case Prospero::SamplerClampMode::kWrap: return vk::SamplerAddressMode::eRepeat;
			case Prospero::SamplerClampMode::kMirror:
				return vk::SamplerAddressMode::eMirroredRepeat;
			case Prospero::SamplerClampMode::kClampLastTexel:
				return vk::SamplerAddressMode::eClampToEdge;
			case Prospero::SamplerClampMode::kMirrorOnceLastTexel:
				return vk::SamplerAddressMode::eMirrorClampToEdge;
			case Prospero::SamplerClampMode::kClampHalfBorder:
				return vk::SamplerAddressMode::eClampToBorder;
			case Prospero::SamplerClampMode::kMirrorOnceHalfBorder:
				return vk::SamplerAddressMode::eMirrorClampToEdge;
			case Prospero::SamplerClampMode::kClampBorder:
				return vk::SamplerAddressMode::eClampToBorder;
			case Prospero::SamplerClampMode::kMirrorOnceBorder:
				return vk::SamplerAddressMode::eMirrorClampToEdge;
			default: EXIT("unknown clamp: %u\n", clamp);
		}
		return vk::SamplerAddressMode::eClampToBorder;
	};

	vk::BorderColor border = integer_border ? vk::BorderColor::eIntTransparentBlack
	                                       : vk::BorderColor::eFloatTransparentBlack;
	switch (static_cast<Prospero::SamplerBorderColor>(r.BorderColorType())) {
		case Prospero::SamplerBorderColor::kTransBlack: break;
		case Prospero::SamplerBorderColor::kOpaqueBlack:
			border = integer_border ? vk::BorderColor::eIntOpaqueBlack
			                        : vk::BorderColor::eFloatOpaqueBlack;
			break;
		case Prospero::SamplerBorderColor::kOpaqueWhite:
			border = integer_border ? vk::BorderColor::eIntOpaqueWhite
			                        : vk::BorderColor::eFloatOpaqueWhite;
			break;
		case Prospero::SamplerBorderColor::kFromTable:
			LOGF(
			    "temporary: approximating table border color as transparent black, index = %" PRIu16
			    "\n",
			    r.BorderColorPtr());
			break;
		default: EXIT("unknown border color: %d", static_cast<int>(r.BorderColorType()));
	}

	sampler_info.magFilter = to_vk_filter(mag_filter);
	sampler_info.minFilter = to_vk_filter(min_filter);
	sampler_info.mipmapMode =
	    (static_cast<Prospero::SamplerMipFilter>(mip_filter) == Prospero::SamplerMipFilter::kLinear
	         ? vk::SamplerMipmapMode::eLinear
	         : vk::SamplerMipmapMode::eNearest);
	sampler_info.addressModeU = to_vk_address_mode(r.ClampX());
	sampler_info.addressModeV = to_vk_address_mode(r.ClampY());
	sampler_info.addressModeW = to_vk_address_mode(r.ClampZ());
    const auto max_lod_bias = m_graphics.GetPhysicalDeviceProperties().limits.maxSamplerLodBias;
    sampler_info.mipLodBias = std::clamp(
        static_cast<float>(static_cast<int16_t>((r.LodBias() ^ 0x2000u) - 0x2000u)) / 256.0f,
        -max_lod_bias, max_lod_bias
    );
	sampler_info.anisotropyEnable        = (aniso ? VK_TRUE : VK_FALSE);
	sampler_info.maxAnisotropy           = aniso_ratio;
	sampler_info.compareEnable           = (compare ? VK_TRUE : VK_FALSE);
	sampler_info.compareOp =
	    compare ? static_cast<vk::CompareOp>(r.DepthCompareFunc()) : vk::CompareOp::eNever;
	sampler_info.minLod                  = min_lod;
	sampler_info.maxLod                  = max_lod;
	sampler_info.borderColor             = border;
	// Unnormalized coordinates are normalized in SPIR-V using OpImageQuerySizeLod so that
	// Vulkan's unnormalizedCoordinates restrictions (no offsets/bias/gather/dref/mips/arrays/wrap)
	// never reject valid RDNA2 sampling.
	sampler_info.unnormalizedCoordinates = VK_FALSE;

	// FILTER_MODE 0-2 equal VkSamplerReductionMode; 3 is undefined, compare samplers average.
	vk::SamplerReductionModeCreateInfo reduction {};
	if (m_graphics.sampler_filter_minmax_enabled && !sampler_info.compareEnable &&
	    r.FilterMode() < 3) {
		reduction.reductionMode = static_cast<vk::SamplerReductionMode>(r.FilterMode());
	}
	sampler_info.pNext = &reduction;

	vk::Sampler vk_sampler = nullptr;
	const auto  result     = m_graphics.device.createSampler(&sampler_info, nullptr, &vk_sampler);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || vk_sampler == nullptr);

	m_samplers.emplace(key, vk_sampler);
	return vk_sampler;
}

} // namespace Libs::Graphics
