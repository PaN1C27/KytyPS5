#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <fmt/format.h>
#include <limits>
#include <span>
#include <vector>

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

} // namespace

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(texture.image_view != nullptr || !texture.mip_views.empty());
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high, so they share 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource,
                    vk::PipelineStageFlags2 access_stages, uint32_t& buffer_offset) {
	buffer_offset = 0;

	const auto address = source.address;
	const auto size    = source.size;
	const auto id      = source.id;
	if (address == 0 || size == 0) {
		// Null descriptors read zero and drop writes, with or without shader bounds checks.
		return {nullptr, 0, vk::WholeSize};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written,
	    resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled()), id,
	    access_stages);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range      = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset = static_cast<uint32_t>(adjustment);
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0x70003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	return descriptor.fields[4] == field4_expected && descriptor.fields[5] == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings.
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	// Comparison sampling changes the host format, not the guest metadata encoding.
	const bool encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                         IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok =
	    IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW());
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const bool format_ok = resource.atomic
	    ? ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
	    : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                           numeric_class != Prospero::TextureNumericClass::Sint &&
	                           uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

// sRGB views decode before filtering; a sampler that skips degamma reads through a UNorm view.
static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

// Atomics and raw signed stores use unsigned integer views; sRGB images store through UNorm.
static vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                    Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	if (resource.atomic) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

static ImageViewInfo TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                                     const ShaderTextureResource& descriptor, vk::Format format,
                                     const SurfaceFormatInfo& surface_format, bool storage,
                                     uint32_t view_levels, uint32_t image_layers) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	if (descriptor.MinLod() > descriptor.LastLevel() * 256u) {
		EXIT("texture minimum LOD exceeds last mip level: min_lod=%u last_level=%u\n",
		     descriptor.MinLod(), descriptor.LastLevel());
	}
	const auto base_lod = view.base_level * 256u;
	if (descriptor.MinLod() > base_lod) {
		view.min_lod = descriptor.MinLod() - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	view.mapping =
	    storage || resource.conversion_format != Prospero::BufferFormat::kInvalid
	        ? vk::ComponentMapping {}
	        : TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage);
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type       = vk::ImageViewType::e2DArray;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture array base layer is out of bounds\n");
			}
			view.layer_count = image_layers - view.base_layer;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type       = vk::ImageViewType::e2D;
			view.base_layer = descriptor.BaseArray5();
			if (view.base_layer >= image_layers) {
				EXIT("texture base layer is out of bounds\n");
			}
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	return view;
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	ImageInfo physical = info;
	// A view entirely past MAX_MIP addresses its own chain starting at its base mip (PPSA02110
	// compresses mip 1 through a T# that declares one level).
	if (base_level >= physical_levels) {
		const auto mip  = info.MipExtent(base_level);
		physical.extent = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		physical_levels = view_levels;
	}
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		return physical.mip_layout[target] == info.mip_layout[source] &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value,
                                              bool allow_stencil_clear_target) {
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage = resource.written;
	if (storage) {
		ValidateStorageImageResource(resource);
	}

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull() || ShaderRecompiler::IR::DropsAtomicUpdates(resource, descriptor.Format())) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// Image heap resolves do not follow the draws that sample them and storage access is not
	// sampling: neither reports samples.
	if (m_lod_stats && descriptor.MipStatsCntEn() && !resource.heap && !storage) {
		auto&         counter = m_mip_stats[descriptor.MipStatsCntId()];
		const uint8_t base    = descriptor.BaseLevel();
		counter.finest_level  = std::min(counter.finest_level, base);
		if (descriptor.MinLod() > base << 8u) {
			counter.clamped = true;
		} else {
			counter.unclamped = true;
		}
	}

	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		EXIT("unsupported texture mip view: base=%u last=%u levels=%u max=%u type=%u tile=%u "
		     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     base_level, last_level, levels, descriptor.MaxMip(),
		     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		     static_cast<uint32_t>(resource.resource_class),
		     static_cast<uint32_t>(resource.numeric_class),
		     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		     resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto surface_format = TextureGetSurfaceFormatInfo(format);
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class) {
		EXIT("sampled image numeric class mismatch: numeric=%u format=%u addr=0x%016" PRIx64 "\n",
		     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(format), address);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	const auto pixel_format = SampledDepthCompareFormat(format, resource.depth_compare).value_or(surface_format.vk_format);
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto              block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP; dynamic-mip shaders still count mips up to LAST_LEVEL.
			if (base_level >= physical_levels ||
			    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
				EXIT("unsupported texture mip view changes physical layout: base=%u last=%u "
				     "max=%u extent=%ux%ux%u tile=%u\n",
				     base_level, last_level, max_mip, width, height, depth,
				     static_cast<uint32_t>(tile));
			}
			view_levels                = physical_levels - base_level;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	// Image heaps keep the descriptors of unmapped textures, which PS5 never samples, whatever
	// their layout.
	if (resource.heap && !m_context.IsMapped(address, desc.info.data.size)) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	const auto alignment = desc.info.DataAlignment();
	EXIT_NOT_IMPLEMENTED(desc.info.data.size == 0 || alignment == 0 ||
	                     (address & (static_cast<uint64_t>(alignment) - 1u)) != 0);
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
	}
	desc.view_info = TextureViewInfo(resource, descriptor, view_format, surface_format, storage,
	                                 view_levels, desc.info.resources.layers);
	desc.view_info.base_level = view_base;
	desc.type                       = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap                       = resource.heap;
	desc.allow_stencil_clear_target = allow_stencil_clear_target;

	auto id = texture_cache.FindImage(desc);
	if (!id) {
		// Another extent at the address holds it; the heap retries once an image is created.
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	if (stencil_association) {
		EXIT_IF(storage && !allow_stencil_clear_target);
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else {
		// Set after FindImage, whose metadata clears need the attachment-capable format.
		desc.view_info.format = SampledViewFormat(m_context.GetGraphics(), format, pixel_format,
		                                          resource.skip_degamma);
		(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
		                             descriptor.DstSelXYZW());
	}
	return {id, nullptr, std::move(desc)};
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	return context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border,
	                                            sampler.depth_compare);
}

bool RenderContext::CanBindSpeculativeSnapshot(
    const ShaderRecompiler::IR::ResourcePlan&           plan,
    const ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization,
    bool                                                deferred_control) {
	const auto is_speculative_source = [&](uint32_t source_index) {
		if (source_index >= plan.descriptor_sources.size()) {
			return true;
		}
		if (deferred_control &&
		    ShaderRecompiler::IR::WalkedActiveSpeculative(plan, source_index)) {
			return true;
		}
		const auto& indirect = plan.descriptor_sources[source_index].indirect_descriptor;
		return indirect.has_value() && indirect->workgroup_axis != UINT32_MAX;
	};
	if (deferred_control && plan.info.ray_query_tlas[0] != plan.info.ray_query_tlas[1]) {
		return false;
	}
	const auto max_range =
	    uint64_t {m_graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange};
	const auto limit = max_range - (m_graphics.StorageMinAlignment() - 1u);

	for (uint32_t resource = 0; resource < snapshot.buffers.size(); ++resource) {
		const uint32_t meta_index =
		    resource < plan.info.buffers.size() ? resource : specialization.buffers[resource].indirect_root;
		if (meta_index >= plan.info.buffers.size()) {
			return false;
		}
		const auto& metadata = plan.info.buffers[meta_index];
		if (!is_speculative_source(metadata.source)) {
			if (metadata.written) {
				const auto descriptor =
				    DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
				if (descriptor.Type() == 0u && descriptor.Base48() != 0u &&
				    descriptor.NumRecords() == UINT32_MAX) {
					const auto address = descriptor.Base48();
					for (const auto [read_address, read_size]: snapshot.specialization_reads) {
						if (read_size != 0u && address >= read_address &&
						    address - read_address < read_size) {
							return false;
						}
					}
				}
			}
			continue;
		}
		const auto descriptor =
		    DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
		const auto address = descriptor.Type() == 0u ? descriptor.Base48() : 0u;
		auto       size =
		    descriptor.Type() == 0u ? ShaderRecompiler::IR::BufferBindingSize(metadata, descriptor) : 0u;
		const bool untyped_formatted_only = metadata.formatted && !metadata.raw_or_typed;
		if (!metadata.scalar &&
		    ((untyped_formatted_only && descriptor.Format() == Prospero::BufferFormat::kInvalid) ||
		     (!metadata.written && descriptor.OutOfBounds() == 0u && descriptor.Stride() == 0u))) {
			size = 0u;
		}
		if (address == 0 || size == 0) {
			continue;
		}
		if (descriptor.NumRecords() == UINT32_MAX) {
			if (metadata.written) {
				for (const auto [read_address, read_size]: snapshot.specialization_reads) {
					if (read_size == 0) continue;
					if (read_address > address) {
						size = std::min(size, read_address - address);
					} else if (address - read_address < read_size) {
						return false;
					}
				}
			}
			size = Libs::LibKernel::Memory::TryClampRangeSize(
			    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}));
			if (size == 0) {
				return false;
			}
		} else if (size >= (uint64_t {1} << 30u)) {
			size = Libs::LibKernel::Memory::TryClampRangeSize(address, size, true);
			if (size == 0) {
				return false;
			}
		}
		if (!(GuestRange {address, size}.Valid()) || size > limit) {
			return false;
		}
		if (!IsMapped(address, std::min<uint64_t>(size, 4u))) {
			return false;
		}
		if (metadata.written && m_texture_cache.HasGpuModifiedImageInRegion(address, size)) {
			return false;
		}
	}

	size_t snap_image = 0;
	for (uint32_t spec_idx = 0; spec_idx < specialization.images.size(); ++spec_idx) {
		if (specialization.images[spec_idx].fmask) {
			continue;
		}
		if (snap_image >= snapshot.images.size()) {
			return false;
		}
		const auto&    value = snapshot.images[snap_image++];
		const auto&    spec_image = specialization.images[spec_idx];
		const uint32_t meta_index =
		    spec_idx < plan.info.images.size() ? spec_idx : spec_image.indirect_root;
		if (meta_index >= plan.info.images.size()) {
			return false;
		}
		if (!is_speculative_source(plan.info.images[meta_index].source) &&
		    (!deferred_control ||
		     !ShaderRecompiler::IR::WalkedImageActiveSpeculative(plan, meta_index))) {
			continue;
		}
		auto resource              = plan.info.images[meta_index];
		resource.numeric_class     = spec_image.numeric_class;
		resource.dimension         = spec_image.dimension;
		resource.mip_count         = spec_image.mip_count;
		resource.conversion_format = spec_image.conversion_format;
		resource.shader_swizzle    = spec_image.shader_swizzle;
		resource.srgb_decode       = spec_image.srgb_decode;
		resource.cube              = spec_image.cube;
		resource.skip_degamma      = spec_image.skip_degamma;
		resource.heap              = spec_image.heap;
		resource.emulated_depth_compare = spec_image.emulated_depth_compare;
		if (spec_image.emulated_depth_compare) {
			resource.depth_compare = false;
		}
		if (resource.heap) {
			continue;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
		if (descriptor.IsNull()) {
			continue;
		}
		if (resource.atomic64 && !m_graphics.shader_image_int64_atomics_enabled) {
			return false;
		}
		const bool storage = resource.written;
		if (storage && !IsSupportedStorageImageResource(resource)) {
			return false;
		}
		if (!IsCanonicalTextureEncoding(descriptor, resource.r128) ||
		    !IsValidImageSwizzle(descriptor.DstSelXYZW())) {
			return false;
		}
		const auto type = TextureType(descriptor);
		switch (type) {
			case Prospero::ImageType::kColor1D:
			case Prospero::ImageType::kColor2D:
			case Prospero::ImageType::kColor3D:
			case Prospero::ImageType::kColor1DArray:
			case Prospero::ImageType::kColor2DArray:
			case Prospero::ImageType::kColor2DMsaa:
			case Prospero::ImageType::kColor2DMsaaArray: break;
			default: return false;
		}
		const auto tile = descriptor.TileMode();
		switch (tile) {
			case Prospero::TileMode::kLinear:
			case Prospero::TileMode::kDepth:
			case Prospero::TileMode::kStandard256B:
			case Prospero::TileMode::kStandard4KB:
			case Prospero::TileMode::kStandard64KB:
			case Prospero::TileMode::kRenderTarget: break;
			default: return false;
		}
		const auto base_level      = descriptor.BaseLevel();
		const auto last_level      = descriptor.LastLevel();
		const bool multisampled    = IsMultisampledTexture(type);
		const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
		const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
		const bool single_storage_mip =
		    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
		const bool depth_tile = tile == Prospero::TileMode::kDepth;
		const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
		const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
		if ((!multisampled && base_level > last_level) ||
		    (multisampled &&
		     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
		      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
		      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0)))) ||
		    descriptor.MinLod() > last_level * 256u) {
			return false;
		}
		const auto format = ShaderRecompiler::IR::ReadsDepthBits(resource)
		                        ? Prospero::BufferFormat::k16UNorm
		                        : descriptor.Format();
		if (format == Prospero::BufferFormat::kInvalid) {
			return false;
		}
		TileTextureElementLayout elem {};
		if (!TileGetTextureElementLayout(format, elem)) {
			return false;
		}
		if (storage) {
			if (!IsSupportedStorageTextureDescriptor(resource, descriptor)) {
				return false;
			}
			const bool uint_resource = resource.numeric_class == Prospero::TextureNumericClass::Uint;
			const bool raw_sint_storage =
			    uint_resource &&
			    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) !=
			        Prospero::BufferFormat::kInvalid;
			const auto numeric_class =
			    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
			const bool format_ok =
			    resource.atomic
			        ? ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
			        : raw_sint_storage ||
			              (numeric_class != Prospero::TextureNumericClass::Unsupported &&
			               numeric_class != Prospero::TextureNumericClass::Sint &&
			               uint_resource ==
			                   (numeric_class == Prospero::TextureNumericClass::Uint));
			if (!format_ok) {
				return false;
			}
		} else {
			const auto numeric_class =
			    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
			if (numeric_class == Prospero::TextureNumericClass::Unsupported ||
			    (resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
			     resource.numeric_class != numeric_class)) {
				return false;
			}
		}
		const bool volume = type == Prospero::ImageType::kColor3D;
		const bool layered = type == Prospero::ImageType::kColor1DArray ||
		                     type == Prospero::ImageType::kColor2DArray ||
		                     type == Prospero::ImageType::kColor2DMsaaArray;
		const auto depth = static_cast<uint32_t>(descriptor.Depth()) + 1u;
		auto       image_layers = layered ? depth : 1u;
		if (descriptor.Type() == Prospero::ImageType::kCube) {
			image_layers = std::max(image_layers, 6u);
		}
		if (!volume && descriptor.BaseArray5() >= image_layers) {
			return false;
		}
		if (tile != Prospero::TileMode::kLinear) {
			TileTextureBlockLayout block_layout {};
			if (!TileGetTextureBlockLayout(format, tile, volume, block_layout)) {
				return false;
			}
		}
		const auto address = descriptor.Base40();
		const auto width   = static_cast<uint32_t>(descriptor.Width5()) + 1u;
		const auto height  = static_cast<uint32_t>(descriptor.Height5()) + 1u;
		const auto samples = multisampled ? 1u << last_level : 1u;
		auto       view_levels =
		    multisampled || single_storage_mip ? 1u : static_cast<uint32_t>(last_level - base_level) + 1u;
		auto       levels    = multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
		auto       view_base = static_cast<uint32_t>(base_level);
		const auto surface_format = TextureGetSurfaceFormatInfo(format);
		const auto pixel_format =
		    SampledDepthCompareFormat(format, resource.depth_compare).value_or(surface_format.vk_format);
		const auto block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
		ImageInfo  info {};
		info.data            = {address, 0};
		info.pixel_format    = pixel_format;
		info.guest_format    = format;
		info.type            = TextureBaseType(type);
		info.extent          = {width, height, volume ? depth : 1u};
		info.resources       = {levels, image_layers};
		info.bytes_per_block = block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
		info.samples         = samples;
		info.tile_mode       = tile;
		if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
			info.metadata.kind = ImageMetadataKind::Dcc;
		}
		if (info.bytes_per_block != elem.bytes ||
		    (tile == Prospero::TileMode::kLinear && (volume || levels != 1))) {
			return false;
		}
		if (levels > physical_levels) {
			if (!ResolveTextureMipView(info, physical_levels,
			                           !resource.r128 && descriptor.MetaCompress(), view_levels,
			                           view_base)) {
				if (base_level >= physical_levels ||
				    resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
					return false;
				}
				info.resources.levels = physical_levels;
				info.data.size        = 0;
				info.UpdateSize();
			}
		} else {
			info.UpdateSize();
		}
		const auto alignment = info.DataAlignment();
		if (info.data.size == 0 || alignment == 0 ||
		    (address & (static_cast<uint64_t>(alignment) - 1u)) != 0 ||
		    !IsMapped(address, info.data.size)) {
			return false;
		}
		if (storage && m_texture_cache.HasDepthImageAtAddress(address)) {
			return false;
		}
		const bool sampled_depth_ok =
		    !storage && IsSupportedSampledDepthResource(resource) &&
		    (tile != Prospero::TileMode::kDepth ||
		     IsSupportedDepthTextureEncoding(descriptor, resource.r128));
		if (m_texture_cache.HasConflictingImageInRegion(info, sampled_depth_ok,
		                                                descriptor.DstSelXYZW())) {
			return false;
		}
		if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
			TileSizeAlign metadata_size {};
			(void)TileGetDccSize(width, height, volume ? depth : image_layers,
			                     info.bytes_per_block, physical_levels, tile, metadata_size,
			                     std::countr_zero(samples));
			const auto meta_addr = descriptor.MetaAddr() << 8u;
			if (meta_addr == 0 || metadata_size.size == 0 ||
			    !IsMapped(meta_addr, metadata_size.size)) {
				return false;
			}
		}
	}

	for (uint32_t resource = 0; resource < snapshot.samplers.size(); ++resource) {
		const uint32_t meta_index =
		    resource < plan.info.samplers.size() ? resource : specialization.samplers[resource].indirect_root;
		if (meta_index >= plan.info.samplers.size()) {
			return false;
		}
		if (!is_speculative_source(plan.info.samplers[meta_index].source)) {
			continue;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(snapshot.samplers[resource]);
		if (descriptor.XyMagFilter() > 3u || descriptor.XyMinFilter() > 3u ||
		    descriptor.MipFilter() > 3u || descriptor.ClampX() > 7u || descriptor.ClampY() > 7u ||
		    descriptor.ClampZ() > 7u || descriptor.BorderColorType() > 3u) {
			return false;
		}
	}

	return true;
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto&      buffer = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
	return {buffer.Handle(), offset, data.size_bytes()};
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

void RenderExecutor::ResetBindings() {
	for (const auto id: m_bound_images) {
		m_context.GetTextureCache().m_slot_images[id].binding = {};
	}
	m_bound_images.clear();
}

static uint64_t PackResolveTextureResourceKey(
    const ShaderRecompiler::IR::ImageResource& resource) noexcept {
	uint64_t key = 0;
	key |= uint64_t {resource.read ? 1u : 0u} << 0u;
	key |= uint64_t {resource.written ? 1u : 0u} << 1u;
	key |= uint64_t {resource.atomic ? 1u : 0u} << 2u;
	key |= uint64_t {resource.atomic64 ? 1u : 0u} << 3u;
	key |= uint64_t {resource.r128 ? 1u : 0u} << 4u;
	key |= uint64_t {resource.depth_compare ? 1u : 0u} << 5u;
	key |= uint64_t {resource.skip_degamma ? 1u : 0u} << 6u;
	key |= uint64_t {resource.unfiltered_access_only ? 1u : 0u} << 7u;
	key |= uint64_t {resource.cube ? 1u : 0u} << 8u;
	key |= uint64_t {resource.unread_or_only ? 1u : 0u} << 9u;
	key |= (static_cast<uint64_t>(resource.resource_class) & 0xfu) << 10u;
	key |= (static_cast<uint64_t>(resource.numeric_class) & 0xfu) << 14u;
	key |= (static_cast<uint64_t>(resource.dimension) & 0xfu) << 18u;
	key |= (static_cast<uint64_t>(resource.mip_mode) & 0xfu) << 22u;
	key |= (static_cast<uint64_t>(resource.conversion_format) & 0x3ffu) << 26u;
	return key;
}

static size_t HashTextureResolveCacheKey(uint64_t                                     resource_key,
                                         const ShaderRecompiler::IR::DescriptorValue& value) noexcept {
	uint64_t h = resource_key ^ (uint64_t {value.dword_count} << 48u);
	for (uint32_t i = 0; i < value.dword_count; ++i) {
		h = (h ^ value.dwords[i]) * 0x9e3779b97f4a7c15ull;
		h ^= h >> 32u;
	}
	return static_cast<size_t>(h);
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = runtime.module->info;
	const auto& snapshot = *runtime.resources;
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.images.resize(program.info.images.size());
	prepared.image_sources.resize(program.info.images.size());
	prepared.samplers.clear();
	prepared.shader_data.clear();
	auto& resolve_cache = m_context.GetResolveCache();
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		auto& image = prepared.images[i];
		if (program.info.images[i].heap) {
			image = {};
			continue;
		}
		auto& source = prepared.image_sources[i];
		// ResolveTexture counts mip stats.
		if (m_lod_stats || source.module != runtime.module->id ||
		    source.value != snapshot.images[i] ||
		    !resolve_cache.Reuse(image.image_id, image.desc.stamp)) {
			source = {snapshot.images[i], runtime.module->id};
			bool cache_hit = false;
			if (!m_lod_stats) {
				const auto   res_key = PackResolveTextureResourceKey(program.info.images[i]);
				const size_t slot =
				    HashTextureResolveCacheKey(res_key, snapshot.images[i]) &
				    (TextureResolveCacheSize - 1u);
				auto& cached = m_texture_resolve_cache[slot];
				if (cached.image_id && cached.resource_key == res_key &&
				    cached.value == snapshot.images[i] &&
				    resolve_cache.Reuse(cached.image_id, cached.desc.stamp)) {
					image.image_id   = cached.image_id;
					image.image_view = nullptr;
					image.desc       = cached.desc;
					image.layout     = cached.layout;
					image.mip_views.clear();
					cache_hit = true;
				} else {
					auto binding = ResolveTexture(program.info.images[i], snapshot.images[i]);
					if (binding.image_id && binding.desc.stamp.epoch != 0) {
						cached.resource_key = res_key;
						cached.value        = snapshot.images[i];
						cached.image_id     = binding.image_id;
						cached.desc         = binding.desc;
						cached.layout       = binding.layout;
					}
					binding.mip_views.swap(image.mip_views);
					binding.mip_views.clear();
					image     = std::move(binding);
					cache_hit = true;
				}
			}
			if (!cache_hit) {
				auto binding = ResolveTexture(program.info.images[i], snapshot.images[i]);
				binding.mip_views.swap(image.mip_views);
				binding.mip_views.clear();
				image = std::move(binding);
			}
		}
		BindImage(image.image_id, image.desc.type == TextureCache::BindingType::Storage);
	}
	prepared.samplers.reserve(program.info.samplers.size());
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		prepared.samplers.push_back(NativeSampler(
		    m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	auto& cache = m_context.GetBufferCache();
	for (auto* stage: stages) {
		auto&       prepared = *stage;
		const auto& program  = prepared.runtime->module->info;
		const auto& snapshot = *prepared.runtime->resources;
		const auto& layout   = program.bindings;
		const auto& spec     = prepared.runtime->specialization != nullptr
		                           ? *prepared.runtime->specialization
		                           : prepared.runtime->module->specialization;
		const uint32_t buffer_capacity = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
		prepared.buffer_sources.assign(buffer_capacity, {});
		if (buffer_capacity == 0) {
			continue;
		}
		uint32_t next_child_slot = layout.live_base_buffer_count;
		const auto total_resources =
		    layout.dynamic_indirect_buffers ? snapshot.buffers.size() : program.info.buffers.size();
		for (uint32_t resource = 0; resource < total_resources; ++resource) {
			const uint32_t meta_index =
			    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
			        ? resource
			        : spec.buffers[resource].indirect_root;
			const auto& metadata = program.info.buffers[meta_index];
			const uint32_t slot =
			    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
			        ? metadata.descriptor_index
			        : (metadata.live ? next_child_slot++ : UINT32_MAX);
			if (slot == UINT32_MAX) continue;
			EXIT_IF(slot >= buffer_capacity);
			auto& source = prepared.buffer_sources[slot];
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
			uint32_t dynamic_stride = 0u;
			if (layout.dynamic_buffer_strides) {
				dynamic_stride = descriptor.Type() == 0u ? descriptor.Stride() : 0u;
				if (metadata.formatted &&
				    (descriptor.Type() != 0u ||
				     descriptor.Format() == Prospero::BufferFormat::kInvalid)) {
					dynamic_stride |= ShaderRecompiler::IR::DynamicBufferInvalidFormatBit;
				}
			}
			const auto address = descriptor.Type() == 0u ? descriptor.Base48() : 0u;
			auto size = descriptor.Type() == 0u ? ShaderRecompiler::IR::BufferBindingSize(metadata, descriptor) : 0u;
			const bool untyped_formatted_only = metadata.formatted && !metadata.raw_or_typed;
			if (!metadata.scalar &&
			    ((untyped_formatted_only &&
			      descriptor.Format() == Prospero::BufferFormat::kInvalid) ||
			     (!metadata.written && descriptor.OutOfBounds() == 0u &&
			      descriptor.Stride() == 0u))) {
				size = 0u;
			}
			if (address == 0 || size == 0) {
				source = {.dynamic_stride = dynamic_stride};
				continue;
			}
			if (descriptor.NumRecords() == UINT32_MAX) {
				if (metadata.written) {
					// Sentinel write ranges end before tables captured by any bound stage.
					for (const auto* reader: stages) {
						for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
							if (read_size == 0) continue;
							if (read_address > address) {
								size = std::min(size, read_address - address);
							} else if (address - read_address < read_size) {
								EXIT("scalar resource reads overlap a shader buffer write\n");
							}
						}
					}
				}
				//  PPSA15246
				const auto& graphics = m_context.GetGraphics();
				const auto  limit =
				    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
				    (graphics.StorageMinAlignment() - 1);
				size = Libs::LibKernel::Memory::ClampRangeSize(
				    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}));
			} else if (size >= (uint64_t {1} << 30u)) {
				//  PPSA18026
				// Finite descriptors can span sparse PRT holes; oversized pool windows are mapped
				// in pieces, so they end at their last committed range.
				size = Libs::LibKernel::Memory::ClampRangeSize(address, size, true);
			}
			source = {address, size, cache.FindBuffer(address, size), dynamic_stride};
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program  = prepared.runtime->module->info;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;
	const auto& spec     = prepared.runtime->specialization != nullptr
	                           ? *prepared.runtime->specialization
	                           : prepared.runtime->module->specialization;

	const uint32_t buffer_capacity = layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)];
	prepared.buffers.assign(buffer_capacity, vk::DescriptorBufferInfo {nullptr, 0, vk::WholeSize});
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.end(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	const auto total_resources =
	    layout.dynamic_indirect_buffers ? snapshot.buffers.size() : program.info.buffers.size();
	auto& slot_of = m_rebind_slot_of;
	if (layout.dynamic_indirect_buffers) {
		slot_of.assign(total_resources, UINT32_MAX);
	}
	uint32_t next_child_slot = layout.live_base_buffer_count;
	for (uint32_t resource = 0; resource < total_resources; ++resource) {
		const uint32_t meta_index =
		    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
		        ? resource
		        : spec.buffers[resource].indirect_root;
		const auto& metadata = program.info.buffers[meta_index];
		const uint32_t index =
		    (!layout.dynamic_indirect_buffers || resource < layout.base_buffer_count)
		        ? metadata.descriptor_index
		        : (metadata.live ? next_child_slot++ : UINT32_MAX);
		if (index == UINT32_MAX) continue;
		EXIT_IF(index >= buffer_capacity);
		if (layout.dynamic_indirect_buffers) {
			slot_of[resource] = index;
		}
		uint32_t buffer_offset = 0;
		const auto& source     = prepared.buffer_sources[index];
		const auto  stage_flags = vk::PipelineStageFlags2 {
		    static_cast<uint32_t>(ShaderPipelineStages(NativeShaderStage(program.stage)))};
		prepared.buffers[index] =
		    NativeStorageBuffer(m_context, source, metadata, stage_flags, buffer_offset);
		pack_memory_offset(index, buffer_offset);
		// Null bindings allow 0 bytes, not the shared null buffer's 16, so no store reaches it.
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(source.size + buffer_offset);
		if (layout.dynamic_buffer_strides) {
			prepared.shader_data[layout.MemoryStrideDword() + index] = source.dynamic_stride;
		}
	}
	std::ranges::copy(layout.indirect_map,
	                  prepared.shader_data.begin() + layout.IndirectMapDword());
	if (layout.dynamic_indirect_buffers) {
		for (const auto& root : layout.indirect_buffer_roots) {
			prepared.shader_data[layout.IndirectRootMappingDword() + root.mapping_dword] =
			    spec.buffers[root.resource].indirect_mapping_offset;
		}
		for (const auto& table : layout.indirect_buffer_tables) {
			uint32_t default_entry = 0u;
			for (uint32_t g = 0; g < table.groups.size(); ++g) {
				if (table.groups[g].is_empty) {
					default_entry = g << 20u;
					break;
				}
			}
			const auto map_begin = prepared.shader_data.begin() + layout.IndirectMapDword() + table.map_offset;
			std::fill_n(map_begin, table.map_capacity, default_entry);
			const auto encode_entry = [&](uint32_t resource_idx) {
				const auto& buf = spec.buffers[resource_idx];
				const auto key = ShaderRecompiler::IR::MakeIndirectBufferGroup(
				    buf.packed_stride, buf.descriptor_format, buf.descriptor_swizzle,
				    table.check_format_swizzle);
				const auto it = std::ranges::find(table.groups, key);
				EXIT_IF(it == table.groups.end());
				const uint32_t group_index = static_cast<uint32_t>(it - table.groups.begin());
				const uint32_t slot = key.is_empty ? 0u : slot_of[resource_idx];
				EXIT_IF(!key.is_empty && slot == UINT32_MAX);
				return (group_index << 20u) | (slot & 0xfffffu);
			};
			uint32_t ordinal = 0u;
			EXIT_IF(ordinal >= table.map_capacity);
			map_begin[ordinal++] = encode_entry(table.root_resource);
			for (uint32_t c = layout.base_buffer_count; c < spec.buffers.size(); ++c) {
				if (spec.buffers[c].indirect_root != table.root_resource) continue;
				EXIT_IF(ordinal >= table.map_capacity);
				map_begin[ordinal++] = encode_entry(c);
			}
		}
	}
	if (!layout.indirect_image_roots.empty()) {
		uint32_t compacted = 0u;
		size_t   cursor    = 0u;
		for (const auto& img : spec.images) {
			if (img.fmask) continue;
			if (cursor < layout.indirect_image_roots.size() &&
			    layout.indirect_image_roots[cursor].resource == compacted) {
				const auto& root = layout.indirect_image_roots[cursor++];
				prepared.shader_data[layout.IndirectImageMappingDword() + root.mapping_dword] =
				    img.indirect_mapping_offset;
			}
			++compacted;
		}
		EXIT_IF(cursor != layout.indirect_image_roots.size());
	}
	for (const auto& root : layout.indirect_sampler_roots) {
		EXIT_IF(root.resource >= spec.samplers.size());
		prepared.shader_data[layout.IndirectSamplerMappingDword() + root.mapping_dword] =
		    spec.samplers[root.resource].indirect_mapping_offset;
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt = NativeUpload(m_context, snapshot.flattened_srt);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program       = prepared.runtime->module->info;
	const auto& snapshot      = *prepared.runtime->resources;
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		auto& old_image = texture_cache.m_slot_images[images[i].image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			images[i] = ResolveTexture(program.info.images[i], snapshot.images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
		}
		auto& binding = images[i];
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else {
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc);
		}
	}
}

// Global loads read pages without a buffer as zero. Cache the pages after each base the shader
// takes from user data or scalar loads before the draw or dispatch reads it.
void CacheDmaBases(RenderContext& context, const ShaderStageRuntime& stage) {
	const auto& info = stage.module->info.info;
	if (!info.uses_dma || (info.address_bases.empty() && info.user_address_bases.empty())) {
		return;
	}
	auto&      cache = context.GetBufferCache();
	const auto back  = [&context, &cache](uint32_t low, uint32_t high, uint32_t extent) {
		const auto     base = low | uint64_t {high} << 32u;
		const uint64_t last_page =
		    std::max<uint64_t>(2u, (uint64_t {extent} + BufferCache::CACHING_PAGESIZE - 1u) /
		                               BufferCache::CACHING_PAGESIZE);
		for (uint64_t index = 0; index <= last_page; ++index) {
			const auto page = base + index * BufferCache::CACHING_PAGESIZE;
			if (cache.IsPageCached(page)) continue;
			if (context.IsMapped(page, 1)) (void)cache.FindBuffer(page, 1);
		}
	};
	const auto& flat = stage.resources->flattened_srt;
	const auto& user = stage.resources->user_data;
	for (size_t i = 0; i < info.address_bases.size(); ++i) {
		const auto [low, high] = info.address_bases[i];
		if (low >= flat.size() || high >= flat.size()) continue;
		const uint32_t extent = i < info.address_base_extents.size() ? info.address_base_extents[i]
		                                                             : 32768u;
		back(flat[low], flat[high], extent);
	}
	for (size_t i = 0; i < info.user_address_bases.size(); ++i) {
		const auto [low, high] = info.user_address_bases[i];
		if (low >= user.size() || high >= user.size()) continue;
		const uint32_t extent = i < info.user_address_base_extents.size()
		                            ? info.user_address_base_extents[i]
		                            : 32768u;
		back(user[low], user[high], extent);
	}
}

void PreOwnIndirectBufferRanges(RenderContext& context, const ShaderStageRuntime& stage) {
	auto& cache = context.GetBufferCache();
	if (stage.indirect_read_ranges != nullptr) {
		for (const auto& [begin, size]: *stage.indirect_read_ranges) {
			if (size == 0 || !context.IsMapped(begin, size)) continue;
			bool           all_cached = true;
			const uint64_t end        = begin + size;
			for (uint64_t p = Common::AlignDown(begin, BufferCache::CACHING_PAGESIZE); p < end;
			     p += BufferCache::CACHING_PAGESIZE) {
				if (!cache.IsPageCached(p)) {
					all_cached = false;
					break;
				}
			}
			if (!all_cached) {
				(void)cache.FindBuffer(begin, size);
			}
			if (cache.IsRegionCpuModified(begin, size)) {
				cache.QueueBdaSync(begin, size);
			}
		}
	}
	if (stage.module->info.has_indirect_buffer_writes && stage.indirect_write_ranges != nullptr) {
		auto& texture_cache = context.GetTextureCache();
		for (const auto& [begin, size]: *stage.indirect_write_ranges) {
			if (size == 0 || !context.IsMapped(begin, size)) continue;
			(void)cache.ObtainBuffer(begin, size, true, false, {},
			                         vk::PipelineStageFlagBits2::eComputeShader);
			texture_cache.InvalidateMemoryFromGPU(begin, size);
		}
	}
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             DrawTargets&                       targets) {
	bool uses_dma        = false;
	bool uses_image_heap = false;
	for (auto* stage: stages) {
		CacheDmaBases(m_context, *stage->runtime);
	}
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->module->info.info.uses_dma;
		uses_image_heap |= stage->runtime->module->info.info.uses_image_heap;
	}
	if (uses_dma) {
		m_context.PrepareBda(vk::PipelineStageFlagBits2::eAllGraphics);
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: std::span {targets.colors, targets.color_count}) {
		EXIT_IF(!target.image_id);
		auto& old_image = cache.m_slot_images[target.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
		}
	}
	// A sampled view can grow the depth image into a larger one at the same address.
	if (auto& depth = targets.depth; depth.image_id) {
		auto& old_image = cache.m_slot_images[depth.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			depth.image_id    = cache.FindImage(depth.desc);
			BindRenderTarget(depth.image_id);
			// Depth found again from a color copy frees the image a binding of this draw holds.
			for (auto* stage: stages) {
				for (const auto& binding: stage->images) {
					const auto* bound = cache.m_slot_images.try_get(binding.image_id);
					if (binding.image_id &&
					    (bound == nullptr || !bound->registered || bound->binding.needs_rebind)) {
						EXIT("TextureCache: depth target rediscovery replaced a bound image\n");
					}
				}
			}
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings,
                                    PendingIndirectDispatch*           deferred) {
	KYTY_PROFILER_FUNCTION();
	size_t                         image_descriptor_count = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = prepared->runtime->module->info;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, pipeline_bind_point, pipeline.pipeline_layout);
	}
	m_descriptor_images.resize(image_descriptor_count);
	m_descriptor_writes.clear();
	const auto append_image_transit = [&](Image& image, vk::ImageLayout dst_layout,
	                                      vk::AccessFlags2                     dst_access,
	                                      std::optional<ImageSubresourceRange> range) {
		m_pending_image_barriers.clear();
		image.AppendBarriers(dst_layout, dst_access, Image::TransitStage(dst_access), range,
		                     m_pending_image_barriers);
		if (!m_pending_image_barriers.empty()) {
			buffer.QueueImageBarriers(m_pending_image_barriers);
		}
	};
	size_t image_cursor = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;

	for (auto* prepared: prepared_bindings) {
		const auto& program     = prepared->runtime->module->info;
		auto&       descriptors = *prepared;
		if (descriptors.gds.buffer != nullptr) {
			const auto shader_stages = ShaderPipelineStages2(NativeShaderStage(program.stage));
			buffer.QueueBufferBarrier(MakeGdsDependency2(descriptors.gds.buffer, shader_stages));
		}

		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& binding = descriptors.images[i];
			if (!binding.image_id) continue;
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				append_image_transit(
				    image, layout,
				    image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				        (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                    : vk::AccessFlags2 {}),
				    {});
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				append_image_transit(image, vk::ImageLayout::eGeneral,
				                     vk::AccessFlagBits2::eShaderRead | storage_access, {});
			} else if (storage) {
				append_image_transit(
				    image, vk::ImageLayout::eGeneral,
				    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite, range);
			} else {
				append_image_transit(image, image.ReadLayout(), vk::AccessFlagBits2::eShaderRead,
				                     range);
			}
			binding.layout = image.backing.state.layout;
		}

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						write.pBufferInfo = descriptors.buffers.data();
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						write.pBufferInfo = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
			}
		}

		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	if (deferred != nullptr) {
		deferred->has_push_data         = has_push_data;
		deferred->uses_image_heap       = pipeline.uses_image_heap;
		deferred->uses_push_descriptors = pipeline.uses_push_descriptors;
		if (has_push_data) {
			deferred->push_data = push_data;
		}
		if (!m_descriptor_writes.empty()) {
			if (pipeline.uses_push_descriptors) {
				deferred->push_writes.reserve(m_descriptor_writes.size());
				for (const auto& write: m_descriptor_writes) {
					PendingPushWrite pw {};
					pw.dst_binding = write.dstBinding;
					pw.type        = write.descriptorType;
					pw.count       = write.descriptorCount;
					if (write.pImageInfo != nullptr) {
						pw.is_image    = true;
						pw.info_offset = static_cast<uint32_t>(deferred->push_image_infos.size());
						deferred->push_image_infos.insert(deferred->push_image_infos.end(),
						                                  write.pImageInfo,
						                                  write.pImageInfo + write.descriptorCount);
					} else if (write.pBufferInfo != nullptr) {
						pw.is_image    = false;
						pw.info_offset = static_cast<uint32_t>(deferred->push_buffer_infos.size());
						deferred->push_buffer_infos.insert(
						    deferred->push_buffer_infos.end(), write.pBufferInfo,
						    write.pBufferInfo + write.descriptorCount);
					}
					deferred->push_writes.push_back(pw);
				}
			} else {
				const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
				for (auto& write: m_descriptor_writes) {
					write.dstSet = set;
				}
				m_context.GetGraphics().device.updateDescriptorSets(
				    static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
				    nullptr);
				deferred->descriptor_set = set;
			}
		}
		return;
	}

	const auto state_cmd = buffer.StateHandle();
	if (has_push_data) {
		state_cmd.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(push_data), push_data.dwords.data());
	}

	if (!m_descriptor_writes.empty()) {
		if (pipeline.uses_push_descriptors) {
			state_cmd.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			for (auto& write: m_descriptor_writes) {
				write.dstSet = set;
			}
			m_context.GetGraphics().device.updateDescriptorSets(
			    static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
			    nullptr);
			state_cmd.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, 0, 1, &set,
			                             0, nullptr);
		}
	}
}

} // namespace Libs::Graphics
