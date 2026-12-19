#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/fastHash.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <tuple>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;

// Hashes at most one tracker page of guest backing.
[[nodiscard]] uint64_t HashBackingMemory(uint64_t address, uint64_t size) {
	std::array<uint8_t, TRACKER_PAGE_SIZE> bytes;
	if (!LibKernel::Memory::TryReadBacking(address, bytes.data(), size)) {
		EXIT("TextureCache: failed to hash guest backing\n");
	}
	return XXH3_64bits(bytes.data(), size);
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : code == 0x20) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

[[nodiscard]] bool CanViewBlockSubresource(const GraphicContext& graphics, const Image& cached,
                                           const ImageInfo&          requested,
                                           TextureCache::BindingType binding) {
	return graphics.supports_block_texel_view && !requested.IsBlock() && cached.info.IsBlock() &&
	       (binding != TextureCache::BindingType::Storage ||
	        static_cast<bool>(cached.backing.usage & vk::ImageUsageFlagBits::eStorage)) &&
	       requested.SubresourceOf(cached.info).mip >= 0;
}

[[nodiscard]] bool IsFloatColorFormat(vk::Format format) noexcept {
	switch (format) {
		case vk::Format::eB10G11R11UfloatPack32:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat: return true;
		default: return false;
	}
}

[[nodiscard]] bool DecodeBitExactIntegerClear(const GraphicContext&        graphics,
                                              const Image&                 image,
                                              const ImageSubresourceRange& subresources,
                                              uint32_t packed_clear, vk::Format& out_format,
                                              vk::ClearColorValue& out_clear) {
	if (subresources.level_count != 1 || image.info.IsVolume() ||
	    !static_cast<bool>(image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment)) {
		return false;
	}
	vk::Format          alias_format = vk::Format::eUndefined;
	vk::ClearColorValue clear {};
	switch (image.info.bytes_per_block) {
		case 1:
			if (packed_clear != (packed_clear & 0xffu) * 0x01010101u) {
				return false;
			}
			alias_format    = vk::Format::eR8Uint;
			clear.uint32[0] = packed_clear & 0xffu;
			break;
		case 2:
			if ((packed_clear & 0xffffu) != (packed_clear >> 16u)) {
				return false;
			}
			alias_format    = vk::Format::eR16Uint;
			clear.uint32[0] = packed_clear & 0xffffu;
			break;
		case 4:
			alias_format    = vk::Format::eR32Uint;
			clear.uint32[0] = packed_clear;
			break;
		case 8:
			alias_format    = vk::Format::eR32G32Uint;
			clear.uint32[0] = packed_clear;
			clear.uint32[1] = packed_clear;
			break;
		case 16:
			alias_format    = vk::Format::eR32G32B32A32Uint;
			clear.uint32[0] = packed_clear;
			clear.uint32[1] = packed_clear;
			clear.uint32[2] = packed_clear;
			clear.uint32[3] = packed_clear;
			break;
		default: return false;
	}
	if (!ImageViewOps::FormatsCompatible(image.backing.format, alias_format) ||
	    !static_cast<bool>(graphics.GetFormatProperties(alias_format).optimalTilingFeatures &
	                       vk::FormatFeatureFlagBits::eColorAttachment)) {
		return false;
	}
	out_format = alias_format;
	out_clear  = clear;
	return true;
}

} // namespace

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache,
                           ResolveCache& resolve_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_resolve_cache(resolve_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
	if (m_graphics.CanReportMemoryUsage()) {
		constexpr int64_t GiB = 1024ll * 1024 * 1024;
		const auto        budget =
		    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		m_pressure_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 3 * threshold / 10, budget - GiB), GiB + GiB / 2));
		m_critical_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 3 * threshold / 20, budget - GiB / 2), 3 * GiB));
		m_trigger_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 4 * threshold / 10, budget - 2 * GiB), GiB));
	}
}

TextureCache::~TextureCache() {
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

ImageId TextureCache::InsertImage(const ImageInfo& info) {
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	RegisterImage(id);
	return id;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
	});
	image.registered = true;
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	image.lru_tick   = m_gc_tick;
	(*m_image_base_refcount)[ImageBaseHashSlot(data.address)].fetch_add(1u,
	                                                                    std::memory_order_release);
	m_resolve_cache.Invalidate();
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.HeapChanged();
	UntrackImage(id);
	UntrackImageRead(id);
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
	});
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= image.AccountedSize();
	(*m_image_base_refcount)[ImageBaseHashSlot(image.info.data.address)].fetch_sub(
	    1u, std::memory_order_release);
	image.registered = false;
	m_resolve_cache.Invalidate();
}

void TextureCache::DeleteImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			FreeImage(association);
		}
	}
	m_download_images.erase(id);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		// Only the last image to acquire an HTile range releases its clear state.
		const auto metadata = m_surface_metas.find(image.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == id) {
			m_surface_metas.erase(metadata);
		}
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_images.erase(id); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::FreeImage(ImageId id) {
	m_slot_images[id].ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	if (!image.registered || image.lru_tick >= m_gc_tick) {
		return;
	}
	image.lru_tick = m_gc_tick;
	m_lru_cache.Touch(image.lru_id, m_gc_tick);
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
	} else {
		if (image_begin < image.track_addr) {
			m_page_manager.UpdatePageWatchers<true>(image_begin, image.track_addr - image_begin);
		}
		if (image.track_addr_end < image_end) {
			m_page_manager.UpdatePageWatchers<true>(image.track_addr_end,
			                                        image_end - image.track_addr_end);
		}
	}
	image.track_addr     = image_begin;
	image.track_addr_end = image_end;
	MarkDirtyIfEdgesModified(image);
	image.head_hash = 0;
	image.tail_hash = 0;
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.head_hash    = HashBackingMemory(begin, size);
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.tail_hash      = HashBackingMemory(address, size);
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::TrackImageRead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.read_tracked || m_readback_linear_images ||
	    image.info.IsTiled() || !image.SafeToDownload() || !CanDownload(image)) {
		return;
	}
	image.read_tracked = true;
	m_read_tracked_count.fetch_add(1, std::memory_order_release);
	m_page_manager.UpdatePageWatchers<true, true>(image.info.data.address, image.info.data.size);
}

void TextureCache::UntrackImageRead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.read_tracked) {
		return;
	}
	image.read_tracked = false;
	m_read_tracked_count.fetch_sub(1, std::memory_order_release);
	m_page_manager.UpdatePageWatchers<false, true>(image.info.data.address, image.info.data.size);
}

void TextureCache::MarkDirtyIfEdgesModified(Image& image) {
	// PS5: readback writes a GPU-written image's own bytes over its edge pages without a fault.
	if (image.IsGpuModified() &&
	    (m_readback_linear_images || m_readback_tiled_images || m_readback_storage_images ||
	     image.cpu_read)) {
		return;
	}
	const auto begin = image.info.data.address;
	const auto end   = image.info.data.End();
	if (image.head_hash != 0) {
		const auto head_end = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(begin, head_end - begin) != image.head_hash) {
			image.MarkCpuDirty();
		}
	}
	if (image.tail_hash != 0) {
		const auto tail_begin = Common::AlignDown(end, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(tail_begin, end - tail_begin) != image.tail_hash) {
			image.MarkCpuDirty();
		}
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                     info.extent.depth * info.resources.layers;
	if (info.IsTiled()
	        ? ((m_readback_tiled_images && texels <= SmallTiledReadbackTexels) || image.cpu_read)
	        : (m_readback_linear_images || image.cpu_read)) {
		m_download_images.insert(id);
	}
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	// Converts guest D16 between a four-byte host depth aspect and two-byte color or D16 depth.
	const bool source_wide = DepthStencilTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide ==
	    (DepthStencilTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {
	    vk::BufferImageCopy {0,
	                         narrow.info.pitch,
	                         narrow.info.extent.height,
	                         {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                                                : vk::ImageAspectFlagBits::eColor,
	                          0, 0, layers},
	                         {},
	                         narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	std::array depth_copies_shifted {depth_copies[0]};
	std::array narrow_copies_shifted {narrow_copies[0]};
	depth_copies_shifted[0].bufferOffset  = depth_buffer.offset;
	narrow_copies_shifted[0].bufferOffset = narrow_buffer.offset;
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies_shifted, depth_buffer.buffer, depth_buffer.offset,
		                depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies_shifted, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies_shifted, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies_shifted, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

// maintenance8 allows bitwise copies between these color formats and a depth or stencil aspect.
static bool CanCopyAspectToColor(vk::Format depth, vk::Format color) {
	switch (DepthStencilTransferBytes(depth)) {
		case 1:
			return color == vk::Format::eR8Uint || color == vk::Format::eR8Sint ||
			       color == vk::Format::eR8Unorm || color == vk::Format::eR8Snorm;
		case 2:
			return color == vk::Format::eR16Uint || color == vk::Format::eR16Sint ||
			       color == vk::Format::eR16Unorm || color == vk::Format::eR16Snorm ||
			       color == vk::Format::eR16Sfloat;
		case 4:
			return color == vk::Format::eR32Uint || color == vk::Format::eR32Sint ||
			       color == vk::Format::eR32Sfloat;
		default: return false;
	}
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
			UntrackImageRead(destination_id);
			m_download_images.erase(destination_id);
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)) ||
	     (m_graphics.maintenance8_enabled && source_depth != dest_depth &&
	      source.backing.image_type == destination.backing.image_type &&
	      CanCopyAspectToColor(source_depth ? source.backing.format : destination.backing.format,
	                           source_depth ? destination.backing.format : source.backing.format)));
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	destination.ClearBufferModified();
	if (source.IsGpuModified()) {
		destination.cpu_read |= source.cpu_read;
		destination.MarkGpuModified();
		TrackImageRead(destination_id);
		if (destination.cpu_read) {
			TrackImageDownload(destination_id, destination);
		}
	}
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.cpu_read |= source.cpu_read;
		destination.MarkGpuModified();
		TrackImageRead(destination_id);
		if (destination.cpu_read) {
			TrackImageDownload(destination_id, destination);
		}
	}
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if (cached.depth_id || (!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool depth_aspect_match =
	    DepthAspectTransferFormat(cached.info.pixel_format) ==
	    DepthAspectTransferFormat(requested.pixel_format);
	const bool stencil_compatible =
	    requested.HasStencil()
	        ? cached.info.HasStencil()
	        : (cached.info.pixel_format != vk::Format::eS8Uint && depth_aspect_match);
	const bool bpp_match = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264, PPSA04288
	// A depth or storage view can cover a prefix of the same array. HTile describes the
	// depth view separately from the texel layout preserved in either direction.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() &&
	    (requested.metadata.kind == ImageMetadataKind::None ||
	     requested.metadata.kind == ImageMetadataKind::Htile) &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	// Depth bytes sampled through a color format no depth view provides (16_UINT, 8_8_UNORM)
	// need a color copy of the whole single-sample depth layout.
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasSeparateStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// PPSA18026
	// An image heap samples a whole depth array while a draw renders one of its slices. A view the
	// depth format can be sampled as, with more layers or levels, grows the depth image instead
	// of moving it to a color copy.
	const bool grow_depth =
	    binding == BindingType::Texture && cached.info.IsDepth() && !cached.info.HasStencil() &&
	    !requested.IsVolume() && requested.samples == cached.info.samples &&
	    IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_compatible && bpp_match);
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	if (!recreate) {
		return cached_id;
	}
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data               = cached.info.data;
		info.resources          = cached.info.resources;
		info.mip_layout         = cached.info.mip_layout;
		info.tiling             = cached.info.tiling;
		info.tiled_slice_stride = cached.info.tiled_slice_stride;
		info.first_tail_level   = cached.info.first_tail_level;
	}
	if (grow_depth) {
		info.pixel_format = cached.info.pixel_format;
		info.guest_format = cached.info.guest_format;
		info.metadata     = cached.info.metadata;
	}
	info.htile_initial_clear  = false;
	const auto replacement_id = InsertImage(info);
	auto&      replacement    = m_slot_images[replacement_id];
	auto&      cached_after   = m_slot_images[cached_id];
	replacement.usage         = cached_after.usage;
	replacement.cpu_read |= cached_after.cpu_read;
	if (cached_after.binding.is_bound || cached_after.binding.is_target) {
		cached_after.binding.needs_rebind = true;
	}
	// The last depth image to acquire an HTile range holds its pending clears. A texel alias has no
	// HTile and may write only some tiles before the next depth bind, so a single-subresource owner
	// first applies the clear that bind would load. Array clears may be stale or outside the HTile.
	const auto metadata  = m_surface_metas.find(cached.info.metadata.range.address);
	const bool owns_meta = metadata != m_surface_metas.end() && metadata->second.owner == cached_id;
	if (owns_meta && metadata->second.depth_clear_mask.test(0) && !info.IsDepth() &&
	    cached.info.resources == ImageSubresources {} &&
	    (ImageAspectMask(cached.backing.format) & vk::ImageAspectFlagBits::eDepth)) {
		vk::ClearValue clear {};
		clear.depthStencil.depth =
		    std::bit_cast<float>(static_cast<uint32_t>(cached.info.metadata.clear_word));
		ClearImage(m_scheduler.Current(), cached_id, cached.backing.format,
		           {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}, clear);
	}
	// The copy below covers only the cached layers and levels; the rest start from guest memory.
	if (info.resources.levels > cached.info.resources.levels ||
	    info.resources.layers > cached.info.resources.layers) {
		InitializeImage(replacement_id);
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement_id);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (grow_depth && owns_meta) {
		// The grown image keeps the pending HTile clears of every slice.
		metadata->second.owner = replacement_id;
	}
	// Preserve live separate stencil planes when replacing a combined depth/stencil image with
	// a depth-only or color alias, so subsequent stencil sampling or re-association keeps the
	// GPU stencil data instead of re-uploading stale guest RAM.
	if (!m_slot_images[replacement_id].info.HasStencil() && m_scheduler.Active() &&
	    m_slot_images[cached_id].backing.samples == 1 &&
	    (ImageAspectMask(m_slot_images[cached_id].backing.format) &
	     vk::ImageAspectFlagBits::eStencil)) {
		const auto cached_stencil_range = m_slot_images[cached_id].info.stencil;
		const auto stencil_ids          = m_slot_images[cached_id].stencil_ids;
		for (const auto stencil_id: stencil_ids) {
			const auto& stencil_cur = m_slot_images[stencil_id];
			if (!stencil_cur.registered || stencil_cur.depth_id != cached_id ||
			    stencil_cur.info.data != cached_stencil_range) {
				continue;
			}
			const auto  stencil_sub = stencil_cur.stencil_subresources;
			const auto& cached_cur  = m_slot_images[cached_id];
			if (stencil_sub.level_count == 0 || stencil_sub.layer_count == 0 ||
			    stencil_sub.base_level + stencil_sub.level_count > cached_cur.backing.mip_levels ||
			    stencil_sub.base_layer + stencil_sub.layer_count > cached_cur.backing.layers) {
				continue;
			}
			if (owns_meta && cached_cur.info.metadata.kind == ImageMetadataKind::Htile) {
				const auto meta = m_surface_metas.find(cached_cur.info.metadata.range.address);
				if (meta != m_surface_metas.end() && meta->second.owner == cached_id &&
				    stencil_sub.base_layer < meta->second.stencil_clear_mask.size() &&
				    meta->second.stencil_clear_mask.test(stencil_sub.base_layer) &&
				    cached_cur.info.resources == ImageSubresources {}) {
					vk::ClearValue clear {};
					clear.depthStencil.stencil =
					    static_cast<uint32_t>(cached_cur.info.metadata.clear_word >> 32u) & 0xffu;
					ClearImage(m_scheduler.Current(), cached_id, cached_cur.backing.format,
					           {vk::ImageAspectFlagBits::eStencil, 0, 1, stencil_sub.base_layer, 1},
					           clear);
					meta->second.stencil_clear_mask.reset(stencil_sub.base_layer);
				}
			}
			RefreshImage(stencil_id);
			const auto& cached_live  = m_slot_images[cached_id];
			const auto& stencil_live = m_slot_images[stencil_id];
			const bool  has_gpu_data =
			    cached_live.IsGpuModified() || stencil_live.IsGpuModified() ||
			    cached_live.usage.render_target ||
			    cached_live.backing.state.layout != vk::ImageLayout::eUndefined;
			if (!has_gpu_data) {
				continue;
			}
			auto standalone_info            = stencil_live.info;
			standalone_info.pixel_format    = vk::Format::eR8Uint;
			standalone_info.guest_format    = Prospero::BufferFormat::k8UInt;
			standalone_info.bytes_per_block = 1;
			standalone_info.samples         = 1;
			standalone_info.metadata        = {};
			standalone_info.stencil         = {};
			const auto standalone_id        = InsertImage(standalone_info);
			auto&      cached_ref           = m_slot_images[cached_id];
			auto&      standalone           = m_slot_images[standalone_id];
			const auto linear               = m_tiler.GetScratchBuffer(standalone.info.LinearSize());
			auto       copies               = standalone.info.BufferCopies(linear.offset);
			for (auto& copy: copies) {
				copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
				copy.imageSubresource.mipLevel += stencil_sub.base_level;
				copy.imageSubresource.baseArrayLayer += stencil_sub.base_layer;
			}
			cached_ref.Download(copies, linear.buffer, linear.offset, linear.size);
			for (auto& copy: copies) {
				copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eColor;
				copy.imageSubresource.mipLevel -= stencil_sub.base_level;
				copy.imageSubresource.baseArrayLayer -= stencil_sub.base_layer;
			}
			standalone.Upload(copies, linear.buffer, linear.offset, linear.size);
			TrackImage(standalone_id);
			CommitGpuWrite(standalone_id);
			auto& old_stencil = m_slot_images[stencil_id];
			if (old_stencil.binding.is_bound || old_stencil.binding.is_target) {
				old_stencil.binding.needs_rebind = true;
			}
		}
	}
	FreeImage(cached_id);
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() &&
	       requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block &&
	       requested.samples == 1 && cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, ImageId id) {
	auto& image = cache.m_slot_images[id];
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainBuffer(image.info.data.address, image.info.data.size, true);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified();
	cache.UntrackImageRead(id);
	cache.m_download_images.erase(id);
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, merged_id)) {
			return;
		}
		if (!Publish(cache, cached_id)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cache.FreeImage(cached_id);
}

} // namespace BcAlias

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool exact_format) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	// PS5: image heaps keep BC images and raw block views of their layers resident together, so a
	// raw read of a layer subset with the same levels views the BC image instead of evicting it.
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	const bool block_subresource = CanViewBlockSubresource(m_graphics, cached, requested, binding);
	if (!raw_view && !block_subresource && BcAlias::Matches(requested, cached.info) &&
	    !cached.IsCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool safe_to_delete = m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		// Compare the levels both layouts store. A new texture at a recycled address can
		// have the same extent and pitch but place mip zero after a different mip tail.
		const auto shared_levels =
		    std::min(requested.resources.levels, cached.info.resources.levels);
		const bool guest_texture = binding == BindingType::Texture &&
		                           (!cached.IsGpuModified() || cached.IsDefinitelyCpuDirty() ||
		                            cached.IsBufferModified());
		const bool compare_mips =
		    requested.resources == cached.info.resources ||
		    (guest_texture && requested.resources.levels != cached.info.resources.levels);
		if (requested.tile_mode != cached.info.tile_mode ||
		    (compare_mips && !std::equal(requested.mip_layout.begin(),
		                                 requested.mip_layout.begin() + shared_levels,
		                                 cached.info.mip_layout.begin()))) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width == cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth > cached.info.extent.depth))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsVolume() && cached.info.IsVolume() &&
		    requested.data.size != cached.info.data.size &&
		    (requested.extent.width != cached.info.extent.width ||
		     requested.extent.height != cached.info.extent.height)) {
			if (safe_to_delete) {
				FreeImage(cached_id);
			}
			return {merged_id};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		const bool compatible_format =
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format);
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources && compatible_format &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// Raw face writes can precede the first view of the full floating-point cube.
		const bool compatible_array = !exact_format && compatible_format && !cached.info.IsBlock() &&
		                              requested.extent == cached.info.extent &&
		                              requested.resources.levels == cached.info.resources.levels;
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if ((requested.pixel_format == cached.info.pixel_format || compatible_array) &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	if (requested.IsCompatible(cached.info) || block_subresource) {
		if (const auto view = requested.SubresourceOf(cached.info); view.mip >= 0) {
			return {cached_id, view.mip, view.layer};
		}
	}

	if (cached.info.IsCompatible(requested)) {
		if (const auto view = cached.info.SubresourceOf(requested); view.mip >= 0) {
			if (!merged_id) {
				return {ExpandImage(requested, cached_id)};
			}
			cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
			m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
			CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(view.mip),
			             static_cast<uint32_t>(view.layer));
			FreeImage(cached_id);
			return {merged_id};
		}
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id);
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
	}
	InitializeImage(expanded_id);
	const auto view =
	    source.info.IsCompatible(info) ? source.info.SubresourceOf(info) : ImageSubresource {};
	if (view.mip >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id);
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size,
		                   linear.tiler_barrier_ready);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.LinearLayout().slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = DepthStencilTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size,
	                   linear.tiler_barrier_ready);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

bool TextureCache::TryUploadMip0CpuDetiled(Image& image) {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_CPU_DETILE");
		return env == nullptr || env[0] == '\0' || std::strcmp(env, "0") != 0;
	}();
	if (!enabled || image.depth_id || UploadBinding(image) == BindingType::DepthTarget) {
		return false;
	}
	const auto& info = image.info;
	if (!info.IsTiled() || info.IsVolume() || info.resources.levels != 1u ||
	    info.resources.layers != 1u || info.samples != 1u ||
	    info.GetColorTransform() != ColorTransform::None ||
	    Prospero::IsFmaskTextureFormat(info.guest_format)) {
		return false;
	}
	const uint64_t linear_size = info.LinearSize();
	if (linear_size == 0 || linear_size > Common::kKeepScratchBytes ||
	    info.data.size == 0 || info.data.size > 4u * Common::kKeepScratchBytes) {
		return false;
	}
	const auto& mip    = info.mip_layout[0];
	const auto  linear = info.LinearLayout();
	const auto& staged = linear.mips[0];
	if (mip.offset > info.data.size || staged.offset > linear_size) {
		return false;
	}
	const uint32_t width_blocks = static_cast<uint32_t>(
	    (uint64_t {info.extent.width} + info.tiling.texel_width - 1u) / info.tiling.texel_width);
	const uint32_t height_blocks = static_cast<uint32_t>(
	    (uint64_t {info.extent.height} + info.tiling.texel_height - 1u) / info.tiling.texel_height);
	const bool     in_tail = 0u >= info.first_tail_level;
	const uint32_t tail_x  = in_tail ? mip.tail_x : 0u;
	const uint32_t tail_y  = in_tail ? mip.tail_y : 0u;
	const uint32_t linear_pitch_bytes = staged.pitch * info.tiling.block.bytes_per_element;
	const uint64_t avail_src          = info.data.size - mip.offset;
	const uint64_t avail_dst          = linear_size - staged.offset;
	if (!TileCanCpuDetileMip0(info.tiling, width_blocks, height_blocks, mip.pitch, tail_x, tail_y,
	                          linear_pitch_bytes, avail_src, avail_dst)) {
		return false;
	}
	if (!m_buffer_cache.CanStageImageFromHostBacking(info.data.address, info.data.size)) {
		return false;
	}
	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}

	thread_local std::vector<uint8_t> src_tls;
	thread_local std::vector<uint8_t> dst_tls;
	Common::ReuseContainer(src_tls, 4u * Common::kKeepScratchBytes);
	Common::ReuseContainer(dst_tls, Common::kKeepScratchBytes);
	src_tls.resize(info.data.size);
	dst_tls.assign(linear_size, 0u);
	if (!LibKernel::Memory::TryReadSparseBacking(info.data.address, src_tls.data(),
	                                             info.data.size)) {
		return false;
	}
	if (!TileDetileMip0Cpu(info.tiling, width_blocks, height_blocks, mip.pitch, tail_x, tail_y,
	                       linear_pitch_bytes, src_tls.data() + mip.offset, avail_src,
	                       dst_tls.data() + staged.offset, avail_dst)) {
		return false;
	}
	const auto [staging_buf, staging_offset] = m_buffer_cache.StageCpuImageData(dst_tls);
	if (staging_buf == nullptr) {
		return false;
	}
	const auto copies = info.BufferCopies(staging_offset);
	image.Upload(copies, staging_buf->Handle(), staging_offset, linear_size, false);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear_size);
	return true;
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload) {
		if (!image.IsBufferModified() && TryUploadMip0CpuDetiled(image)) {
			image.RefreshComplete();
			return;
		}
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		UploadImage(image, *source, source_offset);
		image.ClearBufferModified();
	}
	image.RefreshComplete();
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto& image         = m_slot_images[id];
		image.info.metadata = desc.info.metadata;
		// Native color metadata must not retain a reused HTile clear flag.
		m_surface_metas.erase(range.address);
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// Color metadata slices consist of complete 4 KiB blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	// Each slice holds the viewed mip's metadata in one run; DCC mips past the first tail mip
	// have none. FindImage moves base_level only for one-mip descriptors, which keep the slice.
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size) ||
	    m_buffer_cache.WriteBackTick(viewed.address, viewed.size) != 0) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 5u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		// No selected key to clear, or none left since the last check.
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
		}
		if (checked) {
			return;
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			// Compressed images cannot upload, so they must already hold native contents.
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			// 2D-array attachment views select 2D layers or, of a volume, depth slices.
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				// The GPU selects each slice's clear, so the CPU never waits for the metadata.
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				InitializeImage(id);
				const bool expand = desc.type != BindingType::VideoOut;
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				auto&      command_buffer = m_scheduler.Current();
				const auto area = BeginColorRendering(image, view.format, view.base_level,
				                                      image_first, count, nullptr, command_buffer);
				const auto command = command_buffer.Handle();
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(id);
				return;
			}
		}
		// Finish native metadata writes before reading backing bytes. This can submit the
		// scheduler, so discovery runs before final draw uploads and never holds the texture
		// lock across it.
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
	}
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t code = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			continue;
		}
		std::array<uint8_t, MetadataBlockSize> block;
		std::array<uint8_t, MetadataBlockSize> codes;
		codes.fill(code);
		bool uniform = true;
		for (uint64_t offset = 0; uniform && offset < mip.size; offset += block.size()) {
			const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
			if (!LibKernel::Memory::TryReadBacking(address + offset, block.data(), size)) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			uniform = std::memcmp(block.data(), codes.data(), size) == 0;
		}
		if (!uniform) {
			continue;
		}
		{
			std::scoped_lock lock {m_lock};
			const auto& image = m_slot_images[id];
			const bool depth = image.info.IsDepth();
			if (depth) {
				const auto value = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count,
			            image_first + slice, 1}, clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data. Invalidate the buffer before updating its backing.
		if (desc.type != BindingType::VideoOut) {
			block.fill(0xff);
			m_buffer_cache.InvalidateMemory(address, mip.size);
			for (uint64_t offset = 0; offset < mip.size; offset += block.size()) {
				const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
				LibKernel::Memory::WriteBacking(address + offset, block.data(), size);
			}
		}
	}
}

void TextureCache::RefreshImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	bool    copied_to_depth          = false;
	bool    preserve_buffer_modified = false;
	bool    preserve_cpu_read        = false;
	bool    preserve_tracked         = false;
	ImageId retired_standalone {};
	if (association) {
		auto& existing = m_slot_images[association];
		if (!existing.depth_id && existing.backing.image != nullptr) {
			// A standalone stencil target or single-sample R8Uint storage image can become the
			// stencil plane of this combined target. Preserve its last GPU writes, then retire
			// the standalone image via FreeImage so any resident ImageHeap or active binding
			// keeps a valid VkImage until the tick finishes and rediscovers the association on
			// the next draw instead of transitioning a null backing image.
			if (existing.IsGpuModified() &&
			    (existing.backing.format == vk::Format::eS8Uint ||
			     (existing.backing.format == vk::Format::eR8Uint && existing.backing.samples == 1 &&
			      depth.backing.samples == 1))) {
				RefreshImage(association);
				EXIT_NOT_IMPLEMENTED(existing.backing.samples != 1 || depth.backing.samples != 1);
				const auto linear = m_tiler.GetScratchBuffer(existing.info.LinearSize());
				auto       copies = existing.info.BufferCopies(linear.offset);
				existing.Download(copies, linear.buffer, linear.offset, linear.size);
				for (auto& copy: copies) {
					copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
					copy.imageSubresource.baseArrayLayer += depth.stencil_subresources.base_layer;
				}
				depth.Upload(copies, linear.buffer, linear.offset, linear.size);
				copied_to_depth = true;
			} else if (existing.IsBufferModified()) {
				preserve_buffer_modified = true;
			}
			preserve_cpu_read = existing.cpu_read;
			preserve_tracked  = existing.IsTracked();
			if (existing.binding.is_bound || existing.binding.is_target) {
				existing.binding.needs_rebind = true;
			}
			retired_standalone = association;
			association        = {};
		}
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		m_resolve_cache.Invalidate();
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
		if (copied_to_depth) {
			record.RefreshComplete();
			record.ClearBufferModified();
			record.MarkGpuModified();
		} else if (preserve_buffer_modified) {
			record.MarkBufferModified();
		}
		record.cpu_read |= preserve_cpu_read;
	}
	if (preserve_tracked) {
		// Arm write tracking on the replacement record before releasing the retired standalone
		// image so guest stencil pages stay write-protected without an unguarded window.
		TrackImage(association);
	}
	if (retired_standalone) {
		FreeImage(retired_standalone);
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool block_alias = false;

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			// Stencil descriptors name the associated plane; its depth owner supplies
			// the native image and the canonical guest tiling.
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				if (desc.type == BindingType::Storage && !desc.allow_stencil_clear_target) {
					// Depth/stencil Vulkan images do not support VK_IMAGE_USAGE_STORAGE_BIT;
					// materialize an R8Uint storage image initialized from the stencil aspect.
					const auto depth_id    = image.depth_id;
					const auto stencil_sub = image.stencil_subresources;
					RefreshImage(id);
					if (m_scheduler.Active()) {
						auto& depth = m_slot_images[depth_id];
						if (depth.info.metadata.kind == ImageMetadataKind::Htile) {
							const auto meta = m_surface_metas.find(depth.info.metadata.range.address);
							if (meta != m_surface_metas.end() && meta->second.owner == depth_id &&
							    stencil_sub.base_layer < meta->second.stencil_clear_mask.size() &&
							    meta->second.stencil_clear_mask.test(stencil_sub.base_layer) &&
							    depth.info.resources == ImageSubresources {} &&
							    (ImageAspectMask(depth.backing.format) &
							     vk::ImageAspectFlagBits::eStencil)) {
								vk::ClearValue clear {};
								clear.depthStencil.stencil =
								    static_cast<uint32_t>(depth.info.metadata.clear_word >> 32u) &
								    0xffu;
								ClearImage(m_scheduler.Current(), depth_id, depth.backing.format,
								           {vk::ImageAspectFlagBits::eStencil, 0, 1,
								            stencil_sub.base_layer, 1},
								           clear);
								meta->second.stencil_clear_mask.reset(stencil_sub.base_layer);
							}
						}
					}
					const auto storage_id = InsertImage(desc.info);
					auto&      storage    = m_slot_images[storage_id];
					auto&      depth_ref  = m_slot_images[depth_id];
					if (m_scheduler.Active() && depth_ref.backing.samples == 1 &&
					    storage.backing.samples == 1 &&
					    (ImageAspectMask(depth_ref.backing.format) &
					     vk::ImageAspectFlagBits::eStencil) &&
					    (depth_ref.IsGpuModified() || depth_ref.usage.render_target ||
					     depth_ref.backing.state.layout != vk::ImageLayout::eUndefined)) {
						const auto linear = m_tiler.GetScratchBuffer(storage.info.LinearSize());
						auto       copies = storage.info.BufferCopies(linear.offset);
						for (auto& copy: copies) {
							copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
							copy.imageSubresource.baseArrayLayer += stencil_sub.base_layer;
						}
						depth_ref.Download(copies, linear.buffer, linear.offset, linear.size);
						for (auto& copy: copies) {
							copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eColor;
							copy.imageSubresource.baseArrayLayer -= stencil_sub.base_layer;
						}
						storage.Upload(copies, linear.buffer, linear.offset, linear.size);
						storage.RefreshComplete();
						storage.ClearBufferModified();
					}
					FreeImage(id);
					result = storage_id;
					break;
				}
				result = id;
				break;
			}
			// Even equal-sized allocations can place different mip chains within one tail tile.
			if (image.info.resources.levels == desc.info.resources.levels &&
			    SameBacking(image.info, desc.info, exact_format)) {
				result = id;
			} else if (image.SafeToDownload() &&
			           BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		desc.stamp = m_resolve_cache.Stamp(desc.info, candidates.size(), result);

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			// Later candidates resolve against a view's container and keep its layout, so
			// only a new view replaces the view's mip and layer.
			for (const auto candidate: candidates) {
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto overlap = ResolveOverlap(merged_info, desc.type, candidate, result, exact_format);
				if (overlap.image) {
					result = overlap.image;
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			// PS5: image heaps hold a descriptor per dynamic-resolution extent of a render target,
			// and only one extent at an address holds data, so heap lookups create no second one.
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
					       image->heap_refs.load(std::memory_order_relaxed) != 0u &&
					       image->info.data.address == desc.info.data.address &&
					       image->info.type == desc.info.type &&
					       image->info.extent != desc.info.extent;
			    })) {
				return {};
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			// Shader-converted color views need their raw texels even when the guest
			// address also has a depth image whose sampling view would return depth.
			const bool needs_color = resolved.info.IsDepth() &&
			                         Prospero::RemapTextureFormat(desc.info.guest_format) !=
			                             desc.info.guest_format;
			if (needs_color || (exact_format && resolved.info.pixel_format != desc.info.pixel_format)) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				FreeImage(result);
				result = {};
			}
		}
		if (!result) {
			result         = InsertImage(desc.info);
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			}
		}
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		if (desc.type == BindingType::DepthTarget) {
			if (image.depth_id) {
				// The combined attachment already owns this stencil plane.
				desc.view_info.base_layer += image.stencil_subresources.base_layer;
				result = image.depth_id;
			}
			desc.view_info.format = m_slot_images[result].backing.format;
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

void TextureCache::UpdateImage(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id) {
			owner = &m_slot_images[owner->depth_id];
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc, bool discard_contents) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	// Storage readback also queues the first GPU write since the CPU last wrote the image: an
	// image rewritten every frame would otherwise be downloaded at every GL2 writeback. GPU data
	// in the buffer cache over the whole image is not a CPU write. Read before RefreshImage
	// uploads the CPU write.
	const bool first_write =
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	if (discard_contents && desc.type == BindingType::Storage) {
		TrackImage(id);
	} else {
		RefreshImage(id);
	}
	if (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			CommitGpuWrite(id);
			TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.usage.render_target = true;
	RefreshImage(id);
	CommitGpuWrite(id);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (desc.info.HasSeparateStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                             static_cast<uint32_t>(offset / slice_size),
		                             desc.info.resources.layers};
	}
	const bool preserve_stencil_compressed =
	    !desc.info.HasStencil() && image.info.HasStencil() &&
	    image.info.metadata.kind == ImageMetadataKind::Htile &&
	    desc.info.metadata.kind == ImageMetadataKind::Htile &&
	    image.info.metadata.range == desc.info.metadata.range &&
	    image.info.metadata.stencil_compressed;
	if (desc.info.pixel_format == image.info.pixel_format) {
		image.info.stencil = desc.info.stencil;
	}
	image.info.metadata = desc.info.metadata;
	if (preserve_stencil_compressed) {
		image.info.metadata.stencil_compressed = true;
	}
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted) {
			m_resolve_cache.Invalidate();
		}
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.depth_clear_mask.set();
			metadata->second.stencil_clear_mask.set();
		}
		const uint32_t desc_layers  = std::max(desc.info.resources.layers, 1u);
		metadata->second.layers     = std::max(image.info.resources.layers, desc_layers);
		metadata->second.slice_size = desc.info.metadata.range.size / desc_layers;
		metadata->second.owner      = id;
	}
	RefreshImage(id);
	CommitGpuWrite(id);
	if (image.info.HasSeparateStencil()) {
		if (desc.info.HasSeparateStencil()) {
			RefreshImage(AssociateStencil(id, desc.info.stencil));
		} else {
			const auto plane = FindStencilPlane(image, image.info.stencil);
			if (plane) RefreshImage(plane);
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(id);
	if (image.info.HasSeparateStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(stencil_id);
	}
}

void TextureCache::CommitGpuWrite(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified();
	TrackImageRead(id);
	if (image.cpu_read) {
		TrackImageDownload(id, image);
	}
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	if (command.GetContext().GetRenderExecutor().HasPendingIndirectDispatches()) {
		command.GetContext().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	std::scoped_lock lock {m_lock};
	struct ClearTarget {
		ImageId               id {};
		ImageId               stencil_id {};
		vk::ImageAspectFlags  aspect {};
		ImageSubresourceRange subresources {};
		vk::Format            format = vk::Format::eUndefined;
		vk::ClearValue        clear {};
	};
	std::vector<ClearTarget>        targets;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&           owner = m_slot_images[id];
		vk::ImageAspectFlags  candidate {};
		ImageId               candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = DataAspect(owner.info.pixel_format);
		}
		if (!candidate) {
			continue;
		}
		const ImageId candidate_stencil_id = owner.depth_id ? id : ImageId {};
		auto existing = std::ranges::find_if(targets, [&](const ClearTarget& entry) {
			return entry.id == candidate_id && entry.aspect == candidate &&
			       entry.subresources == candidate_subresources;
		});
		if (existing != targets.end()) {
			if (candidate_stencil_id) {
				existing->stencil_id = candidate_stencil_id;
			}
			continue;
		}
		targets.push_back({candidate_id, candidate_stencil_id, candidate, candidate_subresources});
	}
	if (targets.empty()) {
		return false;
	}
	for (auto& target: targets) {
		const auto& image = m_slot_images[target.id];
		if (target.aspect == vk::ImageAspectFlagBits::eColor) {
			const bool decoded =
			    DecodeColorDwordFill(image.info.pixel_format, packed_clear, target.clear.color);
			const bool finite_float =
			    !IsFloatColorFormat(image.info.pixel_format) ||
			    (std::isfinite(target.clear.color.float32[0]) &&
			     std::isfinite(target.clear.color.float32[1]) &&
			     std::isfinite(target.clear.color.float32[2]) &&
			     std::isfinite(target.clear.color.float32[3]));
			if (decoded && finite_float) {
				target.format = image.backing.format;
			} else if (!DecodeBitExactIntegerClear(m_graphics, image, target.subresources,
			                                       packed_clear, target.format,
			                                       target.clear.color)) {
				return false;
			}
		} else {
			uint8_t stencil_clear = 0;
			if ((target.aspect == vk::ImageAspectFlagBits::eDepth &&
			     !DecodePackedDepthClear(image.info.pixel_format, packed_clear,
			                             target.clear.depthStencil.depth)) ||
			    (target.aspect == vk::ImageAspectFlagBits::eStencil &&
			     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
				return false;
			}
			target.clear.depthStencil.stencil = stencil_clear;
			target.format                     = image.backing.format;
		}
	}
	for (const auto& target: targets) {
		ClearImage(command, target.id, target.format,
		           {target.aspect, target.subresources.base_level, target.subresources.level_count,
		            target.subresources.base_layer, target.subresources.layer_count},
		           target.clear);
		if (target.stencil_id) {
			TrackImage(target.stencil_id);
			CommitGpuWrite(target.stencil_id);
		}
	}
	return true;
}

bool TextureCache::CopyImageFromBuffer(CommandBuffer& command, uint64_t dst_address,
                                       uint64_t src_address, uint64_t size) {
	if (command.IsInvalid() || !GuestRange {dst_address, size}.Valid() ||
	    !GuestRange {src_address, size}.Valid()) {
		EXIT("TextureCache: invalid image copy from buffer\n");
	}
	if (command.GetContext().GetRenderExecutor().HasPendingIndirectDispatches()) {
		command.GetContext().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	if (src_address < dst_address + size && dst_address < src_address + size) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 4> src_ids;
	Common::SmallVector<ImageId, 4> dst_ids;
	ForEachImageInRegion(src_address, size, [&](ImageId id, Image&) { src_ids.push_back(id); });
	if (src_ids.size() != 1) {
		return false;
	}
	ForEachImageInRegion(dst_address, size, [&](ImageId id, Image&) { dst_ids.push_back(id); });
	if (dst_ids.size() != 1 || src_ids.front() == dst_ids.front()) {
		return false;
	}
	const ImageId src_id = src_ids.front();
	const ImageId dst_id = dst_ids.front();
	const auto&   src    = m_slot_images[src_id];
	const auto&   dst    = m_slot_images[dst_id];
	if (src.depth_id || dst.depth_id || src.backing.image == nullptr ||
	    dst.backing.image == nullptr || src.info.data.address != src_address ||
	    src.info.data.size != size || dst.info.data.address != dst_address ||
	    dst.info.data.size != size || !src.IsGpuModified() || src.IsBufferModified() ||
	    src.IsCpuDirty() || dst.info.HasStencil() || src.backing.samples != 1 ||
	    dst.backing.samples != 1 ||
	    src.info.metadata.compression != VideoOutCompression::Uncompressed ||
	    dst.info.metadata.compression != VideoOutCompression::Uncompressed ||
	    src.info.extent != dst.info.extent || src.info.resources != dst.info.resources ||
	    src.info.type != dst.info.type || src.info.tile_mode != dst.info.tile_mode ||
	    src.info.pitch != dst.info.pitch || src.info.bytes_per_block != dst.info.bytes_per_block ||
	    src.info.GetColorTransform() != dst.info.GetColorTransform()) {
		return false;
	}
	const bool src_depth  = src.info.IsDepth();
	const bool dst_depth  = dst.info.IsDepth();
	const bool formats_ok =
	    src.backing.format == dst.backing.format ||
	    (!src_depth && !dst_depth &&
	     vk::blockSize(src.backing.format) == vk::blockSize(dst.backing.format)) ||
	    (src_depth != dst_depth &&
	     CanCopyAspectToColor(src_depth ? src.backing.format : dst.backing.format,
	                          src_depth ? dst.backing.format : src.backing.format));
	if (!formats_ok) {
		return false;
	}
	if (src.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto metadata  = m_surface_metas.find(src.info.metadata.range.address);
		const bool owns_meta = metadata != m_surface_metas.end() && metadata->second.owner == src_id;
		if (owns_meta && metadata->second.depth_clear_mask.test(0) &&
		    src.info.resources == ImageSubresources {} &&
		    (ImageAspectMask(src.backing.format) & vk::ImageAspectFlagBits::eDepth)) {
			vk::ClearValue clear {};
			clear.depthStencil.depth =
			    std::bit_cast<float>(static_cast<uint32_t>(src.info.metadata.clear_word));
			ClearImage(command, src_id, src.backing.format,
			           {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}, clear);
			metadata->second.depth_clear_mask.reset(0);
		}
	}
	TouchImage(m_slot_images[src_id]);
	TouchImage(m_slot_images[dst_id]);
	CopyImage(dst_id, src_id);
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	if (command.GetContext().GetRenderExecutor().HasPendingIndirectDispatches()) {
		command.GetContext().GetRenderExecutor().FlushPendingIndirectDispatches(command);
	}
	auto& image = m_slot_images[id];
	const auto aspects = ImageAspectMask(image.backing.format);
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasSeparateStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(stencil_id);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command);
		command.Handle().endRendering();
		CommitGpuWrite(id);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command);
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(id);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             CommandBuffer&        command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.Handle().beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.LinearLayout().slice_stride;
	const auto     transfer_bytes   = DepthStencilTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	auto       host_linear = m_tiler.GetScratchBuffer(transfer_size);
	const std::array copies {vk::BufferImageCopy {host_linear.offset,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	image.Download(copies, host_linear.buffer, host_linear.offset, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (m_scheduler.Active() &&
	    m_scheduler.Context().GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_scheduler.Context().GetRenderExecutor().FlushPendingIndirectDispatches(
		    m_scheduler.Current());
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(linear.offset, levels);
		image.Download(copies, linear.buffer, linear.offset, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto& image = m_texture_cache.m_slot_images[selected];
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	m_scheduler.Context().NotifyRayTracingMemoryWrite(image.info.data.address, copy_size);
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	return true;
}

bool TextureCache::DownloadImageMemory(ImageId id, bool force_trap) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range = image.info.data;
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		return false;
	}
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier2 barrier {};
	barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite |
	                        vk::AccessFlagBits2::eTransferWrite |
	                        vk::AccessFlagBits2::eShaderWrite;
	barrier.dstStageMask  = vk::PipelineStageFlagBits2::eHost;
	barrier.dstAccessMask = vk::AccessFlagBits2::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.Current().QueueBufferBarrier(barrier);
	const bool trap_write_back =
	    force_trap || m_readback_storage_images || (!m_readback_linear_images && image.read_tracked);
	// Guest accesses to trapped write-backs wait until the stored data lands. Arm the write-back
	// watcher before releasing read_tracked so access_watchers stays non-zero without a window.
	if (trap_write_back) {
		{
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.push_back({range, m_scheduler.CurrentTick()});
			m_pending_write_backs.fetch_add(1, std::memory_order_release);
		}
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	UntrackImageRead(id);
	m_scheduler.DeferPriorityOperation([this, download = std::move(download), range,
	                                    trapped = trap_write_back] {
		download.buffer->Invalidate(download.offset, range.size);
		LibKernel::Memory::WriteBackingDiff(range.address, download.mapped, range.size);
		if (trapped) {
			m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
			// Priority operations run in queue order, so this write-back is the oldest.
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.pop_front();
			m_pending_write_backs.fetch_sub(1, std::memory_order_release);
		}
	});
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (m_pending_write_backs.load(std::memory_order_acquire) == 0) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

bool TextureCache::HasReadTrackedImage(uint64_t address, uint64_t size) {
	if (m_read_tracked_count.load(std::memory_order_acquire) == 0) {
		return false;
	}
	std::scoped_lock lock {m_lock};
	bool             found = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (image.read_tracked) {
			found = true;
			return true;
		}
		return false;
	});
	return found;
}

bool TextureCache::ReadMemory(uint64_t address, uint64_t size, bool is_write) {
	if (m_read_tracked_count.load(std::memory_order_acquire) == 0) {
		return false;
	}
	const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	{
		std::scoped_lock lock {m_lock};
		bool             found = false;
		ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId, Image& image) {
			if (image.read_tracked) {
				found = true;
				return true;
			}
			return false;
		});
		if (!found) {
			return false;
		}
	}
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported image readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     address, size);
	}
	const bool from_other_thread = m_scheduler.Context().HasGpu() && !GuestGpu::IsGpuThread();
	uint64_t   wait_tick         = 0;
	auto       download_on_gpu   = [this, page_begin, page_end, address, size, is_write,
	                                from_other_thread, &wait_tick] {
		{
			std::scoped_lock lock {m_lock};
			Common::SmallVector<ImageId, 8> image_ids;
			ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId id, Image& image) {
				if (image.read_tracked) {
					image_ids.push_back(id);
				}
			});
			for (const auto id: image_ids) {
				auto& image = m_slot_images[id];
				if (!image.read_tracked) {
					continue;
				}
				if (!is_write && image.Overlaps(address, size)) {
					image.cpu_read = true;
				}
				m_download_images.erase(id);
				if (DownloadImageMemory(id, true)) {
					wait_tick = std::max(wait_tick, m_scheduler.CurrentTick());
				} else {
					UntrackImageRead(id);
				}
			}
		}
		if (wait_tick != 0) {
			if (from_other_thread) {
				if (wait_tick == m_scheduler.CurrentTick()) {
					m_scheduler.Flush();
				}
			} else {
				m_scheduler.Wait(wait_tick);
				m_scheduler.WaitPriorityOperations(wait_tick);
			}
		}
	};
	if (from_other_thread) {
		m_scheduler.Context().GetGpu().SendCommandSync(std::move(download_on_gpu));
		if (wait_tick != 0) {
			m_scheduler.WaitPriorityOperations(wait_tick);
		}
	} else {
		download_on_gpu();
	}
	return true;
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size) {
	if (size == 0 ||
	    (*m_image_base_refcount)[ImageBaseHashSlot(address)].load(std::memory_order_acquire) ==
	        0u) {
		return;
	}
	std::scoped_lock lock {m_lock};
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		image.ClearGpuModified();
		image.MarkBufferModified();
		UntrackImageRead(id);
		m_download_images.erase(id);
	});
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	// Each layer holds its levels from the smallest up, and the tail levels share one block.
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.pitch        = std::max(info.pitch >> first, 1u);
	part.first_tail_level -= std::min(first, info.first_tail_level);
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	return true;
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	const auto page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	for (;;) {
		if (m_read_tracked_count.load(std::memory_order_acquire) != 0) {
			bool needs_readback = false;
			{
				std::scoped_lock lock {m_lock};
				ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId, Image& owner) {
					if (owner.read_tracked &&
					    (address > owner.info.data.address ||
					     address + size < owner.info.data.End())) {
						needs_readback = true;
						return true;
					}
					return false;
				});
			}
			if (needs_readback) {
				(void)ReadMemory(address, size, true);
			}
		}

		std::scoped_lock lock {m_lock};
		bool             retry = false;
		Common::SmallVector<ImageId, 8> image_ids;
		ForEachImageInRegion(page_begin, page_end - page_begin, [&](ImageId id, Image& owner) {
			if (owner.read_tracked &&
			    (address > owner.info.data.address || address + size < owner.info.data.End())) {
				retry = true;
				return true;
			}
			image_ids.push_back(id);
			return false;
		});
		if (retry) {
			continue;
		}
		for (const auto id: image_ids) {
			auto& owner = m_slot_images[id];
			if (owner.Overlaps(address, size)) {
				UntrackImageRead(id);
				m_download_images.erase(id);
				owner.MarkCpuDirty();
				UntrackImage(id);
				continue;
			}
			const auto image_begin = owner.info.data.address;
			const auto image_end   = owner.info.data.End();
			if (page_end < image_end) {
				UntrackImageHead(id);
			} else if (image_begin < page_begin) {
				UntrackImageTail(id);
			} else {
				MarkAsMaybeDirty(id, owner);
			}
		}
		return;
	}
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	return found != m_surface_metas.end();
}

vk::ImageAspectFlags TextureCache::MetaClearedAspects(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.depth_clear_mask.size()) {
		return {};
	}
	vk::ImageAspectFlags aspects {};
	if (found->second.depth_clear_mask.test(slice)) {
		aspects |= vk::ImageAspectFlagBits::eDepth;
	}
	if (found->second.stencil_clear_mask.test(slice)) {
		aspects |= vk::ImageAspectFlagBits::eStencil;
	}
	return aspects;
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	return static_cast<bool>(MetaClearedAspects(address, slice));
}

bool TextureCache::ClearMeta(uint64_t address, vk::ImageAspectFlags aspects, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || !aspects) {
		return false;
	}
	auto&          meta       = found->second;
	const uint64_t slice_size = meta.slice_size;
	const uint32_t layers     = std::max(meta.layers, 1u);
	if (size == 0 || slice_size == 0 || size >= slice_size * layers) {
		if (aspects & vk::ImageAspectFlagBits::eDepth) {
			meta.depth_clear_mask.set();
		}
		if (aspects & vk::ImageAspectFlagBits::eStencil) {
			meta.stencil_clear_mask.set();
		}
		return true;
	}
	if (size < slice_size) {
		return false;
	}
	const uint32_t cleared_slices = static_cast<uint32_t>(
	    std::min<uint64_t>({layers, size / slice_size, meta.depth_clear_mask.size()}));
	for (uint32_t slice = 0; slice < cleared_slices; ++slice) {
		if (aspects & vk::ImageAspectFlagBits::eDepth) {
			meta.depth_clear_mask.set(slice);
		}
		if (aspects & vk::ImageAspectFlagBits::eStencil) {
			meta.stencil_clear_mask.set(slice);
		}
	}
	return true;
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear,
                             vk::ImageAspectFlags aspects) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.depth_clear_mask.size()) {
		return false;
	}
	if (aspects & vk::ImageAspectFlagBits::eDepth) {
		found->second.depth_clear_mask.set(slice, is_clear);
	}
	if (aspects & vk::ImageAspectFlagBits::eStencil) {
		found->second.stencil_clear_mask.set(slice, is_clear);
	}
	return true;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

bool TextureCache::HasGpuModifiedImageInRegion(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             found = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (image.registered && image.IsGpuModified()) {
			found = true;
			return true;
		}
		return false;
	});
	return found;
}

bool TextureCache::HasDepthImageAtAddress(uint64_t address) {
	std::scoped_lock lock {m_lock};
	bool             found = false;
	ForEachImageWithAddress(address, [&](ImageId, Image& image) {
		if (image.registered && !image.depth_id && image.info.IsDepth()) {
			found = true;
		}
	});
	return found;
}

bool TextureCache::HasConflictingImageInRegion(const ImageInfo& requested, bool sampled_depth_ok,
                                               uint32_t swizzle) {
	std::scoped_lock lock {m_lock};
	bool             conflict = false;
	ForEachImageInRegion(requested.data.address, requested.data.size, [&](ImageId, Image& image) {
		if (!image.registered) {
			return false;
		}
		if (image.depth_id && image.info.data == requested.data &&
		    m_slot_images[image.depth_id].info.samples == requested.samples &&
		    image.info.extent == requested.extent && image.info.type == requested.type &&
		    image.info.resources.levels >= requested.resources.levels &&
		    image.info.resources.layers >= requested.resources.layers &&
		    requested.bytes_per_block == 1 &&
		    requested.guest_format == Prospero::BufferFormat::k8UInt) {
			return false;
		}
		if (sampled_depth_ok && image.info.IsDepth() && !image.depth_id &&
		    requested.data.address == image.info.data.address &&
		    requested.data.size <= image.info.data.size && requested.type == image.info.type &&
		    requested.BlockExtent() == image.info.BlockExtent() &&
		    requested.bytes_per_block == image.info.bytes_per_block &&
		    requested.samples == image.info.samples &&
		    image.info.tile_mode == requested.tile_mode &&
		    !(image.info.resources < requested.resources) &&
		    requested.IsVolume() == image.info.IsVolume() &&
		    Prospero::RemapTextureFormat(requested.guest_format) == requested.guest_format &&
		    IsSupportedSampledDepthView(image.info.pixel_format, requested.pixel_format, swizzle)) {
			return false;
		}
		if ((image.info.resources.levels == requested.resources.levels &&
		     SameBacking(image.info, requested, false)) ||
		    ((requested.IsCompatible(image.info) ||
		      (m_graphics.supports_block_texel_view && !requested.IsBlock() &&
		       image.info.IsBlock())) &&
		     requested.SubresourceOf(image.info).mip >= 0)) {
			return false;
		}
		conflict = true;
		return true;
	});
	return conflict;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		FreeImage(id);
	}
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	m_tiler.TrimScratchArenas();
	const uint64_t   tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	m_graphics.TrimImagePool(0);
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
		if (m_total_used_memory < m_trigger_gc_memory) {
			return;
		}
	}
	const auto collect = [&](bool allow_aggressive) {
		bool     pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool     aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		uint64_t age        = 160;
		size_t   deletions  = 10;
		if (aggressive) {
			age       = 16;
			deletions = 40;
		} else if (pressured) {
			age       = 80;
			deletions = 20;
		}
		if (tick < age) {
			return;
		}
		std::vector<ImageId> candidates;
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			// An edge write means the guest reused the memory: free the image without download.
			MarkDirtyIfEdgesModified(*owner);
			if (owner->SafeToDownload() &&
			    (!pressured || owner->info.HasStencil() || !DownloadImageMemory(id))) {
				continue;
			}
			--deletions;
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
}

bool TextureCache::ProcessDownloadImages() {
	if (m_readback_linear_images || m_readback_tiled_images) {
		return DownloadQueuedImages();
	}
	return DownloadCpuReadImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images ? DownloadQueuedImages() : DownloadCpuReadImages();
}

bool TextureCache::DownloadCpuReadImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (auto it = m_download_images.begin(); it != m_download_images.end();) {
		const auto id    = *it;
		auto&      image = m_slot_images[id];
		if (!image.cpu_read) {
			++it;
			continue;
		}
		if (image.IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
		it = m_download_images.erase(it);
	}
	return downloaded;
}

bool TextureCache::DownloadQueuedImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
	}
	m_download_images.clear();
	return downloaded;
}

} // namespace Libs::Graphics
