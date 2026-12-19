#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include "common/alignment.h"
#include "common/fastHash.h"
#include "graphics/host_gpu/renderer/image/imageView.h"

#include <atomic>
#include <cstring>
#include <shared_mutex>

namespace Libs::Graphics {
namespace {

uint64_t Multiply(uint64_t left, uint64_t right) {
	EXIT_IF(right != 0 && left > UINT64_MAX / right);
	return left * right;
}

uint64_t Add(uint64_t left, uint64_t right) {
	EXIT_IF(right > UINT64_MAX - left);
	return left + right;
}

bool IsDepthPlane(const ImageInfo& info) {
	return info.IsDepth() && (info.tile_mode == Prospero::TileMode::kDepth ||
	                          info.tile_mode == Prospero::TileMode::kLinear);
}

GuestRange TiledMipRange(const ImageInfo& info, uint32_t level) {
	const auto& block = info.tiling.block;
	if (info.tile_mode != Prospero::TileMode::kStandard4KB ||
	    block.family != TileBlockFamily::Standard4KB || info.IsVolume() || info.samples != 1 ||
	    info.HasMetadata() || level >= info.resources.levels || level >= info.mip_layout.size() ||
	    info.tiling.texel_width == 0 || info.tiling.texel_height == 0) {
		return {};
	}
	const auto extent = info.MipExtent(level);
	const auto width  = (extent.width + info.tiling.texel_width - 1u) / info.tiling.texel_width;
	const auto height = (extent.height + info.tiling.texel_height - 1u) / info.tiling.texel_height;
	const auto& mip   = info.mip_layout[level];
	uint32_t last = 0, origin = 0;
	if (!std::has_single_bit(width) || !std::has_single_bit(height) ||
	    width > block.block_width || height > block.block_height ||
	    mip.tail_x > block.block_width - width || mip.tail_y > block.block_height - height ||
	    mip.tail_x % width != 0 || mip.tail_y % height != 0 ||
	    !TileGetBlockOffset(block, width - 1u, height - 1u, 0, last) ||
	    !TileGetBlockOffset(block, mip.tail_x, mip.tail_y, 0, origin)) {
		return {};
	}
	// Standard4KB interleaves monotonically ordered X/Y bits, so the last
	// corner bounds every active texel. Tiling preserves any holes in this span.
	const uint64_t size = uint64_t {last} + block.bytes_per_element;
	if ((origin & (std::bit_ceil(size) - 1u)) != 0 || size > block.block_size - origin ||
	    mip.offset > UINT64_MAX - origin) {
		return {};
	}
	return {mip.offset + origin, size};
}

uint32_t CompactMipSize(const ImageInfo& info) {
	if (info.resources.levels != 1 || info.resources.layers != 1) {
		return 0;
	}
	const auto range = TiledMipRange(info, 0);
	if (range.size == 0 || range.size % 4 != 0 || range.address != 0) {
		return 0;
	}
	const auto alignment = std::max<uint64_t>(256, std::bit_ceil(range.size));
	const auto in_block  = info.data.address & (info.tiling.block.block_size - 1u);
	return (info.data.address & (alignment - 1u)) == 0 &&
	               range.size <= info.tiling.block.block_size - in_block
	           ? static_cast<uint32_t>(range.size)
	           : 0;
}

ImageLinearLayout ComputeLinearLayout(const ImageInfo& info) {
	ImageLinearLayout layout {};
	// Guest-linear and depth-plane slices hold every level at its guest offset and pitch.
	if (!info.IsTiled() || (IsDepthPlane(info) && info.resources.levels == 1)) {
		for (uint32_t level = 0; level < info.resources.levels; ++level) {
			const auto  slices  = info.MipExtent(level).depth;
			const auto& mip     = info.mip_layout[level];
			const auto  size    = mip.size / slices;
			layout.mips[level]  = {mip.offset, size, mip.pitch};
			layout.slice_stride = std::max(layout.slice_stride, Add(mip.offset, size));
		}
		if (info.TransferLayers() > 1 && info.data.size % info.TransferLayers() == 0) {
			layout.slice_stride = std::max(layout.slice_stride, info.data.size / info.TransferLayers());
		}
		return layout;
	}
	const auto bytes     = info.tiling.block.bytes_per_element;
	const auto alignment = std::max(bytes, 4u);
	uint64_t   offset    = 0;
	uint32_t   mip_pitch = info.IsVolume() ? info.extent.width : info.pitch;
	for (uint32_t level = 0; level < info.resources.levels; ++level) {
		const auto active = info.MipExtent(level);
		const auto linear_pitch =
		    Common::AlignUp(mip_pitch, info.tiling.texel_width) / info.tiling.texel_width;
		const auto rows =
		    Common::AlignUp(active.height, info.tiling.texel_height) / info.tiling.texel_height;
		const auto size = Multiply(Multiply(linear_pitch, rows), bytes);
		EXIT_IF(offset > UINT64_MAX - (alignment - 1u));
		offset             = Common::AlignUp<uint64_t>(offset, alignment);
		layout.mips[level] = {offset, size, linear_pitch};
		offset             = Add(offset, Multiply(size, active.depth));
		mip_pitch          = std::max(mip_pitch >> 1u, 1u);
	}
	return layout;
}

uint32_t ComputeDataAlignment(const ImageInfo& info) {
	if (!info.IsTiled()) {
		return 256;
	}
	const auto compact_size = CompactMipSize(info);
	if (compact_size != 0 && info.data.size == compact_size && info.mip_layout[0].size == compact_size) {
		return std::max(256u, std::bit_ceil(compact_size));
	}
	return info.tiling.block.block_size;
}

struct ImageLayoutCacheKey {
	uint64_t input_size            = 0;
	uint32_t width                 = 0;
	uint32_t height                = 0;
	uint32_t depth                 = 0;
	uint32_t levels                = 0;
	uint32_t layers                = 0;
	uint32_t samples               = 0;
	uint32_t input_pitch           = 0;
	uint32_t input_bytes_per_block = 0;
	uint32_t guest_format          = 0;
	uint32_t tile_mode             = 0;
	uint16_t addr_in_4k            = 0;
	uint8_t  flags                 = 0; // bit0: volume, bit1: depth, bit2: has_metadata
	uint8_t  reserved              = 0;

	bool operator==(const ImageLayoutCacheKey&) const noexcept = default;
};

struct ImageLayoutCacheValue {
	uint64_t                      data_size          = 0;
	uint64_t                      tiled_slice_stride = 0;
	uint32_t                      pitch              = 0;
	uint32_t                      bytes_per_block    = 0;
	uint32_t                      first_tail_level   = 16;
	uint32_t                      data_alignment     = 256;
	TileTextureBlockLayout        tiling {};
	std::array<TileMipLayout, 16> mip_layout {};
	ImageLinearLayout             linear_layout {};
};

class ImageLayoutCache {
public:
	static constexpr size_t Shards = 1024u;
	static constexpr size_t Ways   = 4u;

	struct Entry {
		ImageLayoutCacheKey   key {};
		ImageLayoutCacheValue value {};
		bool                  valid = false;
	};
	struct Shard {
		mutable std::shared_mutex mutex;
		std::array<Entry, Ways>   entries {};
		uint8_t                   next = 0;
	};

	static ImageLayoutCache& Instance() {
		static ImageLayoutCache cache;
		return cache;
	}

	ImageLayoutCache(): m_shards(std::make_unique<Shard[]>(Shards)) {}

	bool Lookup(const ImageLayoutCacheKey& key, ImageLayoutCacheValue& out) const {
		const size_t shard_idx =
		    static_cast<size_t>(Common::FastHashBytes(&key, sizeof(key))) & (Shards - 1u);
		const auto&      shard = m_shards[shard_idx];
		std::shared_lock lock(shard.mutex);
		for (const auto& entry: shard.entries) {
			if (entry.valid && entry.key == key) {
				out = entry.value;
				return true;
			}
		}
		return false;
	}

	void Insert(const ImageLayoutCacheKey& key, const ImageLayoutCacheValue& value) {
		const size_t shard_idx =
		    static_cast<size_t>(Common::FastHashBytes(&key, sizeof(key))) & (Shards - 1u);
		auto&            shard = m_shards[shard_idx];
		std::unique_lock lock(shard.mutex);
		for (auto& entry: shard.entries) {
			if (entry.valid && entry.key == key) {
				entry.value = value;
				return;
			}
		}
		shard.entries[shard.next] = {key, value, true};
		shard.next                = static_cast<uint8_t>((shard.next + 1u) & (Ways - 1u));
	}

private:
	std::unique_ptr<Shard[]> m_shards;
};

} // namespace

vk::Extent3D ImageInfo::MipExtent(uint32_t level) const {
	EXIT_IF(level >= resources.levels || level >= mip_layout.size());
	return {std::max(extent.width >> level, 1u), std::max(extent.height >> level, 1u),
	        IsVolume() ? std::max(extent.depth >> level, 1u) : resources.layers};
}

void ImageInfo::UpdateSize() {
	EXIT_IF(guest_format == Prospero::BufferFormat::kInvalid || extent.width == 0 ||
	        extent.height == 0 || extent.depth == 0 || resources.levels == 0 ||
	        resources.levels > mip_layout.size() || resources.layers == 0 || samples == 0 ||
	        !std::has_single_bit(samples));

	const uint16_t addr_in_4k =
	    (tile_mode == Prospero::TileMode::kStandard4KB && resources.levels == 1 &&
	     resources.layers == 1)
	        ? static_cast<uint16_t>(data.address & 0xfffu)
	        : 0u;
	const ImageLayoutCacheKey cache_key {
	    .input_size            = data.size,
	    .width                 = extent.width,
	    .height                = extent.height,
	    .depth                 = extent.depth,
	    .levels                = resources.levels,
	    .layers                = resources.layers,
	    .samples               = samples,
	    .input_pitch           = pitch,
	    .input_bytes_per_block = bytes_per_block,
	    .guest_format          = static_cast<uint32_t>(guest_format),
	    .tile_mode             = static_cast<uint32_t>(tile_mode),
	    .addr_in_4k            = addr_in_4k,
	    .flags                 = static_cast<uint8_t>((IsVolume() ? 1u : 0u) |
	                                                  (IsDepth() ? 2u : 0u) |
	                                                  (HasMetadata() ? 4u : 0u)),
	    .reserved              = 0u,
	};
	auto&                 cache = ImageLayoutCache::Instance();
	ImageLayoutCacheValue cached {};
	if (cache.Lookup(cache_key, cached)) {
		bytes_per_block          = cached.bytes_per_block;
		pitch                    = cached.pitch;
		tiling                   = cached.tiling;
		tiled_slice_stride       = cached.tiled_slice_stride;
		first_tail_level         = cached.first_tail_level;
		data.size                = cached.data_size;
		mip_layout               = cached.mip_layout;
		cached_linear_layout     = cached.linear_layout;
		cached_data_alignment    = cached.data_alignment;
		cached_layout_data_size  = data.size;
		cached_layout_pitch      = pitch;
		cached_layout_levels     = resources.levels;
		cached_layout_addr_in_4k = static_cast<uint16_t>(data.address & 0xfffu);
		cached_layout_tile_mode  = tile_mode;
		has_cached_layout        = true;
		return;
	}

	const bool auto_size = data.size == 0;
	TileTextureElementLayout element {};
	EXIT_NOT_IMPLEMENTED(!TileGetTextureElementLayout(guest_format, element));
	if (bytes_per_block == 0) {
		bytes_per_block = element.bytes;
	}
	EXIT_IF(bytes_per_block != element.bytes);
	tiling = {{.bytes_per_element = element.bytes}, element.texel_width, element.texel_height};
	tiled_slice_stride = 0;
	first_tail_level   = 16;

	if (samples > 1) {
		EXIT_NOT_IMPLEMENTED(IsVolume() || resources.levels != 1 ||
		                     (tile_mode != Prospero::TileMode::kDepth &&
		                      tile_mode != Prospero::TileMode::kRenderTarget));
		const auto fragments = std::countr_zero(samples);
		if (pitch == 0) {
			pitch = TileGetRenderTargetPitch(extent.width, bytes_per_block, fragments);
		}
		EXIT_NOT_IMPLEMENTED(!TileGetTextureBlockLayout(guest_format, tile_mode, false, tiling));
		if (data.size == 0) {
			TileSizeAlign slice {};
			EXIT_NOT_IMPLEMENTED(!TileGetRenderTargetSize(extent.width, extent.height, pitch,
			                                              bytes_per_block, slice, fragments));
			data.size = Multiply(slice.size, resources.layers);
		}
		EXIT_IF(data.size % resources.layers != 0);
		tiled_slice_stride = data.size / resources.layers;
		mip_layout[0]      = {0, data.size, pitch, extent.height};
	} else {
		if (pitch == 0) {
			pitch = TileGetTexturePitch(guest_format, extent.width, tile_mode);
		}
		EXIT_IF(pitch == 0);
		if (IsDepthPlane(*this) && resources.levels == 1) {
			EXIT_NOT_IMPLEMENTED(IsVolume());
			if (IsTiled()) {
				EXIT_NOT_IMPLEMENTED(
				    !TileGetTextureBlockLayout(guest_format, tile_mode, false, tiling));
			}
			if (data.size == 0) {
				TileSizeAlign slice {};
				TileGetTextureSize(guest_format, extent.width, extent.height, 1, tile_mode, &slice,
				                   nullptr, nullptr);
				data.size = Multiply(slice.size, resources.layers);
			}
			EXIT_IF(data.size % resources.layers != 0);
			const auto slice = data.size / resources.layers;
			EXIT_IF(Multiply(Multiply(pitch, extent.height), bytes_per_block) > slice);
			tiled_slice_stride = IsTiled() ? slice : 0;
			mip_layout[0]      = {0, data.size, pitch, extent.height};
		} else if (!IsTiled()) {
			TileSizeAlign  total {};
			TileSizeOffset offsets[16] {};
			TilePaddedSize padded[16] {};
			TileGetTextureSize(guest_format, extent.width, extent.height, resources.levels,
			                   tile_mode, &total, offsets, padded);
			if (data.size == 0) {
				data.size = Multiply(total.size, TransferLayers());
			}
			for (uint32_t level = 0; level < resources.levels; ++level) {
				mip_layout[level] = {offsets[level].offset,
				                     Multiply(offsets[level].size, MipExtent(level).depth),
				                     padded[level].width / element.texel_width,
				                     padded[level].height / element.texel_height};
			}
		} else {
			TileSurfaceLayout            surface {};
			const TileSurfaceDescription description {guest_format,
			                                          tile_mode,
			                                          IsVolume() ? TileSurfaceDimension::Dim3D
			                                                     : TileSurfaceDimension::Dim2D,
			                                          extent.width,
			                                          extent.height,
			                                          IsVolume() ? extent.depth : 1u,
			                                          resources.levels,
			                                          resources.layers};
			EXIT_NOT_IMPLEMENTED(
			    !TileGetTiledTextureLayout(description, surface, mip_layout.data()));
			tiling             = surface.texture;
			first_tail_level   = surface.first_tail_level;
			tiled_slice_stride = surface.block_slice_size;
			if (data.size == 0) {
				data.size = surface.total_size;
			}
			if (!IsVolume() && resources.layers > 1 && data.size % resources.layers == 0) {
				tiled_slice_stride = std::max(tiled_slice_stride, data.size / resources.layers);
			}
			if (!IsVolume()) {
				for (uint32_t level = 0; level < resources.levels; ++level) {
					mip_layout[level].size = Multiply(mip_layout[level].size, resources.layers);
				}
			}
			const auto compact_size = CompactMipSize(*this);
			if (compact_size != 0 && (auto_size || data.size == compact_size)) {
				data.size = mip_layout[0].size = compact_size;
			}
		}
	}

	cached_linear_layout     = ComputeLinearLayout(*this);
	cached_data_alignment    = ComputeDataAlignment(*this);
	cached_layout_data_size  = data.size;
	cached_layout_pitch      = pitch;
	cached_layout_levels     = resources.levels;
	cached_layout_addr_in_4k = static_cast<uint16_t>(data.address & 0xfffu);
	cached_layout_tile_mode  = tile_mode;
	has_cached_layout        = true;

	cache.Insert(cache_key, {
	                            .data_size          = data.size,
	                            .tiled_slice_stride = tiled_slice_stride,
	                            .pitch              = pitch,
	                            .bytes_per_block    = bytes_per_block,
	                            .first_tail_level   = first_tail_level,
	                            .data_alignment     = cached_data_alignment,
	                            .tiling             = tiling,
	                            .mip_layout         = mip_layout,
	                            .linear_layout      = cached_linear_layout,
	                        });
}

ImageLinearLayout ImageInfo::LinearLayout() const {
	if (has_cached_layout && cached_layout_data_size == data.size &&
	    cached_layout_pitch == pitch && cached_layout_levels == resources.levels &&
	    cached_layout_tile_mode == tile_mode) {
		return cached_linear_layout;
	}
	return ComputeLinearLayout(*this);
}

uint32_t ImageInfo::DataAlignment() const {
	if (has_cached_layout && cached_layout_data_size == data.size &&
	    cached_layout_pitch == pitch && cached_layout_levels == resources.levels &&
	    cached_layout_tile_mode == tile_mode &&
	    (!IsTiled() || cached_layout_addr_in_4k == static_cast<uint16_t>(data.address & 0xfffu))) {
		return cached_data_alignment;
	}
	return ComputeDataAlignment(*this);
}

ImageSubresource ImageInfo::SubresourceOf(const ImageInfo& container) const noexcept {
	const bool block_texel =
	    !IsBlock() && container.IsBlock() && samples == 1 && container.samples == 1 &&
	    bytes_per_block == container.bytes_per_block &&
	    GetColorTransform() == ColorTransform::None &&
	    container.GetColorTransform() == ColorTransform::None &&
	    container.tiling.texel_width != 0 && container.tiling.texel_height != 0 &&
	    ImageViewOps::FormatsCompatible(container.pixel_format, pixel_format);
	if ((!IsCompatible(container) && !block_texel) || tile_mode != container.tile_mode ||
	    type != container.type || IsVolume() || resources.levels != 1 || resources.layers == 0 ||
	    container.resources.layers == 0 ||
	    container.resources.levels > container.mip_layout.size() || !data.Valid() ||
	    !container.data.Valid() || data.address < container.data.address ||
	    data.End() > container.data.End() ||
	    container.data.size % container.resources.layers != 0 ||
	    data.size % resources.layers != 0 || HasStencil() != container.HasStencil() ||
	    (HasStencil() && (stencil.address < container.stencil.address ||
	                      stencil.End() > container.stencil.End()))) {
		return {};
	}

	// PS5 block slices contain the entire reversed mip chain. A rebased tail
	// descriptor covers its addressed span within the shared tail block.
	const auto slice_stride  = container.data.size / container.resources.layers;
	const auto child_stride  = data.size / resources.layers;
	const auto address_delta = data.address - container.data.address;
	const auto layer         = address_delta / slice_stride;
	if ((resources.layers > 1 && child_stride != slice_stride) || layer > INT32_MAX) {
		return {};
	}
	const auto compact_size = CompactMipSize(*this);
	const bool compact =
	    compact_size != 0 && child_stride == compact_size && mip_layout[0].size == compact_size;
	// Tail levels share an offset, so the extent identifies the level.
	for (uint32_t level = 0; level < container.resources.levels; ++level) {
		const auto& layout = container.mip_layout[level];
		const auto  mip_w  = std::max(container.extent.width >> level, 1u);
		const auto  mip_h  = std::max(container.extent.height >> level, 1u);
		const auto  expected_w =
		    block_texel ? (mip_w + container.tiling.texel_width - 1u) / container.tiling.texel_width
		                : mip_w;
		const auto expected_h =
		    block_texel
		        ? (mip_h + container.tiling.texel_height - 1u) / container.tiling.texel_height
		        : mip_h;
		if (extent.width != expected_w || extent.height != expected_h ||
		    mip_layout[0].pitch != layout.pitch || mip_layout[0].height != layout.height ||
		    layout.size == 0 || layout.size % container.resources.layers != 0) {
			continue;
		}
		if (block_texel && level >= container.first_tail_level && !compact) {
			continue;
		}
		auto mip_offset = layout.offset;
		if (compact) {
			const auto range = TiledMipRange(container, level);
			if (range.size != compact_size) {
				continue;
			}
			mip_offset = range.address;
		} else if (mip_layout[0].tail_x != layout.tail_x || mip_layout[0].tail_y != layout.tail_y ||
		           child_stride != layout.size / container.resources.layers) {
			continue;
		}
		if (mip_offset != address_delta % slice_stride ||
		    child_stride > slice_stride - mip_offset) {
			continue;
		}
		return {static_cast<int32_t>(level), static_cast<int32_t>(layer)};
	}
	return {};
}

uint64_t ImageInfo::LinearSize(uint32_t levels) const {
	levels = levels == 0 ? resources.levels : levels;
	EXIT_IF(levels == 0 || levels > resources.levels || levels > mip_layout.size());
	const auto linear = LinearLayout();
	if (linear.slice_stride == 0) {
		const auto& mip = linear.mips[levels - 1u];
		return Add(mip.offset, Multiply(mip.size, MipExtent(levels - 1u).depth));
	}
	uint64_t size = 0;
	for (uint32_t level = 0; level < levels; ++level) {
		const auto& mip    = linear.mips[level];
		const auto  slices = MipExtent(level).depth;
		const auto  last   = Add(mip.offset, Multiply(slices - 1u, linear.slice_stride));
		size               = std::max(size, Add(last, mip.size));
	}
	return size;
}

std::vector<vk::BufferImageCopy> ImageInfo::BufferCopies(uint64_t buffer_offset,
                                                         uint32_t levels) const {
	levels = levels == 0 ? resources.levels : levels;
	EXIT_IF(levels > resources.levels || levels > mip_layout.size() || tiling.texel_width == 0 ||
	        tiling.texel_height == 0);
	const auto                       aspect = DataAspect(pixel_format);
	const auto                       linear = LinearLayout();
	std::vector<vk::BufferImageCopy> copies;
	std::array<uint32_t, 16>         image_heights {};
	uint64_t                         count = 0;
	for (uint32_t level = 0; level < levels; ++level) {
		const auto& mip    = linear.mips[level];
		const auto  active = MipExtent(level);
		if (linear.slice_stride == 0) {
			image_heights[level] = Common::AlignUp(active.height, tiling.texel_height);
		} else {
			const auto row_bytes = Multiply(mip.pitch, tiling.block.bytes_per_element);
			EXIT_IF(row_bytes == 0);
			const auto rows = linear.slice_stride / row_bytes;
			if (linear.slice_stride % row_bytes == 0 &&
			    rows >=
			        (uint64_t {active.height} + tiling.texel_height - 1u) / tiling.texel_height &&
			    rows <= UINT32_MAX / tiling.texel_height) {
				image_heights[level] = static_cast<uint32_t>(rows) * tiling.texel_height;
			}
		}
		count += image_heights[level] != 0 ? 1u : active.depth;
	}
	copies.reserve(static_cast<size_t>(count));
	for (uint32_t level = 0; level < levels; ++level) {
		const auto&         mip    = linear.mips[level];
		const auto          active = MipExtent(level);
		vk::BufferImageCopy copy {};
		copy.bufferOffset      = Add(buffer_offset, mip.offset);
		copy.bufferRowLength   = mip.pitch * tiling.texel_width;
		copy.bufferImageHeight = image_heights[level];
		copy.imageSubresource  = {aspect, level, 0, 1};
		copy.imageExtent       = {active.width, active.height, 1};
		if (image_heights[level] == 0) {
			copy.bufferImageHeight = IsTiled() ? Common::AlignUp(active.height, tiling.texel_height)
			                                   : mip_layout[level].height * tiling.texel_height;
			for (uint32_t slice = 0; slice < active.depth; ++slice) {
				copy.bufferOffset =
				    Add(Add(buffer_offset, mip.offset), Multiply(slice, linear.slice_stride));
				copy.imageSubresource.baseArrayLayer = IsVolume() ? 0u : slice;
				copy.imageOffset.z                   = IsVolume() ? static_cast<int32_t>(slice) : 0;
				copies.push_back(copy);
			}
		} else {
			copy.imageSubresource.layerCount = IsVolume() ? 1u : active.depth;
			copy.imageExtent.depth           = IsVolume() ? active.depth : 1u;
			copies.push_back(copy);
		}
	}
	return copies;
}

} // namespace Libs::Graphics
