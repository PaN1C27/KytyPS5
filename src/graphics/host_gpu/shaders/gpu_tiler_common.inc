#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 256) in;

layout(set = 0, binding = 0, std430) readonly buffer Input { uint data[]; } input_buffer;
layout(set = 0, binding = 1, std430) buffer Output { uint data[]; } output_buffer;
layout(set = 0, binding = 0, std430) readonly buffer Input64 { uvec2 data[]; } input_buffer64;
layout(set = 0, binding = 1, std430) buffer Output64 { uvec2 data[]; } output_buffer64;
layout(set = 0, binding = 0, std430) readonly buffer Input128 { uvec4 data[]; } input_buffer128;
layout(set = 0, binding = 1, std430) buffer Output128 { uvec4 data[]; } output_buffer128;
layout(set = 0, binding = 0, std430) readonly buffer Input8 { uint8_t data[]; } input_buffer8;
layout(set = 0, binding = 1, std430) buffer Output8 { uint8_t data[]; } output_buffer8;
layout(set = 0, binding = 0, std430) readonly buffer Input16 { uint16_t data[]; } input_buffer16;
layout(set = 0, binding = 1, std430) buffer Output16 { uint16_t data[]; } output_buffer16;

struct Mip {
	uint src_base;
	uint dst_base;
	uint width;
	uint height;
	uint pitch_bytes;
	uint slice_bytes;
	uint tiled_slice_bytes;
	uint blocks_per_row;
	uint tail_x;
	uint tail_y;
	uint num_texels;
	uint width_mul;
	uint width_shift;
	uint height_mul;
	uint height_shift;
	uint reserved;
};

layout(set = 0, binding = 2, std140) uniform TilingInfo {
	uint num_texels;
	uint color_transform;
	Mip mips[16];
} info;

#include "gpu_tiler_color.inc"

uint fast_div_u32(uint n, uint mul, uint shift) {
	if (mul == 0u) {
		return n >> shift;
	}
	uint hi, lo;
	umulExtended(n, mul, hi, lo);
	uint t = ((n - hi) >> 1u) + hi;
	return t >> (shift - 1u);
}

void copy_element(uint src, uint dst) {
	if ((ELEMENT_BYTES == 4u || ELEMENT_BYTES == 8u) && info.color_transform != 0u) {
		uvec2 value = uvec2(input_buffer.data[src >> 2], 0u);
		if (ELEMENT_BYTES == 8u) value.y = input_buffer.data[(src >> 2) + 1u];
		value = transform_color(value, info.color_transform, TILE == 0u);
		output_buffer.data[dst >> 2] = value.x;
		if (ELEMENT_BYTES == 8u) output_buffer.data[(dst >> 2) + 1u] = value.y;
	} else if (ELEMENT_BYTES == 16u && (((src | dst) & 15u) == 0u)) {
		output_buffer128.data[dst >> 4] = input_buffer128.data[src >> 4];
	} else if (ELEMENT_BYTES == 8u && (((src | dst) & 7u) == 0u)) {
		output_buffer64.data[dst >> 3] = input_buffer64.data[src >> 3];
	} else if (ELEMENT_BYTES >= 4u) {
		for (uint i = 0; i < ELEMENT_BYTES; i += 4) {
			output_buffer.data[(dst + i) >> 2] = input_buffer.data[(src + i) >> 2];
		}
	} else if (ELEMENT_BYTES == 2u) {
		output_buffer16.data[dst >> 1] = input_buffer16.data[src >> 1];
	} else {
		output_buffer8.data[dst] = input_buffer8.data[src];
	}
}

void main() {
	uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
	// Reject padding groups before multiplying: the active range may approach 4 GiB.
	if (group > (info.num_texels - 1u) / 256u) {
		return;
	}
	uint texel = group * 256u + gl_LocalInvocationID.x;
	if (texel >= info.num_texels) {
		return;
	}
	uint mip = 0u;
	uint mip_texels = info.mips[mip].num_texels;
	while (texel >= mip_texels) {
		texel -= mip_texels;
		mip_texels = info.mips[++mip].num_texels;
	}
	Mip params = info.mips[mip];
	uint row = fast_div_u32(texel, params.width_mul, params.width_shift);
	uint z = fast_div_u32(row, params.height_mul, params.height_shift);
	uvec3 p = uvec3(texel - row * params.width, row - z * params.height, z);

	uvec3 extent = block_extent();
	uvec3 block = p >> findLSB(extent);
	uvec3 swizzle = p + uvec3(params.tail_x, params.tail_y, 0u);

	uint block_index = block.y * params.blocks_per_row + block.x;
	uint tiled = block.z * params.tiled_slice_bytes + block_index * BLOCK_BYTES +
	             block_offset(swizzle);
	uint linear = p.z * params.slice_bytes + p.y * params.pitch_bytes +
	              p.x * ELEMENT_BYTES;
	if (TILE == 0) {
		copy_element(params.src_base + tiled, params.dst_base + linear);
	} else {
		copy_element(params.src_base + linear, params.dst_base + tiled);
	}
}
