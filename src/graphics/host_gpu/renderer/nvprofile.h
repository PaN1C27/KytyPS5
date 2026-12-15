#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_NVPROFILE_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_NVPROFILE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace Libs::Graphics::NvProfile {

// NVIDIA DRS setting ID and bit flag that enables the larger shader heap on NVIDIA Windows
// drivers, preventing descriptor/shader heap pressure in large Vulkan titles.
inline constexpr uint32_t SHADER_HEAP_SETTING_ID = 0x001ABC0Fu;
inline constexpr uint32_t SHADER_HEAP_ENABLE_BIT = 0x40000000u;
inline constexpr size_t   UNICODE_STRING_MAX     = 2048;

struct ShaderHeapPlan {
	bool     should_write  = false;
	uint32_t desired_value = 0;
};

// Computes whether the shader-heap DRS DWORD needs to be written and what value it should hold.
[[nodiscard]] ShaderHeapPlan PlanShaderHeapSetting(bool     existing_valid,
                                                   uint32_t existing_value) noexcept;

// Encodes an ASCII/UTF-8 string into a null-terminated UTF-16LE NvAPI_UnicodeString buffer.
[[nodiscard]] std::array<uint16_t, UNICODE_STRING_MAX>
EncodeUnicodeString(std::string_view text) noexcept;

// Ensures the NVIDIA DRS profile for this executable has the shader-heap bit enabled.
// Must be called before vkCreateInstance. Safe no-op on non-Windows, Wine, or non-NVIDIA systems.
void EnsureShaderHeapProfile();

} // namespace Libs::Graphics::NvProfile

#endif /* KYTY_GRAPHICS_HOST_GPU_RENDERER_NVPROFILE_H_ */
