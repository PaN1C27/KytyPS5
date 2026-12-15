#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_AFTERMATH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_AFTERMATH_H_

#include <cstdint>

namespace Libs::Graphics::Aftermath {

// Opt-in dynamic NVIDIA Nsight Aftermath initialization (controlled by KYTY_AFTERMATH=<dir>).
// Must be called before vkCreateDevice when enabled. Zero DLL load / overhead when unset.
void InitializeBeforeDeviceCreate(uint32_t vendor_id);

// Waits briefly (up to 3s) for an in-progress Aftermath crash dump to finish writing on TDR.
void WaitForCrashDump();

} // namespace Libs::Graphics::Aftermath

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_AFTERMATH_H_
