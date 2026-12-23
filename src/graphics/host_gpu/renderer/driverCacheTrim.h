#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRIVERCACHETRIM_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRIVERCACHETRIM_H_

#include "common/common.h"

#include <cstdint>
#include <thread>

namespace Libs::Graphics {

// Background worker that trims cold pages from NVIDIA's mapped shader-cache files
// (\nvidia\glcache\ and \nvidia\nv_cache\) out of the process working set into Windows'
// standby list so long sessions do not pin gigabytes of cold driver cache in RAM.
class DriverCacheTrimmer {
public:
	DriverCacheTrimmer() = default;
	~DriverCacheTrimmer();
	KYTY_CLASS_NO_COPY(DriverCacheTrimmer);

	void Start(uint32_t vendor_id);
	void Stop();

	static void   NotifyPipelineCompiled() noexcept;
	static void   NotifyPressureOrLongWait() noexcept;
	static size_t TrimNowForWarmup() noexcept;

	// RAII guard pausing background cache-view trimming while driver pipeline probes run.
	class ScopedProbeGuard {
	public:
		ScopedProbeGuard() noexcept;
		~ScopedProbeGuard() noexcept;
		KYTY_CLASS_NO_COPY(ScopedProbeGuard);
	};

private:
	std::jthread m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRIVERCACHETRIM_H_
