#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_LOWLATENCY_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_LOWLATENCY_H_

#include "common/emulatorConfig.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>

namespace Libs::Graphics {

struct GraphicContext;

namespace LowLatency {

// Pure, unit-testable frame ID and marker state machine for VK_NV_low_latency2.
// Generates strictly monotonic non-zero present IDs across simulation, GPU render-submit,
// and presentation stages without requiring a live Vulkan swapchain.
class FrameTracker {
public:
	static constexpr size_t MAX_SIM_QUEUE     = 4;
	static constexpr size_t MAX_PRESENT_QUEUE = 8;

	struct SimStartPlan {
		uint64_t ended_sim_id   = 0;
		uint64_t started_sim_id = 0;
	};

	struct SubmitPlan {
		uint64_t present_id        = 0;
		bool     emit_render_start = false;
	};

	struct FlipCompletePlan {
		uint64_t present_id      = 0;
		bool     emit_render_end = false;
	};

	struct PresentPlan {
		uint64_t present_id      = 0;
		bool     emit_render_end = false;
	};

	[[nodiscard]] SimStartPlan     BeginSimulation() noexcept;
	[[nodiscard]] uint64_t         MarkInputSample() const noexcept;
	[[nodiscard]] uint64_t         OnFlipReserved() noexcept;
	[[nodiscard]] SubmitPlan       OnQueueSubmit(bool is_present_scheduler) noexcept;
	[[nodiscard]] FlipCompletePlan OnFlipCompleted() noexcept;
	[[nodiscard]] PresentPlan      OnPresentStart() noexcept;

	// Clears in-flight queues on swapchain recreation while keeping present IDs monotonic.
	void ResetInFlight() noexcept;

	[[nodiscard]] size_t PendingSimCount() const noexcept { return m_sim_to_submit.size(); }
	[[nodiscard]] size_t PendingPresentCount() const noexcept {
		return m_submit_to_present.size();
	}
	[[nodiscard]] uint64_t ActiveSimId() const noexcept { return m_active_sim_id; }
	[[nodiscard]] uint64_t ActiveSubmitId() const noexcept { return m_active_submit_id; }
	[[nodiscard]] uint64_t LastPresentedId() const noexcept { return m_last_presented_id; }

private:
	uint64_t AllocateId() noexcept { return m_next_id++; }

	uint64_t             m_next_id               = 1;
	uint64_t             m_last_presented_id     = 0;
	uint64_t             m_active_sim_id         = 0;
	uint64_t             m_active_submit_id      = 0;
	bool                 m_render_submit_started = false;
	std::deque<uint64_t> m_sim_to_submit;
	std::deque<uint64_t> m_submit_to_present;
};

enum class CpuSleepPolicy : uint8_t { Auto, Always, Never };

// Vulkan-header-free subset of VkLatencyTimingsFrameReportNV used for GPU-busy calculation.
struct TimingReport {
	uint64_t present_id   = 0;
	uint64_t gpu_start_us = 0;
	uint64_t gpu_end_us   = 0;
};

// Computes GPU busy percentage (0..100) from up to the last 4 consecutive completed frame reports
// with present_id > min_present_id. Returns std::nullopt when no valid consecutive pair exists.
[[nodiscard]] std::optional<uint64_t> ComputeGpuBusyPercent(std::span<const TimingReport> reports,
                                                            uint64_t min_present_id) noexcept;

// Pure, unit-testable CPU-bound hysteresis detector (VODKA reflex.rs v0.9.0 retuned hysteresis).
// Pauses Reflex sleep and driver low-latency mode during sustained CPU-bound stretches while
// keeping latency markers active so GPU-bound transitions resume cleanly after a confirmed streak.
class CpuBoundDetector {
public:
	static constexpr size_t   WINDOW                = 16;
	static constexpr size_t   TIMINGS_POLL_INTERVAL = 4;
	static constexpr uint32_t CALM_FRAMES           = 16;
	static constexpr uint32_t DECAY_STRETCH         = 64;
	static constexpr uint32_t SHORT_STRETCH         = 240;
	static constexpr uint32_t CALM_MOST             = 128;
	static constexpr uint32_t EXIT_BUSY_STREAK      = 4;
	static constexpr uint64_t BUSY_ENTER_PERCENT    = 88;
	static constexpr uint64_t BUSY_EXIT_PERCENT     = 96;
	static constexpr uint64_t PRESENT_ENTER_US      = 2000;
	static constexpr uint64_t PRESENT_EXIT_US       = 5000;

	struct FrameSample {
		uint64_t                present_us = 0;
		std::optional<uint64_t> gpu_busy_percent;
		bool                    held_for_pacing          = false;
		bool                    held_for_adaptive_pacing = false;
	};

	enum class Transition : uint8_t { None, EnteredCpuBound, ExitedCpuBound };

	[[nodiscard]] Transition ObserveFrame(const FrameSample& sample) noexcept;
	void                     Reset() noexcept;

	[[nodiscard]] bool     IsCpuBound() const noexcept { return m_cpu_bound; }
	[[nodiscard]] uint32_t NeededCalmFrames() const noexcept { return m_need; }

private:
	std::array<uint64_t, WINDOW> m_presents {};
	size_t                       m_at             = 0;
	size_t                       m_present_count  = 0;
	uint32_t                     m_calm           = 0;
	uint32_t                     m_need           = CALM_FRAMES;
	uint32_t                     m_stretch_frames = 0;
	uint32_t                     m_exit_streak    = 0;
	bool                         m_cpu_bound      = false;
};

// Installs swapchain/present Vulkan dispatcher hooks when VK_NV_low_latency2 is enabled.
// Must be called immediately after VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.device)
// and before swapchain creation.
void Init(GraphicContext& graphics, Config::LowLatencyMode mode);

// Restores Vulkan dispatcher hooks and releases internal resources before vkDestroyDevice.
void Shutdown(GraphicContext& graphics);

// Returns true when VK_NV_low_latency2 has an active swapchain with sleep mode configured.
[[nodiscard]] bool IsActive() noexcept;

// Latest observed GPU busy percentage (0..100) from vkGetLatencyTimingsNV, if available.
[[nodiscard]] std::optional<uint64_t> GetGpuBusyPercent() noexcept;

// Returns true when VK_NV_low_latency2 sleep is currently paused due to CPU-bound detection or policy.
[[nodiscard]] bool IsCpuBoundPaused() noexcept;

// Associates a vkQueueSubmit with the active frame's present ID and emits RENDERSUBMIT_START
// on the first main-scheduler submission of a frame. Returns 0 when inactive.
[[nodiscard]] uint64_t OnQueueSubmit(const GraphicContext& graphics, bool is_present_scheduler);

// Guest simulation pacing hooks (wired to libSceVideoOut latency control syscalls).
void SleepAndBeginSimulation();
void MarkInputSample();

// VideoOut main-bus flip boundary hooks (bus == 0 is VIDEO_OUT_BUS_TYPE_MAIN).
void OnFlipReserved(int bus);
void OnFlipCompleted(int bus);

// Frame-pacing coordination hooks: tells CpuBoundDetector when a flip was held by an explicit
// FPS cap (which keeps Reflex sleep active) vs adaptive smooth pacing (which does not force
// Reflex sleep back on while CPU-bound), and updates VkLatencySleepModeInfoNV::minimumIntervalUs.
void NotifyPacingHeld(bool held) noexcept;
void NotifyAdaptivePacingHeld(bool held) noexcept;
void SetMinimumFrameIntervalUs(uint32_t min_interval_us) noexcept;

} // namespace LowLatency

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_HOST_GPU_RENDERER_LOWLATENCY_H_ */
