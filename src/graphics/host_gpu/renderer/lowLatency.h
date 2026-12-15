#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_LOWLATENCY_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_LOWLATENCY_H_

#include "common/emulatorConfig.h"

#include <cstddef>
#include <cstdint>
#include <deque>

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

// Installs swapchain/present Vulkan dispatcher hooks when VK_NV_low_latency2 is enabled.
// Must be called immediately after VULKAN_HPP_DEFAULT_DISPATCHER.init(graphics.device)
// and before swapchain creation.
void Init(GraphicContext& graphics, Config::LowLatencyMode mode);

// Restores Vulkan dispatcher hooks and releases internal resources before vkDestroyDevice.
void Shutdown(GraphicContext& graphics);

// Returns true when VK_NV_low_latency2 has an active swapchain with sleep mode configured.
[[nodiscard]] bool IsActive() noexcept;

// Associates a vkQueueSubmit with the active frame's present ID and emits RENDERSUBMIT_START
// on the first main-scheduler submission of a frame. Returns 0 when inactive.
[[nodiscard]] uint64_t OnQueueSubmit(const GraphicContext& graphics, bool is_present_scheduler);

// Guest simulation pacing hooks (wired to libSceVideoOut latency control syscalls).
void SleepAndBeginSimulation();
void MarkInputSample();

// VideoOut main-bus flip boundary hooks (bus == 0 is VIDEO_OUT_BUS_TYPE_MAIN).
void OnFlipReserved(int bus);
void OnFlipCompleted(int bus);

} // namespace LowLatency

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_HOST_GPU_RENDERER_LOWLATENCY_H_ */
