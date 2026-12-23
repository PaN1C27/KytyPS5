#include "graphics/host_gpu/renderer/lowLatency.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace Libs::Graphics::LowLatency {

namespace {

constexpr int      VIDEO_OUT_MAIN_BUS        = 0;
constexpr uint64_t LATENCY_SLEEP_TIMEOUT_NS  = 100'000'000ULL;
constexpr uint64_t MAX_VALID_FRAME_GAP_US    = 500'000ULL;
constexpr size_t   MAX_LATENCY_REPORTS       = 64;

CpuSleepPolicy ParseCpuSleepPolicy() noexcept {
	const char* env = std::getenv("KYTY_LOW_LATENCY_CPU_SLEEP");
	if (env == nullptr || env[0] == '\0') {
		return CpuSleepPolicy::Auto;
	}
	std::string lower(env);
	for (char& ch: lower) {
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	}
	if (lower == "always" || lower == "1" || lower == "on") {
		return CpuSleepPolicy::Always;
	}
	if (lower == "never" || lower == "0" || lower == "off") {
		return CpuSleepPolicy::Never;
	}
	return CpuSleepPolicy::Auto;
}

struct RuntimeState {
	// Serializes all Vulkan calls that externally synchronize VkSwapchainKHR:
	// vkSetLatencyMarkerNV, vkSetLatencySleepModeNV, vkLatencySleepNV, vkGetLatencyTimingsNV,
	// vkQueuePresentKHR, vkAcquireNextImageKHR, and vkDestroySwapchainKHR.
	// Lock order: (caller queue_mutex) -> swapchain_mutex -> tracker_mutex.
	std::mutex swapchain_mutex;
	std::mutex tracker_mutex;

	VkDevice               device                   = VK_NULL_HANDLE;
	VkSwapchainKHR         swapchain                = VK_NULL_HANDLE;
	VkSemaphore            sleep_semaphore          = VK_NULL_HANDLE;
	Config::LowLatencyMode mode                     = Config::LowLatencyMode::Off;
	CpuSleepPolicy         cpu_sleep_policy         = CpuSleepPolicy::Auto;
	std::atomic<bool>      initialized              {false};
	std::atomic<bool>      shutting_down            {false};
	std::atomic<bool>      sleep_paused             {false};
	std::atomic<bool>      pacing_held              {false};
	std::atomic<bool>      adaptive_pacing_held     {false};
	std::atomic<uint32_t>  min_interval_us          {0};
	std::atomic<int32_t>   last_gpu_busy_percent    {-1};
	std::atomic<uint64_t>  sleep_value              {0};
	std::atomic<uint32_t>  active_sleep_waits       {0};
	uint32_t               present_poll_counter     = 0;
	uint64_t               swapchain_min_present_id = 0;

	PFN_vkCreateSwapchainKHR    orig_create_swapchain  = nullptr;
	PFN_vkDestroySwapchainKHR   orig_destroy_swapchain = nullptr;
	PFN_vkAcquireNextImageKHR   orig_acquire_next      = nullptr;
	PFN_vkQueuePresentKHR       orig_queue_present     = nullptr;

	PFN_vkSetLatencySleepModeNV fn_set_sleep_mode      = nullptr;
	PFN_vkLatencySleepNV        fn_latency_sleep       = nullptr;
	PFN_vkSetLatencyMarkerNV    fn_set_marker          = nullptr;
	PFN_vkGetLatencyTimingsNV   fn_get_timings         = nullptr;

	FrameTracker     tracker;
	CpuBoundDetector cpu_bound;
};

RuntimeState g_state;

// Caller MUST hold g_state.swapchain_mutex.
void EmitMarkerLocked(VkDevice device, VkSwapchainKHR swapchain, uint64_t present_id,
                      VkLatencyMarkerNV marker) noexcept {
	if (present_id == 0 || swapchain == VK_NULL_HANDLE || g_state.fn_set_marker == nullptr) {
		return;
	}
	VkSetLatencyMarkerInfoNV info {};
	info.sType     = VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV;
	info.pNext     = nullptr;
	info.presentID = present_id;
	info.marker    = marker;
	g_state.fn_set_marker(device, swapchain, &info);
}

bool HasStructureType(const void* p_next, VkStructureType target_type) noexcept {
	const auto* cur = static_cast<const VkBaseInStructure*>(p_next);
	while (cur != nullptr) {
		if (cur->sType == target_type) {
			return true;
		}
		cur = cur->pNext;
	}
	return false;
}

VKAPI_ATTR VkResult VKAPI_CALL HookCreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkSwapchainKHR* pSwapchain) {
	const auto orig = g_state.orig_create_swapchain;
	if (orig == nullptr) {
		return VK_ERROR_INITIALIZATION_FAILED;
	}
	if (!g_state.initialized.load(std::memory_order_acquire) || device != g_state.device ||
	    pCreateInfo == nullptr || pSwapchain == nullptr) {
		return orig(device, pCreateInfo, pAllocator, pSwapchain);
	}

	VkSwapchainCreateInfoKHR       create_copy = *pCreateInfo;
	VkSwapchainLatencyCreateInfoNV latency_info {};
	if (!HasStructureType(create_copy.pNext,
	                      VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV)) {
		latency_info.sType             = VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV;
		latency_info.pNext             = create_copy.pNext;
		latency_info.latencyModeEnable = VK_TRUE;
		create_copy.pNext              = &latency_info;
	}

	std::lock_guard lock(g_state.swapchain_mutex);
	const VkResult  result = orig(device, &create_copy, pAllocator, pSwapchain);
	if (result != VK_SUCCESS || *pSwapchain == VK_NULL_HANDLE) {
		return result;
	}

	const bool start_paused = (g_state.cpu_sleep_policy == CpuSleepPolicy::Never);
	VkLatencySleepModeInfoNV sleep_mode {};
	sleep_mode.sType             = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV;
	sleep_mode.pNext             = nullptr;
	sleep_mode.lowLatencyMode    = start_paused ? VK_FALSE : VK_TRUE;
	sleep_mode.lowLatencyBoost   =
	    (!start_paused && g_state.mode == Config::LowLatencyMode::Boost) ? VK_TRUE : VK_FALSE;
	sleep_mode.minimumIntervalUs = g_state.min_interval_us.load(std::memory_order_acquire);

	const VkResult mode_result = g_state.fn_set_sleep_mode(device, *pSwapchain, &sleep_mode);
	if (mode_result == VK_SUCCESS) {
		g_state.swapchain = *pSwapchain;
		g_state.sleep_paused.store(start_paused, std::memory_order_release);
		g_state.last_gpu_busy_percent.store(-1, std::memory_order_release);
		{
			std::lock_guard tracker_lock(g_state.tracker_mutex);
			g_state.tracker.ResetInFlight();
			g_state.cpu_bound.Reset();
			g_state.present_poll_counter     = 0;
			g_state.swapchain_min_present_id = g_state.tracker.LastPresentedId();
		}
		LOGF("LowLatency: swapchain latency sleep mode active (boost=%s, cpu_sleep=%s)\n",
		     sleep_mode.lowLatencyBoost == VK_TRUE ? "true" : "false",
		     g_state.cpu_sleep_policy == CpuSleepPolicy::Auto
		         ? "auto"
		         : (g_state.cpu_sleep_policy == CpuSleepPolicy::Always ? "always" : "never"));
	} else {
		g_state.swapchain = VK_NULL_HANDLE;
		g_state.sleep_paused.store(false, std::memory_order_release);
		g_state.last_gpu_busy_percent.store(-1, std::memory_order_release);
		LOGF("LowLatency: vkSetLatencySleepModeNV returned %d; disabling markers for swapchain\n",
		     static_cast<int>(mode_result));
	}
	return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                                                   const VkAllocationCallbacks* pAllocator) {
	if (g_state.initialized.load(std::memory_order_acquire) && device == g_state.device &&
	    swapchain != VK_NULL_HANDLE) {
		std::lock_guard lock(g_state.swapchain_mutex);
		if (g_state.swapchain == swapchain) {
			g_state.swapchain = VK_NULL_HANDLE;
		}
		if (g_state.orig_destroy_swapchain != nullptr) {
			g_state.orig_destroy_swapchain(device, swapchain, pAllocator);
		}
		return;
	}
	if (g_state.orig_destroy_swapchain != nullptr) {
		g_state.orig_destroy_swapchain(device, swapchain, pAllocator);
	}
}

VKAPI_ATTR VkResult VKAPI_CALL HookAcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain,
                                                       uint64_t timeout, VkSemaphore semaphore,
                                                       VkFence fence, uint32_t* pImageIndex) {
	const auto orig = g_state.orig_acquire_next;
	if (orig == nullptr) {
		return VK_ERROR_INITIALIZATION_FAILED;
	}
	if (!g_state.initialized.load(std::memory_order_acquire) || device != g_state.device ||
	    swapchain == VK_NULL_HANDLE) {
		return orig(device, swapchain, timeout, semaphore, fence, pImageIndex);
	}

	constexpr uint64_t kAcquireSliceNs = 1'000'000ULL;
	uint64_t           remaining       = timeout;
	for (;;) {
		const uint64_t slice =
		    (timeout == UINT64_MAX) ? kAcquireSliceNs : std::min(remaining, kAcquireSliceNs);
		VkResult result = VK_SUCCESS;
		{
			std::lock_guard lock(g_state.swapchain_mutex);
			result = orig(device, swapchain, slice, semaphore, fence, pImageIndex);
		}
		if (result != VK_TIMEOUT) {
			return result;
		}
		if (timeout != UINT64_MAX) {
			if (remaining <= slice) {
				return VK_TIMEOUT;
			}
			remaining -= slice;
		}
		if (g_state.shutting_down.load(std::memory_order_acquire)) {
			return VK_TIMEOUT;
		}
	}
}

VKAPI_ATTR VkResult VKAPI_CALL HookQueuePresentKHR(VkQueue queue,
                                                   const VkPresentInfoKHR* pPresentInfo) {
	const auto orig = g_state.orig_queue_present;
	if (orig == nullptr) {
		return VK_ERROR_INITIALIZATION_FAILED;
	}
	if (!g_state.initialized.load(std::memory_order_acquire) || pPresentInfo == nullptr ||
	    pPresentInfo->swapchainCount == 0 || pPresentInfo->pSwapchains == nullptr) {
		return orig(queue, pPresentInfo);
	}

	const VkSwapchainKHR target_swapchain = pPresentInfo->pSwapchains[0];
	std::lock_guard      lock(g_state.swapchain_mutex);
	uint64_t             present_id = 0;
	if (g_state.swapchain != VK_NULL_HANDLE && g_state.swapchain == target_swapchain) {
		FrameTracker::PresentPlan plan {};
		{
			std::lock_guard tracker_lock(g_state.tracker_mutex);
			plan = g_state.tracker.OnPresentStart();
		}
		present_id = plan.present_id;
		if (plan.emit_render_end) {
			EmitMarkerLocked(g_state.device, target_swapchain, present_id,
			                 VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
		}
		EmitMarkerLocked(g_state.device, target_swapchain, present_id,
		                 VK_LATENCY_MARKER_PRESENT_START_NV);
	}

	VkPresentInfoKHR present_copy = *pPresentInfo;
	VkPresentIdKHR   present_id_info {};
	if (present_id != 0 && present_copy.swapchainCount == 1 &&
	    !HasStructureType(present_copy.pNext, VK_STRUCTURE_TYPE_PRESENT_ID_KHR)) {
		present_id_info.sType          = VK_STRUCTURE_TYPE_PRESENT_ID_KHR;
		present_id_info.pNext          = present_copy.pNext;
		present_id_info.swapchainCount = 1;
		present_id_info.pPresentIds    = &present_id;
		present_copy.pNext             = &present_id_info;
	}

	const auto     present_begin = std::chrono::steady_clock::now();
	const VkResult result        = orig(queue, &present_copy);
	const uint64_t present_us    = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - present_begin)
            .count());

	if (present_id != 0 && g_state.swapchain != VK_NULL_HANDLE &&
	    g_state.swapchain == target_swapchain) {
		EmitMarkerLocked(g_state.device, target_swapchain, present_id,
		                 VK_LATENCY_MARKER_PRESENT_END_NV);

		bool     poll_now = false;
		uint64_t min_id   = 0;
		{
			std::lock_guard tracker_lock(g_state.tracker_mutex);
			++g_state.present_poll_counter;
			if (g_state.fn_get_timings != nullptr &&
			    (g_state.present_poll_counter % CpuBoundDetector::TIMINGS_POLL_INTERVAL) == 0) {
				poll_now = true;
				min_id   = g_state.swapchain_min_present_id;
			}
		}

		if (poll_now) {
			std::array<VkLatencyTimingsFrameReportNV, MAX_LATENCY_REPORTS> vk_reports {};
			for (auto& report: vk_reports) {
				report.sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV;
				report.pNext = nullptr;
			}
			VkGetLatencyMarkerInfoNV marker_info {};
			marker_info.sType       = VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV;
			marker_info.pNext       = nullptr;
			marker_info.timingCount = static_cast<uint32_t>(vk_reports.size());
			marker_info.pTimings    = vk_reports.data();
			g_state.fn_get_timings(g_state.device, target_swapchain, &marker_info);

			const size_t count =
			    std::min<size_t>(marker_info.timingCount, vk_reports.size());
			std::array<TimingReport, MAX_LATENCY_REPORTS> reports {};
			for (size_t i = 0; i < count; ++i) {
				reports[i] = {
				    .present_id   = vk_reports[i].presentID,
				    .gpu_start_us = vk_reports[i].gpuRenderStartTimeUs,
				    .gpu_end_us   = vk_reports[i].gpuRenderEndTimeUs,
				};
			}
			const auto busy =
			    ComputeGpuBusyPercent(std::span<const TimingReport>(reports.data(), count), min_id);
			g_state.last_gpu_busy_percent.store(busy ? static_cast<int32_t>(*busy) : -1,
			                                    std::memory_order_release);
		}

		const int32_t raw_busy =
		    g_state.last_gpu_busy_percent.load(std::memory_order_acquire);
		const std::optional<uint64_t> busy_opt =
		    raw_busy >= 0 ? std::optional<uint64_t>(static_cast<uint64_t>(raw_busy))
		                  : std::nullopt;

		const bool held_for_pacing = g_state.pacing_held.exchange(false, std::memory_order_acq_rel);
		const bool held_for_adaptive_pacing =
		    g_state.adaptive_pacing_held.exchange(false, std::memory_order_acq_rel);
		CpuBoundDetector::Transition transition = CpuBoundDetector::Transition::None;
		{
			std::lock_guard tracker_lock(g_state.tracker_mutex);
			transition = g_state.cpu_bound.ObserveFrame(
			    {.present_us               = present_us,
			     .gpu_busy_percent         = busy_opt,
			     .held_for_pacing          = held_for_pacing,
			     .held_for_adaptive_pacing = held_for_adaptive_pacing});
		}

		if (g_state.cpu_sleep_policy == CpuSleepPolicy::Auto &&
		    transition != CpuBoundDetector::Transition::None &&
		    g_state.fn_set_sleep_mode != nullptr) {
			const bool pause = (transition == CpuBoundDetector::Transition::EnteredCpuBound);
			VkLatencySleepModeInfoNV sleep_mode {};
			sleep_mode.sType          = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV;
			sleep_mode.pNext          = nullptr;
			sleep_mode.lowLatencyMode = pause ? VK_FALSE : VK_TRUE;
			sleep_mode.lowLatencyBoost =
			    (!pause && g_state.mode == Config::LowLatencyMode::Boost) ? VK_TRUE : VK_FALSE;
			sleep_mode.minimumIntervalUs = g_state.min_interval_us.load(std::memory_order_acquire);

			if (g_state.fn_set_sleep_mode(g_state.device, target_swapchain, &sleep_mode) ==
			    VK_SUCCESS) {
				g_state.sleep_paused.store(pause, std::memory_order_release);
				LOGF("LowLatency: %s Reflex sleep (gpu_busy=%d%%, present_us=%llu)\n",
				     pause ? "CPU-bound detected, pausing" : "GPU-bound detected, resuming",
				     raw_busy, static_cast<unsigned long long>(present_us));
			}
		}
	}
	return result;
}

} // namespace

FrameTracker::SimStartPlan FrameTracker::BeginSimulation() noexcept {
	SimStartPlan plan {};
	if (m_active_sim_id != 0) {
		plan.ended_sim_id = m_active_sim_id;
		if (m_sim_to_submit.size() >= MAX_SIM_QUEUE) {
			m_sim_to_submit.pop_front();
		}
		m_sim_to_submit.push_back(m_active_sim_id);
	}
	m_active_sim_id     = AllocateId();
	plan.started_sim_id = m_active_sim_id;
	return plan;
}

uint64_t FrameTracker::MarkInputSample() const noexcept {
	if (m_active_sim_id != 0) {
		return m_active_sim_id;
	}
	return m_active_submit_id;
}

uint64_t FrameTracker::OnFlipReserved() noexcept {
	if (m_active_sim_id == 0) {
		return 0;
	}
	const uint64_t finished = m_active_sim_id;
	m_active_sim_id         = 0;
	if (m_sim_to_submit.size() >= MAX_SIM_QUEUE) {
		m_sim_to_submit.pop_front();
	}
	m_sim_to_submit.push_back(finished);
	return finished;
}

FrameTracker::SubmitPlan FrameTracker::OnQueueSubmit(bool is_present_scheduler) noexcept {
	if (is_present_scheduler) {
		if (!m_submit_to_present.empty()) {
			return {.present_id = m_submit_to_present.front(), .emit_render_start = false};
		}
		return {.present_id = m_active_submit_id, .emit_render_start = false};
	}

	if (m_active_submit_id != 0) {
		return {.present_id = m_active_submit_id, .emit_render_start = false};
	}

	if (!m_sim_to_submit.empty()) {
		m_active_submit_id = m_sim_to_submit.front();
		m_sim_to_submit.pop_front();
	} else {
		m_active_submit_id = AllocateId();
	}
	m_render_submit_started = true;
	return {.present_id = m_active_submit_id, .emit_render_start = true};
}

FrameTracker::FlipCompletePlan FrameTracker::OnFlipCompleted() noexcept {
	uint64_t finished_id = m_active_submit_id;
	const bool emit_end  = m_render_submit_started && finished_id != 0;
	if (finished_id == 0) {
		if (!m_sim_to_submit.empty()) {
			finished_id = m_sim_to_submit.front();
			m_sim_to_submit.pop_front();
		} else {
			finished_id = AllocateId();
		}
	}
	if (m_submit_to_present.size() >= MAX_PRESENT_QUEUE) {
		m_submit_to_present.pop_front();
	}
	m_submit_to_present.push_back(finished_id);
	m_active_submit_id      = 0;
	m_render_submit_started = false;
	return {.present_id = finished_id, .emit_render_end = emit_end};
}

FrameTracker::PresentPlan FrameTracker::OnPresentStart() noexcept {
	uint64_t id       = 0;
	bool     emit_end = false;
	if (!m_submit_to_present.empty()) {
		id = m_submit_to_present.front();
		m_submit_to_present.pop_front();
	} else if (m_active_submit_id != 0) {
		id                      = m_active_submit_id;
		emit_end                = m_render_submit_started;
		m_active_submit_id      = 0;
		m_render_submit_started = false;
	} else {
		id = AllocateId();
	}
	if (id <= m_last_presented_id) {
		id = AllocateId();
	}
	m_last_presented_id = id;
	return {.present_id = id, .emit_render_end = emit_end};
}

void FrameTracker::ResetInFlight() noexcept {
	m_active_sim_id         = 0;
	m_active_submit_id      = 0;
	m_render_submit_started = false;
	m_sim_to_submit.clear();
	m_submit_to_present.clear();
}

std::optional<uint64_t> ComputeGpuBusyPercent(std::span<const TimingReport> reports,
                                              uint64_t min_present_id) noexcept {
	std::array<TimingReport, MAX_LATENCY_REPORTS> valid {};
	size_t                                        valid_count = 0;
	for (const auto& report: reports) {
		if (report.present_id <= min_present_id || report.gpu_end_us <= report.gpu_start_us) {
			continue;
		}
		if (valid_count < valid.size()) {
			valid[valid_count++] = report;
		}
	}
	if (valid_count < 2) {
		return std::nullopt;
	}

	uint64_t sum_active = 0;
	uint64_t sum_frame  = 0;
	size_t   pairs      = 0;
	for (size_t i = valid_count - 1; i > 0 && pairs < CpuBoundDetector::TIMINGS_POLL_INTERVAL;
	     --i) {
		const auto& cur  = valid[i];
		const auto& prev = valid[i - 1];
		if (cur.present_id <= prev.present_id || cur.gpu_end_us <= prev.gpu_end_us) {
			continue;
		}
		const uint64_t frame_us = cur.gpu_end_us - prev.gpu_end_us;
		if (frame_us == 0 || frame_us > MAX_VALID_FRAME_GAP_US) {
			continue;
		}
		const uint64_t active_us = std::min(cur.gpu_end_us - cur.gpu_start_us, frame_us);
		sum_active += active_us;
		sum_frame += frame_us;
		++pairs;
	}
	if (pairs == 0 || sum_frame == 0) {
		return std::nullopt;
	}
	return std::min<uint64_t>(100, (sum_active * 100 + sum_frame / 2) / sum_frame);
}

CpuBoundDetector::Transition CpuBoundDetector::ObserveFrame(const FrameSample& sample) noexcept {
	m_presents[m_at] = sample.present_us;
	m_at             = (m_at + 1) % WINDOW;
	if (m_present_count < WINDOW) {
		++m_present_count;
	}

	uint64_t present_sum = 0;
	for (size_t i = 0; i < m_present_count; ++i) {
		present_sum += m_presents[i];
	}
	const uint64_t mean_present_us = present_sum / m_present_count;
	const uint64_t busy_limit      = m_cpu_bound ? BUSY_EXIT_PERCENT : BUSY_ENTER_PERCENT;
	const uint64_t present_limit   = m_cpu_bound ? PRESENT_EXIT_US : PRESENT_ENTER_US;

	// Hard FPS-cap pacing holds keep Reflex sleep active. Adaptive smooth pacing does not force
	// Reflex sleep back on while CPU-bound.
	(void)sample.held_for_adaptive_pacing;
	const bool keep_for_pacing = sample.held_for_pacing;
	const bool keep_for_card   = !sample.gpu_busy_percent.has_value() ||
	                             *sample.gpu_busy_percent >= busy_limit ||
	                             mean_present_us >= present_limit;
	const bool keep_sleeping   = keep_for_pacing || keep_for_card;

	if (!m_cpu_bound) {
		if (!keep_sleeping) {
			++m_calm;
			if (m_calm >= m_need) {
				m_calm           = 0;
				m_cpu_bound      = true;
				m_stretch_frames = 0;
				m_exit_streak    = 0;
				return Transition::EnteredCpuBound;
			}
		} else {
			m_calm = 0;
		}
		return Transition::None;
	}

	if (keep_for_pacing) {
		m_cpu_bound      = false;
		m_stretch_frames = 0;
		m_calm           = 0;
		m_exit_streak    = 0;
		return Transition::ExitedCpuBound;
	}

	if (!keep_for_card) {
		m_exit_streak = 0;
		if (m_stretch_frames < UINT32_MAX) {
			++m_stretch_frames;
		}
		if (m_stretch_frames >= SHORT_STRETCH) {
			m_need = CALM_FRAMES;
		} else if ((m_stretch_frames % DECAY_STRETCH) == 0 && m_need > CALM_FRAMES) {
			m_need = std::max(CALM_FRAMES, m_need / 2u);
		}
		return Transition::None;
	}

	++m_exit_streak;
	if (m_exit_streak < EXIT_BUSY_STREAK) {
		return Transition::None;
	}

	if (m_stretch_frames < SHORT_STRETCH) {
		m_need = std::min(m_need * 2u, CALM_MOST);
	}
	m_cpu_bound      = false;
	m_stretch_frames = 0;
	m_calm           = 0;
	m_exit_streak    = 0;
	return Transition::ExitedCpuBound;
}

void CpuBoundDetector::Reset() noexcept {
	m_presents.fill(0);
	m_at             = 0;
	m_present_count  = 0;
	m_calm           = 0;
	m_need           = CALM_FRAMES;
	m_stretch_frames = 0;
	m_exit_streak    = 0;
	m_cpu_bound      = false;
}

void Init(GraphicContext& graphics, Config::LowLatencyMode mode) {
	if (mode == Config::LowLatencyMode::Off || !graphics.low_latency2_enabled ||
	    graphics.device == nullptr) {
		return;
	}
	if (g_state.initialized.load(std::memory_order_acquire)) {
		return;
	}

	const VkDevice raw_device = static_cast<VkDevice>(graphics.device);
	const auto     get_proc   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;
	if (get_proc == nullptr || VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR == nullptr ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR == nullptr ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR == nullptr ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR == nullptr) {
		LOGF("LowLatency: Vulkan swapchain dispatch entries unavailable\n");
		graphics.low_latency2_enabled = false;
		return;
	}

	const auto fn_set_sleep_mode = reinterpret_cast<PFN_vkSetLatencySleepModeNV>(
	    get_proc(raw_device, "vkSetLatencySleepModeNV"));
	const auto fn_latency_sleep =
	    reinterpret_cast<PFN_vkLatencySleepNV>(get_proc(raw_device, "vkLatencySleepNV"));
	const auto fn_set_marker = reinterpret_cast<PFN_vkSetLatencyMarkerNV>(
	    get_proc(raw_device, "vkSetLatencyMarkerNV"));
	const auto fn_get_timings = reinterpret_cast<PFN_vkGetLatencyTimingsNV>(
	    get_proc(raw_device, "vkGetLatencyTimingsNV"));
	if (fn_set_sleep_mode == nullptr || fn_latency_sleep == nullptr || fn_set_marker == nullptr) {
		LOGF("LowLatency: failed to resolve VK_NV_low_latency2 device functions\n");
		graphics.low_latency2_enabled = false;
		return;
	}

	vk::SemaphoreTypeCreateInfo timeline_info {};
	timeline_info.semaphoreType = vk::SemaphoreType::eTimeline;
	timeline_info.initialValue  = 0;
	vk::SemaphoreCreateInfo sem_info {};
	sem_info.pNext = &timeline_info;

	vk::Semaphore sleep_sem = nullptr;
	if (graphics.device.createSemaphore(&sem_info, nullptr, &sleep_sem) != vk::Result::eSuccess ||
	    sleep_sem == nullptr) {
		LOGF("LowLatency: failed to create latency sleep timeline semaphore\n");
		graphics.low_latency2_enabled = false;
		return;
	}

	std::lock_guard lock(g_state.swapchain_mutex);
	g_state.device                 = raw_device;
	g_state.swapchain              = VK_NULL_HANDLE;
	g_state.sleep_semaphore        = static_cast<VkSemaphore>(sleep_sem);
	g_state.mode                   = mode;
	g_state.cpu_sleep_policy       = ParseCpuSleepPolicy();
	g_state.sleep_paused.store(g_state.cpu_sleep_policy == CpuSleepPolicy::Never,
	                           std::memory_order_relaxed);
	g_state.last_gpu_busy_percent.store(-1, std::memory_order_relaxed);
	g_state.present_poll_counter     = 0;
	g_state.swapchain_min_present_id = 0;
	g_state.sleep_value.store(0, std::memory_order_relaxed);
	g_state.shutting_down.store(false, std::memory_order_relaxed);
	g_state.fn_set_sleep_mode      = fn_set_sleep_mode;
	g_state.fn_latency_sleep       = fn_latency_sleep;
	g_state.fn_set_marker          = fn_set_marker;
	g_state.fn_get_timings         = fn_get_timings;
	g_state.orig_create_swapchain  = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR;
	g_state.orig_destroy_swapchain = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR;
	g_state.orig_acquire_next      = VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR;
	g_state.orig_queue_present     = VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR;
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		g_state.cpu_bound.Reset();
	}

	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR  = HookCreateSwapchainKHR;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR = HookDestroySwapchainKHR;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR = HookAcquireNextImageKHR;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR     = HookQueuePresentKHR;
	g_state.initialized.store(true, std::memory_order_release);

	LOGF("Vulkan low latency 2 (Reflex): enabled (mode=%s)\n",
	     mode == Config::LowLatencyMode::Boost ? "Boost" : "On");
}

void Shutdown(GraphicContext& graphics) {
	if (!g_state.initialized.load(std::memory_order_acquire)) {
		return;
	}
	if (static_cast<VkDevice>(graphics.device) != g_state.device) {
		return;
	}

	g_state.shutting_down.store(true, std::memory_order_release);
	g_state.initialized.store(false, std::memory_order_release);

	if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR == HookCreateSwapchainKHR) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR = g_state.orig_create_swapchain;
	}
	if (VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR == HookDestroySwapchainKHR) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR = g_state.orig_destroy_swapchain;
	}
	if (VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR == HookAcquireNextImageKHR) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR = g_state.orig_acquire_next;
	}
	if (VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR == HookQueuePresentKHR) {
		VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR = g_state.orig_queue_present;
	}

	// Wake any guest thread currently blocked in vkWaitSemaphores on the sleep semaphore.
	if (g_state.active_sleep_waits.load(std::memory_order_acquire) != 0 &&
	    g_state.sleep_semaphore != VK_NULL_HANDLE && graphics.device != nullptr) {
		vk::SemaphoreSignalInfo wake {};
		wake.semaphore = g_state.sleep_semaphore;
		wake.value     = g_state.sleep_value.load(std::memory_order_acquire) + 1024u;
		(void)graphics.device.signalSemaphore(&wake);
	}
	while (g_state.active_sleep_waits.load(std::memory_order_acquire) != 0) {
		std::this_thread::yield();
	}

	std::lock_guard lock(g_state.swapchain_mutex);
	g_state.swapchain = VK_NULL_HANDLE;
	if (g_state.sleep_semaphore != VK_NULL_HANDLE && graphics.device != nullptr) {
		graphics.device.destroySemaphore(g_state.sleep_semaphore, nullptr);
		g_state.sleep_semaphore = VK_NULL_HANDLE;
	}
	g_state.device                 = VK_NULL_HANDLE;
	g_state.mode                   = Config::LowLatencyMode::Off;
	g_state.cpu_sleep_policy       = CpuSleepPolicy::Auto;
	g_state.sleep_paused.store(false, std::memory_order_relaxed);
	g_state.pacing_held.store(false, std::memory_order_relaxed);
	g_state.adaptive_pacing_held.store(false, std::memory_order_relaxed);
	g_state.min_interval_us.store(0, std::memory_order_relaxed);
	g_state.last_gpu_busy_percent.store(-1, std::memory_order_relaxed);
	g_state.fn_set_sleep_mode      = nullptr;
	g_state.fn_latency_sleep       = nullptr;
	g_state.fn_set_marker          = nullptr;
	g_state.fn_get_timings         = nullptr;
	g_state.orig_create_swapchain  = nullptr;
	g_state.orig_destroy_swapchain = nullptr;
	g_state.orig_acquire_next      = nullptr;
	g_state.orig_queue_present     = nullptr;
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		g_state.tracker.ResetInFlight();
		g_state.cpu_bound.Reset();
		g_state.present_poll_counter     = 0;
		g_state.swapchain_min_present_id = 0;
	}
}

bool IsActive() noexcept {
	if (!g_state.initialized.load(std::memory_order_acquire)) {
		return false;
	}
	std::lock_guard lock(g_state.swapchain_mutex);
	return g_state.swapchain != VK_NULL_HANDLE;
}

std::optional<uint64_t> GetGpuBusyPercent() noexcept {
	if (!g_state.initialized.load(std::memory_order_acquire)) {
		return std::nullopt;
	}
	const int32_t value = g_state.last_gpu_busy_percent.load(std::memory_order_acquire);
	if (value < 0) {
		return std::nullopt;
	}
	return static_cast<uint64_t>(value);
}

bool IsCpuBoundPaused() noexcept {
	return g_state.initialized.load(std::memory_order_acquire) &&
	       g_state.sleep_paused.load(std::memory_order_acquire);
}

uint64_t OnQueueSubmit(const GraphicContext& graphics, bool is_present_scheduler) {
	if (!g_state.initialized.load(std::memory_order_acquire) ||
	    static_cast<VkDevice>(graphics.device) != g_state.device) {
		return 0;
	}
	std::lock_guard lock(g_state.swapchain_mutex);
	if (g_state.swapchain == VK_NULL_HANDLE) {
		return 0;
	}
	FrameTracker::SubmitPlan plan {};
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		plan = g_state.tracker.OnQueueSubmit(is_present_scheduler);
	}
	if (plan.emit_render_start) {
		EmitMarkerLocked(g_state.device, g_state.swapchain, plan.present_id,
		                 VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
	}
	return plan.present_id;
}

void SleepAndBeginSimulation() {
	if (!g_state.initialized.load(std::memory_order_acquire) ||
	    g_state.shutting_down.load(std::memory_order_acquire)) {
		return;
	}

	VkDevice    device     = VK_NULL_HANDLE;
	VkSemaphore sleep_sem  = VK_NULL_HANDLE;
	uint64_t    wait_value = 0;
	bool        do_wait    = false;

	if (!g_state.sleep_paused.load(std::memory_order_acquire)) {
		g_state.active_sleep_waits.fetch_add(1, std::memory_order_acq_rel);
		{
			std::lock_guard lock(g_state.swapchain_mutex);
			if (!g_state.shutting_down.load(std::memory_order_acquire) &&
			    !g_state.sleep_paused.load(std::memory_order_acquire) &&
			    g_state.swapchain != VK_NULL_HANDLE && g_state.sleep_semaphore != VK_NULL_HANDLE &&
			    g_state.fn_latency_sleep != nullptr) {
				device     = g_state.device;
				sleep_sem  = g_state.sleep_semaphore;
				wait_value = g_state.sleep_value.fetch_add(1, std::memory_order_acq_rel) + 1;

				VkLatencySleepInfoNV sleep_info {};
				sleep_info.sType           = VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV;
				sleep_info.pNext           = nullptr;
				sleep_info.signalSemaphore = sleep_sem;
				sleep_info.value           = wait_value;
				if (g_state.fn_latency_sleep(device, g_state.swapchain, &sleep_info) == VK_SUCCESS) {
					do_wait = true;
				}
			}
		}

		if (do_wait) {
			vk::SemaphoreWaitInfo wait_info {};
			vk::Semaphore         vk_sem(sleep_sem);
			wait_info.semaphoreCount = 1;
			wait_info.pSemaphores    = &vk_sem;
			wait_info.pValues        = &wait_value;
			(void)vk::Device(device).waitSemaphores(&wait_info, LATENCY_SLEEP_TIMEOUT_NS);
		}
		g_state.active_sleep_waits.fetch_sub(1, std::memory_order_acq_rel);
	}

	if (g_state.shutting_down.load(std::memory_order_acquire)) {
		return;
	}

	std::lock_guard lock(g_state.swapchain_mutex);
	if (g_state.swapchain == VK_NULL_HANDLE) {
		return;
	}
	FrameTracker::SimStartPlan plan {};
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		plan = g_state.tracker.BeginSimulation();
	}
	if (plan.ended_sim_id != 0) {
		EmitMarkerLocked(g_state.device, g_state.swapchain, plan.ended_sim_id,
		                 VK_LATENCY_MARKER_SIMULATION_END_NV);
	}
	EmitMarkerLocked(g_state.device, g_state.swapchain, plan.started_sim_id,
	                 VK_LATENCY_MARKER_SIMULATION_START_NV);
}

void MarkInputSample() {
	if (!g_state.initialized.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard lock(g_state.swapchain_mutex);
	if (g_state.swapchain == VK_NULL_HANDLE) {
		return;
	}
	uint64_t id = 0;
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		id = g_state.tracker.MarkInputSample();
	}
	EmitMarkerLocked(g_state.device, g_state.swapchain, id, VK_LATENCY_MARKER_INPUT_SAMPLE_NV);
}

void OnFlipReserved(int bus) {
	if (bus != VIDEO_OUT_MAIN_BUS || !g_state.initialized.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard lock(g_state.swapchain_mutex);
	if (g_state.swapchain == VK_NULL_HANDLE) {
		return;
	}
	uint64_t ended_sim_id = 0;
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		ended_sim_id = g_state.tracker.OnFlipReserved();
	}
	EmitMarkerLocked(g_state.device, g_state.swapchain, ended_sim_id,
	                 VK_LATENCY_MARKER_SIMULATION_END_NV);
}

void OnFlipCompleted(int bus) {
	if (bus != VIDEO_OUT_MAIN_BUS || !g_state.initialized.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard lock(g_state.swapchain_mutex);
	if (g_state.swapchain == VK_NULL_HANDLE) {
		return;
	}
	FrameTracker::FlipCompletePlan plan {};
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		plan = g_state.tracker.OnFlipCompleted();
	}
	if (plan.emit_render_end) {
		EmitMarkerLocked(g_state.device, g_state.swapchain, plan.present_id,
		                 VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
	}
}

void NotifyPacingHeld(bool held) noexcept {
	if (held) {
		g_state.pacing_held.store(true, std::memory_order_release);
	}
}

void NotifyAdaptivePacingHeld(bool held) noexcept {
	if (held) {
		g_state.adaptive_pacing_held.store(true, std::memory_order_release);
	}
}

void SetMinimumFrameIntervalUs(uint32_t min_interval_us) noexcept {
	const uint32_t prev = g_state.min_interval_us.exchange(min_interval_us, std::memory_order_acq_rel);
	if (prev == min_interval_us || !g_state.initialized.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard lock(g_state.swapchain_mutex);
	if (g_state.swapchain == VK_NULL_HANDLE || g_state.fn_set_sleep_mode == nullptr) {
		return;
	}
	const bool               paused = g_state.sleep_paused.load(std::memory_order_acquire);
	VkLatencySleepModeInfoNV sleep_mode {};
	sleep_mode.sType          = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV;
	sleep_mode.pNext          = nullptr;
	sleep_mode.lowLatencyMode = paused ? VK_FALSE : VK_TRUE;
	sleep_mode.lowLatencyBoost =
	    (!paused && g_state.mode == Config::LowLatencyMode::Boost) ? VK_TRUE : VK_FALSE;
	sleep_mode.minimumIntervalUs = min_interval_us;
	(void)g_state.fn_set_sleep_mode(g_state.device, g_state.swapchain, &sleep_mode);
}

} // namespace Libs::Graphics::LowLatency
