#include "graphics/host_gpu/renderer/lowLatency.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"

#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <thread>

namespace Libs::Graphics::LowLatency {

namespace {

constexpr int      VIDEO_OUT_MAIN_BUS        = 0;
constexpr uint64_t LATENCY_SLEEP_TIMEOUT_NS  = 100'000'000ULL;

struct RuntimeState {
	std::shared_mutex swapchain_mutex;
	std::mutex        tracker_mutex;
	std::mutex        marker_mutex;
	std::mutex        sleep_mutex;

	VkDevice              device                = VK_NULL_HANDLE;
	VkSwapchainKHR        swapchain             = VK_NULL_HANDLE;
	VkSemaphore           sleep_semaphore       = VK_NULL_HANDLE;
	Config::LowLatencyMode mode                 = Config::LowLatencyMode::Off;
	std::atomic<bool>     initialized           {false};
	std::atomic<bool>     shutting_down         {false};
	std::atomic<uint64_t> sleep_value           {0};
	std::atomic<uint32_t> active_sleep_waits    {0};

	PFN_vkCreateSwapchainKHR    orig_create_swapchain  = nullptr;
	PFN_vkDestroySwapchainKHR   orig_destroy_swapchain = nullptr;
	PFN_vkQueuePresentKHR       orig_queue_present     = nullptr;

	PFN_vkSetLatencySleepModeNV fn_set_sleep_mode      = nullptr;
	PFN_vkLatencySleepNV        fn_latency_sleep       = nullptr;
	PFN_vkSetLatencyMarkerNV    fn_set_marker          = nullptr;

	FrameTracker tracker;
};

RuntimeState g_state;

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
	std::lock_guard marker_lock(g_state.marker_mutex);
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

	const VkResult result = orig(device, &create_copy, pAllocator, pSwapchain);
	if (result != VK_SUCCESS || *pSwapchain == VK_NULL_HANDLE) {
		return result;
	}

	VkLatencySleepModeInfoNV sleep_mode {};
	sleep_mode.sType             = VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV;
	sleep_mode.pNext             = nullptr;
	sleep_mode.lowLatencyMode    = VK_TRUE;
	sleep_mode.lowLatencyBoost =
	    g_state.mode == Config::LowLatencyMode::Boost ? VK_TRUE : VK_FALSE;
	sleep_mode.minimumIntervalUs = 0;

	const VkResult mode_result = g_state.fn_set_sleep_mode(device, *pSwapchain, &sleep_mode);
	std::unique_lock lock(g_state.swapchain_mutex);
	if (mode_result == VK_SUCCESS) {
		g_state.swapchain = *pSwapchain;
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		g_state.tracker.ResetInFlight();
		LOGF("LowLatency: swapchain latency sleep mode active (boost=%s)\n",
		     sleep_mode.lowLatencyBoost == VK_TRUE ? "true" : "false");
	} else {
		g_state.swapchain = VK_NULL_HANDLE;
		LOGF("LowLatency: vkSetLatencySleepModeNV returned %d; disabling markers for swapchain\n",
		     static_cast<int>(mode_result));
	}
	return result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                                                   const VkAllocationCallbacks* pAllocator) {
	if (g_state.initialized.load(std::memory_order_acquire) && device == g_state.device &&
	    swapchain != VK_NULL_HANDLE) {
		std::unique_lock lock(g_state.swapchain_mutex);
		if (g_state.swapchain == swapchain) {
			g_state.swapchain = VK_NULL_HANDLE;
		}
	}
	if (g_state.orig_destroy_swapchain != nullptr) {
		g_state.orig_destroy_swapchain(device, swapchain, pAllocator);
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
	uint64_t             present_id       = 0;
	{
		std::shared_lock lock(g_state.swapchain_mutex);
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

	const VkResult result = orig(queue, &present_copy);

	if (present_id != 0) {
		std::shared_lock lock(g_state.swapchain_mutex);
		if (g_state.swapchain != VK_NULL_HANDLE && g_state.swapchain == target_swapchain) {
			EmitMarkerLocked(g_state.device, target_swapchain, present_id,
			                 VK_LATENCY_MARKER_PRESENT_END_NV);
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

	std::unique_lock lock(g_state.swapchain_mutex);
	g_state.device                 = raw_device;
	g_state.swapchain              = VK_NULL_HANDLE;
	g_state.sleep_semaphore        = static_cast<VkSemaphore>(sleep_sem);
	g_state.mode                   = mode;
	g_state.sleep_value.store(0, std::memory_order_relaxed);
	g_state.shutting_down.store(false, std::memory_order_relaxed);
	g_state.fn_set_sleep_mode      = fn_set_sleep_mode;
	g_state.fn_latency_sleep       = fn_latency_sleep;
	g_state.fn_set_marker          = fn_set_marker;
	g_state.orig_create_swapchain  = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR;
	g_state.orig_destroy_swapchain = VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR;
	g_state.orig_queue_present     = VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR;

	VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR  = HookCreateSwapchainKHR;
	VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR = HookDestroySwapchainKHR;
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

	std::unique_lock lock(g_state.swapchain_mutex);
	g_state.swapchain = VK_NULL_HANDLE;
	if (g_state.sleep_semaphore != VK_NULL_HANDLE && graphics.device != nullptr) {
		graphics.device.destroySemaphore(g_state.sleep_semaphore, nullptr);
		g_state.sleep_semaphore = VK_NULL_HANDLE;
	}
	g_state.device                 = VK_NULL_HANDLE;
	g_state.mode                   = Config::LowLatencyMode::Off;
	g_state.fn_set_sleep_mode      = nullptr;
	g_state.fn_latency_sleep       = nullptr;
	g_state.fn_set_marker          = nullptr;
	g_state.orig_create_swapchain  = nullptr;
	g_state.orig_destroy_swapchain = nullptr;
	g_state.orig_queue_present     = nullptr;
	{
		std::lock_guard tracker_lock(g_state.tracker_mutex);
		g_state.tracker.ResetInFlight();
	}
}

bool IsActive() noexcept {
	if (!g_state.initialized.load(std::memory_order_acquire)) {
		return false;
	}
	std::shared_lock lock(g_state.swapchain_mutex);
	return g_state.swapchain != VK_NULL_HANDLE;
}

uint64_t OnQueueSubmit(const GraphicContext& graphics, bool is_present_scheduler) {
	if (!g_state.initialized.load(std::memory_order_acquire) ||
	    static_cast<VkDevice>(graphics.device) != g_state.device) {
		return 0;
	}
	std::shared_lock lock(g_state.swapchain_mutex);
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

	g_state.active_sleep_waits.fetch_add(1, std::memory_order_acq_rel);
	{
		std::shared_lock lock(g_state.swapchain_mutex);
		if (!g_state.shutting_down.load(std::memory_order_acquire) &&
		    g_state.swapchain != VK_NULL_HANDLE && g_state.sleep_semaphore != VK_NULL_HANDLE &&
		    g_state.fn_latency_sleep != nullptr) {
			std::lock_guard sleep_lock(g_state.sleep_mutex);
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

	if (g_state.shutting_down.load(std::memory_order_acquire)) {
		return;
	}

	std::shared_lock lock(g_state.swapchain_mutex);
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
	std::shared_lock lock(g_state.swapchain_mutex);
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
	std::shared_lock lock(g_state.swapchain_mutex);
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
	std::shared_lock lock(g_state.swapchain_mutex);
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

} // namespace Libs::Graphics::LowLatency
