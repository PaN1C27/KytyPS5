#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/stallWatchdog.h"
#include "graphics/host_gpu/graphicContext.h"

#include <cinttypes>
#include <fmt/format.h>

namespace Libs::Graphics {

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &m_semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_semaphore == nullptr);
}

MasterSemaphore::~MasterSemaphore() {
	m_graphics.device.destroySemaphore(m_semaphore, nullptr);
}

void MasterSemaphore::Refresh() {
	uint64_t   counter = 0;
	const auto result  = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
	if (result != vk::Result::eSuccess) {
		if (result == vk::Result::eErrorDeviceLost) {
			m_graphics.LogDeviceFaultInfo();
		}
		EXIT("MasterSemaphore::Refresh failed: %s, known_gpu_tick=%" PRIu64 "\n",
		     vk::to_string(result).c_str(), m_gpu_tick.load(std::memory_order_acquire));
	}

	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	if (IsFree(tick)) {
		return;
	}

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_semaphore;
	wait_info.pValues        = &tick;

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	Common::StallWatchdog::ScopedWait  stall_guard(Common::StallWatchdog::WaitKind::GpuSemaphore,
	                                               tick);

	constexpr uint64_t kWaitSliceNs = 1'000'000'000ULL;
	uint32_t           elapsed_secs = 0;
	for (;;) {
		const auto result = m_graphics.device.waitSemaphores(&wait_info, kWaitSliceNs);
		if (result == vk::Result::eSuccess) {
			break;
		}
		if (result == vk::Result::eTimeout) {
			++elapsed_secs;
			uint64_t   counter   = 0;
			const auto probe_res = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
			if (probe_res == vk::Result::eErrorDeviceLost) {
				m_graphics.LogDeviceFaultInfo();
				EXIT("MasterSemaphore::Wait detected device lost after %us: tick=%" PRIu64
				     " known_gpu_tick=%" PRIu64 "\n",
				     elapsed_secs, tick, m_gpu_tick.load(std::memory_order_acquire));
			}
			if (elapsed_secs == 5) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "WARNING: MasterSemaphore::Wait still waiting after 5s "
				    "(tick={}, known_gpu_tick={})\n",
				    tick, m_gpu_tick.load(std::memory_order_acquire)));
			} else if (elapsed_secs == 30) {
				Common::StallWatchdog::DumpStallState("MasterSemaphore::Wait >30s");
			}
			continue;
		}
		if (result == vk::Result::eErrorDeviceLost) {
			m_graphics.LogDeviceFaultInfo();
		}
		EXIT("MasterSemaphore::Wait failed: %s, tick=%" PRIu64 " known_gpu_tick=%" PRIu64 "\n",
		     vk::to_string(result).c_str(), tick, m_gpu_tick.load(std::memory_order_acquire));
	}
	// Only advance m_waited_tick to the value explicitly waited on via vkWaitSemaphores so
	// Vulkan SyncVal observes an explicit host-wait synchronization edge for ticks <= waited_tick.
	auto waited = m_waited_tick.load(std::memory_order_acquire);
	while (waited < tick &&
	       !m_waited_tick.compare_exchange_weak(waited, tick, std::memory_order_release,
	                                            std::memory_order_relaxed)) {
	}
	Refresh();
}

} // namespace Libs::Graphics
