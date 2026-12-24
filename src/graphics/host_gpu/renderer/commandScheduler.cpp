#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/lowLatency.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <optional>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics)
    : m_master(graphics), m_context(context), m_graphics(graphics),
      m_command_pool(graphics, m_master), m_command(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }),
      m_release_thread([this](std::stop_token stop) { ReleaseOperationsThread(stop); }) {}

CommandScheduler::~CommandScheduler() {
	Shutdown();
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	DrainReleases();
	{
		std::lock_guard lock(m_release_mutex);
		m_release_stopping = true;
	}
	m_release_thread.request_stop();
	m_release_cv.notify_all();
	if (m_release_thread.joinable()) {
		m_release_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        !m_pending_releases.empty() || m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext();
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		m_master.Wait(tick);
		BeginNext();
	} else {
		m_master.Wait(tick);
	}
}

void CommandScheduler::PopPendingOperations(bool force_refresh) {
	const uint64_t op_head_tick  = m_pending_head_tick.load(std::memory_order_acquire);
	const uint64_t rel_head_tick = m_pending_release_head_tick.load(std::memory_order_acquire);
	const uint64_t current       = CurrentTick();
	const bool     has_op        = op_head_tick != 0 && op_head_tick < current;
	const bool     has_rel       = rel_head_tick != 0 && rel_head_tick < current;
	if (!has_op && !has_rel) {
		return;
	}
	uint64_t earliest_tick = UINT64_MAX;
	if (has_op) {
		earliest_tick = std::min(earliest_tick, op_head_tick);
	}
	if (has_rel) {
		earliest_tick = std::min(earliest_tick, rel_head_tick);
	}
	if (!m_master.IsFree(earliest_tick)) {
		if (!force_refresh && m_last_pop_refresh_tick == current) {
			return;
		}
		m_last_pop_refresh_tick = current;
		m_master.Refresh();
		if (!m_master.IsFree(earliest_tick)) {
			return;
		}
	}
	for (;;) {
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (m_pending_operations.empty()) {
				m_pending_head_tick.store(0, std::memory_order_release);
				break;
			}
			const uint64_t front_tick = m_pending_operations.front().tick;
			if (!m_master.IsFree(front_tick)) {
				if (!force_refresh || front_tick >= CurrentTick() || !IsFree(front_tick)) {
					break;
				}
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
			m_pending_head_tick.store(
			    m_pending_operations.empty() ? 0 : m_pending_operations.front().tick,
			    std::memory_order_release);
		}
		WaitPriorityOperations(operation.tick);
		RunOperation(std::move(operation.callback));
	}

	std::vector<Common::UniqueFunction<void>> completed_releases;
	uint64_t                                  max_release_tick = 0;
	{
		std::lock_guard lock(m_operation_mutex);
		while (!m_pending_releases.empty()) {
			const uint64_t front_tick = m_pending_releases.front().tick;
			if (!m_master.IsFree(front_tick)) {
				if (!force_refresh || front_tick >= CurrentTick() || !IsFree(front_tick)) {
					break;
				}
			}
			max_release_tick = std::max(max_release_tick, front_tick);
			completed_releases.push_back(std::move(m_pending_releases.front().callback));
			m_pending_releases.pop();
		}
		m_pending_release_head_tick.store(
		    m_pending_releases.empty() ? 0 : m_pending_releases.front().tick,
		    std::memory_order_release);
	}
	if (!completed_releases.empty()) {
		WaitPriorityOperations(max_release_tick);
		DispatchCompletedReleases(completed_releases);
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), true);
}

void CommandScheduler::DeferRelease(Common::UniqueFunction<void>&& operation) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		const uint64_t tick = CurrentTick();
		m_pending_releases.push({std::move(operation), tick});
		if (m_pending_releases.size() == 1) {
			m_pending_release_head_tick.store(tick, std::memory_order_release);
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

void CommandScheduler::EnqueueCompletedRelease(Common::UniqueFunction<void>&& operation) {
	EXIT_IF(!operation);
	std::vector<Common::UniqueFunction<void>> single;
	single.push_back(std::move(operation));
	DispatchCompletedReleases(single);
}

void CommandScheduler::DispatchCompletedReleases(std::vector<Common::UniqueFunction<void>>& batch) {
	std::vector<Common::UniqueFunction<void>> inline_overflow;
	bool                                      wake = false;
	{
		std::lock_guard lock(m_release_mutex);
		bool            should_notify = false;
		for (auto& op: batch) {
			if (m_release_stopping || m_ready_releases.size() >= kMaxQueuedReleases) {
				inline_overflow.push_back(std::move(op));
			} else {
				m_ready_releases.push(std::move(op));
				should_notify = true;
			}
		}
		wake = should_notify && m_release_sleeping;
	}
	if (wake) {
		m_release_cv.notify_one();
	}
	for (auto& op: inline_overflow) {
		op();
	}
}

void CommandScheduler::ReleaseOperationsThread(std::stop_token stop) {
	Common::Thread::BindBackgroundToEfficiencyCores();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	(void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
	std::vector<Common::UniqueFunction<void>> batch;
	batch.reserve(32);
	while (!stop.stop_requested()) {
		batch.clear();
		{
			std::unique_lock lock(m_release_mutex);
			m_release_sleeping = true;
			m_release_cv.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_ready_releases.empty();
			});
			m_release_sleeping = false;
			if (m_ready_releases.empty()) {
				if (stop.stop_requested()) {
					return;
				}
				continue;
			}
			while (!m_ready_releases.empty() && batch.size() < 32) {
				batch.push_back(std::move(m_ready_releases.front()));
				m_ready_releases.pop();
			}
			m_release_active += batch.size();
		}
		for (auto& op: batch) {
			op();
		}
		bool notify_waiters = false;
		{
			std::lock_guard lock(m_release_mutex);
			m_release_active -= batch.size();
			notify_waiters =
			    m_ready_releases.empty() && m_release_active == 0 && m_release_waiters != 0;
		}
		if (notify_waiters) {
			m_release_cv.notify_all();
		}
	}
	// Drain any items queued before stop was requested.
	for (;;) {
		Common::UniqueFunction<void> op;
		{
			std::lock_guard lock(m_release_mutex);
			if (m_ready_releases.empty()) {
				break;
			}
			op = std::move(m_ready_releases.front());
			m_ready_releases.pop();
			++m_release_active;
		}
		op();
		bool notify_waiters = false;
		{
			std::lock_guard lock(m_release_mutex);
			--m_release_active;
			notify_waiters =
			    m_ready_releases.empty() && m_release_active == 0 && m_release_waiters != 0;
		}
		if (notify_waiters) {
			m_release_cv.notify_all();
		}
	}
}

void CommandScheduler::DrainReleases() {
	std::unique_lock lock(m_release_mutex);
	++m_release_waiters;
	m_release_cv.wait(
	    lock, [this] { return m_ready_releases.empty() && m_release_active == 0; });
	--m_release_waiters;
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		auto&          queue = priority ? m_priority_operations : m_pending_operations;
		const uint64_t tick  = CurrentTick();
		queue.push({std::move(operation), tick});
		if (!priority && queue.size() == 1) {
			m_pending_head_tick.store(tick, std::memory_order_release);
		}
		const bool wake = priority && m_priority_sleeping;
		lock.unlock();
		if (wake) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		++m_priority_waiters;
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
		--m_priority_waiters;
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_priority_sleeping = true;
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			m_priority_sleeping = false;
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop();
			m_priority_active_tick = operation.tick;
		}
		m_master.Wait(operation.tick);
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		bool notify_waiters = false;
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
			notify_waiters = m_priority_waiters != 0 || m_operation_state != OperationState::Open;
		}
		if (notify_waiters) {
			m_operation_available.notify_all();
		}
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	++m_priority_waiters;
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
	--m_priority_waiters;
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	++m_priority_waiters;
	m_operation_available.wait(lock, [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
	--m_priority_waiters;
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	m_command.m_buffer = m_command_pool.Commit();
	m_command.Begin();
	m_dynamic_state.Invalidate();
	return m_command;
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	EXIT_IF(m_command.IsInvalid());

	m_command.EndRendering();
	m_command.FlushBarriers();
	m_graphics.RecordDeviceCheckpoint(m_command.m_buffer,
	                                  {
	                                      .tick = m_master.CurrentTick(),
	                                      .kind = GraphicContext::DeviceCheckpointKind::Submit,
	                                  });
	m_command.End();
	const auto buffer   = m_command.m_buffer;
	auto&      graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);

	vk::Result result;
	uint64_t   tick;
	{
		Common::LockGuard lock(graphics.queue_mutex);
		tick = m_master.NextTick();
		submit.AddSignal(m_master.Handle(), tick);

		vk::TimelineSemaphoreSubmitInfo timeline_info {};
		timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
		timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
		timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
		timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

		const bool     is_present_scheduler = (this != &m_context.GetCommandScheduler());
		const uint64_t latency_present_id =
		    LowLatency::OnQueueSubmit(graphics, is_present_scheduler);
		vk::LatencySubmissionPresentIdNV latency_present {};
		if (latency_present_id != 0) {
			latency_present.pNext     = &timeline_info;
			latency_present.presentID = latency_present_id;
		}

		vk::SubmitInfo submit_info {};
		submit_info.pNext                = latency_present_id != 0
		                                       ? static_cast<const void*>(&latency_present)
		                                       : static_cast<const void*>(&timeline_info);
		submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
		submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
		submit_info.pWaitDstStageMask    = submit.wait_stages.data();
		submit_info.commandBufferCount   = 1;
		submit_info.pCommandBuffers      = &buffer;
		submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
		submit_info.pSignalSemaphores    = submit.signal_semaphores.data();

		result = graphics.queue.submit(1, &submit_info, nullptr);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	if (result != vk::Result::eSuccess) {
		if (result == vk::Result::eErrorDeviceLost) {
			graphics.LogDeviceFaultInfo();
		}
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}

	m_command.m_buffer = nullptr;
	return tick;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
