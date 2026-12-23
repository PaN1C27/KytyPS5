#include "common/stallWatchdog.h"

#include "common/logging/log.h"
#include "common/threads.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fmt/format.h>
#include <mutex>
#include <thread>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace Common::StallWatchdog {

namespace {

constexpr size_t kMaxSlots = 256;

struct alignas(64) ThreadWaitSlot {
	std::atomic<uint64_t> owner_tid {0};
	std::atomic<uint8_t>  kind {0};
	std::atomic<uint64_t> arg {0};
	std::atomic<uint64_t> start_ms {0};
};

std::array<ThreadWaitSlot, kMaxSlots> g_slots {};
std::atomic<uint64_t>                 g_frame_counter {0};
std::atomic<uint64_t>                 g_last_frame_ms {0};
std::atomic<uint64_t>                 g_coarse_ms {0};
std::atomic<bool>                     g_clock_running {false};

std::mutex   g_lifecycle_mutex;
uint32_t     g_start_refcount = 0;
std::jthread g_watchdog_thread;

uint64_t SteadyNowMs() noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
}

uint64_t CoarseNowMs() noexcept {
	if (g_clock_running.load(std::memory_order_relaxed)) {
		const uint64_t cached = g_coarse_ms.load(std::memory_order_relaxed);
		if (cached != 0) {
			return cached;
		}
	}
	return SteadyNowMs();
}

uint64_t CurrentOsThreadId() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const uint64_t tid = static_cast<uint64_t>(GetCurrentThreadId());
	return tid != 0 ? tid : 1;
#else
	const auto tid = static_cast<uint64_t>(Common::Thread::GetThreadIdUnique());
	return tid != 0 ? tid : 1;
#endif
}

const char* WaitKindName(uint8_t raw) noexcept {
	switch (static_cast<WaitKind>(raw)) {
		case WaitKind::GpuSemaphore: return "GpuSemaphore";
		case WaitKind::GpuQueue: return "GpuQueue";
		case WaitKind::CpuSync: return "CpuSync";
		case WaitKind::MemoryFault: return "MemoryFault";
		case WaitKind::FileIo: return "FileIo";
		case WaitKind::PipelineCompile: return "PipelineCompile";
		case WaitKind::PlannedIdle: return "PlannedIdle";
		case WaitKind::Custom: return "Custom";
		case WaitKind::None:
		default: return "None";
	}
}

struct ThreadSlotRegistration {
	int slot = -1;

	ThreadSlotRegistration() noexcept {
		const uint64_t tid = CurrentOsThreadId();
		for (size_t i = 0; i < kMaxSlots; ++i) {
			uint64_t expected = 0;
			if (g_slots[i].owner_tid.compare_exchange_strong(expected, tid,
			                                                 std::memory_order_acq_rel,
			                                                 std::memory_order_relaxed)) {
				g_slots[i].kind.store(0, std::memory_order_relaxed);
				g_slots[i].arg.store(0, std::memory_order_relaxed);
				g_slots[i].start_ms.store(0, std::memory_order_relaxed);
				slot = static_cast<int>(i);
				return;
			}
		}
	}

	~ThreadSlotRegistration() noexcept {
		if (slot >= 0) {
			auto& s = g_slots[static_cast<size_t>(slot)];
			s.kind.store(0, std::memory_order_relaxed);
			s.arg.store(0, std::memory_order_relaxed);
			s.start_ms.store(0, std::memory_order_relaxed);
			s.owner_tid.store(0, std::memory_order_release);
		}
	}
};

int GetOrClaimThreadSlot() noexcept {
	thread_local ThreadSlotRegistration reg;
	return reg.slot;
}

uint64_t ParseThresholdSeconds() noexcept {
	const char* env = std::getenv("KYTY_STALL_S");
	if (env == nullptr || env[0] == '\0') {
		return 20;
	}
	char*            end = nullptr;
	const unsigned long v = std::strtoul(env, &end, 10);
	if (end == env) {
		return 20;
	}
	return static_cast<uint64_t>(v);
}

} // namespace

ScopedWait::ScopedWait(WaitKind kind, uint64_t arg) noexcept {
	m_slot = GetOrClaimThreadSlot();
	if (m_slot < 0) {
		return;
	}
	auto& s      = g_slots[static_cast<size_t>(m_slot)];
	m_prev_kind  = s.kind.load(std::memory_order_relaxed);
	m_prev_arg   = s.arg.load(std::memory_order_relaxed);
	m_prev_start = s.start_ms.load(std::memory_order_relaxed);

	s.arg.store(arg, std::memory_order_relaxed);
	s.start_ms.store(CoarseNowMs(), std::memory_order_relaxed);
	s.kind.store(static_cast<uint8_t>(kind), std::memory_order_relaxed);
}

ScopedWait::~ScopedWait() noexcept {
	if (m_slot < 0) {
		return;
	}
	auto& s = g_slots[static_cast<size_t>(m_slot)];
	s.kind.store(m_prev_kind, std::memory_order_relaxed);
	s.arg.store(m_prev_arg, std::memory_order_relaxed);
	s.start_ms.store(m_prev_start, std::memory_order_relaxed);
}

bool OnlyPlannedIdleWaitsActive() noexcept {
	bool any_planned_idle = false;
	for (size_t i = 0; i < kMaxSlots; ++i) {
		if (g_slots[i].owner_tid.load(std::memory_order_acquire) == 0) {
			continue;
		}
		const auto kind = static_cast<WaitKind>(g_slots[i].kind.load(std::memory_order_relaxed));
		if (kind == WaitKind::None) {
			continue;
		}
		if (kind == WaitKind::PlannedIdle) {
			any_planned_idle = true;
		} else {
			return false;
		}
	}
	return any_planned_idle;
}

void NotifyFrameProgress() noexcept {
	g_last_frame_ms.store(CoarseNowMs(), std::memory_order_relaxed);
	g_frame_counter.fetch_add(1, std::memory_order_release);
}

std::string FormatStallState(const char* reason) {
	const uint64_t now_ms     = SteadyNowMs();
	const uint64_t frame_cnt  = g_frame_counter.load(std::memory_order_acquire);
	const uint64_t last_ms    = g_last_frame_ms.load(std::memory_order_relaxed);
	const uint64_t frame_age  = (frame_cnt > 0 && now_ms >= last_ms) ? (now_ms - last_ms) : 0;

	std::string out = fmt::format(
	    "StallWatchdog [{}]: frames={} since_last_frame={}ms\n",
	    reason != nullptr ? reason : "manual", frame_cnt, frame_age);

	size_t active_waits = 0;
	for (size_t i = 0; i < kMaxSlots; ++i) {
		const uint64_t tid = g_slots[i].owner_tid.load(std::memory_order_acquire);
		if (tid == 0) {
			continue;
		}
		const uint8_t kind = g_slots[i].kind.load(std::memory_order_relaxed);
		if (kind == 0) {
			continue;
		}
		const uint64_t arg      = g_slots[i].arg.load(std::memory_order_relaxed);
		const uint64_t start_ms = g_slots[i].start_ms.load(std::memory_order_relaxed);
		const uint64_t elapsed  = (start_ms != 0 && now_ms >= start_ms) ? (now_ms - start_ms) : 0;
		out += fmt::format("  tid={} wait={} arg={} (0x{:x}) elapsed={}ms\n", tid,
		                   WaitKindName(kind), arg, arg, elapsed);
		++active_waits;
	}
	if (active_waits == 0) {
		out += "  (no threads currently inside StallWatchdog::ScopedWait)\n";
	}
	return out;
}

void DumpStallState(const char* reason) {
	Log::WriteToConsoleAndLog(FormatStallState(reason));
}

void Start() {
	std::scoped_lock lock(g_lifecycle_mutex);
	if (++g_start_refcount > 1) {
		return;
	}
	const uint64_t threshold_s = ParseThresholdSeconds();
	if (threshold_s == 0) {
		return;
	}
	const uint64_t threshold_ms = threshold_s * 1000ULL;
	g_coarse_ms.store(SteadyNowMs(), std::memory_order_relaxed);
	g_clock_running.store(true, std::memory_order_release);

	g_watchdog_thread = std::jthread([threshold_ms](std::stop_token stop) {
		Common::Thread::BindBackgroundToEfficiencyCores();
		std::mutex                  wait_mutex;
		std::condition_variable_any wait_cv;
		uint64_t                    last_dumped_frame = UINT64_MAX;
		uint64_t                    last_dump_ms      = 0;

		std::unique_lock wait_lock(wait_mutex);
		while (!stop.stop_requested()) {
			wait_cv.wait_for(wait_lock, stop, std::chrono::milliseconds(100), [] { return false; });
			if (stop.stop_requested()) {
				break;
			}
			const uint64_t now_ms = SteadyNowMs();
			g_coarse_ms.store(now_ms, std::memory_order_relaxed);

			const uint64_t frames = g_frame_counter.load(std::memory_order_acquire);
			if (frames == 0) {
				continue;
			}
			const uint64_t last_ms = g_last_frame_ms.load(std::memory_order_relaxed);
			if (now_ms > last_ms && (now_ms - last_ms) >= threshold_ms) {
				if (OnlyPlannedIdleWaitsActive()) {
					continue;
				}
				const bool new_stall     = (frames != last_dumped_frame);
				const bool repeat_window = (now_ms >= last_dump_ms + 30'000ULL);
				if (new_stall || repeat_window) {
					last_dumped_frame = frames;
					last_dump_ms      = now_ms;
					DumpStallState("frame progress timeout");
				}
			}
		}
		g_clock_running.store(false, std::memory_order_release);
	});
}

void Stop() {
	std::jthread to_join;
	{
		std::scoped_lock lock(g_lifecycle_mutex);
		if (g_start_refcount == 0) {
			return;
		}
		if (--g_start_refcount > 0) {
			return;
		}
		to_join = std::move(g_watchdog_thread);
	}
	to_join = {};
	g_clock_running.store(false, std::memory_order_release);
}

} // namespace Common::StallWatchdog
