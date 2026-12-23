#ifndef KYTY_COMMON_STALLWATCHDOG_H_
#define KYTY_COMMON_STALLWATCHDOG_H_

#include "common/common.h"

#include <cstdint>
#include <string>

namespace Common::StallWatchdog {

enum class WaitKind : uint8_t {
	None = 0,
	GpuSemaphore,
	GpuQueue,
	CpuSync,
	MemoryFault,
	FileIo,
	PipelineCompile,
	PlannedIdle,
	Custom,
};

// Returns true when all currently active waits are PlannedIdle (and at least one is active).
[[nodiscard]] bool OnlyPlannedIdleWaitsActive() noexcept;

// Starts/stops the background stall monitor (configured via KYTY_STALL_S; default 20s, 0 disables).
// Inactive until NotifyFrameProgress() has been called at least once.
void Start();
void Stop();

// Call once per presented frame to reset the stall timer.
void NotifyFrameProgress() noexcept;

// Returns a human-readable snapshot of all currently waiting threads.
[[nodiscard]] std::string FormatStallState(const char* reason);

// Writes FormatStallState(reason) to the console and emulator log.
void DumpStallState(const char* reason);

// Lightweight lock-free RAII scope marking the current thread's blocking wait state.
// Safe to nest arbitrarily; uses only relaxed atomics and a coarse 100 ms clock when active.
class ScopedWait {
public:
	ScopedWait(WaitKind kind, uint64_t arg = 0) noexcept;
	~ScopedWait() noexcept;

	KYTY_CLASS_NO_COPY(ScopedWait);

private:
	int      m_slot       = -1;
	uint8_t  m_prev_kind  = 0;
	uint64_t m_prev_arg   = 0;
	uint64_t m_prev_start = 0;
};

} // namespace Common::StallWatchdog

#endif // KYTY_COMMON_STALLWATCHDOG_H_
