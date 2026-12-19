#ifndef KYTY_COMMON_THREADS_H_
#define KYTY_COMMON_THREADS_H_

#include "common/common.h"

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
#include <condition_variable>
#include <mutex>
#endif

namespace Common {

// Call on the main thread before starting other threads.
void InitializeThreads();

namespace Thread {

void SleepMicro(uint32_t micros);
void SleepNano(uint64_t nanos);
bool IsMainThread();
// Unique per thread; never reused by another thread.
int GetThreadIdUnique();
// Gives the calling thread the host's top-ranked physical core, which other emulator threads
// leave. Returns the lowest logical processor it reserves, or -1 when no core is reserved.
int ReserveCoreForCurrentThread();
// Pins background helper threads to efficiency cores on hybrid Windows CPUs when enough P- and
// E-core threads are available; no-op on uniform CPUs, non-Windows, or when KYTY_BG_ECORES=0.
void BindBackgroundToEfficiencyCores();
// Opts the calling thread out of Windows 11 EcoQoS execution-speed throttling.
void DisableCurrentThreadEcoQoS();
// Pins audio/DSP threads to performance cores on hybrid Windows CPUs (unless KYTY_AUDIO_CORES=all)
// and disables EcoQoS throttling. No-op on non-Windows.
void BindAudioToPerformanceCores();
// Enables x86-64 MXCSR FTZ+DAZ (0x8040) permanently on dedicated host-only audio worker threads.
void EnableCurrentThreadFtzDaz();
// RAII guard enabling x86-64 MXCSR FTZ+DAZ within a host-only DSP scope and restoring exact MXCSR.
class ScopedFtzDazGuard {
public:
	ScopedFtzDazGuard() noexcept;
	~ScopedFtzDazGuard() noexcept;

	KYTY_CLASS_NO_COPY(ScopedFtzDazGuard);

private:
#if defined(__x86_64__) || defined(_M_X64)
	unsigned int m_saved_mxcsr = 0;
#endif
};
// RAII guard registering the calling thread with Windows MMCSS (avrt.dll) for low-latency
// scheduling (e.g. "Games", "Pro Audio"). Passing nullptr or running on non-Windows is a no-op.
class MmcssGuard {
public:
	explicit MmcssGuard(const char* task_name, bool time_critical = false);
	~MmcssGuard();

	KYTY_CLASS_NO_COPY(MmcssGuard);

private:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void* m_handle = nullptr;
#endif
};
#ifdef __linux__
// Gives the calling thread the affinity the process started with, which exec keeps.
void RestoreProcessAffinity();
#endif

} // namespace Thread

// Recursive.
class Mutex {
public:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	Mutex();
	~Mutex();

	void Lock();
	void Unlock();

	KYTY_CLASS_NO_COPY(Mutex);

private:
	// A CRITICAL_SECTION.
	alignas(8) unsigned char m_cs[40];
#else
	void Lock() { m_mutex.lock(); }
	void Unlock() { m_mutex.unlock(); }

private:
	std::recursive_mutex m_mutex;
#endif

	friend class CondVar;
};

class CondVar {
public:
	CondVar() = default;

	void Wait(Mutex* mutex);
	bool WaitFor(Mutex* mutex, uint32_t micros);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	void Signal();
	void SignalAll();
#else
	void Signal() { m_cv.notify_one(); }
	void SignalAll() { m_cv.notify_all(); }
#endif

	KYTY_CLASS_NO_COPY(CondVar);

private:
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A CONDITION_VARIABLE, whose initial state is zero.
	void* m_cv = nullptr;
#else
	std::condition_variable_any m_cv;
#endif
};

class LockGuard {
public:
	using mutex_type = Mutex;

	// NOLINTNEXTLINE(google-runtime-references)
	explicit LockGuard(mutex_type& m): m_mutex(m) { m_mutex.Lock(); }

	~LockGuard() { m_mutex.Unlock(); }

	KYTY_CLASS_NO_COPY(LockGuard);

private:
	mutex_type& m_mutex;
};

} // namespace Common

#endif /* KYTY_COMMON_THREADS_H_ */
