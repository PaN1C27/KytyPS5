#include "common/threads.h"

#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono> // IWYU pragma: keep
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fmt/format.h>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#ifdef __linux__
#include <fstream>
#include <map>
#include <sched.h>
#include <string>

struct CoreReservation {
	cpu_set_t allowed {};
	cpu_set_t cpus {};
	int       first = -1;
};

// Threads inherit affinity, so the calling thread and every thread it starts later leave the core.
static const CoreReservation& GetCoreReservation() {
	static const auto reservation = []() -> CoreReservation {
		cpu_set_t allowed {};
		if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
			return {};
		}
		struct Core {
			cpu_set_t cpus {};
			int       lowest      = CPU_SETSIZE;
			unsigned  performance = 0;
			unsigned  frequency   = 0;
		};
		// Keyed by the first CPU of the core's sibling list, which can lie outside the affinity.
		std::map<int, Core> cores;
		for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
			if (!CPU_ISSET(cpu, &allowed)) {
				continue;
			}
			const auto path  = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
			int        first = 0;
			if (!(std::ifstream(path + "topology/thread_siblings_list") >> first)) {
				return {};
			}
			auto& core = cores[first];
			CPU_SET(cpu, &core.cpus);
			core.lowest = std::min(core.lowest, cpu);
			std::ifstream(path + "acpi_cppc/highest_perf") >> core.performance;
			std::ifstream(path + "cpufreq/cpuinfo_max_freq") >> core.frequency;
		}
		// Leave the guest at least the seven cores a PS5 game expects for its own threads.
		if (cores.size() < 8) {
			return {};
		}
		// The highest performance, then frequency, then the last core; core 0 serves interrupts.
		const auto best = std::ranges::max_element(cores, {}, [](const auto& entry) {
			return std::tuple(entry.second.performance, entry.second.frequency, entry.first);
		});
		// Without either value the fastest core is unknown.
		if (best->second.performance == 0 && best->second.frequency == 0) {
			return {};
		}
		cpu_set_t others {};
		CPU_XOR(&others, &allowed, &best->second.cpus);
		if (sched_setaffinity(0, sizeof(others), &others) != 0) {
			return {};
		}
		return {allowed, best->second.cpus, best->second.lowest};
	}();
	return reservation;
}
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
// IWYU pragma: no_include <winbase.h>

#include <bitset>
#include <vector>

constexpr DWORD KYTY_CS_SPIN_COUNT = 4000;

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

#ifndef PROCESS_POWER_THROTTLING_CURRENT_VERSION
#define PROCESS_POWER_THROTTLING_CURRENT_VERSION 1
#endif
#ifndef PROCESS_POWER_THROTTLING_EXECUTION_SPEED
#define PROCESS_POWER_THROTTLING_EXECUTION_SPEED 0x1
#endif
#ifndef PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
#define PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION 0x4
#endif

struct AvrtApi {
	using SetFn    = HANDLE(WINAPI*)(LPCWSTR, LPDWORD);
	using RevertFn = BOOL(WINAPI*)(HANDLE);
	using PrioFn   = BOOL(WINAPI*)(HANDLE, int);

	SetFn    set    = nullptr;
	RevertFn revert = nullptr;
	PrioFn   prio   = nullptr;
};

static const AvrtApi& GetAvrtApi() {
	static const AvrtApi api = [] {
		AvrtApi out;
		if (HMODULE mod = LoadLibraryW(L"avrt.dll")) {
			out.set = reinterpret_cast<AvrtApi::SetFn>(
			    GetProcAddress(mod, "AvSetMmThreadCharacteristicsW"));
			out.revert = reinterpret_cast<AvrtApi::RevertFn>(
			    GetProcAddress(mod, "AvRevertMmThreadCharacteristics"));
			out.prio = reinterpret_cast<AvrtApi::PrioFn>(
			    GetProcAddress(mod, "AvSetMmThreadPriority"));
		}
		return out;
	}();
	return api;
}

static void ConfigureWindowsProcessScheduling() {
	static std::once_flag once;
	std::call_once(once, [] {
		const char* eco_env       = std::getenv("KYTY_DISABLE_ECOQOS");
		const bool  disable_eco   = (eco_env == nullptr || std::strcmp(eco_env, "0") != 0);
		auto        apply_mask    = [](ULONG mask) -> bool {
            PROCESS_POWER_THROTTLING_STATE state {};
            state.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
            state.ControlMask = mask;
            state.StateMask   = 0;
            return SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state,
                                         sizeof(state)) != 0;
		};
		if (disable_eco) {
			if (!apply_mask(PROCESS_POWER_THROTTLING_EXECUTION_SPEED |
			                PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION)) {
				(void)apply_mask(PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
				(void)apply_mask(PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION);
			}
		} else {
			(void)apply_mask(PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION);
		}

		using TimePeriodFn = UINT(WINAPI*)(UINT);
		static TimePeriodFn s_time_end_period = nullptr;
		if (HMODULE winmm = LoadLibraryW(L"winmm.dll")) {
			auto begin_fn = reinterpret_cast<TimePeriodFn>(GetProcAddress(winmm, "timeBeginPeriod"));
			auto end_fn   = reinterpret_cast<TimePeriodFn>(GetProcAddress(winmm, "timeEndPeriod"));
			if (begin_fn != nullptr && end_fn != nullptr && begin_fn(1) == 0) {
				s_time_end_period = end_fn;
				std::atexit([] {
					if (s_time_end_period != nullptr) {
						s_time_end_period(1);
					}
				});
			}
		}
	});
}

static std::array<uint64_t, 64> QueryL3CacheSizesByLogicalProcessor() {
	std::array<uint64_t, 64> l3_sizes {};
	DWORD                    size = 0;
	GetLogicalProcessorInformationEx(RelationCache, nullptr, &size);
	if (size == 0 || GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
		return l3_sizes;
	}
	std::vector<uint8_t> buffer(size);
	if (GetLogicalProcessorInformationEx(
	        RelationCache,
	        reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &size) == 0) {
		return l3_sizes;
	}
	for (DWORD offset = 0; offset + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= size;) {
		const auto& entry =
		    *reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(&buffer[offset]);
		if (entry.Size == 0) {
			break;
		}
		if (entry.Relationship == RelationCache && entry.Cache.Level == 3) {
			const WORD group_count = entry.Cache.GroupCount != 0 ? entry.Cache.GroupCount : 1;
			for (WORD g = 0; g < group_count; ++g) {
				const GROUP_AFFINITY& ga =
				    (entry.Cache.GroupCount != 0) ? entry.Cache.GroupMasks[g] : entry.Cache.GroupMask;
				if (ga.Group != 0) {
					continue;
				}
				KAFFINITY mask = ga.Mask;
				for (uint32_t lp = 0; lp < 64 && mask != 0; ++lp, mask >>= 1) {
					if ((mask & 1u) != 0) {
						l3_sizes[lp] = std::max<uint64_t>(l3_sizes[lp], entry.Cache.CacheSize);
					}
				}
			}
		}
		offset += entry.Size;
	}
	return l3_sizes;
}

static const std::vector<ULONG>& GetBackgroundEfficiencyCpuSets() {
	static const std::vector<ULONG> e_sets = []() -> std::vector<ULONG> {
		DWORD_PTR process_mask = 0;
		DWORD_PTR system_mask  = 0;
		if (GetActiveProcessorGroupCount() != 1 ||
		    GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) == 0) {
			return {};
		}
		ULONG size = 0;
		GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
		if (size == 0) {
			return {};
		}
		std::vector<uint8_t> buffer(size);
		if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
		                               size, &size, GetCurrentProcess(), 0) == 0) {
			return {};
		}
		using CpuSet = decltype(SYSTEM_CPU_SET_INFORMATION::CpuSet);
		std::vector<const CpuSet*> available;
		BYTE                       min_eff = 255;
		BYTE                       max_eff = 0;
		for (ULONG offset = 0; offset < size;) {
			const auto& entry =
			    *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
			offset += entry.Size;
			if (entry.Type != CpuSetInformation ||
			    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
				continue;
			}
			if (entry.CpuSet.Group != 0 || entry.CpuSet.LogicalProcessorIndex >= 64 ||
			    (process_mask & (DWORD_PTR {1} << entry.CpuSet.LogicalProcessorIndex)) == 0) {
				continue;
			}
			available.push_back(&entry.CpuSet);
			min_eff = std::min(min_eff, entry.CpuSet.EfficiencyClass);
			max_eff = std::max(max_eff, entry.CpuSet.EfficiencyClass);
		}
		if (available.empty() || min_eff == max_eff) {
			return {};
		}
		std::vector<ULONG> e_ids;
		size_t             p_count = 0;
		for (const auto* set: available) {
			if (set->EfficiencyClass == min_eff) {
				e_ids.push_back(set->Id);
			} else {
				++p_count;
			}
		}
		if (e_ids.size() < 4 || p_count < 4) {
			return {};
		}
		return e_ids;
	}();
	return e_sets;
}

static const std::vector<ULONG>& GetAudioPerformanceCpuSets() {
	static const std::vector<ULONG> p_sets = []() -> std::vector<ULONG> {
		DWORD_PTR process_mask = 0;
		DWORD_PTR system_mask  = 0;
		if (GetActiveProcessorGroupCount() != 1 ||
		    GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) == 0) {
			return {};
		}
		ULONG size = 0;
		GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
		if (size == 0) {
			return {};
		}
		std::vector<uint8_t> buffer(size);
		if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
		                               size, &size, GetCurrentProcess(), 0) == 0) {
			return {};
		}
		using CpuSet = decltype(SYSTEM_CPU_SET_INFORMATION::CpuSet);
		std::vector<const CpuSet*> available;
		BYTE                       min_eff = 255;
		BYTE                       max_eff = 0;
		for (ULONG offset = 0; offset < size;) {
			const auto& entry =
			    *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
			offset += entry.Size;
			if (entry.Type != CpuSetInformation ||
			    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
				continue;
			}
			if (entry.CpuSet.Group != 0 || entry.CpuSet.LogicalProcessorIndex >= 64 ||
			    (process_mask & (DWORD_PTR {1} << entry.CpuSet.LogicalProcessorIndex)) == 0) {
				continue;
			}
			available.push_back(&entry.CpuSet);
			min_eff = std::min(min_eff, entry.CpuSet.EfficiencyClass);
			max_eff = std::max(max_eff, entry.CpuSet.EfficiencyClass);
		}
		if (available.empty() || min_eff == max_eff) {
			return {};
		}
		std::vector<ULONG> p_ids;
		for (const auto* set: available) {
			if (set->EfficiencyClass == max_eff) {
				p_ids.push_back(set->Id);
			}
		}
		return p_ids;
	}();
	return p_sets;
}

// High-resolution waitable timers need Windows 10 1803, the floor MapViewOfFile3 already sets.
static void SleepHighResolution100ns(uint64_t units_100ns) {
	if (units_100ns == 0) {
		return;
	}
	// Closed when the thread exits.
	thread_local const std::unique_ptr<void, decltype(&CloseHandle)> timer {
	    CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
		                       TIMER_ALL_ACCESS),
	    &CloseHandle};
	LARGE_INTEGER due_time {};
	due_time.QuadPart = -static_cast<LONGLONG>(units_100ns);
	if (SetWaitableTimerEx(timer.get(), &due_time, 0, nullptr, nullptr, nullptr, 0) != 0) {
		WaitForSingleObject(timer.get(), INFINITE);
	}
}

// IWYU pragma: no_include <minwindef.h>
// IWYU pragma: no_include <synchapi.h>
// IWYU pragma: no_include <minwinbase.h>
// IWYU pragma: no_include <errhandlingapi.h>
// IWYU pragma: no_include <winerror.h>

static CRITICAL_SECTION* ToCs(unsigned char* storage) {
	return reinterpret_cast<CRITICAL_SECTION*>(storage);
}

static CONDITION_VARIABLE* ToCv(void** storage) {
	return reinterpret_cast<CONDITION_VARIABLE*>(storage);
}

static int ReserveCore() {
	// Leave explicit affinity/CPU-set policies and multi-group systems alone.
	DWORD_PTR      process_mask = 0;
	DWORD_PTR      system_mask  = 0;
	GROUP_AFFINITY thread_affinity {};
	ULONG          count = 0;
	if (GetActiveProcessorGroupCount() != 1 ||
	    GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) == 0 ||
	    GetThreadGroupAffinity(GetCurrentThread(), &thread_affinity) == 0 ||
	    process_mask != system_mask || thread_affinity.Mask != process_mask ||
	    GetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0, &count) == 0 || count != 0 ||
	    GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count) == 0 || count != 0) {
		return -1;
	}
	ULONG size = 0;
	GetSystemCpuSetInformation(nullptr, 0, &size, GetCurrentProcess(), 0);
	std::vector<uint8_t> buffer(size);
	if (GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data()),
	                               size, &size, GetCurrentProcess(), 0) == 0) {
		return -1;
	}
	using CpuSet = decltype(SYSTEM_CPU_SET_INFORMATION::CpuSet);
	std::vector<const CpuSet*> sets;
	std::bitset<256>           cores;
	for (ULONG offset = 0; offset < size;) {
		const auto& entry = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(&buffer[offset]);
		offset += entry.Size;
		if (entry.Type != CpuSetInformation ||
		    (entry.CpuSet.Allocated != 0 && entry.CpuSet.AllocatedToTargetProcess == 0)) {
			continue;
		}
		sets.push_back(&entry.CpuSet);
		cores.set(entry.CpuSet.CoreIndex);
	}
	// Leave the guest at least the seven cores a PS5 game expects for its own threads.
	if (cores.count() < 8) {
		return -1;
	}
	// Prefer cores in the largest L3 cache domain (e.g. 3D V-Cache CCD on dual-CCD X3D CPUs),
	// then highest efficiency, scheduling class, and last core; core 0 serves interrupts.
	const auto  l3_sizes = QueryL3CacheSizesByLogicalProcessor();
	const auto* best     = *std::ranges::max_element(sets, {}, [&l3_sizes](const CpuSet* set) {
        const uint64_t l3 =
            set->LogicalProcessorIndex < l3_sizes.size() ? l3_sizes[set->LogicalProcessorIndex] : 0;
        return std::tuple(l3, set->EfficiencyClass, set->SchedulingClass, set->CoreIndex);
    });

	std::vector<ULONG> reserved;
	std::vector<ULONG> others;
	int                first = best->LogicalProcessorIndex;
	for (const auto* set: sets) {
		if (set->CoreIndex == best->CoreIndex) {
			reserved.push_back(set->Id);
			first = std::min<int>(first, set->LogicalProcessorIndex);
		} else {
			others.push_back(set->Id);
		}
	}
	if (SetProcessDefaultCpuSets(GetCurrentProcess(), others.data(),
	                             static_cast<ULONG>(others.size())) == 0) {
		return -1;
	}
	if (SetThreadSelectedCpuSets(GetCurrentThread(), reserved.data(),
	                             static_cast<ULONG>(reserved.size())) == 0) {
		SetProcessDefaultCpuSets(GetCurrentProcess(), nullptr, 0);
		return -1;
	}
	return first;
}

#endif

namespace Common {

static std::thread::id g_main_thread;

void InitializeThreads() {
	g_main_thread = std::this_thread::get_id();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	ConfigureWindowsProcessScheduling();
#elif defined(__linux__)
	GetCoreReservation();
#endif
}

void Thread::SleepMicro(uint32_t micros) {
	SleepNano(uint64_t {micros} * 1000);
}

void Thread::SleepNano(uint64_t nanos) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	SleepHighResolution100ns((nanos + 99) / 100);
#elif defined(__APPLE__) // no clock_nanosleep
	std::this_thread::sleep_for(std::chrono::nanoseconds(nanos));
#else
	if (nanos == 0) {
		return;
	}
	constexpr uint64_t NANOS_PER_SEC = 1000000000;
	// An absolute deadline preserves the requested sleep across signal interruptions.
	timespec deadline {};
	clock_gettime(CLOCK_MONOTONIC, &deadline);
	auto target_nsec = static_cast<uint64_t>(deadline.tv_nsec) + nanos;
	deadline.tv_sec += static_cast<time_t>(target_nsec / NANOS_PER_SEC);
	deadline.tv_nsec = static_cast<long>(target_nsec % NANOS_PER_SEC);
	while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, nullptr) == EINTR) {
	}
#endif
}

bool Thread::IsMainThread() {
	return g_main_thread == std::this_thread::get_id();
}

int Thread::ReserveCoreForCurrentThread() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return ReserveCore();
#elif defined(__linux__)
	const auto& core = GetCoreReservation();
	return core.first >= 0 && sched_setaffinity(0, sizeof(core.cpus), &core.cpus) == 0 ? core.first
	                                                                                   : -1;
#else
	return -1;
#endif
}

void Thread::BindBackgroundToEfficiencyCores() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const char* env = std::getenv("KYTY_BG_ECORES");
	if (env != nullptr && std::strcmp(env, "0") == 0) {
		return;
	}
	const auto& e_sets = GetBackgroundEfficiencyCpuSets();
	if (!e_sets.empty()) {
		(void)SetThreadSelectedCpuSets(GetCurrentThread(), e_sets.data(),
		                               static_cast<ULONG>(e_sets.size()));
		(void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
	}
#endif
}

void Thread::DisableCurrentThreadEcoQoS() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	THREAD_POWER_THROTTLING_STATE state {};
	state.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
	state.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
	state.StateMask   = 0;
	(void)SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &state, sizeof(state));
#endif
}

void Thread::BindAudioToPerformanceCores() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	DisableCurrentThreadEcoQoS();
	const char* env = std::getenv("KYTY_AUDIO_CORES");
	if (env != nullptr && std::strcmp(env, "all") == 0) {
		return;
	}
	ULONG existing_count = 0;
	if (GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &existing_count) != 0 &&
	    existing_count != 0) {
		return;
	}
	const auto& p_sets = GetAudioPerformanceCpuSets();
	if (!p_sets.empty()) {
		(void)SetThreadSelectedCpuSets(GetCurrentThread(), p_sets.data(),
		                               static_cast<ULONG>(p_sets.size()));
	}
#endif
}

void Thread::EnableCurrentThreadFtzDaz() {
#if defined(__x86_64__) || defined(_M_X64)
	constexpr unsigned int kMxcsrFtzDaz = 0x8040u;
	_mm_setcsr(_mm_getcsr() | kMxcsrFtzDaz);
#endif
}

Thread::ScopedFtzDazGuard::ScopedFtzDazGuard() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
	constexpr unsigned int kMxcsrFtzDaz = 0x8040u;
	m_saved_mxcsr                       = _mm_getcsr();
	_mm_setcsr(m_saved_mxcsr | kMxcsrFtzDaz);
#endif
}

Thread::ScopedFtzDazGuard::~ScopedFtzDazGuard() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_setcsr(m_saved_mxcsr);
#endif
}

Thread::MmcssGuard::MmcssGuard(const char* task_name, bool time_critical) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (task_name == nullptr || task_name[0] == '\0') {
		return;
	}
	const auto& api = GetAvrtApi();
	if (api.set == nullptr || api.revert == nullptr) {
		return;
	}
	wchar_t wide_name[64] {};
	size_t  i = 0;
	for (; i + 1 < std::size(wide_name) && task_name[i] != '\0'; ++i) {
		wide_name[i] = static_cast<wchar_t>(static_cast<unsigned char>(task_name[i]));
	}
	wide_name[i]    = L'\0';
	DWORD task_idx  = 0;
	m_handle        = api.set(wide_name, &task_idx);
	if (m_handle != nullptr && time_critical) {
		// AVRT_PRIORITY_CRITICAL = 2
		if (api.prio == nullptr || api.prio(m_handle, 2) == 0) {
			(void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
		}
	} else if (m_handle == nullptr) {
		const HMODULE ntdll   = GetModuleHandleW(L"ntdll.dll");
		const bool    is_wine = ntdll != nullptr && GetProcAddress(ntdll, "wine_get_version") != nullptr;
		static std::atomic_flag s_warned = ATOMIC_FLAG_INIT;
		if (!is_wine && !s_warned.test_and_set(std::memory_order_relaxed)) {
			const DWORD err = GetLastError();
			Log::WriteToConsoleAndLog(fmt::format(
			    "WARNING: MMCSS registration for '{}' failed (error={}); verify that the Windows "
			    "Multimedia Class Scheduler (MMCSS) and Windows Audio (AudioSrv) services are "
			    "running to avoid audio dropouts or scheduling jitter.\n",
			    task_name, static_cast<unsigned long>(err)));
		}
	}
#else
	(void)task_name;
	(void)time_critical;
#endif
}

Thread::MmcssGuard::~MmcssGuard() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (m_handle != nullptr) {
		const auto& api = GetAvrtApi();
		if (api.revert != nullptr) {
			(void)api.revert(m_handle);
		}
		m_handle = nullptr;
	}
#endif
}

#ifdef __linux__
void Thread::RestoreProcessAffinity() {
	if (const auto& core = GetCoreReservation(); core.first >= 0) {
		sched_setaffinity(0, sizeof(core.allowed), &core.allowed);
	}
}
#endif

int Thread::GetThreadIdUnique() {
	static std::atomic<int> counter = 0;
	static thread_local int tid     = ++counter;
	return tid;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
Mutex::Mutex() {
	static_assert(sizeof(CRITICAL_SECTION) == sizeof(m_cs) &&
	              alignof(CRITICAL_SECTION) <= alignof(Mutex));
	InitializeCriticalSectionAndSpinCount(ToCs(m_cs), KYTY_CS_SPIN_COUNT);
}

Mutex::~Mutex() {
	DeleteCriticalSection(ToCs(m_cs));
}

void Mutex::Lock() {
	EnterCriticalSection(ToCs(m_cs));
}

void Mutex::Unlock() {
	LeaveCriticalSection(ToCs(m_cs));
}

void CondVar::Signal() {
	WakeConditionVariable(ToCv(&m_cv));
}

void CondVar::SignalAll() {
	WakeAllConditionVariable(ToCv(&m_cv));
}
#endif

void CondVar::Wait(Mutex* mutex) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// A guest signal queued as a special user APC runs only when the wait returns.
	SleepConditionVariableCS(ToCv(&m_cv), ToCs(mutex->m_cs), 10);
#else
	m_cv.wait(mutex->m_mutex);
#endif
}

bool CondVar::WaitFor(Mutex* mutex, uint32_t micros) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return SleepConditionVariableCS(ToCv(&m_cv), ToCs(mutex->m_cs),
	                                micros < 1000 ? 1 : micros / 1000) != 0 ||
	       GetLastError() != ERROR_TIMEOUT;
#else
	return m_cv.wait_for(mutex->m_mutex, std::chrono::microseconds(micros)) ==
	       std::cv_status::no_timeout;
#endif
}

} // namespace Common
