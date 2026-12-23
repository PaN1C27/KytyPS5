#include "graphics/host_gpu/renderer/driverCacheTrim.h"

#include "common/logging/log.h"
#include "common/threads.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cwctype>
#include <fmt/format.h>
#include <string>
#include <string_view>
#include <vector>
#endif

namespace Libs::Graphics {

namespace {

std::atomic<uint64_t> g_compile_epoch {0};
std::atomic<bool>     g_pressure_wake {false};
std::atomic<uint32_t> g_probe_active {0};
std::mutex            g_wake_mutex;
std::condition_variable_any g_wake_cv;

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
constexpr uint32_t  kNvidiaVendorId        = 0x10DEu;
constexpr size_t    kMinRegionBytes        = 4ull * 1024 * 1024;
constexpr size_t    kTrimChunkBytes        = 64ull * 1024 * 1024;
constexpr uint32_t  kMaxScheduledLooks     = 5;
constexpr DWORDLONG kPressureRamFloorBytes = 3ull * 1024 * 1024 * 1024;
constexpr auto      kStartupSettleDelay    = std::chrono::seconds(2);
constexpr auto      kScheduledInterval     = std::chrono::seconds(60);
constexpr auto      kBurstDebounceQuiet    = std::chrono::seconds(10);
constexpr auto      kMinBurstTrimGap       = std::chrono::seconds(30);
constexpr auto      kMinPressureTrimGap    = std::chrono::seconds(10);
constexpr auto      kPollSlice             = std::chrono::seconds(2);

using QueryVirtualMemoryInfoFn = BOOL(WINAPI*)(HANDLE, const void*, WIN32_MEMORY_INFORMATION_CLASS,
                                               PVOID, SIZE_T, PSIZE_T);
using GetMappedFileNameWFn     = DWORD(WINAPI*)(HANDLE, LPVOID, LPWSTR, DWORD);
using EmptyWorkingSetFn        = BOOL(WINAPI*)(HANDLE);

struct ProcessMemoryCountersEx {
	DWORD  cb;
	DWORD  PageFaultCount;
	SIZE_T PeakWorkingSetSize;
	SIZE_T WorkingSetSize;
	SIZE_T QuotaPeakPagedPoolUsage;
	SIZE_T QuotaPagedPoolUsage;
	SIZE_T QuotaPeakNonPagedPoolUsage;
	SIZE_T QuotaNonPagedPoolUsage;
	SIZE_T PagefileUsage;
	SIZE_T PeakPagefileUsage;
	SIZE_T PrivateUsage;
};
using GetProcessMemoryInfoFn = BOOL(WINAPI*)(HANDLE, ProcessMemoryCountersEx*, DWORD);

struct TrimApis {
	QueryVirtualMemoryInfoFn query_vm_info   = nullptr;
	GetMappedFileNameWFn     mapped_filename = nullptr;
	GetProcessMemoryInfoFn   get_mem_info    = nullptr;
	EmptyWorkingSetFn        empty_ws        = nullptr;
};

TrimApis ResolveTrimApis() {
	TrimApis apis {};
	if (HMODULE kb = GetModuleHandleW(L"kernelbase.dll")) {
		apis.query_vm_info = reinterpret_cast<QueryVirtualMemoryInfoFn>(
		    GetProcAddress(kb, "QueryVirtualMemoryInformation"));
	}
	if (HMODULE k32 = GetModuleHandleW(L"kernel32.dll")) {
		if (apis.query_vm_info == nullptr) {
			apis.query_vm_info = reinterpret_cast<QueryVirtualMemoryInfoFn>(
			    GetProcAddress(k32, "QueryVirtualMemoryInformation"));
		}
		apis.mapped_filename = reinterpret_cast<GetMappedFileNameWFn>(
		    GetProcAddress(k32, "K32GetMappedFileNameW"));
		apis.get_mem_info = reinterpret_cast<GetProcessMemoryInfoFn>(
		    GetProcAddress(k32, "K32GetProcessMemoryInfo"));
		apis.empty_ws =
		    reinterpret_cast<EmptyWorkingSetFn>(GetProcAddress(k32, "K32EmptyWorkingSet"));
	}
	if (apis.mapped_filename == nullptr || apis.get_mem_info == nullptr || apis.empty_ws == nullptr) {
		if (HMODULE psapi = LoadLibraryW(L"psapi.dll")) {
			if (apis.mapped_filename == nullptr) {
				apis.mapped_filename = reinterpret_cast<GetMappedFileNameWFn>(
				    GetProcAddress(psapi, "GetMappedFileNameW"));
			}
			if (apis.get_mem_info == nullptr) {
				apis.get_mem_info = reinterpret_cast<GetProcessMemoryInfoFn>(
				    GetProcAddress(psapi, "GetProcessMemoryInfo"));
			}
			if (apis.empty_ws == nullptr) {
				apis.empty_ws =
				    reinterpret_cast<EmptyWorkingSetFn>(GetProcAddress(psapi, "EmptyWorkingSet"));
			}
		}
	}
	return apis;
}

size_t MaybeTrimWarmupWorkingSetOnce(const TrimApis& apis) noexcept {
	if (apis.get_mem_info == nullptr || apis.empty_ws == nullptr) {
		return 0;
	}
	static std::atomic<bool> s_ws_trimmed {false};
	if (s_ws_trimmed.load(std::memory_order_acquire)) {
		return 0;
	}
	// Respect KYTY_DRIVER_CACHE_WARM=0 to avoid aggressive working-set drops; in auto mode
	// only trigger the full EmptyWorkingSet sweep when physical RAM headroom is constrained.
	if (const char* warm_env = std::getenv("KYTY_DRIVER_CACHE_WARM");
	    warm_env != nullptr && std::strcmp(warm_env, "0") == 0) {
		return 0;
	}
	MEMORYSTATUSEX sys_mem {};
	sys_mem.dwLength = sizeof(sys_mem);
	if (GlobalMemoryStatusEx(&sys_mem) != 0 &&
	    sys_mem.ullAvailPhys >= 6ull * 1024 * 1024 * 1024) {
		return 0;
	}
	const HANDLE            proc = GetCurrentProcess();
	ProcessMemoryCountersEx before {};
	before.cb = sizeof(before);
	if (apis.get_mem_info(proc, &before, before.cb) == 0) {
		return 0;
	}
	constexpr SIZE_T kMinFileBackedBloat = 2ull * 1024 * 1024 * 1024;
	if (before.WorkingSetSize <= before.PrivateUsage ||
	    (before.WorkingSetSize - before.PrivateUsage) < kMinFileBackedBloat ||
	    before.PrivateUsage > (before.WorkingSetSize / 4u)) {
		return 0;
	}
	if (s_ws_trimmed.exchange(true, std::memory_order_acq_rel)) {
		return 0;
	}
	if (apis.empty_ws(proc) == 0) {
		return 0;
	}
	ProcessMemoryCountersEx after {};
	after.cb = sizeof(after);
	if (apis.get_mem_info(proc, &after, after.cb) == 0 ||
	    before.WorkingSetSize <= after.WorkingSetSize) {
		return 0;
	}
	const size_t freed = static_cast<size_t>(before.WorkingSetSize - after.WorkingSetSize);
	Log::WriteToConsoleAndLog(fmt::format(
	    "GPU: warmup one-shot working-set trim freed {:.1f} MiB of clean file-backed pages\n",
	    static_cast<double>(freed) / (1024.0 * 1024.0)));
	return freed;
}

std::wstring ResolveCachePrefixNt(const std::wstring& dir) {
	HANDLE handle = CreateFileW(dir.c_str(), 0,
	                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
	                            OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
	if (handle == INVALID_HANDLE_VALUE) {
		return {};
	}
	wchar_t     buf[1024] {};
	const DWORD len =
	    GetFinalPathNameByHandleW(handle, buf, static_cast<DWORD>(std::size(buf)), VOLUME_NAME_NT);
	CloseHandle(handle);
	if (len == 0 || len >= std::size(buf)) {
		return {};
	}
	std::wstring lower(buf, len);
	while (!lower.empty() && lower.back() == L'\\') {
		lower.pop_back();
	}
	for (auto& ch: lower) {
		ch = static_cast<wchar_t>(std::towlower(ch));
	}
	constexpr std::wstring_view kDevicePrefix = L"\\device\\";
	if (!lower.starts_with(kDevicePrefix)) {
		return {};
	}
	// Require at least volume + one subdirectory so a bare volume root is never matched.
	const auto rest = std::wstring_view(lower).substr(kDevicePrefix.size());
	if (rest.find(L'\\') == std::wstring_view::npos) {
		return {};
	}
	lower.push_back(L'\\');
	return lower;
}

const std::vector<std::wstring>& GetResolvedNvidiaCachePrefixes() {
	static const std::vector<std::wstring> prefixes = [] {
		std::vector<std::wstring> out;
		wchar_t                   local_app[MAX_PATH] {};
		const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", local_app, MAX_PATH);
		if (len == 0 || len >= MAX_PATH) {
			return out;
		}
		const std::wstring base(local_app, len);
		for (const wchar_t* sub: {L"\\NVIDIA\\GLCache", L"\\NVIDIA\\NV_Cache", L"\\NVIDIA\\DXCache"}) {
			auto resolved = ResolveCachePrefixNt(base + sub);
			if (!resolved.empty() &&
			    std::find(out.begin(), out.end(), resolved) == out.end()) {
				out.push_back(std::move(resolved));
			}
		}
		return out;
	}();
	return prefixes;
}

bool IsNvidiaShaderCachePath(const wchar_t* path, DWORD len) {
	if (path == nullptr || len == 0) {
		return false;
	}
	std::wstring lower(path, len);
	for (auto& ch: lower) {
		ch = static_cast<wchar_t>(std::towlower(ch));
	}
	if (lower.find(L"\\nvidia\\glcache\\") != std::wstring::npos ||
	    lower.find(L"\\nvidia\\nv_cache\\") != std::wstring::npos ||
	    lower.find(L"\\nvidia\\dxcache\\") != std::wstring::npos) {
		return true;
	}
	for (const auto& prefix: GetResolvedNvidiaCachePrefixes()) {
		if (lower.starts_with(prefix)) {
			return true;
		}
	}
	return false;
}

bool HasPhysicalRamPressure() noexcept {
	MEMORYSTATUSEX mem {};
	mem.dwLength = sizeof(mem);
	if (GlobalMemoryStatusEx(&mem) == 0) {
		return false;
	}
	return mem.ullAvailPhys < kPressureRamFloorBytes &&
	       mem.ullAvailPageFile >= kPressureRamFloorBytes;
}

size_t TrimNvidiaCacheRegions(const TrimApis& apis, const std::stop_token& stop) {
	const HANDLE             proc        = GetCurrentProcess();
	uintptr_t                addr        = 0;
	size_t                   trimmed     = 0;
	MEMORY_BASIC_INFORMATION mbi {};
	wchar_t                  path_buf[1024] {};

	while (!stop.stop_requested() &&
	       VirtualQueryEx(proc, reinterpret_cast<LPCVOID>(addr), &mbi, sizeof(mbi)) == sizeof(mbi)) {
		const uintptr_t base = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
		const uintptr_t next = base + mbi.RegionSize;
		if (next <= addr) {
			break;
		}
		addr = next;

		constexpr DWORD kSkipProtect = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
		                               PAGE_EXECUTE_WRITECOPY | PAGE_GUARD | PAGE_NOACCESS;
		if (mbi.State != MEM_COMMIT || mbi.Type != MEM_MAPPED || mbi.RegionSize < kMinRegionBytes ||
		    (mbi.Protect & kSkipProtect) != 0) {
			continue;
		}

		const DWORD name_len =
		    apis.mapped_filename(proc, mbi.BaseAddress, path_buf,
		                         static_cast<DWORD>(std::size(path_buf) - 1));
		if (name_len == 0 || !IsNvidiaShaderCachePath(path_buf, name_len)) {
			continue;
		}

		WIN32_MEMORY_REGION_INFORMATION reg_info {};
		SIZE_T                          ret_len = 0;
		if (apis.query_vm_info(proc, mbi.BaseAddress, MemoryRegionInfo, &reg_info, sizeof(reg_info),
		                       &ret_len) == 0 ||
		    reg_info.MappedDataFile == 0) {
			continue;
		}

		size_t offset = 0;
		while (!stop.stop_requested() && offset < mbi.RegionSize) {
			const size_t chunk = std::min(kTrimChunkBytes, mbi.RegionSize - offset);
			(void)VirtualUnlock(reinterpret_cast<uint8_t*>(mbi.BaseAddress) + offset, chunk);
			offset += chunk;
			trimmed += chunk;
		}
	}
	return trimmed;
}
#endif

} // namespace

DriverCacheTrimmer::~DriverCacheTrimmer() {
	Stop();
}

DriverCacheTrimmer::ScopedProbeGuard::ScopedProbeGuard() noexcept {
	g_probe_active.fetch_add(1, std::memory_order_acq_rel);
}

DriverCacheTrimmer::ScopedProbeGuard::~ScopedProbeGuard() noexcept {
	g_probe_active.fetch_sub(1, std::memory_order_acq_rel);
}

void DriverCacheTrimmer::NotifyPipelineCompiled() noexcept {
	g_compile_epoch.fetch_add(1, std::memory_order_relaxed);
	g_wake_cv.notify_all();
}

void DriverCacheTrimmer::NotifyPressureOrLongWait() noexcept {
	g_pressure_wake.store(true, std::memory_order_release);
	g_wake_cv.notify_all();
}

size_t DriverCacheTrimmer::TrimNowForWarmup() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const char* env = std::getenv("KYTY_DRIVER_CACHE_TRIM");
	if (env != nullptr && std::strcmp(env, "0") == 0) {
		return 0;
	}
	const auto apis = ResolveTrimApis();
	if (apis.query_vm_info == nullptr || apis.mapped_filename == nullptr) {
		return 0;
	}
	const std::stop_token no_stop;
	size_t                trimmed = TrimNvidiaCacheRegions(apis, no_stop);
	if (trimmed >= kTrimChunkBytes) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: warmup trimmed {:.1f} MiB of cold NVIDIA shader cache from working set\n",
		    static_cast<double>(trimmed) / (1024.0 * 1024.0)));
	}
	trimmed += MaybeTrimWarmupWorkingSetOnce(apis);
	return trimmed;
#else
	return 0;
#endif
}

void DriverCacheTrimmer::Start(uint32_t vendor_id) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (vendor_id != kNvidiaVendorId) {
		return;
	}
	const char* env = std::getenv("KYTY_DRIVER_CACHE_TRIM");
	if (env != nullptr && std::strcmp(env, "0") == 0) {
		return;
	}
	Stop();
	m_thread = std::jthread([](std::stop_token stop) {
		(void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
		Common::Thread::BindBackgroundToEfficiencyCores();

		const auto apis = ResolveTrimApis();
		if (apis.query_vm_info == nullptr || apis.mapped_filename == nullptr) {
			return;
		}
		// Resolve relocated junction/symlink cache prefixes once at startup.
		(void)GetResolvedNvidiaCachePrefixes();

		uint32_t       scheduled_done    = 0;
		bool           startup_trim_done = false;
		bool           prev_low_ram      = false;
		uint64_t       last_seen_epoch   = g_compile_epoch.load(std::memory_order_relaxed);
		uint64_t       last_trim_epoch   = last_seen_epoch;
		auto           start_time        = std::chrono::steady_clock::now();
		auto           last_epoch_time   = start_time;
		auto           next_scheduled    = start_time + kScheduledInterval;
		auto           last_burst_trim   = start_time - kMinBurstTrimGap;
		auto           last_press_trim   = start_time - kMinPressureTrimGap;

		std::unique_lock lock(g_wake_mutex);
		while (!stop.stop_requested()) {
			g_wake_cv.wait_for(lock, stop, kPollSlice, [&] {
				return g_pressure_wake.load(std::memory_order_acquire) ||
				       g_compile_epoch.load(std::memory_order_relaxed) != last_seen_epoch;
			});
			if (stop.stop_requested()) {
				break;
			}

			const auto     now   = std::chrono::steady_clock::now();
			const uint64_t epoch = g_compile_epoch.load(std::memory_order_relaxed);
			if (epoch != last_seen_epoch) {
				last_seen_epoch = epoch;
				last_epoch_time = now;
			}

			const bool pressure_now = HasPhysicalRamPressure();
			const bool two_low_ram  = prev_low_ram && pressure_now;
			prev_low_ram            = pressure_now;

			bool do_trim = false;
			if (!startup_trim_done && (now - start_time) >= kStartupSettleDelay) {
				startup_trim_done = true;
				do_trim           = true;
			} else if (g_pressure_wake.exchange(false, std::memory_order_acq_rel) &&
			           (now - last_press_trim) >= kMinPressureTrimGap) {
				last_press_trim = now;
				do_trim         = true;
			} else if (two_low_ram && (now - last_press_trim) >= kMinPressureTrimGap) {
				last_press_trim = now;
				do_trim         = true;
			} else if (scheduled_done < kMaxScheduledLooks && now >= next_scheduled) {
				++scheduled_done;
				next_scheduled = now + kScheduledInterval;
				do_trim        = true;
			} else if (epoch != last_trim_epoch && (now - last_epoch_time) >= kBurstDebounceQuiet &&
			           (now - last_burst_trim) >= kMinBurstTrimGap) {
				last_burst_trim = now;
				do_trim         = true;
			}

			if (do_trim && g_probe_active.load(std::memory_order_acquire) == 0) {
				last_trim_epoch = epoch;
				lock.unlock();
				const size_t trimmed = TrimNvidiaCacheRegions(apis, stop);
				if (trimmed >= kTrimChunkBytes) {
					Log::WriteToConsoleAndLog(fmt::format(
					    "GPU: trimmed {:.1f} MiB of cold NVIDIA shader cache from working set\n",
					    static_cast<double>(trimmed) / (1024.0 * 1024.0)));
				}
				lock.lock();
			}
		}
	});
#else
	(void)vendor_id;
#endif
}

void DriverCacheTrimmer::Stop() {
	m_thread = {};
}

} // namespace Libs::Graphics
