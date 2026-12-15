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
#endif

namespace Libs::Graphics {

namespace {

std::atomic<uint64_t> g_compile_epoch {0};

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
constexpr uint32_t kNvidiaVendorId         = 0x10DEu;
constexpr size_t   kMinRegionBytes         = 4ull * 1024 * 1024;
constexpr size_t   kTrimChunkBytes         = 64ull * 1024 * 1024;
constexpr uint32_t kMaxScheduledLooks      = 5;
constexpr auto     kScheduledInterval      = std::chrono::seconds(60);
constexpr auto     kBurstDebounceQuiet     = std::chrono::seconds(10);
constexpr auto     kMinBurstTrimGap        = std::chrono::seconds(30);
constexpr auto     kPollSlice              = std::chrono::seconds(2);

using QueryVirtualMemoryInfoFn = BOOL(WINAPI*)(HANDLE, const void*, WIN32_MEMORY_INFORMATION_CLASS,
                                               PVOID, SIZE_T, PSIZE_T);
using GetMappedFileNameWFn     = DWORD(WINAPI*)(HANDLE, LPVOID, LPWSTR, DWORD);

struct TrimApis {
	QueryVirtualMemoryInfoFn query_vm_info   = nullptr;
	GetMappedFileNameWFn     mapped_filename = nullptr;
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
	}
	if (apis.mapped_filename == nullptr) {
		if (HMODULE psapi = LoadLibraryW(L"psapi.dll")) {
			apis.mapped_filename =
			    reinterpret_cast<GetMappedFileNameWFn>(GetProcAddress(psapi, "GetMappedFileNameW"));
		}
	}
	return apis;
}

bool IsNvidiaShaderCachePath(const wchar_t* path, DWORD len) {
	if (path == nullptr || len == 0) {
		return false;
	}
	std::wstring lower(path, len);
	for (auto& ch: lower) {
		ch = static_cast<wchar_t>(std::towlower(ch));
	}
	return lower.find(L"\\nvidia\\glcache\\") != std::wstring::npos ||
	       lower.find(L"\\nvidia\\nv_cache\\") != std::wstring::npos;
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

void DriverCacheTrimmer::NotifyPipelineCompiled() noexcept {
	g_compile_epoch.fetch_add(1, std::memory_order_relaxed);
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

		std::mutex                  wait_mutex;
		std::condition_variable_any wait_cv;
		uint32_t                    scheduled_done  = 0;
		uint64_t                    last_seen_epoch = g_compile_epoch.load(std::memory_order_relaxed);
		uint64_t                    last_trim_epoch = last_seen_epoch;
		auto                        last_epoch_time = std::chrono::steady_clock::now();
		auto                        next_scheduled  = last_epoch_time + kScheduledInterval;
		auto                        last_burst_trim =
		    last_epoch_time - kMinBurstTrimGap; // Allow first burst trim immediately after debounce.

		std::unique_lock lock(wait_mutex);
		while (!stop.stop_requested()) {
			wait_cv.wait_for(lock, stop, kPollSlice, [] { return false; });
			if (stop.stop_requested()) {
				break;
			}

			const auto     now   = std::chrono::steady_clock::now();
			const uint64_t epoch = g_compile_epoch.load(std::memory_order_relaxed);
			if (epoch != last_seen_epoch) {
				last_seen_epoch = epoch;
				last_epoch_time = now;
			}

			bool do_trim = false;
			if (scheduled_done < kMaxScheduledLooks && now >= next_scheduled) {
				++scheduled_done;
				next_scheduled = now + kScheduledInterval;
				do_trim        = true;
			} else if (epoch != last_trim_epoch && (now - last_epoch_time) >= kBurstDebounceQuiet &&
			           (now - last_burst_trim) >= kMinBurstTrimGap) {
				last_burst_trim = now;
				do_trim         = true;
			}

			if (do_trim) {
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
