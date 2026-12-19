#include "graphics/host_gpu/renderer/aftermath.h"

#include "common/common.h"
#include "common/logging/log.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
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

namespace Libs::Graphics::Aftermath {

namespace {

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
constexpr uint32_t kNvidiaVendorId                  = 0x10DEu;
constexpr uint32_t kAftermathWatchedApiVulkan       = 0x00000002u;
constexpr uint32_t kAftermathResultSuccess          = 1u;
constexpr uint32_t kAftermathCrashDumpStatusFinish  = 3u;
constexpr uint32_t kAftermathCrashDumpStatusFailed  = 4u;

using CrashDumpCb       = void(WINAPI*)(const void* dump_data, uint32_t dump_size, void* user_data);
using ShaderDebugInfoCb = void(WINAPI*)(const void* data, uint32_t size, void* user_data);
using DescriptionCb     = void(WINAPI*)(void* add_value_fn, void* user_data);
using ResolveMarkerCb   = void(WINAPI*)(const void* marker_data, uint32_t marker_size,
                                      void* user_data, void** resolved_data,
                                      uint32_t* resolved_size);

using EnableGpuCrashDumpsFn = uint32_t(WINAPI*)(uint32_t api_version, uint32_t watched_apis,
                                                uint32_t flags, CrashDumpCb crash_cb,
                                                ShaderDebugInfoCb shader_cb,
                                                DescriptionCb desc_cb, ResolveMarkerCb marker_cb,
                                                void* user_data);
using DisableGpuCrashDumpsFn = uint32_t(WINAPI*)();
using GetCrashDumpStatusFn   = uint32_t(WINAPI*)(uint32_t* out_status);

std::once_flag        g_init_once;
std::atomic<bool>     g_enabled {false};
std::atomic<bool>     g_dump_written {false};
std::atomic<bool>     g_wait_done {false};
std::atomic<uint32_t> g_dump_seq {0};
std::filesystem::path g_dump_dir;
GetCrashDumpStatusFn  g_get_status = nullptr;

void WINAPI OnGpuCrashDump(const void* dump_data, uint32_t dump_size, void* /*user_data*/) {
	if (dump_data == nullptr || dump_size == 0) {
		return;
	}
	const uint32_t seq  = g_dump_seq.fetch_add(1, std::memory_order_relaxed);
	const DWORD    pid  = GetCurrentProcessId();
	const auto     path = g_dump_dir / fmt::format("kyty_crash_{}_{}.nv-gpudmp", pid, seq);
	HANDLE         h    = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
	                                  CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (h != INVALID_HANDLE_VALUE) {
		DWORD written = 0;
		(void)WriteFile(h, dump_data, dump_size, &written, nullptr);
		CloseHandle(h);
		Log::WriteToConsoleAndLog(fmt::format(
		    "Aftermath: wrote GPU crash dump ({} bytes) to {}\n", written, path.string()));
		g_dump_written.store(true, std::memory_order_release);
	}
}

HMODULE LoadAftermathLibrary(const std::filesystem::path& dump_dir) {
	const auto in_dir = dump_dir / L"GFSDK_Aftermath_Lib.x64.dll";
	if (HMODULE mod = LoadLibraryW(in_dir.c_str())) {
		return mod;
	}
	return LoadLibraryW(L"GFSDK_Aftermath_Lib.x64.dll");
}
#endif

} // namespace

void InitializeBeforeDeviceCreate(uint32_t vendor_id) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (vendor_id != kNvidiaVendorId) {
		return;
	}
	const char* env = std::getenv("KYTY_AFTERMATH");
	if (env == nullptr || env[0] == '\0') {
		return;
	}
	std::call_once(g_init_once, [dir_str = std::string(env)] {
		g_dump_dir = std::filesystem::path(dir_str);
		std::error_code ec;
		std::filesystem::create_directories(g_dump_dir, ec);

		HMODULE mod = LoadAftermathLibrary(g_dump_dir);
		if (mod == nullptr) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "Aftermath: KYTY_AFTERMATH set ({}) but GFSDK_Aftermath_Lib.x64.dll not found\n",
			    dir_str));
			return;
		}
		auto enable_fn = reinterpret_cast<EnableGpuCrashDumpsFn>(
		    GetProcAddress(mod, "GFSDK_Aftermath_EnableGpuCrashDumps"));
		g_get_status = reinterpret_cast<GetCrashDumpStatusFn>(
		    GetProcAddress(mod, "GFSDK_Aftermath_GetCrashDumpStatus"));
		if (enable_fn == nullptr) {
			Log::WriteToConsoleAndLog(
			    "Aftermath: GFSDK_Aftermath_EnableGpuCrashDumps symbol not found\n");
			return;
		}

		// Try current and recent Aftermath SDK API version numbers.
		constexpr uint32_t kCandidateVersions[] = {0x00000218u, 0x00000216u, 0x00000215u,
		                                           0x00000214u, 0x00000213u};
		uint32_t           last_res             = 0;
		for (uint32_t ver: kCandidateVersions) {
			last_res = enable_fn(ver, kAftermathWatchedApiVulkan, 0, &OnGpuCrashDump, nullptr,
			                     nullptr, nullptr, nullptr);
			if (last_res == kAftermathResultSuccess) {
				g_enabled.store(true, std::memory_order_release);
				Log::WriteToConsoleAndLog(fmt::format(
				    "Aftermath: enabled Vulkan GPU crash dumps (api=0x{:x}, dir={})\n", ver,
				    dir_str));
				return;
			}
		}
		Log::WriteToConsoleAndLog(fmt::format(
		    "Aftermath: GFSDK_Aftermath_EnableGpuCrashDumps failed (last_result=0x{:08x})\n",
		    last_res));
	});
#else
	(void)vendor_id;
#endif
}

void WaitForCrashDump() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	if (!g_enabled.load(std::memory_order_acquire)) {
		return;
	}
	if (g_wait_done.exchange(true, std::memory_order_acq_rel)) {
		return;
	}
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
	while (std::chrono::steady_clock::now() < deadline) {
		if (g_dump_written.load(std::memory_order_acquire)) {
			break;
		}
		if (g_get_status != nullptr) {
			uint32_t status = 0;
			if (g_get_status(&status) == kAftermathResultSuccess &&
			    (status == kAftermathCrashDumpStatusFinish ||
			     status == kAftermathCrashDumpStatusFailed)) {
				break;
			}
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
	}
#endif
}

} // namespace Libs::Graphics::Aftermath
