#include "graphics/host_gpu/renderer/pipeline/pipelineCompilerGuard.h"

#include "common/logging/log.h"

#include <atomic>
#include <fmt/format.h>

#if defined(_MSC_VER) && KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace Libs::Graphics {

#if defined(_MSC_VER) && KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
namespace {

struct DriverCrashInfo {
	bool          caught     = false;
	unsigned long code       = 0;
	uintptr_t     fault_rip  = 0;
	uintptr_t     fault_addr = 0;
};

int FilterDriverCompilerException(unsigned long code, EXCEPTION_POINTERS* ep,
                                  DriverCrashInfo* out) noexcept {
	if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION &&
	    code != EXCEPTION_INT_DIVIDE_BY_ZERO) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	if (out != nullptr) {
		out->caught = true;
		out->code   = code;
		if (ep != nullptr && ep->ExceptionRecord != nullptr) {
			out->fault_rip = reinterpret_cast<uintptr_t>(ep->ExceptionRecord->ExceptionAddress);
			if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2) {
				out->fault_addr = static_cast<uintptr_t>(ep->ExceptionRecord->ExceptionInformation[1]);
			}
		}
	}
	return EXCEPTION_EXECUTE_HANDLER;
}

// Pure POD frames with zero C++ unwinding objects so SEH __try/__except compiles cleanly.
VkResult InvokeCreateGraphicsPipelinesSeh(PFN_vkCreateGraphicsPipelines       fn,
                                          VkDevice                            device,
                                          VkPipelineCache                     cache,
                                          const VkGraphicsPipelineCreateInfo* info,
                                          VkPipeline*                         out_pipeline,
                                          DriverCrashInfo*                    crash) noexcept {
	__try {
		return fn(device, cache, 1, info, nullptr, out_pipeline);
	} __except (FilterDriverCompilerException(GetExceptionCode(), GetExceptionInformation(), crash)) {
		*out_pipeline = VK_NULL_HANDLE;
		return VK_ERROR_UNKNOWN;
	}
}

VkResult InvokeCreateComputePipelinesSeh(PFN_vkCreateComputePipelines       fn,
                                         VkDevice                           device,
                                         VkPipelineCache                    cache,
                                         const VkComputePipelineCreateInfo* info,
                                         VkPipeline*                        out_pipeline,
                                         DriverCrashInfo*                   crash) noexcept {
	__try {
		return fn(device, cache, 1, info, nullptr, out_pipeline);
	} __except (FilterDriverCompilerException(GetExceptionCode(), GetExceptionInformation(), crash)) {
		*out_pipeline = VK_NULL_HANDLE;
		return VK_ERROR_UNKNOWN;
	}
}

void LogDriverCompilerCrash(const PipelineGuardContext& ctx, const DriverCrashInfo& crash) {
	static std::atomic<uint64_t> s_crash_count {0};
	const uint64_t               hit = s_crash_count.fetch_add(1, std::memory_order_relaxed) + 1;
	constexpr uint64_t           kFullLogLimit   = 8;
	constexpr uint64_t           kSummaryStride  = 64;
	if (hit > kFullLogLimit && ((hit - kFullLogLimit) % kSummaryStride) != 0) {
		return;
	}
	if (hit > kFullLogLimit) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "ERROR: Vulkan driver shader compiler crash rate-limited summary "
		    "(total_crashes={}, suppressed={}, latest_kind={}, exception=0x{:08x}, "
		    "stage_ids=[0x{:016x}, 0x{:016x}, 0x{:016x}, 0x{:016x}])\n",
		    hit, kSummaryStride - 1, ctx.kind != nullptr ? ctx.kind : "unknown", crash.code,
		    ctx.stage_ids[0], ctx.stage_ids[1], ctx.stage_ids[2], ctx.stage_ids[3]));
		return;
	}
	std::string module_desc = "unknown";
	if (crash.fault_rip != 0) {
		HMODULE mod = nullptr;
		if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
		                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		                       reinterpret_cast<LPCWSTR>(crash.fault_rip), &mod) != 0 &&
		    mod != nullptr) {
			wchar_t path[MAX_PATH] {};
			const DWORD len = GetModuleFileNameW(mod, path, MAX_PATH);
			std::string narrow;
			narrow.reserve(len);
			for (DWORD i = 0; i < len; ++i) {
				narrow.push_back(path[i] < 128 ? static_cast<char>(path[i]) : '?');
			}
			const auto slash = narrow.find_last_of("\\/");
			const auto base  = (slash != std::string::npos) ? narrow.substr(slash + 1) : narrow;
			const auto rva   = crash.fault_rip - reinterpret_cast<uintptr_t>(mod);
			module_desc      = fmt::format("{}+0x{:x}", base, rva);
		}
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "ERROR: Vulkan driver shader compiler crashed during {} pipeline creation "
	    "(exception=0x{:08x}, rip=0x{:x} [{}], fault_addr=0x{:x}, "
	    "stage_ids=[0x{:016x}, 0x{:016x}, 0x{:016x}, 0x{:016x}])\n",
	    ctx.kind != nullptr ? ctx.kind : "unknown", crash.code, crash.fault_rip, module_desc,
	    crash.fault_addr, ctx.stage_ids[0], ctx.stage_ids[1], ctx.stage_ids[2], ctx.stage_ids[3]));
}

} // namespace

vk::Result CreateGraphicsPipelineGuarded(vk::Device device, vk::PipelineCache driver_cache,
                                         const vk::GraphicsPipelineCreateInfo& info,
                                         vk::Pipeline*                         out_pipeline,
                                         const PipelineGuardContext&           ctx) {
	auto* fn = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateGraphicsPipelines;
	if (fn == nullptr) {
		return device.createGraphicsPipelines(driver_cache, 1, &info, nullptr, out_pipeline);
	}
	VkPipeline      raw_pipeline = VK_NULL_HANDLE;
	DriverCrashInfo crash {};
	const VkResult  raw = InvokeCreateGraphicsPipelinesSeh(
        fn, static_cast<VkDevice>(device), static_cast<VkPipelineCache>(driver_cache),
        reinterpret_cast<const VkGraphicsPipelineCreateInfo*>(&info), &raw_pipeline, &crash);
	*out_pipeline = vk::Pipeline(raw_pipeline);
	if (crash.caught) {
		LogDriverCompilerCrash(ctx, crash);
	}
	return static_cast<vk::Result>(raw);
}

vk::Result CreateComputePipelineGuarded(vk::Device device, vk::PipelineCache driver_cache,
                                        const vk::ComputePipelineCreateInfo& info,
                                        vk::Pipeline*                        out_pipeline,
                                        const PipelineGuardContext&          ctx) {
	auto* fn = VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateComputePipelines;
	if (fn == nullptr) {
		return device.createComputePipelines(driver_cache, 1, &info, nullptr, out_pipeline);
	}
	VkPipeline      raw_pipeline = VK_NULL_HANDLE;
	DriverCrashInfo crash {};
	const VkResult  raw = InvokeCreateComputePipelinesSeh(
        fn, static_cast<VkDevice>(device), static_cast<VkPipelineCache>(driver_cache),
        reinterpret_cast<const VkComputePipelineCreateInfo*>(&info), &raw_pipeline, &crash);
	*out_pipeline = vk::Pipeline(raw_pipeline);
	if (crash.caught) {
		LogDriverCompilerCrash(ctx, crash);
	}
	return static_cast<vk::Result>(raw);
}

#else

vk::Result CreateGraphicsPipelineGuarded(vk::Device device, vk::PipelineCache driver_cache,
                                         const vk::GraphicsPipelineCreateInfo& info,
                                         vk::Pipeline*                         out_pipeline,
                                         const PipelineGuardContext& /*ctx*/) {
	return device.createGraphicsPipelines(driver_cache, 1, &info, nullptr, out_pipeline);
}

vk::Result CreateComputePipelineGuarded(vk::Device device, vk::PipelineCache driver_cache,
                                        const vk::ComputePipelineCreateInfo& info,
                                        vk::Pipeline*                        out_pipeline,
                                        const PipelineGuardContext& /*ctx*/) {
	return device.createComputePipelines(driver_cache, 1, &info, nullptr, out_pipeline);
}

#endif

} // namespace Libs::Graphics
