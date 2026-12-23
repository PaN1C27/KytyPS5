#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/aftermath.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <mutex>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace Libs::Graphics {

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	if (device_checkpoints_enabled) {
		m_device_checkpoints = std::make_unique<DeviceCheckpoint[]>(DEVICE_CHECKPOINT_RING_SIZE);
		m_device_checkpoint_next.store(0, std::memory_order_relaxed);
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	TrimImagePool(0);
	InvalidateMemoryBudgetCache();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::InvalidateMemoryBudgetCache() const noexcept {
	std::lock_guard lock(m_budget_cache_mutex);
	m_cached_budgets_at = {};
}

void GraphicContext::ReadCachedHeapBudgets(VmaBudget (&out)[VK_MAX_MEMORY_HEAPS],
                                           bool force_refresh) const {
	std::lock_guard lock(m_budget_cache_mutex);
	const auto      now = std::chrono::steady_clock::now();
	if (force_refresh || m_cached_budgets_at == std::chrono::steady_clock::time_point {} ||
	    (now - m_cached_budgets_at) >= kBudgetCacheTtl) {
		std::memset(m_cached_budgets, 0, sizeof(m_cached_budgets));
		vmaGetHeapBudgets(allocator, m_cached_budgets);
		m_cached_budgets_at = now;
	}
	std::memcpy(out, m_cached_budgets, sizeof(out));
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	ReadCachedHeapBudgets(budgets, true);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

void GraphicContext::RecordDeviceCheckpoint(vk::CommandBuffer       cmd,
                                            const DeviceCheckpoint& checkpoint) {
	if (!device_checkpoints_enabled || cmd == nullptr || !m_device_checkpoints ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdSetCheckpointNV == nullptr) {
		return;
	}
	const uint64_t seq = m_device_checkpoint_next.fetch_add(1, std::memory_order_relaxed);
	m_device_checkpoints[seq % DEVICE_CHECKPOINT_RING_SIZE] = checkpoint;
	cmd.setCheckpointNV(reinterpret_cast<const void*>(static_cast<uintptr_t>(seq + 1)));
}

void GraphicContext::LogDeviceFaultInfo() {
	static std::mutex fault_log_mutex;
	std::lock_guard   fault_log_guard(fault_log_mutex);
	if (m_fault_logged.exchange(true, std::memory_order_acq_rel)) {
		return;
	}
	Log::EnterDirectMode();
	struct AftermathWaitGuard {
		~AftermathWaitGuard() { Aftermath::WaitForCrashDump(); }
	} aftermath_guard;

	if (device_fault_enabled && device != nullptr &&
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceFaultInfoEXT != nullptr) {
		vk::DeviceFaultCountsEXT counts {};
		const auto               count_res = device.getFaultInfoEXT(&counts, nullptr);
		if (count_res != vk::Result::eSuccess && count_res != vk::Result::eIncomplete) {
			Log::WriteToConsoleAndLog(fmt::format("Vulkan device fault query failed: {}\n",
			                                      vk::to_string(count_res)));
		} else {
			counts.vendorBinarySize = 0;
			std::vector<vk::DeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
			std::vector<vk::DeviceFaultVendorInfoEXT>  vendors(counts.vendorInfoCount);
			vk::DeviceFaultInfoEXT                     info {};
			info.pAddressInfos     = addresses.empty() ? nullptr : addresses.data();
			info.pVendorInfos      = vendors.empty() ? nullptr : vendors.data();
			info.pVendorBinaryData = nullptr;

			const auto info_res = device.getFaultInfoEXT(&counts, &info);
			if (info_res != vk::Result::eSuccess && info_res != vk::Result::eIncomplete) {
				Log::WriteToConsoleAndLog(fmt::format("Vulkan device fault read failed: {}\n",
				                                      vk::to_string(info_res)));
			} else {
				const auto safe_str = [](const auto& arr) -> std::string {
					const size_t len = strnlen(arr.data(), arr.size());
					return std::string(arr.data(), len);
				};
				Log::WriteToConsoleAndLog(
				    fmt::format("Vulkan device fault: description='{}' addresses={} vendors={}\n",
				                safe_str(info.description), counts.addressInfoCount,
				                counts.vendorInfoCount));
				for (uint32_t i = 0; i < counts.addressInfoCount && i < addresses.size(); ++i) {
					const auto& addr = addresses[i];
					Log::WriteToConsoleAndLog(fmt::format(
					    "  fault address[{}]: type={} addr=0x{:016x} precision=0x{:x}\n", i,
					    vk::to_string(addr.addressType), static_cast<uint64_t>(addr.reportedAddress),
					    static_cast<uint64_t>(addr.addressPrecision)));
				}
				for (uint32_t i = 0; i < counts.vendorInfoCount && i < vendors.size(); ++i) {
					const auto& vendor = vendors[i];
					Log::WriteToConsoleAndLog(fmt::format(
					    "  fault vendor[{}]: code=0x{:016x} data=0x{:016x} desc='{}'\n", i,
					    vendor.vendorFaultCode, vendor.vendorFaultData,
					    safe_str(vendor.description)));
				}
			}
		}
	}

	if (!device_checkpoints_enabled || queue == nullptr || !m_device_checkpoints) {
		return;
	}

	const auto kind_name = [](DeviceCheckpointKind kind) -> const char* {
		switch (kind) {
			case DeviceCheckpointKind::ComputeDirect: return "ComputeDirect";
			case DeviceCheckpointKind::ComputeIndirect: return "ComputeIndirect";
			case DeviceCheckpointKind::Draw: return "Draw";
			case DeviceCheckpointKind::RayTracing: return "RayTracing";
			case DeviceCheckpointKind::Submit: return "Submit";
			case DeviceCheckpointKind::None:
			default: return "None";
		}
	};

	const auto format_checkpoint = [&](uint64_t seq) -> std::string {
		const auto& cp = m_device_checkpoints[seq % DEVICE_CHECKPOINT_RING_SIZE];
		return fmt::format("seq={} tick={} kind={} primary=0x{:016x} secondary=0x{:016x} "
		                   "args=({},{},{})",
		                   seq, cp.tick, kind_name(cp.kind), cp.primary_hash, cp.secondary_hash,
		                   cp.arg0, cp.arg1, cp.arg2);
	};

	Common::LockGuard lock(queue_mutex);
	const uint64_t    head = m_device_checkpoint_next.load(std::memory_order_acquire);
	const uint64_t    tail =
	    head > DEVICE_CHECKPOINT_RING_SIZE ? head - DEVICE_CHECKPOINT_RING_SIZE : 0;

	struct ReportedCheckpoint {
		std::string stage;
		const void* marker = nullptr;
	};
	std::vector<ReportedCheckpoint> reported;
	if (VULKAN_HPP_DEFAULT_DISPATCHER.vkGetQueueCheckpointData2NV != nullptr) {
		uint32_t count = 0;
		queue.getCheckpointData2NV(&count, nullptr);
		std::vector<vk::CheckpointData2NV> data(count);
		if (count > 0) {
			queue.getCheckpointData2NV(&count, data.data());
		}
		reported.reserve(count);
		for (uint32_t i = 0; i < count && i < data.size(); ++i) {
			reported.push_back(
			    {vk::to_string(data[i].stage), data[i].pCheckpointMarker});
		}
	} else if (VULKAN_HPP_DEFAULT_DISPATCHER.vkGetQueueCheckpointDataNV != nullptr) {
		uint32_t count = 0;
		queue.getCheckpointDataNV(&count, nullptr);
		std::vector<vk::CheckpointDataNV> data(count);
		if (count > 0) {
			queue.getCheckpointDataNV(&count, data.data());
		}
		reported.reserve(count);
		for (uint32_t i = 0; i < count && i < data.size(); ++i) {
			reported.push_back(
			    {vk::to_string(data[i].stage), data[i].pCheckpointMarker});
		}
	} else {
		return;
	}

	Log::WriteToConsoleAndLog(fmt::format(
	    "Vulkan queue checkpoints: count={} recorded_seq=[{}, {})\n", reported.size(), tail, head));

	bool     has_valid = false;
	uint64_t min_seq   = UINT64_MAX;
	uint64_t max_seq   = 0;
	for (size_t i = 0; i < reported.size(); ++i) {
		const auto raw = reinterpret_cast<uintptr_t>(reported[i].marker);
		if (raw > 0) {
			const uint64_t seq = static_cast<uint64_t>(raw - 1);
			if (seq >= tail && seq < head) {
				has_valid = true;
				min_seq   = std::min(min_seq, seq);
				max_seq   = std::max(max_seq, seq);
				Log::WriteToConsoleAndLog(fmt::format("  checkpoint[{}]: stage={} marker=0x{:x} {}\n",
				                                      i, reported[i].stage,
				                                      static_cast<uint64_t>(raw),
				                                      format_checkpoint(seq)));
				continue;
			}
		}
		Log::WriteToConsoleAndLog(fmt::format("  checkpoint[{}]: stage={} marker=0x{:x} (out of range)\n",
		                                      i, reported[i].stage, static_cast<uint64_t>(raw)));
	}

	if (has_valid) {
		const uint64_t win_begin = std::max(tail, min_seq > 48 ? min_seq - 48 : uint64_t {0});
		const uint64_t win_end   = std::min(head, std::min(max_seq + 4, win_begin + 64));
		Log::WriteToConsoleAndLog(fmt::format("  checkpoint window [{}, {}):\n", win_begin, win_end));
		for (uint64_t seq = win_begin; seq < win_end; ++seq) {
			Log::WriteToConsoleAndLog(fmt::format("    {}\n", format_checkpoint(seq)));
		}
	} else if (head > tail) {
		const uint64_t win_begin = std::max(tail, head > 16 ? head - 16 : uint64_t {0});
		Log::WriteToConsoleAndLog(
		    fmt::format("  recent checkpoints [{}, {}):\n", win_begin, head));
		for (uint64_t seq = win_begin; seq < head; ++seq) {
			Log::WriteToConsoleAndLog(fmt::format("    {}\n", format_checkpoint(seq)));
		}
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	ReadCachedHeapBudgets(budgets, false);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	ReadCachedHeapBudgets(budgets, false);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	ReadCachedHeapBudgets(budgets, false);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

void GraphicContext::TrimImagePool(uint64_t target_bytes) {
	if (allocator == nullptr) {
		return;
	}
	std::vector<PooledImage> to_destroy;
	{
		std::lock_guard lock(m_image_pool_mutex);
		if (target_bytes == 0) {
			to_destroy.swap(m_image_pool);
			m_image_pool_bytes = 0;
		} else if (m_image_pool_bytes > target_bytes) {
			size_t erase_count = 0;
			while (erase_count < m_image_pool.size() && m_image_pool_bytes > target_bytes) {
				m_image_pool_bytes -= m_image_pool[erase_count].bytes;
				to_destroy.push_back(m_image_pool[erase_count]);
				++erase_count;
			}
			m_image_pool.erase(m_image_pool.begin(),
			                   m_image_pool.begin() + static_cast<ptrdiff_t>(erase_count));
		}
	}
	for (const auto& entry: to_destroy) {
		vmaDestroyImage(allocator, entry.image, entry.allocation);
	}
	if (!to_destroy.empty()) {
		InvalidateMemoryBudgetCache();
	}
}

void GraphicContext::TrimImagePoolForSystemMemoryPressure() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	uint64_t pooled = 0;
	{
		std::lock_guard lock(m_image_pool_mutex);
		pooled = m_image_pool_bytes;
	}
	if (pooled == 0) {
		return;
	}
	MEMORYSTATUSEX mem {};
	mem.dwLength = sizeof(mem);
	if (GlobalMemoryStatusEx(&mem) == 0) {
		return;
	}
	constexpr DWORDLONG kHardFloorBytes = 1ull * 1024 * 1024 * 1024;
	constexpr DWORDLONG kSoftFloorBytes = 2ull * 1024 * 1024 * 1024;
	if (mem.ullAvailPhys < kHardFloorBytes) {
		TrimImagePool(0);
	} else if (mem.ullAvailPhys < kSoftFloorBytes) {
		TrimImagePool(pooled / 2);
	}
#endif
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	const bool eligible = image_info.pNext == nullptr &&
	                      image_info.sharingMode == vk::SharingMode::eExclusive &&
	                      image_info.initialLayout == vk::ImageLayout::eUndefined &&
	                      image_info.tiling == vk::ImageTiling::eOptimal;
	if (eligible) {
		const ImagePoolKey key {
		    .format     = image_info.format,
		    .image_type = image_info.imageType,
		    .extent     = image_info.extent,
		    .mip_levels = image_info.mipLevels,
		    .layers     = image_info.arrayLayers,
		    .samples    = static_cast<uint32_t>(image_info.samples),
		    .usage      = image_info.usage,
		    .flags      = image_info.flags,
		    .tiling     = image_info.tiling,
		};
		std::lock_guard lock(m_image_pool_mutex);
		for (size_t i = m_image_pool.size(); i-- > 0;) {
			if (m_image_pool[i].key == key) {
				const auto entry = m_image_pool[i];
				m_image_pool_bytes -= entry.bytes;
				m_image_pool.erase(m_image_pool.begin() + static_cast<ptrdiff_t>(i));
				image.image      = entry.image;
				image.allocation = entry.allocation;
				image.format     = image_info.format;
				image.image_type = image_info.imageType;
				image.extent     = image_info.extent;
				image.layers     = image_info.arrayLayers;
				image.mip_levels = image_info.mipLevels;
				image.samples    = static_cast<uint32_t>(image_info.samples);
				image.usage      = image_info.usage;
				image.flags      = image_info.flags;
				image.state      = {.layout = image_info.initialLayout};
				image.subresource_states.clear();
				image.poolable   = true;
				return true;
			}
		}
	}

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

	vk::Image::CType native_image = VK_NULL_HANDLE;
	auto             result       = static_cast<vk::Result>(
	    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
	                   &alloc_info, &native_image, &image.allocation, nullptr));
	if (result != vk::Result::eSuccess) {
		TrimImagePool(0);
		InvalidateMemoryBudgetCache();
		image.allocation = nullptr;
		native_image     = VK_NULL_HANDLE;
		result           = static_cast<vk::Result>(vmaCreateImage(
		    allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info), &alloc_info,
		    &native_image, &image.allocation, nullptr));
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}

	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = image_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.subresource_states.clear();
	image.poolable   = eligible;

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	if (image.poolable) {
		VmaAllocationInfo alloc_info {};
		vmaGetAllocationInfo(allocator, image.allocation, &alloc_info);
		const uint64_t bytes = alloc_info.size;
		if (bytes > 0 && bytes <= kMaxPooledImageBytes / 2) {
			const ImagePoolKey key {
			    .format     = image.format,
			    .image_type = image.image_type,
			    .extent     = image.extent,
			    .mip_levels = image.mip_levels,
			    .layers     = image.layers,
			    .samples    = image.samples,
			    .usage      = image.usage,
			    .flags      = image.flags,
			    .tiling     = vk::ImageTiling::eOptimal,
			};
			std::vector<PooledImage> evicted;
			{
				std::lock_guard lock(m_image_pool_mutex);
				size_t          erase_count = 0;
				while (erase_count < m_image_pool.size() &&
				       (m_image_pool.size() - erase_count >= kMaxPooledImages ||
				        m_image_pool_bytes + bytes > kMaxPooledImageBytes)) {
					m_image_pool_bytes -= m_image_pool[erase_count].bytes;
					evicted.push_back(m_image_pool[erase_count]);
					++erase_count;
				}
				if (erase_count != 0) {
					m_image_pool.erase(m_image_pool.begin(),
					                   m_image_pool.begin() + static_cast<ptrdiff_t>(erase_count));
				}
				m_image_pool.push_back({key, image.image, image.allocation, bytes});
				m_image_pool_bytes += bytes;
			}
			image.image      = nullptr;
			image.allocation = nullptr;
			image.poolable   = false;
			for (const auto& entry: evicted) {
				vmaDestroyImage(allocator, entry.image, entry.allocation);
			}
			return;
		}
	}

	vmaDestroyImage(allocator, image.image, image.allocation);
	image.image      = nullptr;
	image.allocation = nullptr;
	image.poolable   = false;
}

} // namespace Libs::Graphics
