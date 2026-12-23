#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/vulkanCommon.h" // IWYU pragma: export

#include <atomic>
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

struct VulkanImage;

inline constexpr uint32_t VULKAN_TARGET_API_VERSION = VK_API_VERSION_1_3;

struct GraphicContext {
	vk::Instance                       instance                              = nullptr;
	vk::DebugUtilsMessengerEXT         debug_messenger                       = nullptr;
	vk::PhysicalDevice                 physical_device                       = nullptr;
	vk::PhysicalDeviceProperties       physical_device_properties            = {};
	vk::PhysicalDeviceMemoryProperties physical_device_memory_properties     = {};
	vk::Device                         device                                = nullptr;
	VmaAllocator                       allocator                             = nullptr;
	bool                               memory_budget_ext_enabled             = false;
	bool                               compute_subgroup_size_control_enabled = false;
	bool                               shader_image_int64_atomics_enabled    = false;
	bool                               attachment_feedback_loop_enabled      = false;
	bool                               provoking_vertex_last_enabled         = false;
	bool                               maintenance8_enabled                  = false;
	bool                               robust_buffer_access_enabled          = false;
	bool                               ray_query_enabled                     = false;
	bool                               ray_traversal_primitive_culling_enabled = false;
	bool                               r8_srgb_views                         = false;
	bool                               r8g8_srgb_views                       = false;
	bool                               r4g4b4a4_render_targets               = false;
	bool                               conditional_rendering_enabled         = false;
	bool                               sampler_filter_minmax_enabled         = false;
	bool                               occlusion_queries_enabled             = false;
	bool                               occlusion_query_precise_enabled       = false;
	bool                               supports_block_texel_view              = false;
	bool                               draw_indirect_count_enabled           = false;
	bool                               device_fault_enabled                  = false;
	bool                               device_checkpoints_enabled            = false;
	bool                               low_latency2_enabled                  = false;

	enum class DeviceCheckpointKind : uint32_t {
		None = 0,
		ComputeDirect,
		ComputeIndirect,
		Draw,
		RayTracing,
		Submit,
	};

	struct DeviceCheckpoint {
		uint64_t             tick           = 0;
		uint64_t             primary_hash   = 0;
		uint64_t             secondary_hash = 0;
		DeviceCheckpointKind kind           = DeviceCheckpointKind::None;
		uint32_t             arg0           = 0;
		uint32_t             arg1           = 0;
		uint32_t             arg2           = 0;
	};
	static constexpr size_t DEVICE_CHECKPOINT_RING_SIZE = 4096;
	bool                                      mesh_shader_enabled                   = false;
	vk::PhysicalDeviceMeshShaderPropertiesEXT mesh_shader_properties                = {};
	uint32_t                           subgroup_size                         = 0;
	uint32_t                           min_subgroup_size                     = 0;
	uint32_t                           max_subgroup_size                     = 0;
	uint32_t                           max_push_descriptors                  = 0;
	uint32_t                           device_clock_period_ps                = 0;
	vk::DescriptorSetLayout            image_heap_layout                     = nullptr;
	Common::Mutex                      queue_mutex;
	uint32_t                           queue_family = static_cast<uint32_t>(-1);
	vk::Queue                          queue        = nullptr;

	[[nodiscard]] const vk::PhysicalDeviceProperties& GetPhysicalDeviceProperties() const {
		return physical_device_properties;
	}

	// Identifies NVIDIA Blackwell (RTX 50 / RTX PRO Blackwell) and Ada/Blackwell GPUs.
	[[nodiscard]] static bool IsNvidiaBlackwellDevice(uint32_t vendor_id, uint32_t device_id,
	                                                  std::string_view device_name) noexcept {
		if (vendor_id != 0x10DEu) {
			return false;
		}
		if (device_id >= 0x2B00u && device_id <= 0x2FFFu) {
			return true;
		}
		return device_name.find("RTX 50") != std::string_view::npos ||
		       device_name.find("Blackwell") != std::string_view::npos;
	}

	[[nodiscard]] static bool IsNvidiaAdaOrBlackwellDevice(uint32_t vendor_id, uint32_t device_id,
	                                                       std::string_view device_name) noexcept {
		if (vendor_id != 0x10DEu) {
			return false;
		}
		if (IsNvidiaBlackwellDevice(vendor_id, device_id, device_name)) {
			return true;
		}
		if (device_id >= 0x2600u && device_id <= 0x28FFu) {
			return true;
		}
		return device_name.find("RTX 40") != std::string_view::npos;
	}

	[[nodiscard]] bool IsNvidiaBlackwell() const noexcept {
		return IsNvidiaBlackwellDevice(physical_device_properties.vendorID,
		                               physical_device_properties.deviceID,
		                               physical_device_properties.deviceName.data());
	}

	[[nodiscard]] bool IsNvidiaAdaOrBlackwell() const noexcept {
		return IsNvidiaAdaOrBlackwellDevice(physical_device_properties.vendorID,
		                                    physical_device_properties.deviceID,
		                                    physical_device_properties.deviceName.data());
	}

	[[nodiscard]] vk::FormatProperties GetFormatProperties(vk::Format format) const {
		std::scoped_lock lock(m_format_properties_mutex);
		auto [it, inserted] = m_format_properties.try_emplace(format);
		if (inserted) {
			physical_device.getFormatProperties(format, &it->second);
		}
		return it->second;
	}

	// Sampled views of format filter linearly, as guest samplers may.
	[[nodiscard]] bool SamplesFiltered(vk::Format format) const {
		constexpr vk::FormatFeatureFlags features =
		    vk::FormatFeatureFlagBits::eSampledImage |
		    vk::FormatFeatureFlagBits::eSampledImageFilterLinear;
		return (GetFormatProperties(format).optimalTilingFeatures & features) == features;
	}

	[[nodiscard]] vk::Result GetImageFormatProperties(vk::Format format, vk::ImageType type,
	                                                  vk::ImageTiling            tiling,
	                                                  vk::ImageUsageFlags        usage,
	                                                  vk::ImageCreateFlags       flags,
	                                                  vk::ImageFormatProperties* properties) const {
		using Key = std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
		                       vk::ImageCreateFlags>;
		std::scoped_lock lock(m_image_format_properties_mutex);
		auto [it, inserted] =
		    m_image_format_properties.try_emplace(Key {format, type, tiling, usage, flags});
		if (inserted) {
			it->second.first = physical_device.getImageFormatProperties(format, type, tiling, usage,
			                                                            flags, &it->second.second);
		}
		if (properties != nullptr) {
			*properties = it->second.second;
		}
		return it->second.first;
	}

	[[nodiscard]] bool SupportsComputeWave64() const noexcept {
		return subgroup_size == 64u || compute_subgroup_size_control_enabled;
	}

	[[nodiscard]] vk::DeviceSize StorageMinAlignment() const {
		const auto alignment = physical_device_properties.limits.minStorageBufferOffsetAlignment;
		return alignment != 0 ? alignment : 1;
	}

	[[nodiscard]] bool CreateAllocator();
	void               DestroyAllocator();
	void               LogMemoryBudget() const;
	void               LogDeviceFaultInfo();
	void               RecordDeviceCheckpoint(vk::CommandBuffer cmd, const DeviceCheckpoint& checkpoint);
	[[nodiscard]] bool CanReportMemoryUsage() const noexcept { return memory_budget_ext_enabled; }
	[[nodiscard]] uint64_t GetDeviceMemoryUsage() const;
	[[nodiscard]] uint64_t GetTotalMemoryBudget() const;

	struct HeapUsage {
		uint64_t usage        = 0; // Whole process, as reported by VK_EXT_memory_budget.
		uint64_t budget       = 0;
		uint32_t allocations  = 0;
		bool     device_local = false;
	};
	[[nodiscard]] uint32_t GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const;
	void                   InvalidateMemoryBudgetCache() const noexcept;
	[[nodiscard]] bool     CreateImage(const vk::ImageCreateInfo& info, VulkanImage& image);
	void                   DeleteImage(VulkanImage& image);
	void                   TrimImagePool(uint64_t target_bytes = 0);
	void                   TrimImagePoolForSystemMemoryPressure();

	uint32_t screen_width  = 0;
	uint32_t screen_height = 0;

private:
	struct ImagePoolKey {
		vk::Format           format     = vk::Format::eUndefined;
		vk::ImageType        image_type = vk::ImageType::e2D;
		vk::Extent3D         extent     = {1, 1, 1};
		uint32_t             mip_levels = 1;
		uint32_t             layers     = 1;
		uint32_t             samples    = 1;
		vk::ImageUsageFlags  usage      = {};
		vk::ImageCreateFlags flags      = {};
		vk::ImageTiling      tiling     = vk::ImageTiling::eOptimal;

		bool operator==(const ImagePoolKey&) const = default;
	};
	struct PooledImage {
		ImagePoolKey  key;
		vk::Image     image      = nullptr;
		VmaAllocation allocation = nullptr;
		uint64_t      bytes      = 0;
	};
	static constexpr size_t   kMaxPooledImages     = 32;
	static constexpr uint64_t kMaxPooledImageBytes = 256ull * 1024 * 1024;
	static constexpr auto     kBudgetCacheTtl      = std::chrono::milliseconds(16);

	void ReadCachedHeapBudgets(VmaBudget (&out)[VK_MAX_MEMORY_HEAPS],
	                           bool force_refresh = false) const;

	mutable std::mutex                                 m_format_properties_mutex;
	mutable std::map<vk::Format, vk::FormatProperties> m_format_properties;
	mutable std::mutex                                 m_image_format_properties_mutex;
	mutable std::map<std::tuple<vk::Format, vk::ImageType, vk::ImageTiling, vk::ImageUsageFlags,
	                            vk::ImageCreateFlags>,
	                 std::pair<vk::Result, vk::ImageFormatProperties>>
	                                      m_image_format_properties;
	mutable std::mutex                    m_budget_cache_mutex;
	mutable VmaBudget                     m_cached_budgets[VK_MAX_MEMORY_HEAPS] {};
	mutable std::chrono::steady_clock::time_point m_cached_budgets_at {};
	std::mutex                            m_image_pool_mutex;
	std::vector<PooledImage>            m_image_pool;
	uint64_t                            m_image_pool_bytes = 0;
	std::unique_ptr<DeviceCheckpoint[]> m_device_checkpoints;
	std::atomic<uint64_t>               m_device_checkpoint_next {0};
	std::atomic<bool>                   m_fault_logged {false};
};

struct VulkanImageState {
	vk::PipelineStageFlags2 pl_stage    = vk::PipelineStageFlagBits2::eAllCommands;
	vk::AccessFlags2        access_mask = vk::AccessFlagBits2::eNone;
	vk::ImageLayout         layout      = vk::ImageLayout::eUndefined;
};

struct VulkanImage {
	VulkanImage() = default;
	KYTY_CLASS_NO_COPY(VulkanImage);

	vk::Format                    format      = vk::Format::eUndefined;
	vk::ImageType                 image_type  = vk::ImageType::e2D;
	vk::Extent3D                  extent      = {1, 1, 1};
	uint32_t                      layers      = 1;
	uint32_t                      mip_levels  = 1;
	uint32_t                      samples     = 1;
	vk::ImageUsageFlags           usage       = {};
	vk::ImageCreateFlags          flags       = {};
	vk::Image                     image       = nullptr;
	VulkanImageState              state;
	std::vector<VulkanImageState> subresource_states;
	VmaAllocation                 allocation  = nullptr;
	bool                          poolable    = false;
};



} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICCONTEXT_H_ */
