#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BARRIERBATCH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BARRIERBATCH_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

// Coalesces consecutive Synchronization2 barriers recorded onto a command buffer with no
// intervening GPU action commands. Adjacent subresource ranges on the same image merge into
// combined mip/layer runs, overlapping buffer ranges merge stage/access masks, global memory
// barriers union masks, and overlapping subresource transitions flush early to preserve ordering.
class BarrierBatch final {
public:
	[[nodiscard]] static bool
	SubresourceRangesOverlap(const vk::ImageSubresourceRange& a,
	                         const vk::ImageSubresourceRange& b) noexcept;

	[[nodiscard]] bool Empty() const noexcept {
		return !m_has_memory_barrier && m_buffer_barriers.empty() && m_image_barriers.empty();
	}

	void Clear() noexcept {
		m_has_memory_barrier = false;
		m_memory_barrier     = {};
		m_buffer_barriers.clear();
		m_image_barriers.clear();
	}

	void QueueMemoryBarrier(const vk::MemoryBarrier2& barrier) noexcept;
	void QueueBufferBarrier(const vk::BufferMemoryBarrier2& barrier);
	bool QueueImageBarriers(std::span<const vk::ImageMemoryBarrier2> barriers,
	                        vk::CommandBuffer                        cmd);
	void Flush(vk::CommandBuffer cmd);

	[[nodiscard]] bool HasMemoryBarrier() const noexcept { return m_has_memory_barrier; }
	[[nodiscard]] const vk::MemoryBarrier2& MemoryBarrier() const noexcept {
		return m_memory_barrier;
	}
	[[nodiscard]] std::span<const vk::BufferMemoryBarrier2> BufferBarriers() const noexcept {
		return m_buffer_barriers;
	}
	[[nodiscard]] std::span<const vk::ImageMemoryBarrier2> ImageBarriers() const noexcept {
		return m_image_barriers;
	}
	[[nodiscard]] uint64_t FlushCount() const noexcept { return m_flush_count; }
	void                   ResetCounters() noexcept { m_flush_count = 0; }

private:
	void AppendCoalescedImageBarrier(const vk::ImageMemoryBarrier2& barrier);

	bool                                 m_has_memory_barrier = false;
	vk::MemoryBarrier2                   m_memory_barrier {};
	std::vector<vk::BufferMemoryBarrier2> m_buffer_barriers;
	std::vector<vk::ImageMemoryBarrier2>  m_image_barriers;
	uint64_t                             m_flush_count = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BARRIERBATCH_H_
