#include "graphics/host_gpu/renderer/barrierBatch.h"

#include <algorithm>
#include <limits>

namespace Libs::Graphics {

namespace {

[[nodiscard]] uint32_t RangeEnd32(uint32_t base, uint32_t count, uint32_t remaining_sentinel) noexcept {
	if (count == remaining_sentinel) {
		return std::numeric_limits<uint32_t>::max();
	}
	if (count > std::numeric_limits<uint32_t>::max() - base) {
		return std::numeric_limits<uint32_t>::max();
	}
	return base + count;
}

[[nodiscard]] uint64_t BufferRangeEnd(uint64_t offset, uint64_t size) noexcept {
	if (size == VK_WHOLE_SIZE) {
		return std::numeric_limits<uint64_t>::max();
	}
	if (size > std::numeric_limits<uint64_t>::max() - offset) {
		return std::numeric_limits<uint64_t>::max();
	}
	return offset + size;
}

[[nodiscard]] bool SameImageTransitionAttributes(const vk::ImageMemoryBarrier2& a,
                                                 const vk::ImageMemoryBarrier2& b) noexcept {
	return a.image == b.image && a.srcStageMask == b.srcStageMask &&
	       a.srcAccessMask == b.srcAccessMask && a.dstStageMask == b.dstStageMask &&
	       a.dstAccessMask == b.dstAccessMask && a.oldLayout == b.oldLayout &&
	       a.newLayout == b.newLayout && a.srcQueueFamilyIndex == b.srcQueueFamilyIndex &&
	       a.dstQueueFamilyIndex == b.dstQueueFamilyIndex &&
	       a.subresourceRange.aspectMask == b.subresourceRange.aspectMask;
}

[[nodiscard]] bool NeedsDefensiveMemoryFlush(bool                           has_memory_barrier,
                                             const vk::ImageMemoryBarrier2& b) noexcept {
	if (!has_memory_barrier || b.oldLayout == b.newLayout) {
		return false;
	}
	return b.srcAccessMask == vk::AccessFlags2 {} &&
	       (b.srcStageMask == vk::PipelineStageFlags2 {} ||
	        b.srcStageMask == vk::PipelineStageFlagBits2::eTopOfPipe);
}

} // namespace

bool BarrierBatch::SubresourceRangesOverlap(const vk::ImageSubresourceRange& a,
                                            const vk::ImageSubresourceRange& b) noexcept {
	if (!static_cast<bool>(a.aspectMask & b.aspectMask)) {
		return false;
	}
	const uint32_t a_mip_end = RangeEnd32(a.baseMipLevel, a.levelCount, VK_REMAINING_MIP_LEVELS);
	const uint32_t b_mip_end = RangeEnd32(b.baseMipLevel, b.levelCount, VK_REMAINING_MIP_LEVELS);
	if (a.baseMipLevel >= b_mip_end || b.baseMipLevel >= a_mip_end) {
		return false;
	}
	const uint32_t a_layer_end =
	    RangeEnd32(a.baseArrayLayer, a.layerCount, VK_REMAINING_ARRAY_LAYERS);
	const uint32_t b_layer_end =
	    RangeEnd32(b.baseArrayLayer, b.layerCount, VK_REMAINING_ARRAY_LAYERS);
	return a.baseArrayLayer < b_layer_end && b.baseArrayLayer < a_layer_end;
}

void BarrierBatch::QueueMemoryBarrier(const vk::MemoryBarrier2& barrier) noexcept {
	if (barrier.srcStageMask == vk::PipelineStageFlags2 {} &&
	    barrier.dstStageMask == vk::PipelineStageFlags2 {}) {
		return;
	}
	if (!m_has_memory_barrier) {
		m_memory_barrier     = barrier;
		m_has_memory_barrier = true;
		return;
	}
	m_memory_barrier.srcStageMask |= barrier.srcStageMask;
	m_memory_barrier.srcAccessMask |= barrier.srcAccessMask;
	m_memory_barrier.dstStageMask |= barrier.dstStageMask;
	m_memory_barrier.dstAccessMask |= barrier.dstAccessMask;
}

void BarrierBatch::QueueBufferBarrier(const vk::BufferMemoryBarrier2& barrier) {
	if (barrier.size == 0) {
		return;
	}
	vk::BufferMemoryBarrier2 merged = barrier;
	uint64_t                 lo     = merged.offset;
	uint64_t                 hi     = BufferRangeEnd(merged.offset, merged.size);
	bool                     whole  = merged.size == VK_WHOLE_SIZE;

	size_t target = m_buffer_barriers.size();
	bool   changed = true;
	while (changed) {
		changed = false;
		for (size_t i = 0; i < m_buffer_barriers.size();) {
			if (i == target) {
				++i;
				continue;
			}
			const auto& existing = m_buffer_barriers[i];
			if (existing.buffer != merged.buffer ||
			    existing.srcQueueFamilyIndex != merged.srcQueueFamilyIndex ||
			    existing.dstQueueFamilyIndex != merged.dstQueueFamilyIndex) {
				++i;
				continue;
			}
			const uint64_t e_lo    = existing.offset;
			const uint64_t e_hi    = BufferRangeEnd(existing.offset, existing.size);
			const bool     e_whole = existing.size == VK_WHOLE_SIZE;
			if (e_lo <= hi && lo <= e_hi) {
				const uint64_t new_lo = std::min(lo, e_lo);
				const uint64_t new_hi = std::max(hi, e_hi);
				if (new_lo != lo || new_hi != hi) {
					changed = true;
				}
				lo    = new_lo;
				hi    = new_hi;
				whole = whole || e_whole;
				merged.srcStageMask |= existing.srcStageMask;
				merged.srcAccessMask |= existing.srcAccessMask;
				merged.dstStageMask |= existing.dstStageMask;
				merged.dstAccessMask |= existing.dstAccessMask;
				if (target == m_buffer_barriers.size()) {
					target = i;
					++i;
				} else {
					if (i < target) {
						--target;
					}
					m_buffer_barriers.erase(m_buffer_barriers.begin() + static_cast<ptrdiff_t>(i));
				}
				continue;
			}
			++i;
		}
	}

	merged.offset = lo;
	merged.size   = whole ? VK_WHOLE_SIZE : (hi - lo);
	if (target < m_buffer_barriers.size()) {
		m_buffer_barriers[target] = merged;
	} else {
		m_buffer_barriers.push_back(merged);
	}
}

void BarrierBatch::AppendCoalescedImageBarrier(const vk::ImageMemoryBarrier2& barrier) {
	vk::ImageMemoryBarrier2 merged = barrier;
	size_t                  target = m_image_barriers.size();
	bool                    changed = true;
	while (changed) {
		changed = false;
		for (size_t i = 0; i < m_image_barriers.size();) {
			if (i == target) {
				++i;
				continue;
			}
			const auto& existing = m_image_barriers[i];
			if (!SameImageTransitionAttributes(existing, merged)) {
				++i;
				continue;
			}
			const auto& er        = existing.subresourceRange;
			auto&       mr        = merged.subresourceRange;
			bool        did_merge = false;
			if (er.baseMipLevel == mr.baseMipLevel && er.levelCount == mr.levelCount &&
			    er.layerCount != VK_REMAINING_ARRAY_LAYERS &&
			    mr.layerCount != VK_REMAINING_ARRAY_LAYERS) {
				if (er.baseArrayLayer + er.layerCount == mr.baseArrayLayer) {
					mr.baseArrayLayer = er.baseArrayLayer;
					mr.layerCount += er.layerCount;
					did_merge = true;
				} else if (mr.baseArrayLayer + mr.layerCount == er.baseArrayLayer) {
					mr.layerCount += er.layerCount;
					did_merge = true;
				}
			} else if (er.baseArrayLayer == mr.baseArrayLayer && er.layerCount == mr.layerCount &&
			           er.levelCount != VK_REMAINING_MIP_LEVELS &&
			           mr.levelCount != VK_REMAINING_MIP_LEVELS) {
				if (er.baseMipLevel + er.levelCount == mr.baseMipLevel) {
					mr.baseMipLevel = er.baseMipLevel;
					mr.levelCount += er.levelCount;
					did_merge = true;
				} else if (mr.baseMipLevel + mr.levelCount == er.baseMipLevel) {
					mr.levelCount += er.levelCount;
					did_merge = true;
				}
			}
			if (did_merge) {
				changed = true;
				if (target == m_image_barriers.size()) {
					target = i;
					++i;
				} else {
					if (i < target) {
						--target;
					}
					m_image_barriers.erase(m_image_barriers.begin() + static_cast<ptrdiff_t>(i));
				}
				continue;
			}
			++i;
		}
	}
	if (target < m_image_barriers.size()) {
		m_image_barriers[target] = merged;
	} else {
		m_image_barriers.push_back(merged);
	}
}

bool BarrierBatch::QueueImageBarriers(std::span<const vk::ImageMemoryBarrier2> barriers,
                                      vk::CommandBuffer                        cmd) {
	if (barriers.empty()) {
		return false;
	}
	bool flushed = false;
	auto conflicts_with_pending = [this](const vk::ImageMemoryBarrier2& incoming) noexcept {
		if (NeedsDefensiveMemoryFlush(m_has_memory_barrier, incoming)) {
			return true;
		}
		for (const auto& existing: m_image_barriers) {
			if (existing.image == incoming.image &&
			    SubresourceRangesOverlap(existing.subresourceRange, incoming.subresourceRange)) {
				return true;
			}
		}
		return false;
	};

	for (const auto& incoming: barriers) {
		if (conflicts_with_pending(incoming)) {
			Flush(cmd);
			flushed = true;
			break;
		}
	}

	for (const auto& incoming: barriers) {
		if (conflicts_with_pending(incoming)) {
			Flush(cmd);
			flushed = true;
		}
		AppendCoalescedImageBarrier(incoming);
	}
	return flushed;
}

void BarrierBatch::Flush(vk::CommandBuffer cmd) {
	if (Empty()) {
		return;
	}
	vk::DependencyInfo dep {};
	if (m_has_memory_barrier) {
		dep.memoryBarrierCount = 1;
		dep.pMemoryBarriers    = &m_memory_barrier;
	}
	if (!m_buffer_barriers.empty()) {
		dep.bufferMemoryBarrierCount = static_cast<uint32_t>(m_buffer_barriers.size());
		dep.pBufferMemoryBarriers    = m_buffer_barriers.data();
	}
	if (!m_image_barriers.empty()) {
		dep.imageMemoryBarrierCount = static_cast<uint32_t>(m_image_barriers.size());
		dep.pImageMemoryBarriers    = m_image_barriers.data();
	}
	cmd.pipelineBarrier2(dep);
	++m_flush_count;
	Clear();
}

} // namespace Libs::Graphics
