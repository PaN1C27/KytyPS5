#include "graphics/host_gpu/renderer/rayTracing.h"

#include "common/alignment.h"
#include "gpu_blit_shaders/gpu_bvh_mirror_spv.h"
#include "gpu_blit_shaders/gpu_bvh_walk_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <span>

namespace Libs::Graphics {
namespace {

enum Mode : uint32_t { Walk = 0, Triangles = 1, Boxes = 2, Instances = 3, WalkTlas = 4, TrinityTriangles = 5 };

constexpr uint32_t PairGeometry = 1;  // The geometry hash of its last build or update is known.
constexpr uint32_t PairUpdated  = 2;
constexpr uint32_t PairRebuilt  = 4;
constexpr uint32_t PairTrinity  = 8;  // Format 10 Trinity BVH8 pair.
constexpr uint32_t PairEmpty    = 16; // Trinity BVH8 pair with zero triangles.
constexpr uint32_t PairClean    = 32; // Trinity BVH8 pair unchanged since last verification.
// The base BLAS root link: node 4, the first after the header, as an FP16 or FP32 box (kind 4 or 5).
constexpr uint32_t RootLink     = 4u << 3 | 4u;
constexpr uint32_t StateAbsent  = 1; // The job met a page no buffer backs.
constexpr uint32_t GroupSize    = 64;
constexpr uint64_t TriangleSize = 36;

constexpr auto BuildInput = vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR;
constexpr auto BlasFlags  = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace |
                            vk::BuildAccelerationStructureFlagBitsKHR::eAllowUpdate;

struct Parameters {
	uint64_t          tlas;
	uint64_t          extended_base;
	uint64_t          fold;
	vk::DeviceAddress blases;
	vk::DeviceAddress pairs;
	vk::DeviceAddress keys;
	vk::DeviceAddress walks;
	vk::DeviceAddress triangle_chunks;
	vk::DeviceAddress trinity_tri_chunks;
	vk::DeviceAddress box_chunks;
	vk::DeviceAddress instances;
	vk::DeviceAddress inst_meta;
	vk::DeviceAddress context;
	vk::DeviceAddress blas_states;
	vk::DeviceAddress pair_states;
	vk::DeviceAddress walk_results;
	vk::DeviceAddress missing;
	uint32_t          instance_slots;
	uint32_t          key_count;
	uint32_t          page_bits;
	uint32_t          _pad;
};
static_assert(sizeof(Parameters) == 152);

struct Push {
	vk::DeviceAddress parameters;
	uint32_t          mode;
};

struct GpuBlas {
	uint64_t          address;
	vk::DeviceAddress triangles;
	uint32_t          capacity;
};
static_assert(sizeof(GpuBlas) == 24);

struct GpuPair {
	vk::DeviceAddress structure;
	vk::DeviceAddress boxes;
	vk::DeviceAddress blas_address;
	vk::DeviceAddress tri_nodes;
	vk::DeviceAddress triangles;
	uint32_t          blas;
	uint32_t          root;
	uint32_t          first;
	uint32_t          count;
	uint32_t          topology;
	uint32_t          links;
	uint32_t          box_count;
	uint32_t          box_capacity;
	uint32_t          tri_capacity;
	uint32_t          geometry;
	uint32_t          flags;
	uint32_t          _pad;
};
static_assert(sizeof(GpuPair) == 88);

struct BlasState {
	uint32_t topology;
	uint32_t geometry;
	uint32_t begin;
	uint32_t end;
	uint32_t nodes;
	uint32_t fail;
};

struct PairState {
	uint32_t links;
	uint32_t topology;
	uint32_t geometry;
	uint32_t fail;
	uint32_t used; // A visible instance named the pair.
};
static_assert(sizeof(PairState) == 20);

struct alignas(16) InstMeta {
	vk::DeviceAddress tri_nodes;
	uint32_t          nonopaque_offset;
	uint32_t          inst_unit;
};
static_assert(sizeof(InstMeta) == 16);

struct alignas(16) WalkResult {
	uint32_t count;
	uint32_t first;
	uint32_t boxes;
	uint32_t links;
	uint32_t nonopaque;
	uint32_t topology;
	uint32_t fail;
	uint32_t end_unit;
};
static_assert(sizeof(WalkResult) == 32);

// The BLAS states follow it, at the 16-byte alignment of a buffer reference.
struct alignas(16) Context {
	uint32_t valid;
	uint32_t instances;
	uint32_t missing_count;
	uint32_t tlas_size;
	uint64_t structure;
	uint64_t records;
	uint64_t inst_meta;
	uint64_t _pad1;
};
static_assert(sizeof(Context) == 48);
static_assert(offsetof(Context, structure) == 16);
static_assert(offsetof(Context, records) == 24);
static_assert(offsetof(Context, inst_meta) == 32);

// The job's state, copied to a readback area: the context, a BlasState per base BLAS, a PairState
// per pair, a WalkResult per walk, and the {BLAS low, BLAS high, root, trinity} per visible
// instance without a pair.
struct StateLayout {
	uint64_t pair_states;
	uint64_t walk_results;
	uint64_t missing;
	uint64_t size;
};

StateLayout Layout(size_t blases, size_t pairs, size_t walks, uint32_t instance_slots) {
	const auto pair_states  = Common::AlignUp(sizeof(Context) + sizeof(BlasState) * blases, 16);
	const auto walk_results = Common::AlignUp(pair_states + sizeof(PairState) * pairs, 16);
	const auto missing      = walk_results + sizeof(WalkResult) * walks;
	return {pair_states, walk_results, missing, missing + 16ull * instance_slots};
}

void StageBarrier(vk::CommandBuffer command, vk::PipelineStageFlags2 src_stage,
                  vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                  vk::AccessFlags2 dst_access) {
	const vk::MemoryBarrier2 barrier {.srcStageMask  = src_stage,
	                                  .srcAccessMask = src_access,
	                                  .dstStageMask  = dst_stage,
	                                  .dstAccessMask = dst_access};
	command.pipelineBarrier2(
	    vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
}

vk::AccelerationStructureGeometryKHR TriangleGeometry(vk::DeviceAddress vertices, uint32_t count,
                                                      bool opaque = false) {
	vk::AccelerationStructureGeometryKHR geometry {};
	geometry.geometryType = vk::GeometryTypeKHR::eTriangles;
	geometry.flags        = opaque ? vk::GeometryFlagBitsKHR::eOpaque
	                               : vk::GeometryFlagBitsKHR::eNoDuplicateAnyHitInvocation;
	auto& triangles       = geometry.geometry.triangles;
	triangles.vertexFormat             = vk::Format::eR32G32B32Sfloat;
	triangles.vertexData.deviceAddress = vertices;
	triangles.vertexStride             = 12;
	triangles.maxVertex                = count > 0 ? 3 * count - 1 : 0;
	triangles.indexType                = vk::IndexType::eNoneKHR;
	return geometry;
}

vk::AccelerationStructureGeometryKHR InstanceGeometry(vk::DeviceAddress instances) {
	vk::AccelerationStructureGeometryKHR geometry {};
	geometry.geometryType       = vk::GeometryTypeKHR::eInstances;
	geometry.geometry.instances = vk::AccelerationStructureGeometryInstancesDataKHR {};
	geometry.geometry.instances.data.deviceAddress = instances;
	return geometry;
}

} // namespace

RayTracing::RayTracing(RenderContext& context)
    : m_graphics(context.GetGraphics()), m_scheduler(context.GetCommandScheduler()),
      m_buffer_cache(context.GetBufferCache()), m_context(context) {
	vk::PhysicalDeviceAccelerationStructurePropertiesKHR limits {};
	vk::PhysicalDeviceProperties2                        properties {};
	properties.pNext = &limits;
	m_graphics.physical_device.getProperties2(&properties);
	m_scratch_alignment = limits.minAccelerationStructureScratchOffsetAlignment;
	// A slot is a 24-bit custom index.
	m_max_instances = std::min(limits.maxInstanceCount, uint64_t {1} << 24);

	const vk::DescriptorSetLayoutBinding bindings[] {
	    {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	    {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute, nullptr},
	};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = std::size(bindings);
	layout_info.pBindings    = bindings;
	RequireVulkanSuccess(
	    m_graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_descriptor_layout),
	    "create BVH mirror descriptor layout");
	const vk::PushConstantRange  range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = 1;
	pipeline_layout_info.pSetLayouts            = &m_descriptor_layout;
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &range;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr, &m_layout),
	    "create BVH mirror pipeline layout");
	m_walk_pipeline = CreateComputePipeline(m_graphics.device, GPU_BVH_WALK_SPV, m_layout,
	                                        "create BVH walk pipeline");
	m_pipeline      = CreateComputePipeline(m_graphics.device, GPU_BVH_MIRROR_SPV, m_layout,
	                                        "create BVH mirror pipeline");
	m_context.RegisterRayTracing(this);
}

RayTracing::~RayTracing() {
	m_context.UnregisterRayTracing(this);
	const auto device = m_graphics.device;
	for (const auto& pair: m_pairs) {
		device.destroyAccelerationStructureKHR(pair.structure.handle, nullptr);
	}
	for (const auto& [address, tlas]: m_tlases) {
		device.destroyAccelerationStructureKHR(tlas.structure.handle, nullptr);
	}
	device.destroyPipeline(m_walk_pipeline, nullptr);
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
	device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
}

void RayTracing::Reserve(std::unique_ptr<Buffer>& buffer, vk::BufferUsageFlags usage, uint64_t size,
                         MemoryUsage memory) {
	if (buffer && buffer->Size() >= size) {
		return;
	}
	Retire(buffer);
	buffer = std::make_unique<Buffer>(m_graphics, m_scheduler, memory, 0,
	                                  usage | vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                  std::bit_ceil(size));
}

void RayTracing::Create(Structure& structure,
                        std::span<const vk::AccelerationStructureGeometryKHR> geometries,
                        vk::AccelerationStructureTypeKHR                      type,
                        vk::BuildAccelerationStructureFlagsKHR                flags,
                        std::span<const uint32_t>                             capacities) {
	Retire(structure);
	vk::AccelerationStructureBuildGeometryInfoKHR info {};
	info.type          = type;
	info.flags         = flags;
	info.geometryCount = static_cast<uint32_t>(geometries.size());
	info.pGeometries   = geometries.data();
	vk::AccelerationStructureBuildSizesInfoKHR sizes {};
	m_graphics.device.getAccelerationStructureBuildSizesKHR(
	    vk::AccelerationStructureBuildTypeKHR::eDevice, &info, capacities.data(), &sizes);
	Reserve(structure.buffer, vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR,
	        sizes.accelerationStructureSize);
	vk::AccelerationStructureCreateInfoKHR create {};
	create.buffer = structure.buffer->Handle();
	create.size   = sizes.accelerationStructureSize;
	create.type   = type;
	RequireVulkanSuccess(
	    m_graphics.device.createAccelerationStructureKHR(&create, nullptr, &structure.handle),
	    "create acceleration structure");
	const vk::AccelerationStructureDeviceAddressInfoKHR address {.accelerationStructure =
	                                                                 structure.handle};
	structure.address        = m_graphics.device.getAccelerationStructureAddressKHR(&address);
	structure.build_scratch  = sizes.buildScratchSize;
	structure.update_scratch = sizes.updateScratchSize;
	structure.capacity       = capacities.empty() ? 0u : capacities[0];
	structure.capacity2      = capacities.size() > 1 ? capacities[1] : 0u;
	structure.geometry_count = static_cast<uint32_t>(geometries.size());
}

// Retired buffers and structures outlive the commands recorded so far.
void RayTracing::Retire(std::unique_ptr<Buffer>& buffer) {
	if (buffer) {
		m_scheduler.DeferOperation([retired = std::move(buffer)] {});
	}
}

void RayTracing::Retire(Structure& structure) {
	if (structure.handle) {
		m_scheduler.DeferOperation([device = m_graphics.device, handle = structure.handle,
		                            retired = std::move(structure.buffer)] {
			device.destroyAccelerationStructureKHR(handle, nullptr);
		});
		structure.handle         = nullptr;
		structure.address        = 0;
		structure.capacity       = 0;
		structure.capacity2      = 0;
		structure.geometry_count = 0;
	}
}

void RayTracing::AddPair(uint64_t blas, uint32_t root, bool trinity) {
	if (!m_pair_index.try_emplace({blas, root}, static_cast<uint32_t>(m_pairs.size())).second) {
		return;
	}
	if (trinity) {
		m_pairs.push_back({.blas = ~0u, .blas_address = blas, .root = root, .trinity = true});
		return;
	}
	const auto [it, added] = m_blas_index.try_emplace(blas, static_cast<uint32_t>(m_blases.size()));
	if (added) {
		m_blases.push_back({.address = blas});
	}
	m_pairs.push_back({.blas = it->second, .root = root});
}

void RayTracing::OnMemoryWrite(uint64_t address, uint64_t size) {
	if (size == 0) {
		return;
	}
	if (size > UINT64_MAX - address) {
		size = UINT64_MAX - address;
		if (size == 0) {
			return;
		}
	}
	std::lock_guard lock(m_dirty_mutex);
	m_pending_writes.Add(address, size);
	m_has_pending_writes.store(true, std::memory_order_release);
}

void RayTracing::OnUntrackedWrite() {
	m_untracked_write.store(true, std::memory_order_release);
}

void RayTracing::DrainMemoryWrites() {
	if (m_untracked_write.exchange(false, std::memory_order_acq_rel)) {
		{
			std::lock_guard lock(m_dirty_mutex);
			m_pending_writes = {};
			m_has_pending_writes.store(false, std::memory_order_relaxed);
		}
		for (auto& [addr, top]: m_tlases) {
			(void)addr;
			if (top.trinity) {
				top.dirty = true;
			}
		}
		for (auto& pair: m_pairs) {
			if (pair.trinity) {
				pair.dirty = true;
			}
		}
		m_last_prepared_tlas = 0;
		return;
	}
	if (!m_has_pending_writes.load(std::memory_order_acquire)) {
		return;
	}
	RangeSet pending;
	{
		std::lock_guard lock(m_dirty_mutex);
		pending = std::exchange(m_pending_writes, {});
		m_has_pending_writes.store(false, std::memory_order_relaxed);
	}
	if (pending.Empty()) {
		return;
	}
	for (auto& [addr, top]: m_tlases) {
		if (!top.trinity || top.dirty) {
			continue;
		}
		if (top.byte_size == 0 || pending.Intersects(addr, top.byte_size)) {
			top.dirty = true;
			if (addr == m_last_prepared_tlas) {
				m_last_prepared_tlas = 0;
			}
		}
	}
	for (auto& pair: m_pairs) {
		if (!pair.trinity || pair.dirty) {
			continue;
		}
		if (pair.blas_range_size != 0) {
			if (pending.Intersects(pair.blas_range_begin, pair.blas_range_size)) {
				pair.dirty           = true;
				m_last_prepared_tlas = 0;
			}
		} else if (!(pair.walked && !pair.malformed && pair.opaque_count == 0 &&
		             pair.nonopaque_count == 0 && pair.box_count == 0)) {
			pair.dirty = true;
		}
	}
}

void RayTracing::Collect() {
	for (uint32_t i = 0; i < Areas; ++i) {
		auto& area = m_areas[(m_next_area + i) % Areas];
		if (area.tick == 0) {
			continue;
		}
		if (!m_scheduler.IsFree(area.tick)) {
			return;
		}
		Apply(area);
	}
}

void RayTracing::Apply(Area& area) {
	area.tick = 0;
	m_applied = area.serial;
	const auto layout =
	    Layout(area.covered.size(), area.pairs, area.walks.size(), area.instance_slots);
	area.buffer->Invalidate(0, layout.size);
	const auto* data = area.buffer->Mapped().data();
	Context     context {};
	std::memcpy(&context, data, sizeof(context));
	// Instance counts past the device limit keep the mirror invalid.
	bool       any_change = context.valid == 0 || context.missing_count > 0 || !area.walks.empty();
	const auto it         = m_tlases.find(area.tlas);
	if (it != m_tlases.end()) {
		if (context.tlas_size != 0) {
			const bool range_changed =
			    !it->second.trinity || it->second.byte_size != context.tlas_size;
			it->second.trinity   = true;
			it->second.byte_size = context.tlas_size;
			if (range_changed) {
				m_context.ExpandRayTracingTrackedRange(area.tlas, context.tlas_size);
				it->second.dirty = true;
				any_change       = true;
			}
		} else if (context.instances != ~0u) {
			it->second.trinity   = false;
			it->second.byte_size = 0;
		}
		it->second.last_valid = context.valid != 0;
		if (context.instances > it->second.instance_slots && context.instances <= m_max_instances) {
			it->second.instance_slots = static_cast<uint32_t>(
			    std::min(std::bit_ceil(uint64_t {context.instances}), m_max_instances));
			any_change = true;
		}
	}
	for (uint32_t i = 0; i < std::min(context.missing_count, area.instance_slots); ++i) {
		std::array<uint32_t, 4> key {};
		std::memcpy(key.data(), data + layout.missing + sizeof(key) * i, sizeof(key));
		AddPair(key[0] | uint64_t {key[1]} << 32, key[2], key[3] != 0u);
	}

	std::vector<BlasState> states(area.covered.size());
	std::memcpy(states.data(), data + sizeof(Context), sizeof(BlasState) * states.size());
	// Hashes cover a base BLAS once every record of it was hashed.
	const auto complete = [&](uint32_t index) {
		return states[index].fail == 0 &&
		       states[index].end - states[index].begin <= area.covered[index];
	};
	for (uint32_t index = 0; index < states.size(); ++index) {
		auto&       blas  = m_blases[index];
		const auto& state = states[index];
		if (state.fail == 0) {
			blas.begin = state.begin;
			blas.end   = state.end;
			blas.nodes = state.nodes;
		}
		if (!complete(index)) {
			continue;
		}
		if (blas.known && blas.topology == state.topology && blas.geometry != state.geometry) {
			blas.dynamic = true;
		}
		blas.reshaped = blas.reshaped || (blas.known && blas.topology != state.topology);
		blas.topology = state.topology;
		blas.geometry = state.geometry;
		blas.known    = true;
	}
	// Links or triangle topology that changed under the same records/buffers need a new walk.
	for (const auto index: area.verified) {
		PairState state {};
		std::memcpy(&state, data + layout.pair_states + sizeof(state) * index, sizeof(state));
		auto& pair = m_pairs[index];
		if (!pair.trinity) {
			if (state.fail == 0 && state.links != pair.links) {
				pair.walked = false;
			}
			continue;
		}
		const uint32_t total = pair.opaque_count + pair.nonopaque_count;
		if (state.fail == 0) {
			if (state.links != pair.links || (total > 0 && state.topology != pair.topology)) {
				pair.walked         = false;
				pair.built          = false;
				pair.geometry_known = false;
				pair.dirty          = true;
				any_change          = true;
				if (state.used == 0) {
					pair.active = false;
				}
			} else if (total > 0 && pair.geometry_known && pair.geometry != state.geometry) {
				pair.dynamic = true;
				pair.dirty   = true;
				any_change   = true;
			}
		} else if ((state.fail & StateAbsent) == 0) {
			pair.walked         = false;
			pair.built          = false;
			pair.geometry_known = false;
			pair.dirty          = true;
			any_change          = true;
			if (state.used == 0) {
				pair.active = false;
			}
		} else {
			pair.dirty = true;
			any_change = true;
			if (state.used == 0) {
				pair.active = false;
			}
		}
	}
	for (size_t index = 0; index < area.pairs; ++index) {
		PairState state {};
		std::memcpy(&state, data + layout.pair_states + sizeof(state) * index, sizeof(state));
		auto& pair = m_pairs[index];
		if (state.used != 0) {
			pair.used   = true;
			pair.active = true;
		}
		if (pair.trinity && pair.update_serial == area.serial) {
			if (state.fail == 0) {
				pair.geometry       = state.geometry;
				pair.geometry_known = true;
			} else {
				pair.geometry_known = false;
			}
		}
	}
	for (auto& pair: m_pairs) {
		if (!pair.trinity && pair.update_serial == area.serial) {
			pair.geometry       = states[pair.blas].geometry;
			pair.geometry_known = complete(pair.blas);
		}
	}
	for (size_t walk = 0; walk < area.walks.size(); ++walk) {
		const auto pair_index = area.walks[walk];
		auto&      pair       = m_pairs[pair_index];
		WalkResult result {};
		std::memcpy(&result, data + layout.walk_results + sizeof(result) * walk, sizeof(result));
		pair.walking = false;
		if (pair.trinity) {
			bool state_used = true;
			if (pair_index < area.pairs) {
				PairState ps {};
				std::memcpy(&ps, data + layout.pair_states + sizeof(ps) * pair_index, sizeof(ps));
				state_used = ps.used != 0;
			}
			if ((result.fail & StateAbsent) != 0) {
				if (!state_used) {
					pair.active = false;
				}
				continue;
			}
			if (result.fail != 0) {
				pair.walked          = true;
				pair.malformed       = true;
				pair.built           = false;
				pair.geometry_known  = false;
				pair.opaque_count    = 0;
				pair.nonopaque_count = 0;
				pair.box_count       = 0;
				if (!state_used) {
					pair.active = false;
				}
				continue;
			}
			const uint32_t total = result.count + result.nonopaque;
			if (total > pair.tri_capacity || result.boxes > pair.box_capacity) {
				if (total > pair.tri_capacity) {
					pair.tri_capacity =
					    static_cast<uint32_t>(std::bit_ceil(std::max<uint64_t>(total, 64)));
				}
				if (result.boxes > pair.box_capacity) {
					pair.box_capacity =
					    static_cast<uint32_t>(std::bit_ceil(std::max<uint64_t>(result.boxes, 64)));
				}
				pair.malformed = false;
				continue;
			}
			if (pair.opaque_count != result.count || pair.nonopaque_count != result.nonopaque ||
			    pair.links != result.links || pair.topology != result.topology) {
				pair.built          = false;
				pair.geometry_known = false;
			}
			pair.walked          = true;
			pair.malformed       = false;
			pair.opaque_count    = result.count;
			pair.nonopaque_count = result.nonopaque;
			pair.box_count       = result.boxes;
			pair.links           = result.links;
			pair.topology        = result.topology;
			if (result.end_unit > result.first) {
				pair.blas_range_begin = pair.blas_address + uint64_t {result.first} * 64ull;
				pair.blas_range_size  = uint64_t {result.end_unit - result.first} * 64ull;
				m_context.ExpandRayTracingTrackedRange(pair.blas_range_begin, pair.blas_range_size);
			} else {
				pair.blas_range_begin = pair.blas_address;
				pair.blas_range_size  = 0;
			}
			pair.dirty = true;
			continue;
		}
		const auto& state = states[pair.blas];
		// Absent pages and a box list the BLAS outgrew get a new walk; a malformed subtree waits
		// for the BLAS to change.
		const bool retry = result.count == 0 &&
		                   ((result.first & StateAbsent) != 0 || state.nodes > pair.box_capacity);
		if (retry || !complete(pair.blas)) {
			continue;
		}
		const auto first = result.count != 0 ? result.first : 0;
		// Other records or another range need a rebuilt mirror.
		if (pair.topology != state.topology || pair.count != result.count || pair.first != first) {
			pair.built = false;
		}
		pair.walked    = true;
		pair.count     = result.count;
		pair.first     = first;
		pair.box_count = result.boxes;
		pair.links     = result.links;
		pair.topology  = state.topology;
	}
	if (any_change) {
		m_last_prepared_tlas = 0;
	}
}

vk::DeviceAddress RayTracing::Prepare(uint64_t tlas) {
	if (m_scheduler.Active() && m_context.GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_context.GetRenderExecutor().FlushPendingIndirectDispatches(m_scheduler.Current());
	}
	Collect();
	DrainMemoryWrites();
	if (const auto top_it = m_tlases.find(tlas);
	    top_it != m_tlases.end() && top_it->second.trinity && top_it->second.byte_size != 0 &&
	    !top_it->second.dirty && top_it->second.last_valid && m_last_prepared_tlas == tlas &&
	    m_last_prepared_state != 0 && m_state != nullptr &&
	    m_last_prepared_state == m_state->BufferDeviceAddress() && !m_last_had_pending) {
		const bool any_dirty_or_unready = std::ranges::any_of(m_pairs, [](const Pair& p) {
			if (!p.trinity || !p.active) {
				return false;
			}
			if (p.dirty) {
				return true;
			}
			return !p.walked || p.walking;
		});
		if (!any_dirty_or_unready) {
			top_it->second.used = true;
			return m_last_prepared_state;
		}
	}
	// A TLAS with no readback in flight waits for an area, so calls over other TLASes cannot take
	// every area from it.
	const auto busy = [&](const Area& area) { return area.tick != 0 && area.tlas == tlas; };
	if (m_areas[m_next_area].tick != 0 && std::ranges::none_of(m_areas, busy)) {
		m_scheduler.Wait(m_areas[m_next_area].tick);
		Collect();
	}
	Area       unread;
	const bool readback = m_areas[m_next_area].tick == 0;
	auto&      area     = readback ? m_areas[m_next_area] : unread;
	if (readback) {
		m_next_area = (m_next_area + 1) % Areas;
	}
	const auto serial = ++m_serial;

	auto& top = m_tlases[tlas];
	top.used  = true;
	top.dirty = false;
	if (top.structure.capacity != top.instance_slots) {
		Reserve(top.instances, BuildInput, 64ull * top.instance_slots);
		Reserve(top.inst_meta, {}, sizeof(InstMeta) * top.instance_slots);
		const auto geo = InstanceGeometry(top.instances->BufferDeviceAddress());
		Create(top.structure, std::span {&geo, 1}, vk::AccelerationStructureTypeKHR::eTopLevel,
		       vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
		       std::span {&top.instance_slots, 1});
	}

	// Triangle buffers for base BLAS records [begin, end), which the header bound keeps within
	// the minimum primitive limit of a device. Only BLASes the call builds from get theirs written.
	std::vector<GpuBlas>                 blases(m_blases.size());
	std::vector<std::array<uint32_t, 2>> triangle_chunks;
	area.covered.assign(m_blases.size(), 0);
	for (uint32_t index = 0; index < m_blases.size(); ++index) {
		auto&      blas    = m_blases[index];
		const auto records = blas.end - blas.begin;
		if (records > blas.capacity) {
			Reserve(blas.triangles, BuildInput, TriangleSize * records);
			blas.capacity = static_cast<uint32_t>(blas.triangles->Size() / TriangleSize);
		}
		blases[index] = {blas.address, 0, blas.capacity};
		// A BLAS of unknown size gets one chunk, which reads its header.
		do {
			triangle_chunks.push_back({index, area.covered[index]});
			area.covered[index] += GroupSize;
		} while (area.covered[index] < records);
	}

	// Builds take scratch offsets relative to the scratch buffer until it is sized.
	std::vector<vk::AccelerationStructureGeometryKHR>              geometries;
	std::vector<vk::AccelerationStructureBuildGeometryInfoKHR>     builds;
	std::vector<vk::AccelerationStructureBuildRangeInfoKHR>        ranges;
	std::vector<const vk::AccelerationStructureBuildRangeInfoKHR*> range_pointers;
	geometries.reserve(2 * m_pairs.size());
	ranges.reserve(2 * m_pairs.size());
	uint64_t                             scratch_size = 0;
	std::vector<GpuPair>                 pairs(m_pairs.size());
	std::vector<std::array<uint32_t, 2>> trinity_tri_chunks;
	std::vector<std::array<uint32_t, 2>> box_chunks;
	area.walks.clear();
	area.verified.clear();
	for (uint32_t index = 0; index < m_pairs.size(); ++index) {
		auto& pair = m_pairs[index];
		if (pair.trinity) {
			if (!pair.active) {
				pairs[index] = {
				    .structure    = 0,
				    .blas_address = pair.blas_address,
				    .blas         = ~0u,
				    .root         = pair.root,
				    .flags        = PairTrinity,
				};
				continue;
			}
			if (pair.malformed && pair.dirty) {
				pair.malformed = false;
				pair.walked    = false;
			}
			if (!pair.walked && !pair.walking) {
				if (pair.tri_capacity != 0) {
					Reserve(pair.tri_nodes, {}, 4ull * pair.tri_capacity);
					Reserve(pair.triangles, BuildInput, TriangleSize * pair.tri_capacity);
				}
				if (pair.box_capacity != 0) {
					Reserve(pair.boxes, {}, 4ull * pair.box_capacity);
				}
				area.walks.push_back(index);
				pair.walking = true;
			}
			const uint32_t total = pair.opaque_count + pair.nonopaque_count;
			const bool     empty = pair.walked && !pair.malformed && total == 0;
			const bool     ready = pair.walked && !pair.malformed && total != 0 &&
			                       total <= pair.tri_capacity &&
			                       pair.box_count <= pair.box_capacity &&
			                       pair.tri_nodes != nullptr && pair.triangles != nullptr;
			const bool has_tracked_range =
			    pair.blas_range_size != 0 || (empty && pair.box_count == 0);
			const bool pending_clean =
			    has_tracked_range && !pair.dirty && ready && pair.built && !pair.dynamic &&
			    !pair.geometry_known && m_applied < pair.update_serial;
			const bool clean =
			    (has_tracked_range && !pair.dirty &&
			     ((ready && pair.built && pair.geometry_known) || empty)) ||
			    pending_clean;
			const bool rebuild = ready && !pair.built;
			const bool update =
			    ready && !rebuild && !clean &&
			    (pair.dynamic || (!pair.geometry_known && m_applied >= pair.update_serial));
			const uint32_t geo_count = pair.nonopaque_count > 0 ? 2u : 1u;
			if (rebuild && (pair.structure.geometry_count != geo_count ||
			                pair.structure.capacity < pair.opaque_count ||
			                pair.structure.capacity2 < pair.nonopaque_count)) {
				std::array<vk::AccelerationStructureGeometryKHR, 2> create_geos {
				    TriangleGeometry(0, pair.opaque_count, true),
				    TriangleGeometry(0, pair.nonopaque_count, false),
				};
				const std::array<uint32_t, 2> create_counts {pair.opaque_count,
				                                             pair.nonopaque_count};
				Create(pair.structure, std::span {create_geos.data(), geo_count},
				       vk::AccelerationStructureTypeKHR::eBottomLevel, BlasFlags,
				       std::span {create_counts.data(), geo_count});
			}
			vk::DeviceAddress tri_write_addr = 0;
			if (rebuild || update) {
				pair.built          = true;
				pair.update_serial  = serial;
				pair.geometry_known = false;
				tri_write_addr      = pair.triangles->BufferDeviceAddress();
				const size_t first_geo   = geometries.size();
				const size_t first_range = ranges.size();
				geometries.push_back(TriangleGeometry(tri_write_addr, pair.opaque_count, true));
				ranges.push_back({pair.opaque_count, 0, 0, 0});
				if (geo_count == 2u) {
					const auto nonopaque_addr =
					    tri_write_addr +
					    TriangleSize * (pair.tri_capacity - pair.nonopaque_count);
					geometries.push_back(
					    TriangleGeometry(nonopaque_addr, pair.nonopaque_count, false));
					ranges.push_back({pair.nonopaque_count, 0, 0, 0});
				}
				vk::AccelerationStructureBuildGeometryInfoKHR info {};
				info.type                      = vk::AccelerationStructureTypeKHR::eBottomLevel;
				info.flags                     = BlasFlags;
				info.mode                      = update ? vk::BuildAccelerationStructureModeKHR::eUpdate
				                                        : vk::BuildAccelerationStructureModeKHR::eBuild;
				info.srcAccelerationStructure  = update ? pair.structure.handle : nullptr;
				info.dstAccelerationStructure  = pair.structure.handle;
				info.geometryCount             = geo_count;
				info.pGeometries               = &geometries[first_geo];
				info.scratchData.deviceAddress = scratch_size;
				scratch_size += Common::AlignUp(update ? pair.structure.update_scratch
				                                       : pair.structure.build_scratch,
				                                m_scratch_alignment);
				builds.push_back(info);
				range_pointers.push_back(&ranges[first_range]);
			}
			if (!clean && (ready || empty)) {
				area.verified.push_back(index);
				pair.dirty = false;
			}
			for (uint32_t box = 0; !clean && (ready || empty) && box < pair.box_count;
			     box += GroupSize) {
				box_chunks.push_back({index, box});
			}
			for (uint32_t tri = 0; !clean && ready && tri < total; tri += GroupSize) {
				trinity_tri_chunks.push_back({index, tri});
			}
			pairs[index] = {
			    .structure    = ready ? pair.structure.address : 0,
			    .boxes        = pair.boxes ? pair.boxes->BufferDeviceAddress() : 0,
			    .blas_address = pair.blas_address,
			    .tri_nodes    = pair.tri_nodes ? pair.tri_nodes->BufferDeviceAddress() : 0,
			    .triangles    = tri_write_addr,
			    .blas         = ~0u,
			    .root         = pair.root,
			    .first        = pair.opaque_count,
			    .count        = pair.nonopaque_count,
			    .topology     = pair.topology,
			    .links        = pair.links,
			    .box_count    = pair.box_count,
			    .box_capacity = pair.box_capacity,
			    .tri_capacity = pair.tri_capacity,
			    .geometry     = pair.geometry,
			    .flags        = PairTrinity | (empty ? PairEmpty : 0) |
			                    (clean ? PairClean : 0) |
			                    (pair.geometry_known ? PairGeometry : 0) |
			                    ((rebuild || update) ? PairUpdated : 0),
			};
			continue;
		}
		const auto& blas  = m_blases[pair.blas];
		const bool  whole = (pair.root & ~1u) == RootLink;
		if (whole && blas.known) {
			if (pair.count != blas.end - blas.begin || pair.first != blas.begin) pair.built = false;
			pair.count    = blas.end - blas.begin;
			pair.first    = blas.begin;
			pair.topology = blas.topology;
		}
		const bool current = (whole || pair.walked) && blas.known && pair.topology == blas.topology;
		if (!whole && !current && !pair.walking && blas.end > blas.begin) {
			Reserve(pair.boxes, {}, 4ull * std::max(blas.nodes, 1u));
			pair.box_capacity = static_cast<uint32_t>(pair.boxes->Size() / 4);
			area.walks.push_back(index);
			pair.walking = true;
		}
		const bool ready   = current && pair.count != 0 && pair.first >= blas.begin &&
		                     pair.first - blas.begin + uint64_t {pair.count} <= blas.capacity &&
		                     pair.first < (1u << 24);
		const bool rebuild = ready && (!pair.built || (whole && blas.reshaped));
		const bool update =
		    ready && !rebuild &&
		    (blas.dynamic || (!pair.geometry_known && m_applied >= pair.update_serial));
		if (rebuild && pair.structure.capacity < pair.count) {
			const auto geo = TriangleGeometry(0, pair.count, false);
			Create(pair.structure, std::span {&geo, 1},
			       vk::AccelerationStructureTypeKHR::eBottomLevel, BlasFlags,
			       std::span {&pair.count, 1});
		}
		if (rebuild || update) {
			pair.built                  = true;
			pair.update_serial          = serial;
			pair.geometry_known         = false;
			blases[pair.blas].triangles = blas.triangles->BufferDeviceAddress();
			geometries.push_back(TriangleGeometry(blases[pair.blas].triangles +
			                                          TriangleSize * (pair.first - blas.begin),
			                                      pair.count, false));
			vk::AccelerationStructureBuildGeometryInfoKHR info {};
			info.type                      = vk::AccelerationStructureTypeKHR::eBottomLevel;
			info.flags                     = BlasFlags;
			info.mode                      = update ? vk::BuildAccelerationStructureModeKHR::eUpdate
			                                        : vk::BuildAccelerationStructureModeKHR::eBuild;
			info.srcAccelerationStructure  = update ? pair.structure.handle : nullptr;
			info.dstAccelerationStructure  = pair.structure.handle;
			info.geometryCount             = 1;
			info.pGeometries               = &geometries.back();
			info.scratchData.deviceAddress = scratch_size;
			scratch_size += Common::AlignUp(update ? pair.structure.update_scratch
			                                       : pair.structure.build_scratch,
			                                m_scratch_alignment);
			builds.push_back(info);
			ranges.push_back({pair.count, 0, 0, 0});
			range_pointers.push_back(&ranges.back());
		}
		if (ready) {
			area.verified.push_back(index);
		}
		for (uint32_t box = 0; ready && box < pair.box_count; box += GroupSize) {
			box_chunks.push_back({index, box});
		}
		pairs[index] = {
		    .structure    = ready ? pair.structure.address : 0,
		    .boxes        = pair.boxes ? pair.boxes->BufferDeviceAddress() : 0,
		    .blas         = pair.blas,
		    .root         = pair.root,
		    .first        = pair.first,
		    .count        = pair.count,
		    .topology     = pair.topology,
		    .links        = pair.links,
		    .box_count    = pair.box_count,
		    .box_capacity = pair.box_capacity,
		    .geometry     = pair.geometry,
		    .flags        = (pair.geometry_known ? PairGeometry : 0) |
		                    ((rebuild || update) ? PairUpdated : 0) |
		                    ((whole && rebuild) ? PairRebuilt : 0),
		};
	}

	// The instance job looks pairs up by key.
	if (m_keys.size() != m_pairs.size()) {
		m_keys.clear();
		for (const auto& [key, index]: m_pair_index) {
			m_keys.push_back({static_cast<uint32_t>(key.first),
			                  static_cast<uint32_t>(key.first >> 32), key.second, index});
		}
	}

	const auto layout =
	    Layout(m_blases.size(), m_pairs.size(), area.walks.size(), top.instance_slots);
	Reserve(m_state, vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
	        layout.size);
	const auto state = m_state->BufferDeviceAddress();

	// One upload: the parameters, then the tables they point to.
	std::vector<std::byte> upload(sizeof(Parameters));
	const auto             append = [&](const auto& table) {
		upload.resize(Common::AlignUp(upload.size(), 16));
		const auto offset = upload.size();
		const auto bytes  = std::as_bytes(std::span(table));
		upload.insert(upload.end(), bytes.begin(), bytes.end());
		return offset;
	};
	const auto blases_offset             = append(blases);
	const auto pairs_offset              = append(pairs);
	const auto keys_offset               = append(m_keys);
	const auto walks_offset              = append(area.walks);
	const auto triangle_chunks_offset    = append(triangle_chunks);
	const auto trinity_tri_chunks_offset = append(trinity_tri_chunks);
	const auto box_chunks_offset         = append(box_chunks);
	auto&      stream                    = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Stream);
	const auto [mapped, base]            = stream.Map(upload.size(), 16);
	EXIT_IF(mapped == nullptr);
	const auto       table         = stream.BufferDeviceAddress() + base;
	const auto       inst_meta_bda = top.inst_meta->BufferDeviceAddress();
	const Parameters parameters {
	    .tlas               = tlas,
	    .extended_base      = LibKernel::Memory::kExtendedMemoryBase,
	    .fold               = LibKernel::Memory::kExtendedMemoryBase - LOWER_ADDRESS_SIZE,
	    .blases             = table + blases_offset,
	    .pairs              = table + pairs_offset,
	    .keys               = table + keys_offset,
	    .walks              = table + walks_offset,
	    .triangle_chunks    = table + triangle_chunks_offset,
	    .trinity_tri_chunks = table + trinity_tri_chunks_offset,
	    .box_chunks         = table + box_chunks_offset,
	    .instances          = top.instances->BufferDeviceAddress(),
	    .inst_meta          = inst_meta_bda,
	    .context            = state,
	    .blas_states        = state + sizeof(Context),
	    .pair_states        = state + layout.pair_states,
	    .walk_results       = state + layout.walk_results,
	    .missing            = state + layout.missing,
	    .instance_slots     = top.instance_slots,
	    .key_count          = static_cast<uint32_t>(m_keys.size()),
	    .page_bits          = BufferCache::CACHING_PAGEBITS,
	};
	std::memcpy(upload.data(), &parameters, sizeof(parameters));
	std::memcpy(mapped, upload.data(), upload.size());
	stream.Commit();

	m_scheduler.EndRendering();
	const auto command = m_scheduler.Current().Handle();
	using Stage  = vk::PipelineStageFlagBits2;
	using Access = vk::AccessFlagBits2;
	StageBarrier(command, Stage::eAllCommands, Access::eMemoryWrite,
	             Stage::eTransfer | Stage::eComputeShader | Stage::eAccelerationStructureBuildKHR,
	             Access::eMemoryRead | Access::eMemoryWrite);
	const Context header {
	    .valid     = 1,
	    .structure = top.structure.address,
	    .inst_meta = inst_meta_bda,
	};
	command.updateBuffer(m_state->Handle(), 0, sizeof(header), &header);
	command.fillBuffer(m_state->Handle(), sizeof(header), layout.size - sizeof(header), 0);
	StageBarrier(command, Stage::eTransfer, Access::eTransferWrite, Stage::eComputeShader,
	             Access::eShaderRead | Access::eShaderWrite);

	const auto*                    page_table = m_buffer_cache.GetBdaPageTableBuffer();
	const auto*                    faults     = m_buffer_cache.GetFaultBuffer();
	const vk::DescriptorBufferInfo infos[] {
	    {page_table->Handle(), 0, page_table->Size()},
	    {faults->Handle(), 0, faults->Size()},
	};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	for (uint32_t index = 0; index < writes.size(); ++index) {
		writes[index].dstBinding      = index;
		writes[index].descriptorCount = 1;
		writes[index].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[index].pBufferInfo     = &infos[index];
	}
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0, writes);
	const auto dispatch = [&](Mode mode, size_t groups) {
		const Push push {table, mode};
		command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
		m_graphics.RecordDeviceCheckpoint(
		    command, {
		                 .tick           = m_scheduler.CurrentTick(),
		                 .primary_hash   = tlas,
		                 .secondary_hash = static_cast<uint64_t>(mode),
		                 .kind           = GraphicContext::DeviceCheckpointKind::RayTracing,
		                 .arg0           = static_cast<uint32_t>(mode),
		                 .arg1           = static_cast<uint32_t>(groups),
		                 .arg2           = top.trinity ? 1u : 0u,
		             });
		command.dispatch(static_cast<uint32_t>(groups), 1, 1);
	};
	m_scheduler.Current().BindPipeline(vk::PipelineBindPoint::eCompute, m_walk_pipeline);
	dispatch(WalkTlas, 1);
	if (!area.walks.empty()) {
		dispatch(Walk, area.walks.size());
	}
	m_scheduler.Current().BindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	if (!triangle_chunks.empty()) {
		dispatch(Triangles, triangle_chunks.size());
	}
	if (!trinity_tri_chunks.empty()) {
		dispatch(TrinityTriangles, trinity_tri_chunks.size());
	}
	if (!box_chunks.empty()) {
		dispatch(Boxes, box_chunks.size());
	}
	StageBarrier(command, Stage::eComputeShader, Access::eShaderWrite,
	             Stage::eComputeShader | Stage::eAccelerationStructureBuildKHR,
	             Access::eShaderRead | Access::eShaderWrite | Access::eAccelerationStructureReadKHR);
	dispatch(Instances, (top.instance_slots + GroupSize - 1) / GroupSize);

	// BLAS builds in one call over disjoint scratch ranges, then the TLAS over the first.
	Reserve(m_scratch, vk::BufferUsageFlagBits::eStorageBuffer,
	        std::max(scratch_size, top.structure.build_scratch) + m_scratch_alignment);
	const auto scratch = Common::AlignUp(m_scratch->BufferDeviceAddress(), m_scratch_alignment);
	for (auto& info: builds) {
		info.scratchData.deviceAddress += scratch;
	}
	if (!builds.empty()) {
		m_graphics.RecordDeviceCheckpoint(
		    command, {
		                 .tick           = m_scheduler.CurrentTick(),
		                 .primary_hash   = tlas,
		                 .secondary_hash = 100,
		                 .kind           = GraphicContext::DeviceCheckpointKind::RayTracing,
		                 .arg0           = 100,
		                 .arg1           = static_cast<uint32_t>(builds.size()),
		                 .arg2           = top.trinity ? 1u : 0u,
		             });
		command.buildAccelerationStructuresKHR(static_cast<uint32_t>(builds.size()), builds.data(),
		                                       range_pointers.data());
	}
	StageBarrier(command, Stage::eComputeShader | Stage::eAccelerationStructureBuildKHR,
	             Access::eShaderWrite | Access::eAccelerationStructureWriteKHR,
	             Stage::eAccelerationStructureBuildKHR,
	             Access::eAccelerationStructureReadKHR | Access::eAccelerationStructureWriteKHR |
	                 Access::eShaderRead);

	const auto instances = InstanceGeometry(parameters.instances);
	vk::AccelerationStructureBuildGeometryInfoKHR info {};
	info.type                      = vk::AccelerationStructureTypeKHR::eTopLevel;
	info.flags                     = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace;
	info.dstAccelerationStructure  = top.structure.handle;
	info.geometryCount             = 1;
	info.pGeometries               = &instances;
	info.scratchData.deviceAddress = scratch;
	const vk::AccelerationStructureBuildRangeInfoKHR  range {top.instance_slots, 0, 0, 0};
	const vk::AccelerationStructureBuildRangeInfoKHR* range_pointer = &range;
	m_graphics.RecordDeviceCheckpoint(
	    command, {
	                 .tick           = m_scheduler.CurrentTick(),
	                 .primary_hash   = tlas,
	                 .secondary_hash = 101,
	                 .kind           = GraphicContext::DeviceCheckpointKind::RayTracing,
	                 .arg0           = 101,
	                 .arg1           = top.instance_slots,
	                 .arg2           = top.trinity ? 1u : 0u,
	             });
	command.buildAccelerationStructuresKHR(1, &info, &range_pointer);
	StageBarrier(command, Stage::eAccelerationStructureBuildKHR | Stage::eComputeShader,
	             Access::eAccelerationStructureWriteKHR | Access::eShaderWrite,
	             Stage::eComputeShader | Stage::eAllGraphics | Stage::eTransfer,
	             Access::eAccelerationStructureReadKHR | Access::eShaderRead |
	                 Access::eTransferRead);

	if (readback) {
		Reserve(area.buffer, vk::BufferUsageFlagBits::eTransferDst, layout.size,
		        MemoryUsage::Download);
		const vk::BufferCopy copy {0, 0, layout.size};
		command.copyBuffer(m_state->Handle(), area.buffer->Handle(), 1, &copy);
		StageBarrier(command, Stage::eTransfer, Access::eTransferWrite, Stage::eHost,
		             Access::eHostRead);
	}
	area.tick           = m_scheduler.CurrentTick();
	area.serial         = serial;
	area.tlas           = tlas;
	area.instance_slots = top.instance_slots;
	area.pairs          = m_pairs.size();
	if (top.trinity) {
		const bool has_pending = !area.walks.empty() || std::ranges::any_of(m_pairs, [](const Pair& p) {
			return p.trinity && p.active && (!p.walked || p.walking || p.malformed);
		});
		m_last_prepared_tlas  = tlas;
		m_last_prepared_state = state;
		m_last_had_pending    = has_pending;
	} else {
		m_last_prepared_tlas = 0;
	}
	return state;
}

void RayTracing::RunGarbageCollector() {
	if (++m_frame % EvictFrames != 0) {
		return;
	}
	Collect();
	m_last_prepared_tlas = 0;
	std::erase_if(m_tlases, [&](auto& entry) {
		auto& top = entry.second;
		if (top.used) {
			top.used = false;
			return false;
		}
		Retire(top.structure);
		Retire(top.instances);
		Retire(top.inst_meta);
		return true;
	});
	size_t live = 0;
	for (auto& pair: m_pairs) {
		if (!pair.used) {
			Retire(pair.structure);
			Retire(pair.boxes);
			Retire(pair.tri_nodes);
			Retire(pair.triangles);
			continue;
		}
		pair.used       = false;
		m_pairs[live++] = std::move(pair);
	}
	if (live == m_pairs.size()) {
		return;
	}
	m_pairs.resize(live);

	// Base BLASes left without pairs go too. The readbacks in flight, with the walks they carry,
	// hold the old indices and go as well.
	std::vector<bool> named(m_blases.size());
	for (const auto& pair: m_pairs) {
		if (!pair.trinity) {
			named[pair.blas] = true;
		}
	}
	std::vector<uint32_t> remap(m_blases.size());
	uint32_t              kept = 0;
	m_blas_index.clear();
	for (uint32_t index = 0; index < m_blases.size(); ++index) {
		if (!named[index]) {
			Retire(m_blases[index].triangles);
			continue;
		}
		remap[index] = kept;
		m_blas_index.emplace(m_blases[index].address, kept);
		m_blases[kept++] = std::move(m_blases[index]);
	}
	m_blases.resize(kept);
	m_pair_index.clear();
	for (uint32_t index = 0; index < m_pairs.size(); ++index) {
		auto& pair   = m_pairs[index];
		pair.walking = false;
		if (!pair.trinity) {
			pair.blas = remap[pair.blas];
		}
		const uint64_t blas_addr = pair.trinity ? pair.blas_address : m_blases[pair.blas].address;
		m_pair_index.emplace(std::pair {blas_addr, pair.root}, index);
	}
	m_keys.clear();
	for (auto& area: m_areas) {
		if (area.tick != 0 && !m_scheduler.IsFree(area.tick)) {
			Retire(area.buffer);
		}
		area.tick = 0;
	}
}

} // namespace Libs::Graphics
