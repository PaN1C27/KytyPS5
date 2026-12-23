#include "graphics/host_gpu/renderer/rayTracing.h"

#include "common/alignment.h"
#include "common/logging/log.h"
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
#include <cctype>
#include <cinttypes>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace Libs::Graphics {
bool RayTracing::ResolveBlasCompactionPolicy(const char* env_value, bool is_wine,
                                             bool is_blackwell) noexcept {
	if (env_value != nullptr && env_value[0] != '\0') {
		std::string val(env_value);
		while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) {
			val.erase(val.begin());
		}
		while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) {
			val.pop_back();
		}
		for (char& ch: val) {
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		}
		if (val == "0" || val == "off" || val == "false" || val == "no") {
			return false;
		}
		if (val == "1" || val == "on" || val == "true" || val == "yes") {
			return true;
		}
	}
	return !is_wine && !is_blackwell;
}

namespace {

enum Mode : uint32_t { Walk = 0, Triangles = 1, Boxes = 2, Instances = 3, WalkTlas = 4, TrinityTriangles = 5 };

constexpr uint32_t PairGeometry = 1;  // The geometry hash of its last build or update is known.
constexpr uint32_t PairUpdated  = 2;
constexpr uint32_t PairRebuilt  = 4;
constexpr uint32_t PairTrinity  = 8;  // Format 10 Trinity BVH8 pair.
constexpr uint32_t PairEmpty    = 16; // Trinity BVH8 pair with zero triangles.
constexpr uint32_t PairClean      = 32; // Trinity BVH8 pair unchanged since last verification.
constexpr uint32_t PairInlineWalk = 64; // Trinity BVH8 reshaped pair: same-call walk + build.
// The base BLAS root link: node 4, the first after the header, as an FP16 or FP32 box (kind 4 or 5).
constexpr uint32_t RootLink                  = 4u << 3 | 4u;
constexpr uint32_t StateAbsent               = 1; // The job met a page no buffer backs.
constexpr uint32_t GroupSize                 = 64;
constexpr uint64_t TriangleSize              = 36;
constexpr uint32_t InitialTrinityTriCapacity = 1024;
constexpr uint32_t InitialTrinityBoxCapacity = 256;

constexpr auto BuildInput = vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR;
constexpr auto BlasFlags  = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace |
                            vk::BuildAccelerationStructureFlagBitsKHR::eAllowUpdate;
constexpr auto ReshapedBlasFlags = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild;

vk::BuildAccelerationStructureFlagsKHR StaticBlasFlags(bool allow_compaction) {
	return allow_compaction
	           ? (BlasFlags | vk::BuildAccelerationStructureFlagBitsKHR::eAllowCompaction)
	           : BlasFlags;
}

bool DetectWineHost() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
	return ntdll != nullptr && GetProcAddress(ntdll, "wine_get_version") != nullptr;
#else
	return false;
#endif
}

bool ShouldEnableBlasCompaction(const GraphicContext& graphics) {
	return RayTracing::ResolveBlasCompactionPolicy(std::getenv("KYTY_RT_COMPACT"), DetectWineHost(),
	                                               graphics.IsNvidiaBlackwell());
}

uint32_t ReshapedCapacity(uint32_t count, uint32_t existing) {
	if (existing >= count && existing >= 64u) {
		return existing;
	}
	const uint32_t wanted = std::max<uint32_t>(count + (count >> 1) + 64u, 64u);
	return static_cast<uint32_t>(std::bit_ceil(uint64_t {wanted}));
}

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
	uint32_t          walk_index;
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

void StageBarrier(const CommandBuffer& command, vk::PipelineStageFlags2 src_stage,
                  vk::AccessFlags2 src_access, vk::PipelineStageFlags2 dst_stage,
                  vk::AccessFlags2 dst_access) {
	const vk::MemoryBarrier2 barrier {.srcStageMask  = src_stage,
	                                  .srcAccessMask = src_access,
	                                  .dstStageMask  = dst_stage,
	                                  .dstAccessMask = dst_access};
	command.QueueMemoryBarrier(barrier);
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
	m_compaction_enabled = ShouldEnableBlasCompaction(m_graphics);
	if (!m_compaction_enabled && m_graphics.IsNvidiaBlackwell() &&
	    std::getenv("KYTY_RT_COMPACT") == nullptr) {
		LOGF("RayTracing: auto-disabling static BLAS compaction on NVIDIA Blackwell "
		     "(set KYTY_RT_COMPACT=1 to override)\n");
	}
	if (const char* diag = std::getenv("KYTY_RT_DIAG");
	    diag != nullptr && diag[0] != '\0' && std::strcmp(diag, "0") != 0) {
		m_diag_enabled = true;
		LOGF("KYTY_RT_DIAG: enabled (blas_compaction=%s)\n", m_compaction_enabled ? "on" : "off");
	}
	m_context.RegisterRayTracing(this);
}

RayTracing::~RayTracing() {
	if (m_diag_enabled) {
		LogDiagSummary("shutdown");
	}
	m_context.UnregisterRayTracing(this);
	const auto device = m_graphics.device;
	for (auto& batch: m_compact_batches) {
		if (batch.pool != nullptr) {
			device.destroyQueryPool(batch.pool, nullptr);
			batch.pool = nullptr;
		}
	}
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
	structure.allocated_size = structure.buffer->Size();
	structure.as_size        = sizes.accelerationStructureSize;
	structure.build_flags    = flags;
	structure.capacity       = capacities.empty() ? 0u : capacities[0];
	structure.capacity2      = capacities.size() > 1 ? capacities[1] : 0u;
	structure.geometry_count = static_cast<uint32_t>(geometries.size());
	structure.compacted      = false;
}

// Retired buffers and structures outlive the commands recorded so far.
void RayTracing::Retire(std::unique_ptr<Buffer>& buffer) {
	if (buffer) {
		m_scheduler.DeferRelease([retired = std::move(buffer)] {});
	}
}

void RayTracing::Retire(Structure& structure) {
	if (structure.handle) {
		m_scheduler.DeferRelease([device = m_graphics.device, handle = structure.handle,
		                          retired = std::move(structure.buffer)] {
			device.destroyAccelerationStructureKHR(handle, nullptr);
		});
		structure.handle         = nullptr;
		structure.address        = 0;
		structure.allocated_size = 0;
		structure.as_size        = 0;
		structure.build_flags    = {};
		structure.capacity       = 0;
		structure.capacity2      = 0;
		structure.geometry_count = 0;
		structure.compacted      = false;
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

void RayTracing::LogDiagSummary(const char* tag) const {
	LOGF("KYTY_RT_DIAG[%s]: prepare=%" PRIu64 " reuse=%" PRIu64 " full=%" PRIu64
	     " skip_busy=%" PRIu64 " area_wait=%" PRIu64 " | valid=%" PRIu64 " invalid=%" PRIu64
	     " max_streak=%" PRIu64 " | untracked=%" PRIu64 " tracked=%" PRIu64
	     " dirtied_tlas=%" PRIu64 " dirtied_pair=%" PRIu64 " | builds=%" PRIu64
	     " updates=%" PRIu64 " walks=%" PRIu64 " inline_walks=%" PRIu64
	     " inline_overflows=%" PRIu64 " walk_resize=%" PRIu64 " walk_absent=%" PRIu64
	     " walk_malformed=%" PRIu64 " | gc=%" PRIu64 " evict_tlas=%" PRIu64
	     " evict_pair=%" PRIu64 " drop_area=%" PRIu64 " | tlases=%zu pairs=%zu\n",
	     tag, m_diag.prepare_calls, m_diag.fast_reuse_hits, m_diag.full_mirror_runs,
	     m_diag.readback_skipped_busy, m_diag.area_wait_stalls, m_diag.valid_readbacks,
	     m_diag.invalid_readbacks, m_diag.max_invalid_streak, m_diag.untracked_writes_drained,
	     m_diag.tracked_writes_drained, m_diag.tracked_tlases_dirtied,
	     m_diag.tracked_pairs_dirtied, m_diag.blas_builds, m_diag.blas_updates,
	     m_diag.walk_dispatches, m_diag.inline_walks, m_diag.inline_walk_overflows,
	     m_diag.walk_resizes, m_diag.walk_absent, m_diag.walk_malformed, m_diag.gc_passes,
	     m_diag.gc_tlases_evicted, m_diag.gc_pairs_evicted, m_diag.gc_areas_dropped,
	     m_tlases.size(), m_pairs.size());
	LOGF("KYTY_RT_DIAG[%s] inv_reasons: tlas_fail=%" PRIu64 " tlas_overflow=%" PRIu64
	     " missing=%" PRIu64 " unready_walk=%" PRIu64 " unready_malformed=%" PRIu64
	     " unready_unwalked=%" PRIu64 " unready_other=%" PRIu64 " ps_absent=%" PRIu64
	     " ps_malformed=%" PRIu64 " links=%" PRIu64 " topo=%" PRIu64 " geom=%" PRIu64
	     " geom_unk=%" PRIu64 " unmirrorable_or_absent=%" PRIu64 "\n",
	     tag, m_diag.inv_tlas_walk_fail, m_diag.inv_tlas_slot_overflow, m_diag.inv_missing_pairs,
	     m_diag.inv_used_unready_walking, m_diag.inv_used_unready_malformed,
	     m_diag.inv_used_unready_not_walked, m_diag.inv_used_unready_other,
	     m_diag.inv_used_ps_absent, m_diag.inv_used_ps_malformed, m_diag.inv_used_links_mismatch,
	     m_diag.inv_used_topo_mismatch, m_diag.inv_used_geom_mismatch, m_diag.inv_used_geom_unknown,
	     m_diag.inv_unmirrorable_or_tlas_absent);
	const double from_mb = static_cast<double>(m_diag.blas_compacted_from_bytes) / (1024.0 * 1024.0);
	const double to_mb   = static_cast<double>(m_diag.blas_compacted_to_bytes) / (1024.0 * 1024.0);
	LOGF("KYTY_RT_DIAG[%s] compaction: enabled=%u queries=%" PRIu64 " compacted=%" PRIu64
	     " saved=%.2f MB (from %.2f MB to %.2f MB)\n",
	     tag, m_compaction_enabled ? 1u : 0u, m_diag.blas_compaction_queries,
	     m_diag.blas_compactions, from_mb - to_mb, from_mb, to_mb);
}

void RayTracing::DrainMemoryWrites() {
	if (m_untracked_write.exchange(false, std::memory_order_acq_rel)) {
		if (m_diag_enabled) {
			++m_diag.untracked_writes_drained;
		}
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
	if (m_diag_enabled) {
		++m_diag.tracked_writes_drained;
	}
	for (auto& [addr, top]: m_tlases) {
		if (!top.trinity || top.dirty) {
			continue;
		}
		if (top.byte_size == 0 || pending.Intersects(addr, top.byte_size)) {
			top.dirty = true;
			if (m_diag_enabled) {
				++m_diag.tracked_tlases_dirtied;
			}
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
				if (m_diag_enabled) {
					++m_diag.tracked_pairs_dirtied;
				}
			}
		} else if (!(pair.walked && !pair.malformed && pair.opaque_count == 0 &&
		             pair.nonopaque_count == 0 && pair.box_count == 0)) {
			pair.dirty = true;
			if (m_diag_enabled) {
				++m_diag.tracked_pairs_dirtied;
			}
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
			break;
		}
		Apply(area);
	}
	CollectCompactions();
}

bool RayTracing::IsPairCompactionEligible(const Pair& pair, uint64_t update_serial,
                                          vk::AccelerationStructureKHR src_handle) const {
	if (src_handle == nullptr || pair.structure.handle != src_handle ||
	    pair.update_serial != update_serial || !pair.built || pair.structure.compacted ||
	    pair.dynamic || pair.reshaped || !pair.geometry_known) {
		return false;
	}
	if (pair.trinity) {
		return !pair.dirty && !pair.malformed && pair.active && pair.walked && !pair.walking;
	}
	if (pair.blas >= m_blases.size()) {
		return false;
	}
	const auto& blas = m_blases[pair.blas];
	if (blas.dynamic || blas.reshaped || !blas.known || pair.topology != blas.topology) {
		return false;
	}
	if ((pair.root & ~1u) == RootLink &&
	    (pair.count != blas.end - blas.begin || pair.first != blas.begin)) {
		return false;
	}
	return true;
}

bool RayTracing::HasEligibleReadyCompactions() const {
	for (const auto& rc: m_ready_compactions) {
		const auto it = m_pair_index.find({rc.blas_address, rc.root});
		if (it != m_pair_index.end() &&
		    IsPairCompactionEligible(m_pairs[it->second], rc.update_serial, rc.src_handle)) {
			return true;
		}
	}
	return false;
}

void RayTracing::CollectCompactions() {
	if (!m_compaction_enabled) {
		return;
	}
	for (auto& batch: m_compact_batches) {
		if (batch.tick == 0 || !m_scheduler.IsFree(batch.tick)) {
			continue;
		}
		batch.tick = 0;
		if (batch.entries.empty() || batch.pool == nullptr) {
			batch.entries.clear();
			continue;
		}
		std::vector<uint64_t> sizes(batch.entries.size(), 0);
		const auto            res = m_graphics.device.getQueryPoolResults(
            batch.pool, 0, static_cast<uint32_t>(batch.entries.size()),
            sizes.size() * sizeof(uint64_t), sizes.data(), sizeof(uint64_t),
            vk::QueryResultFlagBits::e64);
		if (res == vk::Result::eSuccess) {
			for (size_t i = 0; i < batch.entries.size(); ++i) {
				const auto& entry = batch.entries[i];
				const auto  it    = m_pair_index.find({entry.blas_address, entry.root});
				if (it == m_pair_index.end()) {
					continue;
				}
				const auto& pair = m_pairs[it->second];
				if (!IsPairCompactionEligible(pair, entry.update_serial, entry.src_handle)) {
					continue;
				}
				const uint64_t compacted_size  = sizes[i];
				const uint64_t compacted_alloc = Common::AlignUp(compacted_size, 256ull);
				if (compacted_size > 0 && compacted_size < pair.structure.as_size &&
				    compacted_alloc + MinCompactableBytes <= pair.structure.allocated_size &&
				    compacted_alloc * 10ull <= pair.structure.allocated_size * 9ull) {
					m_ready_compactions.push_back({
					    .blas_address   = entry.blas_address,
					    .root           = entry.root,
					    .update_serial  = entry.update_serial,
					    .src_handle     = entry.src_handle,
					    .compacted_size = compacted_size,
					});
				}
			}
		}
		batch.entries.clear();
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
	if (m_diag_enabled) {
		if (context.valid != 0) {
			++m_diag.valid_readbacks;
			m_diag.invalid_streak = 0;
		} else {
			++m_diag.invalid_readbacks;
			++m_diag.invalid_streak;
			if (m_diag.invalid_streak > m_diag.max_invalid_streak) {
				m_diag.max_invalid_streak = m_diag.invalid_streak;
			}
			bool        classified = false;
			std::string reasons;
			std::string detail;
			uint32_t    detail_count = 0;
			const auto  add_reason   = [&](const char* r) {
				if (!reasons.empty()) {
					reasons += ',';
				}
				reasons += r;
				classified = true;
			};
			if (context.instances == ~0u) {
				++m_diag.inv_tlas_walk_fail;
				add_reason("tlas_fail");
			} else if (context.instances > area.instance_slots) {
				++m_diag.inv_tlas_slot_overflow;
				add_reason("tlas_overflow");
			}
			if (context.missing_count > 0) {
				++m_diag.inv_missing_pairs;
				add_reason("missing");
			}
			bool r_walk = false, r_malf = false, r_unw = false, r_oth = false;
			bool r_abs = false, r_pmalf = false, r_lnk = false, r_topo = false;
			bool r_geom = false, r_gunk = false;
			for (size_t i = 0; i < area.diag_pairs.size(); ++i) {
				PairState ps {};
				std::memcpy(&ps, data + layout.pair_states + sizeof(ps) * i, sizeof(ps));
				if (ps.used == 0) {
					continue;
				}
				const auto& snap        = area.diag_pairs[i];
				const bool  empty       = (snap.flags & PairEmpty) != 0;
				const bool  clean       = (snap.flags & PairClean) != 0;
				const bool  inline_walk = (snap.flags & PairInlineWalk) != 0;
				const char* pwhy        = nullptr;
				if (inline_walk) {
					WalkResult wr {};
					if (snap.walk_index < area.walks.size()) {
						std::memcpy(&wr, data + layout.walk_results + sizeof(wr) * snap.walk_index,
						            sizeof(wr));
					}
					if (!snap.has_structure) {
						r_oth = true;
						pwhy  = "inline_no_as";
					} else if ((wr.fail & StateAbsent) != 0) {
						r_abs = true;
						pwhy  = "inline_walk_absent";
					} else if (wr.fail != 0) {
						r_malf = true;
						pwhy   = "inline_walk_malf";
					} else if (wr.count > snap.inline_cap0 || wr.nonopaque > snap.inline_cap2 ||
					           wr.boxes > snap.box_capacity) {
						r_oth = true;
						pwhy  = "inline_overflow";
					} else if ((ps.fail & StateAbsent) != 0) {
						r_abs = true;
						pwhy  = "ps_absent";
					} else if (ps.fail != 0) {
						r_pmalf = true;
						pwhy    = "ps_malformed";
					}
				} else if (!empty && !snap.has_structure) {
					if (snap.walking) {
						r_walk = true;
						pwhy   = "unready_walk";
					} else if (snap.malformed) {
						r_malf = true;
						pwhy   = "unready_malformed";
					} else if (!snap.walked) {
						r_unw = true;
						pwhy  = "unready_unwalked";
					} else {
						r_oth = true;
						pwhy  = "unready_other";
					}
				} else if (!clean) {
					if ((ps.fail & StateAbsent) != 0) {
						r_abs = true;
						pwhy  = "ps_absent";
					} else if (ps.fail != 0) {
						r_pmalf = true;
						pwhy    = "ps_malformed";
					} else if (ps.links != snap.links) {
						r_lnk = true;
						pwhy  = "links";
					} else if (!empty && ps.topology != snap.topology) {
						r_topo = true;
						pwhy   = "topo";
					} else if (!empty && (snap.flags & PairUpdated) == 0) {
						if ((snap.flags & PairGeometry) != 0) {
							if (ps.geometry != snap.geometry) {
								r_geom = true;
								pwhy   = "geom";
							}
						} else {
							r_gunk = true;
							pwhy   = "geom_unk";
						}
					}
				}
				if (pwhy != nullptr && detail_count < 4 && m_diag.invalid_samples_logged < 48) {
					char buf[256];
					std::snprintf(
					    buf, sizeof(buf),
					    " p[%zu]{addr=0x%" PRIx64 " root=0x%x o=%u no=%u box=%u cap=%u/%u f=0x%x "
					    "dwmbad=%u%u%u%u%u%u psf=0x%x why=%s}",
					    i, snap.blas_address, snap.root, snap.opaque_count, snap.nonopaque_count,
					    snap.box_count, snap.tri_capacity, snap.box_capacity, snap.flags,
					    snap.dynamic ? 1u : 0u, snap.walked ? 1u : 0u, snap.walking ? 1u : 0u,
					    snap.built ? 1u : 0u, snap.active ? 1u : 0u, snap.dirty ? 1u : 0u,
					    ps.fail, pwhy);
					detail += buf;
					++detail_count;
				}
			}
			if (r_walk) { ++m_diag.inv_used_unready_walking; add_reason("unready_walk"); }
			if (r_malf) { ++m_diag.inv_used_unready_malformed; add_reason("unready_malformed"); }
			if (r_unw) { ++m_diag.inv_used_unready_not_walked; add_reason("unready_unwalked"); }
			if (r_oth) { ++m_diag.inv_used_unready_other; add_reason("unready_other"); }
			if (r_abs) { ++m_diag.inv_used_ps_absent; add_reason("ps_absent"); }
			if (r_pmalf) { ++m_diag.inv_used_ps_malformed; add_reason("ps_malformed"); }
			if (r_lnk) { ++m_diag.inv_used_links_mismatch; add_reason("links"); }
			if (r_topo) { ++m_diag.inv_used_topo_mismatch; add_reason("topo"); }
			if (r_geom) { ++m_diag.inv_used_geom_mismatch; add_reason("geom"); }
			if (r_gunk) { ++m_diag.inv_used_geom_unknown; add_reason("geom_unk"); }
			if (!classified) {
				++m_diag.inv_unmirrorable_or_tlas_absent;
				reasons = "unmirrorable_or_tlas_absent";
			}
			if (m_diag.invalid_samples_logged < 48) {
				++m_diag.invalid_samples_logged;
				LOGF("KYTY_RT_DIAG invalid #%" PRIu64 " serial=%" PRIu64 " streak=%" PRIu64
				     " tlas=0x%" PRIx64 " inst=%u/%u miss=%u walks=%zu reasons=[%s]%s\n",
				     m_diag.invalid_readbacks, area.serial, m_diag.invalid_streak, area.tlas,
				     context.instances, area.instance_slots, context.missing_count,
				     area.walks.size(), reasons.c_str(), detail.c_str());
			}
		}
		if ((m_diag.valid_readbacks + m_diag.invalid_readbacks) % 64 == 0) {
			LogDiagSummary("periodic");
		}
	}
	area.diag_pairs.clear();
	// Instance counts past the device limit keep the mirror invalid.
	const bool area_had_async_walks =
	    std::ranges::any_of(area.walk_is_inline, [](uint8_t is_inline) { return is_inline == 0u; }) ||
	    area.walk_is_inline.size() < area.walks.size();
	bool       any_change = context.valid == 0 || context.missing_count > 0 || area_had_async_walks;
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
				if (pair.rebuild_count < 255) {
					++pair.rebuild_count;
				}
				if (pair.rebuild_count >= 2) {
					pair.reshaped = true;
				}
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
			if (pair.rebuild_count < 255) {
				++pair.rebuild_count;
			}
			pair.reshaped       = true;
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
		const bool is_inline  = walk < area.walk_is_inline.size() && area.walk_is_inline[walk] != 0u;
		auto&      pair       = m_pairs[pair_index];
		WalkResult result {};
		std::memcpy(&result, data + layout.walk_results + sizeof(result) * walk, sizeof(result));
		if (!is_inline) {
			pair.walking = false;
		}
		if (pair.trinity) {
			bool state_used = true;
			if (pair_index < area.pairs) {
				PairState ps {};
				std::memcpy(&ps, data + layout.pair_states + sizeof(ps) * pair_index, sizeof(ps));
				state_used = ps.used != 0;
			}
			if (is_inline) {
				const bool is_latest = area.serial == pair.update_serial;
				if ((result.fail & StateAbsent) != 0) {
					if (m_diag_enabled) {
						++m_diag.walk_absent;
					}
					if (is_latest) {
						pair.built = false;
					}
					pair.dirty = true;
					any_change = true;
					if (!state_used) {
						pair.active = false;
					}
					continue;
				}
				if (result.fail != 0) {
					if (m_diag_enabled) {
						++m_diag.walk_malformed;
					}
					if (is_latest) {
						pair.walked          = true;
						pair.malformed       = true;
						pair.built           = false;
						pair.geometry_known  = false;
						pair.opaque_count    = 0;
						pair.nonopaque_count = 0;
						pair.box_count       = 0;
					}
					if (!state_used) {
						pair.active = false;
					}
					continue;
				}
				const bool fits = result.count <= pair.structure.capacity &&
				                  result.nonopaque <= pair.structure.capacity2 &&
				                  result.boxes <= pair.box_capacity;
				if (!fits) {
					if (m_diag_enabled) {
						++m_diag.inline_walk_overflows;
					}
					pair.opaque_count    = std::max(pair.opaque_count, result.count);
					pair.nonopaque_count = std::max(pair.nonopaque_count, result.nonopaque);
					pair.box_count       = std::max(pair.box_count, result.boxes);
					if (result.boxes > pair.box_capacity) {
						pair.box_capacity = ReshapedCapacity(result.boxes, 0u);
					}
					pair.malformed = false;
					pair.built     = false;
					pair.dirty     = true;
					any_change     = true;
					continue;
				}
				uint64_t new_begin = pair.blas_address;
				uint64_t new_size  = 0;
				if (result.end_unit > result.first) {
					new_begin = pair.blas_address + uint64_t {result.first} * 64ull;
					new_size  = uint64_t {result.end_unit - result.first} * 64ull;
				}
				const bool range_grew =
				    new_size != 0 &&
				    (pair.blas_range_size == 0 || new_begin < pair.blas_range_begin ||
				     new_begin + new_size > pair.blas_range_begin + pair.blas_range_size);
				if (new_size != 0) {
					m_context.ExpandRayTracingTrackedRange(new_begin, new_size);
				}
				if (is_latest) {
					pair.walked           = true;
					pair.malformed        = false;
					pair.opaque_count     = result.count;
					pair.nonopaque_count  = result.nonopaque;
					pair.box_count        = result.boxes;
					pair.links            = result.links;
					pair.topology         = result.topology;
					pair.blas_range_begin = new_begin;
					pair.blas_range_size  = new_size;
				}
				if (range_grew) {
					pair.dirty = true;
					any_change = true;
				}
				continue;
			}
			if (pair.reshaped && area.serial < pair.update_serial) {
				continue;
			}
			if ((result.fail & StateAbsent) != 0) {
				if (m_diag_enabled) {
					++m_diag.walk_absent;
				}
				if (!state_used) {
					pair.active = false;
				}
				continue;
			}
			if (result.fail != 0) {
				if (m_diag_enabled) {
					++m_diag.walk_malformed;
				}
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
				if (m_diag_enabled) {
					++m_diag.walk_resizes;
				}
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
	if (m_diag_enabled) {
		++m_diag.prepare_calls;
	}
	if (m_scheduler.Active() && m_context.GetRenderExecutor().HasPendingIndirectDispatches()) {
		m_context.GetRenderExecutor().FlushPendingIndirectDispatches(m_scheduler.Current());
	}
	Collect();
	DrainMemoryWrites();
	if (const auto top_it = m_tlases.find(tlas);
	    top_it != m_tlases.end() && top_it->second.trinity && top_it->second.byte_size != 0 &&
	    !top_it->second.dirty && top_it->second.last_valid && m_last_prepared_tlas == tlas &&
	    m_last_prepared_state != 0 && m_state != nullptr &&
	    m_last_prepared_state == m_state->BufferDeviceAddress() && !m_last_had_pending &&
	    !HasEligibleReadyCompactions()) {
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
			if (m_diag_enabled) {
				++m_diag.fast_reuse_hits;
			}
			return m_last_prepared_state;
		}
	}
	if (m_diag_enabled) {
		++m_diag.full_mirror_runs;
	}
	// A TLAS with no readback in flight waits for an area, so calls over other TLASes cannot take
	// every area from it.
	const auto busy = [&](const Area& area) { return area.tick != 0 && area.tlas == tlas; };
	if (m_areas[m_next_area].tick != 0 && std::ranges::none_of(m_areas, busy)) {
		if (m_diag_enabled) {
			++m_diag.area_wait_stalls;
		}
		m_scheduler.Wait(m_areas[m_next_area].tick);
		Collect();
	}
	Area       unread;
	const bool readback = m_areas[m_next_area].tick == 0;
	if (m_diag_enabled && !readback) {
		++m_diag.readback_skipped_busy;
	}
	auto&      area     = readback ? m_areas[m_next_area] : unread;
	if (readback) {
		m_next_area = (m_next_area + 1) % Areas;
	}
	const auto serial = ++m_serial;

	struct PendingCopy {
		vk::AccelerationStructureKHR src = nullptr;
		vk::AccelerationStructureKHR dst = nullptr;
	};
	std::vector<PendingCopy> pending_copies;
	std::vector<Structure>   retired_compacted_sources;
	if (m_compaction_enabled && !m_ready_compactions.empty()) {
		std::vector<ReadyCompaction> remaining;
		remaining.reserve(m_ready_compactions.size());
		for (const auto& rc: m_ready_compactions) {
			const auto it = m_pair_index.find({rc.blas_address, rc.root});
			if (it == m_pair_index.end()) {
				continue;
			}
			auto& pair = m_pairs[it->second];
			if (!IsPairCompactionEligible(pair, rc.update_serial, rc.src_handle)) {
				continue;
			}
			// Reader-pinned guard: never compact a BLAS while its last build/reader tick is in flight.
			if (pair.last_built_tick != 0 && !m_scheduler.IsFree(pair.last_built_tick)) {
				remaining.push_back(rc);
				continue;
			}
			if (pending_copies.size() >= MaxCompactionsPerPrepare) {
				remaining.push_back(rc);
				continue;
			}
			const uint64_t compacted_alloc = Common::AlignUp(rc.compacted_size, 256ull);
			auto           dst_buffer      = std::make_unique<Buffer>(
                m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
                vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR |
                    vk::BufferUsageFlagBits::eShaderDeviceAddress,
                compacted_alloc);
			vk::AccelerationStructureCreateInfoKHR create {};
			create.buffer = dst_buffer->Handle();
			create.offset = 0;
			create.size   = rc.compacted_size;
			create.type   = vk::AccelerationStructureTypeKHR::eBottomLevel;
			vk::AccelerationStructureKHR dst_handle = nullptr;
			RequireVulkanSuccess(
			    m_graphics.device.createAccelerationStructureKHR(&create, nullptr, &dst_handle),
			    "create compacted BLAS");
			const vk::AccelerationStructureDeviceAddressInfoKHR addr_info {.accelerationStructure =
			                                                                   dst_handle};
			const auto dst_addr = m_graphics.device.getAccelerationStructureAddressKHR(&addr_info);

			Structure      old_structure = std::move(pair.structure);
			const uint64_t old_alloc     = old_structure.allocated_size;
			pair.structure.buffer        = std::move(dst_buffer);
			pair.structure.handle        = dst_handle;
			pair.structure.address       = dst_addr;
			pair.structure.build_scratch = old_structure.build_scratch;
			pair.structure.update_scratch = old_structure.update_scratch;
			pair.structure.allocated_size = compacted_alloc;
			pair.structure.as_size        = rc.compacted_size;
			pair.structure.build_flags    = old_structure.build_flags;
			pair.structure.capacity       = old_structure.capacity;
			pair.structure.capacity2      = old_structure.capacity2;
			pair.structure.geometry_count = old_structure.geometry_count;
			pair.structure.compacted      = true;
			pair.last_built_tick          = m_scheduler.CurrentTick();

			// Multi-TLAS reader safety: any sibling TLAS could still reference the replaced BLAS
			// device address; mark sibling TLASes dirty so they rebuild before next trace.
			for (auto& [other_addr, other_top]: m_tlases) {
				if (other_addr != tlas) {
					other_top.dirty = true;
				}
			}

			pending_copies.push_back({old_structure.handle, dst_handle});
			retired_compacted_sources.push_back(std::move(old_structure));
			++m_diag.blas_compactions;
			m_diag.blas_compacted_from_bytes += old_alloc;
			m_diag.blas_compacted_to_bytes += compacted_alloc;
			m_last_prepared_tlas = 0;
		}
		m_ready_compactions = std::move(remaining);
	}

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
	std::vector<CompactPending>          new_compact_queries;
	area.walks.clear();
	area.walk_is_inline.clear();
	area.verified.clear();
	bool has_inline_walks = false;
	bool has_async_walks  = false;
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
				    .walk_index   = ~0u,
				};
				continue;
			}
			if (pair.malformed && pair.dirty) {
				pair.malformed = false;
				pair.walked    = false;
			}
			if (pair.reshaped) {
				const bool has_tracked_range =
				    pair.blas_range_size != 0 ||
				    (pair.walked && !pair.malformed && pair.opaque_count == 0 &&
				     pair.nonopaque_count == 0 && pair.box_count == 0);
				const bool clean_reshaped =
				    !pair.malformed && !pair.dirty && pair.built && pair.walked &&
				    has_tracked_range && pair.structure.handle != nullptr &&
				    pair.structure.build_flags == ReshapedBlasFlags &&
				    pair.tri_nodes != nullptr;
				if (clean_reshaped) {
					pairs[index] = {
					    .structure    = pair.structure.address,
					    .boxes        = pair.boxes ? pair.boxes->BufferDeviceAddress() : 0,
					    .blas_address = pair.blas_address,
					    .tri_nodes    = pair.tri_nodes->BufferDeviceAddress(),
					    .triangles    = 0,
					    .blas         = ~0u,
					    .root         = pair.root,
					    .first        = pair.structure.capacity,
					    .count        = pair.structure.capacity2,
					    .topology     = pair.topology,
					    .links        = pair.links,
					    .box_count    = pair.box_count,
					    .box_capacity = pair.box_capacity,
					    .tri_capacity = pair.tri_capacity,
					    .geometry     = pair.geometry,
					    .flags        = PairTrinity | PairClean,
					    .walk_index   = ~0u,
					};
					continue;
				}
				if (pair.malformed) {
					pairs[index] = {
					    .structure    = 0,
					    .boxes        = pair.boxes ? pair.boxes->BufferDeviceAddress() : 0,
					    .blas_address = pair.blas_address,
					    .tri_nodes    = pair.tri_nodes ? pair.tri_nodes->BufferDeviceAddress() : 0,
					    .triangles    = 0,
					    .blas         = ~0u,
					    .root         = pair.root,
					    .topology     = pair.topology,
					    .links        = pair.links,
					    .box_count    = pair.box_count,
					    .box_capacity = pair.box_capacity,
					    .tri_capacity = pair.tri_capacity,
					    .geometry     = pair.geometry,
					    .flags        = PairTrinity,
					    .walk_index   = ~0u,
					};
					continue;
				}
				const bool has_reshaped_as = pair.structure.handle != nullptr &&
				                             pair.structure.build_flags == ReshapedBlasFlags &&
				                             pair.structure.geometry_count == 2u;
				const uint32_t cap0 = ReshapedCapacity(
				    pair.opaque_count, has_reshaped_as ? pair.structure.capacity : 0u);
				const uint32_t cap2 = ReshapedCapacity(
				    pair.nonopaque_count, has_reshaped_as ? pair.structure.capacity2 : 0u);
				const uint32_t needed_tris = cap0 + cap2;
				if (pair.tri_capacity < needed_tris) {
					pair.tri_capacity =
					    static_cast<uint32_t>(std::bit_ceil(std::max<uint64_t>(needed_tris, 64u)));
				}
				const uint32_t min_boxes = ReshapedCapacity(pair.box_count, pair.box_capacity);
				if (pair.box_capacity < min_boxes) {
					pair.box_capacity = min_boxes;
				}
				Reserve(pair.tri_nodes, {}, 4ull * pair.tri_capacity);
				Reserve(pair.triangles, BuildInput, TriangleSize * pair.tri_capacity);
				Reserve(pair.boxes, {}, 4ull * pair.box_capacity);
				if (!has_reshaped_as || pair.structure.capacity < cap0 ||
				    pair.structure.capacity2 < cap2) {
					std::array<vk::AccelerationStructureGeometryKHR, 2> create_geos {
					    TriangleGeometry(0, cap0, true),
					    TriangleGeometry(0, cap2, false),
					};
					const std::array<uint32_t, 2> create_counts {cap0, cap2};
					Create(pair.structure, create_geos,
					       vk::AccelerationStructureTypeKHR::eBottomLevel, ReshapedBlasFlags,
					       create_counts);
				}
				const uint32_t walk_idx = static_cast<uint32_t>(area.walks.size());
				area.walks.push_back(index);
				area.walk_is_inline.push_back(1u);
				has_inline_walks = true;

				pair.built          = true;
				pair.walked         = true;
				pair.dirty          = false;
				pair.update_serial  = serial;
				pair.geometry_known = false;

				const auto   tri_write_addr = pair.triangles->BufferDeviceAddress();
				const size_t first_geo      = geometries.size();
				const size_t first_range    = ranges.size();
				geometries.push_back(TriangleGeometry(tri_write_addr, cap0, true));
				ranges.push_back({cap0, 0, 0, 0});
				const auto nonopaque_addr =
				    tri_write_addr + TriangleSize * (pair.tri_capacity - cap2);
				geometries.push_back(TriangleGeometry(nonopaque_addr, cap2, false));
				ranges.push_back({cap2, 0, 0, 0});

				vk::AccelerationStructureBuildGeometryInfoKHR info {};
				info.type                      = vk::AccelerationStructureTypeKHR::eBottomLevel;
				info.flags                     = ReshapedBlasFlags;
				info.mode                      = vk::BuildAccelerationStructureModeKHR::eBuild;
				info.srcAccelerationStructure  = nullptr;
				info.dstAccelerationStructure  = pair.structure.handle;
				info.geometryCount             = 2u;
				info.pGeometries               = &geometries[first_geo];
				info.scratchData.deviceAddress = scratch_size;
				scratch_size +=
				    Common::AlignUp(pair.structure.build_scratch, m_scratch_alignment);
				builds.push_back(info);
				range_pointers.push_back(&ranges[first_range]);
				if (m_diag_enabled) {
					++m_diag.blas_builds;
					++m_diag.inline_walks;
				}
				for (uint32_t tri = 0; tri < cap0 + cap2; tri += GroupSize) {
					trinity_tri_chunks.push_back({index, tri});
				}
				pairs[index] = {
				    .structure    = pair.structure.address,
				    .boxes        = pair.boxes->BufferDeviceAddress(),
				    .blas_address = pair.blas_address,
				    .tri_nodes    = pair.tri_nodes->BufferDeviceAddress(),
				    .triangles    = tri_write_addr,
				    .blas         = ~0u,
				    .root         = pair.root,
				    .first        = cap0,
				    .count        = cap2,
				    .topology     = pair.topology,
				    .links        = pair.links,
				    .box_count    = pair.box_count,
				    .box_capacity = pair.box_capacity,
				    .tri_capacity = pair.tri_capacity,
				    .geometry     = pair.geometry,
				    .flags        = PairTrinity | PairInlineWalk | PairUpdated,
				    .walk_index   = walk_idx,
				};
				continue;
			}
			if (!pair.walked && !pair.walking) {
				if (pair.tri_capacity == 0) {
					pair.tri_capacity = InitialTrinityTriCapacity;
				}
				if (pair.box_capacity == 0) {
					pair.box_capacity = InitialTrinityBoxCapacity;
				}
				Reserve(pair.tri_nodes, {}, 4ull * pair.tri_capacity);
				Reserve(pair.boxes, {}, 4ull * pair.box_capacity);
				area.walks.push_back(index);
				area.walk_is_inline.push_back(0u);
				has_async_walks = true;
				pair.walking    = true;
			}
			const uint32_t total = pair.opaque_count + pair.nonopaque_count;
			const bool     empty = pair.walked && !pair.malformed && total == 0;
			if (pair.walked && !pair.malformed && total != 0 && total <= pair.tri_capacity &&
			    pair.box_count <= pair.box_capacity) {
				Reserve(pair.triangles, BuildInput, TriangleSize * pair.tri_capacity);
			}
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
			const bool want_update =
			    ready && pair.built && !clean &&
			    (pair.dynamic || (!pair.geometry_known && m_applied >= pair.update_serial));
			const bool rebuild =
			    ready && (!pair.built || (want_update && pair.structure.compacted));
			const bool     update        = want_update && !rebuild;
			const uint32_t geo_count     = pair.nonopaque_count > 0 ? 2u : 1u;
			const auto     desired_flags = StaticBlasFlags(m_compaction_enabled && !pair.dynamic);
			if (rebuild && (pair.structure.compacted ||
			                pair.structure.build_flags != desired_flags ||
			                pair.structure.geometry_count != geo_count ||
			                pair.structure.capacity < pair.opaque_count ||
			                pair.structure.capacity2 < pair.nonopaque_count)) {
				std::array<vk::AccelerationStructureGeometryKHR, 2> create_geos {
				    TriangleGeometry(0, pair.opaque_count, true),
				    TriangleGeometry(0, pair.nonopaque_count, false),
				};
				const std::array<uint32_t, 2> create_counts {pair.opaque_count,
				                                             pair.nonopaque_count};
				Create(pair.structure, std::span {create_geos.data(), geo_count},
				       vk::AccelerationStructureTypeKHR::eBottomLevel, desired_flags,
				       std::span {create_counts.data(), geo_count});
			}
			vk::DeviceAddress tri_write_addr = 0;
			if (rebuild || update) {
				pair.built           = true;
				pair.update_serial   = serial;
				pair.last_built_tick = m_scheduler.CurrentTick();
				pair.geometry_known  = false;
				if (rebuild) {
					pair.compaction_queried = false;
				}
				tri_write_addr           = pair.triangles->BufferDeviceAddress();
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
				info.flags                     = pair.structure.build_flags;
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
				if (m_compaction_enabled && readback && !update && !pair.dynamic &&
				    !pair.reshaped && !pair.structure.compacted && !pair.compaction_queried &&
				    (pair.structure.build_flags &
				     vk::BuildAccelerationStructureFlagBitsKHR::eAllowCompaction) &&
				    pair.structure.allocated_size >= MinCompactableBytes) {
					new_compact_queries.push_back({
					    .blas_address  = pair.blas_address,
					    .root          = pair.root,
					    .update_serial = serial,
					    .src_handle    = pair.structure.handle,
					});
				}
				if (m_diag_enabled) {
					if (update) {
						++m_diag.blas_updates;
					} else {
						++m_diag.blas_builds;
					}
				}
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
			    .walk_index   = ~0u,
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
			area.walk_is_inline.push_back(0u);
			has_async_walks = true;
			pair.walking    = true;
		}
		const bool ready   = current && pair.count != 0 && pair.first >= blas.begin &&
		                     pair.first - blas.begin + uint64_t {pair.count} <= blas.capacity &&
		                     pair.first < (1u << 24);
		const bool want_update =
		    ready && pair.built && !(whole && blas.reshaped) &&
		    (blas.dynamic || (!pair.geometry_known && m_applied >= pair.update_serial));
		const bool rebuild =
		    ready && (!pair.built || (whole && blas.reshaped) ||
		              (want_update && pair.structure.compacted));
		const bool update = want_update && !rebuild;
		const auto desired_flags =
		    StaticBlasFlags(m_compaction_enabled && !blas.dynamic && !blas.reshaped);
		if (rebuild && (pair.structure.compacted ||
		                pair.structure.build_flags != desired_flags ||
		                pair.structure.capacity < pair.count)) {
			const auto geo = TriangleGeometry(0, pair.count, false);
			Create(pair.structure, std::span {&geo, 1},
			       vk::AccelerationStructureTypeKHR::eBottomLevel, desired_flags,
			       std::span {&pair.count, 1});
		}
		if (rebuild || update) {
			pair.built          = true;
			pair.update_serial  = serial;
			pair.geometry_known  = false;
			pair.last_built_tick = m_scheduler.CurrentTick();
			if (rebuild) {
				pair.compaction_queried = false;
			}
			blases[pair.blas].triangles = blas.triangles->BufferDeviceAddress();
			geometries.push_back(TriangleGeometry(blases[pair.blas].triangles +
			                                          TriangleSize * (pair.first - blas.begin),
			                                      pair.count, false));
			vk::AccelerationStructureBuildGeometryInfoKHR info {};
			info.type                      = vk::AccelerationStructureTypeKHR::eBottomLevel;
			info.flags                     = pair.structure.build_flags;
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
			if (m_compaction_enabled && readback && !update && !blas.dynamic && !blas.reshaped &&
			    !pair.structure.compacted && !pair.compaction_queried &&
			    (pair.structure.build_flags &
			     vk::BuildAccelerationStructureFlagBitsKHR::eAllowCompaction) &&
			    pair.structure.allocated_size >= MinCompactableBytes) {
				new_compact_queries.push_back({
				    .blas_address  = blas.address,
				    .root          = pair.root,
				    .update_serial = serial,
				    .src_handle    = pair.structure.handle,
				});
			}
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
		    .walk_index   = ~0u,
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
	auto& command_buffer = m_scheduler.Current();
	using Stage  = vk::PipelineStageFlagBits2;
	using Access = vk::AccessFlagBits2;
	StageBarrier(command_buffer, Stage::eAllCommands, Access::eMemoryWrite,
	             Stage::eTransfer | Stage::eComputeShader | Stage::eAccelerationStructureBuildKHR,
	             Access::eMemoryRead | Access::eMemoryWrite);
	if (!pending_copies.empty()) {
		StageBarrier(command_buffer, Stage::eAccelerationStructureBuildKHR,
		             Access::eAccelerationStructureWriteKHR, Stage::eAccelerationStructureBuildKHR,
		             Access::eAccelerationStructureReadKHR);
		const auto command = command_buffer.Handle();
		for (const auto& cp: pending_copies) {
			vk::CopyAccelerationStructureInfoKHR copy_info {};
			copy_info.src  = cp.src;
			copy_info.dst  = cp.dst;
			copy_info.mode = vk::CopyAccelerationStructureModeKHR::eCompact;
			command.copyAccelerationStructureKHR(&copy_info);
		}
		StageBarrier(command_buffer, Stage::eAccelerationStructureBuildKHR,
		             Access::eAccelerationStructureWriteKHR,
		             Stage::eAccelerationStructureBuildKHR | Stage::eComputeShader |
		                 Stage::eAllGraphics,
		             Access::eAccelerationStructureReadKHR);
		for (auto& old_structure: retired_compacted_sources) {
			Retire(old_structure);
		}
		retired_compacted_sources.clear();
	}
	const Context header {
	    .valid     = 1,
	    .structure = top.structure.address,
	    .inst_meta = inst_meta_bda,
	};
	{
		const auto command = command_buffer.Handle();
		command.updateBuffer(m_state->Handle(), 0, sizeof(header), &header);
		command.fillBuffer(m_state->Handle(), sizeof(header), layout.size - sizeof(header), 0);
	}
	StageBarrier(command_buffer, Stage::eTransfer, Access::eTransferWrite, Stage::eComputeShader,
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
	command_buffer.StateHandle().pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0,
	                                                  writes);
	const auto dispatch = [&](Mode mode, size_t groups) {
		const Push push {table, mode};
		command_buffer.StateHandle().pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0,
		                                           sizeof(push), &push);
		const auto command = command_buffer.Handle();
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
	command_buffer.BindPipeline(vk::PipelineBindPoint::eCompute, m_walk_pipeline);
	dispatch(WalkTlas, 1);
	if (!area.walks.empty()) {
		if (m_diag_enabled) {
			m_diag.walk_dispatches += area.walks.size();
		}
		dispatch(Walk, area.walks.size());
		if (has_inline_walks) {
			StageBarrier(command_buffer, Stage::eComputeShader, Access::eShaderWrite,
			             Stage::eComputeShader, Access::eShaderRead | Access::eShaderWrite);
		}
	}
	command_buffer.BindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	if (!triangle_chunks.empty()) {
		dispatch(Triangles, triangle_chunks.size());
	}
	if (!trinity_tri_chunks.empty()) {
		dispatch(TrinityTriangles, trinity_tri_chunks.size());
	}
	if (!box_chunks.empty()) {
		dispatch(Boxes, box_chunks.size());
	}
	StageBarrier(command_buffer, Stage::eComputeShader, Access::eShaderWrite,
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
		const auto command = command_buffer.Handle();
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
	StageBarrier(command_buffer, Stage::eComputeShader | Stage::eAccelerationStructureBuildKHR,
	             Access::eShaderWrite | Access::eAccelerationStructureWriteKHR,
	             Stage::eAccelerationStructureBuildKHR,
	             Access::eAccelerationStructureReadKHR | Access::eAccelerationStructureWriteKHR |
	                 Access::eShaderRead);
	if (m_compaction_enabled && !new_compact_queries.empty()) {
		CompactBatch* free_batch = nullptr;
		for (auto& batch: m_compact_batches) {
			if (batch.tick == 0) {
				free_batch = &batch;
				break;
			}
		}
		if (free_batch != nullptr) {
			if (free_batch->pool == nullptr) {
				vk::QueryPoolCreateInfo pool_info {};
				pool_info.queryType  = vk::QueryType::eAccelerationStructureCompactedSizeKHR;
				pool_info.queryCount = CompactBatchSlots;
				RequireVulkanSuccess(
				    m_graphics.device.createQueryPool(&pool_info, nullptr, &free_batch->pool),
				    "create BLAS compaction query pool");
			}
			if (new_compact_queries.size() > CompactBatchSlots) {
				new_compact_queries.resize(CompactBatchSlots);
			}
			std::vector<vk::AccelerationStructureKHR> query_handles;
			query_handles.reserve(new_compact_queries.size());
			for (const auto& entry: new_compact_queries) {
				query_handles.push_back(entry.src_handle);
				if (const auto pit = m_pair_index.find({entry.blas_address, entry.root});
				    pit != m_pair_index.end()) {
					m_pairs[pit->second].compaction_queried = true;
				}
			}
			const auto command = command_buffer.Handle();
			command.resetQueryPool(free_batch->pool, 0,
			                       static_cast<uint32_t>(query_handles.size()));
			command.writeAccelerationStructuresPropertiesKHR(
			    static_cast<uint32_t>(query_handles.size()), query_handles.data(),
			    vk::QueryType::eAccelerationStructureCompactedSizeKHR, free_batch->pool, 0);
			free_batch->entries = std::move(new_compact_queries);
			free_batch->tick    = m_scheduler.CurrentTick();
			m_diag.blas_compaction_queries += free_batch->entries.size();
		}
	}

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
	{
		const auto command = command_buffer.Handle();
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
	}
	StageBarrier(command_buffer, Stage::eAccelerationStructureBuildKHR | Stage::eComputeShader,
	             Access::eAccelerationStructureWriteKHR | Access::eShaderWrite,
	             Stage::eComputeShader | Stage::eAllGraphics | Stage::eTransfer,
	             Access::eAccelerationStructureReadKHR | Access::eShaderRead |
	                 Access::eTransferRead);

	if (readback) {
		Reserve(area.buffer, vk::BufferUsageFlagBits::eTransferDst, layout.size,
		        MemoryUsage::Download);
		const vk::BufferCopy copy {0, 0, layout.size};
		command_buffer.Handle().copyBuffer(m_state->Handle(), area.buffer->Handle(), 1, &copy);
		StageBarrier(command_buffer, Stage::eTransfer, Access::eTransferWrite, Stage::eHost,
		             Access::eHostRead);
	}
	area.tick           = m_scheduler.CurrentTick();
	area.serial         = serial;
	area.tlas           = tlas;
	area.instance_slots = top.instance_slots;
	area.pairs          = m_pairs.size();
	area.diag_pairs.clear();
	if (m_diag_enabled && readback) {
		area.diag_pairs.reserve(m_pairs.size());
		for (size_t i = 0; i < m_pairs.size(); ++i) {
			const auto& p  = m_pairs[i];
			const auto& gp = pairs[i];
			area.diag_pairs.push_back({
			    .blas_address    = p.trinity ? p.blas_address : m_blases[p.blas].address,
			    .root            = p.root,
			    .links           = gp.links,
			    .topology        = gp.topology,
			    .geometry        = gp.geometry,
			    .flags           = gp.flags,
			    .opaque_count    = p.opaque_count,
			    .nonopaque_count = p.nonopaque_count,
			    .box_count       = p.box_count,
			    .tri_capacity    = p.tri_capacity,
			    .box_capacity    = p.box_capacity,
			    .walk_index      = gp.walk_index,
			    .inline_cap0     = (gp.flags & PairInlineWalk) != 0 ? gp.first : 0u,
			    .inline_cap2     = (gp.flags & PairInlineWalk) != 0 ? gp.count : 0u,
			    .has_structure   = gp.structure != 0,
			    .walked          = p.walked,
			    .walking         = p.walking,
			    .built           = p.built,
			    .dynamic         = p.dynamic,
			    .malformed       = p.malformed,
			    .active          = p.active,
			    .dirty           = p.dirty,
			});
		}
	}
	if (top.trinity) {
		const bool has_pending = has_async_walks || std::ranges::any_of(m_pairs, [](const Pair& p) {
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
	if (m_diag_enabled) {
		++m_diag.gc_passes;
	}
	Collect();
	bool evicted_last_tlas = false;
	std::erase_if(m_tlases, [&](auto& entry) {
		auto& top = entry.second;
		if (top.used) {
			top.used = false;
			return false;
		}
		if (entry.first == m_last_prepared_tlas) {
			evicted_last_tlas = true;
		}
		if (m_diag_enabled) {
			++m_diag.gc_tlases_evicted;
		}
		Retire(top.structure);
		Retire(top.instances);
		Retire(top.inst_meta);
		return true;
	});
	size_t live = 0;
	for (auto& pair: m_pairs) {
		if (!pair.used) {
			if (m_diag_enabled) {
				++m_diag.gc_pairs_evicted;
			}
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
		if (evicted_last_tlas) {
			m_last_prepared_tlas = 0;
		}
		return;
	}
	m_last_prepared_tlas = 0;
	m_ready_compactions.clear();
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
		if (area.tick != 0) {
			if (m_diag_enabled) {
				++m_diag.gc_areas_dropped;
			}
			if (!m_scheduler.IsFree(area.tick)) {
				Retire(area.buffer);
			}
		}
		area.tick = 0;
		area.walk_is_inline.clear();
		area.diag_pairs.clear();
	}
}

} // namespace Libs::Graphics
