#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RAYTRACING_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RAYTRACING_H_

#include "common/common.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class BufferCache;
class CommandScheduler;
class RenderContext;
struct GraphicContext;
struct RayTracingTestAccess;

// Mirrors guest BVHs (header formats 1, 3, 6, 10 base and 10 Trinity BVH8) into host acceleration
// structures. The guest builds and refits them on the GPU, so a GPU job reads them there; the host
// reads back only what sizes the builds. A guest TLAS instance names a (BLAS, subtree root) pair,
// mirrored as one BLAS over the subtree's prim-record range (base formats) or over its opaque and
// non-opaque triangle nodes (format 10 Trinity BVH8).
class RayTracing {
public:
	explicit RayTracing(RenderContext& context);
	~RayTracing();
	KYTY_CLASS_NO_COPY(RayTracing);

	// Records the mirror of the guest TLAS header at `tlas`. Returns the device address of its
	// context {u32 valid, u32 guest instance count, u32, u32, u64 TLAS address at +16, u64 guest
	// instance array or Trinity TLAS node base at +24, u64 InstMeta array at +32}, valid once
	// every visible instance has a mirror of its pair as the guest holds it at the dispatch. New
	// or changed BVHs get mirrors a few readbacks later; a call made while every readback area is
	// in flight waits for one if none holds its TLAS, and otherwise reads nothing back. Base
	// instance i has custom index i and SBT offset equal to the first prim record of its range;
	// Trinity BVH8 instance i has instance ID i indexing InstMeta[] for its tri_nodes table,
	// non-opaque offset, and guest TLAS node unit. The context and the mirrors serve the commands
	// recorded before the next call. The guest page table must be synchronized first (PrepareBda).
	[[nodiscard]] vk::DeviceAddress Prepare(uint64_t tlas);

	// Called at each suspend point. Every EvictFrames of them, the mirrors no call used since the
	// last pass go: TLASes no call prepared, pairs no visible instance of a prepared TLAS named,
	// and BLASes left without pairs. A BVH used again gets its mirror a few readbacks later.
	void RunGarbageCollector();

	// Notifies that guest memory in [address, address + size) may have changed (thread-safe).
	void OnMemoryWrite(uint64_t address, uint64_t size);
	// Notifies that a shader performed an untracked BDA address write (thread-safe).
	void OnUntrackedWrite();

	// Resolves whether static BLAS compaction should be enabled (VODKA v0.9.0 policy:
	// explicit KYTY_RT_COMPACT=0|1 always wins; otherwise disabled on Wine and NVIDIA Blackwell).
	[[nodiscard]] static bool ResolveBlasCompactionPolicy(const char* env_value, bool is_wine,
	                                                      bool is_blackwell) noexcept;

private:
	friend struct RayTracingTestAccess;

	static constexpr uint32_t Areas                    = 8;
	static constexpr uint32_t EvictFrames              = 512;
	static constexpr uint32_t CompactBatches           = 4;
	static constexpr uint32_t CompactBatchSlots        = 64;
	static constexpr uint32_t MaxCompactionsPerPrepare = 16;
	static constexpr uint64_t MinCompactableBytes      = 4096;

	struct Structure {
		std::unique_ptr<Buffer>                buffer;
		vk::AccelerationStructureKHR           handle         = nullptr;
		vk::DeviceAddress                      address        = 0;
		vk::DeviceSize                         build_scratch  = 0;
		vk::DeviceSize                         update_scratch = 0;
		vk::DeviceSize                         allocated_size = 0;
		vk::DeviceSize                         as_size        = 0;
		vk::BuildAccelerationStructureFlagsKHR build_flags {};
		uint32_t                               capacity       = 0; // Primitives (geometry 0) or instances.
		uint32_t                               capacity2      = 0; // Primitives (geometry 1, Trinity non-opaque).
		uint32_t                               geometry_count = 0;
		bool                                   compacted      = false;
	};

	struct Blas {
		uint64_t                address;
		std::unique_ptr<Buffer> triangles;
		uint32_t                capacity = 0; // Records `triangles` holds.
		uint32_t                begin    = 0; // Records and node count of the last readback.
		uint32_t                end      = 0;
		uint32_t                nodes    = 0;
		uint32_t                topology = 0; // Hashes of the last complete readback.
		uint32_t                geometry = 0;
		bool                    known    = false;
		bool                    dynamic  = false; // Its geometry changed: updated every call.
		bool                    reshaped = false; // Its records changed: rebuilt every call.
	};

	struct Pair {
		uint32_t                blas         = ~0u;
		uint64_t                blas_address = 0; // Trinity: blas_node_base.
		uint32_t                root         = 0;
		Structure               structure;
		std::unique_ptr<Buffer> boxes;     // Box nodes (or Trinity box block entries) visited.
		std::unique_ptr<Buffer> tri_nodes; // Trinity: uint32_t tri_node[tri_capacity].
		std::unique_ptr<Buffer> triangles; // Trinity: float3 vertices[3 * tri_capacity].
		uint32_t                box_capacity    = 0;
		uint32_t                box_count       = 0;
		uint32_t                tri_capacity    = 0;
		uint32_t                opaque_count    = 0;
		uint32_t                nonopaque_count = 0;
		uint32_t                links           = 0; // Box link hash.
		// Base: range of the last walk, or the header's records at the BLAS root, under BLAS
		// topology `topology`. Trinity: `topology` is the triangle flags/chain hash.
		uint32_t count          = 0;
		uint32_t first          = 0;
		uint32_t topology       = 0;
		uint32_t geometry       = 0; // Geometry hash at the last build or update.
		uint64_t update_serial  = 0;
		uint64_t last_built_tick = 0; // Scheduler tick of most recent build/update/compaction.
		uint64_t blas_range_begin = 0; // Trinity: byte start of visited nodes.
		uint64_t blas_range_size  = 0; // Trinity: byte span of visited nodes.
		uint8_t  rebuild_count  = 0; // Trinity: topology/link rebuilds observed.
		bool     trinity        = false;
		bool     dynamic        = false; // Trinity: vertices changed -> updated every call.
		bool     reshaped       = false; // Trinity: rebuilt in-place -> inline walk + build when dirty.
		bool     malformed      = false; // Trinity: walk reported unsupported node/flag.
		bool     built          = false; // The structure holds the current range/triangles.
		bool     walked         = false;
		bool     walking        = false;
		bool     geometry_known = false;
		bool     used               = true; // Since the last eviction pass.
		bool     active             = true; // False once an unused Trinity pair changed or failed.
		bool     dirty              = true; // Trinity: guest bytes may have changed since last verify.
		bool     compaction_queried = false;
	};

	struct Tlas {
		Structure               structure;
		std::unique_ptr<Buffer> instances;
		std::unique_ptr<Buffer> inst_meta;
		uint64_t                byte_size      = 0; // Trinity: header size field.
		uint32_t                instance_slots = 64;
		bool                    trinity        = false;
		bool                    dirty          = true;
		bool                    last_valid     = false;
		bool                    used           = true; // Since the last eviction pass.
	};

	struct DiagPairSnapshot {
		uint64_t blas_address    = 0;
		uint32_t root            = 0;
		uint32_t links           = 0;
		uint32_t topology        = 0;
		uint32_t geometry        = 0;
		uint32_t flags           = 0;
		uint32_t opaque_count    = 0;
		uint32_t nonopaque_count = 0;
		uint32_t box_count       = 0;
		uint32_t tri_capacity    = 0;
		uint32_t box_capacity    = 0;
		uint32_t walk_index      = ~0u;
		uint32_t inline_cap0     = 0;
		uint32_t inline_cap2     = 0;
		bool     has_structure   = false;
		bool     walked          = false;
		bool     walking         = false;
		bool     built           = false;
		bool     dynamic         = false;
		bool     malformed       = false;
		bool     active          = false;
		bool     dirty           = false;
	};

	struct DiagStats {
		uint64_t prepare_calls                  = 0;
		uint64_t fast_reuse_hits                = 0;
		uint64_t full_mirror_runs               = 0;
		uint64_t readback_skipped_busy          = 0;
		uint64_t area_wait_stalls               = 0;
		uint64_t untracked_writes_drained       = 0;
		uint64_t tracked_writes_drained         = 0;
		uint64_t tracked_tlases_dirtied         = 0;
		uint64_t tracked_pairs_dirtied          = 0;
		uint64_t blas_builds                    = 0;
		uint64_t blas_updates                   = 0;
		uint64_t blas_compaction_queries        = 0;
		uint64_t blas_compactions               = 0;
		uint64_t blas_compacted_from_bytes      = 0;
		uint64_t blas_compacted_to_bytes        = 0;
		uint64_t walk_dispatches                = 0;
		uint64_t inline_walks                   = 0;
		uint64_t inline_walk_overflows          = 0;
		uint64_t walk_resizes                   = 0;
		uint64_t walk_absent                    = 0;
		uint64_t walk_malformed                 = 0;
		uint64_t gc_passes                      = 0;
		uint64_t gc_tlases_evicted              = 0;
		uint64_t gc_pairs_evicted               = 0;
		uint64_t gc_areas_dropped               = 0;
		uint64_t valid_readbacks                = 0;
		uint64_t invalid_readbacks              = 0;
		uint64_t invalid_streak                 = 0;
		uint64_t max_invalid_streak             = 0;
		uint64_t invalid_samples_logged         = 0;
		uint64_t inv_tlas_walk_fail             = 0;
		uint64_t inv_tlas_slot_overflow         = 0;
		uint64_t inv_missing_pairs              = 0;
		uint64_t inv_used_unready_walking       = 0;
		uint64_t inv_used_unready_malformed     = 0;
		uint64_t inv_used_unready_not_walked    = 0;
		uint64_t inv_used_unready_other         = 0;
		uint64_t inv_used_ps_absent             = 0;
		uint64_t inv_used_ps_malformed          = 0;
		uint64_t inv_used_links_mismatch        = 0;
		uint64_t inv_used_topo_mismatch         = 0;
		uint64_t inv_used_geom_mismatch         = 0;
		uint64_t inv_used_geom_unknown          = 0;
		uint64_t inv_unmirrorable_or_tlas_absent = 0;
	};

	// A dispatch's readback.
	struct Area {
		std::unique_ptr<Buffer>       buffer;
		uint64_t                      tick           = 0;
		uint64_t                      serial         = 0;
		uint64_t                      tlas           = 0;
		uint32_t                      instance_slots = 0;
		size_t                        pairs          = 0;
		std::vector<uint32_t>         walks;          // Pair per walk result.
		std::vector<uint8_t>          walk_is_inline; // 1 for same-call inline-rebuild walks.
		std::vector<uint32_t>         verified;       // Pairs whose boxes/triangles were hashed again.
		std::vector<uint32_t>         covered;    // Records hashed per base BLAS.
		std::vector<DiagPairSnapshot> diag_pairs; // Populated only when KYTY_RT_DIAG is enabled.
	};

	struct CompactPending {
		uint64_t                     blas_address  = 0;
		uint32_t                     root          = 0;
		uint64_t                     update_serial = 0;
		vk::AccelerationStructureKHR src_handle    = nullptr;
	};

	struct CompactBatch {
		vk::QueryPool               pool = nullptr;
		uint64_t                    tick = 0;
		std::vector<CompactPending> entries;
	};

	struct ReadyCompaction {
		uint64_t                     blas_address   = 0;
		uint32_t                     root           = 0;
		uint64_t                     update_serial  = 0;
		vk::AccelerationStructureKHR src_handle     = nullptr;
		uint64_t                     compacted_size = 0;
	};

	void LogDiagSummary(const char* tag) const;

	void Collect();
	void CollectCompactions();
	[[nodiscard]] bool IsPairCompactionEligible(const Pair& pair, uint64_t update_serial,
	                                            vk::AccelerationStructureKHR src_handle) const;
	[[nodiscard]] bool HasEligibleReadyCompactions() const;
	void DrainMemoryWrites();
	void Apply(Area& area);
	void AddPair(uint64_t blas, uint32_t root, bool trinity = false);
	void Retire(std::unique_ptr<Buffer>& buffer);
	void Retire(Structure& structure);
	void Create(Structure& structure, std::span<const vk::AccelerationStructureGeometryKHR> geometries,
	            vk::AccelerationStructureTypeKHR type, vk::BuildAccelerationStructureFlagsKHR flags,
	            std::span<const uint32_t> capacities);
	void Reserve(std::unique_ptr<Buffer>& buffer, vk::BufferUsageFlags usage, uint64_t size,
	             MemoryUsage memory = MemoryUsage::DeviceLocal);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	BufferCache&                                      m_buffer_cache;
	RenderContext&                                    m_context;
	vk::DescriptorSetLayout                           m_descriptor_layout = nullptr;
	vk::PipelineLayout                                m_layout            = nullptr;
	vk::Pipeline                                      m_walk_pipeline     = nullptr;
	vk::Pipeline                                      m_pipeline          = nullptr;
	uint64_t                                          m_scratch_alignment = 0;
	uint64_t                                          m_max_instances     = 0;
	std::vector<Blas>                                 m_blases;
	std::map<uint64_t, uint32_t>                      m_blas_index;
	std::vector<Pair>                                 m_pairs;
	std::map<std::pair<uint64_t, uint32_t>, uint32_t> m_pair_index;
	std::vector<std::array<uint32_t, 4>>              m_keys; // {BLAS low, high, root, pair}.
	std::map<uint64_t, Tlas>                          m_tlases;
	std::unique_ptr<Buffer>                           m_state;
	std::unique_ptr<Buffer>                           m_scratch;
	std::array<Area, Areas>                           m_areas;
	std::array<CompactBatch, CompactBatches>          m_compact_batches;
	std::vector<ReadyCompaction>                      m_ready_compactions;
	uint32_t                                          m_next_area = 0;
	uint64_t                                          m_serial    = 0;
	uint64_t                                          m_applied = 0; // Serial of the last readback.
	uint32_t                                          m_frame   = 0; // Suspend points seen.
	std::mutex                                        m_dirty_mutex;
	RangeSet                                          m_pending_writes;
	std::atomic<bool>                                 m_has_pending_writes {false};
	std::atomic<bool>                                 m_untracked_write {false};
	uint64_t                                          m_last_prepared_tlas  = 0;
	vk::DeviceAddress                                 m_last_prepared_state = 0;
	bool                                              m_last_had_pending    = true;
	bool                                              m_compaction_enabled  = true;
	bool                                              m_diag_enabled        = false;
	DiagStats                                         m_diag {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RAYTRACING_H_
