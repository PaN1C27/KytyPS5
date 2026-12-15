#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

constexpr uint32_t Candidate = spv::RayQueryIntersectionRayQueryCandidateIntersectionKHR;
constexpr uint32_t Committed = spv::RayQueryIntersectionRayQueryCommittedIntersectionKHR;
constexpr uint32_t CommittedTriangle =
    spv::RayQueryCommittedIntersectionTypeRayQueryCommittedIntersectionTriangleKHR;

// One query per 32-lane half of an emulated wave64.
uint32_t RayQuery(EmitterState& s) {
	auto& variable = s.ray_query_variables[s.lane_half];
	if (variable == 0) {
		variable = s.builder.DefineGlobalVariable(
		    TypePointer(s, spv::StorageClassPrivate, s.builder.Type(spv::OpTypeRayQueryKHR)),
		    spv::StorageClassPrivate);
	}
	return variable;
}

uint32_t PrivateVar(EmitterState& s, std::array<uint32_t, 2>& vars, uint32_t type) {
	auto& variable = vars[s.lane_half];
	if (variable == 0) {
		variable = s.builder.DefineGlobalVariable(
		    TypePointer(s, spv::StorageClassPrivate, type), spv::StorageClassPrivate);
	}
	return variable;
}

uint32_t RayQueryPhase(EmitterState& s) {
	return PrivateVar(s, s.ray_query_phase, TypeU32(s));
}

uint32_t RayQueryConfirmed(EmitterState& s) {
	return PrivateVar(s, s.ray_query_confirmed, TypeBool(s));
}

uint32_t RayQueryConfirmedT(EmitterState& s) {
	return PrivateVar(s, s.ray_query_confirmed_t, TypeU32(s));
}

uint32_t LoadVar(EmitterState& s, uint32_t pointer, uint32_t type) {
	const auto id = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpLoad, type, id, pointer);
	return id;
}

void StoreVar(EmitterState& s, uint32_t pointer, uint32_t value) {
	s.builder.AddFunction(spv::OpStore, pointer, value);
}

template <class ThenFn, class ElseFn>
uint32_t EmitIfElseValue(EmitterState& s, uint32_t condition, uint32_t type, ThenFn&& then_fn,
                         ElseFn&& else_fn) {
	const auto then_label  = s.builder.AllocateId();
	const auto else_label  = s.builder.AllocateId();
	const auto merge_label = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	s.builder.AddFunction(spv::OpBranchConditional, condition, then_label, else_label);
	EmitLabel(s, then_label);
	const auto then_val  = then_fn();
	const auto then_exit = s.current_label;
	s.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(s, else_label);
	const auto else_val  = else_fn();
	const auto else_exit = s.current_label;
	s.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(s, merge_label);
	const auto result = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpPhi, type, result, then_val, then_exit, else_val, else_exit);
	return result;
}

// The context address the host writes into shader data; 0 when the dispatch has no context.
uint32_t ContextAddress(EmitterState& s) {
	const auto dword = s.program.bindings.ray_query_dword;
	return PackU64(s, EmitShaderDataDwordLoad(s, dword), EmitShaderDataDwordLoad(s, dword + 1));
}

uint32_t LoadPhys(EmitterState& s, uint32_t address, uint32_t type, uint32_t alignment) {
	const auto pointer = Unary(s, spv::OpConvertUToPtr,
	                           TypePointer(s, spv::StorageClassPhysicalStorageBuffer, type),
	                           address);
	const auto value   = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpLoad, type, value, pointer, spv::MemoryAccessAlignedMask,
	                      alignment);
	return value;
}

uint32_t LoadContext(EmitterState& s, uint32_t address, uint32_t offset, uint32_t type,
                     uint32_t alignment) {
	const auto at = Binary(s, spv::OpIAdd, TypeU64(s), address, ConstantU64(s, offset));
	return LoadPhys(s, at, type, alignment);
}

uint32_t Extract(EmitterState& s, uint32_t type, uint32_t value, uint32_t index) {
	const auto id = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpCompositeExtract, type, id, value, index);
	return id;
}

} // namespace

uint32_t EmitRayQueryValid(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s       = ctx.state;
	const auto address = ContextAddress(s);
	const auto present = Binary(s, spv::OpINotEqual, TypeBool(s), address, ConstantU64(s, 0));
	return EmitValueOrDefaultIfCondition(s, present, TypeBool(s), ConstantBool(s, false), [&] {
		return Binary(s, spv::OpINotEqual, TypeBool(s), LoadContext(s, address, 0, TypeU32(s), 4),
		              ConstantU32(s, 0));
	});
}

// Only a finite ray with a nonnegative t_max and non-contradictory flags is traced: any other
// starts a query that culls every instance, a miss as in the guest's traversal.
void EmitRayQueryInitialize(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 9), [&] {
		const auto u = TypeU32(s), f = TypeF32(s), b = TypeBool(s);
		const auto zero = ConstantF32Value(s, 0.0f);
		std::array<uint32_t, 7> ray {};
		for (uint32_t i = 0; i < ray.size(); ++i) {
			ray[i] = Unary(s, spv::OpBitcast, f, ctx.Arg(inst, i));
		}
		auto traced = Binary(s, spv::OpFOrdGreaterThanEqual, b, ray[6], zero);
		for (uint32_t i = 0; i < 6; ++i) {
			const auto finite = Binary(s, spv::OpFOrdLessThan, b, EmitFAbsValue(s, ray[i]),
			                           ConstantF32(s, 0x7f800000u));
			traced            = Binary(s, spv::OpLogicalAnd, b, traced, finite);
		}
		// All BLASes mirrored by RayTracing contain triangle geometry only (zero procedural AABBs).
		// Setting RayFlagsSkipAABBsKHR (0x200) when supported lets RT hardware take the
		// triangle-only traversal fast path.
		const uint32_t skip_aabbs_mask =
		    s.profile.ray_traversal_primitive_culling
		        ? static_cast<uint32_t>(spv::RayFlagsSkipAABBsKHRMask)
		        : 0u;
		uint32_t   ray_flags_id = 0;
		const auto flags_arg    = inst.Arg(8).Resolve();
		if (flags_arg.IsImmediate() && flags_arg.GetType() == IR::Type::U32) {
			// Normalize compile-time constant Trinity/Vulkan ray flags statically so
			// OpRayQueryInitializeKHR receives a constant RayFlags operand for compiler/HW
			// specialization. Invalid rays still cull all instances via cullMask = 0.
			uint32_t norm_flags = flags_arg.U32() & 0xf7u;
			if ((norm_flags & 2u) != 0u) {
				norm_flags &= ~1u;
			}
			const bool has_conflict =
			    ((norm_flags & 0x30u) == 0x30u) || ((norm_flags & 0xc0u) == 0xc0u) ||
			    ((norm_flags & 0x41u) == 0x41u) || ((norm_flags & 0x82u) == 0x82u);
			if (has_conflict) {
				traced       = ConstantBool(s, false);
				ray_flags_id = ConstantU32(s, skip_aabbs_mask);
			} else {
				ray_flags_id = ConstantU32(s, norm_flags | skip_aabbs_mask);
			}
		} else {
			// Normalize dynamic Trinity/Vulkan ray flags so mutually exclusive combinations never
			// reach Vulkan.
			const auto raw_flags =
			    Binary(s, spv::OpBitwiseAnd, u, ctx.Arg(inst, 8), ConstantU32(s, 0xf7u));
			const auto no_opaque = Binary(
			    s, spv::OpINotEqual, b,
			    Binary(s, spv::OpBitwiseAnd, u, raw_flags, ConstantU32(s, 2u)), ConstantU32(s, 0u));
			const auto flags = Select(
			    s, u, no_opaque, Binary(s, spv::OpBitwiseAnd, u, raw_flags, ConstantU32(s, ~1u)),
			    raw_flags);
			const auto both_bits = [&](uint32_t bits) {
				return Binary(s, spv::OpIEqual, b,
				              Binary(s, spv::OpBitwiseAnd, u, flags, ConstantU32(s, bits)),
				              ConstantU32(s, bits));
			};
			const auto conflict = Binary(
			    s, spv::OpLogicalOr, b,
			    Binary(s, spv::OpLogicalOr, b, both_bits(0x30u), both_bits(0xc0u)),
			    Binary(s, spv::OpLogicalOr, b, both_bits(0x41u), both_bits(0x82u)));
			traced = Binary(s, spv::OpLogicalAnd, b, traced, Unary(s, spv::OpLogicalNot, b, conflict));
			const auto flags_with_skip =
			    skip_aabbs_mask != 0u
			        ? Binary(s, spv::OpBitwiseOr, u, flags, ConstantU32(s, skip_aabbs_mask))
			        : flags;
			ray_flags_id = Select(s, u, traced, flags_with_skip, ConstantU32(s, skip_aabbs_mask));
		}
		for (auto& value: ray) {
			value = Select(s, f, traced, value, zero);
		}
		const auto vector = [&](uint32_t first) {
			const auto result = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(s, 3), result,
			                      ray[first], ray[first + 1], ray[first + 2]);
			return result;
		};
		const auto structure = Unary(s, spv::OpConvertUToAccelerationStructureKHR,
		                             s.builder.Type(spv::OpTypeAccelerationStructureKHR),
		                             LoadContext(s, ContextAddress(s), 16, TypeU64(s), 8));
		s.builder.AddFunction(spv::OpRayQueryInitializeKHR, RayQuery(s), structure, ray_flags_id,
		                      Select(s, u, traced, ctx.Arg(inst, 7), ConstantU32(s, 0u)),
		                      vector(0), zero, vector(3), ray[6]);
	});
}

uint32_t EmitRayQueryProceed(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeBool(s), ConstantBool(s, false),
	    [&] { return Unary(s, spv::OpRayQueryProceedKHR, TypeBool(s), RayQuery(s)); });
}

// The mirror's SBT offset of an instance is its first prim record.
uint32_t EmitRayQueryCandidate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeU32Vector(s, 4), ConstantU32CompositeZero(s, 4), [&] {
		    const auto query = RayQuery(s), candidate = ConstantU32(s, Candidate);
		    const auto get = [&](spv::Op op, uint32_t type) {
			    return Binary(s, op, type, query, candidate);
		    };
		    const auto bits =
		        Unary(s, spv::OpBitcast, TypeU32Vector(s, 2),
		              get(spv::OpRayQueryGetIntersectionBarycentricsKHR, TypeF32Vector(s, 2)));
		    const auto record =
		        Binary(s, spv::OpIAdd, TypeU32(s),
		               get(spv::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR,
		                   TypeU32(s)),
		               get(spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, TypeU32(s)));
		    const auto u      = Extract(s, TypeU32(s), bits, 0u);
		    const auto v      = Extract(s, TypeU32(s), bits, 1u);
		    const auto t      = Unary(s, spv::OpBitcast, TypeU32(s),
		                              get(spv::OpRayQueryGetIntersectionTKHR, TypeF32(s)));
		    const auto result = s.builder.AllocateId();
		    s.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(s, 4), result, t, u, v,
		                          record);
		    return result;
	    });
}

// Instance i of the mirror has custom index i: the guest record at i * 128 in the instance array.
uint32_t EmitRayQueryCandidateInstance(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 0), TypeU64(s), ConstantU64(s, 0), [&] {
		const auto index  = Binary(s, spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR,
		                           TypeU32(s), RayQuery(s), ConstantU32(s, Candidate));
		const auto offset = Binary(s, spv::OpShiftLeftLogical, TypeU64(s),
		                           Unary(s, spv::OpUConvert, TypeU64(s), index), ConstantU32(s, 7));
		return Binary(s, spv::OpIAdd, TypeU64(s),
		              LoadContext(s, ContextAddress(s), 24, TypeU64(s), 8), offset);
	});
}

uint32_t EmitRayQueryCandidateFrontFace(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    s, ctx.Arg(inst, 0), TypeBool(s), ConstantBool(s, false), [&] {
		    return Binary(s, spv::OpRayQueryGetIntersectionFrontFaceKHR, TypeBool(s), RayQuery(s),
		                  ConstantU32(s, Candidate));
	    });
}

void EmitRayQueryConfirm(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 0), [&] {
		s.builder.AddFunction(spv::OpRayQueryConfirmIntersectionKHR, RayQuery(s));
	});
}

void EmitRayQueryTrinityStart(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	EmitIfCondition(s, ctx.Arg(inst, 0), [&] {
		const auto u = TypeU32(s), b = TypeBool(s);
		StoreVar(s, RayQueryConfirmed(s), ConstantBool(s, false));
		StoreVar(s, RayQueryConfirmedT(s), ConstantU32(s, 0x7f800000u));
		const auto query    = RayQuery(s);
		const auto has_cand = Unary(s, spv::OpRayQueryProceedKHR, b, query);
		const auto phase    = EmitIfElseValue(
            s, has_cand, u, [&] { return ConstantU32(s, 1u); },
            [&] {
                const auto hit_type = Binary(s, spv::OpRayQueryGetIntersectionTypeKHR, u, query,
                                             ConstantU32(s, Committed));
                const auto is_tri =
                    Binary(s, spv::OpIEqual, b, hit_type, ConstantU32(s, CommittedTriangle));
                return Select(s, u, is_tri, ConstantU32(s, 2u), ConstantU32(s, 0u));
            });
		StoreVar(s, RayQueryPhase(s), phase);
	});
}

uint32_t EmitRayQueryTrinityHit(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s  = ctx.state;
	const auto u  = TypeU32(s), f = TypeF32(s), b = TypeBool(s), w = TypeU64(s);
	const auto v4 = TypeU32Vector(s, 4);
	const auto miss_id = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpCompositeConstruct, v4, miss_id, ConstantU32(s, 0x7f800000u),
	                      ConstantU32(s, 0u), ConstantU32(s, 0u), ConstantU32(s, 7u));
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 0), v4, miss_id, [&] {
		const auto phase   = LoadVar(s, RayQueryPhase(s), u);
		const auto has_hit = Binary(s, spv::OpINotEqual, b, phase, ConstantU32(s, 0u));
		return EmitValueOrDefaultIfCondition(s, has_hit, v4, miss_id, [&] {
			const auto query   = RayQuery(s);
			const auto is_comm = Binary(s, spv::OpIEqual, b, phase, ConstantU32(s, 2u));
			const auto read_hit = [&](uint32_t kind_value) {
				const auto kind = ConstantU32(s, kind_value);
				const auto get  = [&](spv::Op op, uint32_t type) {
					return Binary(s, op, type, query, kind);
				};
				const auto t    = Unary(s, spv::OpBitcast, u,
				                        get(spv::OpRayQueryGetIntersectionTKHR, f));
				const auto bary = Unary(
				    s, spv::OpBitcast, TypeU32Vector(s, 2),
				    get(spv::OpRayQueryGetIntersectionBarycentricsKHR, TypeF32Vector(s, 2)));
				const auto bu      = Extract(s, u, bary, 0u);
				const auto bv      = Extract(s, u, bary, 1u);
				const auto inst_id = get(spv::OpRayQueryGetIntersectionInstanceIdKHR, u);
				const auto geo_idx = get(spv::OpRayQueryGetIntersectionGeometryIndexKHR, u);
				const auto prim_id = get(spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, u);
				const auto meta_base = LoadContext(s, ContextAddress(s), 32, w, 8);
				const auto meta_off  = Binary(s, spv::OpShiftLeftLogical, w,
				                              Unary(s, spv::OpUConvert, w, inst_id), ConstantU32(s, 4u));
				const auto meta_addr = Binary(s, spv::OpIAdd, w, meta_base, meta_off);
				const auto tri_nodes = LoadPhys(s, meta_addr, w, 8);
				const auto nonopaque_off =
				    LoadPhys(s, Binary(s, spv::OpIAdd, w, meta_addr, ConstantU64(s, 8)), u, 4);
				const auto is_geo1 = Binary(s, spv::OpINotEqual, b, geo_idx, ConstantU32(s, 0u));
				const auto tri_idx =
				    Binary(s, spv::OpIAdd, u, Select(s, u, is_geo1, nonopaque_off, ConstantU32(s, 0u)),
				           prim_id);
				const auto tri_off = Binary(s, spv::OpShiftLeftLogical, w,
				                            Unary(s, spv::OpUConvert, w, tri_idx), ConstantU32(s, 2u));
				const auto tri_node = LoadPhys(s, Binary(s, spv::OpIAdd, w, tri_nodes, tri_off), u, 4);
				const auto result   = s.builder.AllocateId();
				s.builder.AddFunction(spv::OpCompositeConstruct, v4, result, t, bu, bv, tri_node);
				return result;
			};
			return EmitIfElseValue(
			    s, is_comm, v4, [&] { return read_hit(Committed); },
			    [&] { return read_hit(Candidate); });
		});
	});
}

uint32_t EmitRayQueryTrinityMeta(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s  = ctx.state;
	const auto u  = TypeU32(s), b = TypeBool(s), w = TypeU64(s);
	const auto v2 = TypeU32Vector(s, 2), v4 = TypeU32Vector(s, 4);
	const auto default_meta = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpCompositeConstruct, v4, default_meta, ConstantU32(s, ~0u),
	                      ConstantU32(s, 0u), ConstantU32(s, 0u), ConstantU32(s, 0u));
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 0), v4, default_meta, [&] {
		const auto phase   = LoadVar(s, RayQueryPhase(s), u);
		const auto has_hit = Binary(s, spv::OpINotEqual, b, phase, ConstantU32(s, 0u));
		return EmitValueOrDefaultIfCondition(s, has_hit, v4, default_meta, [&] {
			const auto query     = RayQuery(s);
			const auto is_comm   = Binary(s, spv::OpIEqual, b, phase, ConstantU32(s, 2u));
			const auto read_pair = [&](uint32_t kind_value) {
				const auto kind    = ConstantU32(s, kind_value);
				const auto inst_id = Binary(s, spv::OpRayQueryGetIntersectionInstanceIdKHR, u,
				                            query, kind);
				const auto front   = Binary(s, spv::OpRayQueryGetIntersectionFrontFaceKHR, b, query,
				                            kind);
				const auto pair    = s.builder.AllocateId();
				s.builder.AddFunction(spv::OpCompositeConstruct, v2, pair, inst_id,
				                      Select(s, u, front, ConstantU32(s, 1u), ConstantU32(s, 0u)));
				return pair;
			};
			const auto id_front = EmitIfElseValue(
			    s, is_comm, v2, [&] { return read_pair(Committed); },
			    [&] { return read_pair(Candidate); });
			const auto inst_id   = Extract(s, u, id_front, 0u);
			const auto front_u32 = Extract(s, u, id_front, 1u);
			const auto ctx_addr  = ContextAddress(s);
			const auto meta_base = LoadContext(s, ctx_addr, 32, w, 8);
			const auto meta_off  = Binary(s, spv::OpShiftLeftLogical, w,
			                              Unary(s, spv::OpUConvert, w, inst_id), ConstantU32(s, 4u));
			const auto inst_unit = LoadPhys(
			    s, Binary(s, spv::OpIAdd, w, Binary(s, spv::OpIAdd, w, meta_base, meta_off), ConstantU64(s, 12)),
			    u, 4);
			const auto inst_node = Binary(s, spv::OpBitwiseOr, u,
			                              Binary(s, spv::OpShiftLeftLogical, u, inst_unit, ConstantU32(s, 3u)),
			                              ConstantU32(s, 6u));
			const auto tlas_base = LoadContext(s, ctx_addr, 24, w, 8);
			const auto inst_off  = Binary(s, spv::OpShiftLeftLogical, w,
			                              Unary(s, spv::OpUConvert, w, inst_unit), ConstantU32(s, 6u));
			const auto inst_enc_guest =
			    Binary(s, spv::OpIAdd, w, Binary(s, spv::OpIAdd, w, tlas_base, inst_off),
			           ConstantU64(s, 0x30));
			const auto host_ptr = GetBdaPointer(s, inst_enc_guest);
			const auto present  = Binary(s, spv::OpINotEqual, b, host_ptr, ConstantU64(s, 0));
			const auto zero_v2 = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpCompositeConstruct, v2, zero_v2, ConstantU32(s, 0u),
			                      ConstantU32(s, 0u));
			const auto blas_enc = EmitValueOrDefaultIfCondition(
			    s, present, v2, zero_v2, [&] {
				    const auto lo   = LoadPhys(s, host_ptr, u, 4);
				    const auto hi   = LoadPhys(s, Binary(s, spv::OpIAdd, w, host_ptr, ConstantU64(s, 4)), u, 4);
				    const auto pair = s.builder.AllocateId();
				    s.builder.AddFunction(spv::OpCompositeConstruct, v2, pair, lo, hi);
				    return pair;
			    });
			const auto flags_word = Binary(
			    s, spv::OpBitwiseOr, u, front_u32,
			    Select(s, u, is_comm, ConstantU32(s, 4u), ConstantU32(s, 6u)));
			const auto result = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpCompositeConstruct, v4, result, inst_node, flags_word,
			                      Extract(s, u, blas_enc, 0u), Extract(s, u, blas_enc, 1u));
			return result;
		});
	});
}

uint32_t EmitRayQueryTrinityStep(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      s         = ctx.state;
	const auto u         = TypeU32(s), f = TypeF32(s), b = TypeBool(s);
	const auto accepted  = ctx.Arg(inst, 0);
	const auto terminate = ctx.Arg(inst, 1);
	const auto active    = ctx.Arg(inst, 2);
	return EmitValueOrDefaultIfCondition(s, active, b, ConstantBool(s, false), [&] {
		const auto phase   = LoadVar(s, RayQueryPhase(s), u);
		const auto is_cand = Binary(s, spv::OpIEqual, b, phase, ConstantU32(s, 1u));
		return EmitIfElseValue(
		    s, is_cand, b,
		    [&] {
			    const auto query      = RayQuery(s);
			    const auto stop_now   = Binary(s, spv::OpLogicalAnd, b, accepted, terminate);
			    const auto do_confirm = Binary(s, spv::OpLogicalAnd, b, accepted,
			                                   Unary(s, spv::OpLogicalNot, b, terminate));
			    EmitIfCondition(s, do_confirm, [&] {
				    const auto cand_t = Unary(
				        s, spv::OpBitcast, u,
				        Binary(s, spv::OpRayQueryGetIntersectionTKHR, f, query, ConstantU32(s, Candidate)));
				    StoreVar(s, RayQueryConfirmed(s), ConstantBool(s, true));
				    StoreVar(s, RayQueryConfirmedT(s), cand_t);
				    s.builder.AddFunction(spv::OpRayQueryConfirmIntersectionKHR, query);
			    });
			    return EmitIfElseValue(
			        s, stop_now, b,
			        [&] {
				        StoreVar(s, RayQueryPhase(s), ConstantU32(s, 0u));
				        return ConstantBool(s, false);
			        },
			        [&] {
				        const auto has_cand = Unary(s, spv::OpRayQueryProceedKHR, b, query);
				        return EmitIfElseValue(
				            s, has_cand, b,
				            [&] {
					            StoreVar(s, RayQueryPhase(s), ConstantU32(s, 1u));
					            return ConstantBool(s, true);
				            },
				            [&] {
					            const auto hit_type =
					                Binary(s, spv::OpRayQueryGetIntersectionTypeKHR, u, query,
					                       ConstantU32(s, Committed));
					            const auto is_tri = Binary(s, spv::OpIEqual, b, hit_type,
					                                       ConstantU32(s, CommittedTriangle));
					            const auto needs_comm = EmitValueOrDefaultIfCondition(
					                s, is_tri, b, ConstantBool(s, false), [&] {
						                const auto comm_t = Unary(
						                    s, spv::OpBitcast, u,
						                    Binary(s, spv::OpRayQueryGetIntersectionTKHR, f, query,
						                           ConstantU32(s, Committed)));
						                const auto conf   = LoadVar(s, RayQueryConfirmed(s), b);
						                const auto conf_t = LoadVar(s, RayQueryConfirmedT(s), u);
						                return Binary(s, spv::OpLogicalOr, b,
						                              Unary(s, spv::OpLogicalNot, b, conf),
						                              Binary(s, spv::OpINotEqual, b, comm_t, conf_t));
					                });
					            StoreVar(s, RayQueryPhase(s),
					                     Select(s, u, needs_comm, ConstantU32(s, 2u), ConstantU32(s, 0u)));
					            return needs_comm;
				            });
			        });
		    },
		    [&] {
			    StoreVar(s, RayQueryPhase(s), ConstantU32(s, 0u));
			    return ConstantBool(s, false);
		    });
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
