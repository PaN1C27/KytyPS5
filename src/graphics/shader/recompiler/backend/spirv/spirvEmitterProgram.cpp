#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"
#include "graphics/shader/recompiler/ir/passes/ShaderOptimization.h"

#include "common/assert.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <functional>
#include <optional>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

void EmitKillIfBoolFalse(EmitterState& state, uint32_t active) {
	const auto kill_label  = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, active, merge_label, kill_label);
	EmitLabel(state, kill_label);
	state.builder.AddFunction(spv::OpKill);
	EmitLabel(state, merge_label);
}

void EmitKillIfPixelValidMaskInactive(EmitterState& state) {
	if (state.pixel_valid_mask_variable == 0) {
		return;
	}

	const auto mask_value = state.builder.AllocateId();
	const auto active     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), mask_value,
	                          state.pixel_valid_mask_variable);
	state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), active, mask_value,
	                          ConstantU32(state, 0));
	EmitKillIfBoolFalse(state, active);
}

uint32_t SpillPointerType(ValueEmitContext& ctx, IR::Type type) {
	const auto value_type = TypeId(ctx.state, type);
	return value_type == 0 ? 0 : TypePointer(ctx.state, spv::StorageClassFunction, value_type);
}

struct DeferredPhiPatch {
	DeferredPhi     phi;
	const IR::Inst* instruction = nullptr;
	uint32_t        half        = 0;
};

struct StructuredFunctionState {
	std::unordered_map<const IR::Block*, uint32_t> block_exit_labels;
	std::vector<DeferredPhiPatch>                  deferred_phis;
};

struct DispatcherFunctionState {
	std::array<std::unordered_map<const IR::Inst*, uint32_t>, 2> spills;
	uint32_t                                      header_label       = 0;
	uint32_t                                      select_label       = 0;
	uint32_t                                      after_switch_label = 0;
	uint32_t                                      continue_label     = 0;
	uint32_t                                      merge_label        = 0;
};

void StoreDispatcherPhiEdge(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                            const IR::Block* from, const IR::Block* to) {
	if (to == nullptr) {
		return;
	}
	for (const auto& phi: *to) {
		if (phi.GetOpcode() != IR::ValueOpcode::Phi) {
			break;
		}
		for (size_t index = 0; index < phi.NumArgs(); index++) {
			if (phi.PhiBlock(index) == from) {
				ctx.state.builder.AddFunction(spv::OpStore, dispatcher.spills[ctx.half].at(&phi),
				                              ctx.Def(phi.Arg(index)));
				break;
			}
		}
	}
}

void EmitReturn(ValueEmitContext& ctx) {
	EmitKillIfPixelValidMaskInactive(ctx.state);
	if (ctx.state.object_primitive_id_variable != 0) {
		auto& state = ctx.state;
		const auto primitive = EmitGetBuiltin(
		    ctx, IR::Value {static_cast<uint32_t>(IR::StageInputKind::PrimitiveId)}, IR::Value {0u});
		const auto object = EmitPushDataLoad(state, ConstantU32(state, IR::PushData::ObjectIdDword));
		state.builder.AddFunction(spv::OpStore, state.object_primitive_id_variable,
		                          EmitAddU32(state, object, primitive));
	}
	ctx.state.builder.AddFunction(spv::OpReturn);
}

void EmitStructuredTerminator(ValueEmitContext& ctx, const IR::Block* block) {
	const auto& term       = block->terminator;
	const auto  emit_merge = [&]() {
		if (term.loop_header) {
			const auto* merge = term.merge_block;
			const auto* cont  = term.continue_block;
			if (merge != nullptr && cont != nullptr) {
				ctx.state.builder.AddFunction(spv::OpLoopMerge, merge->Definition(),
				                              cont->Definition(), spv::LoopControlMaskNone);
			}
		} else if (term.kind == CFG::TerminatorKind::ConditionalBranch &&
		           term.merge_block != nullptr) {
			ctx.state.builder.AddFunction(spv::OpSelectionMerge, term.merge_block->Definition(),
			                              spv::SelectionControlMaskNone);
		}
	};

	switch (term.kind) {
		case CFG::TerminatorKind::Branch: {
			const auto* target = term.true_block;
			if (target == nullptr) {
				EmitReturn(ctx);
				return;
			}
			emit_merge();
			ctx.state.builder.AddFunction(spv::OpBranch, target->Definition());
			return;
		}
		case CFG::TerminatorKind::ConditionalBranch: {
			const auto* true_block  = term.true_block;
			const auto* false_block = term.false_block;
			if (true_block == nullptr || false_block == nullptr) {
				EmitReturn(ctx);
				return;
			}
			const auto condition = ctx.Def(block->Condition());
			emit_merge();
			ctx.state.builder.AddFunction(spv::OpBranchConditional, condition,
			                              true_block->Definition(), false_block->Definition());
			return;
		}
		default: EmitReturn(ctx); return;
	}
}

void EmitDispatcherTarget(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                          const IR::Block* from, const IR::Block* block) {
	if (block != nullptr) {
		StoreDispatcherPhiEdge(ctx, dispatcher, from, block);
		if (ctx.other_half != nullptr) {
			StoreDispatcherPhiEdge(*ctx.other_half, dispatcher, from, block);
		}
	}
}

uint32_t EmitDispatcherNextPc(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                              const IR::Block* block) {
	const auto& term = block->terminator;
	switch (term.kind) {
		case CFG::TerminatorKind::Branch:
			EmitDispatcherTarget(ctx, dispatcher, block, term.true_block);
			return ConstantU32(ctx.state, term.true_block->id);
		case CFG::TerminatorKind::ConditionalBranch: {
			EmitDispatcherTarget(ctx, dispatcher, block, term.true_block);
			EmitDispatcherTarget(ctx, dispatcher, block, term.false_block);
			const auto selected = ctx.state.builder.AllocateId();
			ctx.state.builder.AddFunction(spv::OpSelect, TypeU32(ctx.state), selected,
			                              ctx.Def(block->Condition()),
			                              ConstantU32(ctx.state, term.true_block->id),
			                              ConstantU32(ctx.state, term.false_block->id));
			return selected;
		}
		case CFG::TerminatorKind::IndirectBranch: {
			for (const auto* target: block->ImmSuccessors()) {
				EmitDispatcherTarget(ctx, dispatcher, block, target);
			}
			uint32_t selected = ConstantU32(ctx.state, UINT32_MAX);
			const auto selector = ctx.Def(block->IndirectTarget());
			for (const auto& branch: term.cases) {
				const auto match = ctx.state.builder.AllocateId();
				const auto next  = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(spv::OpIEqual, TypeBool(ctx.state), match, selector,
				                              ConstantU32(ctx.state, branch.value));
				ctx.state.builder.AddFunction(spv::OpSelect, TypeU32(ctx.state), next, match,
				                              ConstantU32(ctx.state, branch.target->id), selected);
				selected = next;
			}
			return selected;
		}
		default: return ConstantU32(ctx.state, UINT32_MAX);
	}
}

template <typename T>
decltype(auto) Arg(ValueEmitContext& ctx, const IR::Inst& inst, size_t index) {
	if constexpr (std::is_same_v<T, const IR::Inst&>) {
		return inst;
	} else if constexpr (std::is_same_v<T, IR::Value>) {
		return inst.Arg(index);
	} else if constexpr (std::is_same_v<T, IR::ScalarReg>) {
		return inst.Arg(index).ScalarRegister();
	} else {
		static_assert(std::is_same_v<T, uint32_t>);
		return ctx.Def(inst.Arg(index));
	}
}

template <typename Context, typename Return, typename... Args>
void Invoke(Return (*emit)(Context&, Args...), ValueEmitContext& ctx, const IR::Inst& inst) {
	// A full instruction keeps metadata and predicated/lane operand loads lazy.
	static_assert(std::is_same_v<Context, ValueEmitContext> ||
	              std::is_same_v<Context, EmitterState>);
	auto& context = [&]() -> Context& {
		if constexpr (std::is_same_v<Context, EmitterState>)
			return ctx.state;
		else
			return ctx;
	}();
	constexpr bool has_inst = (std::is_same_v<Args, const IR::Inst&> || ...);
	[&]<size_t... I>(std::index_sequence<I...>) {
		static_assert(((!std::is_same_v<Args, const IR::Inst&> || I == 0) && ...));
		const auto call = [&] {
			return emit(context, Arg<Args>(ctx, inst, I - (has_inst && I != 0))...);
		};
		if constexpr (std::is_void_v<Return>) {
			call();
		} else {
			static_assert(std::is_same_v<Return, uint32_t>);
			ctx.Define(inst, call());
		}
	}(std::index_sequence_for<Args...> {});
}

void EmitDirectInstruction(ValueEmitContext& ctx, const IR::Inst& inst) {
	using Op = IR::ValueOpcode;
	const auto op = inst.GetOpcode();
	if (ctx.half != 0 &&
	    (op == Op::Ballot || op == Op::ReadFirstLane || op == Op::SubgroupAny ||
	     op == Op::SubgroupAll || op == Op::SubgroupReduceU32 || op == Op::SubgroupReduceF32 ||
	     op == Op::ReadConstBuffer || op == Op::ReadRealtimeClock ||
	     (op == Op::LoadAddressU32 && ctx.Memory(inst).kind == IR::ResourceKind::ScalarAddress))) {
		// Whole-wave results, clocks and SMEM loads (SGPR operands, no EXEC) match in both halves.
		ctx.Define(inst, ctx.other_half->Result(inst));
		return;
	}
	switch (op) {
#define VALUE_OPCODE(name, ...)                                                                    \
	case IR::ValueOpcode::name: return Invoke(Emit##name, ctx, inst);
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.inc"
#undef VALUE_OPCODE
		default: ctx.Fail(inst, "has no direct SPIR-V emitter");
	}
}

void EmitStructuredInstruction(ValueEmitContext& ctx, StructuredFunctionState& structured,
                               const IR::Inst& inst) {
	if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
		const auto type = TypeId(ctx.state, inst.GetType());
		if (type == 0 || inst.NumArgs() == 0) {
			ctx.Fail(inst, "has no native SPIR-V representation");
		}
		for (size_t index = 0; index < inst.NumArgs(); index++) {
			const auto* predecessor = inst.PhiBlock(index);
			if (predecessor == nullptr || predecessor->Definition() == 0) {
				ctx.Fail(inst, "has a predecessor outside the structured function");
			}
		}
		structured.deferred_phis.push_back(
		    {ctx.state.builder.AddDeferredPhi(type, ctx.Result(inst), inst.NumArgs()), &inst,
		     ctx.half});
		return;
	}
	EmitDirectInstruction(ctx, inst);
}

void EmitDispatcherInstruction(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                               const IR::Inst& inst) {
	if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
		const auto type = TypeId(ctx.state, inst.GetType());
		if (type == 0) {
			ctx.Fail(inst, "cannot be loaded by the dispatcher");
		}
		ctx.state.builder.AddFunction(spv::OpLoad, type, ctx.Result(inst),
		                              dispatcher.spills[ctx.half].at(&inst));
		return;
	}
	EmitDirectInstruction(ctx, inst);
	if (const auto found = dispatcher.spills[ctx.half].find(&inst);
	    found != dispatcher.spills[ctx.half].end()) {
		ctx.state.builder.AddFunction(spv::OpStore, found->second,
		                              ctx.Def(IR::Value(const_cast<IR::Inst*>(&inst))));
	}
}

enum class LdsAccess : uint8_t { None, Read, Write, Atomic, Barrier };
enum class LdsWriteState : uint8_t { None, Single, Multiple };

struct LdsReach {
	bool read   = false;
	bool write  = false;
	bool atomic = false;
};

struct LdsForwardEntry {
	bool          read       = false;
	LdsWriteState write      = LdsWriteState::None;
	IR::Value     write_exec {};
};

struct LdsBlockState {
	bool          pending_read   = false;
	bool          pending_atomic = false;
	LdsWriteState write          = LdsWriteState::None;
	IR::Value     write_exec {};
};

struct LdsSyncPlan {
	bool                                                  active = false;
	std::unordered_map<const IR::Block*, LdsForwardEntry> entry;
	std::unordered_map<const IR::Block*, LdsReach>        exit;

	[[nodiscard]] LdsForwardEntry EntryFor(const IR::Block* block) const {
		const auto it = entry.find(block);
		return it == entry.end() ? LdsForwardEntry {} : it->second;
	}

	[[nodiscard]] LdsReach ExitFor(const IR::Block* block) const {
		const auto it = exit.find(block);
		return it == exit.end() ? LdsReach {} : it->second;
	}
};

LdsAccess ClassifyLdsAccess(const IR::Program& program, const IR::Inst& inst) {
	const auto op = inst.GetOpcode();
	if (op == IR::ValueOpcode::Barrier) {
		return LdsAccess::Barrier;
	}
	const auto shared = IR::SharedAccessOf(op);
	if (shared == IR::SharedAccess::Read || shared == IR::SharedAccess::Write ||
	    shared == IR::SharedAccess::Atomic) {
		const auto& mem = program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
		if (mem.kind != IR::ResourceKind::Lds) {
			return LdsAccess::None;
		}
		if (shared == IR::SharedAccess::Read) return LdsAccess::Read;
		if (shared == IR::SharedAccess::Write) return LdsAccess::Write;
		return LdsAccess::Atomic;
	}
	const auto addr = IR::AddressOpcodeInfoOf(op);
	if (addr.access != IR::AddressAccess::None) {
		const auto& mem = program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
		if (mem.kind == IR::ResourceKind::FlatLocal) {
			return addr.access == IR::AddressAccess::Read ? LdsAccess::Read : LdsAccess::Write;
		}
	}
	return LdsAccess::None;
}

IR::Value LdsWriteExec(const IR::Inst& inst) {
	return inst.Arg(inst.NumArgs() - 1u).Resolve();
}

bool NeedsLdsBarrierBefore(const LdsBlockState& st, LdsAccess access, const IR::Inst& inst) {
	if (access == LdsAccess::Read) {
		return st.write != LdsWriteState::None || st.pending_atomic;
	}
	if (access == LdsAccess::Write) {
		if (st.pending_read || st.pending_atomic || st.write == LdsWriteState::Multiple) {
			return true;
		}
		if (st.write == LdsWriteState::Single && st.write_exec != LdsWriteExec(inst)) {
			return true;
		}
		return false;
	}
	if (access == LdsAccess::Atomic) {
		return st.pending_read || st.write != LdsWriteState::None;
	}
	return false;
}

void ApplyLdsAccess(LdsBlockState& st, LdsAccess access, const IR::Inst& inst,
                    bool barrier_emitted) {
	if (access == LdsAccess::Barrier || barrier_emitted) {
		st = {};
	}
	if (access == LdsAccess::Read) {
		st.pending_read = true;
	} else if (access == LdsAccess::Write) {
		st.write      = LdsWriteState::Single;
		st.write_exec = LdsWriteExec(inst);
	} else if (access == LdsAccess::Atomic) {
		st.pending_atomic = true;
	}
}

bool NeedsLdsExitBarrier(const LdsBlockState& st, const LdsReach& exit) {
	return (st.write != LdsWriteState::None && (exit.read || exit.atomic)) ||
	       (st.pending_atomic && (exit.read || exit.write));
}

bool MergeLdsForward(LdsForwardEntry& dst, const LdsForwardEntry& src) {
	bool changed = false;
	if (src.read && !dst.read) {
		dst.read = true;
		changed  = true;
	}
	if (src.write != LdsWriteState::None) {
		if (dst.write == LdsWriteState::None) {
			dst.write      = src.write;
			dst.write_exec = src.write_exec;
			changed        = true;
		} else if (dst.write == LdsWriteState::Single &&
		           (src.write == LdsWriteState::Multiple || dst.write_exec != src.write_exec)) {
			dst.write      = LdsWriteState::Multiple;
			dst.write_exec = {};
			changed        = true;
		}
	}
	return changed;
}

LdsSyncPlan BuildLdsSyncPlan(const EmitterState& state) {
	LdsSyncPlan plan;
	const bool  shared_lds = state.lds_storage_class == spv::StorageClassWorkgroup ||
	                         state.lds_storage_class == spv::StorageClassStorageBuffer;
	if (!shared_lds || !state.program.info.uses_lds || state.program.blocks.empty()) {
		return plan;
	}
	const auto& blocks = state.program.blocks;
	const auto  count  = blocks.size();
	std::unordered_map<const IR::Block*, size_t> block_index;
	block_index.reserve(count);
	for (size_t i = 0; i < count; i++) {
		block_index.emplace(blocks[i], i);
	}
	std::vector<LdsReach> entry(count);
	std::vector<bool>     has_barrier(count, false);
	LdsReach              any {};
	for (size_t i = 0; i < count; i++) {
		bool seen_barrier = false;
		for (const auto& inst: *blocks[i]) {
			const auto access = ClassifyLdsAccess(state.program, inst);
			if (access == LdsAccess::Barrier) {
				seen_barrier   = true;
				has_barrier[i] = true;
			} else if (access == LdsAccess::Read) {
				any.read = true;
				if (!seen_barrier) entry[i].read = true;
			} else if (access == LdsAccess::Write) {
				any.write = true;
				if (!seen_barrier) entry[i].write = true;
			} else if (access == LdsAccess::Atomic) {
				any.atomic = true;
				if (!seen_barrier) entry[i].atomic = true;
			}
		}
	}
	if (!any.write && !any.atomic) {
		return plan;
	}
	std::vector<LdsReach> in      = entry;
	bool                  changed = true;
	while (changed) {
		changed = false;
		for (size_t i = count; i-- > 0;) {
			if (has_barrier[i]) {
				continue;
			}
			for (const auto* succ: blocks[i]->ImmSuccessors()) {
				const auto it = block_index.find(succ);
				if (it == block_index.end()) continue;
				const auto& s = in[it->second];
				if (s.read && !in[i].read) {
					in[i].read = true;
					changed    = true;
				}
				if (s.write && !in[i].write) {
					in[i].write = true;
					changed     = true;
				}
				if (s.atomic && !in[i].atomic) {
					in[i].atomic = true;
					changed      = true;
				}
			}
		}
	}
	std::vector<LdsReach> exit_reach(count);
	for (size_t i = 0; i < count; i++) {
		const auto succs = blocks[i]->ImmSuccessors();
		if (blocks[i]->terminator.kind == CFG::TerminatorKind::IndirectBranch && succs.empty()) {
			exit_reach[i] = any;
		} else {
			for (const auto* succ: succs) {
				const auto it = block_index.find(succ);
				if (it == block_index.end()) continue;
				exit_reach[i].read   |= in[it->second].read;
				exit_reach[i].write  |= in[it->second].write;
				exit_reach[i].atomic |= in[it->second].atomic;
			}
		}
	}
	std::vector<LdsForwardEntry> fwd_in(count);
	changed = true;
	while (changed) {
		changed = false;
		for (size_t i = 0; i < count; i++) {
			LdsBlockState st {fwd_in[i].read, false, fwd_in[i].write, fwd_in[i].write_exec};
			for (const auto& inst: *blocks[i]) {
				const auto access = ClassifyLdsAccess(state.program, inst);
				if (access == LdsAccess::None) continue;
				const bool bar = NeedsLdsBarrierBefore(st, access, inst);
				ApplyLdsAccess(st, access, inst, bar);
			}
			if (NeedsLdsExitBarrier(st, exit_reach[i])) {
				st = {};
			}
			const LdsForwardEntry out {st.pending_read, st.write, st.write_exec};
			if (!out.read && out.write == LdsWriteState::None) {
				continue;
			}
			const auto succs = blocks[i]->ImmSuccessors();
			if (blocks[i]->terminator.kind == CFG::TerminatorKind::IndirectBranch &&
			    succs.empty()) {
				for (size_t target = 0; target < count; target++) {
					changed |= MergeLdsForward(fwd_in[target], out);
				}
			} else {
				for (const auto* succ: succs) {
					const auto it = block_index.find(succ);
					if (it == block_index.end()) continue;
					changed |= MergeLdsForward(fwd_in[it->second], out);
				}
			}
		}
	}
	plan.active = true;
	plan.entry.reserve(count);
	plan.exit.reserve(count);
	for (size_t i = 0; i < count; i++) {
		plan.entry.emplace(blocks[i], fwd_in[i]);
		plan.exit.emplace(blocks[i], exit_reach[i]);
	}
	return plan;
}

enum class HalfUniformKind : uint8_t { Never, Always, IfArg1, IfAllArgs };

bool ProgramHasDataCacheInvalidate(const IR::Program& program) {
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == IR::ValueOpcode::DataCacheInvalidate) {
				return true;
			}
		}
	}
	return false;
}

HalfUniformKind ClassifyHalfUniformity(const EmitterState& state, const IR::Inst& inst,
                                       bool has_dcache_inv) {
	using Op = IR::ValueOpcode;
	const auto op = inst.GetOpcode();
	switch (op) {
		case Op::Ballot:
		case Op::ReadFirstLane:
		case Op::SubgroupAny:
		case Op::SubgroupAll:
		case Op::SubgroupReduceU32:
		case Op::SubgroupReduceF32:
		case Op::ConditionRef:
		case Op::GetUserData:
		case Op::GetShaderBase:
		case Op::GetDispatchThreadExtent:
		case Op::MeshDrawParameter:
		case Op::TessellationBase:
		case Op::GetSrtResource:
		case Op::DataAppend:
		case Op::DataConsume: return HalfUniformKind::Always;
		case Op::ReadRealtimeClock:
			return state.wave64_workgroup ? HalfUniformKind::Never : HalfUniformKind::Always;
		case Op::ReadConstBuffer: {
			if (!state.wave64_workgroup) return HalfUniformKind::Always;
			if (has_dcache_inv || state.program.has_address_writes ||
			    state.program.has_indirect_buffer_writes) {
				return HalfUniformKind::Never;
			}
			const auto idx = inst.Flags<IR::MemoryFlags>().index;
			if (idx >= state.program.memory_info.size()) return HalfUniformKind::Never;
			const auto& mem = state.program.memory_info[idx];
			if (mem.kind == IR::ResourceKind::IndirectBuffer || mem.coherent) {
				return HalfUniformKind::Never;
			}
			if (mem.resource >= state.program.info.buffers.size() ||
			    state.program.info.buffers[mem.resource].written) {
				return HalfUniformKind::Never;
			}
			return HalfUniformKind::Always;
		}
		case Op::GetBuiltin: {
			if (inst.NumArgs() < 1u) return HalfUniformKind::Never;
			const auto kind = inst.Arg(0).Resolve();
			if (kind.IsImmediate() && kind.GetType() == IR::Type::U32 &&
			    (kind.U32() == static_cast<uint32_t>(IR::StageInputKind::WorkgroupId) ||
			     kind.U32() == static_cast<uint32_t>(IR::StageInputKind::NumWorkgroups))) {
				return HalfUniformKind::Always;
			}
			return HalfUniformKind::Never;
		}
		case Op::ReadLane:
			return inst.NumArgs() >= 2u ? HalfUniformKind::IfArg1 : HalfUniformKind::Never;
		case Op::Phi:
			return inst.NumArgs() > 0u ? HalfUniformKind::IfAllArgs : HalfUniformKind::Never;
		case Op::Identity:
		case Op::UndefU1:
		case Op::UndefU32:
		case Op::GetBufferResource:
		case Op::GetBufferResourceIndex:
		case Op::GetAddressResource:
		case Op::GetImageResource:
		case Op::GetSamplerResource:
		case Op::MakeImageAddress:
		case Op::ReadConst:
		case Op::BitCastU16F16:
		case Op::BitCastF16U16:
		case Op::BitCastU32F32:
		case Op::BitCastF32U32:
		case Op::BitCastU64F64:
		case Op::BitCastF64U64:
		case Op::ConvertU16U32:
		case Op::ConvertU32U16:
		case Op::ConvertU8U32:
		case Op::ConvertU32U8:
		case Op::ConvertF32F16:
		case Op::ConvertF16F32:
		case Op::ConvertS32F32:
		case Op::ConvertU32F32:
		case Op::ConvertF32S32:
		case Op::ConvertF64S32:
		case Op::ConvertF32F64:
		case Op::ConvertF64F32:
		case Op::ConvertF32U32:
		case Op::ConvertF64U32:
		case Op::CompositeConstructU64:
		case Op::CompositeConstructU32x2:
		case Op::CompositeConstructU32x3:
		case Op::CompositeConstructF32x2:
		case Op::CompositeConstructU32x4:
		case Op::CompositeExtractU64:
		case Op::CompositeExtractU32x2:
		case Op::CompositeExtractU32x3:
		case Op::CompositeExtractU32x4:
		case Op::PackHalf2x16:
		case Op::PackSnorm2x16:
		case Op::PackUnorm2x16:
		case Op::PackFloat2x16Rtz:
		case Op::FPAbs32:
		case Op::FPNeg32:
		case Op::FPSaturate32:
		case Op::BitFieldInsert:
		case Op::BitFieldUExtract:
		case Op::BitFieldSExtract:
		case Op::SelectU1:
		case Op::SelectU32:
		case Op::SelectF32:
		case Op::SelectF64:
		case Op::IAdd32:
		case Op::IAdd64:
		case Op::ISub32:
		case Op::ISub64:
		case Op::IMul32:
		case Op::UDiv32:
		case Op::SMulHi:
		case Op::UMulHi:
		case Op::IAbs32:
		case Op::ShiftLeftLogical32:
		case Op::ShiftLeftLogical64:
		case Op::ShiftRightLogical32:
		case Op::ShiftRightLogical64:
		case Op::ShiftRightArithmetic32:
		case Op::ShiftRightArithmetic64:
		case Op::BitwiseAnd32:
		case Op::BitwiseAnd64:
		case Op::BitwiseOr32:
		case Op::BitwiseXor32:
		case Op::BitwiseNot32:
		case Op::BitReverse32:
		case Op::BitCount32:
		case Op::FindUMsb32:
		case Op::FindILsb32:
		case Op::SMin32:
		case Op::UMin32:
		case Op::SMax32:
		case Op::UMax32:
		case Op::SMinTri32:
		case Op::UMinTri32:
		case Op::SMaxTri32:
		case Op::UMaxTri32:
		case Op::SMedTri32:
		case Op::UMedTri32:
		case Op::SLessThan32:
		case Op::SLessThan64:
		case Op::SLessThanEqual64:
		case Op::ULessThanEqual64:
		case Op::UGreaterThanEqual64:
		case Op::ULessThan32:
		case Op::ULessThan64:
		case Op::IEqual32:
		case Op::IEqual64:
		case Op::SLessThanEqual32:
		case Op::ULessThanEqual32:
		case Op::SGreaterThan32:
		case Op::UGreaterThan32:
		case Op::UGreaterThan64:
		case Op::INotEqual32:
		case Op::INotEqual64:
		case Op::SGreaterThanEqual32:
		case Op::UGreaterThanEqual32:
		case Op::LogicalOr:
		case Op::LogicalAnd:
		case Op::LogicalXor:
		case Op::LogicalNot:
		case Op::FPOrdEqual32:
		case Op::FPOrdEqual64:
		case Op::FPOrdLessThanEqual64:
		case Op::FPOrdGreaterThanEqual64:
		case Op::FPOrdNotEqual64:
		case Op::FPOrdLessThan64:
		case Op::FPOrdGreaterThan64:
		case Op::FPUnordEqual64:
		case Op::FPUnordNotEqual64:
		case Op::FPUnordLessThan64:
		case Op::FPUnordGreaterThan64:
		case Op::FPUnordLessThanEqual64:
		case Op::FPUnordGreaterThanEqual64:
		case Op::FPUnordEqual32:
		case Op::FPOrdNotEqual32:
		case Op::FPUnordNotEqual32:
		case Op::FPOrdLessThan32:
		case Op::FPUnordLessThan32:
		case Op::FPOrdGreaterThan32:
		case Op::FPUnordGreaterThan32:
		case Op::FPOrdLessThanEqual32:
		case Op::FPUnordLessThanEqual32:
		case Op::FPOrdGreaterThanEqual32:
		case Op::FPUnordGreaterThanEqual32:
		case Op::FPIsNan32:
		case Op::FPIsNan64:
		case Op::FPCmpClass32:
		case Op::FPCmpClass16:
		case Op::FPAdd32:
		case Op::FPSub32:
		case Op::FPFma32:
		case Op::FPMad32:
		case Op::FPMul32:
		case Op::FPAdd64:
		case Op::FPMul64:
		case Op::FPFma64:
		case Op::FPRecip64:
		case Op::FPMin32:
		case Op::FPMax32:
		case Op::FPMin64:
		case Op::FPMax64:
		case Op::FPMinTri32:
		case Op::FPMaxTri32:
		case Op::FPMedTri32:
		case Op::FPRecip32:
		case Op::FPRecipIFlag32:
		case Op::FPRecipSqrt32:
		case Op::FPSqrt:
		case Op::FPSin:
		case Op::FPCos:
		case Op::FPExp2:
		case Op::FPLog2:
		case Op::FPLdexp:
		case Op::FPRoundEven32:
		case Op::FPFloor32:
		case Op::FPCeil32:
		case Op::FPTrunc32:
		case Op::FPFloor64:
		case Op::FPCeil64:
		case Op::FPTrunc64:
		case Op::FPFract32:
		case Op::FPFract64:
		case Op::ImageQueryDimensions:
		case Op::ImageQueryLod: return HalfUniformKind::IfAllArgs;
		case Op::LoadDeviceAddressU32:
		case Op::ImageSampleRaw:
		case Op::ImageGatherRaw:
			return state.wave64_workgroup ? HalfUniformKind::Never : HalfUniformKind::IfAllArgs;
		case Op::LoadBufferU8:
		case Op::LoadBufferU16:
		case Op::LoadBufferU32:
		case Op::LoadBufferU32x2:
		case Op::LoadBufferU32x3:
		case Op::LoadBufferU32x4: {
			const auto idx = inst.Flags<IR::MemoryFlags>().index;
			if (idx >= state.program.memory_info.size()) return HalfUniformKind::Never;
			const auto& mem = state.program.memory_info[idx];
			if (mem.kind != IR::ResourceKind::Buffer || mem.coherent ||
			    mem.resource >= state.program.info.buffers.size()) {
				return HalfUniformKind::Never;
			}
			const auto& buf = state.program.info.buffers[mem.resource];
			if (buf.indirect_root == mem.resource || (buf.packed_stride & (1u << 20u)) != 0u) {
				return HalfUniformKind::Never;
			}
			if (state.wave64_workgroup &&
			    (has_dcache_inv || state.program.has_address_writes ||
			     state.program.has_indirect_buffer_writes || buf.written)) {
				return HalfUniformKind::Never;
			}
			return HalfUniformKind::IfAllArgs;
		}
		case Op::LoadAddressU8:
		case Op::LoadAddressU16:
		case Op::LoadAddressU32: {
			const auto idx = inst.Flags<IR::MemoryFlags>().index;
			if (idx >= state.program.memory_info.size()) return HalfUniformKind::Never;
			const auto& mem = state.program.memory_info[idx];
			if (state.wave64_workgroup) {
				if (op == Op::LoadAddressU32 && mem.kind == IR::ResourceKind::ScalarAddress &&
				    !mem.coherent && !has_dcache_inv && !state.program.has_address_writes &&
				    !state.program.has_indirect_buffer_writes) {
					return HalfUniformKind::IfAllArgs;
				}
				return HalfUniformKind::Never;
			}
			if (op == Op::LoadAddressU32 && mem.kind == IR::ResourceKind::ScalarAddress) {
				return HalfUniformKind::Always;
			}
			if (!mem.coherent &&
			    (mem.kind == IR::ResourceKind::Global || mem.kind == IR::ResourceKind::Flat)) {
				return HalfUniformKind::IfAllArgs;
			}
			return HalfUniformKind::Never;
		}
		case Op::ImageRead: {
			if (state.wave64_workgroup) return HalfUniformKind::Never;
			const auto idx = inst.Flags<IR::MemoryFlags>().index;
			if (idx >= state.program.memory_info.size()) return HalfUniformKind::Never;
			return state.program.memory_info[idx].coherent ? HalfUniformKind::Never
			                                               : HalfUniformKind::IfAllArgs;
		}
		default: return HalfUniformKind::Never;
	}
}

std::unordered_set<const IR::Inst*> ComputeHalfInvariantInsts(const EmitterState& state) {
	std::unordered_set<const IR::Inst*> uniform;
	if ((state.lane_count != 2u && !state.wave64_workgroup) || state.program.dispatcher_fallback) {
		return uniform;
	}
	const bool has_dcache_inv = ProgramHasDataCacheInvalidate(state.program);
	std::vector<std::pair<const IR::Inst*, HalfUniformKind>> candidates;
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			const auto kind = ClassifyHalfUniformity(state, inst, has_dcache_inv);
			if (kind != HalfUniformKind::Never) {
				uniform.insert(&inst);
				if (kind != HalfUniformKind::Always) {
					candidates.emplace_back(&inst, kind);
				}
			}
		}
	}
	const auto is_val_uniform = [&](IR::Value v) {
		const auto* def = v.Resolve().TryInstruction();
		return def == nullptr || uniform.contains(def);
	};
	bool changed = true;
	while (changed) {
		changed = false;
		for (const auto& [inst, kind]: candidates) {
			if (!uniform.contains(inst)) continue;
			bool ok = true;
			if (kind == HalfUniformKind::IfArg1) {
				ok = is_val_uniform(inst->Arg(1));
			} else {
				for (size_t i = 0; i < inst->NumArgs(); ++i) {
					if (!is_val_uniform(inst->Arg(i))) {
						ok = false;
						break;
					}
				}
			}
			if (!ok) {
				uniform.erase(inst);
				changed = true;
			}
		}
	}
	return uniform;
}

bool IsCrossHalfWave64Op(const EmitterState& state, const IR::Inst& inst,
                         const std::unordered_set<const IR::Inst*>& uniform_insts,
                         const std::unordered_set<const IR::Inst*>& local_conds) {
	using Op = IR::ValueOpcode;
	if (ClassifyLdsAccess(state.program, inst) != LdsAccess::None) {
		return true;
	}
	switch (inst.GetOpcode()) {
		case Op::Barrier:
		case Op::StoreCompletion:
		case Op::DataCacheInvalidate:
		case Op::MeshAllocate:
		case Op::Ballot:
		case Op::ReadLane:
		case Op::SubgroupReduceU32:
		case Op::SubgroupReduceF32:
		case Op::SubgroupScanU32:
		case Op::SubgroupScanF32:
		case Op::DataAppend:
		case Op::DataConsume:
		case Op::DppMoveU32:
		case Op::DppUpdateU32:
		case Op::SwizzleU32:
		case Op::PermuteU32:
		case Op::BpermuteU32:
		case Op::WqmU64: return true;
		case Op::ReadFirstLane:
		case Op::SubgroupAny:
		case Op::SubgroupAll: {
			const auto  arg = inst.Arg(0).Resolve();
			const auto* def = arg.TryInstruction();
			return def != nullptr && !uniform_insts.contains(def);
		}
		case Op::ConditionRef: {
			const auto kind = inst.Flags<CFG::BranchCondition>();
			if (kind == CFG::BranchCondition::ScalarInstruction) {
				return false;
			}
			const auto  arg = inst.Arg(0).Resolve();
			const auto* def = arg.TryInstruction();
			if (def == nullptr || uniform_insts.contains(def) || local_conds.contains(&inst)) {
				return false;
			}
			return true;
		}
		default: return false;
	}
}

bool ImpliesFalseImpl(IR::Value guard, IR::Value exec,
                      const std::unordered_set<const IR::Block*>& region,
                      std::unordered_set<const IR::Inst*>& visited, uint32_t depth) {
	guard = guard.Resolve();
	exec  = exec.Resolve();
	if (guard.IsImmediate() && guard.GetType() == IR::Type::U1 && !guard.U1()) {
		return true;
	}
	if (guard == exec) {
		return true;
	}
	if (depth >= 8u) {
		return false;
	}
	const auto* inst = guard.TryInstruction();
	if (inst == nullptr) {
		return false;
	}
	using Op = IR::ValueOpcode;
	switch (inst->GetOpcode()) {
		case Op::LogicalAnd:
			return ImpliesFalseImpl(inst->Arg(0), exec, region, visited, depth + 1u) ||
			       ImpliesFalseImpl(inst->Arg(1), exec, region, visited, depth + 1u);
		case Op::SelectU1: {
			if (ImpliesFalseImpl(inst->Arg(0), exec, region, visited, depth + 1u) &&
			    ImpliesFalseImpl(inst->Arg(2), exec, region, visited, depth + 1u)) {
				return true;
			}
			const auto* cond_inst = inst->Arg(0).Resolve().TryInstruction();
			if (cond_inst != nullptr && cond_inst->GetOpcode() == Op::LogicalNot &&
			    ImpliesFalseImpl(cond_inst->Arg(0), exec, region, visited, depth + 1u) &&
			    ImpliesFalseImpl(inst->Arg(1), exec, region, visited, depth + 1u)) {
				return true;
			}
			return false;
		}
		case Op::Phi: {
			if (inst->Parent() == nullptr || !region.contains(inst->Parent()) ||
			    inst->NumArgs() == 0u) {
				return false;
			}
			if (!visited.insert(inst).second) {
				return true;
			}
			bool has_non_cyclic = false;
			for (size_t i = 0; i < inst->NumArgs(); ++i) {
				const auto  arg = inst->Arg(i).Resolve();
				const auto* ai  = arg.TryInstruction();
				if (ai != nullptr && visited.contains(ai)) {
					continue;
				}
				if (!ImpliesFalseImpl(arg, exec, region, visited, depth + 1u)) {
					visited.erase(inst);
					return false;
				}
				has_non_cyclic = true;
			}
			visited.erase(inst);
			return has_non_cyclic;
		}
		default: return false;
	}
}

bool ImpliesFalse(IR::Value guard, IR::Value exec,
                  const std::unordered_set<const IR::Block*>& region) {
	std::unordered_set<const IR::Inst*> visited;
	return ImpliesFalseImpl(guard, exec, region, visited, 0u);
}

bool IsImageSideEffectOp(IR::ValueOpcode op) {
	using Op = IR::ValueOpcode;
	switch (op) {
		case Op::ImageWrite:
		case Op::ImageAtomicCompareSwap32:
		case Op::ImageAtomicSwap32:
		case Op::ImageAtomicSwap64:
		case Op::ImageAtomicIAdd32:
		case Op::ImageAtomicIAdd64:
		case Op::ImageAtomicSMin32:
		case Op::ImageAtomicUMin32:
		case Op::ImageAtomicUMin64:
		case Op::ImageAtomicSMax32:
		case Op::ImageAtomicUMax32:
		case Op::ImageAtomicUMax64:
		case Op::ImageAtomicAnd32:
		case Op::ImageAtomicAnd64:
		case Op::ImageAtomicOr32:
		case Op::ImageAtomicOr64:
		case Op::ImageAtomicXor32:
		case Op::ImageAtomicXor64:
		case Op::ImageAtomicFMin32:
		case Op::ImageAtomicFMax32: return true;
		default: return false;
	}
}

bool IsSideEffectGuardedByExec(const EmitterState& state, const IR::Inst& inst, IR::Value exec,
                               const std::unordered_set<const IR::Block*>& region) {
	using Op      = IR::ValueOpcode;
	const auto op = inst.GetOpcode();
	const auto buf_acc = IR::BufferAccessOf(op);
	if (buf_acc == IR::BufferAccess::Write || buf_acc == IR::BufferAccess::Atomic) {
		return inst.NumArgs() > 0u && ImpliesFalse(inst.Arg(inst.NumArgs() - 1u), exec, region);
	}
	if (IR::AddressOpcodeInfoOf(op).access == IR::AddressAccess::Write) {
		return inst.NumArgs() > 0u && ImpliesFalse(inst.Arg(inst.NumArgs() - 1u), exec, region);
	}
	const auto sh_acc = IR::SharedAccessOf(op);
	if (sh_acc == IR::SharedAccess::Write || sh_acc == IR::SharedAccess::Atomic) {
		return inst.NumArgs() > 0u && ImpliesFalse(inst.Arg(inst.NumArgs() - 1u), exec, region);
	}
	if (IsImageSideEffectOp(op)) {
		return inst.NumArgs() > 0u && ImpliesFalse(inst.Arg(inst.NumArgs() - 1u), exec, region);
	}
	switch (op) {
		case Op::Void:
		case Op::Reference:
		case Op::ReferenceU32:
		case Op::ControlNop:
		case Op::InstPrefetch: return true;
		case Op::SetTessellationAttribute:
		case Op::SetAttribute:
		case Op::Sendmsg:
		case Op::TtraceData:
		case Op::MeshAllocate:
		case Op::RayQueryInitialize:
		case Op::RayQueryProceed:
		case Op::RayQueryCandidate:
		case Op::RayQueryCandidateInstance:
		case Op::RayQueryCandidateFrontFace:
		case Op::RayQueryConfirm:
		case Op::RayQueryTrinityStart:
		case Op::RayQueryTrinityHit:
		case Op::RayQueryTrinityMeta:
		case Op::RayQueryTrinityStep: return false;
		default: break;
	}
	// Conservatively reject any unhandled Void opcode that may carry side effects.
	return inst.GetType() != IR::Type::Void;
}

bool IsZeroImmediate(IR::Value val) {
	val = val.Resolve();
	if (!val.IsImmediate()) {
		return false;
	}
	switch (val.GetType()) {
		case IR::Type::U1: return !val.U1();
		case IR::Type::U8: return val.U8() == 0u;
		case IR::Type::U16: return val.U16() == 0u;
		case IR::Type::U32: return val.U32() == 0u;
		case IR::Type::U64: return val.U64() == 0ull;
		case IR::Type::F16: return val.F16Bits() == 0u;
		case IR::Type::F32: return std::bit_cast<uint32_t>(val.F32Value()) == 0u;
		default: return false;
	}
}

bool EqualsWhenExecFalse(const EmitterState& state, IR::Value taken_val, IR::Value skip_val,
                         IR::Value exec, const std::unordered_set<const IR::Block*>& region,
                         std::unordered_set<const IR::Inst*>& visited, uint32_t depth = 0u) {
	taken_val = taken_val.Resolve();
	skip_val  = skip_val.Resolve();
	if (taken_val == skip_val) {
		return true;
	}
	if (depth >= 8u) {
		return false;
	}
	const auto* inst = taken_val.TryInstruction();
	if (inst == nullptr) {
		return false;
	}
	if (!visited.insert(inst).second) {
		return true;
	}
	using Op      = IR::ValueOpcode;
	const auto op = inst->GetOpcode();
	bool       ok = false;
	switch (op) {
		case Op::Identity:
			ok = EqualsWhenExecFalse(state, inst->Arg(0), skip_val, exec, region, visited,
			                         depth + 1u);
			break;
		case Op::SelectU1:
		case Op::SelectU32:
		case Op::SelectF32:
		case Op::SelectF64: {
			if (ImpliesFalse(inst->Arg(0), exec, region)) {
				ok = EqualsWhenExecFalse(state, inst->Arg(2), skip_val, exec, region, visited,
				                         depth + 1u);
				break;
			}
			const auto* cond_inst = inst->Arg(0).Resolve().TryInstruction();
			if (cond_inst != nullptr && cond_inst->GetOpcode() == Op::LogicalNot &&
			    ImpliesFalse(cond_inst->Arg(0), exec, region)) {
				ok = EqualsWhenExecFalse(state, inst->Arg(1), skip_val, exec, region, visited,
				                         depth + 1u);
			}
			break;
		}
		case Op::Phi: {
			if (inst->Parent() != nullptr && region.contains(inst->Parent()) &&
			    inst->NumArgs() > 0u) {
				bool has_non_cyclic = false;
				ok                  = true;
				for (size_t i = 0; i < inst->NumArgs(); ++i) {
					const auto  arg = inst->Arg(i).Resolve();
					const auto* ai  = arg.TryInstruction();
					if (ai != nullptr && visited.contains(ai)) {
						continue;
					}
					if (!EqualsWhenExecFalse(state, arg, skip_val, exec, region, visited,
					                         depth + 1u)) {
						ok = false;
						break;
					}
					has_non_cyclic = true;
				}
				ok = ok && has_non_cyclic;
			}
			break;
		}
		default: {
			// Guarded memory loads return 0 when inactive (except BVH BDA missing sentinel ~0u).
			if (IsZeroImmediate(skip_val) && !state.program.info.bvh && !state.program.info.bvh8 &&
			    inst->NumArgs() > 0u && ImpliesFalse(inst->Arg(inst->NumArgs() - 1u), exec, region)) {
				const bool is_buf_read = IR::BufferAccessOf(op) == IR::BufferAccess::Read &&
				                         op != Op::ReadConstBuffer;
				bool is_addr_read = false;
				if (IR::AddressOpcodeInfoOf(op).access == IR::AddressAccess::Read) {
					const auto idx = inst->Flags<IR::MemoryFlags>().index;
					if (idx < state.program.memory_info.size() &&
					    state.program.memory_info[idx].kind != IR::ResourceKind::ScalarAddress) {
						is_addr_read = true;
					}
				}
				const bool is_img_read =
				    op == Op::ImageRead || op == Op::ImageSampleRaw || op == Op::ImageGatherRaw;
				ok = is_buf_read || is_addr_read || is_img_read;
			}
			break;
		}
	}
	visited.erase(inst);
	return ok;
}

std::unordered_set<const IR::Inst*> ComputeLocalSubgroupConditions(
    const EmitterState& state, const std::unordered_set<const IR::Inst*>& uniform_insts) {
	std::unordered_set<const IR::Inst*> local_conds;
	if (!state.wave64_workgroup || state.program.dispatcher_fallback ||
	    state.program.blocks.empty()) {
		return local_conds;
	}
	using Op = IR::ValueOpcode;

	// Count all instruction uses (Block::SetCondition/SetIndirectTarget append Reference /
	// ReferenceU32 directly into block->instructions, so iterating *block counts them once).
	std::unordered_map<const IR::Inst*, uint32_t>                      use_count;
	std::unordered_map<const IR::Inst*, std::vector<const IR::Block*>> inst_user_blocks;
	std::unordered_map<const IR::Inst*, std::vector<const IR::Inst*>>  inst_users;
	std::unordered_map<const IR::Block*, uint32_t>                     pred_count;
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				if (const auto* def = inst.Arg(i).Resolve().TryInstruction(); def != nullptr) {
					++use_count[def];
					inst_user_blocks[def].push_back(block);
					inst_users[def].push_back(&inst);
				}
			}
		}
		const auto& bt = block->terminator;
		if (bt.kind == CFG::TerminatorKind::Branch) {
			if (bt.true_block != nullptr) ++pred_count[bt.true_block];
		} else if (bt.kind == CFG::TerminatorKind::ConditionalBranch) {
			if (bt.true_block != nullptr) ++pred_count[bt.true_block];
			if (bt.false_block != nullptr) ++pred_count[bt.false_block];
		}
	}

	struct ExecCondInfo {
		const IR::Inst* cond_ref = nullptr;
		IR::Value       exec {};
		bool            taken_is_true = false;
	};
	const auto extract_exec_cond = [&](const IR::Block* block) -> std::optional<ExecCondInfo> {
		const auto& term = block->terminator;
		if (term.kind != CFG::TerminatorKind::ConditionalBranch || term.true_block == nullptr ||
		    term.false_block == nullptr) {
			return std::nullopt;
		}
		auto        cond_val = block->Condition().Resolve();
		const auto* cur      = cond_val.TryInstruction();
		bool        inverted = false;
		if (cur != nullptr && cur->GetOpcode() == Op::LogicalNot) {
			const auto it = use_count.find(cur);
			if (it == use_count.end() || it->second != 1u) {
				return std::nullopt;
			}
			inverted = true;
			cur      = cur->Arg(0).Resolve().TryInstruction();
		}
		if (cur == nullptr || cur->GetOpcode() != Op::ConditionRef) {
			return std::nullopt;
		}
		const auto it = use_count.find(cur);
		if (it == use_count.end() || it->second != 1u) {
			return std::nullopt;
		}
		const auto  arg = cur->Arg(0).Resolve();
		const auto* def = arg.TryInstruction();
		if (def == nullptr || uniform_insts.contains(def)) {
			return std::nullopt;
		}
		const auto kind = cur->Flags<CFG::BranchCondition>();
		if (kind == CFG::BranchCondition::ExecNonZero ||
		    kind == CFG::BranchCondition::VccNonZero ||
		    kind == CFG::BranchCondition::SccNonZero) {
			return ExecCondInfo {cur, arg, !inverted};
		}
		if (kind == CFG::BranchCondition::ExecZero || kind == CFG::BranchCondition::VccZero ||
		    kind == CFG::BranchCondition::SccZero) {
			// Zero predicates are pre-inverted (!pred) by translation.
			if (def->GetOpcode() != Op::LogicalNot) {
				return std::nullopt;
			}
			return ExecCondInfo {cur, def->Arg(0).Resolve(), inverted};
		}
		return std::nullopt;
	};

	struct Candidate {
		const IR::Inst*               cond_ref = nullptr;
		std::vector<const IR::Block*> body_blocks;
	};
	std::vector<Candidate> candidates;

	for (const auto* block: state.program.blocks) {
		// Shape 1: 1-sided structured selection (if (any(exec)) { R } -> merge).
		if (const auto info = extract_exec_cond(block); info.has_value()) {
			const auto& term      = block->terminator;
			const auto* taken_blk = info->taken_is_true ? term.true_block : term.false_block;
			const auto* skip_blk  = info->taken_is_true ? term.false_block : term.true_block;
			if (!term.loop_header && term.merge_block != nullptr && skip_blk == term.merge_block &&
			    taken_blk != term.merge_block) {
				const auto* merge_blk = term.merge_block;
				std::unordered_set<const IR::Block*> region;
				std::vector<const IR::Block*>        queue;
				queue.push_back(taken_blk);
				region.insert(taken_blk);
				bool valid = true;
				for (size_t qi = 0; qi < queue.size() && valid; ++qi) {
					const auto* b  = queue[qi];
					const auto& bt = b->terminator;
					if (bt.kind == CFG::TerminatorKind::IndirectBranch) {
						valid = false;
						break;
					}
					const auto push_succ = [&](const IR::Block* s) {
						if (s == nullptr || s == block) {
							valid = false;
							return;
						}
						if (s == merge_blk) {
							return;
						}
						if (region.insert(s).second) {
							queue.push_back(s);
						}
					};
					if (bt.kind == CFG::TerminatorKind::Branch) {
						push_succ(bt.true_block);
					} else if (bt.kind == CFG::TerminatorKind::ConditionalBranch) {
						push_succ(bt.true_block);
						push_succ(bt.false_block);
					} else {
						valid = false;
					}
				}
				if (valid) {
					// Check every instruction in region: side effects guarded, no illegal escapes.
					for (const auto* b: queue) {
						for (const auto& inst: *b) {
							if (!IsSideEffectGuardedByExec(state, inst, info->exec, region)) {
								valid = false;
								break;
							}
							if (const auto uit = inst_user_blocks.find(&inst);
							    uit != inst_user_blocks.end()) {
								for (const auto* ub: uit->second) {
									if (!region.contains(ub) && ub != merge_blk) {
										valid = false;
										break;
									}
								}
							}
							if (valid) {
								if (const auto uinst = inst_users.find(&inst);
								    uinst != inst_users.end()) {
									for (const auto* ui: uinst->second) {
										if (ui->Parent() == merge_blk &&
										    ui->GetOpcode() != Op::Phi) {
											valid = false;
											break;
										}
									}
								}
								if (merge_blk->Condition().Resolve().TryInstruction() == &inst ||
								    merge_blk->IndirectTarget().Resolve().TryInstruction() ==
								        &inst) {
									valid = false;
								}
							}
							if (!valid) break;
						}
						if (!valid) break;
					}
				}
				if (valid) {
					// Check every Phi in merge_block: taken-path incoming equals skip-path when
					// exec=false.
					for (const auto& phi: *merge_blk) {
						if (phi.GetOpcode() != Op::Phi) {
							break;
						}
						IR::Value skip_val;
						bool      has_skip = false;
						for (size_t i = 0; i < phi.NumArgs(); ++i) {
							if (phi.PhiBlock(i) == block) {
								skip_val = phi.Arg(i);
								has_skip = true;
								break;
							}
						}
						if (!has_skip) {
							valid = false;
							break;
						}
						for (size_t i = 0; i < phi.NumArgs(); ++i) {
							if (!region.contains(phi.PhiBlock(i))) {
								continue;
							}
							std::unordered_set<const IR::Inst*> visited;
							if (!EqualsWhenExecFalse(state, phi.Arg(i), skip_val, info->exec,
							                         region, visited)) {
								valid = false;
								break;
							}
						}
						if (!valid) break;
					}
				}
				if (valid) {
					candidates.push_back({info->cond_ref, std::move(queue)});
				}
				continue;
			}
		}

		// Shape 2: Structured loops (header/split-header exit AND latch/continue-block exit).
		const auto& lterm = block->terminator;
		if (!lterm.loop_header || lterm.merge_block == nullptr ||
		    lterm.continue_block == nullptr) {
			continue;
		}
		const auto* merge_blk = lterm.merge_block;
		const auto* cont_blk  = lterm.continue_block;
		std::unordered_set<const IR::Block*> region;
		std::vector<const IR::Block*>        queue;
		region.insert(block);
		queue.push_back(block);
		bool region_ok = true;
		for (size_t qi = 0; qi < queue.size() && region_ok; ++qi) {
			const auto* b  = queue[qi];
			const auto& bt = b->terminator;
			if (bt.kind == CFG::TerminatorKind::IndirectBranch) {
				region_ok = false;
				break;
			}
			const auto push_succ = [&](const IR::Block* s) {
				if (s == nullptr) {
					region_ok = false;
					return;
				}
				if (s == merge_blk || s == block) {
					return;
				}
				if (region.insert(s).second) {
					queue.push_back(s);
				}
			};
			if (bt.kind == CFG::TerminatorKind::Branch) {
				push_succ(bt.true_block);
			} else if (bt.kind == CFG::TerminatorKind::ConditionalBranch) {
				push_succ(bt.true_block);
				push_succ(bt.false_block);
			} else {
				region_ok = false;
			}
		}
		if (!region_ok) {
			continue;
		}

		// Helper: find a header Phi in `block` that implies `tested_exec == false` when false
		// and whose back-edges all imply false when `tested_exec == false`.
		const auto find_header_exec_phi = [&](IR::Value tested_exec) -> const IR::Inst* {
			for (const auto& phi: *block) {
				if (phi.GetOpcode() != Op::Phi) {
					break;
				}
				if (phi.GetType() != IR::Type::U1) {
					continue;
				}
				const IR::Value phi_val(const_cast<IR::Inst*>(&phi));
				if (!ImpliesFalse(tested_exec, phi_val, region)) {
					continue;
				}
				bool back_ok = true;
				for (size_t i = 0; i < phi.NumArgs(); ++i) {
					if (region.contains(phi.PhiBlock(i)) &&
					    !ImpliesFalse(phi.Arg(i), tested_exec, region)) {
						back_ok = false;
						break;
					}
				}
				if (back_ok) {
					return &phi;
				}
			}
			return nullptr;
		};

		// Shape 2A: Header or split-header exit (H -> cond_blk -> if (!any(exec)) goto M).
		const IR::Block* cond_blk = nullptr;
		if (lterm.kind == CFG::TerminatorKind::ConditionalBranch) {
			cond_blk = block;
		} else if (lterm.kind == CFG::TerminatorKind::Branch && lterm.true_block != nullptr &&
		           lterm.true_block != merge_blk && lterm.true_block != block) {
			const auto pit = pred_count.find(lterm.true_block);
			if (pit != pred_count.end() && pit->second == 1u &&
			    lterm.true_block->terminator.kind == CFG::TerminatorKind::ConditionalBranch) {
				cond_blk = lterm.true_block;
			}
		}
		if (cond_blk != nullptr) {
			if (const auto info = extract_exec_cond(cond_blk); info.has_value()) {
				const auto& cterm     = cond_blk->terminator;
				const auto* taken_blk = info->taken_is_true ? cterm.true_block : cterm.false_block;
				const auto* skip_blk  = info->taken_is_true ? cterm.false_block : cterm.true_block;
				if (skip_blk == merge_blk && taken_blk != merge_blk) {
					const IR::Value exec_test   = info->exec;
					IR::Value       header_exec = exec_test;
					bool            valid       = true;
					const auto*     exec_inst   = exec_test.TryInstruction();
					if (exec_inst != nullptr && exec_inst->Parent() == block &&
					    exec_inst->GetOpcode() == Op::Phi) {
						for (size_t i = 0; i < exec_inst->NumArgs(); ++i) {
							if (region.contains(exec_inst->PhiBlock(i)) &&
							    !ImpliesFalse(exec_inst->Arg(i), exec_test, region)) {
								valid = false;
								break;
							}
						}
					} else if (exec_inst != nullptr &&
					           (exec_inst->Parent() == block || exec_inst->Parent() == cond_blk)) {
						const auto* hdr_phi = find_header_exec_phi(exec_test);
						if (hdr_phi == nullptr) {
							valid = false;
						} else {
							header_exec = IR::Value(const_cast<IR::Inst*>(hdr_phi));
						}
					} else if (exec_inst != nullptr && region.contains(exec_inst->Parent())) {
						valid = false;
					}
					if (valid) {
						// Verify header Phis used outside (or referenced by M Phis).
						const auto is_valid_hdr_phi = [&](const IR::Inst* p) {
							if (p->Parent() != block || p->GetOpcode() != Op::Phi) {
								return false;
							}
							for (size_t i = 0; i < p->NumArgs(); ++i) {
								if (!region.contains(p->PhiBlock(i))) {
									continue;
								}
								std::unordered_set<const IR::Inst*> visited;
								if (!EqualsWhenExecFalse(state, p->Arg(i),
								                         IR::Value(const_cast<IR::Inst*>(p)),
								                         exec_test, region, visited)) {
									return false;
								}
							}
							return true;
						};
						for (const auto* b: queue) {
							const IR::Value guard_exec =
							    (b == block || b == cond_blk) ? header_exec : exec_test;
							for (const auto& inst: *b) {
								if (&inst == info->cond_ref) {
									continue;
								}
								if (!IsSideEffectGuardedByExec(state, inst, guard_exec, region)) {
									valid = false;
									break;
								}
								bool used_outside = false;
								bool only_m_phis  = true;
								if (const auto uit = inst_user_blocks.find(&inst);
								    uit != inst_user_blocks.end()) {
									for (const auto* ub: uit->second) {
										if (!region.contains(ub)) {
											used_outside = true;
											if (ub != merge_blk) {
												only_m_phis = false;
											}
										}
									}
								}
								if (used_outside) {
									if (b == block && inst.GetOpcode() == Op::Phi) {
										if (!is_valid_hdr_phi(&inst)) {
											valid = false;
											break;
										}
									} else if (&inst == exec_inst) {
										// exec_test stays false across all skipped iterations.
									} else {
										if (only_m_phis) {
											if (const auto uinst = inst_users.find(&inst);
											    uinst != inst_users.end()) {
												for (const auto* ui: uinst->second) {
													if (ui->Parent() == merge_blk &&
													    ui->GetOpcode() != Op::Phi) {
														only_m_phis = false;
														break;
													}
												}
											}
											if (merge_blk->Condition().Resolve().TryInstruction() ==
											        &inst ||
											    merge_blk->IndirectTarget()
											            .Resolve()
											            .TryInstruction() == &inst) {
												only_m_phis = false;
											}
										}
										if (!only_m_phis) {
											valid = false;
											break;
										}
									}
								}
							}
							if (!valid) break;
						}
						if (valid) {
							for (const auto& phi: *merge_blk) {
								if (phi.GetOpcode() != Op::Phi) {
									break;
								}
								IR::Value skip_val;
								bool      has_skip = false;
								for (size_t i = 0; i < phi.NumArgs(); ++i) {
									if (phi.PhiBlock(i) == cond_blk) {
										skip_val = phi.Arg(i).Resolve();
										has_skip = true;
										break;
									}
								}
								if (!has_skip) {
									valid = false;
									break;
								}
								if (const auto* si = skip_val.TryInstruction();
								    si != nullptr && region.contains(si->Parent())) {
									if (si != exec_inst && !is_valid_hdr_phi(si)) {
										valid = false;
										break;
									}
								}
								for (size_t i = 0; i < phi.NumArgs(); ++i) {
									if (!region.contains(phi.PhiBlock(i)) ||
									    phi.PhiBlock(i) == cond_blk) {
										continue;
									}
									std::unordered_set<const IR::Inst*> visited;
									if (!EqualsWhenExecFalse(state, phi.Arg(i), skip_val, exec_test,
									                         region, visited)) {
										valid = false;
										break;
									}
								}
								if (!valid) break;
							}
						}
					}
					if (valid) {
						candidates.push_back({info->cond_ref, queue});
					}
				}
			}
		}

		// Shape 2B: Latch / continue-block exit (do { ... } while (any(exec_latch))).
		if (cont_blk != block && region.contains(cont_blk) &&
		    cont_blk->terminator.kind == CFG::TerminatorKind::ConditionalBranch) {
			if (const auto info = extract_exec_cond(cont_blk); info.has_value()) {
				const auto& cterm     = cont_blk->terminator;
				const auto* taken_blk = info->taken_is_true ? cterm.true_block : cterm.false_block;
				const auto* skip_blk  = info->taken_is_true ? cterm.false_block : cterm.true_block;
				if (taken_blk == block && skip_blk == merge_blk &&
				    info->cond_ref->Parent() != nullptr &&
				    region.contains(info->cond_ref->Parent())) {
					const IR::Value exec_latch = info->exec;
					const auto*     hdr_phi    = find_header_exec_phi(exec_latch);
					if (hdr_phi != nullptr) {
						const IR::Value header_exec(const_cast<IR::Inst*>(hdr_phi));
						bool            valid = true;
						// Map back-edge value (from cont_blk) -> header Phi in `block`.
						std::unordered_map<const IR::Inst*, const IR::Inst*> back_val_to_phi;
						for (const auto& phi: *block) {
							if (phi.GetOpcode() != Op::Phi) {
								break;
							}
							for (size_t i = 0; i < phi.NumArgs(); ++i) {
								if (phi.PhiBlock(i) == cont_blk) {
									if (const auto* bi = phi.Arg(i).Resolve().TryInstruction();
									    bi != nullptr) {
										back_val_to_phi.emplace(bi, &phi);
									}
								}
							}
						}
						const auto is_latch_invariant = [&](const IR::Inst* inst) {
							if (inst == exec_latch.TryInstruction()) {
								return true;
							}
							if (inst->Parent() == block && inst->GetOpcode() == Op::Phi) {
								for (size_t i = 0; i < inst->NumArgs(); ++i) {
									if (!region.contains(inst->PhiBlock(i))) {
										continue;
									}
									std::unordered_set<const IR::Inst*> visited;
									if (!EqualsWhenExecFalse(
									        state, inst->Arg(i),
									        IR::Value(const_cast<IR::Inst*>(inst)), header_exec,
									        region, visited)) {
										return false;
									}
								}
								return true;
							}
							if (const auto it = back_val_to_phi.find(inst);
							    it != back_val_to_phi.end()) {
								std::unordered_set<const IR::Inst*> visited;
								return EqualsWhenExecFalse(
								    state, IR::Value(const_cast<IR::Inst*>(inst)),
								    IR::Value(const_cast<IR::Inst*>(it->second)), header_exec,
								    region, visited);
							}
							return false;
						};
						for (const auto* b: queue) {
							for (const auto& inst: *b) {
								if (&inst == info->cond_ref) {
									continue;
								}
								if (!IsSideEffectGuardedByExec(state, inst, header_exec, region)) {
									valid = false;
									break;
								}
								bool used_outside = false;
								if (const auto uit = inst_user_blocks.find(&inst);
								    uit != inst_user_blocks.end()) {
									for (const auto* ub: uit->second) {
										if (!region.contains(ub)) {
											used_outside = true;
											break;
										}
									}
								}
								if (used_outside && !is_latch_invariant(&inst)) {
									valid = false;
									break;
								}
							}
							if (!valid) break;
						}
						if (valid) {
							for (const auto& phi: *merge_blk) {
								if (phi.GetOpcode() != Op::Phi) {
									break;
								}
								IR::Value latch_val;
								bool      has_latch = false;
								for (size_t i = 0; i < phi.NumArgs(); ++i) {
									if (phi.PhiBlock(i) == cont_blk) {
										latch_val = phi.Arg(i).Resolve();
										has_latch = true;
										break;
									}
								}
								if (!has_latch) {
									valid = false;
									break;
								}
								for (size_t i = 0; i < phi.NumArgs(); ++i) {
									if (!region.contains(phi.PhiBlock(i)) ||
									    phi.PhiBlock(i) == cont_blk) {
										continue;
									}
									std::unordered_set<const IR::Inst*> visited;
									if (!EqualsWhenExecFalse(state, phi.Arg(i), latch_val,
									                         header_exec, region, visited)) {
										valid = false;
										break;
									}
								}
								if (!valid) break;
							}
						}
						if (valid) {
							candidates.push_back({info->cond_ref, queue});
						}
					}
				}
			}
		}

		// Shape 2C: Mid-body loop break (b in loop_region: if (!any(exec_break)) goto M).
		for (const auto* b: queue) {
			if (b == block || b == cond_blk || b == cont_blk ||
			    b->terminator.kind != CFG::TerminatorKind::ConditionalBranch) {
				continue;
			}
			const auto info = extract_exec_cond(b);
			if (!info.has_value()) {
				continue;
			}
			const auto& bterm     = b->terminator;
			const auto* taken_blk = info->taken_is_true ? bterm.true_block : bterm.false_block;
			const auto* skip_blk  = info->taken_is_true ? bterm.false_block : bterm.true_block;
			if (skip_blk != merge_blk || taken_blk == merge_blk || taken_blk == nullptr) {
				continue;
			}
			// Collect tail blocks reachable from taken_blk before header `block` or `merge_blk`.
			std::unordered_set<const IR::Block*> tail_region;
			std::vector<const IR::Block*>        tail_queue;
			bool                                 reaches_header = false;
			bool                                 tail_ok        = true;
			if (taken_blk == block) {
				reaches_header = true;
			} else {
				tail_region.insert(taken_blk);
				tail_queue.push_back(taken_blk);
				for (size_t ti = 0; ti < tail_queue.size() && tail_ok; ++ti) {
					const auto* tb  = tail_queue[ti];
					const auto& tbt = tb->terminator;
					if (tbt.kind == CFG::TerminatorKind::IndirectBranch) {
						tail_ok = false;
						break;
					}
					const auto push_t = [&](const IR::Block* s) {
						if (s == nullptr) {
							tail_ok = false;
							return;
						}
						if (s == merge_blk) {
							return;
						}
						if (s == block) {
							reaches_header = true;
							return;
						}
						if (!region.contains(s)) {
							tail_ok = false;
							return;
						}
						if (tail_region.insert(s).second) {
							tail_queue.push_back(s);
						}
					};
					if (tbt.kind == CFG::TerminatorKind::Branch) {
						push_t(tbt.true_block);
					} else if (tbt.kind == CFG::TerminatorKind::ConditionalBranch) {
						push_t(tbt.true_block);
						push_t(tbt.false_block);
					} else {
						tail_ok = false;
					}
				}
			}
			if (!tail_ok) {
				continue;
			}
			const IR::Value exec_break = info->exec;
			const auto*     hdr_phi    = reaches_header ? find_header_exec_phi(exec_break) : nullptr;
			if (reaches_header && hdr_phi == nullptr) {
				continue;
			}
			const IR::Value header_exec =
			    hdr_phi != nullptr ? IR::Value(const_cast<IR::Inst*>(hdr_phi)) : exec_break;
			bool valid = true;
			const auto is_valid_hdr_phi = [&](const IR::Inst* p) {
				if (p->Parent() != block || p->GetOpcode() != Op::Phi) {
					return false;
				}
				for (size_t i = 0; i < p->NumArgs(); ++i) {
					if (!region.contains(p->PhiBlock(i))) {
						continue;
					}
					std::unordered_set<const IR::Inst*> visited;
					if (!EqualsWhenExecFalse(state, p->Arg(i), IR::Value(const_cast<IR::Inst*>(p)),
					                         header_exec, region, visited)) {
						return false;
					}
					std::unordered_set<const IR::Inst*> visited2;
					if (reaches_header &&
					    !EqualsWhenExecFalse(state, p->Arg(i), IR::Value(const_cast<IR::Inst*>(p)),
					                         exec_break, region, visited2)) {
						return false;
					}
				}
				return true;
			};
			const auto& check_blocks = reaches_header ? queue : tail_queue;
			for (const auto* cb: check_blocks) {
				const IR::Value guard_exec = tail_region.contains(cb) ? exec_break : header_exec;
				for (const auto& inst: *cb) {
					if (&inst == info->cond_ref) {
						continue;
					}
					if (!IsSideEffectGuardedByExec(state, inst, guard_exec, region)) {
						valid = false;
						break;
					}
					bool used_outside = false;
					bool only_m_phis  = true;
					if (const auto uit = inst_user_blocks.find(&inst);
					    uit != inst_user_blocks.end()) {
						for (const auto* ub: uit->second) {
							if (!region.contains(ub)) {
								used_outside = true;
								if (ub != merge_blk) {
									only_m_phis = false;
								}
							}
						}
					}
					if (used_outside) {
						if (cb == block && inst.GetOpcode() == Op::Phi) {
							if (!is_valid_hdr_phi(&inst)) {
								valid = false;
								break;
							}
						} else if (&inst == exec_break.TryInstruction()) {
							// exec_break stays false across skipped tail/iterations.
						} else {
							if (only_m_phis) {
								if (const auto uinst = inst_users.find(&inst);
								    uinst != inst_users.end()) {
									for (const auto* ui: uinst->second) {
										if (ui->Parent() == merge_blk &&
										    ui->GetOpcode() != Op::Phi) {
											only_m_phis = false;
											break;
										}
									}
								}
							}
							if (!only_m_phis) {
								valid = false;
								break;
							}
						}
					}
				}
				if (!valid) break;
			}
			if (valid) {
				for (const auto& phi: *merge_blk) {
					if (phi.GetOpcode() != Op::Phi) {
						break;
					}
					IR::Value skip_val;
					bool      has_skip = false;
					for (size_t i = 0; i < phi.NumArgs(); ++i) {
						if (phi.PhiBlock(i) == b) {
							skip_val = phi.Arg(i).Resolve();
							has_skip = true;
							break;
						}
					}
					if (!has_skip) {
						valid = false;
						break;
					}
					if (reaches_header) {
						if (const auto* si = skip_val.TryInstruction();
						    si != nullptr && region.contains(si->Parent())) {
							if (si != exec_break.TryInstruction() && !is_valid_hdr_phi(si)) {
								valid = false;
								break;
							}
						}
					}
					for (size_t i = 0; i < phi.NumArgs(); ++i) {
						const auto* pb = phi.PhiBlock(i);
						if (pb == b || !region.contains(pb)) {
							continue;
						}
						if (!reaches_header && !tail_region.contains(pb)) {
							continue;
						}
						const IR::Value cmp_exec =
						    tail_region.contains(pb) ? exec_break : header_exec;
						std::unordered_set<const IR::Inst*> visited;
						if (!EqualsWhenExecFalse(state, phi.Arg(i), skip_val, cmp_exec, region,
						                         visited)) {
							valid = false;
							break;
						}
					}
					if (!valid) break;
				}
			}
			if (valid) {
				candidates.push_back({info->cond_ref, reaches_header ? queue : tail_queue});
			}
		}
	}

	// Greatest fixed point (optimistic elimination): start with all structurally valid candidates
	// local and remove any candidate whose region contains a real cross-half op or a removed
	// ConditionRef. Allows mutually-nested loop header + mid-body breaks to clear together.
	for (const auto& cand: candidates) {
		local_conds.insert(cand.cond_ref);
	}
	bool changed = true;
	while (changed) {
		changed = false;
		for (const auto& cand: candidates) {
			if (!local_conds.contains(cand.cond_ref)) {
				continue;
			}
			bool has_cross_half = false;
			for (const auto* b: cand.body_blocks) {
				for (const auto& inst: *b) {
					if (&inst == cand.cond_ref) {
						continue;
					}
					if (IsCrossHalfWave64Op(state, inst, uniform_insts, local_conds)) {
						has_cross_half = true;
						break;
					}
				}
				if (has_cross_half) {
					break;
				}
			}
			if (has_cross_half) {
				local_conds.erase(cand.cond_ref);
				changed = true;
			}
		}
	}
	return local_conds;
}

template <typename EmitInstruction>
void EmitBlock(ValueEmitContext& ctx, const IR::Block* block, const LdsSyncPlan& lds_sync,
               const std::unordered_set<const IR::Inst*>& uniform_insts,
               EmitInstruction&& emit_instruction) {
	ctx.state.current_block = block;
	EmitLabel(ctx.state, block->Definition());
	bool            emitted_non_phi = false;
	const auto      entry           = lds_sync.active ? lds_sync.EntryFor(block) : LdsForwardEntry {};
	LdsBlockState   lds_state {entry.read, false, entry.write, entry.write_exec};
	for (const auto& inst: *block) {
		if (inst.GetOpcode() == IR::ValueOpcode::Phi) {
			if (emitted_non_phi) {
				ctx.Fail(inst, "appears after a non-Phi instruction");
			}
		} else {
			emitted_non_phi = true;
		}
		const auto lds_access =
		    lds_sync.active ? ClassifyLdsAccess(ctx.state.program, inst) : LdsAccess::None;
		if (lds_access != LdsAccess::None) {
			const bool bar = NeedsLdsBarrierBefore(lds_state, lds_access, inst);
			if (bar) {
				EmitSubgroupLdsBarrier(ctx.state);
			}
			ApplyLdsAccess(lds_state, lds_access, inst, bar);
		}
		for (uint32_t half = 0; half < ctx.state.lane_count; half++) {
			auto& lane          = half == 0 ? ctx : *ctx.other_half;
			ctx.state.lane_half = half;
			if (half != 0 && uniform_insts.contains(&inst)) {
				if (inst.Definition(0) != 0) {
					lane.Define(inst, ctx.Result(inst));
				}
				continue;
			}
			if (half == 0 || (inst.GetOpcode() != IR::ValueOpcode::Barrier &&
			                  inst.GetOpcode() != IR::ValueOpcode::StoreCompletion &&
			                  inst.GetOpcode() != IR::ValueOpcode::DataCacheInvalidate &&
			                  inst.GetOpcode() != IR::ValueOpcode::MeshAllocate)) {
				emit_instruction(lane, inst);
			}
		}
		ctx.state.lane_half = 0;
	}
	if (lds_sync.active && NeedsLdsExitBarrier(lds_state, lds_sync.ExitFor(block))) {
		EmitSubgroupLdsBarrier(ctx.state);
	}
}

void PatchStructuredPhis(ValueEmitContext& ctx, StructuredFunctionState& structured) {
	for (const auto& deferred: structured.deferred_phis) {
		auto& lane = deferred.half == 0 ? ctx : *ctx.other_half;
		for (size_t index = 0; index < deferred.instruction->NumArgs(); index++) {
			const auto* predecessor = deferred.instruction->PhiBlock(index);
			const auto  found       = structured.block_exit_labels.find(predecessor);
			if (found == structured.block_exit_labels.end()) {
				ctx.Fail(*deferred.instruction, "has a predecessor that was not emitted");
			}
			ctx.state.builder.PatchDeferredPhi(
			    deferred.phi, index, lane.Def(deferred.instruction->Arg(index)), found->second);
		}
	}
}

void EmitStructuredFunction(ValueEmitContext& ctx, const LdsSyncPlan& lds_sync) {
	const auto&             program          = ctx.state.program;
	const auto              uniform_insts    = ComputeHalfInvariantInsts(ctx.state);
	const auto              wave_uniform     = IR::ComputeWaveUniformity(program, true);
	const auto              dispatch_uniform =
	    IR::ComputeUniformity(program, IR::UniformScope::Dispatch, true).uniform_insts;
	const auto              local_conds      = ComputeLocalSubgroupConditions(ctx.state, wave_uniform);
	ctx.wave_uniform_insts                   = &wave_uniform;
	ctx.dispatch_uniform_insts               = &dispatch_uniform;
	ctx.local_subgroup_conditions            = &local_conds;
	if (ctx.other_half != nullptr) {
		ctx.other_half->wave_uniform_insts        = &wave_uniform;
		ctx.other_half->dispatch_uniform_insts    = &dispatch_uniform;
		ctx.other_half->local_subgroup_conditions = &local_conds;
	}
	StructuredFunctionState structured;
	ctx.state.builder.AddFunction(spv::OpBranch, program.blocks.front()->Definition());
	for (size_t index = 0; index < program.blocks.size(); index++) {
		const auto* block = program.blocks[index];
		EmitBlock(ctx, block, lds_sync, uniform_insts,
		          [&](ValueEmitContext& lane, const IR::Inst& inst) {
			          EmitStructuredInstruction(lane, structured, inst);
		          });
		structured.block_exit_labels.emplace(block, ctx.state.current_label);
		EmitStructuredTerminator(ctx, block);
	}
	PatchStructuredPhis(ctx, structured);
	ctx.wave_uniform_insts        = nullptr;
	ctx.dispatch_uniform_insts    = nullptr;
	ctx.local_subgroup_conditions = nullptr;
	if (ctx.other_half != nullptr) {
		ctx.other_half->wave_uniform_insts        = nullptr;
		ctx.other_half->dispatch_uniform_insts    = nullptr;
		ctx.other_half->local_subgroup_conditions = nullptr;
	}
}

void EmitDispatcherFunction(ValueEmitContext& ctx, const DispatcherFunctionState& dispatcher,
                            const LdsSyncPlan& lds_sync) {
	auto&                                     state = ctx.state;
	const auto*                               entry = state.program.blocks.front();
	const std::unordered_set<const IR::Inst*> no_uniform;
	state.builder.AddFunction(spv::OpBranch, entry->Definition());
	EmitBlock(ctx, entry, lds_sync, no_uniform,
	          [&](ValueEmitContext& lane, const IR::Inst& inst) {
		          EmitDispatcherInstruction(lane, dispatcher, inst);
	          });
	const auto initial_pc     = EmitDispatcherNextPc(ctx, dispatcher, entry);
	const auto initial_parent = state.current_label;
	state.builder.AddFunction(spv::OpBranch, dispatcher.header_label);

	state.current_block = nullptr;
	EmitLabel(state, dispatcher.header_label);
	const auto pc      = state.builder.AllocateId();
	const auto next_pc = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32(state), pc, initial_pc, initial_parent, next_pc,
	                          dispatcher.continue_label);
	const auto done = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), done, pc,
	                          ConstantU32(ctx.state, UINT32_MAX));
	state.builder.AddFunction(spv::OpLoopMerge, dispatcher.merge_label, dispatcher.continue_label,
	                          spv::LoopControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, done, dispatcher.merge_label,
	                          dispatcher.select_label);

	EmitLabel(state, dispatcher.select_label);
	state.builder.AddFunction(spv::OpSelectionMerge, dispatcher.after_switch_label,
	                          spv::SelectionControlMaskNone);
	std::vector<uint32_t> words {spv::OpSwitch, pc, dispatcher.after_switch_label};
	for (size_t index = 1; index < state.program.blocks.size(); index++) {
		words.push_back(state.program.blocks[index]->id);
		words.push_back(state.program.blocks[index]->Definition());
	}
	state.builder.AddFunction(words);
	std::vector<uint32_t> next_pc_words {spv::OpPhi, TypeU32(state), next_pc,
	                                     ConstantU32(state, UINT32_MAX), dispatcher.select_label};

	for (size_t index = 1; index < state.program.blocks.size(); index++) {
		EmitBlock(ctx, state.program.blocks[index], lds_sync, no_uniform,
		          [&](ValueEmitContext& lane, const IR::Inst& inst) {
			          EmitDispatcherInstruction(lane, dispatcher, inst);
		          });
		const auto selected = EmitDispatcherNextPc(ctx, dispatcher, state.program.blocks[index]);
		next_pc_words.push_back(selected);
		next_pc_words.push_back(state.current_label);
		state.builder.AddFunction(spv::OpBranch, dispatcher.after_switch_label);
	}
	state.current_block = nullptr;
	EmitLabel(state, dispatcher.after_switch_label);
	state.builder.AddFunction(next_pc_words);
	state.builder.AddFunction(spv::OpBranch, dispatcher.continue_label);
	EmitLabel(state, dispatcher.continue_label);
	state.builder.AddFunction(spv::OpBranch, dispatcher.header_label);
	EmitLabel(state, dispatcher.merge_label);
	EmitReturn(ctx);
}

} // namespace

Wave64HelperNeeds AnalyzeWave64HelperNeeds(const EmitterState& state) {
	Wave64HelperNeeds needs;
	if (!state.wave64_workgroup) {
		return needs;
	}
	const auto uniform_insts = IR::ComputeWaveUniformity(state.program, true);
	const auto local_conds   = ComputeLocalSubgroupConditions(state, uniform_insts);
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			using Op = IR::ValueOpcode;
			switch (inst.GetOpcode()) {
				case Op::Ballot: needs.ballot = true; break;
				case Op::ReadLane:
				case Op::DataAppend:
				case Op::DataConsume: needs.shuffle = true; break;
				case Op::ReadFirstLane: {
					const auto  arg = inst.Arg(0).Resolve();
					const auto* def = arg.TryInstruction();
					if (def == nullptr || uniform_insts.contains(def)) {
						break;
					}
					const auto t = inst.Arg(0).GetType();
					if (t == IR::Type::U32 || t == IR::Type::U8 || t == IR::Type::U16 ||
					    t == IR::Type::F16 || t == IR::Type::F32) {
						needs.readfirstlane = true;
					} else {
						needs.ballot  = true;
						needs.shuffle = true;
					}
					break;
				}
				case Op::ConditionRef: {
					const auto kind = inst.Flags<CFG::BranchCondition>();
					if (kind == CFG::BranchCondition::ScalarInstruction) break;
					const auto  arg = inst.Arg(0).Resolve();
					const auto* def = arg.TryInstruction();
					if (def == nullptr || uniform_insts.contains(def) ||
					    local_conds.contains(&inst))
						break;
					const bool zero = kind == CFG::BranchCondition::ExecZero ||
					                  kind == CFG::BranchCondition::VccZero ||
					                  kind == CFG::BranchCondition::SccZero;
					if (zero)
						needs.cond_all = true;
					else
						needs.cond_any = true;
					break;
				}
				case Op::SubgroupAny:
				case Op::SubgroupAll: {
					const auto  arg = inst.Arg(0).Resolve();
					const auto* def = arg.TryInstruction();
					if (def == nullptr || uniform_insts.contains(def)) {
						break;
					}
					if (inst.GetOpcode() == Op::SubgroupAll)
						needs.cond_all = true;
					else
						needs.cond_any = true;
					break;
				}
				case Op::SubgroupReduceU32:
				case Op::SubgroupReduceF32:
				case Op::SubgroupScanU32:
				case Op::SubgroupScanF32: needs.shared = true; break;
				default: break;
			}
		}
	}
	needs.shared = needs.shared || needs.ballot || needs.cond_any || needs.cond_all ||
	               needs.shuffle || needs.readfirstlane;
	return needs;
}

bool CanUseMultiWave64Workgroup(const EmitterState& state, uint32_t waves, uint32_t lds_bytes) {
	if (waves <= 1u || waves > 16u || state.program.dispatcher_fallback ||
	    state.program.blocks.empty()) {
		return false;
	}
	const auto     needs        = AnalyzeWave64HelperNeeds(state);
	const uint64_t required_lds = static_cast<uint64_t>(lds_bytes) +
	                              (needs.shared ? static_cast<uint64_t>(528u) * waves : 0ull);
	if (required_lds > 32u * 1024u) {
		return false;
	}
	const auto wg_u = IR::ComputeUniformity(state.program, IR::UniformScope::Workgroup, true);
	if (wg_u.non_uniform_blocks.empty()) {
		return true;
	}
	const auto wave_u      = IR::ComputeWaveUniformity(state.program, true);
	const auto local_conds = ComputeLocalSubgroupConditions(state, wave_u);
	const auto lds_sync    = BuildLdsSyncPlan(state);
	for (const IR::Block* block: wg_u.non_uniform_blocks) {
		if (lds_sync.active) {
			const auto    entry = lds_sync.EntryFor(block);
			LdsBlockState lds_state {entry.read, false, entry.write, entry.write_exec};
			for (const auto& inst: *block) {
				const auto acc = ClassifyLdsAccess(state.program, inst);
				if (acc != LdsAccess::None) {
					if (NeedsLdsBarrierBefore(lds_state, acc, inst)) {
						return false;
					}
					ApplyLdsAccess(lds_state, acc, inst, false);
				}
			}
			if (NeedsLdsExitBarrier(lds_state, lds_sync.ExitFor(block))) {
				return false;
			}
		}
		for (const auto& inst: *block) {
			using Op = IR::ValueOpcode;
			switch (inst.GetOpcode()) {
				case Op::StoreCompletion:
				case Op::Ballot:
				case Op::ReadLane:
				case Op::DataAppend:
				case Op::DataConsume:
				case Op::SubgroupReduceU32:
				case Op::SubgroupReduceF32:
				case Op::SubgroupScanU32:
				case Op::SubgroupScanF32: return false;
				case Op::ReadFirstLane:
				case Op::SubgroupAny:
				case Op::SubgroupAll: {
					const auto* def = inst.Arg(0).Resolve().TryInstruction();
					if (def != nullptr && !wave_u.contains(def)) {
						return false;
					}
					break;
				}
				case Op::ConditionRef: {
					const auto kind = inst.Flags<CFG::BranchCondition>();
					if (kind == CFG::BranchCondition::ScalarInstruction) break;
					const auto* def = inst.Arg(0).Resolve().TryInstruction();
					if (def != nullptr && !wave_u.contains(def) && !local_conds.contains(&inst)) {
						return false;
					}
					break;
				}
				default: break;
			}
		}
	}
	return true;
}

void EmitWave64Barrier(EmitterState& state) {
	state.builder.AddFunction(
	    spv::OpControlBarrier, ConstantU32(state, spv::ScopeWorkgroup),
	    ConstantU32(state, spv::ScopeWorkgroup),
	    ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask |
	                           spv::MemorySemanticsWorkgroupMemoryMask));
}

uint32_t Wave64SharedElementPointer(EmitterState& state, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	if (state.wave64_shared_is_block) {
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypeU32ElementPointer(state, spv::StorageClassWorkgroup),
		                          pointer, state.wave64_shared_variable, ConstantU32(state, 0u),
		                          index);
	} else {
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypeU32ElementPointer(state, spv::StorageClassWorkgroup),
		                          pointer, state.wave64_shared_variable, index);
	}
	return pointer;
}

uint32_t EmitAcquireWave64Bank(EmitterState& state) {
	const auto u32_t = TypeU32(state);
	const auto bank  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32_t, bank, state.wave64_bank_variable);
	const auto next = EmitBinaryU32(state, spv::OpBitwiseXor, bank, ConstantU32(state, 66u));
	state.builder.AddFunction(spv::OpStore, state.wave64_bank_variable, next);
	if (state.wave64_waves > 1u) {
		const auto lid     = EmitLocalInvocationIndex(state);
		const auto wave_id = EmitBinaryU32(state, spv::OpShiftRightLogical, lid,
		                                   ConstantU32(state, 6u));
		const auto base    = EmitBinaryU32(state, spv::OpIMul, wave_id, ConstantU32(state, 132u));
		return EmitAddU32(state, base, bank);
	}
	return bank;
}

void DefineWave64WorkgroupHelpers(EmitterState& state) {
	const auto needs = AnalyzeWave64HelperNeeds(state);
	if (!needs.shared) {
		return;
	}
	const auto u32_t    = TypeU32(state);
	const auto bool_t   = TypeBool(state);
	const auto v4u32_t  = TypeU32Vector(state, 4);
	const auto scope_sg = ConstantU32(state, spv::ScopeSubgroup);
	const auto load_shared = [&](uint32_t index) {
		const auto val = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32_t, val, Wave64SharedElementPointer(state, index));
		return val;
	};
	const auto emit_warp_slot = [&](uint32_t lid, uint32_t bank) {
		const auto is_leader = Binary(state, spv::OpIEqual, bool_t,
		                              EmitBinaryU32(state, spv::OpBitwiseAnd, lid,
		                                            ConstantU32(state, 31u)),
		                              ConstantU32(state, 0u));
		const auto half =
		    EmitBinaryU32(state, spv::OpShiftRightLogical, lid, ConstantU32(state, 5u));
		const auto slot =
		    EmitAddU32(state, bank, EmitAddU32(state, ConstantU32(state, 64u), half));
		return std::pair {is_leader, slot};
	};

	// 1. wave64_ballot(bool pred, uint bank) -> uvec4 (1-barrier double-buffered)
	if (needs.ballot) {
		const auto fn_type = state.builder.Type(spv::OpTypeFunction, v4u32_t, bool_t, u32_t);
		state.wave64_ballot_function = state.builder.AllocateId();
		const auto pred        = state.builder.AllocateId();
		const auto bank        = state.builder.AllocateId();
		const auto entry_label = state.builder.AllocateId();
		state.builder.AddName(state.wave64_ballot_function, "wave64_ballot");
		state.builder.AddFunction(spv::OpFunction, v4u32_t, state.wave64_ballot_function,
		                          spv::FunctionControlMaskNone, fn_type);
		state.builder.AddFunction(spv::OpFunctionParameter, bool_t, pred);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, bank);
		EmitLabel(state, entry_label);
		const auto lid        = EmitSubgroupLocalInvocationId(state);
		const auto sub_ballot = state.builder.AllocateId();
		const auto mask       = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, v4u32_t, sub_ballot, scope_sg,
		                          pred);
		state.builder.AddFunction(spv::OpCompositeExtract, u32_t, mask, sub_ballot, 0);
		const auto [is_leader, slot] = emit_warp_slot(lid, bank);
		EmitIfCondition(state, is_leader, [&] {
			state.builder.AddFunction(spv::OpStore, Wave64SharedElementPointer(state, slot), mask);
		});
		EmitWave64Barrier(state);
		const auto lo     = load_shared(EmitAddU32(state, bank, ConstantU32(state, 64u)));
		const auto hi     = load_shared(EmitAddU32(state, bank, ConstantU32(state, 65u)));
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, v4u32_t, result, lo, hi,
		                          ConstantU32(state, 0u), ConstantU32(state, 0u));
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}

	// 2 & 3. wave64_cond_any / wave64_cond_all(bool pred, uint bank) -> bool
	const auto define_cond = [&](uint32_t& fn_id, const char* name, spv::Op vote_op,
	                             spv::Op combine_op) {
		const auto fn_type     = state.builder.Type(spv::OpTypeFunction, bool_t, bool_t, u32_t);
		fn_id                  = state.builder.AllocateId();
		const auto pred        = state.builder.AllocateId();
		const auto bank        = state.builder.AllocateId();
		const auto entry_label = state.builder.AllocateId();
		state.builder.AddName(fn_id, name);
		state.builder.AddFunction(spv::OpFunction, bool_t, fn_id, spv::FunctionControlMaskNone,
		                          fn_type);
		state.builder.AddFunction(spv::OpFunctionParameter, bool_t, pred);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, bank);
		EmitLabel(state, entry_label);
		const auto lid      = EmitSubgroupLocalInvocationId(state);
		const auto sub_vote = state.builder.AllocateId();
		state.builder.AddFunction(vote_op, bool_t, sub_vote, scope_sg, pred);
		const auto word = Select(state, u32_t, sub_vote, ConstantU32(state, 1u),
		                         ConstantU32(state, 0u));
		const auto [is_leader, slot] = emit_warp_slot(lid, bank);
		EmitIfCondition(state, is_leader, [&] {
			state.builder.AddFunction(spv::OpStore, Wave64SharedElementPointer(state, slot), word);
		});
		EmitWave64Barrier(state);
		const auto w0       = load_shared(EmitAddU32(state, bank, ConstantU32(state, 64u)));
		const auto w1       = load_shared(EmitAddU32(state, bank, ConstantU32(state, 65u)));
		const auto combined = EmitBinaryU32(state, combine_op, w0, w1);
		const auto result   = Binary(state, spv::OpINotEqual, bool_t, combined,
		                             ConstantU32(state, 0u));
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	};
	if (needs.cond_any) {
		define_cond(state.wave64_cond_any_function, "wave64_cond_any", spv::OpGroupNonUniformAny,
		            spv::OpBitwiseOr);
	}
	if (needs.cond_all) {
		define_cond(state.wave64_cond_all_function, "wave64_cond_all", spv::OpGroupNonUniformAll,
		            spv::OpBitwiseAnd);
	}

	// 4. wave64_shuffle_u32(uint val, uint lane, uint bank) -> uint
	if (needs.shuffle) {
		const auto fn_type = state.builder.Type(spv::OpTypeFunction, u32_t, u32_t, u32_t, u32_t);
		state.wave64_shuffle_u32_function = state.builder.AllocateId();
		const auto val         = state.builder.AllocateId();
		const auto lane        = state.builder.AllocateId();
		const auto bank        = state.builder.AllocateId();
		const auto entry_label = state.builder.AllocateId();
		state.builder.AddName(state.wave64_shuffle_u32_function, "wave64_shuffle_u32");
		state.builder.AddFunction(spv::OpFunction, u32_t, state.wave64_shuffle_u32_function,
		                          spv::FunctionControlMaskNone, fn_type);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, val);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, lane);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, bank);
		EmitLabel(state, entry_label);
		const auto lid = EmitSubgroupLocalInvocationId(state);
		state.builder.AddFunction(spv::OpStore,
		                          Wave64SharedElementPointer(state, EmitAddU32(state, bank, lid)),
		                          val);
		EmitWave64Barrier(state);
		const auto idx    = EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 63u));
		const auto result = load_shared(EmitAddU32(state, bank, idx));
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}

	// 5. wave64_readfirstlane_u32(uint val, bool exec, uint bank) -> uint (1-barrier double-buffered)
	if (needs.readfirstlane) {
		const auto fn_type = state.builder.Type(spv::OpTypeFunction, u32_t, u32_t, bool_t, u32_t);
		state.wave64_readfirstlane_u32_function = state.builder.AllocateId();
		const auto val         = state.builder.AllocateId();
		const auto exec        = state.builder.AllocateId();
		const auto bank        = state.builder.AllocateId();
		const auto entry_label = state.builder.AllocateId();
		state.builder.AddName(state.wave64_readfirstlane_u32_function, "wave64_readfirstlane_u32");
		state.builder.AddFunction(spv::OpFunction, u32_t, state.wave64_readfirstlane_u32_function,
		                          spv::FunctionControlMaskNone, fn_type);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, val);
		state.builder.AddFunction(spv::OpFunctionParameter, bool_t, exec);
		state.builder.AddFunction(spv::OpFunctionParameter, u32_t, bank);
		EmitLabel(state, entry_label);
		const auto lid        = EmitSubgroupLocalInvocationId(state);
		const auto sub_ballot = state.builder.AllocateId();
		const auto mask       = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, v4u32_t, sub_ballot, scope_sg,
		                          exec);
		state.builder.AddFunction(spv::OpCompositeExtract, u32_t, mask, sub_ballot, 0);
		const auto [is_leader, slot] = emit_warp_slot(lid, bank);
		state.builder.AddFunction(spv::OpStore,
		                          Wave64SharedElementPointer(state, EmitAddU32(state, bank, lid)),
		                          val);
		EmitIfCondition(state, is_leader, [&] {
			state.builder.AddFunction(spv::OpStore, Wave64SharedElementPointer(state, slot), mask);
		});
		EmitWave64Barrier(state);
		const auto lo     = load_shared(EmitAddU32(state, bank, ConstantU32(state, 64u)));
		const auto hi     = load_shared(EmitAddU32(state, bank, ConstantU32(state, 65u)));
		const auto lo_lsb = EmitGlsl<GLSLstd450FindILsb, IR::Type::U32>(state, lo);
		const auto hi_lsb = EmitGlsl<GLSLstd450FindILsb, IR::Type::U32>(state, hi);
		const auto hi_lane = EmitGlsl<GLSLstd450SMax, IR::Type::U32>(
		    state, EmitBinaryU32(state, spv::OpBitwiseOr, hi_lsb, ConstantU32(state, 32u)),
		    ConstantU32(state, 0u));
		const auto has_lo = Binary(state, spv::OpINotEqual, bool_t, lo, ConstantU32(state, 0u));
		const auto first  = Select(state, u32_t, has_lo, lo_lsb, hi_lane);
		const auto result = load_shared(EmitAddU32(state, bank, first));
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
}

uint32_t TypeId(EmitterState& state, IR::Type type) {
	switch (type) {
		case IR::Type::U1: return TypeBool(state);
		case IR::Type::U8:
		case IR::Type::U16:
		case IR::Type::U32:
		case IR::Type::F16: return TypeU32(state);
		case IR::Type::U64: return TypeU64(state);
		case IR::Type::Bvh8Result: return TypeBvh8Result(state);
		case IR::Type::U32x2: return TypeU32Pair(state);
		case IR::Type::F32: return TypeF32(state);
		case IR::Type::F64: return TypeF64(state);
		case IR::Type::U32x3: return TypeU32Vector(state, 3);
		case IR::Type::U32x4: return TypeU32Vector(state, 4);
		case IR::Type::F32x2: return TypeF32Vector(state, 2);
		default: return 0;
	}
}

uint32_t ValueEmitContext::Def(IR::Value value) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		switch (value.GetType()) {
			case IR::Type::U1: return ConstantBool(state, value.U1());
			case IR::Type::U8: return ConstantU32(state, value.U8());
			case IR::Type::U16: return ConstantU32(state, value.U16());
			case IR::Type::U32: return ConstantU32(state, value.U32());
			case IR::Type::U64: return ConstantU64(state, value.U64());
			case IR::Type::F16: return ConstantU32(state, value.F16Bits());
			case IR::Type::F32:
				return ConstantF32(state, std::bit_cast<uint32_t>(value.F32Value()));
			default: break;
		}
	}
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr) {
		Fail("direct SPIR-V emitter received a non-value argument");
	}
	if (dispatcher_spills != nullptr && state.current_block != nullptr &&
	    inst->Parent() != state.current_block) {
		if (const auto found = dispatcher_spills->find(inst); found != dispatcher_spills->end()) {
			if (const auto loaded = dispatcher_block_loads.find(inst);
			    loaded != dispatcher_block_loads.end() &&
			    loaded->second.first == state.current_label) {
				return loaded->second.second;
			}
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, TypeId(state, inst->GetType()), id,
			                          found->second);
			dispatcher_block_loads.insert_or_assign(inst, std::pair {state.current_label, id});
			return id;
		}
	}
	return Result(*inst);
}

uint32_t ValueEmitContext::Arg(const IR::Inst& inst, size_t index) {
	return Def(inst.Arg(index));
}

uint32_t ValueEmitContext::HalfArg(const IR::Inst& inst, size_t index, uint32_t lane_half) {
	return lane_half == half ? Arg(inst, index) : other_half->Arg(inst, index);
}

uint32_t ValueEmitContext::Ballot(IR::Value predicate) {
	if (state.wave64_workgroup) {
		const auto bank   = EmitAcquireWave64Bank(state);
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32Vector(state, 4), result,
		                          state.wave64_ballot_function, Def(predicate), bank);
		return result;
	}
	const auto ballot_type = TypeU32Vector(state, 4);
	const auto scope       = ConstantU32(state, spv::ScopeSubgroup);
	const auto low         = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, ballot_type, low, scope,
	                          other_half == nullptr || half == 0 ? Def(predicate)
	                                                             : other_half->Def(predicate));
	if (other_half == nullptr) {
		return low;
	}
	const auto high      = state.builder.AllocateId();
	const auto low_word  = state.builder.AllocateId();
	const auto high_word = state.builder.AllocateId();
	const auto ballot    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformBallot, ballot_type, high, scope,
	                          half == 1 ? Def(predicate) : other_half->Def(predicate));
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), low_word, low, 0);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), high_word, high, 0);
	state.builder.AddFunction(spv::OpCompositeConstruct, ballot_type, ballot, low_word, high_word,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	return ballot;
}

uint32_t ValueEmitContext::FirstLane(uint32_t ballot) {
	// An empty ballot (EXEC zero) gives lane 0, which V_READFIRSTLANE reads on hardware. FindILsb
	// returns -1 for zero, unlike BallotFindLSB, whose result is then undefined.
	const auto first = [&](uint32_t word) {
		const auto bits = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), bits, ballot, word);
		return std::pair {bits, EmitGlsl<GLSLstd450FindILsb, IR::Type::U32>(state, bits)};
	};
	const auto [low, low_first] = first(0);
	if (state.program.wave_size == 32u) {
		return EmitGlsl<GLSLstd450SMax, IR::Type::U32>(state, low_first, ConstantU32(state, 0));
	}
	const auto high_first = first(1).second;
	const auto high_lane  = EmitGlsl<GLSLstd450SMax, IR::Type::U32>(
	    state, EmitBinaryU32(state, spv::OpBitwiseOr, high_first, ConstantU32(state, 32)),
	    ConstantU32(state, 0));
	return Select(state, TypeU32(state),
	              Binary(state, spv::OpINotEqual, TypeBool(state), low, ConstantU32(state, 0)),
	              low_first, high_lane);
}

uint32_t ValueEmitContext::Shuffle(const IR::Inst& inst, size_t index, uint32_t lane) {
	if (state.wave64_workgroup) {
		const auto ir_type  = inst.Arg(index).GetType();
		const auto val      = Arg(inst, index);
		const auto call_u32 = [&](uint32_t u32_val) {
			const auto bank = EmitAcquireWave64Bank(state);
			const auto res  = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), res,
			                          state.wave64_shuffle_u32_function, u32_val, lane, bank);
			return res;
		};
		switch (ir_type) {
			case IR::Type::U8:
			case IR::Type::U16:
			case IR::Type::U32:
			case IR::Type::F16: return call_u32(val);
			case IR::Type::F32: {
				const auto bits = Unary(state, spv::OpBitcast, TypeU32(state), val);
				return Unary(state, spv::OpBitcast, TypeF32(state), call_u32(bits));
			}
			case IR::Type::U1: {
				const auto word = Select(state, TypeU32(state), val, ConstantU32(state, 1u),
				                         ConstantU32(state, 0u));
				return Binary(state, spv::OpINotEqual, TypeBool(state), call_u32(word),
				              ConstantU32(state, 0u));
			}
			case IR::Type::U64:
			case IR::Type::F64: {
				const auto bits = ir_type == IR::Type::F64
				                      ? Unary(state, spv::OpBitcast, TypeU64(state), val)
				                      : val;
				const auto lo = Unary(state, spv::OpUConvert, TypeU32(state), bits);
				const auto hi = Unary(
				    state, spv::OpUConvert, TypeU32(state),
				    Binary(state, spv::OpShiftRightLogical, TypeU64(state), bits,
				           ConstantU32(state, 32u)));
				const auto packed = PackU64(state, call_u32(lo), call_u32(hi));
				return ir_type == IR::Type::F64
				           ? Unary(state, spv::OpBitcast, TypeF64(state), packed)
				           : packed;
			}
			default: Fail(inst, "unsupported type for wave64 workgroup shuffle");
		}
	}
	const auto type  = TypeId(state, inst.Arg(index).GetType());
	const auto scope = ConstantU32(state, spv::ScopeSubgroup);
	const auto low   = state.builder.AllocateId();
	if (other_half == nullptr) {
		state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, low, scope, Arg(inst, index),
		                          lane);
		return low;
	}
	const auto physical_lane =
	    EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 31));
	const auto high          = state.builder.AllocateId();
	const auto in_high       = state.builder.AllocateId();
	const auto value         = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, low, scope,
	                          HalfArg(inst, index, 0), physical_lane);
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, type, high, scope,
	                          HalfArg(inst, index, 1), physical_lane);
	state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), in_high,
	                          EmitBinaryU32(state, spv::OpBitwiseAnd, lane, ConstantU32(state, 32)),
	                          ConstantU32(state, 0));
	state.builder.AddFunction(spv::OpSelect, type, value, in_high, high, low);
	return value;
}

uint32_t ValueEmitContext::Result(const IR::Inst& inst) {
	if (const auto id = inst.Definition(half); id != 0) {
		return id;
	}
	const auto id = state.builder.AllocateId();
	inst.SetDefinition(half, id);
	return id;
}

uint32_t ValueEmitContext::Define(const IR::Inst& inst, uint32_t value) {
	if (const auto id = inst.Definition(half); id != 0) {
		if (id != value) {
			state.builder.AddFunction(spv::OpCopyObject, TypeId(state, inst.GetType()),
			                          id, value);
		}
		return id;
	}
	inst.SetDefinition(half, value);
	return value;
}

uint32_t ValueEmitContext::ResourceIndex(IR::Value value, IR::ValueOpcode opcode) {
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != opcode) {
		Fail("typed resource handle has the wrong producer");
	}
	return inst->Flags<uint32_t>();
}

const IR::Inst* ValueEmitContext::ImageAddress(IR::Value value) {
	const auto* inst = value.ResolveInstruction();
	if (inst == nullptr || inst->GetOpcode() != IR::ValueOpcode::MakeImageAddress) {
		Fail("typed image address was not constructed by MakeImageAddress");
	}
	return inst;
}

const IR::MemoryInfo& ValueEmitContext::Memory(const IR::Inst& inst) const {
	return state.program.memory_info.at(inst.Flags<IR::MemoryFlags>().index);
}

const IR::ExportInfo& ValueEmitContext::Export(const IR::Inst& inst) const {
	return state.program.export_info.at(inst.Flags<IR::ExportFlags>().index);
}

[[noreturn]] void ValueEmitContext::Fail(const char* reason) const {
	EXIT("SPIR-V emission failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage), reason);
	std::abort();
}

[[noreturn]] void ValueEmitContext::Fail(const IR::Inst& inst, const char* reason) const {
	EXIT("SPIR-V emission failed: hash=0x%016" PRIx64 " stage=%u opcode=%s reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage),
	     IR::ValueOpcodeName(inst.GetOpcode()), reason);
	std::abort();
}

void EmitProgram(EmitterState& state) {
	const auto&      program = state.program;
	ValueEmitContext ctx(state);
	ValueEmitContext high(state);
	if (state.lane_count == 2) {
		ctx.other_half  = &high;
		high.other_half = &ctx;
		high.half       = 1;
	}
	std::optional<DispatcherFunctionState> dispatcher;
	if (state.program.stage == ShaderType::Pixel && state.program.info.pixel_valid_mask) {
		state.pixel_valid_mask_variable = state.builder.AllocateId();
		state.builder.AddName(state.pixel_valid_mask_variable, "pixel_valid_mask_active");
	}
	for (const auto* block: program.blocks) {
		// Re-emission may use a different host subgroup width and ID allocation order.
		for (const auto& inst: *block) {
			inst.ResetDefinitions();
		}
		block->SetDefinition(state.builder.AllocateId());
	}
	if (state.program.dispatcher_fallback) {
		auto& dispatch = dispatcher.emplace();
		// Allocate both halves in program order so the SPIR-V is identical across runs.
		const auto add_spill = [&](const IR::Inst* inst) {
			for (uint32_t half = 0; half < state.lane_count; half++) {
				dispatch.spills[half].emplace(inst, state.builder.AllocateId());
			}
		};
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				if (inst.GetOpcode() != IR::ValueOpcode::Phi) {
					continue;
				}
				if (SpillPointerType(ctx, inst.GetType()) == 0) {
					ctx.Fail(inst, "cannot be stored by the dispatcher");
					break;
				}
				add_spill(&inst);
			}
		}
		const auto mark_cross_block = [&](IR::Value value, const IR::Block* consumer) {
			value                  = value.Resolve();
			const auto* definition = value.TryInstruction();
			if (definition == nullptr || definition->Parent() == consumer ||
			    definition->Parent() == program.blocks.front()) {
				return;
			}
			if (SpillPointerType(ctx, definition->GetType()) == 0) {
				ctx.Fail(*definition, "cannot be stored by the dispatcher");
				return;
			}
			if (!dispatch.spills[0].contains(definition)) {
				add_spill(definition);
			}
		};
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				for (size_t index = 0; index < inst.NumArgs(); index++) {
					const auto* consumer =
					    inst.GetOpcode() == IR::ValueOpcode::Phi ? inst.PhiBlock(index) : block;
					mark_cross_block(inst.Arg(index), consumer);
				}
			}
		}
		dispatch.header_label       = state.builder.AllocateId();
		dispatch.select_label       = state.builder.AllocateId();
		dispatch.after_switch_label = state.builder.AllocateId();
		dispatch.continue_label     = state.builder.AllocateId();
		dispatch.merge_label        = state.builder.AllocateId();
		ctx.dispatcher_spills       = &dispatch.spills[0];
		high.dispatcher_spills      = &dispatch.spills[1];
	}
	DefineGetBdaPointer(state);
	DefineWave64WorkgroupHelpers(state);
	DefineIndirectBufferLoads(ctx);
	DefineIndirectBufferStores(ctx);
	DefineBvhIntersect(state);
	DefineTrinityFunctions(state);
	if (program.info.uses_swizzle) {
		ctx.scratch_u32_variable = state.builder.AllocateId();
		if (state.lane_count == 2) {
			high.scratch_u32_variable = state.builder.AllocateId();
		}
	}
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state),
	                          state.mesh_guest_func != 0 ? state.mesh_guest_func : state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.entry_label);
	if (state.program.info.function_lds) {
		state.builder.AddFunction(
		    spv::OpVariable,
		    TypeU32ArrayPointer(state, spv::StorageClassFunction, LdsDwordCount(state)),
		    state.lds_variable, spv::StorageClassFunction);
	}
	if (state.program.info.function_scratch) {
		for (uint32_t half = 0; half < state.lane_count; half++) {
			state.builder.AddFunction(
			    spv::OpVariable,
			    TypeU32ArrayPointer(state, spv::StorageClassFunction, state.program.scratch_dwords),
			    state.scratch_variable[half], spv::StorageClassFunction);
		}
	}
	if (state.pixel_valid_mask_variable != 0) {
		state.builder.AddFunction(spv::OpVariable,
		                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
		                          state.pixel_valid_mask_variable, spv::StorageClassFunction);
	}
	if (state.wave64_shared_variable != 0) {
		state.wave64_bank_variable = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpVariable,
		                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
		                          state.wave64_bank_variable, spv::StorageClassFunction);
		state.builder.AddName(state.wave64_bank_variable, "wave64_bank");
	}
	for (uint32_t half = 0; half < state.lane_count; half++) {
		auto& lane = half == 0 ? ctx : high;
		if (state.program.dispatcher_fallback) {
			for (const auto* block: program.blocks) {
				for (const auto& inst: *block) {
					if (const auto found = dispatcher->spills[half].find(&inst);
					    found != dispatcher->spills[half].end()) {
						state.builder.AddFunction(spv::OpVariable,
						                          SpillPointerType(lane, inst.GetType()),
						                          found->second, spv::StorageClassFunction);
					}
				}
			}
		}
		if (lane.scratch_u32_variable != 0) {
			state.builder.AddFunction(spv::OpVariable,
			                          TypePointer(state, spv::StorageClassFunction, TypeU32(state)),
			                          lane.scratch_u32_variable, spv::StorageClassFunction);
		}
	}
	if (state.gds_variable != 0) {
		state.gds_length = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpArrayLength, TypeU32(state), state.gds_length,
		                          state.gds_variable, 0);
	}
	if (state.pixel_valid_mask_variable != 0) {
		state.builder.AddFunction(spv::OpStore, state.pixel_valid_mask_variable,
		                          ConstantU32(state, 1));
	}
	if (state.wave64_bank_variable != 0) {
		state.builder.AddFunction(spv::OpStore, state.wave64_bank_variable, ConstantU32(state, 0u));
	}
	if (state.lds_storage_class == spv::StorageClassStorageBuffer && state.lds_variable != 0) {
		const auto group_x = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 0);
		const auto group_y = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 1);
		const auto group_z = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 2);
		const auto count_x = EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, 0);
		const auto count_y = EmitInputComponentU32(state, IR::StageInputKind::NumWorkgroups, 1);
		const auto row = EmitAddU32(state, group_y, EmitBinaryU32(state, spv::OpIMul, group_z, count_y));
		const auto index = EmitAddU32(state, group_x, EmitBinaryU32(state, spv::OpIMul, row, count_x));
		state.lds_base_dwords = EmitBinaryU32(state, spv::OpIMul, index,
		                                     ConstantU32(state, LdsDwordCount(state)));
	}
	EmitMemoryBindings(state);
	const auto lds_sync = BuildLdsSyncPlan(state);
	if (program.blocks.empty()) {
		EmitReturn(ctx);
	} else if (state.program.dispatcher_fallback) {
		EmitDispatcherFunction(ctx, *dispatcher, lds_sync);
	} else {
		EmitStructuredFunction(ctx, lds_sync);
	}
	state.builder.AddFunction(spv::OpFunctionEnd);
	state.current_block = nullptr;
	if (state.program.stage == ShaderType::Mesh) {
		EmitMeshEntryPoint(state);
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
