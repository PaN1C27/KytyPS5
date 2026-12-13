#include "graphics/shader/recompiler/Tessellation.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/frontend/translate/Translate.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ConstantPropagation.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/passes/SsaRewrite.h"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler {
namespace {

struct TessellationAddress {
	enum class Kind { Unknown, Affine, PackedControlPoint };
	Kind     kind        = Kind::Unknown;
	uint32_t coefficient = 0;
	uint32_t constant    = 0;

	bool operator==(const TessellationAddress&) const = default;
};

// Reflects the LS output stride, or the HS output stride and patch constant range.
void ReflectTessellationLayout(const Decoder::Program& program, bool local,
                               ShaderTessellationInputInfo& info) {
	// Registers tracks the VGPRs, then the SGPR codes through VCC_HI.
	constexpr uint32_t scalars = IR::NumScalarRegs + 2u;
	using namespace Decoder;
	using Address   = TessellationAddress;
	using Kind      = Address::Kind;
	using Registers = std::array<Address, IR::NumVectorRegs + scalars>;

	const auto control_points = local ? info.input_control_points : info.output_control_points;
	Registers  entry {}, registers;
	entry[local ? 3u : 1u] =
	    local ? Address {Kind::Affine, 1u, 0u} : Address {Kind::PackedControlPoint};
	const auto constant = [](uint32_t value) { return Address {Kind::Affine, 0u, value}; };
	// The packed HS ID holds the patch ordinal in bits 7:0 and the control point ID in bits
	// 12:8. Addresses vary with the control point ID at patch 0, as the frontend initializes v1,
	// or with the patch ordinal when one output control point makes each HS lane one patch.
	const bool single = !local && control_points == 1u;
	const auto patch  = single ? Address {Kind::Affine, 1u, 0u} : constant(0u);
	const auto point  = single ? constant(0u) : Address {Kind::Affine, 1u, 0u};
	const auto read   = [&](const Operand& operand) -> Address {
		if (operand.absolute || operand.negate || operand.sdwa_sext || operand.op_sel ||
		    operand.op_sel_hi || operand.negate_hi || operand.dpp)
			return {};
		Address value;
		if (operand.kind == OperandKind::IntegerInlineConstant ||
		    operand.kind == OperandKind::LiteralConstant) {
			value = constant(operand.value);
		} else if (operand.kind == OperandKind::Vgpr) {
			value = registers.at(operand.reg);
		} else if (uint32_t code = 0; CFG::ScalarOperandCode(operand, code) && code < scalars) {
			value = registers[IR::NumVectorRegs + code];
		}
		if (value.kind == Kind::PackedControlPoint && operand.sdwa_sel == 0u) return patch;
		return operand.sdwa_sel == 6u ? value : Address {};
	};
	const auto affine = [](uint64_t coefficient, uint64_t offset) {
		return coefficient <= UINT32_MAX && offset <= UINT32_MAX
		           ? Address {Kind::Affine, static_cast<uint32_t>(coefficient),
		                      static_cast<uint32_t>(offset)}
		           : Address {};
	};
	const auto add = [&](Address lhs, Address rhs) {
		return lhs.kind == Kind::Affine && rhs.kind == Kind::Affine
		           ? affine(uint64_t {lhs.coefficient} + rhs.coefficient,
		                    uint64_t {lhs.constant} + rhs.constant)
		           : Address {};
	};
	const auto multiply = [&](Address lhs, Address rhs) {
		if ((lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant == 0u) ||
		    (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant == 0u))
			return constant(0u);
		if (lhs.kind != Kind::Affine || rhs.kind != Kind::Affine) return Address {};
		if (rhs.coefficient != 0u) std::swap(lhs, rhs);
		return rhs.coefficient == 0u ? affine(uint64_t {lhs.coefficient} * rhs.constant,
		                                      uint64_t {lhs.constant} * rhs.constant)
		                             : Address {};
	};
	const auto low24 = [&](Address value) {
		if (value.kind != Kind::Affine) return Address {};
		if (value.coefficient == 0u) return constant(value.constant & 0xffffffu);
		const uint64_t maximum = single ? 0xffu : control_points - 1u;
		return value.coefficient * maximum + value.constant <= 0xffffffu ? value : Address {};
	};
	// A branch joins its target with the fallthrough path. Definitions that differ between
	// the paths are unknown there. Loop headers repeat the walk until back edges are stable.
	std::unordered_map<uint32_t, Registers> joins, loops;
	const auto merge = [](Registers& into, const Registers& from) {
		bool changed = false;
		for (uint32_t index = 0; index < into.size(); index++) {
			if (into[index] == from[index]) continue;
			changed |= into[index] != Address {};
			into[index] = {};
		}
		return changed;
	};

	uint32_t stride = 0, patch_begin = UINT32_MAX, patch_end = 0;
	for (bool repeat = true; repeat;) {
		repeat    = false;
		registers = entry;
		for (const auto& inst: program.instructions) {
			if (const auto join = joins.find(inst.pc); join != joins.end()) {
				merge(registers, join->second);
				joins.erase(join);
			}
			if (const auto loop = loops.find(inst.pc); loop != loops.end())
				merge(registers, loop->second);
			if (IsDirectBranch(inst.opcode)) {
				const bool back = inst.branch_target <= inst.pc;
				const auto [join, inserted] =
				    (back ? loops : joins).try_emplace(inst.branch_target, registers);
				const bool changed = !inserted && merge(join->second, registers);
				repeat |= back && (inserted || changed);
			}
			const bool local_store  = IsDsWriteOpcode(inst.opcode);
			const bool buffer_store = inst.opcode == Opcode::BUFFER_STORE_DWORD ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX2 ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX3 ||
			                          inst.opcode == Opcode::BUFFER_STORE_DWORDX4;
			const bool control_store = !local && buffer_store &&
			                           inst.src2.kind == OperandKind::Sgpr && inst.src2.reg == 2u;
			if ((local && local_store) || control_store) {
				const auto address = read(inst.src0);
				if (address.kind != Kind::Affine) {
					EXIT("%s tessellation address is not affine at pc 0x%08x\n",
					     local ? "LS" : "HS", inst.pc);
				}
				if (static_cast<int32_t>(address.coefficient) > 0) {
					EXIT_NOT_IMPLEMENTED((address.coefficient & 3u) != 0u ||
					                     (stride != 0u && stride != address.coefficient));
					stride = address.coefficient;
				} else if (control_store) {
					// Other HS outputs are patch constants; later patches sit lower in the ring.
					const auto begin = address.constant + inst.offset;
					patch_begin      = std::min(patch_begin, begin);
					patch_end        = std::max(patch_end, begin + 4u * inst.data_dwords);
				}
			}
			// SDWA takes no literal, so S_MOVK_I32 stages factors in SGPRs. Other writes clear
			// them; a lane mask may span two SGPRs, as in wave64.
			for (uint32_t code = 0; code < scalars; code++) {
				auto& scalar = registers[IR::NumVectorRegs + code];
				if (scalar != Address {} && CFG::MayWriteScalarRegister(inst, code, 64u))
					scalar = {};
			}
			if (uint32_t code = 0; inst.opcode == Opcode::S_MOVK_I32 &&
			                       CFG::ScalarOperandCode(inst.dst, code) && code < scalars)
				registers[IR::NumVectorRegs + code] = constant(inst.src0.value);
			// Store vdata is a source, despite occupying the decoder's dst field.
			if (local_store || buffer_store || inst.dst.kind != OperandKind::Vgpr) continue;
			const auto lhs   = read(inst.src0);
			const auto rhs   = read(inst.src1);
			const auto third = read(inst.src2);
			Address    value;
			switch (inst.opcode) {
				case Opcode::V_MOV_B32: value = lhs; break;
				case Opcode::V_BFE_U32:
					if (lhs.kind == Kind::PackedControlPoint && rhs.kind == Kind::Affine &&
					    rhs.coefficient == 0u && third.kind == Kind::Affine &&
					    third.coefficient == 0u) {
						if (rhs.constant == 8u && third.constant == 5u) value = point;
						if (rhs.constant == 0u && third.constant == 8u) value = patch;
					}
					break;
				case Opcode::V_AND_B32: {
					const auto mask = lhs.kind == Kind::PackedControlPoint ? rhs
					                : rhs.kind == Kind::PackedControlPoint ? lhs
					                                                       : Address {};
					if (mask == constant(0xffu)) value = patch;
					if (mask == constant(0x1f00u)) value = multiply(point, constant(256u));
					break;
				}
				case Opcode::V_ADD_NC_U32: value = add(lhs, rhs); break;
				case Opcode::V_MUL_LO_U32: value = multiply(lhs, rhs); break;
				case Opcode::V_MUL_U32_U24: value = multiply(low24(lhs), low24(rhs)); break;
				case Opcode::V_MAD_U32_U24:
					value = add(multiply(low24(lhs), low24(rhs)), third);
					break;
				case Opcode::V_LSHL_ADD_U32:
					if (rhs.kind == Kind::Affine && rhs.coefficient == 0u && rhs.constant < 32u)
						value = add(multiply(lhs, constant(1u << rhs.constant)), third);
					break;
				case Opcode::V_LSHLREV_B32:
					if (lhs.kind == Kind::Affine && lhs.coefficient == 0u && lhs.constant < 32u)
						value = multiply(rhs, constant(1u << lhs.constant));
					break;
				case Opcode::V_SUB_NC_U32:
					if (lhs.kind == Kind::Affine && rhs.kind == Kind::Affine &&
					    lhs.constant >= rhs.constant)
						value = {Kind::Affine, lhs.coefficient - rhs.coefficient,
						         lhs.constant - rhs.constant};
					break;
				default: break;
			}
			if (inst.dst.sdwa_sel != 6u || inst.dst.op_sel || inst.dst.omod || inst.dst.clamp ||
			    inst.dst.dpp)
				value = {};
			for (uint32_t index = 0;
			     index < std::max(inst.data_dwords, 1u) && inst.dst.reg + index < IR::NumVectorRegs;
			     index++) {
				registers[inst.dst.reg + index] = {};
			}
			registers.at(inst.dst.reg) = value;
		}
	}
	EXIT_NOT_IMPLEMENTED(!joins.empty() || stride == 0u);
	(local ? info.ls_stride : info.hs_stride) = stride;
	if (patch_end != 0u) {
		EXIT_NOT_IMPLEMENTED(patch_begin < stride * control_points);
		info.patch_base = patch_begin;
		info.patch_size = patch_end - patch_begin;
	}
}

const IR::Inst* TessellationBufferBase(const IR::Inst& inst) {
	if (IR::BufferAccessOf(inst.GetOpcode()) == IR::BufferAccess::None || inst.NumArgs() <= 3u)
		return nullptr;
	const auto* base = inst.Arg(3).Resolve().TryInstruction();
	return base != nullptr && base->GetOpcode() == IR::ValueOpcode::TessellationBase ? base
	                                                                                 : nullptr;
}

// Whether an access predicate, possibly a conjunction of EXEC masks, implies a condition.
bool Implies(IR::Value predicate, IR::Value condition) {
	predicate = predicate.Resolve();
	if (predicate == condition.Resolve()) return true;
	const auto* inst = predicate.TryInstruction();
	return inst != nullptr && inst->GetOpcode() == IR::ValueOpcode::LogicalAnd &&
	       (Implies(inst->Arg(0), condition) || Implies(inst->Arg(1), condition));
}

IR::Value ActiveAddress(IR::Block& block, IR::Block::iterator before, IR::Value value,
                        IR::Value predicate, std::unordered_map<IR::Inst*, IR::Value>& resolved) {
	using namespace IR;
	value        = value.Resolve();
	auto* source = value.TryInstruction();
	if (source == nullptr) return value;
	if (const auto found = resolved.find(source); found != resolved.end()) return found->second;
	if (source->GetOpcode() == ValueOpcode::SelectU32) {
		return Implies(predicate, source->Arg(0))
		           ? ActiveAddress(block, before, source->Arg(1), predicate, resolved)
		           : value;
	}
	// Pure address arithmetic that stays behind EXEC selects; mul24 lowers to IMul32 of BFEs.
	const auto opcode = source->GetOpcode();
	if (opcode != ValueOpcode::IAdd32 && opcode != ValueOpcode::ISub32 &&
	    opcode != ValueOpcode::IMul32 && opcode != ValueOpcode::BitFieldUExtract)
		return value;
	std::array<Value, 3> args;
	bool                 changed = false;
	for (size_t index = 0; index < source->NumArgs(); index++) {
		args[index] = ActiveAddress(block, before, source->Arg(index), predicate, resolved);
		changed |= args[index] != source->Arg(index).Resolve();
	}
	if (changed) {
		const auto flags = source->Flags<uint64_t>();
		const auto copy =
		    source->NumArgs() == 2u
		        ? block.PrependNewInst(before, opcode, {args[0], args[1]}, flags)
		        : block.PrependNewInst(before, opcode, {args[0], args[1], args[2]}, flags);
		value = Value(&*copy);
	}
	resolved.emplace(source, value);
	return value;
}

// Folds HS-handoff-probe tautologies under 0 <= LaneId < 32 (fixed probe output_cp == 32).
bool FoldHsProbeLaneIdBounds(IR::Program& program) {
	using namespace IR;
	const auto is_u32_imm = [](Value v, uint32_t& out) {
		v = v.Resolve();
		if (!v.IsImmediate() || v.GetType() != Type::U32) return false;
		out = v.U32();
		return true;
	};
	const auto is_lane_id = [](Value v) {
		const auto* inst = v.Resolve().TryInstruction();
		return inst != nullptr && inst->GetOpcode() == ValueOpcode::LaneId;
	};
	const auto is_lane_or_masked = [&](Value v, Value& lane_val) {
		v = v.Resolve();
		if (is_lane_id(v)) {
			lane_val = v;
			return true;
		}
		const auto* inst = v.TryInstruction();
		if (inst != nullptr && inst->GetOpcode() == ValueOpcode::BitwiseAnd32) {
			uint32_t mask = 0;
			if (is_lane_id(inst->Arg(0)) && is_u32_imm(inst->Arg(1), mask) && mask == 31u) {
				lane_val = inst->Arg(0).Resolve();
				return true;
			}
			if (is_lane_id(inst->Arg(1)) && is_u32_imm(inst->Arg(0), mask) && mask == 31u) {
				lane_val = inst->Arg(1).Resolve();
				return true;
			}
		}
		return false;
	};

	bool changed = false;
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			uint32_t   k  = 0;
			switch (op) {
				case ValueOpcode::BitwiseAnd32: {
					Value lane_val;
					if (is_lane_or_masked(Value(&inst), lane_val) && lane_val != Value(&inst)) {
						inst.ReplaceUsesWith(lane_val);
						changed = true;
					}
					break;
				}
				case ValueOpcode::UGreaterThanEqual32: {
					if (is_lane_id(inst.Arg(0)) && is_u32_imm(inst.Arg(1), k) && k >= 32u) {
						inst.ReplaceUsesWith(Value(false));
						changed = true;
					} else if (is_u32_imm(inst.Arg(0), k) && is_lane_id(inst.Arg(1)) && k >= 31u) {
						inst.ReplaceUsesWith(Value(true));
						changed = true;
					}
					break;
				}
				case ValueOpcode::ULessThan32: {
					if (is_lane_id(inst.Arg(0)) && is_u32_imm(inst.Arg(1), k) && k >= 32u) {
						inst.ReplaceUsesWith(Value(true));
						changed = true;
					} else if (is_u32_imm(inst.Arg(0), k) && is_lane_id(inst.Arg(1)) && k >= 31u) {
						inst.ReplaceUsesWith(Value(false));
						changed = true;
					}
					break;
				}
				case ValueOpcode::UGreaterThan32: {
					if (is_u32_imm(inst.Arg(0), k) && is_lane_id(inst.Arg(1)) && k >= 32u) {
						inst.ReplaceUsesWith(Value(true));
						changed = true;
					} else if (is_lane_id(inst.Arg(0)) && is_u32_imm(inst.Arg(1), k) && k >= 31u) {
						inst.ReplaceUsesWith(Value(false));
						changed = true;
					}
					break;
				}
				case ValueOpcode::ULessThanEqual32: {
					if (is_lane_id(inst.Arg(0)) && is_u32_imm(inst.Arg(1), k) && k >= 31u) {
						inst.ReplaceUsesWith(Value(true));
						changed = true;
					} else if (is_u32_imm(inst.Arg(0), k) && is_lane_id(inst.Arg(1)) && k >= 32u) {
						inst.ReplaceUsesWith(Value(false));
						changed = true;
					}
					break;
				}
				case ValueOpcode::SLessThan32: {
					if (is_lane_id(inst.Arg(0)) && is_u32_imm(inst.Arg(1), k) && k >= 32u &&
					    k <= 0x7fffffffu) {
						inst.ReplaceUsesWith(Value(true));
						changed = true;
					}
					break;
				}
				case ValueOpcode::SGreaterThan32: {
					if (is_u32_imm(inst.Arg(0), k) && is_lane_id(inst.Arg(1)) && k >= 32u &&
					    k <= 0x7fffffffu) {
						inst.ReplaceUsesWith(Value(true));
						changed = true;
					}
					break;
				}
				case ValueOpcode::BitCount32: {
					const auto* bfi = inst.Arg(0).Resolve().TryInstruction();
					if (bfi != nullptr && bfi->GetOpcode() == ValueOpcode::BitFieldInsert) {
						uint32_t base = 0, insert = 0, offset = 0;
						Value    lane_val;
						if (is_u32_imm(bfi->Arg(0), base) && base == 0u &&
						    is_u32_imm(bfi->Arg(1), insert) && insert == 0xffffffffu &&
						    is_u32_imm(bfi->Arg(2), offset) && offset == 0u &&
						    is_lane_or_masked(bfi->Arg(3), lane_val)) {
							inst.ReplaceUsesWith(lane_val);
							changed = true;
						}
					}
					break;
				}
				default: break;
			}
		}
	}
	return changed;
}

} // namespace

void AnalyzeTessellationPrograms(std::span<const uint32_t> local, std::span<const uint32_t> control,
                                 ShaderTessellationInputInfo& info) {
	const auto local_program   = Decoder::DecodeLocalProgram(local);
	const auto control_program = Decoder::DecodeControlProgram(control);
	ReflectTessellationLayout(local_program, true, info);
	ReflectTessellationLayout(control_program, false, info);
	LOGF("Tessellation interface: input_cp=%u output_cp=%u ls_stride=%u hs_stride=%u "
	     "patch_base=0x%x patch_size=%u\n",
	     info.input_control_points, info.output_control_points, info.ls_stride, info.hs_stride,
	     info.patch_base, info.patch_size);
}

void AnalyzeMergedHsHandoff(std::span<const uint32_t> code, const CompileOptions& options,
                            std::vector<uint8_t>& vgprs, std::vector<uint8_t>& sgprs) {
	vgprs.clear();
	sgprs.clear();

	Decoder::Program local;
	Decoder::Program control;
	uint32_t         ls_body_pc = 0;
	if (!Decoder::TryDecodeMergedHsPrograms(code, local, control, ls_body_pc)) {
		return;
	}
	if (local.has_swap_pc || control.has_swap_pc) {
		return;
	}

	ShaderVertexInputInfo probe_vertex {};
	probe_vertex.float_mode =
	    options.input_info.vertex != nullptr ? options.input_info.vertex->float_mode : 0xc0u;
	probe_vertex.wave_size                   = options.wave_size;
	probe_vertex.tess.input_control_points   = 32u;
	probe_vertex.tess.output_control_points  = 32u;
	const uint32_t user_data_end =
	    options.user_data_base + static_cast<uint32_t>(options.user_data.size());
	const uint32_t probe_user_data_base  = 8u;
	const uint32_t probe_user_data_count = user_data_end > 8u ? user_data_end - 8u : 0u;

	// Determine the exact registers written in the LS body (plus LS hardware inputs v2, v5).
	const auto                 local_cfg = CFG::BuildGraph(local);
	ShaderStageInputInfo       probe_input {};
	probe_input.vertex = &probe_vertex;
	probe_vertex.logical_stage = ShaderType::Local;
	Frontend::TranslateOptions local_opts {
	    .stage           = ShaderType::Local,
	    .wave_size       = options.wave_size,
	    .shader_hash     = options.shader_hash,
	    .user_data_base  = probe_user_data_base,
	    .user_data_count = probe_user_data_count,
	    .input_info      = probe_input,
	};
	auto                                  local_ir = Frontend::TranslateProgram(local, local_cfg, local_opts);
	std::array<bool, IR::NumVectorRegs>   ls_written_vgpr {};
	std::array<bool, IR::NumScalarRegs>   ls_written_sgpr {};
	ls_written_vgpr[2] = true; // VertexIndex
	ls_written_vgpr[5] = true; // InstanceIndex
	for (size_t bi = 1u; bi < local_ir.blocks.size(); ++bi) {
		if (local_ir.blocks[bi]->start_pc < ls_body_pc) {
			continue;
		}
		for (const auto& inst: *local_ir.blocks[bi]) {
			if (inst.GetOpcode() == IR::ValueOpcode::SetVectorRegister) {
				const uint32_t reg = IR::RegIndex(inst.Arg(0).VectorRegister());
				if (reg < IR::NumVectorRegs) ls_written_vgpr[reg] = true;
			} else if (inst.GetOpcode() == IR::ValueOpcode::SetScalarRegister) {
				const uint32_t reg = IR::RegIndex(inst.Arg(0).ScalarRegister());
				if (reg < IR::NumScalarRegs) ls_written_sgpr[reg] = true;
			}
		}
	}
	// Never hand off HS hardware/system registers.
	ls_written_vgpr[0] = false;
	ls_written_vgpr[1] = false;
	ls_written_sgpr[2] = false;
	ls_written_sgpr[3] = false;
	ls_written_sgpr[4] = false;

	for (uint32_t r = 0; r < IR::NumVectorRegs; ++r) {
		if (ls_written_vgpr[r]) control.merged_handoff_vgprs.push_back(static_cast<uint8_t>(r));
	}
	for (uint32_t r = 0; r < IR::NumScalarRegs; ++r) {
		if (ls_written_sgpr[r]) control.merged_handoff_sgprs.push_back(static_cast<uint8_t>(r));
	}
	if (control.merged_handoff_vgprs.empty() && control.merged_handoff_sgprs.empty()) {
		return;
	}

	// Probe HS liveness using exact SSA + LaneId<32 tautology folding + lane-mask simplification.
	auto       native_hs_cfg = CFG::BuildGraph(control);
	CFG::Graph structured_hs_cfg;
	const auto* selected_hs_cfg = &native_hs_cfg;
	if (!native_hs_cfg.irreducible) {
		structured_hs_cfg = CFG::Structurize(native_hs_cfg);
		if (!structured_hs_cfg.unsupported) {
			selected_hs_cfg = &structured_hs_cfg;
		}
	}
	probe_vertex.logical_stage = ShaderType::TessellationControl;
	Frontend::TranslateOptions hs_opts {
	    .stage           = ShaderType::TessellationControl,
	    .wave_size       = options.wave_size,
	    .shader_hash     = options.shader_hash,
	    .user_data_base  = probe_user_data_base,
	    .user_data_count = probe_user_data_count,
	    .input_info      = probe_input,
	};
	auto hs_ir = Frontend::TranslateProgram(control, *selected_hs_cfg, hs_opts);
	IR::RewriteToSsa(hs_ir.blocks);
	const auto simplify_probe = [&hs_ir] {
		IR::ConstantPropagationPass(hs_ir.blocks, hs_ir.wave_size, true);
		IR::RemoveIdentities(hs_ir);
		IR::EliminateDeadCode(hs_ir.blocks);
	};
	simplify_probe();
	for (uint32_t round = 0; round < 4u && FoldHsProbeLaneIdBounds(hs_ir); ++round) {
		simplify_probe();
	}
	for (uint32_t round = 0; round < 2u && IR::SimplifyLaneMasks(hs_ir); ++round) {
		simplify_probe();
	}

	std::array<bool, IR::NumVectorRegs> live_vgpr {};
	std::array<bool, IR::NumScalarRegs> live_sgpr {};
	const auto                          vgpr_count =
	    static_cast<uint32_t>(control.merged_handoff_vgprs.size());
	for (const auto* block: hs_ir.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() != IR::ValueOpcode::GetTessellationAttribute) continue;
			const auto kind = static_cast<IR::TessellationAttribute>(inst.Arg(0).U32());
			const auto slot = inst.Arg(1).U32() / 4u;
			if (kind == IR::TessellationAttribute::ControlHandoffInput) {
				live_vgpr.at(control.merged_handoff_vgprs.at(slot)) = true;
			} else if (kind == IR::TessellationAttribute::ControlHandoffScalarInput) {
				live_sgpr.at(control.merged_handoff_sgprs.at(slot - vgpr_count)) = true;
			}
		}
	}
	for (uint32_t r = 0; r < IR::NumVectorRegs; ++r) {
		if (live_vgpr[r]) vgprs.push_back(static_cast<uint8_t>(r));
	}
	for (uint32_t r = 0; r < IR::NumScalarRegs; ++r) {
		if (live_sgpr[r]) sgprs.push_back(static_cast<uint8_t>(r));
	}
	if (!vgprs.empty() || !sgprs.empty()) {
		LOGF("Merged HS handoff: hash=0x%016" PRIx64 " vgprs=%zu sgprs=%zu\n", options.shader_hash,
		     vgprs.size(), sgprs.size());
	}
}

void LowerTessellationMemory(IR::Program& program, const CompileOptions& options) {
	using namespace IR;
	if (options.stage != ShaderType::Local && options.stage != ShaderType::TessellationControl &&
	    options.stage != ShaderType::TessellationEvaluation) {
		return;
	}
	const auto& tess = options.input_info.vertex->tess;
	// Ring addresses can reuse data VGPRs. Their inactive values are irrelevant to
	// a store guarded by the same EXEC predicate, but must remain intact elsewhere.
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			if (TessellationBufferBase(*it) == nullptr) continue;
			std::unordered_map<Inst*, Value> resolved;
			it->SetArg(
			    2, ActiveAddress(*block, it, it->Arg(2), it->Arg(it->NumArgs() - 1u), resolved));
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	uint32_t reads = 0, writes = 0, factors = 0, patches = 0;
	for (auto* block: program.blocks) {
		for (auto it = block->begin(); it != block->end(); ++it) {
			auto&      inst   = *it;
			const auto shared = SharedAccessOf(inst.GetOpcode());
			const auto buffer = BufferAccessOf(inst.GetOpcode());
			if (shared == SharedAccess::None && buffer == BufferAccess::None) {
				continue;
			}
			const auto&           memory = program.memory_info.at(inst.Flags<MemoryFlags>().index);
			bool                  write  = false;
			uint32_t              components = 0;
			TessellationAttribute kind;
			Value                 address, predicate;
			if (shared != SharedAccess::None && memory.kind == ResourceKind::Lds) {
				write = shared == SharedAccess::Write;
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u ||
				                     (options.stage == ShaderType::Local
				                          ? !write
				                          : options.stage != ShaderType::TessellationControl ||
				                                shared != SharedAccess::Read));
				kind       = write ? TessellationAttribute::LocalOutput
				                   : TessellationAttribute::ControlInput;
				components = SharedComponentCount(inst.GetOpcode());
				address    = inst.Arg(0);
				predicate  = inst.Arg(inst.NumArgs() - 1u);
			} else if (buffer != BufferAccess::None && memory.kind == ResourceKind::Buffer) {
				const auto* base = TessellationBufferBase(inst);
				if (base == nullptr) {
					continue;
				}
				EXIT_NOT_IMPLEMENTED(memory.data_bits != 32u || memory.formatted || memory.idxen ||
				                     !memory.offen || buffer == BufferAccess::Atomic);
				write      = buffer == BufferAccess::Write;
				components = BufferComponentCount(inst.GetOpcode());
				address    = inst.Arg(2).Resolve();
				predicate  = inst.Arg(inst.NumArgs() - 1u);
				if (base->Arg(0).U32() == 1u) {
					EXIT_NOT_IMPLEMENTED(!write ||
					                     options.stage != ShaderType::TessellationControl);
					kind = TessellationAttribute::Factor;
					factors += components;
				} else {
					// After its barrier, the HS may read back outputs of other control points.
					const bool output = options.stage == ShaderType::TessellationControl;
					EXIT_NOT_IMPLEMENTED(
					    !output && (write || options.stage != ShaderType::TessellationEvaluation));
					kind = output ? TessellationAttribute::ControlOutput
					              : TessellationAttribute::EvaluationInput;
					if (address.IsImmediate() &&
					    address.U32() >= tess.hs_stride * tess.output_control_points) {
						const auto begin = address.U32() + memory.offset;
						EXIT_NOT_IMPLEMENTED(begin < tess.patch_base ||
						                     begin + 4u * components >
						                         tess.patch_base + tess.patch_size);
						kind = output ? TessellationAttribute::PatchOutput
						              : TessellationAttribute::PatchInput;
						// HS read-backs must not hide misplaced patch stores from the check below.
						if (write || !output) patches += components;
					}
				}
			} else {
				continue;
			}
			const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
				return Value(&*block->PrependNewInst(it, opcode, args));
			};
			std::array<Value, 4> values;
			for (uint32_t component = 0; component < components; component++) {
				const auto offset = memory.offset + 4u * component;
				const auto byte_address =
				    offset == 0u ? address : emit(ValueOpcode::IAdd32, {address, Value(offset)});
				if (write) {
					Value data = shared != SharedAccess::None ? inst.Arg(component + 1u)
					             : components == 1u
					                 ? inst.Arg(4)
					                 : emit(components == 2u   ? ValueOpcode::CompositeExtractU32x2
					                        : components == 3u ? ValueOpcode::CompositeExtractU32x3
					                                           : ValueOpcode::CompositeExtractU32x4,
					                        {inst.Arg(4), Value(component)});
					emit(ValueOpcode::SetTessellationAttribute,
					     {Value(static_cast<uint32_t>(kind)), byte_address, data, predicate});
					writes++;
				} else {
					values[component] =
					    emit(ValueOpcode::GetTessellationAttribute,
					         {Value(static_cast<uint32_t>(kind)), byte_address, predicate});
					reads++;
				}
			}
			if (!write) {
				Value replacement = values[0];
				if (components == 2u)
					replacement =
					    emit(ValueOpcode::CompositeConstructU32x2, {values[0], values[1]});
				if (components == 3u)
					replacement = emit(ValueOpcode::CompositeConstructU32x3,
					                   {values[0], values[1], values[2]});
				if (components == 4u)
					replacement = emit(ValueOpcode::CompositeConstructU32x4,
					                   {values[0], values[1], values[2], values[3]});
				inst.ReplaceUsesWith(replacement);
			}
			inst.Invalidate();
		}
	}
	ConstantPropagationPass(program.blocks, program.wave_size);
	RemoveIdentities(program);
	EliminateDeadCode(program.blocks);
	// Patch constant stores whose EXEC selects were not stripped would land in control points.
	EXIT_NOT_IMPLEMENTED(options.stage == ShaderType::TessellationControl &&
	                     tess.patch_size != 0u && patches == 0u);
	LOGF("%s tessellation lowering: reads=%u writes=%u factors=%u patches=%u\n",
	     options.stage == ShaderType::Local                 ? "LS"
	     : options.stage == ShaderType::TessellationControl ? "HS"
	                                                       : "TES",
	     reads, writes, factors, patches);
}

} // namespace Libs::Graphics::ShaderRecompiler
