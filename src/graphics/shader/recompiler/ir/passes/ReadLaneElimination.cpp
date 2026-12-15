#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"

#include <algorithm>
#include <array>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct ChainResult {
	Value value;
	Inst* write = nullptr;
};

ChainResult SearchChain(Value value, uint32_t lane, uint32_t wave_size) {
	for (;;) {
		value      = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::WriteLane) {
			return {value};
		}
		const auto selector = inst->Arg(2).Resolve();
		if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
			return {value};
		}
		if (selector.U32() % wave_size == lane) {
			return {value, inst};
		}
		value = inst->Arg(0);
	}
}

bool IsPossibleToEliminate(Value source, uint32_t lane, uint32_t wave_size) {
	std::queue<Value>         queue;
	std::unordered_set<Inst*> visited;
	queue.push(source);

	while (!queue.empty()) {
		const auto chain = SearchChain(queue.front(), lane, wave_size);
		queue.pop();
		if (chain.write != nullptr) {
			continue;
		}
		auto* inst = chain.value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->NumArgs() == 0) {
			return false;
		}
		if (!visited.insert(inst).second) {
			continue;
		}
		for (size_t index = inst->NumArgs(); index-- > 0;) {
			queue.push(inst->Arg(index));
		}
	}
	return true;
}

using PhiMap = std::unordered_map<Inst*, Inst*>;

Value GetRealValue(PhiMap& phi_map, Value source, uint32_t lane, uint32_t wave_size) {
	const auto chain = SearchChain(source, lane, wave_size);
	if (chain.write != nullptr) {
		return chain.write->Arg(1);
	}

	auto* inst = chain.value.ResolveInstruction();
	EXIT_IF(inst->GetOpcode() != ValueOpcode::Phi);
	const auto [entry, is_new] = phi_map.try_emplace(inst);
	if (!is_new) {
		return Value(entry->second);
	}

	auto* block           = inst->Parent();
	auto  insertion_point = std::find_if(block->begin(), block->end(),
	                                     [&](const Inst& candidate) { return &candidate == inst; });
	EXIT_IF(insertion_point == block->end());
	auto& phi = *block->PrependNewInst(insertion_point, ValueOpcode::Phi);
	phi.SetFlags(Type::U32);
	entry->second = &phi;

	std::vector<Value> arguments;
	arguments.reserve(inst->NumArgs());
	for (size_t index = 0; index < inst->NumArgs(); index++) {
		arguments.push_back(GetRealValue(phi_map, inst->Arg(index), lane, wave_size));
	}
	const auto first = arguments.front().Resolve();
	if (std::ranges::all_of(arguments,
	                        [&](Value argument) { return argument.Resolve() == first; })) {
		phi.ReplaceUsesWith(first);
	} else {
		for (size_t index = 0; index < arguments.size(); index++) {
			phi.AddPhiOperand(inst->PhiBlock(index), arguments[index]);
		}
	}
	return Value(&phi);
}

// Associative, commutative operations with a native SPIR-V subgroup reduction/scan.
struct WaveOpSpec {
	ValueOpcode op;
	bool        is_float;
	bool        idempotent;
	bool        ident_is_zero;
};

std::optional<WaveOpSpec> ClassifyWaveOp(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::IAdd32: return WaveOpSpec {op, false, false, true};
		case ValueOpcode::BitwiseXor32: return WaveOpSpec {op, false, false, true};
		case ValueOpcode::UMax32: return WaveOpSpec {op, false, true, true};
		case ValueOpcode::BitwiseOr32: return WaveOpSpec {op, false, true, true};
		case ValueOpcode::UMin32: return WaveOpSpec {op, false, true, false};
		case ValueOpcode::SMin32: return WaveOpSpec {op, false, true, false};
		case ValueOpcode::SMax32: return WaveOpSpec {op, false, true, false};
		case ValueOpcode::BitwiseAnd32: return WaveOpSpec {op, false, true, false};
		case ValueOpcode::FPAdd32: return WaveOpSpec {op, true, false, true};
		case ValueOpcode::FPMin32: return WaveOpSpec {op, true, true, false};
		case ValueOpcode::FPMax32: return WaveOpSpec {op, true, true, false};
		default: return std::nullopt;
	}
}

bool FullExec(Value predicate) {
	predicate = predicate.Resolve();
	return predicate.IsImmediate() && predicate.GetType() == Type::U1 && predicate.U1();
}

struct DppSource {
	uint32_t lane  = 0;
	bool     valid = false;
};

DppSource EvalDppSourceLane(uint32_t lane, const DppMoveFlags& flags) {
	const uint32_t ctrl = flags.control;
	if (flags.dpp8) {
		const uint32_t group = lane & 7u;
		const uint32_t sel   = (ctrl >> (group * 3u)) & 7u;
		return {(lane & ~7u) | sel, true};
	}
	if (ctrl <= 0xffu) {
		const uint32_t group = lane & 3u;
		const uint32_t sel   = (ctrl >> (group * 2u)) & 3u;
		return {(lane & ~3u) | sel, true};
	}
	if (ctrl >= 0x101u && ctrl <= 0x10fu) {
		const uint32_t amt = ctrl & 0xfu;
		const uint32_t r   = lane & 15u;
		if (r < 16u - amt) return {(lane & ~15u) | (r + amt), true};
		return {lane, false};
	}
	if (ctrl >= 0x111u && ctrl <= 0x11fu) {
		const uint32_t amt = ctrl & 0xfu;
		const uint32_t r   = lane & 15u;
		if (r >= amt) return {(lane & ~15u) | (r - amt), true};
		return {lane, false};
	}
	if (ctrl >= 0x121u && ctrl <= 0x12fu) {
		const uint32_t amt = ctrl & 0xfu;
		const uint32_t r   = (lane - amt) & 15u;
		return {(lane & ~15u) | r, true};
	}
	if (ctrl == 0x140u) {
		return {lane ^ 15u, true};
	}
	if (ctrl == 0x141u) {
		return {lane ^ 7u, true};
	}
	if (ctrl >= 0x150u && ctrl <= 0x15fu) {
		return {(lane & ~15u) | (ctrl & 0xfu), true};
	}
	if (ctrl >= 0x160u && ctrl <= 0x16fu) {
		return {lane ^ (ctrl & 0xfu), true};
	}
	return {lane, false};
}

bool EvalDppWrite(uint32_t lane, const DppMoveFlags& flags) {
	if (((flags.bank_mask >> ((lane >> 2u) & 3u)) & 1u) == 0u) return false;
	if (((flags.row_mask >> ((lane >> 4u) & 3u)) & 1u) == 0u) return false;
	const bool row_shift = flags.control > 0x100u && flags.control < 0x120u &&
	                       flags.control != 0x110u;
	if (flags.bound_control || (flags.fetch_inactive && !row_shift)) return true;
	if (row_shift && !EvalDppSourceLane(lane, flags).valid) return false;
	return true;
}

uint32_t EvalSwizzleTargetLane(uint32_t lane, uint32_t ctrl) {
	if ((ctrl & 0xc000u) == 0xc000u) {
		const uint32_t mask         = ctrl & 0x1fu;
		const uint32_t rotate       = (ctrl >> 5u) & 0x1fu;
		const uint32_t rotate_delta = (ctrl & 0x400u) != 0u ? ((32u - rotate) & 0x1fu) : rotate;
		const uint32_t l            = lane & 31u;
		const uint32_t rotated      = (l + rotate_delta) & 31u;
		const uint32_t combined     = (l & mask) | (rotated & (~mask & 31u));
		return (lane & ~31u) | combined;
	}
	if ((ctrl & 0x8000u) != 0u) {
		const uint32_t perm = (ctrl >> ((lane & 3u) * 2u)) & 3u;
		return (lane & ~3u) | perm;
	}
	const uint32_t l     = lane & 31u;
	const uint32_t xored = ((l & (ctrl & 0x1fu)) | ((ctrl >> 5u) & 0x1fu)) ^ ((ctrl >> 10u) & 0x1fu);
	return (lane & ~31u) | xored;
}

uint32_t EvalPermlane16TargetLane(uint32_t lane, uint32_t sel0, uint32_t sel1, bool x16) {
	const uint32_t row   = (lane & ~15u) ^ (x16 ? 16u : 0u);
	const uint32_t l     = lane & 15u;
	const uint32_t word  = l >= 8u ? sel1 : sel0;
	const uint32_t index = (word >> ((l & 7u) * 4u)) & 15u;
	return row | index;
}

struct LaneSym {
	uint64_t mask    = 0u;
	bool     is_zero = false;
	bool     valid   = false;
};

struct WaveSym {
	std::array<LaneSym, 64> lanes {};
	bool                    valid = false;
};

enum class WaveMatchKind : uint8_t { None, Reduce, InclusiveScan, ExclusiveScan };

struct WaveMatchResult {
	WaveMatchKind kind = WaveMatchKind::None;
	WaveOpSpec    spec {};
	Value         seed;
};

class SymbolicWaveSimulator {
public:
	SymbolicWaveSimulator(const Block* block, uint32_t wave_size)
	    : block(block), wave_size(wave_size) {}

	WaveMatchResult TryMatch(const Inst& root) const {
		// Collect the candidate op(s) present in the root's local wave-op DAG.
		std::array<ValueOpcode, 4> ops {};
		uint32_t                   op_count = 0u;
		bool                       has_wave = false;
		if (!DiscoverOps(root, ops, op_count, has_wave) || !has_wave || op_count == 0u) {
			return {};
		}
		for (uint32_t i = 0; i < op_count; ++i) {
			const auto spec = ClassifyWaveOp(ops[i]);
			if (!spec.has_value()) continue;
			if (auto res = TryMatchWithOp(root, *spec); res.kind != WaveMatchKind::None) {
				return res;
			}
		}
		return {};
	}

private:
	bool SameBlock(const Inst* inst) const { return inst != nullptr && inst->Parent() == block; }

	bool IsWaveRoutingOp(ValueOpcode op) const {
		return op == ValueOpcode::DppMoveU32 || op == ValueOpcode::DppUpdateU32 ||
		       op == ValueOpcode::Permlane16U32 || op == ValueOpcode::SwizzleU32 ||
		       op == ValueOpcode::ReadLane;
	}

	bool DiscoverOps(const Inst& root, std::array<ValueOpcode, 4>& ops, uint32_t& op_count,
	                 bool& has_wave) const {
		std::vector<const Inst*>        work {&root};
		std::unordered_set<const Inst*> visited;
		while (!work.empty() && visited.size() < 64u) {
			const Inst* cur = work.back();
			work.pop_back();
			if (!SameBlock(cur) || !visited.insert(cur).second) continue;
			const auto op = cur->GetOpcode();
			if (IsWaveRoutingOp(op)) {
				has_wave = true;
			}
			if (ClassifyWaveOp(op).has_value()) {
				bool present = false;
				for (uint32_t i = 0; i < op_count; ++i) {
					if (ops[i] == op) present = true;
				}
				if (!present && op_count < ops.size()) {
					ops[op_count++] = op;
				}
			}
			const auto push = [&](Value v) {
				if (const auto* d = v.Resolve().TryInstruction(); SameBlock(d)) {
					work.push_back(d);
				}
			};
			if (op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::BitCastF32U32 ||
			    op == ValueOpcode::Identity) {
				push(cur->Arg(0));
			} else if (op == ValueOpcode::DppMoveU32 || op == ValueOpcode::SwizzleU32 ||
			           op == ValueOpcode::ReadLane) {
				push(cur->Arg(0));
			} else if (op == ValueOpcode::DppUpdateU32) {
				push(cur->Arg(0));
				push(cur->Arg(1));
			} else if (op == ValueOpcode::Permlane16U32) {
				push(cur->Arg(0));
			} else if (ClassifyWaveOp(op).has_value() || op == ValueOpcode::ISub32 ||
			           op == ValueOpcode::FPSub32) {
				push(cur->Arg(0));
				push(cur->Arg(1));
			}
		}
		return visited.size() < 64u;
	}

	WaveMatchResult TryMatchWithOp(const Inst& root, const WaveOpSpec& spec) const {
		// Step 1: Collect unique non-DAG seed value(s) entering this op's DAG.
		Value                           seed;
		std::unordered_set<const Inst*> dag_nodes;
		std::vector<Value>              work {Value(const_cast<Inst*>(&root))};
		bool                            multi_seed = false;

		std::unordered_map<const Inst*, bool> has_wave_memo;
		const auto is_eligible_op = [&](const Inst* inst) -> bool {
			if (!SameBlock(inst)) return false;
			const auto op = inst->GetOpcode();
			if (op == spec.op || IsWaveRoutingOp(op)) return true;
			if (spec.op == ValueOpcode::IAdd32 && op == ValueOpcode::ISub32) return true;
			if (spec.op == ValueOpcode::FPAdd32 && op == ValueOpcode::FPSub32) return true;
			if (spec.is_float &&
			    (op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::BitCastF32U32)) {
				return true;
			}
			return false;
		};
		const auto has_wave_in_cone = [&](auto&& self, const Inst* inst) -> bool {
			if (!is_eligible_op(inst)) return false;
			if (const auto it = has_wave_memo.find(inst); it != has_wave_memo.end()) {
				return it->second;
			}
			has_wave_memo.emplace(inst, false);
			const auto op  = inst->GetOpcode();
			bool       res = IsWaveRoutingOp(op);
			if (!res) {
				if (op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::BitCastF32U32) {
					res = self(self, inst->Arg(0).Resolve().TryInstruction());
				} else {
					res = self(self, inst->Arg(0).Resolve().TryInstruction()) ||
					      self(self, inst->Arg(1).Resolve().TryInstruction());
				}
			}
			has_wave_memo[inst] = res;
			return res;
		};

		const auto is_dag_inst = [&](const Inst* inst) -> bool {
			return has_wave_in_cone(has_wave_in_cone, inst);
		};

		while (!work.empty() && dag_nodes.size() < 64u) {
			const Value v = work.back().Resolve();
			work.pop_back();
			const Inst* inst = v.TryInstruction();
			if (!is_dag_inst(inst)) {
				if (seed.IsEmpty()) {
					seed = v;
				} else if (seed != v) {
					// Allow F32 seed and BitCastU32F32(seed) (or vice versa) to refer to same seed.
					const auto* vi = v.TryInstruction();
					const auto* si = seed.TryInstruction();
					const bool  same_via_cast =
					    (vi != nullptr &&
					     (vi->GetOpcode() == ValueOpcode::BitCastU32F32 ||
					      vi->GetOpcode() == ValueOpcode::BitCastF32U32) &&
					     vi->Arg(0).Resolve() == seed) ||
					    (si != nullptr &&
					     (si->GetOpcode() == ValueOpcode::BitCastU32F32 ||
					      si->GetOpcode() == ValueOpcode::BitCastF32U32) &&
					     si->Arg(0).Resolve() == v);
					if (!same_via_cast) {
						multi_seed = true;
						break;
					}
					if (spec.is_float && v.GetType() == Type::F32) seed = v;
					else if (!spec.is_float && v.GetType() == Type::U32) seed = v;
				}
				continue;
			}
			if (!dag_nodes.insert(inst).second) continue;
			const auto op = inst->GetOpcode();
			if (op == ValueOpcode::DppMoveU32 || op == ValueOpcode::SwizzleU32 ||
			    op == ValueOpcode::ReadLane || op == ValueOpcode::BitCastU32F32 ||
			    op == ValueOpcode::BitCastF32U32) {
				work.push_back(inst->Arg(0));
			} else if (op == ValueOpcode::DppUpdateU32) {
				work.push_back(inst->Arg(0));
				work.push_back(inst->Arg(1));
			} else if (op == ValueOpcode::Permlane16U32) {
				work.push_back(inst->Arg(0));
			} else {
				work.push_back(inst->Arg(0));
				work.push_back(inst->Arg(1));
			}
		}

		if (multi_seed || seed.IsEmpty() || dag_nodes.empty() || dag_nodes.size() >= 64u) {
			return {};
		}

		// Step 2: Memoized symbolic evaluation of the DAG.
		std::unordered_map<const Inst*, WaveSym> memo;
		const auto make_seed_sym = [&]() {
			WaveSym s;
			s.valid = true;
			for (uint32_t i = 0; i < wave_size; ++i) {
				s.lanes[i] = {uint64_t {1} << i, false, true};
			}
			return s;
		};
		const WaveSym seed_sym = make_seed_sym();

		const auto eval = [&](auto&& self, Value v) -> WaveSym {
			v = v.Resolve();
			if (v == seed) return seed_sym;
			const Inst* inst = v.TryInstruction();
			if (inst == nullptr) return {};
			if (const auto it = memo.find(inst); it != memo.end()) return it->second;
			if (!dag_nodes.contains(inst)) {
				// Handle bitcast of the seed itself.
				if ((inst->GetOpcode() == ValueOpcode::BitCastU32F32 ||
				     inst->GetOpcode() == ValueOpcode::BitCastF32U32) &&
				    inst->Arg(0).Resolve() == seed) {
					return seed_sym;
				}
				return {};
			}
			WaveSym    out {};
			const auto op = inst->GetOpcode();
			if (op == ValueOpcode::BitCastU32F32 || op == ValueOpcode::BitCastF32U32) {
				out = self(self, inst->Arg(0));
			} else if (op == ValueOpcode::DppMoveU32) {
				const auto flags = inst->Flags<DppMoveFlags>();
				if (FullExec(inst->Arg(1)) && !flags.fetch_inactive) {
					const auto src = self(self, inst->Arg(0));
					if (src.valid) {
						out.valid = true;
						for (uint32_t i = 0; i < wave_size; ++i) {
							const auto ds = EvalDppSourceLane(i, flags);
							if (ds.valid && ds.lane < wave_size) {
								out.lanes[i] = src.lanes[ds.lane];
							} else {
								out.lanes[i] = {0u, true, true};
							}
						}
					}
				}
			} else if (op == ValueOpcode::DppUpdateU32) {
				const auto flags = inst->Flags<DppMoveFlags>();
				const bool row_shift = !flags.dpp8 && flags.control > 0x100u &&
				                       flags.control < 0x120u && flags.control != 0x110u;
				if (FullExec(inst->Arg(2)) && !flags.fetch_inactive &&
				    (spec.ident_is_zero || !flags.bound_control || !row_shift)) {
					const auto new_v = self(self, inst->Arg(0));
					const auto old_v = self(self, inst->Arg(1));
					if (new_v.valid && old_v.valid) {
						out.valid = true;
						for (uint32_t i = 0; i < wave_size; ++i) {
							out.lanes[i] = EvalDppWrite(i, flags) ? new_v.lanes[i] : old_v.lanes[i];
						}
					}
				}
			} else if (op == ValueOpcode::Permlane16U32) {
				const auto flags = inst->Flags<PermlaneFlags>();
				const auto sel0  = inst->Arg(1).Resolve();
				const auto sel1  = inst->Arg(2).Resolve();
				const auto valid_selector = [](uint32_t s0, uint32_t s1) {
					if ((s0 == 0x76543210u && s1 == 0xfedcba98u) ||
					    (s0 == 0x89abcdefu && s1 == 0x01234567u)) {
						return true;
					}
					if (s0 != s1) return false;
					const uint32_t nibble = s0 & 0xfu;
					const uint32_t uniform = nibble * 0x11111111u;
					return s0 == uniform;
				};
				if (!flags.fetch_inactive && flags.bound_control && FullExec(inst->Arg(3)) &&
				    sel0.IsImmediate() && sel0.GetType() == Type::U32 && sel1.IsImmediate() &&
				    sel1.GetType() == Type::U32 && valid_selector(sel0.U32(), sel1.U32())) {
					const auto src = self(self, inst->Arg(0));
					if (src.valid) {
						out.valid = true;
						for (uint32_t i = 0; i < wave_size; ++i) {
							const uint32_t tgt =
							    EvalPermlane16TargetLane(i, sel0.U32(), sel1.U32(), flags.x16);
							if (tgt < wave_size) {
								out.lanes[i] = src.lanes[tgt];
							} else {
								out.lanes[i] = {0u, false, false};
							}
						}
					}
				}
			} else if (op == ValueOpcode::SwizzleU32) {
				const auto ctrl = inst->Arg(1).Resolve();
				if (FullExec(inst->Arg(2)) && ctrl.IsImmediate() && ctrl.GetType() == Type::U32) {
					const auto src = self(self, inst->Arg(0));
					if (src.valid) {
						out.valid = true;
						for (uint32_t i = 0; i < wave_size; ++i) {
							const uint32_t tgt = EvalSwizzleTargetLane(i, ctrl.U32());
							out.lanes[i] = tgt < wave_size ? src.lanes[tgt] : LaneSym {};
						}
					}
				}
			} else if (op == ValueOpcode::ReadLane) {
				const auto lane_v = inst->Arg(1).Resolve();
				if (lane_v.IsImmediate() && lane_v.GetType() == Type::U32 &&
				    lane_v.U32() < wave_size) {
					const auto src = self(self, inst->Arg(0));
					if (src.valid) {
						const uint32_t src_lane = lane_v.U32();
						out.valid               = true;
						for (uint32_t i = 0; i < wave_size; ++i) {
							out.lanes[i] = src.lanes[src_lane];
						}
					}
				}
			} else if (op == spec.op) {
				const auto a = self(self, inst->Arg(0));
				const auto b = self(self, inst->Arg(1));
				if (a.valid && b.valid) {
					out.valid = true;
					for (uint32_t i = 0; i < wave_size; ++i) {
						const auto& la = a.lanes[i];
						const auto& lb = b.lanes[i];
						if (!la.valid || !lb.valid) {
							out.lanes[i] = {};
						} else if (la.is_zero) {
							out.lanes[i] = spec.ident_is_zero ? lb : LaneSym {};
						} else if (lb.is_zero) {
							out.lanes[i] = spec.ident_is_zero ? la : LaneSym {};
						} else if (!spec.idempotent && (la.mask & lb.mask) != 0u) {
							out.lanes[i] = {};
						} else {
							out.lanes[i] = {la.mask | lb.mask, false, true};
						}
					}
				}
			} else if ((spec.op == ValueOpcode::IAdd32 && op == ValueOpcode::ISub32) ||
			           (spec.op == ValueOpcode::FPAdd32 && op == ValueOpcode::FPSub32)) {
				const auto a = self(self, inst->Arg(0));
				const auto b = self(self, inst->Arg(1));
				if (a.valid && b.valid) {
					out.valid = true;
					for (uint32_t i = 0; i < wave_size; ++i) {
						const auto&    la  = a.lanes[i];
						const auto&    lb  = b.lanes[i];
						const uint64_t bit = uint64_t {1} << i;
						if (la.valid && !la.is_zero && lb.valid && !lb.is_zero && lb.mask == bit &&
						    (la.mask & bit) != 0u) {
							const uint64_t rem = la.mask & ~bit;
							out.lanes[i]       = {rem, rem == 0u, true};
						} else {
							out.lanes[i] = {};
						}
					}
				}
			}
			memo.emplace(inst, out);
			return out;
		};

		const WaveSym result = eval(eval, Value(const_cast<Inst*>(&root)));
		if (!result.valid) return {};

		const uint64_t full_mask = wave_size == 64u ? ~uint64_t {0} : uint64_t {0xffffffffu};
		bool           is_reduce = true;
		bool           is_inc    = true;
		bool           is_exc    = true;
		for (uint32_t i = 0; i < wave_size; ++i) {
			const auto& l = result.lanes[i];
			if (!l.valid) return {};
			const uint64_t inc_mask = i == 63u ? ~uint64_t {0} : ((uint64_t {1} << (i + 1u)) - 1u);
			const uint64_t exc_mask = (uint64_t {1} << i) - 1u;
			if (l.is_zero || l.mask != full_mask) is_reduce = false;
			if (l.is_zero || l.mask != inc_mask) is_inc = false;
			if (i == 0u) {
				if (!l.is_zero || l.mask != 0u) is_exc = false;
			} else if (l.is_zero || l.mask != exc_mask) {
				is_exc = false;
			}
		}

		if (is_reduce) return {WaveMatchKind::Reduce, spec, seed};
		if (is_inc) return {WaveMatchKind::InclusiveScan, spec, seed};
		if (is_exc) return {WaveMatchKind::ExclusiveScan, spec, seed};
		return {};
	}

	const Block* block;
	uint32_t     wave_size;
};

bool BlockHasWaveRoutingOp(const Block& block) {
	for (const auto& inst: block) {
		const auto op = inst.GetOpcode();
		if (op == ValueOpcode::DppMoveU32 || op == ValueOpcode::Permlane16U32 ||
		    op == ValueOpcode::SwizzleU32 || op == ValueOpcode::ReadLane) {
			return true;
		}
	}
	return false;
}

bool IsWavePatternRoot(ValueOpcode op) {
	return ClassifyWaveOp(op).has_value() || op == ValueOpcode::DppUpdateU32 ||
	       op == ValueOpcode::Permlane16U32 || op == ValueOpcode::SwizzleU32 ||
	       op == ValueOpcode::ISub32 || op == ValueOpcode::FPSub32;
}

} // namespace

ReadLaneStats EliminateReadLane(Program& program, uint32_t wave_size) {
	ReadLaneStats stats;
	if (wave_size != 32u && wave_size != 64u) {
		return stats;
	}

	// Pass 1: WriteLane -> ReadLane forwarding (original pass).
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (inst.GetOpcode() != ValueOpcode::ReadLane) {
				continue;
			}
			const auto selector = inst.Arg(1).Resolve();
			if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
				continue;
			}

			const auto lane  = selector.U32() % wave_size;
			const auto chain = SearchChain(inst.Arg(0), lane, wave_size);
			if (chain.write != nullptr) {
				inst.ReplaceUsesWith(chain.write->Arg(1));
				stats.rewritten_reads++;
				continue;
			}
			auto* producer = chain.value.TryInstruction();
			if (producer == nullptr || producer->GetOpcode() != ValueOpcode::Phi ||
			    !IsPossibleToEliminate(chain.value, lane, wave_size)) {
				continue;
			}

			PhiMap phi_map;
			inst.ReplaceUsesWith(GetRealValue(phi_map, chain.value, lane, wave_size));
			stats.rewritten_reads++;
		}
	}

	// Pass 2: Symbolic whole-wave reduction and inclusive/exclusive prefix-scan recognition.
	// Walk each block in reverse so full reductions match before their intermediate scans.
	for (auto* block: program.blocks) {
		if (!BlockHasWaveRoutingOp(*block)) continue;
		const SymbolicWaveSimulator sim(block, wave_size);

		std::vector<Block::iterator> order;
		order.reserve(block->Instructions().size());
		for (auto it = block->begin(); it != block->end(); ++it) {
			order.push_back(it);
		}
		for (size_t idx = order.size(); idx-- > 0u;) {
			auto       it   = order[idx];
			auto&      inst = *it;
			const auto op   = inst.GetOpcode();
			if (op == ValueOpcode::Identity || !inst.HasUses() || !IsWavePatternRoot(op)) {
				continue;
			}
			const auto match = sim.TryMatch(inst);
			if (match.kind == WaveMatchKind::None) continue;

			Value seed = match.seed.Resolve();
			if (match.spec.is_float && seed.GetType() == Type::U32) {
				auto& cast = *block->PrependNewInst(it, ValueOpcode::BitCastF32U32, {seed});
				seed       = Value(&cast);
			} else if (!match.spec.is_float && seed.GetType() == Type::F32) {
				auto& cast = *block->PrependNewInst(it, ValueOpcode::BitCastU32F32, {seed});
				seed       = Value(&cast);
			}
			if ((match.spec.is_float && seed.GetType() != Type::F32) ||
			    (!match.spec.is_float && seed.GetType() != Type::U32)) {
				continue;
			}

			Inst* replacement = nullptr;
			if (match.kind == WaveMatchKind::Reduce) {
				const auto sub_op = match.spec.is_float ? ValueOpcode::SubgroupReduceF32
				                                        : ValueOpcode::SubgroupReduceU32;
				replacement       = &*block->PrependNewInst(it, sub_op, {seed});
				replacement->SetFlags(match.spec.op);
			} else {
				const auto sub_op = match.spec.is_float ? ValueOpcode::SubgroupScanF32
				                                        : ValueOpcode::SubgroupScanU32;
				replacement       = &*block->PrependNewInst(it, sub_op, {seed});
				replacement->SetFlags(
				    SubgroupScanFlags {match.spec.op, match.kind == WaveMatchKind::InclusiveScan});
			}

			Value final_val(replacement);
			if (inst.GetType() == Type::U32 && replacement->GetType() == Type::F32) {
				auto& cast = *block->PrependNewInst(it, ValueOpcode::BitCastU32F32, {final_val});
				final_val  = Value(&cast);
			} else if (inst.GetType() == Type::F32 && replacement->GetType() == Type::U32) {
				auto& cast = *block->PrependNewInst(it, ValueOpcode::BitCastF32U32, {final_val});
				final_val  = Value(&cast);
			}
			if (final_val.GetType() != inst.GetType()) continue;

			inst.ReplaceUsesWith(final_val);
			stats.rewritten_reductions++;
		}
	}

	return stats;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
