#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

struct ScalarCond {
	Value                               predicate;
	std::optional<CFG::BranchCondition> vote_kind;
	bool                                negated = false;
	bool                                valid   = false;
};

struct DominatedFact {
	Value                               predicate;
	std::optional<CFG::BranchCondition> vote_kind;
	bool                                truth = false;
};

ScalarCond UnwrapScalarCondition(Value cond) {
	ScalarCond result;
	cond = cond.Resolve();
	if (cond.IsEmpty() || cond.GetType() != Type::U1) {
		return result;
	}
	bool negated = false;
	while (const auto* inst = cond.TryInstruction()) {
		if (inst->GetOpcode() != ValueOpcode::LogicalNot) {
			break;
		}
		negated = !negated;
		cond    = inst->Arg(0).Resolve();
	}
	if (const auto* inst = cond.TryInstruction();
	    inst != nullptr && inst->GetOpcode() == ValueOpcode::ConditionRef) {
		const auto kind = inst->Flags<CFG::BranchCondition>();
		if (kind != CFG::BranchCondition::SccZero && kind != CFG::BranchCondition::SccNonZero &&
		    kind != CFG::BranchCondition::ScalarInstruction) {
			return result;
		}
		result.vote_kind = kind;
		cond             = inst->Arg(0).Resolve();
	}
	if (cond.IsEmpty() || cond.GetType() != Type::U1) {
		return result;
	}
	result.predicate = cond;
	result.negated   = negated;
	result.valid     = true;
	return result;
}

bool IsPureAluOpcode(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::IAbs32:
		case ValueOpcode::IMul32:
		case ValueOpcode::UMulHi:
		case ValueOpcode::SMulHi:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::BitReverse32:
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindILsb32:
		case ValueOpcode::FindUMsb32:
		case ValueOpcode::UMin32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::IEqual32:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::UGreaterThanEqual32:
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::CompositeConstructU32x3:
		case ValueOpcode::CompositeExtractU32x3:
		case ValueOpcode::CompositeConstructU32x4:
		case ValueOpcode::CompositeExtractU32x4: return true;
		default: return false;
	}
}

bool IsCommutativeOpcode(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::IEqual32:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::IMul32:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::UMin32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMin32:
		case ValueOpcode::SMax32: return true;
		default: return false;
	}
}

bool PureValuesEqual(Value a, Value b, uint32_t depth = 0) {
	a = a.Resolve();
	b = b.Resolve();
	if (a == b) {
		return true;
	}
	if (depth >= 8u || a.IsImmediate() || b.IsImmediate() || a.GetType() != b.GetType()) {
		return false;
	}
	const auto* lhs = a.TryInstruction();
	const auto* rhs = b.TryInstruction();
	if (lhs == nullptr || rhs == nullptr) {
		return false;
	}
	const auto op = lhs->GetOpcode();
	if (rhs->GetOpcode() != op || !IsPureAluOpcode(op) || lhs->NumArgs() != rhs->NumArgs() ||
	    lhs->Flags<uint64_t>() != rhs->Flags<uint64_t>()) {
		return false;
	}
	bool in_order = true;
	for (size_t i = 0; i < lhs->NumArgs(); ++i) {
		if (!PureValuesEqual(lhs->Arg(i), rhs->Arg(i), depth + 1u)) {
			in_order = false;
			break;
		}
	}
	if (in_order) {
		return true;
	}
	if (lhs->NumArgs() == 2u && IsCommutativeOpcode(op)) {
		return PureValuesEqual(lhs->Arg(0), rhs->Arg(1), depth + 1u) &&
		       PureValuesEqual(lhs->Arg(1), rhs->Arg(0), depth + 1u);
	}
	return false;
}

bool IsSubgroupUniformExpr(Value v, uint32_t depth = 0) {
	v = v.Resolve();
	if (v.IsEmpty()) {
		return false;
	}
	if (v.IsImmediate()) {
		return true;
	}
	if (depth >= 12u) {
		return false;
	}
	const auto* inst = v.TryInstruction();
	if (inst == nullptr) {
		return false;
	}
	switch (inst->GetOpcode()) {
		case ValueOpcode::GetUserData:
		case ValueOpcode::GetShaderBase:
		case ValueOpcode::ReadConst:
		case ValueOpcode::ReadFirstLane:
		case ValueOpcode::ReadLane:
		case ValueOpcode::Ballot:
		case ValueOpcode::GetAddressResource:
		case ValueOpcode::GetBufferResource:
		case ValueOpcode::LoadAddressU32:
		case ValueOpcode::ReadConstBuffer: return true;
		case ValueOpcode::GetBuiltin: {
			if (inst->NumArgs() < 1u) {
				return false;
			}
			const auto kind = inst->Arg(0).Resolve();
			return kind.IsImmediate() && kind.GetType() == Type::U32 &&
			       (kind.U32() == static_cast<uint32_t>(StageInputKind::WorkgroupId) ||
			        kind.U32() == static_cast<uint32_t>(StageInputKind::NumWorkgroups));
		}
		default: break;
	}
	if (!IsPureAluOpcode(inst->GetOpcode())) {
		return false;
	}
	for (size_t i = 0; i < inst->NumArgs(); ++i) {
		if (!IsSubgroupUniformExpr(inst->Arg(i), depth + 1u)) {
			return false;
		}
	}
	return true;
}

enum class CanonicalCmpKind { Eq32, Ne32, Eq64, Ne64, ULt32, ULe32, SLt32, SLe32 };

struct CanonicalCmp {
	CanonicalCmpKind kind;
	Value            first;
	Value            second;
};

std::optional<CanonicalCmp> CanonicalizeCmp(Value v) {
	const auto* inst = v.Resolve().TryInstruction();
	if (inst == nullptr || inst->NumArgs() != 2u) {
		return std::nullopt;
	}
	const Value a = inst->Arg(0).Resolve();
	const Value b = inst->Arg(1).Resolve();
	switch (inst->GetOpcode()) {
		case ValueOpcode::IEqual32: return CanonicalCmp {CanonicalCmpKind::Eq32, a, b};
		case ValueOpcode::INotEqual32: return CanonicalCmp {CanonicalCmpKind::Ne32, a, b};
		case ValueOpcode::IEqual64: return CanonicalCmp {CanonicalCmpKind::Eq64, a, b};
		case ValueOpcode::INotEqual64: return CanonicalCmp {CanonicalCmpKind::Ne64, a, b};
		case ValueOpcode::ULessThan32: return CanonicalCmp {CanonicalCmpKind::ULt32, a, b};
		case ValueOpcode::ULessThanEqual32: return CanonicalCmp {CanonicalCmpKind::ULe32, a, b};
		case ValueOpcode::UGreaterThan32: return CanonicalCmp {CanonicalCmpKind::ULt32, b, a};
		case ValueOpcode::UGreaterThanEqual32: return CanonicalCmp {CanonicalCmpKind::ULe32, b, a};
		case ValueOpcode::SLessThan32: return CanonicalCmp {CanonicalCmpKind::SLt32, a, b};
		case ValueOpcode::SLessThanEqual32: return CanonicalCmp {CanonicalCmpKind::SLe32, a, b};
		case ValueOpcode::SGreaterThan32: return CanonicalCmp {CanonicalCmpKind::SLt32, b, a};
		case ValueOpcode::SGreaterThanEqual32: return CanonicalCmp {CanonicalCmpKind::SLe32, b, a};
		default: return std::nullopt;
	}
}

std::optional<bool> ComparePredicates(Value p1, Value p2) {
	bool flip = false;
	p1        = p1.Resolve();
	while (const auto* inst = p1.TryInstruction()) {
		if (inst->GetOpcode() != ValueOpcode::LogicalNot) {
			break;
		}
		flip = !flip;
		p1   = inst->Arg(0).Resolve();
	}
	p2 = p2.Resolve();
	while (const auto* inst = p2.TryInstruction()) {
		if (inst->GetOpcode() != ValueOpcode::LogicalNot) {
			break;
		}
		flip = !flip;
		p2   = inst->Arg(0).Resolve();
	}
	if (PureValuesEqual(p1, p2)) {
		return !flip;
	}
	const auto c1 = CanonicalizeCmp(p1);
	const auto c2 = CanonicalizeCmp(p2);
	if (!c1 || !c2) {
		return std::nullopt;
	}
	const auto eq_group = [](CanonicalCmpKind k) {
		if (k == CanonicalCmpKind::Eq32 || k == CanonicalCmpKind::Ne32) return 1;
		if (k == CanonicalCmpKind::Eq64 || k == CanonicalCmpKind::Ne64) return 2;
		return 0;
	};
	if (eq_group(c1->kind) != 0 && eq_group(c1->kind) == eq_group(c2->kind)) {
		const bool same_ops =
		    (PureValuesEqual(c1->first, c2->first) && PureValuesEqual(c1->second, c2->second)) ||
		    (PureValuesEqual(c1->first, c2->second) && PureValuesEqual(c1->second, c2->first));
		if (!same_ops) {
			return std::nullopt;
		}
		return (c1->kind == c2->kind) ? !flip : flip;
	}
	const auto ord_group = [](CanonicalCmpKind k) {
		if (k == CanonicalCmpKind::ULt32 || k == CanonicalCmpKind::ULe32) return 1;
		if (k == CanonicalCmpKind::SLt32 || k == CanonicalCmpKind::SLe32) return 2;
		return 0;
	};
	if (ord_group(c1->kind) != 0 && ord_group(c1->kind) == ord_group(c2->kind)) {
		if (c1->kind == c2->kind) {
			if (PureValuesEqual(c1->first, c2->first) && PureValuesEqual(c1->second, c2->second)) {
				return !flip;
			}
			return std::nullopt;
		}
		// Complementary ordered comparisons have reversed operands: (x < y) vs (y <= x).
		if (PureValuesEqual(c1->first, c2->second) && PureValuesEqual(c1->second, c2->first)) {
			return flip;
		}
	}
	return std::nullopt;
}

void AppendFact(std::vector<DominatedFact>& facts, Value pred,
                std::optional<CFG::BranchCondition> vote_kind, bool truth, uint32_t depth = 0) {
	pred = pred.Resolve();
	if (depth < 8u) {
		if (const auto* inst = pred.TryInstruction()) {
			if (inst->GetOpcode() == ValueOpcode::LogicalNot) {
				AppendFact(facts, inst->Arg(0), vote_kind, !truth, depth + 1u);
				return;
			}
			if ((truth && inst->GetOpcode() == ValueOpcode::LogicalAnd) ||
			    (!truth && inst->GetOpcode() == ValueOpcode::LogicalOr)) {
				AppendFact(facts, inst->Arg(0), vote_kind, truth, depth + 1u);
				AppendFact(facts, inst->Arg(1), vote_kind, truth, depth + 1u);
				return;
			}
		}
	}
	facts.push_back({pred, vote_kind, truth});
}

std::optional<bool> EvalPredicate(const std::vector<DominatedFact>& facts, Value query_pred,
                                  std::optional<CFG::BranchCondition> query_vote_kind,
                                  uint32_t depth = 0) {
	query_pred = query_pred.Resolve();
	if (query_pred.IsImmediate() && query_pred.GetType() == Type::U1) {
		return query_pred.U1();
	}
	if (depth < 8u) {
		if (const auto* inst = query_pred.TryInstruction()) {
			if (inst->GetOpcode() == ValueOpcode::LogicalNot) {
				const auto inner =
				    EvalPredicate(facts, inst->Arg(0), query_vote_kind, depth + 1u);
				return inner.has_value() ? std::optional<bool>(!*inner) : std::nullopt;
			}
			if (inst->GetOpcode() == ValueOpcode::LogicalAnd) {
				const auto a = EvalPredicate(facts, inst->Arg(0), query_vote_kind, depth + 1u);
				if (a.has_value() && !*a) return false;
				const auto b = EvalPredicate(facts, inst->Arg(1), query_vote_kind, depth + 1u);
				if (b.has_value() && !*b) return false;
				if (a.has_value() && b.has_value()) return *a && *b;
			}
			if (inst->GetOpcode() == ValueOpcode::LogicalOr) {
				const auto a = EvalPredicate(facts, inst->Arg(0), query_vote_kind, depth + 1u);
				if (a.has_value() && *a) return true;
				const auto b = EvalPredicate(facts, inst->Arg(1), query_vote_kind, depth + 1u);
				if (b.has_value() && *b) return true;
				if (a.has_value() && b.has_value()) return *a || *b;
			}
		}
	}
	for (const auto& fact: facts) {
		const auto rel = ComparePredicates(fact.predicate, query_pred);
		if (!rel.has_value()) {
			continue;
		}
		const bool exact_scalar_vote =
		    fact.vote_kind == query_vote_kind && *rel;
		if (!exact_scalar_vote &&
		    !(IsSubgroupUniformExpr(fact.predicate) && IsSubgroupUniformExpr(query_pred))) {
			continue;
		}
		return *rel ? fact.truth : !fact.truth;
	}
	return std::nullopt;
}

} // namespace

void RemoveIdentities(Program& program) {
	// Read scalar writes before dead-code elimination removes their SetScalarRegister.
	for (auto& write: program.scalar_writes) {
		if (const auto* set = std::exchange(write.set, nullptr); set != nullptr) {
			const auto value = set->Arg(1).Resolve();
			write.value = value.IsImmediate() && value.GetType() == Type::U32 ? value : Value {};
		}
	}
	for (auto* block: program.blocks) {
		auto& instructions = block->Instructions();
		for (auto inst = instructions.begin(); inst != instructions.end();) {
			if (inst->GetOpcode() != ValueOpcode::Identity) {
				inst++;
				continue;
			}
			const auto replacement = inst->Arg(0);
			inst->ReplaceUsesWith(replacement, false);
			inst = instructions.erase(inst);
		}
	}
}

void EliminateDeadCode(const BlockList& blocks) {
	bool changed;
	do {
		std::vector<Inst*> pending;
		for (auto* block: blocks) {
			for (auto& inst: *block) {
				// Retained resource-planning instructions live outside the block list.
				inst.live = inst.MayHaveSideEffects() || std::ranges::any_of(inst.Uses(),
				    [](const Use& use) { return use.user->Parent() == nullptr; });
				if (inst.live) pending.push_back(&inst);
			}
		}
		while (!pending.empty()) {
			const auto* inst = pending.back();
			pending.pop_back();
			for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
				auto* input = inst->Arg(arg).TryInstruction();
				if (input != nullptr && input->Parent() != nullptr && !input->live) {
					input->live = true;
					pending.push_back(input);
				}
			}
		}
		// Unlink every dead operand before freeing nodes in a dead Phi cycle.
		for (auto* block: blocks)
			for (auto& inst: *block)
				if (!inst.live) inst.Invalidate();
		for (auto* block: blocks)
			std::erase_if(block->Instructions(), [](const Inst& inst) { return !inst.live; });

		changed = false;
		for (auto* block: blocks) {
			const auto& term = block->terminator;
			if (term.kind != CFG::TerminatorKind::ConditionalBranch || term.loop_header ||
			    block->Condition().IsImmediate()) continue;
			for (const bool take_true: {false, true}) {
				const auto* empty = take_true ? term.false_block : term.true_block;
				const auto* merge = take_true ? term.true_block : term.false_block;
				if (empty == nullptr || merge == nullptr || !empty->empty() ||
				    empty->terminator.loop_header || merge->terminator.loop_header ||
				    empty->terminator.kind != CFG::TerminatorKind::Branch ||
				    empty->terminator.true_block != merge ||
				    std::ranges::any_of(*merge, [](const Inst& inst) {
					    return inst.GetOpcode() == ValueOpcode::Phi;
				    })) continue;
				// Keep the CFG and SSA edges intact; only the empty detour's predicate is dead.
				block->SetCondition(Value(take_true));
				changed = true;
				break;
			}
		}
		changed |= FoldDominatedBranchConditions(blocks);
	} while (changed);
}

bool FoldDominatedBranchConditions(const BlockList& blocks) {
	const size_t n = blocks.size();
	if (n < 2u) {
		return false;
	}
	size_t dynamic_branches = 0u;
	for (const auto* block: blocks) {
		if (block != nullptr && block->terminator.kind == CFG::TerminatorKind::ConditionalBranch &&
		    !block->Condition().Resolve().IsImmediate()) {
			++dynamic_branches;
		}
	}
	if (dynamic_branches < 2u) {
		return false;
	}

	std::unordered_map<const Block*, size_t> index_of;
	index_of.reserve(n);
	for (size_t i = 0; i < n; ++i) {
		index_of.emplace(blocks[i], i);
	}
	const auto is_untaken_direct_edge = [](const Block* u, const Block* v) {
		if (u == nullptr || u->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    u->terminator.true_block == u->terminator.false_block) {
			return false;
		}
		const auto cond = u->Condition().Resolve();
		if (!cond.IsImmediate() || cond.GetType() != Type::U1) {
			return false;
		}
		const auto* taken = cond.U1() ? u->terminator.true_block : u->terminator.false_block;
		return taken != v;
	};

	const size_t          words = (n + 63u) / 64u;
	std::vector<bool>     reachable(n, false);
	std::vector<uint64_t> dom(n * words, 0u);
	reachable[0] = true;
	dom[0]       = 1u;

	std::vector<uint64_t> intersected(words);
	bool                  dom_changed = true;
	while (dom_changed) {
		dom_changed = false;
		for (size_t i = 1; i < n; ++i) {
			const auto* block = blocks[i];
			if (block == nullptr) {
				continue;
			}
			bool has_pred = false;
			for (const auto* pred: block->ImmPredecessors()) {
				const auto found = index_of.find(pred);
				if (found == index_of.end()) {
					continue;
				}
				const size_t p = found->second;
				if (!reachable[p] || is_untaken_direct_edge(pred, block)) {
					continue;
				}
				if (!has_pred) {
					std::copy_n(&dom[p * words], words, intersected.data());
					has_pred = true;
				} else {
					for (size_t w = 0; w < words; ++w) {
						intersected[w] &= dom[p * words + w];
					}
				}
			}
			if (!has_pred) {
				continue;
			}
			intersected[i / 64u] |= uint64_t {1} << (i % 64u);
			if (!reachable[i] ||
			    !std::equal(intersected.begin(), intersected.end(), &dom[i * words])) {
				reachable[i] = true;
				std::copy(intersected.begin(), intersected.end(), &dom[i * words]);
				dom_changed = true;
			}
		}
	}

	const auto dominates = [&](size_t a, size_t b) {
		return reachable[a] && reachable[b] &&
		       ((dom[b * words + (a / 64u)] >> (a % 64u)) & 1u) != 0u;
	};

	struct DominatingEdge {
		size_t                              succ_idx = 0;
		ScalarCond                          cond;
		bool                                pred_truth = false;
	};
	std::vector<DominatingEdge> dominating_edges;
	for (size_t d_idx = 0; d_idx < n; ++d_idx) {
		if (!reachable[d_idx]) {
			continue;
		}
		const auto* d    = blocks[d_idx];
		const auto& term = d->terminator;
		if (term.kind != CFG::TerminatorKind::ConditionalBranch ||
		    term.true_block == term.false_block || d->Condition().Resolve().IsImmediate()) {
			continue;
		}
		const auto d_cond = UnwrapScalarCondition(d->Condition());
		if (!d_cond.valid) {
			continue;
		}
		for (const bool take_true: {true, false}) {
			const auto* succ       = take_true ? term.true_block : term.false_block;
			const auto  succ_found = index_of.find(succ);
			if (succ_found == index_of.end()) {
				continue;
			}
			const size_t s_idx = succ_found->second;
			if (d_idx == s_idx || !dominates(d_idx, s_idx)) {
				continue;
			}
			bool single_entry_edge = true;
			for (const auto* pred: succ->ImmPredecessors()) {
				const auto p_found = index_of.find(pred);
				if (p_found == index_of.end()) {
					continue;
				}
				const size_t p_idx = p_found->second;
				if (!reachable[p_idx] || is_untaken_direct_edge(pred, succ)) {
					continue;
				}
				if (p_idx != d_idx && !dominates(s_idx, p_idx)) {
					single_entry_edge = false;
					break;
				}
			}
			if (single_entry_edge) {
				dominating_edges.push_back(
				    {s_idx, d_cond, take_true != d_cond.negated});
			}
		}
	}
	if (dominating_edges.empty()) {
		return false;
	}

	bool                       changed = false;
	std::vector<DominatedFact> facts;
	for (size_t b_idx = 0; b_idx < n; ++b_idx) {
		if (!reachable[b_idx]) {
			continue;
		}
		auto* b = blocks[b_idx];
		if (b->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    b->terminator.loop_header || b->Condition().Resolve().IsImmediate()) {
			continue;
		}
		const auto b_cond = UnwrapScalarCondition(b->Condition());
		if (!b_cond.valid) {
			continue;
		}
		facts.clear();
		for (const auto& edge: dominating_edges) {
			if (dominates(edge.succ_idx, b_idx)) {
				AppendFact(facts, edge.cond.predicate, edge.cond.vote_kind, edge.pred_truth);
			}
		}
		if (facts.empty()) {
			continue;
		}
		const auto pred_result = EvalPredicate(facts, b_cond.predicate, b_cond.vote_kind);
		if (!pred_result.has_value()) {
			continue;
		}
		const bool branch_taken = *pred_result != b_cond.negated;
		b->SetCondition(Value(branch_taken));
		changed = true;
	}
	return changed;
}

bool ImpliesU1(Value premise, Value conclusion, uint32_t depth) {
	premise    = premise.Resolve();
	conclusion = conclusion.Resolve();
	if (premise.IsEmpty() || conclusion.IsEmpty() || premise.GetType() != Type::U1 ||
	    conclusion.GetType() != Type::U1) {
		return false;
	}
	if (premise == conclusion) {
		return true;
	}
	if ((conclusion.IsImmediate() && conclusion.U1()) ||
	    (premise.IsImmediate() && !premise.U1())) {
		return true;
	}
	if (depth >= 8u) {
		return false;
	}
	const auto* pi = premise.TryInstruction();
	const auto* ci = conclusion.TryInstruction();
	if (pi != nullptr && pi->GetOpcode() == ValueOpcode::LogicalAnd) {
		if (ImpliesU1(pi->Arg(0), conclusion, depth + 1u) ||
		    ImpliesU1(pi->Arg(1), conclusion, depth + 1u)) {
			return true;
		}
	}
	if (ci != nullptr && ci->GetOpcode() == ValueOpcode::LogicalOr) {
		if (ImpliesU1(premise, ci->Arg(0), depth + 1u) ||
		    ImpliesU1(premise, ci->Arg(1), depth + 1u)) {
			return true;
		}
	}
	if (ci != nullptr && ci->GetOpcode() == ValueOpcode::LogicalAnd) {
		if (ImpliesU1(premise, ci->Arg(0), depth + 1u) &&
		    ImpliesU1(premise, ci->Arg(1), depth + 1u)) {
			return true;
		}
	}
	if (pi != nullptr && pi->GetOpcode() == ValueOpcode::LogicalOr) {
		if (ImpliesU1(pi->Arg(0), conclusion, depth + 1u) &&
		    ImpliesU1(pi->Arg(1), conclusion, depth + 1u)) {
			return true;
		}
	}
	if (pi != nullptr && pi->GetOpcode() == ValueOpcode::LogicalNot && ci != nullptr &&
	    ci->GetOpcode() == ValueOpcode::LogicalNot) {
		return ImpliesU1(ci->Arg(0), pi->Arg(0), depth + 1u);
	}
	return false;
}

bool ImpliesNotU1(Value premise, Value conclusion, uint32_t depth) {
	premise    = premise.Resolve();
	conclusion = conclusion.Resolve();
	if (premise.IsEmpty() || conclusion.IsEmpty() || premise.GetType() != Type::U1 ||
	    conclusion.GetType() != Type::U1) {
		return false;
	}
	if ((premise.IsImmediate() && !premise.U1()) ||
	    (conclusion.IsImmediate() && !conclusion.U1())) {
		return true;
	}
	if (depth >= 8u) {
		return false;
	}
	const auto* pi = premise.TryInstruction();
	const auto* ci = conclusion.TryInstruction();
	if (pi != nullptr && pi->GetOpcode() == ValueOpcode::LogicalNot &&
	    ImpliesU1(conclusion, pi->Arg(0), depth + 1u)) {
		return true;
	}
	if (ci != nullptr && ci->GetOpcode() == ValueOpcode::LogicalNot &&
	    ImpliesU1(premise, ci->Arg(0), depth + 1u)) {
		return true;
	}
	if (pi != nullptr && pi->GetOpcode() == ValueOpcode::LogicalAnd) {
		if (ImpliesNotU1(pi->Arg(0), conclusion, depth + 1u) ||
		    ImpliesNotU1(pi->Arg(1), conclusion, depth + 1u)) {
			return true;
		}
	}
	if (ci != nullptr && ci->GetOpcode() == ValueOpcode::LogicalAnd) {
		if (ImpliesNotU1(premise, ci->Arg(0), depth + 1u) ||
		    ImpliesNotU1(premise, ci->Arg(1), depth + 1u)) {
			return true;
		}
	}
	if (pi != nullptr && pi->GetOpcode() == ValueOpcode::LogicalOr) {
		if (ImpliesNotU1(pi->Arg(0), conclusion, depth + 1u) &&
		    ImpliesNotU1(pi->Arg(1), conclusion, depth + 1u)) {
			return true;
		}
	}
	if (ci != nullptr && ci->GetOpcode() == ValueOpcode::LogicalOr) {
		if (ImpliesNotU1(premise, ci->Arg(0), depth + 1u) &&
		    ImpliesNotU1(premise, ci->Arg(1), depth + 1u)) {
			return true;
		}
	}
	return false;
}

namespace {

enum class ObsKind : uint8_t { Bottom, Mask, Top };

struct ObsMask {
	ObsKind kind = ObsKind::Bottom;
	Value   mask {};

	bool operator==(const ObsMask& other) const {
		if (kind != other.kind) {
			return false;
		}
		return kind != ObsKind::Mask || mask == other.mask;
	}
};

ObsMask MakeObsMask(Value m) {
	m = m.Resolve();
	if (m.IsEmpty() || m.GetType() != Type::U1) {
		return {ObsKind::Top, {}};
	}
	if (m.IsImmediate()) {
		return m.U1() ? ObsMask {ObsKind::Top, {}} : ObsMask {ObsKind::Bottom, {}};
	}
	return {ObsKind::Mask, m};
}

ObsMask JoinObs(ObsMask a, ObsMask b) {
	if (a.kind == ObsKind::Bottom) return b;
	if (b.kind == ObsKind::Bottom) return a;
	if (a.kind == ObsKind::Top || b.kind == ObsKind::Top) return {ObsKind::Top, {}};
	if (ImpliesU1(a.mask, b.mask)) return b;
	if (ImpliesU1(b.mask, a.mask)) return a;
	return {ObsKind::Top, {}};
}

ObsMask MeetMask(ObsMask a, Value cond) {
	cond = cond.Resolve();
	if (a.kind == ObsKind::Bottom) return {ObsKind::Bottom, {}};
	if (cond.IsEmpty() || cond.GetType() != Type::U1) return a;
	if (cond.IsImmediate()) return cond.U1() ? a : ObsMask {ObsKind::Bottom, {}};
	if (a.kind == ObsKind::Top) return {ObsKind::Mask, cond};
	if (ImpliesNotU1(a.mask, cond)) return {ObsKind::Bottom, {}};
	if (ImpliesU1(a.mask, cond)) return a;
	return {ObsKind::Mask, cond};
}

ObsMask MeetNotMask(ObsMask a, Value cond) {
	cond = cond.Resolve();
	if (a.kind == ObsKind::Bottom) return {ObsKind::Bottom, {}};
	if (cond.IsEmpty() || cond.GetType() != Type::U1) return a;
	if (cond.IsImmediate()) return cond.U1() ? ObsMask {ObsKind::Bottom, {}} : a;
	const auto* ci     = cond.TryInstruction();
	const bool  is_not = ci != nullptr && ci->GetOpcode() == ValueOpcode::LogicalNot;
	if (a.kind == ObsKind::Mask) {
		if (ImpliesU1(a.mask, cond)) return {ObsKind::Bottom, {}};
		if (ImpliesNotU1(a.mask, cond)) return a;
	}
	if (is_not) {
		return MakeObsMask(ci->Arg(0));
	}
	return {ObsKind::Top, {}};
}

bool IsSelectOpcode(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::SelectF64: return true;
		default: return false;
	}
}

bool IsLaneLocalMaskTransparent(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::Phi:
		case ValueOpcode::Identity:
		case ValueOpcode::BitCastU16F16:
		case ValueOpcode::BitCastF16U16:
		case ValueOpcode::BitCastU32F32:
		case ValueOpcode::BitCastF32U32:
		case ValueOpcode::BitCastU64F64:
		case ValueOpcode::BitCastF64U64:
		case ValueOpcode::ConvertU16U32:
		case ValueOpcode::ConvertU32U16:
		case ValueOpcode::ConvertU8U32:
		case ValueOpcode::ConvertU32U8:
		case ValueOpcode::ConvertF32F16:
		case ValueOpcode::ConvertF16F32:
		case ValueOpcode::ConvertS32F32:
		case ValueOpcode::ConvertU32F32:
		case ValueOpcode::ConvertF32S32:
		case ValueOpcode::ConvertF64S32:
		case ValueOpcode::ConvertF32F64:
		case ValueOpcode::ConvertF64F32:
		case ValueOpcode::ConvertF32U32:
		case ValueOpcode::ConvertF64U32:
		case ValueOpcode::CompositeConstructU64:
		case ValueOpcode::CompositeConstructU32x2:
		case ValueOpcode::CompositeConstructU32x3:
		case ValueOpcode::CompositeConstructF32x2:
		case ValueOpcode::CompositeConstructU32x4:
		case ValueOpcode::CompositeExtractU64:
		case ValueOpcode::CompositeExtractU32x2:
		case ValueOpcode::CompositeExtractU32x3:
		case ValueOpcode::CompositeExtractU32x4:
		case ValueOpcode::PackHalf2x16:
		case ValueOpcode::PackSnorm2x16:
		case ValueOpcode::PackUnorm2x16:
		case ValueOpcode::PackFloat2x16Rtz:
		case ValueOpcode::MakeImageAddress:
		case ValueOpcode::Bvh8Extract:
		case ValueOpcode::FPAbs32:
		case ValueOpcode::FPNeg32:
		case ValueOpcode::FPSaturate32:
		case ValueOpcode::BitFieldInsert:
		case ValueOpcode::BitFieldUExtract:
		case ValueOpcode::BitFieldSExtract:
		case ValueOpcode::IAdd32:
		case ValueOpcode::IAdd64:
		case ValueOpcode::ISub32:
		case ValueOpcode::ISub64:
		case ValueOpcode::IMul32:
		case ValueOpcode::SMulHi:
		case ValueOpcode::UMulHi:
		case ValueOpcode::IAbs32:
		case ValueOpcode::ShiftLeftLogical32:
		case ValueOpcode::ShiftLeftLogical64:
		case ValueOpcode::ShiftRightLogical32:
		case ValueOpcode::ShiftRightLogical64:
		case ValueOpcode::ShiftRightArithmetic32:
		case ValueOpcode::ShiftRightArithmetic64:
		case ValueOpcode::BitwiseAnd32:
		case ValueOpcode::BitwiseAnd64:
		case ValueOpcode::BitwiseOr32:
		case ValueOpcode::BitwiseXor32:
		case ValueOpcode::BitwiseNot32:
		case ValueOpcode::BitReverse32:
		case ValueOpcode::BitCount32:
		case ValueOpcode::FindUMsb32:
		case ValueOpcode::FindILsb32:
		case ValueOpcode::SMin32:
		case ValueOpcode::UMin32:
		case ValueOpcode::SMax32:
		case ValueOpcode::UMax32:
		case ValueOpcode::SMinTri32:
		case ValueOpcode::UMinTri32:
		case ValueOpcode::SMaxTri32:
		case ValueOpcode::UMaxTri32:
		case ValueOpcode::SMedTri32:
		case ValueOpcode::UMedTri32:
		case ValueOpcode::SLessThan32:
		case ValueOpcode::SLessThan64:
		case ValueOpcode::SLessThanEqual64:
		case ValueOpcode::ULessThanEqual64:
		case ValueOpcode::UGreaterThanEqual64:
		case ValueOpcode::ULessThan32:
		case ValueOpcode::ULessThan64:
		case ValueOpcode::IEqual32:
		case ValueOpcode::IEqual64:
		case ValueOpcode::SLessThanEqual32:
		case ValueOpcode::ULessThanEqual32:
		case ValueOpcode::SGreaterThan32:
		case ValueOpcode::UGreaterThan32:
		case ValueOpcode::UGreaterThan64:
		case ValueOpcode::INotEqual32:
		case ValueOpcode::INotEqual64:
		case ValueOpcode::SGreaterThanEqual32:
		case ValueOpcode::UGreaterThanEqual32:
		case ValueOpcode::LogicalOr:
		case ValueOpcode::LogicalAnd:
		case ValueOpcode::LogicalXor:
		case ValueOpcode::LogicalNot:
		case ValueOpcode::FPOrdEqual32:
		case ValueOpcode::FPOrdEqual64:
		case ValueOpcode::FPOrdLessThanEqual64:
		case ValueOpcode::FPOrdGreaterThanEqual64:
		case ValueOpcode::FPOrdNotEqual64:
		case ValueOpcode::FPOrdLessThan64:
		case ValueOpcode::FPOrdGreaterThan64:
		case ValueOpcode::FPUnordEqual64:
		case ValueOpcode::FPUnordNotEqual64:
		case ValueOpcode::FPUnordLessThan64:
		case ValueOpcode::FPUnordGreaterThan64:
		case ValueOpcode::FPUnordLessThanEqual64:
		case ValueOpcode::FPUnordGreaterThanEqual64:
		case ValueOpcode::FPUnordEqual32:
		case ValueOpcode::FPOrdNotEqual32:
		case ValueOpcode::FPUnordNotEqual32:
		case ValueOpcode::FPOrdLessThan32:
		case ValueOpcode::FPUnordLessThan32:
		case ValueOpcode::FPOrdGreaterThan32:
		case ValueOpcode::FPUnordGreaterThan32:
		case ValueOpcode::FPOrdLessThanEqual32:
		case ValueOpcode::FPUnordLessThanEqual32:
		case ValueOpcode::FPOrdGreaterThanEqual32:
		case ValueOpcode::FPUnordGreaterThanEqual32:
		case ValueOpcode::FPIsNan32:
		case ValueOpcode::FPIsNan64:
		case ValueOpcode::FPCmpClass32:
		case ValueOpcode::FPCmpClass16:
		case ValueOpcode::FPAdd32:
		case ValueOpcode::FPSub32:
		case ValueOpcode::FPFma32:
		case ValueOpcode::FPMad32:
		case ValueOpcode::FPMul32:
		case ValueOpcode::FPAdd64:
		case ValueOpcode::FPMul64:
		case ValueOpcode::FPFma64:
		case ValueOpcode::FPRecip64:
		case ValueOpcode::FPMin32:
		case ValueOpcode::FPMax32:
		case ValueOpcode::FPMin64:
		case ValueOpcode::FPMax64:
		case ValueOpcode::FPMinTri32:
		case ValueOpcode::FPMaxTri32:
		case ValueOpcode::FPMedTri32:
		case ValueOpcode::FPRecip32:
		case ValueOpcode::FPRecipIFlag32:
		case ValueOpcode::FPRecipSqrt32:
		case ValueOpcode::FPSqrt:
		case ValueOpcode::FPSin:
		case ValueOpcode::FPCos:
		case ValueOpcode::FPExp2:
		case ValueOpcode::FPLog2:
		case ValueOpcode::FPLdexp:
		case ValueOpcode::FPRoundEven32:
		case ValueOpcode::FPFloor32:
		case ValueOpcode::FPCeil32:
		case ValueOpcode::FPTrunc32:
		case ValueOpcode::FPFloor64:
		case ValueOpcode::FPCeil64:
		case ValueOpcode::FPTrunc64:
		case ValueOpcode::FPFract32:
		case ValueOpcode::FPFract64: return true;
		default: return false;
	}
}

bool PredicatedExecRange(const Inst& inst, std::span<const MemoryInfo> memory_info,
                         size_t& first_guarded, size_t& exec_index) {
	if (inst.NumArgs() < 2u) {
		return false;
	}
	exec_index = inst.NumArgs() - 1u;
	switch (inst.GetOpcode()) {
		case ValueOpcode::LoadAddressU8:
		case ValueOpcode::LoadAddressU16:
		case ValueOpcode::LoadAddressU32:
		case ValueOpcode::StoreAddressU8:
		case ValueOpcode::StoreAddressU16:
		case ValueOpcode::StoreAddressU32: {
			// ScalarAddress loads (s_load_dword) ignore EXEC and execute unconditionally.
			const auto mem_idx = inst.Flags<MemoryFlags>().index;
			if (mem_idx >= memory_info.size() ||
			    memory_info[mem_idx].kind == ResourceKind::ScalarAddress) {
				return false;
			}
			first_guarded = 1u;
			return true;
		}
		case ValueOpcode::LoadBufferU8:
		case ValueOpcode::LoadBufferU16:
		case ValueOpcode::LoadBufferU32:
		case ValueOpcode::LoadBufferU32x2:
		case ValueOpcode::LoadBufferU32x3:
		case ValueOpcode::LoadBufferU32x4:
		case ValueOpcode::StoreBufferU8:
		case ValueOpcode::StoreBufferU16:
		case ValueOpcode::StoreBufferU32:
		case ValueOpcode::StoreBufferU32x2:
		case ValueOpcode::StoreBufferU32x3:
		case ValueOpcode::StoreBufferU32x4:
		case ValueOpcode::BufferAtomicSwap32:
		case ValueOpcode::BufferAtomicCmpSwap32:
		case ValueOpcode::BufferAtomicSwap64:
		case ValueOpcode::BufferAtomicIAdd32:
		case ValueOpcode::BufferAtomicIAdd64:
		case ValueOpcode::BufferAtomicISub32:
		case ValueOpcode::BufferAtomicSMin32:
		case ValueOpcode::BufferAtomicUMin32:
		case ValueOpcode::BufferAtomicUMin64:
		case ValueOpcode::BufferAtomicSMax32:
		case ValueOpcode::BufferAtomicUMax32:
		case ValueOpcode::BufferAtomicAnd32:
		case ValueOpcode::BufferAtomicAnd64:
		case ValueOpcode::BufferAtomicOr32:
		case ValueOpcode::BufferAtomicOr64:
		case ValueOpcode::BufferAtomicXor32:
		case ValueOpcode::BufferAtomicFMin32:
		case ValueOpcode::BufferAtomicFMax32:
		case ValueOpcode::ImageRead:
		case ValueOpcode::ImageWrite:
		case ValueOpcode::ImageAtomicCompareSwap32:
		case ValueOpcode::ImageAtomicSwap32:
		case ValueOpcode::ImageAtomicSwap64:
		case ValueOpcode::ImageAtomicIAdd32:
		case ValueOpcode::ImageAtomicIAdd64:
		case ValueOpcode::ImageAtomicSMin32:
		case ValueOpcode::ImageAtomicUMin32:
		case ValueOpcode::ImageAtomicUMin64:
		case ValueOpcode::ImageAtomicSMax32:
		case ValueOpcode::ImageAtomicUMax32:
		case ValueOpcode::ImageAtomicUMax64:
		case ValueOpcode::ImageAtomicAnd32:
		case ValueOpcode::ImageAtomicAnd64:
		case ValueOpcode::ImageAtomicOr32:
		case ValueOpcode::ImageAtomicOr64:
		case ValueOpcode::ImageAtomicXor32:
		case ValueOpcode::ImageAtomicXor64:
		case ValueOpcode::ImageAtomicFMin32:
		case ValueOpcode::ImageAtomicFMax32:
		case ValueOpcode::BvhIntersect:
		case ValueOpcode::Bvh8Intersect:
			first_guarded = 1u;
			return true;
		case ValueOpcode::LoadDeviceAddressU32:
		case ValueOpcode::LoadSharedU8:
		case ValueOpcode::LoadSharedU16:
		case ValueOpcode::LoadSharedU32:
		case ValueOpcode::LoadSharedU32x2:
		case ValueOpcode::LoadSharedU32x3:
		case ValueOpcode::LoadSharedU32x4:
		case ValueOpcode::WriteSharedU8:
		case ValueOpcode::WriteSharedU16:
		case ValueOpcode::WriteSharedU32:
		case ValueOpcode::WriteSharedU32x2:
		case ValueOpcode::WriteSharedU32x3:
		case ValueOpcode::WriteSharedU32x4:
		case ValueOpcode::SharedAtomicFMin32:
		case ValueOpcode::SharedAtomicFMax32:
		case ValueOpcode::SharedAtomicSwap32:
		case ValueOpcode::SharedAtomicIAdd32:
		case ValueOpcode::SharedAtomicIAdd64:
		case ValueOpcode::SharedAtomicISub32:
		case ValueOpcode::SharedAtomicInc32:
		case ValueOpcode::SharedAtomicDec32:
		case ValueOpcode::SharedAtomicSMin32:
		case ValueOpcode::SharedAtomicUMin32:
		case ValueOpcode::SharedAtomicSMax32:
		case ValueOpcode::SharedAtomicUMax32:
		case ValueOpcode::SharedAtomicUMax64:
		case ValueOpcode::SharedAtomicCmpSwap32:
		case ValueOpcode::SharedAtomicCmpSwap64:
		case ValueOpcode::SharedAtomicAnd32:
		case ValueOpcode::SharedAtomicOr32:
		case ValueOpcode::SharedAtomicOr64:
		case ValueOpcode::SharedAtomicXor32:
		case ValueOpcode::SharedAtomicMaskedOr32:
		case ValueOpcode::SetAttribute:
		case ValueOpcode::GetTessellationAttribute:
		case ValueOpcode::SetTessellationAttribute:
		case ValueOpcode::RayQueryInitialize:
		case ValueOpcode::BvhStack:
			first_guarded = 0u;
			return true;
		default: return false;
	}
}

ObsMask OperandObsMask(const Inst& u, ObsMask u_obs, size_t arg_idx,
                       std::span<const MemoryInfo> memory_info) {
	if (u_obs.kind == ObsKind::Bottom) {
		return {ObsKind::Bottom, {}};
	}
	if (IsSelectOpcode(u.GetOpcode())) {
		if (arg_idx == 1u) return MeetMask(u_obs, u.Arg(0));
		if (arg_idx == 2u) return MeetNotMask(u_obs, u.Arg(0));
		return u_obs;
	}
	if (IsLaneLocalMaskTransparent(u.GetOpcode())) {
		return u_obs;
	}
	size_t first_guarded = 0u;
	size_t exec_idx      = 0u;
	if (PredicatedExecRange(u, memory_info, first_guarded, exec_idx)) {
		// Any live predicated memory/image/BVH op executes on all lanes where its own
		// exec_idx predicate is true (even if its result is only consumed under a narrower mask).
		if (arg_idx == exec_idx) return {ObsKind::Top, {}};
		if (arg_idx >= first_guarded && arg_idx < exec_idx) {
			return MakeObsMask(u.Arg(exec_idx));
		}
		return {ObsKind::Top, {}};
	}
	return {ObsKind::Top, {}};
}

} // namespace

bool SimplifyLaneMasks(const Program& program) {
	const auto&                       blocks      = program.blocks;
	const std::span<const MemoryInfo> memory_info = program.memory_info;
	const size_t                      n           = blocks.size();
	if (n == 0u) {
		return false;
	}
	bool has_select = false;
	for (const auto* block: blocks) {
		if (block == nullptr || block->terminator.kind == CFG::TerminatorKind::IndirectBranch) {
			return false;
		}
		if (!has_select) {
			for (const auto& inst: *block) {
				if (IsSelectOpcode(inst.GetOpcode())) {
					has_select = true;
					break;
				}
			}
		}
	}
	if (!has_select) {
		return false;
	}

	std::unordered_map<const Block*, size_t> block_index;
	block_index.reserve(n);
	for (size_t i = 0; i < n; ++i) {
		block_index.emplace(blocks[i], i);
	}

	const size_t          words = (n + 63u) / 64u;
	std::vector<bool>     reachable(n, false);
	std::vector<uint64_t> dom(n * words, 0u);
	reachable[0] = true;
	dom[0]       = 1u;

	std::vector<uint64_t> intersected(words);
	bool                  dom_changed = true;
	while (dom_changed) {
		dom_changed = false;
		for (size_t i = 1; i < n; ++i) {
			const auto* block    = blocks[i];
			bool        has_pred = false;
			for (const auto* pred: block->ImmPredecessors()) {
				const auto found = block_index.find(pred);
				if (found == block_index.end()) {
					continue;
				}
				const size_t p = found->second;
				if (!reachable[p]) {
					continue;
				}
				if (!has_pred) {
					std::copy_n(&dom[p * words], words, intersected.data());
					has_pred = true;
				} else {
					for (size_t w = 0; w < words; ++w) {
						intersected[w] &= dom[p * words + w];
					}
				}
			}
			if (!has_pred) {
				continue;
			}
			intersected[i / 64u] |= uint64_t {1} << (i % 64u);
			if (!reachable[i] ||
			    !std::equal(intersected.begin(), intersected.end(), &dom[i * words])) {
				reachable[i] = true;
				std::copy(intersected.begin(), intersected.end(), &dom[i * words]);
				dom_changed = true;
			}
		}
	}

	const auto dominates_block = [&](size_t a, size_t b) {
		return reachable[a] && reachable[b] &&
		       ((dom[b * words + (a / 64u)] >> (a % 64u)) & 1u) != 0u;
	};

	std::unordered_map<const Inst*, uint32_t> inst_id;
	std::unordered_map<const Inst*, uint32_t> inst_pos;
	size_t                                    total_insts = 0u;
	for (size_t i = 0; i < n; ++i) {
		if (reachable[i]) {
			total_insts += blocks[i]->Instructions().size();
		}
	}
	inst_id.reserve(total_insts);
	inst_pos.reserve(total_insts);
	uint32_t next_id = 0u;
	for (size_t i = 0; i < n; ++i) {
		if (!reachable[i]) {
			continue;
		}
		uint32_t pos = 0u;
		for (const auto& inst: *blocks[i]) {
			inst_id.emplace(&inst, next_id++);
			inst_pos.emplace(&inst, pos++);
		}
	}

	const auto dominates_value = [&](Value mask, const Inst* dst) {
		mask = mask.Resolve();
		if (mask.IsImmediate()) {
			return true;
		}
		const auto* mi = mask.TryInstruction();
		if (mi == nullptr || mi->Parent() == nullptr || dst == nullptr || dst->Parent() == nullptr) {
			return false;
		}
		const auto m_found = block_index.find(mi->Parent());
		const auto d_found = block_index.find(dst->Parent());
		if (m_found == block_index.end() || d_found == block_index.end()) {
			return false;
		}
		const size_t mb = m_found->second;
		const size_t db = d_found->second;
		if (!reachable[mb] || !reachable[db]) {
			return false;
		}
		if (dst->GetOpcode() == ValueOpcode::Phi) {
			return mb != db && dominates_block(mb, db);
		}
		if (mb != db) {
			return dominates_block(mb, db);
		}
		const auto mp = inst_pos.find(mi);
		const auto dp = inst_pos.find(dst);
		return mp != inst_pos.end() && dp != inst_pos.end() && mp->second < dp->second;
	};

	std::vector<ObsMask>      obs(next_id);
	std::vector<uint8_t>      in_queue(next_id, 0u);
	std::vector<const Inst*>  worklist;
	worklist.reserve(next_id);

	const auto propagate = [&](const Inst* dst, ObsMask contrib) {
		if (dst == nullptr || dst->Parent() == nullptr || contrib.kind == ObsKind::Bottom) {
			return;
		}
		const auto found = inst_id.find(dst);
		if (found == inst_id.end()) {
			return;
		}
		const uint32_t id = found->second;
		if (contrib.kind == ObsKind::Mask && !dominates_value(contrib.mask, dst)) {
			contrib = {ObsKind::Top, {}};
		}
		const auto joined = JoinObs(obs[id], contrib);
		if (!(joined == obs[id])) {
			obs[id] = joined;
			if (!in_queue[id]) {
				in_queue[id] = 1u;
				worklist.push_back(dst);
			}
		}
	};

	for (size_t i = 0; i < n; ++i) {
		if (!reachable[i]) {
			continue;
		}
		for (const auto& inst: *blocks[i]) {
			const bool external_or_unreachable_use = std::ranges::any_of(
			    inst.Uses(), [&](const Use& use) {
				    const auto* parent = use.user->Parent();
				    if (parent == nullptr) {
					    return true;
				    }
				    const auto found = block_index.find(parent);
				    return found == block_index.end() || !reachable[found->second];
			    });
			if (inst.MayHaveSideEffects() || external_or_unreachable_use) {
				propagate(&inst, {ObsKind::Top, {}});
			}
		}
	}

	while (!worklist.empty()) {
		const auto* u  = worklist.back();
		worklist.pop_back();
		const uint32_t id = inst_id.at(u);
		in_queue[id]      = 0u;
		const auto u_obs  = obs[id];
		for (size_t k = 0; k < u->NumArgs(); ++k) {
			const auto  arg_mask = OperandObsMask(*u, u_obs, k, memory_info);
			const auto* arg_inst = u->Arg(k).Resolve().TryInstruction();
			if (arg_inst != nullptr) {
				propagate(arg_inst, arg_mask);
			}
		}
	}

	std::vector<std::tuple<Inst*, size_t, Value>> rewrites;
	for (size_t i = 0; i < n; ++i) {
		if (!reachable[i]) {
			continue;
		}
		for (auto& u: *blocks[i]) {
			const auto u_obs = obs[inst_id.at(&u)];
			if (u_obs.kind == ObsKind::Bottom || u.GetOpcode() == ValueOpcode::Identity ||
			    u.GetOpcode() == ValueOpcode::Void) {
				continue;
			}
			for (size_t k = 0; k < u.NumArgs(); ++k) {
				const auto use_mask = OperandObsMask(u, u_obs, k, memory_info);
				if (use_mask.kind != ObsKind::Mask) {
					continue;
				}
				const Value original = u.Arg(k).Resolve();
				Value       cur      = original;
				for (uint32_t depth = 0; depth < 256u; ++depth) {
					const auto* sel = cur.TryInstruction();
					if (sel == nullptr || !IsSelectOpcode(sel->GetOpcode())) {
						break;
					}
					if (ImpliesU1(use_mask.mask, sel->Arg(0))) {
						cur = sel->Arg(1).Resolve();
					} else if (ImpliesNotU1(use_mask.mask, sel->Arg(0))) {
						cur = sel->Arg(2).Resolve();
					} else {
						break;
					}
				}
				if (cur != original) {
					rewrites.emplace_back(&u, k, cur);
				}
			}
		}
	}

	for (const auto& [user, arg_idx, replacement]: rewrites) {
		user->SetArg(arg_idx, replacement);
	}
	return !rewrites.empty();
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
