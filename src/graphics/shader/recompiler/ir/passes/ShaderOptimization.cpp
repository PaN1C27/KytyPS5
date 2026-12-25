#include "graphics/shader/recompiler/ir/passes/ShaderOptimization.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

constexpr uint32_t InvalidIndex = UINT32_MAX;

// Builds Reverse Post-Order over reachable blocks and Cooper-Harvey-Kennedy
// immediate dominators (indexed in RPO order).
struct DomTree {
	std::vector<Block*>                rpo_blocks;
	std::unordered_map<const Block*, uint32_t> rpo_index;
	std::vector<uint32_t>              idom;
	std::vector<std::vector<uint32_t>> children;
};

DomTree BuildDomTree(const BlockList& blocks) {
	DomTree tree;
	if (blocks.empty()) return tree;

	// Iterative DFS to compute post-order without risking host stack overflow.
	std::unordered_set<const Block*> visited;
	visited.reserve(blocks.size());
	struct Frame {
		Block* block;
		size_t next_succ;
	};
	std::vector<Frame> stack;
	std::vector<Block*> post_order;
	post_order.reserve(blocks.size());
	visited.insert(blocks.front());
	stack.push_back({blocks.front(), 0u});
	while (!stack.empty()) {
		auto& top   = stack.back();
		const auto succs = top.block->ImmSuccessors();
		if (top.next_succ < succs.size()) {
			Block* succ = succs[top.next_succ++];
			if (succ != nullptr && visited.insert(succ).second) {
				stack.push_back({succ, 0u});
			}
		} else {
			post_order.push_back(top.block);
			stack.pop_back();
		}
	}

	const auto n = static_cast<uint32_t>(post_order.size());
	tree.rpo_blocks.resize(n);
	tree.rpo_index.reserve(n);
	for (uint32_t i = 0; i < n; ++i) {
		Block* b            = post_order[n - 1u - i];
		tree.rpo_blocks[i]  = b;
		tree.rpo_index[b]   = i;
	}

	tree.idom.assign(n, InvalidIndex);
	tree.idom[0] = 0u;
	const auto intersect = [&](uint32_t b1, uint32_t b2) {
		while (b1 != b2) {
			while (b1 > b2) b1 = tree.idom[b1];
			while (b2 > b1) b2 = tree.idom[b2];
		}
		return b1;
	};

	bool changed = true;
	while (changed) {
		changed = false;
		for (uint32_t b = 1u; b < n; ++b) {
			uint32_t new_idom = InvalidIndex;
			for (const Block* pred: tree.rpo_blocks[b]->ImmPredecessors()) {
				const auto it = tree.rpo_index.find(pred);
				if (it == tree.rpo_index.end()) continue;
				const uint32_t p = it->second;
				if (tree.idom[p] == InvalidIndex) continue;
				new_idom = new_idom == InvalidIndex ? p : intersect(p, new_idom);
			}
			if (new_idom != InvalidIndex && tree.idom[b] != new_idom) {
				tree.idom[b] = new_idom;
				changed      = true;
			}
		}
	}

	tree.children.resize(n);
	for (uint32_t b = 1u; b < n; ++b) {
		if (tree.idom[b] != InvalidIndex) {
			tree.children[tree.idom[b]].push_back(b);
		}
	}
	return tree;
}

// Post-dominator tree + control dependence for uniformity analysis.
struct ControlDependence {
	std::unordered_map<const Block*, uint32_t> block_index;
	std::vector<std::vector<uint32_t>>         dependents; // branch block -> dependent blocks
	std::vector<bool>                          reaches_exit;
};

ControlDependence BuildControlDependence(const BlockList& blocks) {
	ControlDependence cd;
	const auto        n = static_cast<uint32_t>(blocks.size());
	cd.block_index.reserve(n);
	for (uint32_t i = 0; i < n; ++i) cd.block_index.emplace(blocks[i], i);
	cd.dependents.resize(n);
	cd.reaches_exit.assign(n, false);
	if (n == 0u) return cd;

	// Build reverse CFG with virtual exit node `n`.
	const uint32_t exit_node = n;
	std::vector<std::vector<uint32_t>> rev_succs(n + 1u);
	std::vector<std::vector<uint32_t>> fwd_succs(n);
	for (uint32_t i = 0; i < n; ++i) {
		const auto succs = blocks[i]->ImmSuccessors();
		bool       has_any = false;
		for (const Block* s: succs) {
			const auto it = cd.block_index.find(s);
			if (it == cd.block_index.end()) continue;
			fwd_succs[i].push_back(it->second);
			rev_succs[it->second].push_back(i);
			has_any = true;
		}
		if (!has_any || blocks[i]->terminator.kind == CFG::TerminatorKind::Return) {
			rev_succs[exit_node].push_back(i);
		}
	}

	// Reverse DFS from virtual exit_node to compute post-order on reverse CFG.
	std::vector<bool>     visited(n + 1u, false);
	std::vector<uint32_t> post_order;
	post_order.reserve(n + 1u);
	struct Frame {
		uint32_t node;
		size_t   next;
	};
	std::vector<Frame> stack;
	visited[exit_node] = true;
	stack.push_back({exit_node, 0u});
	while (!stack.empty()) {
		auto& top = stack.back();
		if (top.next < rev_succs[top.node].size()) {
			const uint32_t nxt = rev_succs[top.node][top.next++];
			if (!visited[nxt]) {
				visited[nxt] = true;
				stack.push_back({nxt, 0u});
			}
		} else {
			post_order.push_back(top.node);
			stack.pop_back();
		}
	}

	const auto rn = static_cast<uint32_t>(post_order.size());
	std::vector<uint32_t> rpo_nodes(rn);
	std::vector<uint32_t> rpo_pos(n + 1u, InvalidIndex);
	for (uint32_t i = 0; i < rn; ++i) {
		const uint32_t node = post_order[rn - 1u - i];
		rpo_nodes[i]        = node;
		rpo_pos[node]       = i;
		if (node < n) cd.reaches_exit[node] = true;
	}

	// Cooper-Harvey-Kennedy immediate post-dominators (in reverse-CFG RPO indices).
	std::vector<uint32_t> ipdom_rpo(rn, InvalidIndex);
	ipdom_rpo[0] = 0u; // exit_node
	const auto intersect = [&](uint32_t a, uint32_t b) {
		while (a != b) {
			while (a > b) a = ipdom_rpo[a];
			while (b > a) b = ipdom_rpo[b];
		}
		return a;
	};
	bool changed = true;
	while (changed) {
		changed = false;
		for (uint32_t r = 1u; r < rn; ++r) {
			const uint32_t node = rpo_nodes[r];
			uint32_t       best = InvalidIndex;
			// Forward successors of `node` are its predecessors in the reverse CFG.
			bool connects_exit = false;
			for (const uint32_t s: fwd_succs[node]) {
				const uint32_t sr = rpo_pos[s];
				if (sr == InvalidIndex || ipdom_rpo[sr] == InvalidIndex) continue;
				best = best == InvalidIndex ? sr : intersect(sr, best);
			}
			if (fwd_succs[node].empty() ||
			    blocks[node]->terminator.kind == CFG::TerminatorKind::Return) {
				connects_exit = true;
			}
			if (connects_exit) {
				best = best == InvalidIndex ? 0u : intersect(0u, best);
			}
			if (best != InvalidIndex && ipdom_rpo[r] != best) {
				ipdom_rpo[r] = best;
				changed      = true;
			}
		}
	}

	// Map ipdom back to original block indices (or exit_node).
	std::vector<uint32_t> ipdom(n + 1u, exit_node);
	for (uint32_t r = 1u; r < rn; ++r) {
		const uint32_t node = rpo_nodes[r];
		if (ipdom_rpo[r] != InvalidIndex) {
			ipdom[node] = rpo_nodes[ipdom_rpo[r]];
		}
	}

	// Control dependence: block Y is control-dependent on X iff there is an edge X -> S
	// such that Y post-dominates S and Y does not strictly post-dominate X.
	for (uint32_t x = 0; x < n; ++x) {
		if (!cd.reaches_exit[x]) continue;
		const uint32_t stop = ipdom[x];
		for (const uint32_t s: fwd_succs[x]) {
			if (!cd.reaches_exit[s]) continue;
			uint32_t runner = s;
			uint32_t steps  = 0u;
			while (runner != stop && runner < n && steps++ <= n) {
				cd.dependents[x].push_back(runner);
				const uint32_t next = ipdom[runner];
				if (next == runner) break;
				runner = next;
			}
		}
	}
	return cd;
}

bool IsBarrierOrSyncOp(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::Barrier:
		case ValueOpcode::StoreCompletion:
		case ValueOpcode::DataCacheInvalidate:
		case ValueOpcode::MeshAllocate: return true;
		default: return false;
	}
}

bool IsPureGvnOpcode(ValueOpcode op) {
	using Op = ValueOpcode;
	switch (op) {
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
		case Op::FPFract64: return true;
		default: return false;
	}
}

bool IsCommutativeBinaryOpcode(ValueOpcode op) {
	using Op = ValueOpcode;
	switch (op) {
		case Op::IAdd32:
		case Op::IAdd64:
		case Op::IMul32:
		case Op::SMulHi:
		case Op::UMulHi:
		case Op::BitwiseAnd32:
		case Op::BitwiseAnd64:
		case Op::BitwiseOr32:
		case Op::BitwiseXor32:
		case Op::SMin32:
		case Op::SMax32:
		case Op::UMin32:
		case Op::UMax32:
		case Op::IEqual32:
		case Op::IEqual64:
		case Op::INotEqual32:
		case Op::INotEqual64:
		case Op::LogicalAnd:
		case Op::LogicalOr:
		case Op::LogicalXor:
		case Op::FPAdd32:
		case Op::FPAdd64:
		case Op::FPMul32:
		case Op::FPMul64:
		case Op::FPMin32:
		case Op::FPMax32:
		case Op::FPMin64:
		case Op::FPMax64:
		case Op::FPOrdEqual32:
		case Op::FPOrdEqual64:
		case Op::FPUnordEqual32:
		case Op::FPUnordEqual64:
		case Op::FPOrdNotEqual32:
		case Op::FPOrdNotEqual64:
		case Op::FPUnordNotEqual32:
		case Op::FPUnordNotEqual64: return true;
		default: return false;
	}
}

struct ValueKey {
	uint8_t  kind = 0;
	uint64_t data = 0;

	bool operator==(const ValueKey&) const = default;
	auto operator<=>(const ValueKey&) const = default;
};

bool EncodeValueKey(Value value, ValueKey& out) {
	value = value.Resolve();
	if (value.IsEmpty()) {
		out = {0u, 0u};
		return true;
	}
	if (const auto* inst = value.TryInstruction()) {
		out = {1u, reinterpret_cast<uintptr_t>(inst)};
		return true;
	}
	if (!value.IsImmediate()) return false;
	const auto t = value.GetType();
	out.kind     = static_cast<uint8_t>(2u + static_cast<uint8_t>(t));
	switch (t) {
		case Type::U1: out.data = value.U1() ? 1u : 0u; return true;
		case Type::U8: out.data = value.U8(); return true;
		case Type::U16: out.data = value.U16(); return true;
		case Type::U32: out.data = value.U32(); return true;
		case Type::U64: out.data = value.U64(); return true;
		case Type::F16: out.data = value.F16Bits(); return true;
		case Type::F32: out.data = std::bit_cast<uint32_t>(value.F32Value()); return true;
		case Type::ScalarReg: out.data = static_cast<uint32_t>(value.ScalarRegister()); return true;
		case Type::VectorReg: out.data = static_cast<uint32_t>(value.VectorRegister()); return true;
		default: return false;
	}
}

struct GvnKey {
	ValueOpcode              op       = ValueOpcode::Void;
	uint8_t                  num_args = 0;
	uint32_t                 epoch    = 0;
	uint64_t                 flags    = 0;
	std::array<ValueKey, 4>  args {};

	bool operator==(const GvnKey&) const = default;
};

struct GvnKeyHash {
	size_t operator()(const GvnKey& k) const noexcept {
		uint64_t h = static_cast<uint64_t>(k.op) * 0x9e3779b97f4a7c15ull;
		const auto mix = [&](uint64_t v) {
			h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
		};
		mix(k.num_args);
		mix(k.epoch);
		mix(k.flags);
		for (uint8_t i = 0; i < k.num_args; ++i) {
			mix((static_cast<uint64_t>(k.args[i].kind) << 56u) ^ k.args[i].data);
		}
		return static_cast<size_t>(h);
	}
};

bool ProgramHasDataCacheInvalidate(const Program& program) {
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == ValueOpcode::DataCacheInvalidate) return true;
		}
	}
	return false;
}

enum class UniformKind : uint8_t { Never, Always, IfArg0, IfArg1, IfAllArgs, Phi };

UniformKind ClassifyUniformInst(const Program& program, const Inst& inst, UniformScope scope,
                                bool has_dcache_inv, bool conservative_mem) {
	using Op = ValueOpcode;
	const auto op = inst.GetOpcode();
	switch (op) {
		case Op::GetUserData:
		case Op::GetShaderBase:
		case Op::GetDispatchThreadExtent:
		case Op::MeshDrawParameter:
		case Op::TessellationBase:
		case Op::GetSrtResource: return UniformKind::Always;
		case Op::Ballot:
		case Op::SubgroupReduceU32:
		case Op::SubgroupReduceF32:
		case Op::DataAppend:
		case Op::DataConsume:
			return scope == UniformScope::Wave ? UniformKind::Always : UniformKind::Never;
		case Op::ReadFirstLane:
			return scope == UniformScope::Wave
			           ? UniformKind::Always
			           : (inst.NumArgs() >= 1u ? UniformKind::IfArg0 : UniformKind::Never);
		case Op::SubgroupAny:
		case Op::SubgroupAll:
		case Op::ConditionRef:
			return scope == UniformScope::Wave ? UniformKind::Always : UniformKind::IfAllArgs;
		case Op::ReadConstBuffer: {
			if (!conservative_mem) return UniformKind::IfAllArgs;
			if (has_dcache_inv || program.has_address_writes || program.has_indirect_buffer_writes)
				return UniformKind::Never;
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (idx >= program.memory_info.size()) return UniformKind::Never;
			const auto& mem = program.memory_info[idx];
			if (mem.kind == ResourceKind::IndirectBuffer || mem.coherent) return UniformKind::Never;
			if (mem.resource >= program.info.buffers.size() ||
			    program.info.buffers[mem.resource].written) {
				return UniformKind::Never;
			}
			return UniformKind::IfAllArgs;
		}
		case Op::GetBuiltin: {
			if (inst.NumArgs() < 1u) return UniformKind::Never;
			const auto kind = inst.Arg(0).Resolve();
			if (!kind.IsImmediate() || kind.GetType() != Type::U32) return UniformKind::Never;
			if (kind.U32() == static_cast<uint32_t>(StageInputKind::NumWorkgroups)) {
				return UniformKind::Always;
			}
			if (kind.U32() == static_cast<uint32_t>(StageInputKind::WorkgroupId) &&
			    scope != UniformScope::Dispatch) {
				return UniformKind::Always;
			}
			return UniformKind::Never;
		}
		case Op::ReadLane:
			if (scope == UniformScope::Wave) {
				return inst.NumArgs() >= 2u ? UniformKind::IfArg1 : UniformKind::Never;
			}
			return inst.NumArgs() >= 1u ? UniformKind::IfArg0 : UniformKind::Never;
		case Op::Phi:
			return inst.NumArgs() > 0u ? UniformKind::Phi : UniformKind::Never;
		case Op::Identity:
		case Op::UndefU1:
		case Op::UndefU32:
		case Op::GetBufferResource:
		case Op::GetBufferResourceIndex:
		case Op::GetAddressResource:
		case Op::GetImageResource:
		case Op::GetSamplerResource:
		case Op::MakeImageAddress:
		case Op::ReadConst: return UniformKind::IfAllArgs;
		default: return IsPureGvnOpcode(op) ? UniformKind::IfAllArgs : UniformKind::Never;
	}
}

Inst* MatchBallotWord(Value v, uint32_t expected_word) {
	v = v.Resolve();
	auto* ext = v.TryInstruction();
	if (ext == nullptr || ext->GetOpcode() != ValueOpcode::CompositeExtractU32x4) return nullptr;
	const auto idx = ext->Arg(1).Resolve();
	if (!idx.IsImmediate() || idx.GetType() != Type::U32 || idx.U32() != expected_word) {
		return nullptr;
	}
	auto* ballot = ext->Arg(0).Resolve().TryInstruction();
	if (ballot == nullptr || ballot->GetOpcode() != ValueOpcode::Ballot) return nullptr;
	return ballot;
}

bool IsZeroU32(Value v) {
	v = v.Resolve();
	return v.IsImmediate() && v.GetType() == Type::U32 && v.U32() == 0u;
}

bool IsZeroU64(Value v) {
	v = v.Resolve();
	return v.IsImmediate() && v.GetType() == Type::U64 && v.U64() == 0u;
}

} // namespace

bool RunDominatorFactsAndGvn(Program& program) {
	if (program.dispatcher_fallback || program.blocks.empty()) {
		return false;
	}
	size_t total_insts = 0u;
	for (const auto* block: program.blocks) {
		total_insts += block->Instructions().size();
	}
	const bool block_local_gvn = total_insts > 4000u;
	const auto dom          = BuildDomTree(program.blocks);
	if (dom.rpo_blocks.empty()) return false;
	const auto wave_uniform = ComputeWaveUniformity(program, true);
	const auto is_wave_uniform = [&](Value v) {
		v = v.Resolve();
		const auto* d = v.TryInstruction();
		return d == nullptr || wave_uniform.contains(d);
	};

	bool changed = false;
	std::unordered_map<const Inst*, bool>   facts;
	std::vector<const Inst*>                fact_log;
	std::unordered_map<GvnKey, Inst*, GvnKeyHash> gvn;
	std::vector<GvnKey>                     gvn_log;

	const auto record_fact = [&](auto&& self, Value v, bool val, uint32_t depth) -> void {
		if (depth >= 8u) return;
		v = v.Resolve();
		const auto* inst = v.TryInstruction();
		if (inst == nullptr) return;
		if (facts.try_emplace(inst, val).second) {
			fact_log.push_back(inst);
		}
		const auto op = inst->GetOpcode();
		if (op == ValueOpcode::LogicalNot) {
			self(self, inst->Arg(0), !val, depth + 1u);
		} else if (op == ValueOpcode::LogicalAnd && val) {
			self(self, inst->Arg(0), true, depth + 1u);
			self(self, inst->Arg(1), true, depth + 1u);
		} else if (op == ValueOpcode::LogicalOr && !val) {
			self(self, inst->Arg(0), false, depth + 1u);
			self(self, inst->Arg(1), false, depth + 1u);
		} else if (op == ValueOpcode::ConditionRef) {
			const auto kind = inst->Flags<CFG::BranchCondition>();
			if (kind == CFG::BranchCondition::ScalarInstruction || is_wave_uniform(inst->Arg(0))) {
				self(self, inst->Arg(0), val, depth + 1u);
			} else if ((kind == CFG::BranchCondition::ExecZero ||
			            kind == CFG::BranchCondition::VccZero ||
			            kind == CFG::BranchCondition::SccZero) &&
			           val) {
				// all(arg0) == true implies arg0 == true on every lane.
				self(self, inst->Arg(0), true, depth + 1u);
			} else if ((kind == CFG::BranchCondition::ExecNonZero ||
			            kind == CFG::BranchCondition::VccNonZero ||
			            kind == CFG::BranchCondition::SccNonZero) &&
			           !val) {
				// any(arg0) == false implies arg0 == false on every lane.
				self(self, inst->Arg(0), false, depth + 1u);
			}
		} else if (op == ValueOpcode::SubgroupAll && (val || is_wave_uniform(inst->Arg(0)))) {
			self(self, inst->Arg(0), val, depth + 1u);
		} else if (op == ValueOpcode::SubgroupAny && (!val || is_wave_uniform(inst->Arg(0)))) {
			self(self, inst->Arg(0), val, depth + 1u);
		}
	};

	uint32_t next_epoch = 1u;
	const auto visit = [&](auto&& self, uint32_t node, uint32_t epoch) -> void {
		const size_t fact_mark = fact_log.size();
		const size_t gvn_mark  = gvn_log.size();
		if (block_local_gvn) {
			gvn.clear();
			gvn_log.clear();
		}

		Block* block = dom.rpo_blocks[node];
		if (node != 0u) {
			const uint32_t parent_idx = dom.idom[node];
			const Block*   parent     = dom.rpo_blocks[parent_idx];
			const auto&    term       = parent->terminator;
			if (term.kind == CFG::TerminatorKind::ConditionalBranch &&
			    term.true_block != term.false_block &&
			    block->ImmPredecessors().size() == 1u &&
			    (block == term.true_block || block == term.false_block)) {
				const bool holds = block == term.true_block;
				record_fact(record_fact, parent->Condition(), holds, 0u);
			}
		}

		uint32_t cur_epoch = epoch;
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (op == ValueOpcode::Identity || op == ValueOpcode::Void || op == ValueOpcode::Phi) {
				continue;
			}
			if (IsBarrierOrSyncOp(op)) {
				cur_epoch = ++next_epoch;
				if (block_local_gvn) gvn.clear();
				continue;
			}

			// Substitute known U1 facts into operands.
			const size_t argc = inst.NumArgs();
			for (size_t i = 0; i < argc; ++i) {
				const auto arg = inst.Arg(i).Resolve();
				if (arg.GetType() != Type::U1) continue;
				const auto* def = arg.TryInstruction();
				if (def == nullptr) continue;
				if (const auto it = facts.find(def); it != facts.end()) {
					inst.SetArg(i, Value(it->second));
					changed = true;
				}
			}

			// If this instruction itself is already proven true/false, fold it directly.
			if (inst.GetType() == Type::U1) {
				if (const auto it = facts.find(&inst); it != facts.end()) {
					inst.ReplaceUsesWith(Value(it->second));
					changed = true;
					continue;
				}
			}

			// Pure ALU GVN/CSE.
			if (IsPureGvnOpcode(op) && argc <= 4u) {
				GvnKey key;
				key.op       = op;
				key.num_args = static_cast<uint8_t>(argc);
				key.epoch    = cur_epoch;
				key.flags    = inst.Flags<uint64_t>();
				bool ok      = true;
				for (size_t i = 0; i < argc; ++i) {
					if (!EncodeValueKey(inst.Arg(i), key.args[i])) {
						ok = false;
						break;
					}
				}
				if (ok) {
					if (argc == 2u && IsCommutativeBinaryOpcode(op) &&
					    key.args[1] < key.args[0]) {
						std::swap(key.args[0], key.args[1]);
					}
					const auto [it, inserted] = gvn.try_emplace(key, &inst);
					if (!inserted) {
						if (it->second != &inst && it->second->GetType() == inst.GetType()) {
							inst.ReplaceUsesWith(Value(it->second));
							changed = true;
						}
					} else if (!block_local_gvn) {
						gvn_log.push_back(key);
					}
				}
			}
		}

		for (const uint32_t child: dom.children[node]) {
			self(self, child, cur_epoch);
		}

		if (!block_local_gvn) {
			while (gvn_log.size() > gvn_mark) {
				gvn.erase(gvn_log.back());
				gvn_log.pop_back();
			}
		}
		while (fact_log.size() > fact_mark) {
			facts.erase(fact_log.back());
			fact_log.pop_back();
		}
	};

	visit(visit, 0u, 0u);
	return changed;
}

UniformityResult ComputeUniformity(const Program& program, UniformScope scope,
                                   bool conservative_mem) {
	UniformityResult result;
	if (program.dispatcher_fallback || program.blocks.empty()) {
		return result;
	}

	auto&       uniform        = result.uniform_insts;
	const auto& blocks         = program.blocks;
	const auto  n              = static_cast<uint32_t>(blocks.size());
	const auto  cd             = BuildControlDependence(blocks);
	const bool  has_dcache_inv = ProgramHasDataCacheInvalidate(program);

	struct Candidate {
		const Inst* inst;
		uint32_t    block_idx;
		UniformKind kind;
	};
	std::vector<Candidate> candidates;
	for (uint32_t b = 0; b < n; ++b) {
		for (const auto& inst: *blocks[b]) {
			const auto kind =
			    ClassifyUniformInst(program, inst, scope, has_dcache_inv, conservative_mem);
			if (kind != UniformKind::Never) {
				uniform.insert(&inst);
				if (kind != UniformKind::Always) {
					candidates.push_back({&inst, b, kind});
				}
			}
		}
	}

	const auto is_val_uniform = [&](Value v) {
		v = v.Resolve();
		const auto* def = v.TryInstruction();
		return def == nullptr || uniform.contains(def);
	};

	std::vector<bool> divergent_branch(n, false);
	std::vector<bool> non_uniform_block(n, false);

	bool changed = true;
	while (changed) {
		changed = false;

		std::fill(divergent_branch.begin(), divergent_branch.end(), false);
		std::fill(non_uniform_block.begin(), non_uniform_block.end(), false);
		for (uint32_t b = 0; b < n; ++b) {
			if (!cd.reaches_exit[b]) {
				non_uniform_block[b] = true;
			}
			const auto& term = blocks[b]->terminator;
			if (term.kind == CFG::TerminatorKind::ConditionalBranch) {
				if (!is_val_uniform(blocks[b]->Condition())) {
					divergent_branch[b] = true;
				}
			} else if (term.kind == CFG::TerminatorKind::IndirectBranch) {
				if (!is_val_uniform(blocks[b]->IndirectTarget())) {
					divergent_branch[b] = true;
				}
			}
		}

		// Propagate control dependence from divergent branches and non-uniform blocks.
		bool block_changed = true;
		while (block_changed) {
			block_changed = false;
			for (uint32_t b = 0; b < n; ++b) {
				if (!divergent_branch[b] && !non_uniform_block[b]) continue;
				for (const uint32_t dep: cd.dependents[b]) {
					if (!non_uniform_block[dep]) {
						non_uniform_block[dep] = true;
						block_changed          = true;
					}
				}
			}
		}

		// Prune instructions whose operands or Phi join predecessors became divergent.
		for (const auto& c: candidates) {
			if (!uniform.contains(c.inst)) continue;
			bool ok = true;
			if (c.kind == UniformKind::IfArg0) {
				ok = is_val_uniform(c.inst->Arg(0));
			} else if (c.kind == UniformKind::IfArg1) {
				ok = is_val_uniform(c.inst->Arg(1));
			} else {
				if (c.kind == UniformKind::Phi) {
					const auto preds = blocks[c.block_idx]->ImmPredecessors();
					if (preds.size() > 1u) {
						for (const Block* pred: preds) {
							const auto it = cd.block_index.find(pred);
							if (it == cd.block_index.end() ||
							    non_uniform_block[it->second] ||
							    divergent_branch[it->second]) {
								ok = false;
								break;
							}
						}
					}
				}
				if (ok) {
					for (size_t i = 0; i < c.inst->NumArgs(); ++i) {
						if (!is_val_uniform(c.inst->Arg(i))) {
							ok = false;
							break;
						}
					}
				}
			}
			if (!ok) {
				uniform.erase(c.inst);
				changed = true;
			}
		}
	}
	for (uint32_t b = 0; b < n; ++b) {
		if (non_uniform_block[b]) {
			result.non_uniform_blocks.insert(blocks[b]);
		}
	}
	return result;
}

std::unordered_set<const Inst*> ComputeWaveUniformity(const Program& program,
                                                      bool conservative_mem) {
	return ComputeUniformity(program, UniformScope::Wave, conservative_mem).uniform_insts;
}

bool OptimizeWaveOps(Program& program) {
	if (program.dispatcher_fallback || program.blocks.empty()) {
		return false;
	}
	const auto uniform    = ComputeWaveUniformity(program, true);
	const auto is_uniform = [&](Value v) {
		v = v.Resolve();
		const auto* def = v.TryInstruction();
		return def == nullptr || uniform.contains(def);
	};

	bool changed = false;

	// Pass 1: Fold wave-uniform ReadFirstLane / ReadLane / SubgroupAny / SubgroupAll.
	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (op == ValueOpcode::ReadFirstLane || op == ValueOpcode::ReadLane ||
			    op == ValueOpcode::SubgroupAny || op == ValueOpcode::SubgroupAll) {
				const auto src = inst.Arg(0).Resolve();
				if (is_uniform(src)) {
					inst.ReplaceUsesWith(src);
					changed = true;
				}
			}
		}
	}

	// Pass 2: Collapse Ballot zero-comparisons into SubgroupAny / SubgroupAll
	// inserted directly at the Ballot instruction's block and position.
	std::unordered_map<const Inst*, Value> any_votes;
	std::unordered_map<const Inst*, Value> all_zero_votes;
	const auto get_vote_at_ballot = [&](Inst* ballot, bool is_zero) -> Value {
		auto& cache = is_zero ? all_zero_votes : any_votes;
		if (const auto it = cache.find(ballot); it != cache.end()) {
			return it->second;
		}
		auto* bblock = ballot->Parent();
		const auto pos = std::find_if(bblock->begin(), bblock->end(),
		                              [&](const Inst& cand) { return &cand == ballot; });
		if (pos == bblock->end()) return {};
		const auto pred = ballot->Arg(0).Resolve();
		Value      result;
		if (!is_zero) {
			auto& vote = *bblock->PrependNewInst(pos, ValueOpcode::SubgroupAny, {pred});
			result     = Value(&vote);
		} else {
			if (const auto* not_inst = pred.TryInstruction();
			    not_inst != nullptr && not_inst->GetOpcode() == ValueOpcode::LogicalNot) {
				auto& vote =
				    *bblock->PrependNewInst(pos, ValueOpcode::SubgroupAll, {not_inst->Arg(0)});
				result = Value(&vote);
			} else {
				Value any_val;
				if (const auto ait = any_votes.find(ballot); ait != any_votes.end()) {
					any_val = ait->second;
				} else {
					auto& vote = *bblock->PrependNewInst(pos, ValueOpcode::SubgroupAny, {pred});
					any_val    = Value(&vote);
					any_votes.emplace(ballot, any_val);
				}
				auto& neg = *bblock->PrependNewInst(pos, ValueOpcode::LogicalNot, {any_val});
				result    = Value(&neg);
			}
		}
		cache.emplace(ballot, result);
		return result;
	};

	const auto match_pair_same_ballot = [](Value a, Value b) -> Inst* {
		Inst* b0 = MatchBallotWord(a, 0u);
		Inst* b1 = MatchBallotWord(b, 1u);
		if (b0 != nullptr && b0 == b1) return b0;
		b0 = MatchBallotWord(b, 0u);
		b1 = MatchBallotWord(a, 1u);
		if (b0 != nullptr && b0 == b1) return b0;
		return nullptr;
	};

	const auto match_word_cmp_zero = [](Value v, ValueOpcode cmp_op, uint32_t word) -> Inst* {
		v = v.Resolve();
		const auto* c = v.TryInstruction();
		if (c == nullptr || c->GetOpcode() != cmp_op) return nullptr;
		if (IsZeroU32(c->Arg(1))) return MatchBallotWord(c->Arg(0), word);
		if (IsZeroU32(c->Arg(0))) return MatchBallotWord(c->Arg(1), word);
		return nullptr;
	};

	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (program.wave_size == 32u) {
				if (op == ValueOpcode::INotEqual32 || op == ValueOpcode::IEqual32) {
					Inst* ballot = nullptr;
					if (IsZeroU32(inst.Arg(1))) {
						ballot = MatchBallotWord(inst.Arg(0), 0u);
					} else if (IsZeroU32(inst.Arg(0))) {
						ballot = MatchBallotWord(inst.Arg(1), 0u);
					}
					if (ballot != nullptr) {
						const auto vote =
						    get_vote_at_ballot(ballot, op == ValueOpcode::IEqual32);
						if (!vote.IsEmpty()) {
							inst.ReplaceUsesWith(vote);
							changed = true;
						}
					}
				}
			} else if (program.wave_size == 64u) {
				if (op == ValueOpcode::INotEqual32 || op == ValueOpcode::IEqual32) {
					Value other;
					if (IsZeroU32(inst.Arg(1))) other = inst.Arg(0).Resolve();
					else if (IsZeroU32(inst.Arg(0))) other = inst.Arg(1).Resolve();
					if (const auto* or_inst = other.TryInstruction();
					    or_inst != nullptr && or_inst->GetOpcode() == ValueOpcode::BitwiseOr32) {
						if (Inst* ballot = match_pair_same_ballot(or_inst->Arg(0), or_inst->Arg(1))) {
							const auto vote =
							    get_vote_at_ballot(ballot, op == ValueOpcode::IEqual32);
							if (!vote.IsEmpty()) {
								inst.ReplaceUsesWith(vote);
								changed = true;
							}
						}
					}
				} else if (op == ValueOpcode::INotEqual64 || op == ValueOpcode::IEqual64) {
					Value other;
					if (IsZeroU64(inst.Arg(1))) other = inst.Arg(0).Resolve();
					else if (IsZeroU64(inst.Arg(0))) other = inst.Arg(1).Resolve();
					if (const auto* pack = other.TryInstruction();
					    pack != nullptr && pack->GetOpcode() == ValueOpcode::CompositeConstructU64) {
						if (Inst* ballot = match_pair_same_ballot(pack->Arg(0), pack->Arg(1))) {
							const auto vote =
							    get_vote_at_ballot(ballot, op == ValueOpcode::IEqual64);
							if (!vote.IsEmpty()) {
								inst.ReplaceUsesWith(vote);
								changed = true;
							}
						}
					}
				} else if (op == ValueOpcode::LogicalOr) {
					Inst* b0 = match_word_cmp_zero(inst.Arg(0), ValueOpcode::INotEqual32, 0u);
					Inst* b1 = match_word_cmp_zero(inst.Arg(1), ValueOpcode::INotEqual32, 1u);
					if (b0 == nullptr || b0 != b1) {
						b0 = match_word_cmp_zero(inst.Arg(1), ValueOpcode::INotEqual32, 0u);
						b1 = match_word_cmp_zero(inst.Arg(0), ValueOpcode::INotEqual32, 1u);
					}
					if (b0 != nullptr && b0 == b1) {
						const auto vote = get_vote_at_ballot(b0, false);
						if (!vote.IsEmpty()) {
							inst.ReplaceUsesWith(vote);
							changed = true;
						}
					}
				} else if (op == ValueOpcode::LogicalAnd) {
					Inst* b0 = match_word_cmp_zero(inst.Arg(0), ValueOpcode::IEqual32, 0u);
					Inst* b1 = match_word_cmp_zero(inst.Arg(1), ValueOpcode::IEqual32, 1u);
					if (b0 == nullptr || b0 != b1) {
						b0 = match_word_cmp_zero(inst.Arg(1), ValueOpcode::IEqual32, 0u);
						b1 = match_word_cmp_zero(inst.Arg(0), ValueOpcode::IEqual32, 1u);
					}
					if (b0 != nullptr && b0 == b1) {
						const auto vote = get_vote_at_ballot(b0, true);
						if (!vote.IsEmpty()) {
							inst.ReplaceUsesWith(vote);
							changed = true;
						}
					}
				}
			}
		}
	}

	return changed;
}

bool WidenContiguousBufferLoads(Program& program) {
	if (program.blocks.empty()) return false;

	struct LoadGroupKey {
		uint32_t                epoch = 0;
		ResourceKind            kind  = ResourceKind::None;
		uint32_t                resource = 0;
		uint32_t                secondary_offset = 0;
		bool                    idxen = false;
		bool                    offen = false;
		bool                    address_is_full = false;
		std::array<ValueKey, 5> args {};

		bool operator==(const LoadGroupKey&) const = default;
	};
	struct LoadGroupKeyHash {
		size_t operator()(const LoadGroupKey& k) const noexcept {
			uint64_t h = static_cast<uint64_t>(k.epoch) * 0x9e3779b97f4a7c15ull;
			const auto mix = [&](uint64_t v) {
				h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
			};
			mix(static_cast<uint64_t>(k.kind));
			mix(k.resource);
			mix(k.secondary_offset);
			mix((uint64_t(k.idxen) << 2u) | (uint64_t(k.offen) << 1u) | uint64_t(k.address_is_full));
			for (const auto& a: k.args) {
				mix((static_cast<uint64_t>(a.kind) << 56u) ^ a.data);
			}
			return static_cast<size_t>(h);
		}
	};
	struct LoadCandidate {
		Block::iterator iter;
		Inst*           inst   = nullptr;
		uint32_t        order  = 0;
		uint32_t        offset = 0;
		uint32_t        mem_idx = 0;
		uint32_t        pc     = 0;
	};

	bool changed = false;
	for (auto* block: program.blocks) {
		uint32_t mem_epoch = 0u;
		uint32_t order     = 0u;
		std::unordered_map<LoadGroupKey, std::vector<LoadCandidate>, LoadGroupKeyHash> groups;
		std::vector<LoadGroupKey> group_order;

		for (auto it = block->begin(); it != block->end(); ++it, ++order) {
			Inst&      inst = *it;
			const auto op   = inst.GetOpcode();
			if (op == ValueOpcode::Identity || op == ValueOpcode::Void) continue;

			const auto buf_acc  = BufferAccessOf(op);
			const auto sh_acc   = SharedAccessOf(op);
			const auto addr_acc = AddressOpcodeInfoOf(op).access;
			const auto img_acc  = ImageOpcodeInfoOf(op).access;
			if (buf_acc == BufferAccess::Write || buf_acc == BufferAccess::Atomic ||
			    sh_acc == SharedAccess::Write || sh_acc == SharedAccess::ReadWrite ||
			    sh_acc == SharedAccess::Atomic || sh_acc == SharedAccess::Append ||
			    sh_acc == SharedAccess::Consume || addr_acc == AddressAccess::Write ||
			    img_acc == ImageAccess::Write || img_acc == ImageAccess::Atomic ||
			    IsBarrierOrSyncOp(op)) {
				++mem_epoch;
				continue;
			}

			if (op != ValueOpcode::LoadBufferU32 || !inst.HasUses()) continue;
			const auto flags = inst.Flags<MemoryFlags>();
			if (flags.index >= program.memory_info.size()) continue;
			const auto& mem = program.memory_info[flags.index];
			if (mem.planning_only || mem.formatted || mem.typed || mem.coherent ||
			    mem.data_bits != 32u || mem.data_dwords != 1u || mem.component_count != 1u ||
			    mem.component_index != 0u) {
				continue;
			}
			if (mem.kind == ResourceKind::Buffer) {
				if (mem.resource >= program.info.buffers.size()) continue;
				const auto& buf = program.info.buffers[mem.resource];
				// Skip swizzled buffers and dynamic indirect roots (children may vary).
				if ((buf.packed_stride & (1u << 14u)) != 0u ||
				    buf.indirect_root == mem.resource) {
					continue;
				}
			} else if (mem.kind == ResourceKind::IndirectBuffer) {
				if (!mem.SupportsIndirectBufferLoad(ValueOpcode::LoadBufferU32x2)) continue;
			} else {
				continue;
			}

			LoadGroupKey key;
			key.epoch            = mem_epoch;
			key.kind             = mem.kind;
			key.resource         = mem.resource;
			key.secondary_offset = mem.secondary_offset;
			key.idxen            = mem.idxen;
			key.offen            = mem.offen;
			key.address_is_full  = mem.address_is_full;
			bool ok              = true;
			for (size_t i = 0; i < 5u; ++i) {
				if (!EncodeValueKey(inst.Arg(i), key.args[i])) {
					ok = false;
					break;
				}
			}
			if (!ok) continue;
			auto& bucket = groups[key];
			if (bucket.empty()) group_order.push_back(key);
			bucket.push_back({it, &inst, order, mem.offset, flags.index, flags.pc});
		}

		for (const auto& key: group_order) {
			auto& cands = groups[key];
			if (cands.size() < 2u) continue;
			std::sort(cands.begin(), cands.end(), [](const LoadCandidate& a, const LoadCandidate& b) {
				return a.offset != b.offset ? a.offset < b.offset : a.order < b.order;
			});

			// Deduplicate identical offsets (keep earliest in block order).
			std::vector<LoadCandidate> unique;
			unique.reserve(cands.size());
			for (const auto& c: cands) {
				if (!unique.empty() && unique.back().offset == c.offset) continue;
				unique.push_back(c);
			}

			size_t idx = 0u;
			while (idx + 1u < unique.size()) {
				size_t run = 1u;
				while (run < 4u && idx + run < unique.size()) {
					const uint64_t expected =
					    static_cast<uint64_t>(unique[idx].offset) + run * 4ull;
					if (expected > UINT32_MAX || unique[idx + run].offset != expected) {
						break;
					}
					++run;
				}
				if (run < 2u) {
					++idx;
					continue;
				}

				// Insert the widened load at the earliest instruction in this run.
				size_t earliest = idx;
				for (size_t j = 1u; j < run; ++j) {
					if (unique[idx + j].order < unique[earliest].order) {
						earliest = idx + j;
					}
				}
				const auto& base_cand  = unique[idx];
				const auto& place_cand = unique[earliest];

				MemoryInfo wide_mem      = program.memory_info[base_cand.mem_idx];
				wide_mem.offset          = base_cand.offset;
				wide_mem.data_dwords     = static_cast<uint32_t>(run);
				wide_mem.component_count = static_cast<uint32_t>(run);
				const auto new_mem_idx   = static_cast<uint32_t>(program.memory_info.size());
				program.memory_info.push_back(wide_mem);

				const ValueOpcode wide_op = run == 4u   ? ValueOpcode::LoadBufferU32x4
				                            : run == 3u ? ValueOpcode::LoadBufferU32x3
				                                        : ValueOpcode::LoadBufferU32x2;
				const ValueOpcode ext_op  = run == 4u   ? ValueOpcode::CompositeExtractU32x4
				                            : run == 3u ? ValueOpcode::CompositeExtractU32x3
				                                        : ValueOpcode::CompositeExtractU32x2;

				const MemoryFlags new_flags {new_mem_idx, base_cand.pc};
				uint64_t          flag_bits = 0u;
				std::memcpy(&flag_bits, &new_flags, sizeof(new_flags));

				const auto& src_inst = *base_cand.inst;
				auto wide_it         = block->PrependNewInst(
                    place_cand.iter, wide_op,
                    {src_inst.Arg(0), src_inst.Arg(1), src_inst.Arg(2), src_inst.Arg(3),
                     src_inst.Arg(4)},
                    flag_bits);

				for (size_t j = 0; j < run; ++j) {
					auto ext_it = block->PrependNewInst(place_cand.iter, ext_op,
					                                    {Value(&*wide_it), Value(static_cast<uint32_t>(j))});
					unique[idx + j].inst->ReplaceUsesWith(Value(&*ext_it));
				}
				changed = true;
				idx += run;
			}
		}
	}
	return changed;
}

bool CanonicalizePlainBranches(Program& program) {
	bool changed = false;
	for (auto* block: program.blocks) {
		if (block == nullptr ||
		    block->terminator.kind != CFG::TerminatorKind::ConditionalBranch ||
		    block->terminator.true_block == block->terminator.false_block) {
			continue;
		}
		Value cond      = block->Condition().Resolve();
		bool  unwrapped = false;
		for (uint32_t step = 0u; step < 64u; ++step) {
			auto* inst = cond.TryInstruction();
			if (inst == nullptr || inst->GetOpcode() != ValueOpcode::LogicalNot) {
				break;
			}
			cond = inst->Arg(0).Resolve();
			std::swap(block->terminator.true_block, block->terminator.false_block);
			unwrapped = true;
		}
		if (unwrapped) {
			block->SetCondition(cond);
			changed = true;
		}
	}
	return changed;
}

bool DeduplicatePixelValidMaskExportsAndBarriers(Program& program) {
	bool changed = false;
	const auto breaks_barrier = [](const Inst& inst) {
		const auto op = inst.GetOpcode();
		if (op == ValueOpcode::Void || op == ValueOpcode::Identity ||
		    op == ValueOpcode::Barrier) {
			return false;
		}
		if (inst.MayHaveSideEffects()) {
			return true;
		}
		if (BufferAccessOf(op) != BufferAccess::None || SharedAccessOf(op) != SharedAccess::None ||
		    AddressOpcodeInfoOf(op).access != AddressAccess::None ||
		    ImageOpcodeInfoOf(op).access != ImageAccess::None) {
			return true;
		}
		switch (op) {
			case ValueOpcode::ReadConstBuffer:
			case ValueOpcode::LoadDeviceAddressU32:
			case ValueOpcode::DataAppend:
			case ValueOpcode::DataConsume:
			case ValueOpcode::StoreCompletion:
			case ValueOpcode::DataCacheInvalidate:
			case ValueOpcode::Sendmsg:
			case ValueOpcode::MeshAllocate:
			case ValueOpcode::SetAttribute:
			case ValueOpcode::SetTessellationAttribute:
			case ValueOpcode::BvhIntersect:
			case ValueOpcode::Bvh8Intersect:
			case ValueOpcode::BvhStack:
			case ValueOpcode::RayQueryInitialize:
			case ValueOpcode::RayQueryProceed:
			case ValueOpcode::RayQueryConfirm:
			case ValueOpcode::RayQueryTrinityStart:
			case ValueOpcode::RayQueryTrinityStep: return true;
			default: return false;
		}
	};

	for (auto* block: program.blocks) {
		if (block == nullptr) continue;
		std::optional<Value> last_vm_exec;
		bool                 seen_barrier = false;
		for (auto& inst: *block) {
			const auto op = inst.GetOpcode();
			if (op == ValueOpcode::Void || op == ValueOpcode::Identity) {
				continue;
			}
			if (program.stage == ShaderType::Pixel && op == ValueOpcode::SetAttribute) {
				const auto exp_idx = inst.Flags<uint32_t>();
				if (exp_idx < program.export_info.size()) {
					const auto& exp = program.export_info[exp_idx];
					if (exp.vm) {
						const Value exec = inst.Arg(1).Resolve();
						const bool  null_only =
						    exp.kind == ExportTargetKind::Null || exp.en == 0u;
						if (null_only && last_vm_exec.has_value() && *last_vm_exec == exec) {
							inst.Invalidate();
							changed = true;
							continue;
						}
						last_vm_exec = exec;
					}
				}
			}
			if (op == ValueOpcode::Barrier) {
				if (seen_barrier) {
					inst.Invalidate();
					changed = true;
					continue;
				}
				seen_barrier = true;
			} else if (breaks_barrier(inst)) {
				seen_barrier = false;
			}
		}
	}
	return changed;
}

namespace {

bool SelectGatesEnabled() {
	static const bool enabled = [] {
		const char* env = std::getenv("KYTY_SHADER_SELECT_GATES");
		if (env == nullptr || env[0] == '\0') {
			return true;
		}
		std::string val(env);
		while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) {
			val.erase(val.begin());
		}
		while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) {
			val.pop_back();
		}
		for (char& ch: val) {
			ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		}
		return val != "0" && val != "off" && val != "false" && val != "no";
	}();
	return enabled;
}

bool IsSelectOpcode(ValueOpcode op) {
	return op == ValueOpcode::SelectU1 || op == ValueOpcode::SelectU32 ||
	       op == ValueOpcode::SelectF32 || op == ValueOpcode::SelectF64;
}

enum class SpeculativeKind : uint8_t { Fence, PassThrough, Movable };

struct SpeculativeInfo {
	SpeculativeKind kind   = SpeculativeKind::Fence;
	uint32_t        cost   = 0;
	bool            is_tex = false;
	bool            is_mem = false;
};

SpeculativeInfo ClassifySpeculativeOp(const Program& program, const Inst& inst) {
	using Op      = ValueOpcode;
	const auto op = inst.GetOpcode();
	switch (op) {
		case Op::Void:
		case Op::Identity:
		case Op::GetSrtResource:
		case Op::GetBufferResource:
		case Op::GetBufferResourceIndex:
		case Op::GetAddressResource:
		case Op::GetScratchResource:
		case Op::GetImageResource:
		case Op::GetSamplerResource:
		case Op::GetUserData:
		case Op::GetBuiltin:
		case Op::GetDispatchThreadExtent:
			return {SpeculativeKind::PassThrough, 0u, false, false};

		case Op::MakeImageAddress: return {SpeculativeKind::Movable, 0u, false, false};

		case Op::UDiv32:
		case Op::FPFma32:
		case Op::FPMad32:
		case Op::FPRecip32:
		case Op::FPRecipIFlag32:
		case Op::FPRecipSqrt32:
		case Op::FPSqrt:
		case Op::FPSin:
		case Op::FPCos:
		case Op::FPExp2:
		case Op::FPLog2:
		case Op::FPLdexp: return {SpeculativeKind::Movable, 2u, false, false};

		case Op::FPAdd32:
		case Op::FPSub32:
		case Op::FPMul32:
		case Op::FPMin32:
		case Op::FPMax32:
		case Op::FPMinTri32:
		case Op::FPMaxTri32:
		case Op::FPMedTri32:
		case Op::FPRoundEven32:
		case Op::FPFloor32:
		case Op::FPCeil32:
		case Op::FPTrunc32:
		case Op::FPFract32:
		case Op::FPIsNan32:
		case Op::FPCmpClass32:
		case Op::FPCmpClass16:
		case Op::FPOrdEqual32:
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
		case Op::ImageQueryDimensions: return {SpeculativeKind::Movable, 1u, false, false};

		case Op::ReadConst: return {SpeculativeKind::Movable, 2u, false, true};

		case Op::ReadConstBuffer: {
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (idx < program.memory_info.size() && !program.memory_info[idx].coherent) {
				return {SpeculativeKind::Movable, 2u, false, true};
			}
			return {SpeculativeKind::Fence, 0u, false, false};
		}

		case Op::LoadBufferU8:
		case Op::LoadBufferU16:
		case Op::LoadBufferU32:
		case Op::LoadBufferU32x2:
		case Op::LoadBufferU32x3:
		case Op::LoadBufferU32x4: {
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (idx < program.memory_info.size() && !program.memory_info[idx].coherent) {
				return {SpeculativeKind::Movable, 4u, false, true};
			}
			return {SpeculativeKind::Fence, 0u, false, false};
		}

		case Op::LoadAddressU8:
		case Op::LoadAddressU16:
		case Op::LoadAddressU32: {
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (idx < program.memory_info.size()) {
				const auto& mem = program.memory_info[idx];
				if (!mem.coherent && mem.kind != ResourceKind::Scratch &&
				    mem.kind != ResourceKind::FlatLocal) {
					return {SpeculativeKind::Movable, 4u, false, true};
				}
			}
			return {SpeculativeKind::Fence, 0u, false, false};
		}

		case Op::ImageRead: {
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (idx < program.memory_info.size() && !program.memory_info[idx].coherent) {
				return {SpeculativeKind::Movable, 8u, true, true};
			}
			return {SpeculativeKind::Fence, 0u, false, false};
		}

		case Op::ImageSampleRaw: {
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (idx < program.memory_info.size()) {
				const auto& mem = program.memory_info[idx];
				const bool  has_bias =
				    (mem.image_sample_flags & Decoder::ImageSampleFlagBias) != 0u;
				const bool explicit_lod =
				    program.stage != ShaderType::Pixel ||
				    (mem.image_sample_flags &
				     (Decoder::ImageSampleFlagDerivative | Decoder::ImageSampleFlagLod |
				      Decoder::ImageSampleFlagLevelZero | Decoder::ImageSampleFlagUnnormalized)) !=
				        0u;
				if (!mem.coherent && !has_bias && explicit_lod) {
					return {SpeculativeKind::Movable, 8u, true, true};
				}
			}
			return {SpeculativeKind::Fence, 0u, false, false};
		}

		case Op::ImageGatherRaw: {
			const auto idx = inst.Flags<MemoryFlags>().index;
			if (program.stage != ShaderType::Pixel && idx < program.memory_info.size() &&
			    !program.memory_info[idx].coherent) {
				return {SpeculativeKind::Movable, 8u, true, true};
			}
			return {SpeculativeKind::Fence, 0u, false, false};
		}

		default:
			if (IsPureGvnOpcode(op)) {
				return {SpeculativeKind::Movable, 1u, false, false};
			}
			return {SpeculativeKind::Fence, 0u, false, false};
	}
}

} // namespace

bool GuardExpensiveSelects(Program& program) {
	constexpr size_t   kMaxBlocksForGating = 2048u;
	constexpr size_t   kMaxGatesPerShader  = 16u;
	constexpr size_t   kMaxGroupSelects    = 16u;
	constexpr size_t   kMaxScanBack        = 192u;
	constexpr uint32_t kUniformMinCost     = 16u;
	constexpr size_t   kUniformMinInsts    = 10u;
	constexpr uint32_t kDynamicMinCost     = 24u;
	constexpr size_t   kDynamicMinInsts    = 18u;

	if (!SelectGatesEnabled() || program.dispatcher_fallback ||
	    program.stage != ShaderType::Compute || program.blocks.empty() ||
	    program.blocks.size() > kMaxBlocksForGating) {
		return false;
	}

	std::unordered_set<const Block*> continue_blocks;
	uint32_t                         next_block_id = 0u;
	for (const auto* block: program.blocks) {
		if (block == nullptr || block->terminator.kind == CFG::TerminatorKind::IndirectBranch) {
			return false;
		}
		if (block->id >= next_block_id) {
			next_block_id = block->id + 1u;
		}
		if (block->terminator.continue_block != nullptr) {
			continue_blocks.insert(block->terminator.continue_block);
		}
	}

	const auto           wave_uniform = ComputeWaveUniformity(program, true);
	std::vector<Block*>  orig_blocks(program.blocks.begin(), program.blocks.end());
	size_t               remaining = kMaxGatesPerShader;
	bool                 changed   = false;

	struct GateCandidate {
		Value                       condition;
		bool                        take_true       = true;
		bool                        dynamic_uniform = false;
		uint32_t                    cost            = 0;
		std::vector<Block::iterator> select_iters;
		std::vector<Block::iterator> moved_iters; // stored in reverse order during scan
	};

	for (Block* block: orig_blocks) {
		if (remaining == 0u) break;
		if (block->terminator.loop_header || continue_blocks.contains(block) ||
		    block->terminator.kind == CFG::TerminatorKind::Unsupported) {
			continue;
		}

		std::optional<GateCandidate> best;
		auto&                        insts = block->Instructions();
		for (auto it = insts.begin(); it != insts.end();) {
			if (!IsSelectOpcode(it->GetOpcode()) || !it->HasUses()) {
				++it;
				continue;
			}
			const Value cond      = it->Arg(0).Resolve();
			const auto* cond_inst = cond.TryInstruction();
			if (cond_inst == nullptr) {
				++it;
				continue;
			}

			std::vector<Block::iterator>     group;
			std::unordered_set<const Inst*>  group_set;
			auto                             end_it = it;
			while (end_it != insts.end() && group.size() < kMaxGroupSelects &&
			       IsSelectOpcode(end_it->GetOpcode()) && end_it->HasUses() &&
			       end_it->Arg(0).Resolve() == cond) {
				group.push_back(end_it);
				group_set.insert(&*end_it);
				++end_it;
			}

			bool group_ok = !group.empty();
			for (const auto& sel_it: group) {
				const Value t = sel_it->Arg(1).Resolve();
				const Value f = sel_it->Arg(2).Resolve();
				if (t.GetType() != sel_it->GetType() || f.GetType() != sel_it->GetType()) {
					group_ok = false;
					break;
				}
				if ((t.TryInstruction() != nullptr && group_set.contains(t.TryInstruction())) ||
				    (f.TryInstruction() != nullptr && group_set.contains(f.TryInstruction()))) {
					group_ok = false;
					break;
				}
			}

			if (group_ok) {
				const bool is_uniform      = wave_uniform.contains(cond_inst);
				const bool dynamic_uniform = !is_uniform;

				for (bool take_true: {true, false}) {
					std::unordered_map<const Inst*, size_t> needed;
					std::unordered_set<const Inst*>         bypass_set;
					for (const auto& sel_it: group) {
						const Value chosen = (take_true ? sel_it->Arg(1) : sel_it->Arg(2)).Resolve();
						const Value bypass = (take_true ? sel_it->Arg(2) : sel_it->Arg(1)).Resolve();
						if (const auto* src = chosen.TryInstruction(); src != nullptr) {
							++needed[src];
						}
						if (const auto* byp = bypass.TryInstruction(); byp != nullptr) {
							bypass_set.insert(byp);
						}
					}
					if (needed.empty()) {
						continue;
					}

					std::vector<Block::iterator> moved;
					uint32_t                     cost    = 0u;
					uint32_t                     tex_ops = 0u;
					uint32_t                     mem_ops = 0u;
					size_t                       scanned = 0u;
					auto                         walk    = it;
					while (walk != insts.begin() && scanned < kMaxScanBack) {
						--walk;
						++scanned;
						const Inst& cur  = *walk;
						const auto  info = ClassifySpeculativeOp(program, cur);
						if (info.kind == SpeculativeKind::Fence) {
							break;
						}
						if (info.kind == SpeculativeKind::PassThrough) {
							continue;
						}
						if (&cur == cond_inst || bypass_set.contains(&cur)) {
							continue;
						}
						const auto need_it = needed.find(&cur);
						if (need_it == needed.end() || need_it->second != cur.UseCount()) {
							continue;
						}
						moved.push_back(walk);
						cost += info.cost;
						tex_ops += info.is_tex ? 1u : 0u;
						mem_ops += info.is_mem ? 1u : 0u;
						for (size_t arg_i = 0u; arg_i < cur.NumArgs(); ++arg_i) {
							if (const auto* src = cur.Arg(arg_i).Resolve().TryInstruction();
							    src != nullptr) {
								++needed[src];
							}
						}
					}

					const bool worthwhile =
					    dynamic_uniform
					        ? ((cost >= kDynamicMinCost && moved.size() >= kDynamicMinInsts) ||
					           tex_ops >= 3u ||
					           (cost >= kDynamicMinCost && (tex_ops >= 1u || mem_ops >= 3u)))
					        : ((cost >= kUniformMinCost && moved.size() >= kUniformMinInsts) ||
					           tex_ops >= 2u || (cost >= kUniformMinCost && mem_ops >= 1u));
					if (worthwhile && (!best.has_value() || cost > best->cost)) {
						best = GateCandidate {
						    .condition       = cond,
						    .take_true       = take_true,
						    .dynamic_uniform = dynamic_uniform,
						    .cost            = cost,
						    .select_iters    = group,
						    .moved_iters     = std::move(moved),
						};
					}
				}
			}

			it = end_it;
		}

		if (!best.has_value()) {
			continue;
		}

		auto  arm_owner  = std::make_unique<Block>();
		auto  join_owner = std::make_unique<Block>();
		Block* arm       = arm_owner.get();
		Block* join      = join_owner.get();
		arm->id          = next_block_id++;
		join->id         = next_block_id++;
		arm->start_pc    = block->start_pc;
		arm->end_pc      = block->end_pc;
		join->start_pc   = block->start_pc;
		join->end_pc     = block->end_pc;

		const auto               orig_term = block->terminator;
		const Value              orig_cond = block->Condition();
		std::vector<Block*>      orig_succs(block->ImmSuccessors().begin(),
		                                    block->ImmSuccessors().end());
		block->ClearCondition();

		// Move tail after the select group into join.
		const auto tail_begin = std::next(best->select_iters.back());
		for (auto tail_it = tail_begin; tail_it != insts.end(); ++tail_it) {
			tail_it->SetParent(join);
		}
		join->Instructions().splice(join->end(), insts, tail_begin, insts.end());

		// Move private cone into arm in original program order.
		std::reverse(best->moved_iters.begin(), best->moved_iters.end());
		for (const auto& mv_it: best->moved_iters) {
			mv_it->SetParent(arm);
			arm->Instructions().splice(arm->end(), insts, mv_it);
		}

		// Retarget outgoing edges and successor PHIs from block to join BEFORE replacing selects
		// so that if orig_cond is one of the selects, ReplaceUsesWith updates join's Reference too.
		for (Block* succ: orig_succs) {
			block->RemoveBranch(succ);
			join->AddBranch(succ);
			for (auto& phi: *succ) {
				if (phi.GetOpcode() != ValueOpcode::Phi) {
					break;
				}
				phi.ReplacePhiBlock(block, join);
			}
		}
		join->terminator = orig_term;
		if (orig_term.kind == CFG::TerminatorKind::ConditionalBranch) {
			join->SetCondition(orig_cond);
		}

		Value vote_pred;
		Value gate_cond;
		if (best->dynamic_uniform) {
			vote_pred =
			    best->take_true
			        ? best->condition
			        : Value(&block->AppendNewInst(ValueOpcode::LogicalNot, {best->condition}));
			if (program.wave_size == 32u) {
				gate_cond = Value(&block->AppendNewInst(ValueOpcode::SubgroupAny, {vote_pred}));
			} else {
				gate_cond = Value(&block->AppendNewInst(
				    ValueOpcode::ConditionRef, {vote_pred},
				    static_cast<uint64_t>(CFG::BranchCondition::ExecNonZero)));
			}
		} else {
			gate_cond = best->condition;
		}

		// Rewrite each Select in the group into a Phi at the top of join (plus in-arm Select
		// for mixed-lane dynamic gates).
		for (const auto& sel_it: best->select_iters) {
			Inst&       sel    = *sel_it;
			const Value taken  = (best->take_true ? sel.Arg(1) : sel.Arg(2)).Resolve();
			const Value bypass = (best->take_true ? sel.Arg(2) : sel.Arg(1)).Resolve();
			const Type  ty     = sel.GetType();
			const auto  sel_op = sel.GetOpcode();

			Inst& phi = *join->PrependNewInst(join->begin(), ValueOpcode::Phi, {},
			                                  static_cast<uint64_t>(ty));
			if (best->dynamic_uniform) {
				Inst& arm_sel = arm->AppendNewInst(sel_op, {vote_pred, taken, bypass});
				phi.AddPhiOperand(arm, Value(&arm_sel));
				phi.AddPhiOperand(block, bypass);
			} else {
				phi.AddPhiOperand(arm, taken);
				phi.AddPhiOperand(block, bypass);
			}
			sel.ReplaceUsesWith(Value(&phi), false);
			insts.erase(sel_it);
		}

		arm->terminator = {.kind = CFG::TerminatorKind::Branch, .true_block = join};
		arm->AddBranch(join);

		if (best->dynamic_uniform) {
			block->terminator = {.kind        = CFG::TerminatorKind::ConditionalBranch,
			                     .true_block  = arm,
			                     .false_block = join,
			                     .merge_block = join};
		} else {
			block->terminator = {.kind        = CFG::TerminatorKind::ConditionalBranch,
			                     .true_block  = best->take_true ? arm : join,
			                     .false_block = best->take_true ? join : arm,
			                     .merge_block = join};
		}
		block->SetCondition(gate_cond);
		block->AddBranch(arm);
		block->AddBranch(join);

		// Insert arm and join immediately after block in both blocks and block_storage.
		const auto pos_it = std::ranges::find(program.blocks, block);
		EXIT_IF(pos_it == program.blocks.end());
		const auto idx = static_cast<std::ptrdiff_t>(pos_it - program.blocks.begin());
		program.blocks.insert(program.blocks.begin() + idx + 1, {arm, join});
		auto storage_pos = program.block_storage.begin() + idx + 1;
		storage_pos      = program.block_storage.insert(storage_pos, std::move(arm_owner));
		program.block_storage.insert(storage_pos + 1, std::move(join_owner));

		--remaining;
		changed = true;
	}

	return changed;
}

namespace {

bool ShareBranchAluEnabled() {
	const char* env = std::getenv("KYTY_SHADER_SHARE_BRANCH_ALU");
	if (env == nullptr || env[0] == '\0') {
		return true;
	}
	std::string val(env);
	while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) {
		val.erase(val.begin());
	}
	while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) {
		val.pop_back();
	}
	for (char& ch: val) {
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	}
	return val != "0" && val != "off" && val != "false" && val != "no";
}

bool IsHoistableBranchAlu(const Inst& inst) {
	const auto op = inst.GetOpcode();
	return IsPureGvnOpcode(op) && op != ValueOpcode::UDiv32 && inst.NumArgs() <= 4u;
}

} // namespace

bool ShareBranchCommonAlu(Program& program) {
	constexpr size_t kMaxBlocksForShare   = 2048u;
	constexpr size_t kMaxHoistedPerBranch = 64u;

	if (!ShareBranchAluEnabled() || program.dispatcher_fallback || program.blocks.empty() ||
	    program.blocks.size() > kMaxBlocksForShare) {
		return false;
	}

	const auto dom = BuildDomTree(program.blocks);
	if (dom.rpo_blocks.empty()) {
		return false;
	}

	std::unordered_map<const Inst*, uint32_t> def_block;
	for (uint32_t rpo = 0u; rpo < dom.rpo_blocks.size(); ++rpo) {
		for (const auto& inst: *dom.rpo_blocks[rpo]) {
			def_block.emplace(&inst, rpo);
		}
	}

	const auto dominates = [&](uint32_t a, uint32_t b) {
		if (a == InvalidIndex || b == InvalidIndex) {
			return false;
		}
		while (b > a) {
			const uint32_t next = dom.idom[b];
			if (next == b || next == InvalidIndex) {
				break;
			}
			b = next;
		}
		return b == a;
	};

	bool changed = false;

	// Bottom-up RPO lets nested diamonds hoist shared ALU into their inner parent first,
	// exposing it to enclosing diamonds in a single pass.
	for (size_t idx = dom.rpo_blocks.size(); idx-- > 0u;) {
		const auto parent_rpo = static_cast<uint32_t>(idx);
		Block*     parent     = dom.rpo_blocks[parent_rpo];
		const auto& term      = parent->terminator;
		if (term.kind != CFG::TerminatorKind::ConditionalBranch) {
			continue;
		}
		Block* t_blk = term.true_block;
		Block* f_blk = term.false_block;
		if (t_blk == nullptr || f_blk == nullptr || t_blk == f_blk || t_blk == parent ||
		    f_blk == parent) {
			continue;
		}
		if (t_blk->ImmPredecessors().size() != 1u || f_blk->ImmPredecessors().size() != 1u ||
		    t_blk->ImmPredecessors()[0] != parent || f_blk->ImmPredecessors()[0] != parent) {
			continue;
		}

		// Always insert strictly before parent's branch Reference / ReferenceU32 instruction.
		auto insert_it = parent->end();
		for (auto it = parent->begin(); it != parent->end(); ++it) {
			const auto op = it->GetOpcode();
			if (op == ValueOpcode::Reference || op == ValueOpcode::ReferenceU32) {
				insert_it = it;
				break;
			}
		}
		std::unordered_set<const Inst*> after_insert;
		for (auto it = insert_it; it != parent->end(); ++it) {
			after_insert.insert(&*it);
		}

		const auto operand_available_at_insert = [&](Value v) {
			v = v.Resolve();
			const auto* def = v.TryInstruction();
			if (def == nullptr) {
				return true;
			}
			const auto def_it = def_block.find(def);
			if (def_it == def_block.end()) {
				return false;
			}
			const uint32_t def_rpo = def_it->second;
			if (!dominates(def_rpo, parent_rpo)) {
				return false;
			}
			if (def_rpo == parent_rpo && after_insert.contains(def)) {
				return false;
			}
			return true;
		};

		const auto make_key = [&](const Inst& inst, GvnKey& out) {
			if (!IsHoistableBranchAlu(inst)) {
				return false;
			}
			const size_t argc = inst.NumArgs();
			out               = {};
			out.op            = inst.GetOpcode();
			out.num_args      = static_cast<uint8_t>(argc);
			out.epoch         = 0u;
			out.flags         = inst.Flags<uint64_t>();
			for (size_t i = 0u; i < argc; ++i) {
				const Value arg = inst.Arg(i);
				if (!operand_available_at_insert(arg) || !EncodeValueKey(arg, out.args[i])) {
					return false;
				}
			}
			if (argc == 2u && IsCommutativeBinaryOpcode(out.op) && out.args[1] < out.args[0]) {
				std::swap(out.args[0], out.args[1]);
			}
			return true;
		};

		size_t hoisted = 0u;
		while (hoisted < kMaxHoistedPerBranch) {
			std::unordered_map<GvnKey, Block::iterator, GvnKeyHash> false_map;
			for (auto f_it = f_blk->begin(); f_it != f_blk->end(); ++f_it) {
				if (IsBarrierOrSyncOp(f_it->GetOpcode())) {
					break;
				}
				GvnKey key;
				if (make_key(*f_it, key)) {
					false_map.try_emplace(key, f_it);
				}
			}
			if (false_map.empty()) {
				break;
			}

			bool round_changed = false;
			for (auto t_it = t_blk->begin();
			     t_it != t_blk->end() && hoisted < kMaxHoistedPerBranch;) {
				auto cur = t_it++;
				if (IsBarrierOrSyncOp(cur->GetOpcode())) {
					break;
				}
				GvnKey key;
				if (!make_key(*cur, key)) {
					continue;
				}
				const auto match = false_map.find(key);
				if (match == false_map.end()) {
					continue;
				}
				const auto f_it = match->second;
				if (cur->GetType() != f_it->GetType()) {
					continue;
				}

				parent->Instructions().splice(insert_it, t_blk->Instructions(), cur);
				cur->SetParent(parent);
				def_block[&*cur] = parent_rpo;
				f_it->ReplaceUsesWith(Value(&*cur), false);
				def_block.erase(&*f_it);
				f_blk->Instructions().erase(f_it);
				false_map.erase(match);

				++hoisted;
				round_changed = true;
				changed       = true;
			}

			if (!round_changed) {
				break;
			}
		}
	}

	return changed;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
