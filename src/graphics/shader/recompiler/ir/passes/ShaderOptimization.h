#pragma once

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdint>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {

enum class UniformScope : uint8_t {
	Dispatch,  // Dynamically uniform across the entire draw/dispatch (Vulkan spec NonUniform-free).
	Workgroup, // Uniform across all waves in a workgroup (ScopeWorkgroup barrier safe).
	Wave,      // Uniform across all lanes in a guest wave (ReadFirstLane/ConditionRef safe).
};

struct UniformityResult {
	std::unordered_set<const Inst*>  uniform_insts;
	std::unordered_set<const Block*> non_uniform_blocks;
};

// Propagates dominator branch-condition facts (with sound wave-vote semantics)
// and eliminates redundant pure ALU instructions via scoped GVN/CSE.
bool RunDominatorFactsAndGvn(Program& program);

// Hoists identical pure ALU instructions shared by both arms of a structured
// ConditionalBranch diamond into the parent block before its branch Reference.
bool ShareBranchCommonAlu(Program& program);

// Computes loop- and control-dependence-aware uniformity at the requested scope
// across all shader stages and wave sizes.
UniformityResult ComputeUniformity(const Program& program, UniformScope scope,
                                   bool conservative_mem = true);

// Convenience wrapper returning wave-uniform instructions.
std::unordered_set<const Inst*> ComputeWaveUniformity(const Program& program,
                                                      bool conservative_mem = true);

// Folds wave-uniform ReadFirstLane/ReadLane/SubgroupAny/SubgroupAll and
// collapses Ballot zero-comparisons into SubgroupAny/SubgroupAll.
bool OptimizeWaveOps(Program& program);

// Coalesces 2-4 contiguous raw non-coherent non-swizzled LoadBufferU32 calls
// within a basic block into LoadBufferU32x2/x3/x4 + CompositeExtract.
bool WidenContiguousBufferLoads(Program& program);

// Unwraps LogicalNot on ConditionalBranch conditions by swapping true/false targets.
bool CanonicalizePlainBranches(Program& program);

// Drops redundant pixel null valid-mask exports with identical resolved predicates
// and back-to-back Barrier instructions with no intervening memory/sync operation.
bool DeduplicatePixelValidMaskExportsAndBarriers(Program& program);

// Hoists expensive private dependency cones feeding contiguous Select groups into
// structured fast-skip branches (wave-uniform direct branch or per-lane wave-any gate).
bool GuardExpensiveSelects(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
