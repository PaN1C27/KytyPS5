#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

struct Program;

void               RemoveIdentities(Program& program);
void               EliminateDeadCode(const BlockList& blocks);
bool               FoldDominatedBranchConditions(const BlockList& blocks);
[[nodiscard]] bool ImpliesU1(Value premise, Value conclusion, uint32_t depth = 0);
[[nodiscard]] bool ImpliesNotU1(Value premise, Value conclusion, uint32_t depth = 0);
[[nodiscard]] bool SimplifyLaneMasks(const Program& program);
[[nodiscard]] bool OptimizeMemoryLoads(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
