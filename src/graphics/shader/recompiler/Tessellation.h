#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {
struct ShaderTessellationInputInfo;
}

namespace Libs::Graphics::ShaderRecompiler {

struct CompileOptions;
namespace IR {
struct Program;
}

void AnalyzeTessellationPrograms(std::span<const uint32_t> local, std::span<const uint32_t> control,
                                 ShaderTessellationInputInfo& info);
void AnalyzeMergedHsHandoff(std::span<const uint32_t> code, const CompileOptions& options,
                            std::vector<uint8_t>& vgprs, std::vector<uint8_t>& sgprs);
void LowerTessellationMemory(IR::Program& program, const CompileOptions& options);

} // namespace Libs::Graphics::ShaderRecompiler
