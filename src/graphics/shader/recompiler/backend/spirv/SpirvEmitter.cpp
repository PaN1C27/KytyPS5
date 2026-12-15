#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

} // namespace

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data, const Profile& profile,
                                  bool emit_debug_info) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {};
	EmitterState state(program, input_info, profile);
	state.push_data = push_data;
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	if (program.stage == ShaderType::Compute && workgroup != nullptr &&
	    program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	    !program.info.compute_derivatives && !program.info.uses_gds) {
		const uint32_t tx = std::max(workgroup->threads_num[0], 1u);
		const uint32_t ty = std::max(workgroup->threads_num[1], 1u);
		const uint32_t tz = std::max(workgroup->threads_num[2], 1u);
		const uint64_t wg_threads =
		    static_cast<uint64_t>(tx) * static_cast<uint64_t>(ty) * static_cast<uint64_t>(tz);
		uint32_t lds_bytes = 0u;
		if (program.info.uses_lds && state.lds_storage_class == spv::StorageClassWorkgroup) {
			lds_bytes = std::max(workgroup->lds_size_dwords * 4u, 8u);
			lds_bytes = (lds_bytes + 7u) & ~7u;
		}
		if (wg_threads == 64u && lds_bytes <= (32u * 1024u - 528u)) {
			state.wave64_workgroup     = true;
			state.wave64_waves         = 1u;
			state.wave64_shared_offset = lds_bytes;
		} else if (wg_threads > 64u && wg_threads <= 1024u && (wg_threads % 64u) == 0u &&
		           tz <= 64u) {
			const uint32_t waves       = static_cast<uint32_t>(wg_threads / 64u);
			state.wave64_workgroup     = true;
			state.wave64_waves         = waves;
			state.wave64_shared_offset = lds_bytes;
			if (!CanUseMultiWave64Workgroup(state, waves, lds_bytes)) {
				state.wave64_workgroup     = false;
				state.wave64_waves         = 1u;
				state.wave64_shared_offset = 0u;
			}
		}
	}
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	            !state.wave64_workgroup
	        ? 2u
	        : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	return state.builder.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
