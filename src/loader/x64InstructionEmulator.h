#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <cstddef>
#include <cstdint>

namespace Loader::X64InstructionEmulator {

using CleanMemoryReadCallback  = bool (*)(void* userdata, uint64_t addr, void* out, size_t size);
using CleanMemoryWriteCallback = bool (*)(void* userdata, uint64_t addr, const void* in, size_t size);

[[nodiscard]] bool TryEmulate(void* native_context);
// Emulates a simple non-locked memory load, CMP, or TEST at the faulting RIP when the accessed
// span covers `fault_vaddr` and `read` accepts it.
[[nodiscard]] bool TryEmulateCleanMemoryRead(void*                   native_context,
                                             uint64_t                fault_vaddr,
                                             CleanMemoryReadCallback read,
                                             void*                   userdata = nullptr);
// Emulates a simple non-locked memory store at the faulting RIP when the accessed span covers
// `fault_vaddr` and `write` accepts it.
[[nodiscard]] bool TryEmulateCleanMemoryWrite(void*                    native_context,
                                              uint64_t                 fault_vaddr,
                                              CleanMemoryWriteCallback write,
                                              void*                    userdata = nullptr);
// Completes a faulting load into EAX with `value` and resumes after it.
void CompleteLoad(void* native_context, size_t length, uint32_t value);
// Redirects execution to `target_rip` without modifying other registers.
void Jump(void* native_context, uint64_t target_rip);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
