#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <cstddef>
#include <span>

namespace Libs::Graphics::ShaderRecompiler::IR {

struct alignas(32) SrtCleanBackingSlot {
	uint64_t clean_lo      = 0;
	uint64_t clean_len     = 0;
	uint64_t backing_delta = 0;
	uint64_t reserved      = 0;
};
static_assert(sizeof(SrtCleanBackingSlot) == 32);
static_assert(offsetof(SrtCleanBackingSlot, clean_lo) == 0);
static_assert(offsetof(SrtCleanBackingSlot, clean_len) == 8);
static_assert(offsetof(SrtCleanBackingSlot, backing_delta) == 16);

inline constexpr uint32_t SrtCleanBackingShift = 12u;   // 4 KiB tracker page granularity
inline constexpr uint32_t SrtCleanBackingSets  = 1024u; // 1024 sets x 2 ways = 64 KiB L2-resident
inline constexpr uint32_t SrtCleanBackingWays  = 2u;
inline constexpr uint32_t SrtCleanBackingSlots = SrtCleanBackingSets * SrtCleanBackingWays;

struct alignas(64) SrtCleanBackingSet {
	SrtCleanBackingSlot ways[SrtCleanBackingWays];
};
static_assert(sizeof(SrtCleanBackingSet) == 64);
static_assert(offsetof(SrtCleanBackingSet, ways) == 0);

[[nodiscard]] constexpr uint32_t SrtCleanBackingSetIndex(uint64_t page) noexcept {
	return static_cast<uint32_t>((page ^ (page >> 10u)) & (SrtCleanBackingSets - 1u));
}

struct ResourceSnapshot;
struct ResourceSpecialization;

using SrtMemoryReader    = bool (*)(void* userdata, uint64_t address, std::span<uint32_t> values);
using SrtGpuDirtyChecker = bool (*)(void* userdata, uint64_t address, uint64_t size);
using SrtSpeculativeValidator = bool (*)(void* userdata, const ResourcePlan& plan,
                                         const ResourceSnapshot&       snapshot,
                                         const ResourceSpecialization& specialization,
                                         bool                          deferred_control);

// Image descriptors at base + first + k * step, k < count, within size bytes that a sampled
// root selects by GPU-computed byte offset. The host keeps them resident instead of
// materializing them.
struct ImageHeapRequest {
	uint64_t             base  = 0;
	uint64_t             size  = 0;
	uint64_t             step  = 0;
	uint64_t             first = 0;
	uint64_t             count = 0;
	const ImageResource* root  = nullptr;
};

struct ImageHeapView {
	uint64_t                         slots      = 0; // Device address of one slot per heap dword.
	uint32_t                         slot_count = 0; // Keys past it select a trailing null slot.
	std::span<const DescriptorValue> kinds; // One representative descriptor per kind.
};

class ImageHeapSource {
public:
	// False when the host does not keep the table resident.
	virtual bool Acquire(const ImageHeapRequest& request, ImageHeapView& view) = 0;

protected:
	~ImageHeapSource() = default;
};

struct SrtRuntime {
	std::span<const uint32_t> user_data;
	uint64_t                  shader_base                = 0;
	void*                     userdata                   = nullptr;
	SrtMemoryReader           read_specialization_memory = nullptr;
	SrtGpuDirtyChecker        has_gpu_dirty_memory       = nullptr;
	std::span<const uint32_t> workgroup_counts;
	std::span<const uint32_t> workgroup_sizes;
	uint64_t                  indirect_args_address      = 0;
	bool                      dispatch_thread_dimensions = false;
	ImageHeapSource*          image_heap                 = nullptr;
	SrtSpeculativeValidator   validate_speculative       = nullptr;
	uint64_t                  clean_backing_epoch        = 0;
};

class SrtReadCapture {
public:
	SrtReadCapture(SrtRuntime source, std::vector<std::pair<uint64_t, uint64_t>>& ranges):
	    m_source(source), m_ranges(ranges) {}
	SrtRuntime ObservedRuntime();

private:
	static bool Read(void* userdata, uint64_t address, std::span<uint32_t> values);
	static bool HasGpuDirty(void* userdata, uint64_t address, uint64_t size);

	SrtRuntime                                  m_source;
	std::vector<std::pair<uint64_t, uint64_t>>& m_ranges;
};

enum class RuntimeValueType { Any, Integer, ScalarInteger, ImmutableInteger };

bool ValidateRuntimeValue(const ResourcePlan& program, Value value,
                          RuntimeValueType type = RuntimeValueType::Any);
// Uniform across a compute wave, including values derived from its workgroup ID.
// This does not imply that the host can evaluate the value.
bool ValidateWaveUniformValue(const ResourcePlan& program, Value value);
// Compiles the plan's x86 walker. Without values it walks the plan's resources; otherwise it
// only evaluates the values, with every block reachable.
void CompileSrtWalker(ResourcePlan& plan, std::span<const Value> values = {});
// Runs the walker. flat receives the scalar reads of reachable blocks and reads, when non-null,
// one DWORD range per guest load. False when a reachable read is unknown.
bool WalkSrt(const ResourcePlan& plan, const SrtRuntime& runtime, std::vector<uint32_t>& flat,
             std::vector<std::pair<uint64_t, uint64_t>>* reads,
             bool*                                       deferred_control_read = nullptr);
// Results of the last walk; false when unknown.
bool WalkedValue(const ResourcePlan& plan, Value value, uint32_t& result);
bool WalkedDescriptor(const ResourcePlan& plan, uint32_t source, DescriptorValue& result);
bool WalkedActive(const ResourcePlan& plan, uint32_t source);
bool WalkedActiveSpeculative(const ResourcePlan& plan, uint32_t source);
bool WalkedImageActive(const ResourcePlan& plan, uint32_t image);
bool WalkedImageActiveSpeculative(const ResourcePlan& plan, uint32_t image);
struct SrtWalkerFaultInfo {
	uint32_t load_length = 0;
	uint64_t abort_rip   = 0;
};
// Fault metadata for a guest load at rip if it belongs to the walker running on this thread.
// When abort_rip is non-zero, jumping to it treats a GPU-dirty control-flow read as unknown.
SrtWalkerFaultInfo SrtWalkerFault(uint64_t rip);
void               MarkSrtWalkerDeferredControlRead();
void               MarkSrtWalkerGpuDirtyRead();
uint64_t           SrtWalkerGpuDirtyReadCount();
void               InvalidateSrtCleanBackingAll() noexcept;
void               InvalidateSrtCleanBackingRange(uint64_t vaddr, uint64_t size) noexcept;
void               PopulateSrtCleanBackingSlot(uint64_t clean_lo, uint64_t clean_hi,
                                               uint64_t backing_lo) noexcept;
bool               TryReadSrtCleanBacking(uint64_t epoch, uint64_t vaddr,
                                          std::span<uint32_t> values) noexcept;
void               PopulateSrtCleanBackingSlotForEpoch(uint64_t epoch, uint64_t clean_lo,
                                                       uint64_t clean_hi,
                                                       uint64_t backing_lo) noexcept;
// Length of the guest load at rip if it belongs to the walker running on this thread, else 0.
// The exception handler completes such a load from the backing, else as a zero read.
uint32_t SrtWalkerLoadLength(uint64_t rip);

// Nonnegative affine coefficients: element zero is constant, remaining elements are
// caller-selected leaves. Runtime range proofs must additionally exclude U32 wrap.
template <size_t Size>
std::optional<std::array<uint64_t, Size>> AffineIndex(
    Value value, const auto& resolve, const auto& leaf, uint32_t depth = 0) {
	value = resolve(value);
	if (depth > 32u || value.GetType() != Type::U32) return {};
	std::array<uint64_t, Size> result {};
	if (value.IsImmediate()) {
		result[0] = value.U32();
		return result;
	}
	if (const auto index = leaf(value)) {
		result[*index] = 1u;
		return result;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return {};
	const auto op = inst->GetOpcode();
	if (op != ValueOpcode::IAdd32 && op != ValueOpcode::IMul32 &&
	    op != ValueOpcode::ShiftLeftLogical32) return {};
	auto left = AffineIndex<Size>(inst->Arg(0), resolve, leaf, depth + 1u);
	auto right = AffineIndex<Size>(inst->Arg(1), resolve, leaf, depth + 1u);
	if (!left || !right) return {};
	const auto constant = [](const auto& coefficients) {
		return std::ranges::all_of(std::span(coefficients).subspan(1u),
		                          [](uint64_t coefficient) { return coefficient == 0u; });
	};
	if (op == ValueOpcode::IMul32 && !constant(*right)) std::swap(left, right);
	if (op != ValueOpcode::IAdd32 && !constant(*right)) return {};
	if (op == ValueOpcode::ShiftLeftLogical32) {
		if ((*right)[0] >= 32u) return {};
		(*right)[0] = uint64_t {1} << (*right)[0];
	}
	for (size_t index = 0; index < Size; ++index) {
		(*left)[index] = op == ValueOpcode::IAdd32
		    ? (*left)[index] + (*right)[index] : (*left)[index] * (*right)[0];
		if ((*left)[index] > UINT32_MAX) return {};
	}
	return left;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_ */
