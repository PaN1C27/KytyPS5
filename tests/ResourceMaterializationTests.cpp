#include "graphics/host_gpu/rangeSet.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "SrtWalkerTestMemory.h"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "ResourceMaterializationTests: failed: %s\n", text);
    std::abort();
  }
}

// Every extracted plan below is the one a restarted game loads from the shader cache: exactly
// its bytes load, and the loaded plan saves back to them.
Libs::Graphics::ShaderRecompiler::IR::ResourcePlan
Extract(const Libs::Graphics::ShaderRecompiler::IR::Program &program) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const auto bytes = SaveResourcePlan(ExtractResourcePlan(program));
  auto extended = bytes;
  extended.push_back(0u);
  ResourcePlan loaded, truncated, padded;
  Check(LoadResourcePlan(bytes, loaded) && SaveResourcePlan(loaded) == bytes &&
            !LoadResourcePlan(std::span(bytes).first(bytes.size() - 1u), truncated) &&
            !LoadResourcePlan(extended, padded),
        "resource plan did not round-trip through its exact cache bytes");
  return loaded;
}

bool RejectSpecializationRead(void *userdata, uint64_t, std::span<uint32_t>) {
  ++*static_cast<uint32_t *>(userdata);
  return false;
}

// Lists one extra source per block and walks the plan: each source's activity is its block's reachability.
std::vector<uint8_t> ReachedBlocks(Libs::Graphics::ShaderRecompiler::IR::ResourcePlan &plan,
                                   const Libs::Graphics::ShaderRecompiler::IR::SrtRuntime &runtime) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const auto first = static_cast<uint32_t>(plan.descriptor_sources.size());
  for (uint32_t block = 0; block < plan.control_flow.size(); ++block) {
    plan.descriptor_sources.emplace_back();
    plan.control_flow[block].sources.push_back(first + block);
  }
  CompileSrtWalker(plan);
  std::vector<uint32_t> flat;
  Check(WalkSrt(plan, runtime, flat, nullptr), "reachability walk failed");
  std::vector<uint8_t> reached;
  for (uint32_t block = 0; block < plan.control_flow.size(); ++block)
    reached.push_back(WalkedActive(plan, first + block));
  return reached;
}

Libs::Graphics::ShaderRecompiler::IR::ResourcePlan UnbasedFlatPlan() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  AddValueBlock(program);
  return Extract(program);
}

Libs::Graphics::ShaderRecompiler::IR::ResourcePlan UserDataBufferPlan() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &value_block = AddValueBlock(program);

  auto &user_data = value_block.AppendNewInst(
      ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0))});
  DescriptorSource source;
  source.dwords[0] = Value(&user_data);
  source.dwords[1] = Value(0u);
  source.dwords[2] = Value(0u);
  source.dwords[3] = Value(0u);
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0});
  return Extract(program);
}

Libs::Graphics::ShaderRecompiler::IR::Program MixedSamplerProgram() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);

  const auto AddSource = [&program](uint32_t dword_count) {
    DescriptorSource source;
    source.dword_count = dword_count;
    for (uint32_t i = 0; i < dword_count; i++) {
      source.dwords[i] = Value(0u);
    }
    program.descriptor_sources.push_back(source);
    return static_cast<uint32_t>(program.descriptor_sources.size() - 1u);
  };

  const auto image0 = AddSource(8);
  const auto image1 = AddSource(8);
  const auto sampler0 = AddSource(4);
  const auto sampler1 = AddSource(4);
  program.descriptor_sources[image1].dwords[0] = Value(1u);
  program.descriptor_sources[image1].dwords[1] = Value(static_cast<uint32_t>(
      Libs::Graphics::Prospero::BufferFormat::k11_11_10UInt) << 20u);
  program.descriptor_sources[image1].dwords[3] = Value(Libs::Graphics::DstSel(4, 5, 6, 7) |
      uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u);
  for (uint32_t index = 0; index < 2; ++index) {
    auto &value = block.AppendNewInst(
        ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(index))});
    program.descriptor_sources[sampler0 + index].dwords[0] = Value(&value);
  }
  program.info.images.push_back(
      {.source = image0,
       .resource_class = ImageResourceClass::Sampled,
       .numeric_class = Libs::Graphics::Prospero::TextureNumericClass::Float,
       .dimension =
           Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D});
  program.info.images.push_back(
      {.source = image1,
       .resource_class = ImageResourceClass::Sampled,
       .numeric_class = Libs::Graphics::Prospero::TextureNumericClass::Float,
       .dimension =
           Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D});
  program.info.samplers.push_back({.source = sampler0});
  program.info.samplers.push_back({.source = sampler1});
  program.info.sampled_pairs.push_back({.image = 0, .sampler = 0});
  program.info.sampled_pairs.push_back({.image = 0, .sampler = 1});
  program.info.sampled_pairs.push_back({.image = 1, .sampler = 1});
  return program;
}

void TestWalkerLoadsBypassSpecializationReader() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const uint32_t dword = 0x12345678;
  auto plan = Extract(SrtProgram(reinterpret_cast<uint64_t>(&dword)));
  uint32_t specialization_reads = 0;
  const SrtRuntime runtime{.userdata = &specialization_reads,
                           .read_specialization_memory =
                               RejectSpecializationRead};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "mapped SRT stage materialization failed");
  Check(specialization_reads == 0,
        "walker load used the specialization reader");
  Check(snapshot.flattened_srt.size() == 1 &&
            snapshot.flattened_srt[0] == dword,
        "walker did not load the mapped SRT DWORD");
}

void TestNativeNestedSrtRefresh() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  std::array<uint32_t, 3> first{0u, 0x12345678u, 0xabcdef01u};
  std::array<uint32_t, 3> second{0u, 0x87654321u, 0x10fedcbau};
  const auto pointer_words = [](const void *pointer) {
    const auto address = reinterpret_cast<uint64_t>(pointer);
    return std::array<uint32_t, 2>{static_cast<uint32_t>(address) | 3u,
                                  static_cast<uint32_t>(address >> 32u) | 0xabcd0000u};
  };
  auto table = pointer_words(first.data());
  const auto user_data = pointer_words(table.data());
  auto program = SrtProgram(0u);
  program.user_data_base = 4;
  program.user_data_count = 2;
  auto &block = *program.blocks[0];
  const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto low = emit(ValueOpcode::GetUserData, {Value(ScalarReg(4))});
  const auto high = emit(ValueOpcode::GetUserData, {Value(ScalarReg(5))});
  const auto root = emit(ValueOpcode::GetAddressResource, {low, high});
  const auto read = [&](Value address, uint32_t offset) {
    const auto value = emit(ValueOpcode::LoadAddressU32,
                            {address, Value(offset), Value(0u), Value(true)});
    value.Instruction()->SetFlags(MemoryFlags{.index = 0});
    program.srt_reads.push_back(
        {value, static_cast<uint32_t>(program.srt_reads.size())});
    return value;
  };
  const auto pointer_low = read(root, 0u);
  const auto pointer_high = read(root, 4u);
  auto *leaf = program.srt_reads[0].value.Instruction();
  leaf->Arg(0).Instruction()->SetArg(0, pointer_low);
  leaf->Arg(0).Instruction()->SetArg(1, pointer_high);
  leaf->SetArg(1, Value(7u));
  read(leaf->Arg(0), 11u);
  auto plan = Extract(program);
  Check(plan.srt_code != nullptr, "nested user-data tree did not compile an x86 walker");
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  const SrtRuntime runtime{.user_data = user_data};
  for (const auto *data : {&first, &second}) {
    table = pointer_words(data->data());
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.flattened_srt ==
                  std::vector<uint32_t>{(*data)[1], table[0], table[1], (*data)[2]},
          "native SRT refresh lost pointer masking, alignment, or current values");
  }
  {
    // Unmapped tables and the null pointer they yield read as zero.
    FakeGuestMemory unmapped;
    const std::array<uint32_t, 2> unmapped_table{0x1000u, 0u};
    Check(MaterializeResources(plan, {.user_data = unmapped_table}, snapshot, specialization) &&
              snapshot.flattened_srt == std::vector<uint32_t>(4, 0u),
          "faulting walker loads of a table and a null pointer did not read zero");
  }
  Check(!MaterializeResources(plan, {.user_data = std::span(user_data).first(1)},
                              snapshot, specialization),
        "native SRT walk accepted truncated user data");
  const std::array<uint32_t, 2> fake_user_data{0x1003u, 0xabcd0000u};
  uint32_t reads = 0;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        ++*static_cast<uint32_t *>(data);
        switch (address) {
          case 0x1000u: words[0] = 0x2003u; break;
          case 0x1004u: words[0] = 0xabcd0000u; break;
          case 0x2004u: words[0] = 0x1234u; break;
          case 0x2008u: words[0] = 0x5678u; break;
          default: return false;
        }
        return true;
      }, &reads);
  Check(MaterializeResources(plan, {.user_data = fake_user_data}, snapshot, specialization) && reads == 4 &&
            snapshot.flattened_srt ==
                std::vector<uint32_t>{0x1234u, 0x2003u, 0xabcd0000u, 0x5678u},
        "native SRT walk repeated nested pointer reads");
  leaf->SetArg(0, root);
  leaf->SetArg(1, Value(0u));
  program.srt_reads.resize(1);
  for (const int32_t offset : {-1, 7}) {
    program.memory_info[0].offset = static_cast<uint32_t>(offset);
    auto bounded = Extract(program);
    auto base = pointer_words(second.data() + 1);
    Check(bounded.srt_code != nullptr &&
              MaterializeResources(bounded, {.user_data = base}, snapshot, specialization) &&
              snapshot.flattened_srt[0] == second[offset < 0 ? 0 : 2],
          "native SRT applied a signed immediate offset incorrectly");
    base = offset < 0 ? std::array<uint32_t, 2>{0u, 0u}
                      : std::array<uint32_t, 2>{0xfffffffcu, 0xffffu};
    Check(!MaterializeResources(bounded, {.user_data = base}, snapshot, specialization),
          "native SRT accepted address underflow or 48-bit overflow");
  }
}

void TestIntegerRuntimeValueFollowsSrtReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto plan = SrtProgram(0x10000);
  const auto root = plan.descriptor_sources.front().dwords[0];
  Check(ValidateRuntimeValue(plan, root, RuntimeValueType::Integer),
        "integer SRT read was rejected");

  Block values;
  auto &comparison = values.AppendNewInst(ValueOpcode::FPOrdLessThanEqual32,
                                          {Value::F32(1.f), Value::F32(0.f)});
  auto &selection = values.AppendNewInst(
      ValueOpcode::SelectU32, {Value(&comparison), Value(1u), Value(0u)});
  plan.srt_reads[0].value = Value(&selection);
  Check(ValidateRuntimeValue(plan, root),
        "ordinary SRT validation rejected a floating-point dependency");
  Check(!ValidateRuntimeValue(plan, root, RuntimeValueType::Integer),
        "integer SRT validation missed a hidden floating-point dependency");

  auto &first =
      values.AppendNewInst(ValueOpcode::ReadFirstLane, {root, Value(true)});
  Check(!ValidateRuntimeValue(plan, Value(&first), RuntimeValueType::Integer),
        "read-first-lane lost integer-only SRT validation");

  auto &active = values.AppendNewInst(ValueOpcode::ReadFirstLane,
                                      {Value(&selection), Value(&comparison)});
  Check(!ValidateRuntimeValue(plan, Value(&active), RuntimeValueType::Integer),
        "floating-point execution mask was accepted as integer-only");

  auto &lane = values.AppendNewInst(
      ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)),
       Value(0u)});
  auto &mask =
      values.AppendNewInst(ValueOpcode::INotEqual32, {Value(&lane), Value(0u)});
  selection.SetArg(0, Value(&mask));
  active.SetArg(1, Value(&mask));
  Check(ValidateRuntimeValue(plan, Value(&active), RuntimeValueType::Integer),
        "nonuniform integer execution mask was rejected");
  auto &float_value =
      values.AppendNewInst(ValueOpcode::BitCastU32F32, {Value::F32(1.f)});
  selection.SetArg(2, Value(&float_value));
  Check(!ValidateRuntimeValue(plan, Value(&active), RuntimeValueType::Integer),
        "floating-point inactive arm was accepted as integer-only");

  plan.srt_reads[0].value = Value(&first);
  Check(!ValidateRuntimeValue(plan, root, RuntimeValueType::Integer),
        "cyclic SRT read-first-lane dependency was accepted");
}

void TestSrtAliasesShareReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto program = SrtProgram(0x1000u);
  auto &block = *program.blocks[0];
  const auto append_read = [&](uint32_t address) {
    auto &handle = block.AppendNewInst(ValueOpcode::GetAddressResource,
                                       {Value(address), Value(0u)});
    auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32,
        {Value(&handle), Value(0u), Value(0u), Value(true)});
    // Different reads deliberately share MemoryInfo but have different guest PCs.
    read.SetFlags(MemoryFlags{.index = 0, .pc = address});
    const auto slot = static_cast<uint32_t>(program.srt_reads.size());
    program.srt_reads.push_back({Value(&read), slot});
    auto &srt = block.AppendNewInst(ValueOpcode::GetSrtResource);
    return Value(&block.AppendNewInst(ValueOpcode::ReadConst,
                                      {Value(&srt), Value(slot)}));
  };
  const auto ordinary = append_read(0x2000u);
  const auto pointer = append_read(0x3000u);
  program.srt_reads[0].value.Instruction()->Arg(0).Instruction()->SetArg(0, pointer);
  auto &mask = block.AppendNewInst(ValueOpcode::INotEqual32, {ordinary, Value(0u)});
  auto &first = block.AppendNewInst(ValueOpcode::ReadFirstLane,
                                    {Value(9u), Value(&mask)});
  program.descriptor_sources.push_back({.dwords = {Value(&first), Value(0u)},
                                       .dword_count = 2});
  DescriptorSource indirect;
  indirect.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1};
  program.descriptor_sources.push_back(indirect);
  auto plan = Extract(program);
  for (const auto &inst : plan.value_storage) {
    Check(inst.GetOpcode() != ValueOpcode::ReadConst &&
              inst.GetOpcode() != ValueOpcode::GetSrtResource,
          "retained plan still contains flattened-read aliases");
  }
  Check(plan.descriptor_sources[0].dwords[0] == plan.srt_reads[0].value,
        "alias normalization lost read identity");
  struct Reads { uint32_t count = 0; bool dirty = false; } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (address == 0x1000u) words[0] = 0x1111u;
        else if (address == 0x2000u) words[0] = 0x2222u;
        else if (address == 0x3000u && !reads.dirty) words[0] = 0x1000u;
        else return false;
        return true;
      }, &reads);
  std::vector<uint32_t> flat;
  Check(WalkSrt(plan, {}, flat, nullptr) && flat == std::vector<uint32_t>{0x1111u, 0x2222u, 0x1000u} &&
            reads.count == 3,
        "normalized aliases changed nested reads or repeated a shared read");
  // An unreadable pointer reads as zero, and so does the null table it yields.
  reads = {.dirty = true};
  Check(WalkSrt(plan, {}, flat, nullptr) && flat == std::vector<uint32_t>{0u, 0x2222u, 0u} &&
            reads.count == 3,
        "unreadable pointer did not read as zero");
}

void TestUniformVectorDescriptorRead() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);
  auto &handle = block.AppendNewInst(ValueOpcode::GetBufferResource,
      {Value(0x1000u), Value(4u << 16u), Value(1u), Value(0x16204u)});
  program.memory_info.push_back({.kind = ResourceKind::Buffer});
  auto &count = block.AppendNewInst(ValueOpcode::LoadBufferU32,
      {Value(&handle), Value(0u), Value(0u), Value(0u), Value(true)});
  count.SetFlags(MemoryFlags{.index = 0});
  // The captured indirect kernel shares one read across sibling scalar lane reads,
  // enclosed by a different EXEC mask. Its resource plan must share that read too.
  auto &lane = block.AppendNewInst(ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
  auto &active = block.AppendNewInst(ValueOpcode::ULessThan32, {Value(&lane), Value(32u)});
  auto &first = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&count), Value(true)});
  auto &next = block.AppendNewInst(ValueOpcode::IAdd32, {Value(&count), Value(1u)});
  auto &second = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&next), Value(true)});
  auto &sum = block.AppendNewInst(ValueOpcode::IAdd32, {Value(&first), Value(&second)});
  auto &small = block.AppendNewInst(ValueOpcode::ULessThanEqual32, {Value(&count), Value(72u)});
  auto &selected = block.AppendNewInst(ValueOpcode::SelectU32, {Value(&small), Value(&sum), Value(&count)});
  auto &masked = block.AppendNewInst(ValueOpcode::SelectU32, {Value(&active), Value(&selected), Value(0u)});
  auto &records = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&masked), Value(&active)});
  DescriptorSource source;
  source.dword_count = 4;
  source.dwords = {Value(0x2000u), Value(4u << 16u), Value(&records), Value(0x16204u)};
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .written = true});
  Check(ValidateRuntimeValue(program, Value(&count)), "uniform DWORD count was rejected");
  struct Reads { uint32_t value = 72; uint32_t count = 0; bool readable = true; } reads;
  FakeGuestMemory fake([](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (!reads.readable || address != 0x1000u || words.size() != 1) return false;
        words[0] = reads.value;
        return true;
      }, &reads);
  const SrtRuntime runtime;
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const bool written : {false, true}) {
    program.info.buffers[0].written = written;
    auto plan = Extract(program);
    Check(plan.control_flow.empty() && plan.capture_specialization_reads,
          "vector descriptor read depended on incidental control-flow capture");
    reads = {};
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.buffers[0].dwords[2] == 145 && reads.count == 1 &&
              snapshot.specialization_reads ==
                  std::vector<std::pair<uint64_t, uint64_t>>{{0x1000u, 4u}},
          "vector descriptor input was not read and captured exactly once");
    // An unreadable input reads as zero, so the count selects 0 + 1.
    reads = {.readable = false};
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.buffers[0].dwords[2] == 1 && reads.count == 1,
          "unreadable vector descriptor input did not read as zero");
  }
  // A read guarded by its EXEC mask depends on that mask, so it cannot reuse the unmasked read.
  auto &guarded = block.AppendNewInst(ValueOpcode::LoadBufferU32,
      {Value(&handle), Value(0u), Value(0u), Value(0u), Value(&active)});
  guarded.SetFlags(MemoryFlags{.index = 0});
  auto &guarded_lane = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&guarded), Value(&active)});
  program.descriptor_sources.push_back({.dwords = {Value(&guarded_lane)}, .dword_count = 1});
  {
    auto plan = Extract(program);
    uint32_t value = 0;
    reads = {};
    Check(EvaluateSrtValue(plan, runtime, plan.descriptor_sources.back().dwords[0], value) &&
              value == 72u && reads.count == 1,
          "EXEC-guarded vector read lost its mask");
  }
  count.SetArg(4, Value(false));
  auto &inactive = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&count), Value(false)});
  program.descriptor_sources.push_back({.dwords = {Value(&inactive)}, .dword_count = 1});
  reads.count = 0;
  uint32_t result = 99;
  {
    auto plan = Extract(program);
    Check(EvaluateSrtValue(plan, runtime, plan.descriptor_sources.back().dwords[0], result) &&
              result == 0 && reads.count == 0,
          "literal false EXEC read vector memory");
  }
  count.SetArg(4, Value(true));
  handle.SetArg(3, Value(0x204u));
  program.descriptor_sources.back().dwords[0] = Value(&count);
  {
    auto plan = Extract(program);
    Check(EvaluateSrtValue(plan, runtime, plan.descriptor_sources.back().dwords[0], result) &&
              result == 0 && reads.count == 0,
          "invalid vector buffer format read memory");
  }
  handle.SetArg(3, Value(0x16204u));
  count.SetArg(1, Value(&lane));
  Check(!ValidateRuntimeValue(program, Value(&count)),
        "varying vector address was treated as a uniform descriptor read");
}

void TestUniformWideIndexedDescriptorRead() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  for (const uint32_t mode : {0u, 1u, 2u, 3u}) {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.user_data_count = 4;
    program.srt_plan_complete = program.resource_tracking_complete = true;
    auto &block = AddValueBlock(program);
    auto &idx = block.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(0))});
    auto &records = block.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(1))});
    auto &soffset = block.AppendNewInst(ValueOpcode::GetUserData, {Value(static_cast<ScalarReg>(2))});
    auto &lane = block.AppendNewInst(ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    auto &active = block.AppendNewInst(ValueOpcode::INotEqual32, {Value(&lane), Value(999u)});
    auto &masked_idx = block.AppendNewInst(ValueOpcode::SelectU32, {Value(&active), Value(&idx), Value(&lane)});
    const uint32_t stride = mode == 3u ? 0u : 16u;
    auto &handle = block.AppendNewInst(ValueOpcode::GetBufferResource,
        {Value(0x2000u), Value(stride << 16u), Value(&records), Value((mode << 28u) | 0x16204u)});
    program.memory_info.push_back(
        {.kind = ResourceKind::Buffer, .offset = 4u, .data_dwords = 2u, .idxen = true});
    auto &pair = block.AppendNewInst(ValueOpcode::LoadBufferU32x2,
        {Value(&handle), Value(&masked_idx), Value(0u), Value(&soffset), Value(&active)});
    pair.SetFlags(MemoryFlags{.index = 0});
    auto &comp1 = block.AppendNewInst(ValueOpcode::CompositeExtractU32x2, {Value(&pair), Value(1u)});
    auto &selected = block.AppendNewInst(ValueOpcode::SelectU32, {Value(&active), Value(&comp1), Value(&lane)});
    auto &first = block.AppendNewInst(ValueOpcode::ReadFirstLane, {Value(&selected), Value(&active)});
    DescriptorSource source;
    source.dword_count = 4;
    source.dwords = {Value(0x3000u), Value(4u << 16u), Value(&first), Value(0x16204u)};
    program.descriptor_sources.push_back(source);
    program.info.buffers.push_back({.source = 0, .written = true});
    Check(ValidateRuntimeValue(program, Value(&first)),
          "uniform LoadBufferU32x2 + idxen component was rejected");

    auto plan = Extract(program);
    Check(plan.capture_specialization_reads,
          "LoadBufferU32x2 runtime read did not enable specialization read capture");
    struct Reads { uint64_t expected_addr = 0; uint32_t count = 0; } reads;
    ResourceSnapshot snapshot;
    ResourceSpecialization specialization;
    const auto run = [&](uint32_t i, uint32_t rec, uint32_t soff, uint64_t expected_addr) {
      reads = {.expected_addr = expected_addr, .count = 0};
      FakeGuestMemory fake([](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &r = *static_cast<Reads *>(data);
        ++r.count;
        if (address != r.expected_addr || words.size() != 1u) return false;
        words[0] = 0x1234u;
        return true;
      }, &reads);
      const std::array<uint32_t, 4> ud{i, rec, soff, 0u};
      return MaterializeResources(plan, {.user_data = ud}, snapshot, specialization);
    };

    if (mode == 0u) {
      // i=2, stride=16, voffset+mem.offset=4, component=1(+4) => addr = 0x2000 + 32 + 8 = 0x2028
      Check(run(2u, 4u, 0u, 0x2028u) && snapshot.buffers[0].dwords[2] == 0x1234u &&
                reads.count == 1u &&
                snapshot.specialization_reads ==
                    std::vector<std::pair<uint64_t, uint64_t>>{{0x2028u, 4u}},
            "mode 0 indexed LoadBufferU32x2 failed to read and capture");
      Check(run(4u, 4u, 0u, 0u) && snapshot.buffers[0].dwords[2] == 0u && reads.count == 0u,
            "mode 0 out-of-bounds index read guest memory");
    } else if (mode == 1u) {
      Check(run(1u, 2u, 0u, 0x2018u) && snapshot.buffers[0].dwords[2] == 0x1234u && reads.count == 1u,
            "mode 1 indexed LoadBufferU32x2 failed");
      Check(run(2u, 2u, 0u, 0u) && snapshot.buffers[0].dwords[2] == 0u && reads.count == 0u,
            "mode 1 OOB index read guest memory");
    } else if (mode == 2u) {
      Check(run(3u, 1u, 0u, 0x2038u) && snapshot.buffers[0].dwords[2] == 0x1234u && reads.count == 1u,
            "mode 2 indexed LoadBufferU32x2 failed");
      Check(run(3u, 0u, 0u, 0u) && snapshot.buffers[0].dwords[2] == 0u && reads.count == 0u,
            "mode 2 zero-records read guest memory");
    } else {
      // mode 3 raw: stride=0, soff=8, rec=20 => rem=12; comp_offset=8 <= 12-4 => in bounds at 0x2010
      Check(run(0u, 20u, 8u, 0x2010u) && snapshot.buffers[0].dwords[2] == 0x1234u && reads.count == 1u,
            "mode 3 raw LoadBufferU32x2 in-bounds failed");
      Check(run(0u, 19u, 8u, 0u) && snapshot.buffers[0].dwords[2] == 0u && reads.count == 0u,
            "mode 3 raw LoadBufferU32x2 out-of-bounds read guest memory");
    }
  }
}

void TestExactReciprocalDescriptorArithmetic() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  auto &block = AddValueBlock(program);
  for (const float divisor : {64.f, 128.f, 256.f, 512.f,
                              std::numeric_limits<float>::min(),
                              std::bit_cast<float>(253u << 23u)}) {
    auto &reciprocal = block.AppendNewInst(ValueOpcode::FPRecipIFlag32, {Value::F32(divisor)});
    uint32_t result = 0;
    Check(EvaluateSrtValue(program, {}, Value(&reciprocal), result) &&
              result == std::bit_cast<uint32_t>(1.f / divisor),
          "power-of-two reciprocal was not exact");
  }
  for (const float divisor : {0.f, 3.f, -64.f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::denorm_min(),
                              std::bit_cast<float>(254u << 23u)}) {
    auto &reciprocal = block.AppendNewInst(ValueOpcode::FPRecipIFlag32, {Value::F32(divisor)});
    uint32_t result = 0;
    Check(!EvaluateSrtValue(program, {}, Value(&reciprocal), result),
          "unsupported reciprocal rounding or exceptional input was accepted");
  }
}

void TestUnbasedFlatCacheHitMaterializes() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto plan = UnbasedFlatPlan();
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, {}, snapshot, specialization),
        "unbased FLAT stage materialization failed");
  Check(snapshot.buffers.empty() && snapshot.images.empty(),
        "unbased FLAT plan produced unexpected descriptors");
}

void TestNarrowedExecConjunctDescriptorRead() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 1;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  auto &entry = AddValueBlock(program);
  auto &work = AddValueBlock(program);
  auto &exit_blk = AddValueBlock(program);
  const auto emit = [](Block &block, ValueOpcode op, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(op, args));
  };
  const auto bound = emit(entry, ValueOpcode::GetUserData, {Value(ScalarReg(0))});
  const auto tid = emit(entry, ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
  const auto outer = emit(entry, ValueOpcode::ULessThan32, {tid, Value(32u)});
  auto &handle = entry.AppendNewInst(ValueOpcode::GetBufferResource,
      {Value(0x1000u), Value(8u << 16u), Value(1u), Value(0x16204u)});
  program.memory_info.push_back(
      {.kind = ResourceKind::Buffer, .data_dwords = 2u, .planning_only = true});
  auto &pair = entry.AppendNewInst(ValueOpcode::LoadBufferU32x2,
      {Value(&handle), Value(0u), Value(0u), Value(0u), outer});
  pair.SetFlags(MemoryFlags{.index = 0});
  const auto lo = emit(entry, ValueOpcode::CompositeExtractU32x2, {Value(&pair), Value(0u)});
  const auto hi = emit(entry, ValueOpcode::CompositeExtractU32x2, {Value(&pair), Value(1u)});
  const auto masked_lo = emit(entry, ValueOpcode::SelectU32, {outer, lo, tid});
  const auto masked_hi = emit(entry, ValueOpcode::SelectU32, {outer, hi, Value(0u)});
  const auto out_of_range = emit(entry, ValueOpcode::UGreaterThanEqual32, {tid, bound});
  const auto active = emit(entry, ValueOpcode::LogicalAnd,
      {emit(entry, ValueOpcode::LogicalNot, {out_of_range}), outer});
  const auto cond = emit(entry, ValueOpcode::ConditionRef, {active});
  program.blocks[0]->SetCondition(cond);
  program.blocks[0]->terminator.kind = TerminatorKind::ConditionalBranch;
  program.blocks[0]->terminator.true_block = &work;
  program.blocks[0]->terminator.false_block = &exit_blk;
  program.blocks[1]->id = 1;
  program.blocks[1]->terminator.kind = TerminatorKind::Return;
  program.blocks[2]->id = 2;
  program.blocks[2]->terminator.kind = TerminatorKind::Return;

  const auto base_lo = emit(work, ValueOpcode::ReadFirstLane, {masked_lo, active});
  const auto base_hi = emit(work, ValueOpcode::ReadFirstLane, {masked_hi, active});
  DescriptorSource source;
  source.dwords = {base_lo, base_hi, Value(4u), Value(0x16204u)};
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0});
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  auto &output = work.AppendNewInst(ValueOpcode::GetBufferResource,
      {base_lo, base_hi, Value(4u), Value(0x16204u)});
  work.AppendNewInst(ValueOpcode::LoadBufferU32,
      {Value(&output), Value(0u), Value(0u), Value(0u), active})
      .SetFlags(MemoryFlags{.index = 1});

  auto plan = Extract(program);
  Check(plan.capture_specialization_reads && !plan.control_flow.empty(),
        "narrowed EXEC conjunct plan lost its capture or control flow");
  {
    uint32_t reads = 0;
    FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
      ++*static_cast<uint32_t *>(data);
      if (address == 0x1000u) { words[0] = 0x4000u; return true; }
      if (address == 0x1004u) { words[0] = 0x10u; return true; }
      return false;
    }, &reads);
    ResourceSnapshot snapshot;
    ResourceSpecialization specialization;
    const std::array<uint32_t, 1> zero_bound{0u};
    Check(MaterializeResources(plan, {.user_data = zero_bound}, snapshot, specialization) &&
              reads == 0u && snapshot.buffers[0].dwords[0] == 0u,
          "zero-bound narrowed EXEC block stayed active");
    const std::array<uint32_t, 1> active_bound{8u};
    Check(MaterializeResources(plan, {.user_data = active_bound}, snapshot, specialization) &&
              reads == 2u && snapshot.buffers[0].dwords[0] == 0x4000u &&
              snapshot.buffers[0].dwords[1] == 0x10u &&
              snapshot.specialization_reads ==
                  std::vector<std::pair<uint64_t, uint64_t>>{{0x1000u, 4u}, {0x1004u, 4u}},
          "narrowed EXEC conjunct descriptor did not resolve outer masked reads");
  }
}

void TestWrittenDescriptorPredicateReads(bool memory_condition) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 1;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &handle = block.AppendNewInst(ValueOpcode::GetAddressResource,
                                     {Value(0x1000u), Value(0u)});
  auto &offset = block.AppendNewInst(ValueOpcode::GetUserData,
                                     {Value(static_cast<ScalarReg>(0))});
  auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32,
      {Value(&handle), Value(&offset), Value(0u), Value(false)});
  read.SetFlags(MemoryFlags{.index = 0});
  DescriptorSource source;
  source.dwords = {Value(&read), Value(0u), Value(4u), Value(0u)};
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .written = true});
  // Only memory-derived host decisions capture their descriptor reads.
  auto &condition = block.AppendNewInst(ValueOpcode::IEqual32,
      {memory_condition ? Value(&read) : Value(&offset),
       Value(memory_condition ? 0x8000u : 4u)});
  auto &store_block = AddValueBlock(program);
  AddValueBlock(program);
  program.blocks[0]->SetCondition(Value(&condition));
  program.blocks[0]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  program.blocks[0]->terminator.true_block = program.blocks[1];
  program.blocks[0]->terminator.false_block = program.blocks[2];
  program.blocks[1]->id = 1;
  program.blocks[1]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  program.blocks[2]->id = 2;
  program.blocks[2]->terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  auto &output = store_block.AppendNewInst(ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
  store_block.AppendNewInst(ValueOpcode::StoreBufferU32,
      {Value(&output), Value(0u), Value(0u), Value(0u), Value(1u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  auto plan = Extract(program);
  Check(plan.capture_specialization_reads == memory_condition && !plan.control_flow.empty(),
        "conditional writable descriptor used the wrong memory dependency policy");
  struct Reads { uint32_t count = 0; bool readable = false; } reads;
  const std::array<uint32_t, 1> user_data{4u};
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (!reads.readable || address != 0x1004u) return false;
        words[0] = 0x8000u;
        return true;
      }, &reads);
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const bool readable : {false, true}) {
    reads = {.readable = readable};
    // The predicate and the descriptor share one read. An unreadable one is zero, which
    // makes a memory predicate skip the store block and leave its descriptor inactive.
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              reads.count == 1,
          "writable descriptor repeated or skipped its shared read");
    Check(snapshot.buffers[0].dwords[0] == (readable ? 0x8000u : 0u) &&
              snapshot.specialization_reads == (memory_condition
                  ? std::vector<std::pair<uint64_t, uint64_t>>{{0x1004u, 4u}}
                  : std::vector<std::pair<uint64_t, uint64_t>>{}),
          "writable descriptor lost its address or captured an immutable predicate");
  }
}

void TestFailedMaterializationRejectsStage() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto plan = UserDataBufferPlan();
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(!MaterializeResources(plan, {}, snapshot, specialization),
        "missing runtime user data did not reject the cached stage");
}

void TestSharedControlPredicates() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  constexpr uint32_t depth = 8;
  for (const auto operation : {ValueOpcode::LogicalAnd, ValueOpcode::LogicalOr}) {
    Program program;
    program.user_data_count = 1;
    program.srt_plan_complete = program.resource_tracking_complete = true;
    auto &block = AddValueBlock(program);
    const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
      return Value(&block.AppendNewInst(opcode, args));
    };
    const auto user = emit(ValueOpcode::GetUserData, {Value(ScalarReg(0))});
    const auto uniform = emit(ValueOpcode::INotEqual32, {user, Value(0u)});
    const auto lane = emit(ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    auto varying = emit(ValueOpcode::INotEqual32, {lane, Value(0u)});
    // Both failed and partially uniform subgraphs share their operands exponentially.
    for (uint32_t i = 0; i < depth; ++i)
      varying = emit(ValueOpcode::LogicalOr, {varying, varying});
    auto condition = emit(operation, {varying, uniform});
    for (uint32_t i = 0; i < depth; ++i)
      condition = emit(ValueOpcode::LogicalOr, {condition, condition});
    condition = emit(ValueOpcode::LogicalNot, {condition});
    condition = emit(ValueOpcode::ConditionRef, {condition});
    for (uint32_t i = 0; i < 3; ++i) AddValueBlock(program);
    for (uint32_t i = 0; i < 2; ++i) {
      program.blocks[i]->SetCondition(condition);
      program.blocks[i]->terminator.kind = TerminatorKind::ConditionalBranch;
      program.blocks[i]->terminator.true_block = program.blocks[i == 0 ? 1 : 3];
      program.blocks[i]->terminator.false_block = program.blocks[2];
    }
    auto plan = Extract(program);
    Check(plan.value_storage.size() <= 2u * depth + 12u &&
              plan.control_flow.size() == 4 &&
              plan.control_flow[0].condition == plan.control_flow[1].condition &&
              !plan.capture_specialization_reads,
          "shared predicates expanded into trees or retained varying dependencies");
    for (const uint32_t flag : {0u, 1u}) {
      const std::array<uint32_t, 1> user_data{flag};
      uint32_t result = 99;
      const bool conjunction = operation == ValueOpcode::LogicalAnd;
      const bool known = conjunction ? flag == 0 : flag != 0;
      Check(EvaluateSrtValue(plan, {.user_data = user_data}, plan.control_flow[0].condition, result) == known &&
                (!known || result == uint32_t{conjunction}),
            "shared predicate changed its uniform factor or cached runtime values");
      Check(ReachedBlocks(plan, {.user_data = user_data}) == (known
                    ? (conjunction ? std::vector<uint8_t>{1, 1, 0, 1}
                                   : std::vector<uint8_t>{1, 0, 1, 0})
                    : std::vector<uint8_t>{1, 1, 1, 1}),
            "shared predicate skipped an unknown branch or followed a rejected branch");
    }
  }
}

void TestNestedExecPredicatesReuseReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  constexpr uint32_t depth = 12;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 3; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &use = *program.blocks[1];
  auto &exit = *program.blocks[2];
  const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&entry.AppendNewInst(opcode, args));
  };
  const auto lane = emit(ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
  const auto address = emit(ValueOpcode::GetAddressResource, {Value(0x1000u), Value(0u)});
  const auto count = emit(ValueOpcode::LoadAddressU32,
      {address, Value(0u), Value(0u), Value(true)});
  count.Instruction()->SetFlags(MemoryFlags{.index = 0});
  auto condition = emit(ValueOpcode::LogicalNot,
      {emit(ValueOpcode::ULessThanEqual32, {count, lane})});
  // A compact shared DAG must not become a tree of fresh EXEC evaluations.
  for (uint32_t i = 0; i < depth; ++i) {
    const auto mask = emit(ValueOpcode::INotEqual32, {lane, Value(i)});
    condition = emit(ValueOpcode::LogicalAnd,
        {mask, emit(ValueOpcode::LogicalOr, {condition, condition})});
  }
  entry.SetCondition(condition);
  entry.terminator.kind = TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &use;
  entry.terminator.false_block = &exit;
  entry.AddBranch(&use);
  entry.AddBranch(&exit);
  use.terminator.kind = TerminatorKind::Branch;
  use.terminator.true_block = &exit;
  use.AddBranch(&exit);
  DescriptorSource source;
  source.dwords = {Value(0x8000u), Value(1u << 16u), Value(16u), Value(3u << 28u)};
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .read = true});
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  const auto buffer = Value(&use.AppendNewInst(ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]}));
  use.AppendNewInst(ValueOpcode::LoadBufferU32,
      {buffer, Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  auto plan = Extract(program);
  struct Reads { uint32_t value = 0; bool readable = true; uint32_t count = 0; } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &reads = *static_cast<Reads *>(data);
        ++reads.count;
        if (!reads.readable || address != 0x1000u || words.size() != 1) return false;
        words[0] = reads.value;
        return true;
      }, &reads);
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const auto state : {Reads{64u, true}, Reads{0u, true}, Reads{64u, false}, Reads{64u, true}}) {
    reads = state;
    Check(MaterializeResources(plan, {}, snapshot, specialization),
          "nested EXEC predicates rejected a valid resource snapshot");
    // An unreadable count reads as zero.
    const bool inactive = !reads.readable || reads.value == 0;
    Check(snapshot.buffers[0].dwords[0] == (inactive ? 0u : 0x8000u),
          "nested EXEC predicates lost an unknown branch or retained stale runtime facts");
    Check(reads.count == 1 && snapshot.specialization_reads ==
              std::vector<std::pair<uint64_t, uint64_t>>{{0x1000u, 4u}},
          "EXEC contexts repeated a mask-independent scalar read");
  }
}

void TestFiniteImageRefreshReusesScalarReads() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &block = AddValueBlock(program);
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &handle = block.AppendNewInst(ValueOpcode::GetAddressResource,
                                     {Value(0x1000u), Value(0u)});
  auto &srt = block.AppendNewInst(ValueOpcode::GetSrtResource);
  for (uint32_t index = 0; index < 3; ++index) {
    auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32,
        {Value(&handle), Value(index * 4u), Value(0u), Value(true)});
    read.SetFlags(MemoryFlags{.index = 0});
    program.srt_reads.push_back({Value(&read), index});
    auto &flat = block.AppendNewInst(ValueOpcode::ReadConst,
                                     {Value(&srt), Value(index)});
    DescriptorSource source;
    source.dword_count = 8;
    source.dwords.fill(Value(0u));
    source.dwords[0] = Value(&flat);
    source.dwords[1] = Value(static_cast<uint32_t>(
        Libs::Graphics::Prospero::BufferFormat::k32_32_32_32Float) << 20u);
    source.dwords[3] = Value(Libs::Graphics::DstSel(4, 5, 6, 7) |
        (static_cast<uint32_t>(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u));
    program.descriptor_sources.push_back(source);
  }
  DescriptorSource root;
  root.dword_count = 8;
  root.dwords.fill(Value(0u));
  root.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1, 2, 1};
  program.descriptor_sources.push_back(root);
  program.info.images.push_back({
      .source = 3,
      .resource_class = ImageResourceClass::Sampled,
      .numeric_class = Libs::Graphics::Prospero::TextureNumericClass::Float,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D});
  auto plan = Extract(program);
  struct Reads {
    std::array<uint32_t, 3> words{0x100u, 0x200u, 0x200u};
    std::array<uint32_t, 3> counts{};
  } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        if (words.size() != 1 || address < 0x1000u || address >= 0x100cu ||
            (address & 3u) != 0) return false;
        auto &reads = *static_cast<Reads *>(data);
        const auto index = (address - 0x1000u) / 4u;
        ++reads.counts[index];
        words[0] = reads.words[index];
        return true;
      }, &reads);
  const SrtRuntime runtime;
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  const auto capacities = [&] {
    return std::array{snapshot.images.capacity(), snapshot.flattened_srt.capacity(),
                      snapshot.specialization_reads.capacity(), specialization.images.capacity()};
  };
  const auto check_mapping = [&](std::array<uint32_t, 4> ordinals) {
    const auto offset = specialization.images[0].indirect_mapping_offset;
    Check(snapshot.images.size() == 2 && snapshot.flattened_srt[offset] == 4,
          "finite image candidates were not deduplicated");
    for (uint32_t key = 0; key < ordinals.size(); ++key) {
      Check(snapshot.flattened_srt[offset + 1u + key * 2u] == key &&
                snapshot.flattened_srt[offset + 2u + key * 2u] == ordinals[key],
            "finite image selector mapping is stale or incorrect");
    }
  };
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "finite image materialization failed");
  Check(reads.counts == std::array<uint32_t, 3>{1, 1, 1} &&
            snapshot.specialization_reads.size() == 3,
        "finite image candidates repeated or skipped scalar reads");
  check_mapping({0, 1, 1, 1});
  const auto warm_capacities = capacities();
  reads.words = {0x300u, 0x300u, 0x400u};
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "finite image refresh failed after descriptor changes");
  Check(reads.counts == std::array<uint32_t, 3>{2, 2, 2} &&
            snapshot.specialization_reads.size() == 3 &&
            snapshot.images[0].dwords[0] == 0x300u && snapshot.images[1].dwords[0] == 0x400u,
        "finite image refresh retained old scalar values or repeated reads");
  check_mapping({0, 0, 1, 0});
  Check(capacities() == warm_capacities,
        "finite image refresh grew reusable resource storage after warmup");
}

void TestEmptyTraversalSkipsUnmappedDescriptor(bool independent_mask, bool counted_loop = false) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 6; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &loop = *program.blocks[1];
  auto &body = *program.blocks[2];
  auto &merge = *program.blocks[3];
  auto &use = *program.blocks[4];
  auto &exit = *program.blocks[5];
  const auto emit = [](Block &block, ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto branch = [](Block &block, Block &target, Value condition = {}, Block *other = nullptr) {
    block.terminator.kind = other ? TerminatorKind::ConditionalBranch : TerminatorKind::Branch;
    block.terminator.true_block = &target;
    block.terminator.false_block = other;
    if (other) block.SetCondition(condition);
    block.AddBranch(&target);
    if (other) block.AddBranch(other);
  };
  Value lane, active, initial;
  if (!counted_loop) {
    lane = emit(entry, ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    active = emit(entry, ValueOpcode::INotEqual32, {lane, Value(0u)});
    const auto initial_mask = independent_mask
        ? emit(entry, ValueOpcode::IEqual32, {lane, Value(0u)}) : active;
    initial = emit(entry, ValueOpcode::SelectU32,
        {initial_mask, Value(UINT32_MAX), Value(0u)});
  }
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
  const auto address = emit(entry, ValueOpcode::GetAddressResource, {Value(0x1000u), Value(0u)});
  const auto count = emit(entry, ValueOpcode::LoadAddressU32,
      {address, Value(0u), Value(0u), Value(true)});
  count.Instruction()->SetFlags(MemoryFlags{.index = 0});
  if (counted_loop) {
    branch(entry, loop);
  } else {
    const auto rejected = emit(entry, ValueOpcode::ULessThanEqual32, {count, lane});
    const auto accepted = emit(entry, ValueOpcode::LogicalNot, {rejected});
    branch(entry, loop, emit(entry, ValueOpcode::LogicalAnd, {active, accepted}), &merge);
  }

  // A nonempty traversal contains a varying loop-carried value. Its cycle must
  // remain unknown; only the proven empty traversal can select the bypass arm.
  auto &carried = loop.AppendNewInst(ValueOpcode::Phi);
  carried.SetFlags(Type::U32);
  const auto next = emit(body, ValueOpcode::IAdd32, {Value(&carried), Value(1u)});
  carried.AddPhiOperand(&entry, counted_loop ? Value(0u) : lane);
  carried.AddPhiOperand(&body, next);
  const auto condition = counted_loop
      ? emit(loop, ValueOpcode::ULessThan32, {Value(&carried), count})
      : emit(loop, ValueOpcode::INotEqual32, {Value(&carried), Value(UINT32_MAX)});
  branch(loop, counted_loop ? use : body, condition, &merge);
  loop.terminator.loop_header = true;
  loop.terminator.continue_block = &body;
  loop.terminator.merge_block = &merge;
  branch(body, loop);
  if (counted_loop) {
    branch(merge, exit);
    branch(use, body);
  } else {
    auto &selected = merge.AppendNewInst(ValueOpcode::Phi);
    selected.SetFlags(Type::U32);
    selected.AddPhiOperand(&entry, initial);
    selected.AddPhiOperand(&loop, Value(&carried));
    const auto valid = emit(merge, ValueOpcode::INotEqual32, {Value(&selected), Value(UINT32_MAX)});
    branch(merge, use, emit(merge, ValueOpcode::LogicalAnd, {active, valid}), &exit);
    branch(use, exit);
  }
  DescriptorSource source;
  const auto descriptor_address = emit(use, ValueOpcode::GetAddressResource,
      {Value(0x2000u), Value(0u)});
  for (uint32_t i = 0; i < 4; ++i) {
    const auto index = static_cast<uint32_t>(program.memory_info.size());
    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress, .planning_only = true});
    source.dwords[i] = emit(use, ValueOpcode::LoadAddressU32,
        {descriptor_address, Value(i * 4u), Value(0u), Value(true)});
    source.dwords[i].Instruction()->SetFlags(MemoryFlags{.index = index});
  }
  source.dword_count = 4;
  program.descriptor_sources.push_back(source);
  program.info.buffers.push_back({.source = 0, .read = true});
  const auto buffer_index = static_cast<uint32_t>(program.memory_info.size());
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  const auto buffer = emit(use, ValueOpcode::GetBufferResource,
      {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
  emit(use, ValueOpcode::LoadBufferU32, {buffer, Value(0u), Value(0u), Value(0u), Value(true)})
      .Instruction()->SetFlags(MemoryFlags{.index = buffer_index});
  auto plan = Extract(program);
  struct Reads { uint32_t count = 0; bool readable = true; uint32_t descriptors = 0; } reads;
  FakeGuestMemory fake(+[](void *data, uint64_t address, std::span<uint32_t> words) {
        constexpr std::array<uint32_t, 4> descriptor{0x8000u, 1u << 16u, 16u,
                                                   (3u << 28u) | 0x4dfacu};
        auto &reads = *static_cast<Reads *>(data);
        if (address == 0x1000u && reads.readable) {
          words[0] = reads.count;
          return true;
        }
        if (address < 0x2000u || address >= 0x2010u || address % 4u || words.size() != 1)
          return false;
        ++reads.descriptors;
        words[0] = descriptor[(address - 0x2000u) / 4u];
        return true;
      }, &reads);
  const SrtRuntime runtime;
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  for (const auto state : {Reads{0u, true}, Reads{4u, true}, Reads{4u, false}, Reads{0u, true}}) {
    reads = state;
    if (!counted_loop) {
      uint32_t condition = 99;
      Check(!EvaluateSrtValue(plan, runtime, plan.control_flow[3].condition, condition),
            "direct merge evaluation used missing or previous runtime reachability");
    }
    Check(MaterializeResources(plan, runtime, snapshot, specialization),
          "partial traversal proof rejected a valid resource snapshot");
    // An unreadable count reads as zero.
    const bool inactive = !independent_mask && (!reads.readable || reads.count == 0u);
    Check(snapshot.buffers[0].dwords[0] == (inactive ? 0u : 0x8000u),
          "empty traversal kept its descriptor or an uncertain traversal lost it");
    Check(specialization.buffers[0].zero_stride_oob == inactive,
          "inactive traversal did not expose dead vector reads to specialization");
    Check(reads.descriptors == (inactive ? 0u : 4u),
          "inactive traversal read its descriptor or an uncertain traversal skipped it");
    if (inactive) {
      Check(!snapshot.specialization_reads.empty(), "empty traversal lost its captured scalar read");
      for (const auto &read : snapshot.specialization_reads)
        Check(read == std::pair<uint64_t, uint64_t>{0x1000u, 4u},
              "empty traversal proof captured an unrelated memory range");
    }
  }
}

void TestCyclicControlPredicatesRemainUnknown() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 4; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &left = *program.blocks[1];
  auto &right = *program.blocks[2];
  auto &exit = *program.blocks[3];
  const auto lane = Value(&entry.AppendNewInst(ValueOpcode::GetBuiltin,
      {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)}));
  const auto u = Value(&entry.AppendNewInst(ValueOpcode::INotEqual32, {lane, Value(0u)}));
  const auto v = Value(&entry.AppendNewInst(ValueOpcode::INotEqual32, {lane, Value(1u)}));
  auto &p = left.AppendNewInst(ValueOpcode::Phi);
  auto &q = right.AppendNewInst(ValueOpcode::Phi);
  p.SetFlags(Type::U1);
  q.SetFlags(Type::U1);
  const auto a = Value(&left.AppendNewInst(ValueOpcode::LogicalAnd, {u, Value(&p)}));
  const auto b = Value(&right.AppendNewInst(ValueOpcode::LogicalAnd, {v, Value(&q)}));
  p.AddPhiOperand(&entry, Value(true));
  p.AddPhiOperand(&right, b);
  q.AddPhiOperand(&entry, Value(true));
  q.AddPhiOperand(&left, a);
  const auto branch = [](Block &block, Value condition, Block &yes, Block &no) {
    block.SetCondition(condition);
    block.terminator.kind = TerminatorKind::ConditionalBranch;
    block.terminator.true_block = &yes;
    block.terminator.false_block = &no;
    block.AddBranch(&yes);
    block.AddBranch(&no);
  };
  // Two loop entries have no single header whose Phi can be discarded up front.
  branch(entry, u, left, right);
  branch(left, a, right, exit);
  branch(right, b, left, exit);
  auto plan = Extract(program);
  uint32_t value = 99;
  Check(!EvaluateSrtValue(plan, {}, plan.control_flow[1].condition, value) &&
            !EvaluateSrtValue(plan, {}, plan.control_flow[2].condition, value),
        "cyclic varying control acquired an unsupported uniform value");
  Check(ReachedBlocks(plan, {}) == std::vector<uint8_t>({1, 1, 1, 1}),
        "cyclic control lost a possible branch during reachability");
}

void TestBackEdgeReachesPhiPredecessor() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 3;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  for (uint32_t i = 0; i < 4; ++i) AddValueBlock(program);
  auto &entry = *program.blocks[0];
  auto &header = *program.blocks[1];
  auto &body = *program.blocks[2];
  auto &exit = *program.blocks[3];
  const auto branch = [](Block &block, Block &target, Value condition = {}, Block *other = nullptr) {
    block.terminator.kind = other ? TerminatorKind::ConditionalBranch : TerminatorKind::Branch;
    block.terminator.true_block = &target;
    block.terminator.false_block = other;
    if (other) block.SetCondition(condition);
    block.AddBranch(&target);
    if (other) block.AddBranch(other);
  };
  // header: p = Phi(entry: 0, body: 1); table[1] == p enters body, which returns to header. The
  // first pass evaluates p and loads table[1] before body is reached; the walk must revisit both,
  // capture the load once and reach exit, which loads table[0].
  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  const auto table = Value(&entry.AppendNewInst(ValueOpcode::GetAddressResource,
      {Value(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(0))})),
       Value(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(1))}))}));
  const auto load = [&](Block &block, uint32_t offset) -> Inst & {
    auto &read = block.AppendNewInst(ValueOpcode::LoadAddressU32, {table, Value(offset), Value(0u), Value(true)});
    read.SetFlags(MemoryFlags{.index = 0});
    return read;
  };
  auto &p = header.AppendNewInst(ValueOpcode::Phi);
  p.SetFlags(Type::U32);
  p.AddPhiOperand(&entry, Value(0u));
  p.AddPhiOperand(&body, Value(1u));
  branch(entry, header);
  branch(header, body, Value(&header.AppendNewInst(ValueOpcode::IEqual32, {Value(&load(header, 4u)), Value(&p)})),
         &exit);
  branch(body, header);
  exit.terminator.kind = TerminatorKind::Return;
  program.srt_reads.push_back({Value(&load(exit, 0u)), 0});
  exit.AppendNewInst(ValueOpcode::ReadConst,
                     {Value(&exit.AppendNewInst(ValueOpcode::GetSrtResource)), Value(0u)});
  auto plan = Extract(program);
  Check(plan.control_flow.size() == 4 && plan.control_phi_predecessors.size() == 1,
        "back-edge plan lost its control flow or Phi");
  plan.capture_specialization_reads = true;
  const std::array<uint32_t, 2> user_data{0x1000u, 0u};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  {
    // The table is unmapped: its loads read zero instead of faulting the walk.
    FakeGuestMemory unmapped;
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              snapshot.flattened_srt == std::vector<uint32_t>{0u},
          "faulting load in a reachable block did not read zero");
  }
  for (uint32_t selected : {0u, 1u}) {
    FakeGuestMemory fake(+[](void *userdata, uint64_t address, std::span<uint32_t> words) {
          words[0] = address == 0x1000u ? 0x5678u : *static_cast<uint32_t *>(userdata);
          return address == 0x1000u || address == 0x1004u;
        }, &selected);
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              snapshot.flattened_srt == std::vector<uint32_t>{0x5678u},
          "back edge to an evaluated Phi left its exit unreachable");
    Check(snapshot.specialization_reads ==
              std::vector<std::pair<uint64_t, uint64_t>>{{0x1004u, 4u}, {0x1000u, 4u}},
          "Phi restart kept the loads of the abandoned pass");
    Check(ReachedBlocks(plan, {.user_data = user_data}) ==
              (selected == 0u ? std::vector<uint8_t>{1, 1, 1, 1} : std::vector<uint8_t>{1, 1, 0, 1}),
          "Phi restart followed a rejected edge or missed a reachable one");
  }
}

void TestEmptyScalarBufferSpecialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  struct Fixture {
    Program program;
    std::vector<std::pair<Inst *, Type>> uses;
    Inst *nonnull = nullptr;
  };
  const auto make_fixture = [] {
    Fixture fixture;
    auto &program = fixture.program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = program.resource_tracking_complete = true;
    program.user_data_count = 4u;
    auto &block = AddValueBlock(program);
    DescriptorSource source;
    source.dword_count = 4u;
    for (uint32_t word = 0; word < 4u; ++word)
      source.dwords[word] = Value(&block.AppendNewInst(ValueOpcode::GetUserData,
          {Value(static_cast<ScalarReg>(word))}));
    program.descriptor_sources.push_back(source);
    program.info.buffers.push_back({.source = 0u, .read = true, .scalar = true});
    const auto table = Value(&block.AppendNewInst(ValueOpcode::GetBufferResource,
        {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]}));
    std::array<Value, 4> words;
    for (uint32_t word = 0; word < 4u; ++word) {
      program.memory_info.push_back({.kind = ResourceKind::ScalarBuffer, .resource = 0u,
                                     .offset = word * 4u});
      auto &read = block.AppendNewInst(ValueOpcode::ReadConstBuffer, {table, Value(0u)});
      read.SetFlags(MemoryFlags{.index = word});
      words[word] = Value(&read);
    }
    const auto handle = Value(&block.AppendNewInst(ValueOpcode::GetBufferResource,
        {words[0], words[1], words[2], words[3]}));
    for (const auto opcode : {ValueOpcode::ReadConstBuffer, ValueOpcode::LoadBufferU8,
                              ValueOpcode::LoadBufferU16, ValueOpcode::LoadBufferU32,
                              ValueOpcode::LoadBufferU32x2, ValueOpcode::LoadBufferU32x3,
                              ValueOpcode::LoadBufferU32x4}) {
      const auto index = static_cast<uint32_t>(program.memory_info.size());
      program.memory_info.push_back({.kind = ResourceKind::IndirectBuffer, .resource = UINT32_MAX,
          .data_dwords = BufferComponentCount(opcode),
          .data_bits = opcode == ValueOpcode::LoadBufferU8 ? 8u : opcode == ValueOpcode::LoadBufferU16 ? 16u : 32u,
          .formatted = opcode == ValueOpcode::LoadBufferU32});
      auto &read = opcode == ValueOpcode::ReadConstBuffer
          ? block.AppendNewInst(opcode, {handle, Value(0u)})
          : block.AppendNewInst(opcode, {handle, Value(0u), Value(0u), Value(0u), Value(true)});
      read.SetFlags(MemoryFlags{.index = index});
      fixture.uses.emplace_back(&block.AppendNewInst(ValueOpcode::Identity, {Value(&read)}), read.GetType());
    }
    const auto nonnull = Value(&block.AppendNewInst(ValueOpcode::GetBufferResource,
        {words[0], words[1], words[2], Value(1u)}));
    auto &read = block.AppendNewInst(ValueOpcode::ReadConstBuffer, {nonnull, Value(0u)});
    read.SetFlags(MemoryFlags{.index = 4u});
    fixture.nonnull = &block.AppendNewInst(ValueOpcode::Identity, {Value(&read)});
    return fixture;
  };
  auto fixture = make_fixture();
  auto plan = Extract(fixture.program);
  std::array<uint32_t, 4> descriptor{0x1000u, 8u << 16u, 0u, 3u << 28u};
  uint32_t reads = 0u;
  const SrtRuntime runtime{.user_data = descriptor, .userdata = &reads,
                           .read_specialization_memory = RejectSpecializationRead};
  FakeGuestMemory fake(RejectSpecializationRead, &reads);
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization, empty, populated;
  for (const uint32_t records : {0u, 1u, 0x20000000u, 0u}) {
    descriptor[2] = records;
    Check(MaterializeResources(plan, runtime, snapshot, specialization) && reads == 0u &&
              specialization.buffers[0].scalar_empty == (records == 0u),
          "scalar emptiness read table contents or truncated its 64-bit byte size");
    if (records == 0u) {
      if (empty.buffers.empty()) empty = specialization;
      else Check(specialization == empty, "returning to an empty scalar table changed its specialization");
    }
    else if (records == 1u) populated = specialization;
    else Check(specialization == populated, "nonempty scalar size created a shader permutation");
    auto current = make_fixture();
    ApplyResourceSpecialization(current.program, specialization);
    for (const auto &[use, type] : current.uses) {
      const auto value = use->Arg(0).Resolve();
      Check(value.GetType() == type, "empty scalar-table folding changed the load result type");
      if (records != 0u) {
        Check(value.TryInstruction() != nullptr && BufferAccessOf(value.Instruction()->GetOpcode()) == BufferAccess::Read,
              "nonempty scalar table lost a runtime buffer load");
      } else if (value.IsImmediate()) {
        Check(value == Value(uint8_t{0}) || value == Value(uint16_t{0}) || value == Value(0u),
              "empty scalar table did not produce a typed zero");
      } else {
        for (size_t component = 0; component < value.Instruction()->NumArgs(); ++component)
          Check(value.Instruction()->Arg(component) == Value(0u),
                "empty scalar table retained a nonzero vector component");
      }
    }
    Check(current.nonnull->Arg(0).Resolve().TryInstruction() != nullptr,
          "a partly nonzero indirect descriptor was treated as unbound");
  }
  Check(empty != populated, "empty-to-populated scalar transition reused the folded specialization");
  plan.info.buffers[0].scalar = false;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            !specialization.buffers[0].scalar_empty,
        "vector-only resource acquired scalar-empty specialization");
  empty.buffers[0].indirect_root = 0u;
  empty.buffers.push_back(empty.buffers[0]);
  empty.buffers[1].scalar_empty = false;
  ApplyResourceSpecialization(fixture.program, empty);
  for (const auto &[use, type] : fixture.uses)
    Check(use->Arg(0).GetType() == type && use->Arg(0).Resolve().TryInstruction() != nullptr &&
              BufferAccessOf(use->Arg(0).ResolveInstruction()->GetOpcode()) == BufferAccess::Read,
          "empty root folded a scalar read with nonempty candidates");
}

void TestMixedSamplerVariantsShareRuntimeDescriptor() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  auto program = MixedSamplerProgram();
  auto plan = Extract(program);
  std::array<uint32_t, 2> user_data{0x11111111u, 0x22222222u};
  const SrtRuntime runtime{.user_data = user_data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "mixed sampler materialization failed");
  ApplyResourceSpecialization(program, specialization);
  const auto &samplers = program.info.samplers;
  Check(snapshot.samplers.size() == 2 && samplers.size() == 3 &&
            samplers[0].snapshot_index == 0 && samplers[1].snapshot_index == 1 &&
            samplers[2].snapshot_index == 1 &&
            samplers[0].source == plan.info.samplers[0].source &&
            samplers[1].source == plan.info.samplers[1].source &&
            samplers[2].source == samplers[1].source &&
            !samplers[1].force_point_filtering && samplers[2].force_point_filtering &&
            program.info.sampled_pairs[2].sampler == 2,
        "native sampler variants lost their source identity or binding order");
  const auto capacity = snapshot.samplers.capacity();
  user_data[1] = 0x33333333u;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            snapshot.samplers.size() == 2 && snapshot.samplers.capacity() == capacity &&
            snapshot.samplers[samplers[0].snapshot_index].dwords[0] == user_data[0] &&
            snapshot.samplers[samplers[1].snapshot_index].dwords[0] == user_data[1] &&
            snapshot.samplers[samplers[2].snapshot_index].dwords[0] == user_data[1],
        "sampler variants retained stale or duplicated descriptors after refresh");
}

// A storage table with filtered accesses materializes when its candidates share one swizzle,
// whatever their formats.
void TestIndirectStorageSwizzles() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using F = Libs::Graphics::Prospero::BufferFormat;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  const auto x001 = Libs::Graphics::DstSel(4, 0, 0, 1);
  for (const auto format : {F::k8UNorm, F::k8_8UNorm}) {
    DescriptorSource source;
    source.dword_count = 8u;
    source.dwords.fill(Value(0u));
    source.dwords[0] = Value(0x100u);
    source.dwords[1] = Value(uint32_t(format) << 20u);
    source.dwords[3] =
        Value(x001 | (uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u));
    program.descriptor_sources.push_back(source);
  }
  DescriptorSource root;
  root.dword_count = 8u;
  root.dwords.fill(Value(0u));
  root.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1};
  program.descriptor_sources.push_back(root);
  program.info.images.push_back({.source = 2u, .resource_class = ImageResourceClass::Storage,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
      .written = true, .unfiltered_access_only = false});
  auto plan = Extract(program);
  const SrtRuntime runtime{};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "indirect storage candidates sharing one swizzle were incompatible");
}

// A storage swizzle that fills only the channels an unconverted format lacks becomes the identity.
void TestStorageFillSwizzle() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::DstSel;
  using F = Libs::Graphics::Prospero::BufferFormat;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 2u;
  auto &block = AddValueBlock(program);
  DescriptorSource source;
  source.dword_count = 8u;
  source.dwords.fill(Value(0u));
  source.dwords[0] = Value(0x100u);
  source.dwords[1] = Value(&block.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(0))}));
  source.dwords[3] = Value(&block.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(1))}));
  program.descriptor_sources.push_back(source);
  program.info.images.push_back({.source = 0u, .resource_class = ImageResourceClass::Storage,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D, .written = true});
  auto plan = Extract(program);
  std::array<uint32_t, 2> data{};
  const SrtRuntime runtime{.user_data = data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  const auto x001 = DstSel(4, 0, 0, 1), xyz1 = DstSel(4, 5, 6, 1);
  struct Case { F format; uint32_t swizzle; uint32_t expected; };
  for (const auto test : {Case{F::k8UNorm, x001, ShaderImageIdentitySwizzle},
                          Case{F::k8_8UNorm, DstSel(4, 5, 0, 1), ShaderImageIdentitySwizzle},
                          Case{F::k8_8UNorm, x001, x001},
                          Case{F::k11_11_10Float, xyz1, ShaderImageIdentitySwizzle},
                          Case{F::k8_8_8_8UNorm, xyz1, xyz1},
                          Case{F::k16SInt, x001, x001}}) {
    data[0] = uint32_t(test.format) << 20u;
    data[1] = test.swizzle | (uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u);
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              specialization.images[0].shader_swizzle == test.expected,
          "a storage swizzle was dropped where it stores a channel, or kept where it only fills");
  }
}

void TestSignedStorageSpecialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using F = Libs::Graphics::Prospero::BufferFormat;
  using N = Libs::Graphics::Prospero::TextureNumericClass;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 1u;
  auto &block = AddValueBlock(program);
  DescriptorSource source;
  source.dword_count = 8u;
  source.dwords.fill(Value(0u));
  source.dwords[0] = Value(0x100u);
  source.dwords[1] = Value(&block.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(0))}));
  constexpr auto swizzle = Libs::Graphics::DstSel(5, 4, 1, 0);
  source.dwords[3] = Value(swizzle |
      (uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u));
  program.descriptor_sources.push_back(source);
  program.info.images.push_back({.source = 0u, .resource_class = ImageResourceClass::Storage,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D, .written = true});
  auto plan = Extract(program);
  std::array<uint32_t, 1> data{};
  const SrtRuntime runtime{.user_data = data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization, signed16;
  for (const auto format : {F::k16SInt, F::k32SInt, F::k16SInt}) {
    data[0] = uint32_t(format) << 20u;
    Check(MaterializeResources(plan, runtime, snapshot, specialization),
          "write-only signed storage image failed materialization");
    const auto conversion = format == F::k16SInt ? format : F::kInvalid;
    const auto view = format == F::k16SInt ? F::k16UInt : F::k32UInt;
    Check(specialization.images[0].numeric_class == N::Uint &&
              specialization.images[0].conversion_format == conversion &&
              specialization.images[0].shader_swizzle == swizzle &&
              snapshot.images[0].dwords[1] == data[0] &&
              RawSignedStorageFormat(plan.info.images[0], format) == view,
          "signed storage specialization lost guest format, conversion, swizzle or raw view width");
    if (format == F::k16SInt) {
      if (signed16.images.empty()) signed16 = specialization;
      else Check(specialization == signed16, "signed storage format refresh retained a stale specialization");
    } else {
      Check(specialization != signed16, "signed 16/32-bit stores shared incompatible conversion state");
    }
    ApplyResourceSpecialization(program, specialization);
    const auto binding = DescriptorBindingForImage(program.info.images[0]);
    Check(binding && ImageBindingResourceClass(*binding) == ImageResourceClass::Storage,
          "signed storage conversion did not reuse the unsigned storage binding");
  }
  for (const auto format : {F::k8SInt, F::k16SInt, F::k32SInt}) {
    data[0] = uint32_t(format) << 20u;
    auto &image = plan.info.images[0];
    image.read = true;
    Check(RawSignedStorageFormat(image, format) == F::kInvalid &&
              !MaterializeResources(plan, runtime, snapshot, specialization),
          "signed raw storage view accepted a non-atomic read/write image");
    image.atomic = true;
    Check(RawSignedStorageFormat(image, format) == F::kInvalid &&
              MaterializeResources(plan, runtime, snapshot, specialization) == (format == F::k32SInt),
          "signed storage conversion changed atomic format eligibility");
    image.atomic64 = true;
    Check(RawSignedStorageFormat(image, format) == F::kInvalid &&
              !MaterializeResources(plan, runtime, snapshot, specialization),
          "signed 16/32-bit image acquired a 64-bit atomic raw view");
    image.resource_class = ImageResourceClass::Sampled;
    image.written = image.atomic = image.atomic64 = false;
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              specialization.images[0].numeric_class == N::Sint &&
              specialization.images[0].conversion_format == F::kInvalid &&
              Libs::Graphics::Prospero::NumBytesPerElement(format) ==
                  (format == F::k8SInt ? 1u : format == F::k16SInt ? 2u : 4u) &&
              RawSignedStorageFormat(image, format) == F::kInvalid,
          "storage conversion changed ordinary signed image reads");
    image.resource_class = ImageResourceClass::Storage;
    image.written = true;
    image.read = false;
  }
  // A 32-bit atomic accepts a k8UInt T# only where every use is an OR whose result is unused.
  auto &image = plan.info.images[0];
  image.read = image.atomic = true;
  for (const bool unread_or : {false, true}) {
    image.unread_or_only = unread_or;
    for (const auto format : {F::k8UInt, F::k16UInt, F::k8SInt}) {
      data[0] = uint32_t(format) << 20u;
      Check(MaterializeResources(plan, runtime, snapshot, specialization) ==
                (unread_or && format == F::k8UInt),
            "a 32-bit image atomic accepted a format it cannot update, or rejected an unread OR");
    }
  }
}

// One descriptor serves a store, an atomic that a user-data condition guards, and an image no
// block lists. Unreached, the atomic reads a zero descriptor instead of the RGBA8 format the
// others use; reached, it rejects that format.
void TestUnreachedImageIgnoresSharedDescriptor(bool atomic64) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;
  using Libs::Graphics::Prospero::BufferFormat;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = program.resource_tracking_complete = true;
  program.user_data_count = 2u;
  auto &entry = AddValueBlock(program);
  auto &guarded = AddValueBlock(program);
  auto &done = AddValueBlock(program);
  const auto user = [&](uint32_t index) {
    return Value(&entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(index))}));
  };
  DescriptorSource source;
  source.dword_count = 8u;
  source.dwords.fill(Value(0u));
  source.dwords[0] = Value(0x100u);
  source.dwords[1] = user(0);
  source.dwords[3] = Value(uint32_t(Libs::Graphics::Prospero::ImageType::kColor2D) << 28u);
  program.descriptor_sources.push_back(source);
  const auto dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D;
  for (const bool atomic : {false, true, false})
    program.info.images.push_back({.source = 0u, .resource_class = ImageResourceClass::Storage,
        .dimension = dimension, .written = true, .atomic = atomic, .atomic64 = atomic && atomic64});
  for (uint32_t image = 0; image < 2u; ++image)
    program.memory_info.push_back({.kind = ResourceKind::Image, .resource = image});
  entry.AppendNewInst(ValueOpcode::ImageWrite, {Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 0});
  guarded.AppendNewInst(atomic64 ? ValueOpcode::ImageAtomicUMax64 : ValueOpcode::ImageAtomicUMax32,
                        {Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  entry.SetCondition(Value(&entry.AppendNewInst(ValueOpcode::INotEqual32, {user(1), Value(0u)})));
  entry.terminator.kind = TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &guarded;
  entry.terminator.false_block = &done;
  guarded.terminator.kind = TerminatorKind::Branch;
  guarded.terminator.true_block = &done;
  done.terminator.kind = TerminatorKind::Return;
  auto plan = Extract(program);
  std::array<uint32_t, 2> data{uint32_t(BufferFormat::k8_8_8_8UNorm) << 20u, 0u};
  const SrtRuntime runtime{.user_data = data};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            snapshot.images[0].dwords[1] == data[0] && snapshot.images[2].dwords[1] == data[0] &&
            snapshot.images[1] == DescriptorValue{.dword_count = 8u},
        "unreached atomic image kept the shared descriptor or an unlisted image lost it");
  data[1] = 1u;
  Check(!MaterializeResources(plan, runtime, snapshot, specialization),
        "reached atomic image accepted a format its width rejects");
}

void TestIndirectImageSamplerClasses(bool mixed) {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;
  using Libs::Graphics::Prospero::TextureNumericClass;
  auto program = MixedSamplerProgram();
  auto &first = program.descriptor_sources[0];
  first.dwords[0] = Value(0x100u);
  first.dwords[1] = Value(static_cast<uint32_t>(BufferFormat::k8UNorm) << 20u);
  first.dwords[3] = program.descriptor_sources[1].dwords[3];
  program.descriptor_sources[1].dwords[1] = Value(static_cast<uint32_t>(
      mixed ? BufferFormat::k8UInt : BufferFormat::k8UNorm) << 20u);
  DescriptorSource root;
  root.dword_count = 8;
  root.dwords.fill(Value(0u));
  root.indirect_descriptor.emplace(DescriptorSource::IndirectDescriptor{}).sources = {0, 1, 0};
  program.info.images.resize(1);
  program.info.images[0].source = static_cast<uint32_t>(program.descriptor_sources.size());
  program.descriptor_sources.push_back(root);
  program.info.samplers.resize(1);
  program.info.sampled_pairs.resize(1);
  auto plan = Extract(program);
  std::array<uint32_t, 1> user_data{0x11111111u};
  uint32_t reads = 0;
  const SrtRuntime runtime{.user_data = user_data, .userdata = &reads,
                           .read_specialization_memory = RejectSpecializationRead};
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) && reads == 0 &&
            snapshot.images.size() == 2 && snapshot.images[0].dwords[0] == 0x100u &&
            snapshot.images[1].dwords[0] == 1u &&
            specialization.images[0].numeric_class == TextureNumericClass::Float &&
            specialization.images[1].numeric_class ==
                (mixed ? TextureNumericClass::Uint : TextureNumericClass::Float),
        "indirect image materialization rejected or changed a typed candidate");
  const auto offset = specialization.images[0].indirect_mapping_offset;
  Check(snapshot.flattened_srt[offset] == 3u &&
            snapshot.flattened_srt[offset + 2u] == 0u &&
            snapshot.flattened_srt[offset + 4u] == 1u &&
            snapshot.flattened_srt[offset + 6u] == 0u,
        "mixed image classes changed selector ordinals or duplicated candidates");
  ApplyResourceSpecialization(program, specialization);
  Check(program.info.images[0].indirect_resources == std::vector<uint32_t>({0, 1}) &&
            snapshot.samplers.size() == 1 && program.info.samplers.size() == (mixed ? 2u : 1u),
        "indirect images lost candidates or created unnecessary sampler variants");
  user_data[0] = 0x33333333u;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "mixed image sampler refresh failed");
  for (uint32_t index = 0; index < program.info.samplers.size(); ++index) {
    const auto &sampler = program.info.samplers[index];
    Check(sampler.snapshot_index == 0u && sampler.source == plan.info.samplers[0].source &&
              sampler.force_point_filtering == (index != 0u) &&
              sampler.integer_border == (index != 0u) &&
              snapshot.samplers[sampler.snapshot_index].dwords[0] == user_data[0],
          "typed sampler variants lost filtering, border class, or shared live descriptor");
  }
}

void TestShaderCacheRecords() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  // Equivalent selector domains share one key group, which a load rebuilds.
  Program selectors;
  AddValueBlock(selectors);
  for (const uint32_t stride : {4u, 8u, 4u}) {
    DescriptorSource source;
    source.indirect_descriptor = DescriptorSource::IndirectDescriptor{
        .selector = DescriptorSource::IndirectDescriptor::SelectorRead{.stride = stride}};
    selectors.descriptor_sources.push_back(source);
  }
  selectors.descriptor_sources.emplace_back();
  const auto plan = Extract(selectors);
  Check(plan.selector_groups == std::vector<uint32_t>{0u, 1u, 0u, UINT32_MAX} &&
            plan.selector_keys.size() == 2u,
        "loaded plan lost its selector key groups");

  const std::array values{Value(), Value(ScalarReg(3)), Value(VectorReg(5)), Value(true),
                          Value(uint8_t{7}), Value(uint16_t{9}), Value(11u), Value(uint64_t{1} << 40u),
                          Value::F16(0x3c00u), Value::F32(-2.5f)};
  Writer writer;
  Io(writer, values);
  Reader reader{writer.bytes};
  std::array<Value, values.size()> loaded;
  Io(reader, loaded);
  Check(reader.ok && reader.bytes.empty() && loaded == values,
        "immediate values changed through the shader cache");
  // Damaged records: a missing instruction, a type that is no value type, an oversized count and
  // an unknown opcode.
  for (const uint8_t type : {1u, 3u}) {
    const std::array<uint8_t, 12> bytes{type};
    Reader damaged{bytes};
    Value value;
    Io(damaged, value);
    Check(!damaged.ok, "damaged value was accepted");
  }
  ResourcePlan oversized, unknown;
  Check(!LoadResourcePlan(std::array<uint8_t, 4>{0xffu, 0xffu, 0xffu, 0xffu}, oversized) &&
            !LoadResourcePlan(std::array<uint8_t, 14>{1u, 0u, 0u, 0u, 0xffu, 0xffu}, unknown),
        "damaged resource plan was accepted");
}

void TestSpeculativeControlFlowDefersGpuDirtyPredicate() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 4;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &entry = AddValueBlock(program);
  auto &true_block = AddValueBlock(program);
  auto &false_block = AddValueBlock(program);

  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &counter_addr = entry.AppendNewInst(ValueOpcode::GetAddressResource,
                                           {Value(0x2000u), Value(0u)});
  auto &counter_val = entry.AppendNewInst(
      ValueOpcode::LoadAddressU32,
      {Value(&counter_addr), Value(0u), Value(0u), Value(true)});
  counter_val.SetFlags(MemoryFlags{.index = 0});
  auto &cond = entry.AppendNewInst(ValueOpcode::INotEqual32,
                                   {Value(&counter_val), Value(0u)});
  entry.SetCondition(Value(&cond));
  entry.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &true_block;
  entry.terminator.false_block = &false_block;
  true_block.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  false_block.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

  auto &ud0 = entry.AppendNewInst(ValueOpcode::GetUserData,
                                  {Value(static_cast<ScalarReg>(0))});
  auto &ud1 = entry.AppendNewInst(ValueOpcode::GetUserData,
                                  {Value(static_cast<ScalarReg>(1))});
  DescriptorSource src0, src1;
  src0.dwords = {Value(&ud0), Value(0u), Value(16u), Value(0u)};
  src0.dword_count = 4;
  src1.dwords = {Value(&ud1), Value(0u), Value(16u), Value(0u)};
  src1.dword_count = 4;
  program.descriptor_sources.push_back(src0);
  program.descriptor_sources.push_back(src1);
  program.info.buffers.push_back({.source = 0, .read = true});
  program.info.buffers.push_back({.source = 1, .read = true});

  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 1});
  auto &b0 = true_block.AppendNewInst(ValueOpcode::GetBufferResource,
                                      {src0.dwords[0], src0.dwords[1], src0.dwords[2], src0.dwords[3]});
  true_block.AppendNewInst(ValueOpcode::LoadBufferU32,
                           {Value(&b0), Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});
  auto &b1 = false_block.AppendNewInst(ValueOpcode::GetBufferResource,
                                       {src1.dwords[0], src1.dwords[1], src1.dwords[2], src1.dwords[3]});
  false_block.AppendNewInst(ValueOpcode::LoadBufferU32,
                            {Value(&b1), Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 2});

  auto plan = Extract(program);
  struct State {
    uint32_t gpu_reads = 0;
    uint32_t counter_value = 0;
    bool allow_speculative = true;
  } state;
  FakeGuestMemory fake(
      +[](void *data, uint64_t address, std::span<uint32_t> words) {
        auto &st = *static_cast<State *>(data);
        if (address == 0x2000u) {
          ++st.gpu_reads;
          words[0] = st.counter_value;
          return true;
        }
        return false;
      },
      &state,
      +[](void *, uint64_t address) { return address == 0x2000u; });

  const std::array<uint32_t, 4> user_data{0x5000u, 0x6000u, 0u, 0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .validate_speculative =
          +[](void *data, const ResourcePlan &, const ResourceSnapshot &,
              const ResourceSpecialization &, bool deferred_control) {
            Check(deferred_control,
                  "deferred control-flow predicate should pass deferred_control=true");
            return static_cast<State *>(data)->allow_speculative;
          },
  };

  // Case 1: Speculative control flow accepted -> ZERO GPU readbacks, both branches active.
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "speculative control flow failed when validator accepted");
  Check(state.gpu_reads == 0,
        "speculative control flow still performed a blocking GPU read");
  Check(snapshot.buffers[0].dwords[0] == 0x5000u &&
            snapshot.buffers[1].dwords[0] == 0x6000u,
        "speculative control flow did not activate both branches");

  // Case 2: Validator rejects speculative snapshot -> exact fallback runs and skips dead branch.
  state.allow_speculative = false;
  state.counter_value = 0u; // false_block only
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "exact fallback failed after speculative rejection");
  Check(state.gpu_reads == 1,
        "exact fallback did not read the GPU predicate");
  Check(snapshot.buffers[0].dwords[0] == 0u &&
            snapshot.buffers[1].dwords[0] == 0x6000u,
        "exact fallback did not prune the untaken branch");
}

void TestSpeculativeControlFlowFallsBackWhenPredicateAlsoFeedsDescriptor() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 1;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &entry = AddValueBlock(program);
  auto &use_block = AddValueBlock(program);
  auto &skip_block = AddValueBlock(program);

  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &addr = entry.AppendNewInst(ValueOpcode::GetAddressResource,
                                   {Value(0x3000u), Value(0u)});
  auto &shared = entry.AppendNewInst(
      ValueOpcode::LoadAddressU32,
      {Value(&addr), Value(0u), Value(0u), Value(true)});
  shared.SetFlags(MemoryFlags{.index = 0});
  auto &cond = entry.AppendNewInst(ValueOpcode::INotEqual32,
                                   {Value(&shared), Value(0u)});
  entry.SetCondition(Value(&cond));
  entry.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &use_block;
  entry.terminator.false_block = &skip_block;
  use_block.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  skip_block.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

  DescriptorSource src;
  src.dwords = {Value(&shared), Value(0u), Value(16u), Value(0u)};
  src.dword_count = 4;
  program.descriptor_sources.push_back(src);
  program.info.buffers.push_back({.source = 0, .read = true});
  program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
  auto &buf = use_block.AppendNewInst(ValueOpcode::GetBufferResource,
                                      {src.dwords[0], src.dwords[1], src.dwords[2], src.dwords[3]});
  use_block.AppendNewInst(ValueOpcode::LoadBufferU32,
                          {Value(&buf), Value(0u), Value(0u), Value(0u), Value(true)})
      .SetFlags(MemoryFlags{.index = 1});

  auto plan = Extract(program);
  uint32_t gpu_reads = 0;
  FakeGuestMemory fake(
      +[](void *data, uint64_t address, std::span<uint32_t> words) {
        if (address == 0x3000u) {
          ++*static_cast<uint32_t *>(data);
          words[0] = 0x9000u;
          return true;
        }
        return false;
      },
      &gpu_reads,
      +[](void *, uint64_t address) { return address == 0x3000u; });

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .validate_speculative =
          +[](void *, const ResourcePlan &, const ResourceSnapshot &,
              const ResourceSpecialization &, bool) { return true; },
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "shared GPU predicate/descriptor did not fall back to exact walk");
  Check(gpu_reads == 1 && snapshot.buffers[0].dwords[0] == 0x9000u,
        "shared GPU predicate/descriptor produced wrong value on fallback");
}

void TestSpeculativeControlFlowFallsBackWhenSrtReadDependsOnDeferredPredicate() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.user_data_count = 1;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  auto &entry = AddValueBlock(program);
  auto &use_block = AddValueBlock(program);
  auto &skip_block = AddValueBlock(program);

  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &addr = entry.AppendNewInst(ValueOpcode::GetAddressResource,
                                   {Value(0x3000u), Value(0u)});
  auto &shared = entry.AppendNewInst(
      ValueOpcode::LoadAddressU32,
      {Value(&addr), Value(0u), Value(0u), Value(true)});
  shared.SetFlags(MemoryFlags{.index = 0});
  auto &cond = entry.AppendNewInst(ValueOpcode::INotEqual32,
                                   {Value(&shared), Value(0u)});
  entry.SetCondition(Value(&cond));
  entry.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &use_block;
  entry.terminator.false_block = &skip_block;
  use_block.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  skip_block.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

  program.srt_reads.push_back(
      SrtRead{.value = Value(&shared), .flat_offset = 0u});
  auto &srt = use_block.AppendNewInst(ValueOpcode::GetSrtResource, {});
  use_block.AppendNewInst(ValueOpcode::ReadConst, {Value(&srt), Value(0u)});

  auto plan = Extract(program);
  uint32_t gpu_reads = 0;
  FakeGuestMemory fake(
      +[](void *data, uint64_t address, std::span<uint32_t> words) {
        if (address == 0x3000u) {
          ++*static_cast<uint32_t *>(data);
          words[0] = 0x12345678u;
          return true;
        }
        return false;
      },
      &gpu_reads,
      +[](void *, uint64_t address) { return address == 0x3000u; });

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .validate_speculative =
          +[](void *, const ResourcePlan &, const ResourceSnapshot &,
              const ResourceSpecialization &, bool) { return true; },
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "shared GPU predicate/srt_read did not fall back to exact walk");
  Check(gpu_reads == 1 && snapshot.flattened_srt.size() == 1u &&
            snapshot.flattened_srt[0] == 0x12345678u,
        "shared GPU predicate/srt_read produced wrong flattened_srt on fallback");
}

void TestIndirectWorkgroupCountSkippedForEmptyTable() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  // DS[0]: selector buffer V# (non-empty)
  DescriptorSource sel_src;
  sel_src.dword_count = 4u;
  sel_src.dwords = {Value(0x4000u), Value(12u << 16u), Value(4u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(sel_src);

  // DS[1]: table buffer V# with NumRecords = 0 (empty!)
  DescriptorSource tbl_src;
  tbl_src.dword_count = 4u;
  tbl_src.dwords = {Value(0x5000u), Value(196u << 16u), Value(0u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(tbl_src);

  // DS[2]: indirect buffer reading DS[1] with selector DS[0] and workgroup_axis = 0
  DescriptorSource ind_src;
  ind_src.dword_count = 4u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 1u;
  ind.table_stride = 196u;
  ind.table_immediate = 64u;
  ind.indexed = true;
  ind.workgroup_axis = 0u;
  ind.selector_first = Value(0u);
  ind.selector.emplace(DescriptorSource::IndirectDescriptor::SelectorRead{
      .source = 0u, .stride = 12u, .offset = 0u});
  program.descriptor_sources.push_back(ind_src);

  program.info.buffers.push_back(
      {.source = 2u, .max_byte_extent = 4u, .read = true, .written = false});

  auto plan = Extract(program);
  uint32_t read_calls = 0;
  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &read_calls,
      .read_specialization_memory =
          +[](void *ud, uint64_t, std::span<uint32_t>) {
            ++*static_cast<uint32_t *>(ud);
            return false;
          },
      .indirect_args_address = 0x9000u,
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) && read_calls == 0u &&
            snapshot.buffers.size() == 1u &&
            snapshot.buffers[0] == DescriptorValue{.dword_count = 4u},
        "empty indirect table should skip indirect_args_address read and resolve to null");
}

void TestIndirectWorkgroupCountSkippedForSmallBoundedSelectorDomain() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;
  using Libs::Graphics::Prospero::ImageType;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  // DS[0]: selector buffer V#
  DescriptorSource sel_src;
  sel_src.dword_count = 4u;
  sel_src.dwords = {Value(0x4000u), Value(8u << 16u), Value(4u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(sel_src);

  // DS[1]: 64-bit pointer table (dw=2) at 0x6000
  DescriptorSource tbl_src;
  tbl_src.dword_count = 2u;
  tbl_src.dwords.fill(Value(0u));
  tbl_src.dwords[0] = Value(0x6000u);
  tbl_src.dwords[1] = Value(0u);
  program.descriptor_sources.push_back(tbl_src);

  // DS[2]: indirect sampled 2D image with bit_mask = 3 (keys 0..3)
  DescriptorSource ind_src;
  ind_src.dword_count = 8u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 1u;
  ind.table_stride = 32u;
  ind.table_immediate = 16u;
  ind.workgroup_axis = 0u;
  ind.selector_first = Value(0u);
  ind.selector.emplace(DescriptorSource::IndirectDescriptor::SelectorRead{
      .source = 0u, .stride = 8u, .offset = 4u, .bit_offset = 16u, .bit_mask = 3u});
  program.descriptor_sources.push_back(ind_src);

  program.info.images.push_back({
      .source = 2u,
      .resource_class = ImageResourceClass::Sampled,
      .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
      .read = true,
  });

  auto plan = Extract(program);
  struct State {
    uint32_t indirect_args_reads = 0;
    uint32_t selector_reads = 0;
    bool allow_speculative = true;
  } state;

  const auto reader = +[](void *ud, uint64_t address, std::span<uint32_t> words) -> bool {
    auto &s = *static_cast<State *>(ud);
    if (address == 0x9000u && words.size() == 3u) {
      ++s.indirect_args_reads;
      words[0] = 1u;
      words[1] = 1u;
      words[2] = 1u;
      return true;
    }
    if (address == 0x4004u && words.size() == 1u) {
      ++s.selector_reads;
      words[0] = 2u << 16u; // selects key 2
      return true;
    }
    if (address >= 0x6010u && address < 0x6010u + 4u * 32u && ((address - 0x6010u) % 32u) == 0u &&
        words.size() == 8u) {
      const auto slot = static_cast<uint32_t>((address - 0x6010u) / 32u);
      words[0] = 0x1000u + slot;
      words[1] = static_cast<uint32_t>(BufferFormat::k8_8_8_8UNorm) << 20u;
      words[2] = 0u;
      words[3] = (static_cast<uint32_t>(ImageType::kColor2D) << 28u) | ShaderImageIdentitySwizzle;
      words[4] = words[5] = words[6] = words[7] = 0u;
      return true;
    }
    return false;
  };
  const auto validator = +[](void *ud, const ResourcePlan &, const ResourceSnapshot &,
                             const ResourceSpecialization &, bool deferred_control) -> bool {
    Check(!deferred_control,
          "indirect-only deferral should pass deferred_control=false");
    return static_cast<State *>(ud)->allow_speculative;
  };

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .read_specialization_memory = reader,
      .indirect_args_address = 0x9000u,
      .validate_speculative = validator,
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 0u && state.selector_reads == 0u &&
            snapshot.images.size() == 4u && specialization.images[0].indirect_root == 0u,
        "small bounded selector domain should avoid indirect_args and selector reads");
  const auto map_off = specialization.images[0].indirect_mapping_offset;
  Check(map_off + 9u <= snapshot.flattened_srt.size() && snapshot.flattened_srt[map_off] == 4u &&
            snapshot.flattened_srt[map_off + 1u] == 0u &&
            snapshot.flattened_srt[map_off + 3u] == 1u &&
            snapshot.flattened_srt[map_off + 5u] == 2u &&
            snapshot.flattened_srt[map_off + 7u] == 3u,
        "small bounded selector domain produced wrong mapping keys");

  // Speculative rejection must cleanly fall back to reading indirect_args_address + selector.
  state.allow_speculative = false;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 1u && state.selector_reads == 1u &&
            snapshot.images.size() == 1u && snapshot.images[0].dwords[0] == 0x1002u,
        "small bounded selector domain did not fall back when speculative validation failed");
}

void TestIndirectWorkgroupCountSkippedForCleanSelectorBuffer() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  // DS[0]: selector buffer V# (2 records, stride 12) at 0x4000
  DescriptorSource sel_src;
  sel_src.dword_count = 4u;
  sel_src.dwords = {Value(0x4000u), Value(12u << 16u), Value(2u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(sel_src);

  // DS[1]: table buffer V# (2 records of 196 bytes) at 0x6000
  DescriptorSource tbl_src;
  tbl_src.dword_count = 4u;
  tbl_src.dwords = {Value(0x6000u), Value(196u << 16u), Value(2u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(tbl_src);

  // DS[2]: indirect buffer with unbounded selector bit_mask and workgroup_axis = 0
  DescriptorSource ind_src;
  ind_src.dword_count = 4u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 1u;
  ind.table_stride = 196u;
  ind.table_immediate = 64u;
  ind.indexed = true;
  ind.workgroup_axis = 0u;
  ind.selector_first = Value(0u);
  ind.selector.emplace(DescriptorSource::IndirectDescriptor::SelectorRead{
      .source = 0u, .stride = 12u, .offset = 0u});
  program.descriptor_sources.push_back(ind_src);

  program.info.buffers.push_back(
      {.source = 2u, .max_byte_extent = 4u, .read = true, .written = false});

  auto plan = Extract(program);
  struct State {
    uint32_t indirect_args_reads = 0;
    uint32_t selector_reads = 0;
    bool selector_dirty = false;
    bool table_dirty = false;
  } state;

  const auto reader = +[](void *ud, uint64_t address, std::span<uint32_t> words) -> bool {
    auto &s = *static_cast<State *>(ud);
    if (address == 0x9000u && words.size() == 3u) {
      ++s.indirect_args_reads;
      words[0] = 1u;
      words[1] = 1u;
      words[2] = 1u;
      return true;
    }
    if (address >= 0x4000u && address + words.size_bytes() <= 0x4018u) {
      ++s.selector_reads;
      for (size_t i = 0; i < words.size(); ++i) {
        const auto off = (address - 0x4000u) + i * 4u;
        words[i] = off == 0u ? 0u : (off == 12u ? 1u : 0u);
      }
      return true;
    }
    if (address == 0x6040u && words.size() == 4u) {
      words[0] = 0x20000u;
      words[1] = 4u << 16u;
      words[2] = 4u;
      words[3] = (static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu;
      return true;
    }
    if (address == 0x6040u + 196u && words.size() == 4u) {
      words[0] = 0x21000u;
      words[1] = 4u << 16u;
      words[2] = 4u;
      words[3] = (static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu;
      return true;
    }
    return false;
  };
  const auto dirty_checker = +[](void *ud, uint64_t address, uint64_t size) -> bool {
    const auto &s = *static_cast<const State *>(ud);
    if (address < 0x900cu && address + size > 0x9000u) return true;
    if (s.selector_dirty && address < 0x4018u && address + size > 0x4000u) return true;
    if (s.table_dirty && address < 0x6000u + 2u * 196u && address + size > 0x6000u) return true;
    return false;
  };

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .read_specialization_memory = reader,
      .has_gpu_dirty_memory = dirty_checker,
      .indirect_args_address = 0x9000u,
      .validate_speculative =
          +[](void *, const ResourcePlan &, const ResourceSnapshot &,
              const ResourceSpecialization &, bool) { return true; },
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 0u && state.selector_reads > 0u &&
            snapshot.buffers.size() == 2u && specialization.buffers[0].indirect_root == 0u,
        "clean selector buffer should avoid reading GPU-dirty indirect_args_address");

  // When selector is GPU-dirty but the bounded destination table is clean, enumerate the clean
  // bounded table without reading either indirect_args_address or the GPU-dirty selector.
  state.indirect_args_reads = 0u;
  state.selector_reads = 0u;
  state.selector_dirty = true;
  state.table_dirty = false;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 0u && state.selector_reads == 0u &&
            snapshot.buffers.size() == 3u && specialization.buffers[0].indirect_root == 0u &&
            snapshot.buffers[0].dwords == std::array<uint32_t, 8>{} &&
            snapshot.buffers[1].dwords[0] == 0x20000u && snapshot.buffers[2].dwords[0] == 0x21000u,
        "GPU-dirty selector with clean bounded table should enumerate table with null root");
  const auto map_off = specialization.buffers[0].indirect_mapping_offset;
  Check(map_off + 5u <= snapshot.flattened_srt.size() && snapshot.flattened_srt[map_off] == 2u &&
            snapshot.flattened_srt[map_off + 1u] == 0u &&
            snapshot.flattened_srt[map_off + 2u] == 1u &&
            snapshot.flattened_srt[map_off + 3u] == 1u &&
            snapshot.flattened_srt[map_off + 4u] == 2u,
        "clean bounded table enumeration produced wrong key-to-ordinal mapping");

  // When both selector and destination table are GPU-dirty, fall back to exact indirect_args read.
  state.indirect_args_reads = 0u;
  state.selector_reads = 0u;
  state.selector_dirty = true;
  state.table_dirty = true;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 1u && state.selector_reads == 1u &&
            snapshot.buffers.size() == 1u && snapshot.buffers[0].dwords[0] == 0x20000u,
        "GPU-dirty selector and table should fall back to exact indirect_args_address read");
}

void TestIndirectWorkgroupCountCleanBoundedTableSingleEntryKeepsNullRoot() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  DescriptorSource sel_src;
  sel_src.dword_count = 4u;
  sel_src.dwords = {Value(0x4000u), Value(12u << 16u), Value(4u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(sel_src);

  // Single 196-byte record in DS[1] at 0x6000.
  DescriptorSource tbl_src;
  tbl_src.dword_count = 4u;
  tbl_src.dwords = {Value(0x6000u), Value(196u << 16u), Value(1u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(tbl_src);

  DescriptorSource ind_src;
  ind_src.dword_count = 4u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 1u;
  ind.table_stride = 196u;
  ind.table_immediate = 64u;
  ind.indexed = true;
  ind.workgroup_axis = 0u;
  ind.selector_first = Value(0u);
  ind.selector.emplace(DescriptorSource::IndirectDescriptor::SelectorRead{
      .source = 0u, .stride = 12u, .offset = 0u});
  program.descriptor_sources.push_back(ind_src);

  program.info.buffers.push_back(
      {.source = 2u, .max_byte_extent = 4u, .read = true, .written = false});

  auto plan = Extract(program);
  struct State {
    uint32_t indirect_args_reads = 0;
    uint32_t selector_reads = 0;
  } state;

  const auto reader = +[](void *ud, uint64_t address, std::span<uint32_t> words) -> bool {
    auto &s = *static_cast<State *>(ud);
    if (address == 0x9000u) {
      ++s.indirect_args_reads;
      return false;
    }
    if (address >= 0x4000u && address < 0x4030u) {
      ++s.selector_reads;
      return false;
    }
    if (address == 0x6040u && words.size() == 4u) {
      words[0] = 0x25000u;
      words[1] = 4u << 16u;
      words[2] = 8u;
      words[3] = (static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu;
      return true;
    }
    return false;
  };
  const auto dirty_checker = +[](void *, uint64_t address, uint64_t size) -> bool {
    if (address < 0x900cu && address + size > 0x9000u) return true;
    if (address < 0x4030u && address + size > 0x4000u) return true;
    return false;
  };

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .read_specialization_memory = reader,
      .has_gpu_dirty_memory = dirty_checker,
      .indirect_args_address = 0x9000u,
      .validate_speculative =
          +[](void *, const ResourcePlan &, const ResourceSnapshot &,
              const ResourceSpecialization &, bool) { return true; },
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 0u && state.selector_reads == 0u &&
            snapshot.buffers.size() == 2u &&
            snapshot.buffers[0].dwords == std::array<uint32_t, 8>{} &&
            snapshot.buffers[1].dwords[0] == 0x25000u &&
            specialization.buffers[0].indirect_root == 0u,
        "single-entry clean bounded table must keep null root so OOB keys miss to null");
  const auto map_off = specialization.buffers[0].indirect_mapping_offset;
  Check(map_off + 3u <= snapshot.flattened_srt.size() && snapshot.flattened_srt[map_off] == 1u &&
            snapshot.flattened_srt[map_off + 1u] == 0u &&
            snapshot.flattened_srt[map_off + 2u] == 1u,
        "single-entry clean bounded table mapping mismatch");
}

void TestStrictOpChecksNonReadOperandBeforeMemoryRead() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;

  // Sub-case 1: cond1 = !ULessThanEqual32(clean_read, UndefU32), sel = SelectU32(cond1, UndefU32, 0),
  // cond2 = LogicalAnd(cond1, UGreaterThan32(dirty_read, sel)). When clean_read != 0, cond1 is
  // unknown, so sel is unknown and UGreaterThan32 must short-circuit without touching dirty_read.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 2;
    for (uint32_t i = 0; i < 4; ++i) AddValueBlock(program);
    auto &entry = *program.blocks[0];
    auto &check = *program.blocks[1];
    auto &use = *program.blocks[2];
    auto &exit = *program.blocks[3];
    const auto emit = [](Block &blk, ValueOpcode op, std::initializer_list<Value> args) {
      return Value(&blk.AppendNewInst(op, args));
    };
    const auto branch = [](Block &blk, Block &t, Value cond = {}, Block *f = nullptr) {
      blk.terminator.kind = f ? TerminatorKind::ConditionalBranch : TerminatorKind::Branch;
      blk.terminator.true_block = &t;
      blk.terminator.false_block = f;
      if (!cond.IsEmpty()) blk.SetCondition(cond);
      blk.AddBranch(&t);
      if (f) blk.AddBranch(f);
    };

    const auto lane = emit(entry, ValueOpcode::GetBuiltin,
                           {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    const auto base = emit(entry, ValueOpcode::GetAddressResource,
                           {emit(entry, ValueOpcode::GetUserData, {Value(ScalarReg(0))}),
                            emit(entry, ValueOpcode::GetUserData, {Value(ScalarReg(1))})});
    program.memory_info.push_back(
        {.kind = ResourceKind::ScalarAddress, .offset = 0u, .planning_only = true});
    const auto clean_read =
        emit(entry, ValueOpcode::LoadAddressU32, {base, Value(0u), Value(0u), Value(true)});
    clean_read.Instruction()->SetFlags(MemoryFlags{.index = 0});
    const auto cond1 =
        emit(entry, ValueOpcode::LogicalNot, {emit(entry, ValueOpcode::ULessThanEqual32, {clean_read, lane})});
    branch(entry, check, cond1, &exit);

    program.memory_info.push_back(
        {.kind = ResourceKind::ScalarAddress, .offset = 64u, .planning_only = true});
    const auto dirty_read =
        emit(check, ValueOpcode::LoadAddressU32, {base, Value(0u), Value(0u), Value(true)});
    dirty_read.Instruction()->SetFlags(MemoryFlags{.index = 1});
    const auto sel = emit(check, ValueOpcode::SelectU32, {cond1, lane, Value(0u)});
    const auto cmp = emit(check, ValueOpcode::UGreaterThan32, {dirty_read, sel});
    const auto cond2 = emit(check, ValueOpcode::LogicalAnd, {cond1, cmp});
    branch(check, use, cond2, &exit);
    branch(use, exit);
    exit.terminator.kind = TerminatorKind::Return;

    DescriptorSource source;
    source.dwords = {Value(0x8000u), Value(1u << 16u), Value(16u), Value(3u << 28u)};
    source.dword_count = 4;
    program.descriptor_sources.push_back(source);
    program.info.buffers.push_back({.source = 0, .read = true});
    program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
    const auto buf = emit(use, ValueOpcode::GetBufferResource,
                          {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
    use.AppendNewInst(ValueOpcode::LoadBufferU32, {buf, Value(0u), Value(0u), Value(0u), Value(true)})
        .SetFlags(MemoryFlags{.index = 2});

    auto plan = Extract(program);
    struct Reads {
      uint32_t clean_val = 4u;
      uint32_t dirty_calls = 0u;
    } reads;
    FakeGuestMemory fake(
        +[](void *data, uint64_t address, std::span<uint32_t> words) {
          auto &r = *static_cast<Reads *>(data);
          if (address == 0x1000u && words.size() == 1u) {
            words[0] = r.clean_val;
            return true;
          }
          if (address == 0x1040u && words.size() == 1u) {
            ++r.dirty_calls;
            words[0] = 7u;
            return true;
          }
          return false;
        },
        &reads);
    const std::array<uint32_t, 2> user_data{0x1000u, 0u};
    ResourceSnapshot snapshot;
    ResourceSpecialization specialization;

    reads = {.clean_val = 4u, .dirty_calls = 0u};
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              reads.dirty_calls == 0u && snapshot.buffers[0].dwords[0] == 0x8000u &&
              snapshot.specialization_reads ==
                  std::vector<std::pair<uint64_t, uint64_t>>{{0x1000u, 4u}},
          "strict op should check unknown non-read sibling before executing memory read");

    reads = {.clean_val = 0u, .dirty_calls = 0u};
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              reads.dirty_calls == 0u && snapshot.buffers[0].dwords[0] == 0u,
          "false condition should short-circuit before memory read and zero inactive descriptor");
  }

  // Sub-case 2: when the sibling operand IS known (constant 5), the memory read IS executed
  // and UGreaterThan32 accurately controls reachability.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 2;
    for (uint32_t i = 0; i < 3; ++i) AddValueBlock(program);
    auto &entry = *program.blocks[0];
    auto &use = *program.blocks[1];
    auto &exit = *program.blocks[2];
    const auto emit = [](Block &blk, ValueOpcode op, std::initializer_list<Value> args) {
      return Value(&blk.AppendNewInst(op, args));
    };
    const auto base = emit(entry, ValueOpcode::GetAddressResource,
                           {emit(entry, ValueOpcode::GetUserData, {Value(ScalarReg(0))}),
                            emit(entry, ValueOpcode::GetUserData, {Value(ScalarReg(1))})});
    program.memory_info.push_back(
        {.kind = ResourceKind::ScalarAddress, .offset = 64u, .planning_only = true});
    const auto val_read =
        emit(entry, ValueOpcode::LoadAddressU32, {base, Value(0u), Value(0u), Value(true)});
    val_read.Instruction()->SetFlags(MemoryFlags{.index = 0});
    entry.SetCondition(emit(entry, ValueOpcode::UGreaterThan32, {val_read, Value(5u)}));
    entry.terminator = {.kind = TerminatorKind::ConditionalBranch,
                        .true_block = &use,
                        .false_block = &exit};
    entry.AddBranch(&use);
    entry.AddBranch(&exit);
    use.terminator = {.kind = TerminatorKind::Branch, .true_block = &exit};
    use.AddBranch(&exit);
    exit.terminator.kind = TerminatorKind::Return;

    DescriptorSource source;
    source.dwords = {Value(0x8000u), Value(1u << 16u), Value(16u), Value(3u << 28u)};
    source.dword_count = 4;
    program.descriptor_sources.push_back(source);
    program.info.buffers.push_back({.source = 0, .read = true});
    program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0});
    const auto buf = emit(use, ValueOpcode::GetBufferResource,
                          {source.dwords[0], source.dwords[1], source.dwords[2], source.dwords[3]});
    use.AppendNewInst(ValueOpcode::LoadBufferU32, {buf, Value(0u), Value(0u), Value(0u), Value(true)})
        .SetFlags(MemoryFlags{.index = 1});

    auto plan = Extract(program);
    struct Reads {
      uint32_t val = 0u;
      uint32_t calls = 0u;
    } reads;
    FakeGuestMemory fake(
        +[](void *data, uint64_t address, std::span<uint32_t> words) {
          auto &r = *static_cast<Reads *>(data);
          if (address == 0x1040u && words.size() == 1u) {
            ++r.calls;
            words[0] = r.val;
            return true;
          }
          return false;
        },
        &reads);
    const std::array<uint32_t, 2> user_data{0x1000u, 0u};
    ResourceSnapshot snapshot;
    ResourceSpecialization specialization;

    reads = {.val = 3u, .calls = 0u};
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              reads.calls == 1u && snapshot.buffers[0].dwords[0] == 0u,
          "strict op with known sibling should read memory and evaluate 3 > 5 as false");

    reads = {.val = 9u, .calls = 0u};
    Check(MaterializeResources(plan, {.user_data = user_data}, snapshot, specialization) &&
              reads.calls == 1u && snapshot.buffers[0].dwords[0] == 0x8000u,
          "strict op with known sibling should read memory and evaluate 9 > 5 as true");
  }
}

void TestIndirectWorkgroupCountSpeculativeRejectsWriteOverlap() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  // DS[0]: selector V#
  DescriptorSource sel_src;
  sel_src.dword_count = 4u;
  sel_src.dwords = {Value(0x4000u), Value(8u << 16u), Value(2u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(sel_src);

  // DS[1]: table V# at 0x6000
  DescriptorSource tbl_src;
  tbl_src.dword_count = 4u;
  tbl_src.dwords = {Value(0x6000u), Value(16u << 16u), Value(2u),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(tbl_src);

  // DS[2]: indirect written buffer with small bounded selector bit_mask = 1
  DescriptorSource ind_src;
  ind_src.dword_count = 4u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 1u;
  ind.table_stride = 16u;
  ind.indexed = true;
  ind.workgroup_axis = 0u;
  ind.selector_first = Value(0u);
  ind.selector.emplace(DescriptorSource::IndirectDescriptor::SelectorRead{
      .source = 0u, .stride = 8u, .offset = 0u, .bit_mask = 1u});
  program.descriptor_sources.push_back(ind_src);

  program.info.buffers.push_back(
      {.source = 2u, .max_byte_extent = 4u, .read = false, .written = true});

  auto plan = Extract(program);
  struct State {
    uint32_t indirect_args_reads = 0;
  } state;

  const auto reader = +[](void *ud, uint64_t address, std::span<uint32_t> words) -> bool {
    auto &s = *static_cast<State *>(ud);
    if (address == 0x9000u && words.size() == 3u) {
      ++s.indirect_args_reads;
      words[0] = 1u;
      words[1] = 1u;
      words[2] = 1u;
      return true;
    }
    if (address == 0x4000u && words.size() == 1u) {
      words[0] = 0u; // exact pass only selects key 0 (non-overlapping)
      return true;
    }
    if (address == 0x6000u && words.size() == 4u) {
      words[0] = 0x30000u; // non-overlapping target
      words[1] = 4u << 16u;
      words[2] = 4u;
      words[3] = (static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu;
      return true;
    }
    if (address == 0x6010u && words.size() == 4u) {
      words[0] = 0x6000u; // overlaps the descriptor table itself!
      words[1] = 4u << 16u;
      words[2] = 8u;
      words[3] = (static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu;
      return true;
    }
    return false;
  };

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .read_specialization_memory = reader,
      .indirect_args_address = 0x9000u,
      .validate_speculative =
          +[](void *, const ResourcePlan &, const ResourceSnapshot &,
              const ResourceSpecialization &, bool) { return true; },
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.indirect_args_reads == 1u && snapshot.buffers.size() == 1u &&
            snapshot.buffers[0].dwords[0] == 0x30000u,
        "speculative indirect-args pass did not reject descriptor-table write overlap");
}

void TestSrtCleanBackingCacheHitAndInvalidation() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;

  // Allocate two 16 KiB-aligned pages on heap for portable single-page alignment.
  std::vector<uint8_t> guest_raw(32768u, 0u);
  std::vector<uint8_t> backing_raw(32768u, 0u);
  const auto align16k = [](uint8_t *p) -> uint32_t * {
    const auto addr = (reinterpret_cast<uintptr_t>(p) + 16383u) & ~uintptr_t{16383u};
    return reinterpret_cast<uint32_t *>(addr);
  };
  auto *guest_page = align16k(guest_raw.data());
  auto *backing_page = align16k(backing_raw.data());
  // Distinct values at dword 0 (offset 0), dword 4 (offset 16), dword 8 (offset 32).
  guest_page[0] = 0x11110001u;
  guest_page[4] = 0x11110002u;
  guest_page[8] = 0x11110003u;
  backing_page[0] = 0x22220001u;
  backing_page[4] = 0x22220002u;
  backing_page[8] = 0x22220003u;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 2;
  auto &block = AddValueBlock(program);
  const auto emit = [&](ValueOpcode opcode, std::initializer_list<Value> args) {
    return Value(&block.AppendNewInst(opcode, args));
  };
  const auto lo = emit(ValueOpcode::GetUserData, {Value(ScalarReg(0))});
  const auto hi = emit(ValueOpcode::GetUserData, {Value(ScalarReg(1))});
  const auto addr = emit(ValueOpcode::GetAddressResource, {lo, hi});

  const auto add_read = [&](uint32_t byte_off, uint32_t flat_off) {
    const uint32_t mem_idx = static_cast<uint32_t>(program.memory_info.size());
    program.memory_info.push_back(
        {.kind = ResourceKind::ScalarAddress, .offset = byte_off, .data_bits = 32u, .data_dwords = 1u});
    MemoryFlags flags{};
    flags.index = mem_idx;
    const auto ld = emit(ValueOpcode::LoadAddressU32, {addr, Value(0u), Value(0u), Value(true)});
    ld.Instruction()->SetFlags(flags);
    program.srt_reads.push_back({.value = ld, .flat_offset = flat_off});
  };
  add_read(0u, 0u);
  add_read(16u, 1u);
  add_read(32u, 2u);

  auto plan = Extract(program);
  const auto guest_addr = reinterpret_cast<uint64_t>(guest_page);
  const auto backing_addr = reinterpret_cast<uint64_t>(backing_page);
  const std::array<uint32_t, 2> user_data{static_cast<uint32_t>(guest_addr),
                                          static_cast<uint32_t>(guest_addr >> 32u)};

  std::vector<uint32_t> flat;
  std::vector<std::pair<uint64_t, uint64_t>> reads;
  SrtRuntime runtime{.user_data = user_data, .clean_backing_epoch = 101u};

  // First walk syncs epoch and reads direct guest_page.
  Check(WalkSrt(plan, runtime, flat, &reads) && flat.size() == 3u &&
            flat[0] == 0x11110001u && flat[1] == 0x11110002u && flat[2] == 0x11110003u,
        "initial walk should read directly from guest page");

  // Populate clean backing window covering [offset 4, offset 24): only dword 4 (offset 16..20)
  // is inside; offset 0 is before clean_lo and offset 32 is past clean_hi.
  PopulateSrtCleanBackingSlot(guest_addr + 4u, guest_addr + 24u, backing_addr + 4u);
  reads.clear();
  Check(WalkSrt(plan, runtime, flat, &reads) && flat[0] == 0x11110001u &&
            flat[1] == 0x22220002u && flat[2] == 0x11110003u && reads.size() == 3u &&
            reads[1].first == guest_addr + 16u,
        "clean backing slot should redirect in-window loads while preserving guest capture address");

  // Invalidating a non-overlapping page must keep the slot active.
  InvalidateSrtCleanBackingRange(guest_addr + 16384u, 64u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[1] == 0x22220002u,
        "invalidating unrelated page should preserve cached clean backing slot");

  // Invalidating an unrelated page that aliases the same direct-mapped slot must keep it active.
  InvalidateSrtCleanBackingRange(guest_addr + uint64_t{SrtCleanBackingSlots} * 16384u, 64u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[1] == 0x22220002u,
        "invalidating slot-aliasing unrelated page should preserve cached clean backing slot");

  // Invalidating a large (>= table span) non-overlapping range must keep the slot active.
  InvalidateSrtCleanBackingRange(guest_addr + 32768u, 16u * 1024u * 1024u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[1] == 0x22220002u,
        "invalidating large non-overlapping range should preserve cached clean backing slot");

  // Invalidating a large (>= table span) overlapping range must clear the slot.
  const uint64_t large_start = guest_addr >= 8u * 1024u * 1024u ? guest_addr - 8u * 1024u * 1024u : 0u;
  InvalidateSrtCleanBackingRange(large_start, 16u * 1024u * 1024u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[1] == 0x11110002u,
        "invalidating large overlapping range should clear cached clean backing slot");

  // Re-populate and verify narrow overlapping range clears the slot.
  PopulateSrtCleanBackingSlot(guest_addr + 4u, guest_addr + 24u, backing_addr + 4u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[1] == 0x22220002u,
        "re-populated clean backing slot should hit before narrow invalidation");
  InvalidateSrtCleanBackingRange(guest_addr + 16u, 4u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[1] == 0x11110002u,
        "invalidating overlapping range should clear cached clean backing slot");

  // Verify TryReadSrtCleanBacking and PopulateSrtCleanBackingSlotForEpoch multi-dword paths.
  backing_page[1] = 0x22220011u;
  backing_page[2] = 0x22220012u;
  PopulateSrtCleanBackingSlotForEpoch(runtime.clean_backing_epoch, guest_addr + 4u,
                                      guest_addr + 20u, backing_addr + 4u);
  std::array<uint32_t, 4> probe{};
  Check(TryReadSrtCleanBacking(runtime.clean_backing_epoch, guest_addr + 4u, probe) &&
            probe[0] == 0x22220011u && probe[1] == 0x22220012u && probe[3] == 0x22220002u,
        "TryReadSrtCleanBacking should serve in-window multi-dword read");
  Check(!TryReadSrtCleanBacking(runtime.clean_backing_epoch, guest_addr, probe) &&
            !TryReadSrtCleanBacking(runtime.clean_backing_epoch, guest_addr + 8u, probe),
        "TryReadSrtCleanBacking should reject reads extending outside clean window");
  InvalidateSrtCleanBackingRange(guest_addr + 16u, 4u);
  Check(!TryReadSrtCleanBacking(runtime.clean_backing_epoch, guest_addr + 4u, probe),
        "TryReadSrtCleanBacking should miss after overlapping invalidation");
  PopulateSrtCleanBackingSlotForEpoch(runtime.clean_backing_epoch, guest_addr, guest_addr + 64u,
                                      backing_addr);
  Check(TryReadSrtCleanBacking(runtime.clean_backing_epoch, guest_addr, probe) &&
            probe[0] == 0x22220001u,
        "TryReadSrtCleanBacking should hit after re-populating slot");
  Check(!TryReadSrtCleanBacking(runtime.clean_backing_epoch + 1u, guest_addr, probe),
        "TryReadSrtCleanBacking should invalidate on epoch bump");
  // Sync back to runtime.clean_backing_epoch for the walker epoch test below.
  WalkSrt(plan, runtime, flat, nullptr);

  // Re-populate and verify epoch bump clears the entire cache.
  PopulateSrtCleanBackingSlot(guest_addr, guest_addr + 64u, backing_addr);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[0] == 0x22220001u &&
            flat[1] == 0x22220002u && flat[2] == 0x22220003u,
        "re-populated clean backing slot should serve all three loads");
  runtime.clean_backing_epoch = 102u;
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[0] == 0x11110001u &&
            flat[1] == 0x11110002u && flat[2] == 0x11110003u,
        "bumping clean_backing_epoch should invalidate cached clean backing slots");

  // Verify 2-way intra-page split windows: two disjoint clean windows in the same 4 KiB page
  // must coexist simultaneously and invalidate independently.
  PopulateSrtCleanBackingSlot(guest_addr, guest_addr + 12u, backing_addr);
  PopulateSrtCleanBackingSlot(guest_addr + 16u, guest_addr + 48u, backing_addr + 16u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[0] == 0x22220001u &&
            flat[1] == 0x22220002u && flat[2] == 0x22220003u,
        "2-way intra-page split windows should both hit simultaneously");
  InvalidateSrtCleanBackingRange(guest_addr + 16u, 4u);
  Check(WalkSrt(plan, runtime, flat, nullptr) && flat[0] == 0x22220001u &&
            flat[1] == 0x11110002u && flat[2] == 0x11110003u,
        "narrow invalidation on one intra-page window must preserve sibling way");

  // Verify cross-4-MiB XOR-folded set anti-aliasing and multi-4-KiB page-clipped windows.
  constexpr size_t kFourMiB = 4u * 1024u * 1024u;
  constexpr size_t kPageBytes = 1u << SrtCleanBackingShift;
  std::vector<uint8_t> big_guest(kFourMiB + 5u * kPageBytes, 0u);
  std::vector<uint8_t> big_backing(kFourMiB + 5u * kPageBytes, 0u);
  const auto big_base_raw = reinterpret_cast<uintptr_t>(big_guest.data());
  const auto align_pad = (kPageBytes - (big_base_raw & (kPageBytes - 1u))) & (kPageBytes - 1u);
  const uint64_t g0 = static_cast<uint64_t>(big_base_raw + align_pad);
  const uint64_t b0 = reinterpret_cast<uint64_t>(big_backing.data() + align_pad);
  for (uint32_t p = 0; p < 4u; ++p) {
    const uint32_t marker = 0x55550000u + p;
    std::memcpy(reinterpret_cast<void *>(b0 + p * kPageBytes), &marker, sizeof(marker));
  }
  const uint32_t alias_marker = 0x66660001u;
  std::memcpy(reinterpret_cast<void *>(b0 + kFourMiB), &alias_marker, sizeof(alias_marker));

  // Populate a 16 KiB window across 4 contiguous 4 KiB pages + a window 4 MiB away.
  PopulateSrtCleanBackingSlotForEpoch(runtime.clean_backing_epoch, g0, g0 + 4u * kPageBytes, b0);
  PopulateSrtCleanBackingSlotForEpoch(runtime.clean_backing_epoch, g0 + kFourMiB,
                                      g0 + kFourMiB + kPageBytes, b0 + kFourMiB);
  std::array<uint32_t, 1> single{};
  Check(TryReadSrtCleanBacking(runtime.clean_backing_epoch, g0, single) &&
            single[0] == 0x55550000u &&
            TryReadSrtCleanBacking(runtime.clean_backing_epoch, g0 + kFourMiB, single) &&
            single[0] == alias_marker,
        "4-MiB-apart pages must both stay cached via XOR-folded set indexing");

  // Narrow invalidation of page 1 must only evict page 1 while keeping pages 0, 2, and 3 intact.
  InvalidateSrtCleanBackingRange(g0 + kPageBytes, kPageBytes);
  Check(TryReadSrtCleanBacking(runtime.clean_backing_epoch, g0, single) &&
            single[0] == 0x55550000u &&
            !TryReadSrtCleanBacking(runtime.clean_backing_epoch, g0 + kPageBytes, single) &&
            TryReadSrtCleanBacking(runtime.clean_backing_epoch, g0 + 2u * kPageBytes, single) &&
            single[0] == 0x55550002u &&
            TryReadSrtCleanBacking(runtime.clean_backing_epoch, g0 + 3u * kPageBytes, single) &&
            single[0] == 0x55550003u,
        "narrow invalidation of one 4 KiB page inside a 16 KiB window must preserve sibling pages");
  InvalidateSrtCleanBackingAll();
}

void TestDerivedPlanDirectBufferUsageAndWorkgroupFlag() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;

  auto build_plan = [](bool with_workgroup_indirect) {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 4;

    // 5 base buffers:
    // 0: scalar-only
    // 1: raw vector-only
    // 2: untyped formatted vector-only
    // 3: mixed scalar + untyped formatted + raw vector
    // 4: indirect descriptor buffer
    for (uint32_t i = 0; i < 5u; ++i) {
      DescriptorSource src{};
      src.dword_count = 4u;
      for (uint32_t d = 0; d < 4u; ++d) src.dwords[d] = Value(0u);
      if (i == 4u) {
        DescriptorSource::IndirectDescriptor ind{};
        ind.workgroup_axis = with_workgroup_indirect ? 0u : UINT32_MAX;
        src.indirect_descriptor = ind;
      }
      program.descriptor_sources.push_back(src);
      program.info.buffers.push_back({.source = i});
    }
    program.memory_info.push_back({.kind = ResourceKind::ScalarBuffer, .resource = 0u});
    program.memory_info.push_back(
        {.kind = ResourceKind::Buffer, .resource = 1u, .typed = false, .formatted = false});
    program.memory_info.push_back(
        {.kind = ResourceKind::Buffer, .resource = 2u, .typed = false, .formatted = true});
    program.memory_info.push_back({.kind = ResourceKind::ScalarBuffer, .resource = 3u});
    program.memory_info.push_back(
        {.kind = ResourceKind::Buffer, .resource = 3u, .typed = false, .formatted = true});
    program.memory_info.push_back(
        {.kind = ResourceKind::Buffer, .resource = 3u, .typed = true, .formatted = true});
    // Planning-only entry must be ignored.
    program.memory_info.push_back(
        {.kind = ResourceKind::Buffer, .resource = 0u, .formatted = true, .planning_only = true});

    return ExtractResourcePlan(program);
  };

  const auto verify = [](const ResourcePlan &plan, bool expect_wg) {
    Check(plan.direct_buffer_usage.size() == 5u, "direct_buffer_usage size mismatch");
    const auto &u0 = plan.direct_buffer_usage[0];
    Check(u0.has_scalar_use && !u0.has_vector_use && !u0.has_untyped_formatted_use &&
              !u0.has_raw_or_typed_use && !u0.has_indirect_descriptor,
          "buffer 0 usage mismatch");
    const auto &u1 = plan.direct_buffer_usage[1];
    Check(!u1.has_scalar_use && u1.has_vector_use && !u1.has_untyped_formatted_use &&
              u1.has_raw_or_typed_use && !u1.has_indirect_descriptor,
          "buffer 1 usage mismatch");
    const auto &u2 = plan.direct_buffer_usage[2];
    Check(!u2.has_scalar_use && u2.has_vector_use && u2.has_untyped_formatted_use &&
              !u2.has_raw_or_typed_use && !u2.has_indirect_descriptor,
          "buffer 2 usage mismatch");
    const auto &u3 = plan.direct_buffer_usage[3];
    Check(u3.has_scalar_use && u3.has_vector_use && u3.has_untyped_formatted_use &&
              u3.has_raw_or_typed_use && !u3.has_indirect_descriptor,
          "buffer 3 usage mismatch");
    const auto &u4 = plan.direct_buffer_usage[4];
    Check(u4.has_indirect_descriptor && !u4.has_vector_use && !u4.has_scalar_use,
          "buffer 4 indirect flag mismatch");
    Check(plan.has_indirect_workgroup_source == expect_wg,
          "has_indirect_workgroup_source mismatch");
  };

  for (const bool wg : {false, true}) {
    auto extracted = build_plan(wg);
    verify(extracted, wg);
    const auto saved = SaveResourcePlan(extracted);
    ResourcePlan loaded;
    Check(LoadResourcePlan(saved, loaded), "LoadResourcePlan round-trip failed");
    verify(loaded, wg);
  }
}

void TestIndirectBoundedTableLargeHashIntern() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;

  // Bounded strided buffer table: 64 entries, stride 32 bytes (16 bytes descriptor + 16 bytes pad),
  // 40 distinct descriptors + 23 duplicates + 1 trailing partially OOB entry (table_size = 63*32 + 8).
  constexpr uint32_t EntryCount = 64u;
  constexpr uint32_t Stride = 32u;
  constexpr uint32_t TableSize = (EntryCount - 1u) * Stride + 8u;
  constexpr uint64_t TableBase = 0x500000u;

  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  // DS[0]: table V# (byte-addressed, size = TableSize)
  DescriptorSource tbl_src;
  tbl_src.dword_count = 4u;
  tbl_src.dwords = {Value(static_cast<uint32_t>(TableBase)), Value(0u), Value(TableSize),
                    Value((static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu)};
  program.descriptor_sources.push_back(tbl_src);

  // DS[1]: bounded indirect buffer table with table_maximum = 63
  DescriptorSource ind_src;
  ind_src.dword_count = 4u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 0u;
  ind.table_maximum = EntryCount - 1u;
  ind.table_stride = Stride;
  ind.table_scalar = true;
  ind.indexed = true;
  program.descriptor_sources.push_back(ind_src);

  program.info.buffers.push_back(
      {.source = 1u, .max_byte_extent = 4u, .read = true, .written = false});

  auto plan = Extract(program);

  std::vector<uint32_t> table_mem(TableSize / 4u, 0u);
  const uint32_t fmt_word = (static_cast<uint32_t>(BufferFormat::k32UInt) << 12u) | 0x0facu;
  for (uint32_t i = 0; i < EntryCount - 1u; ++i) {
    const uint32_t unique_id = i < 40u ? i : (i - 40u);
    const uint32_t w = (i * Stride) / 4u;
    table_mem[w + 0u] = 0x100000u + unique_id * 0x100u;
    table_mem[w + 1u] = 4u << 16u;
    table_mem[w + 2u] = 16u;
    table_mem[w + 3u] = fmt_word;
  }
  // Entry 63 has only 2 dwords in-bounds -> word 3 zero-filled -> Format == kInvalid -> null descriptor.
  table_mem[((EntryCount - 1u) * Stride) / 4u + 0u] = 0x999900u;
  table_mem[((EntryCount - 1u) * Stride) / 4u + 1u] = 4u << 16u;

  struct State {
    const std::vector<uint32_t> *mem = nullptr;
    uint32_t read_calls = 0;
  } state{&table_mem, 0u};

  const auto reader = +[](void *ud, uint64_t address, std::span<uint32_t> words) -> bool {
    auto &s = *static_cast<State *>(ud);
    ++s.read_calls;
    if (address < TableBase || (address - TableBase) % 4u != 0u) return false;
    const size_t first = static_cast<size_t>((address - TableBase) / 4u);
    if (first + words.size() > s.mem->size()) return false;
    std::copy_n(s.mem->begin() + first, words.size(), words.begin());
    return true;
  };

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .read_specialization_memory = reader,
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;
  Check(MaterializeResources(plan, runtime, snapshot, specialization),
        "large bounded table materialization failed");
  Check(state.read_calls == EntryCount,
        "strided bounded descriptor table should issue exact per-entry reads without reading padding");
  // Root is zero descriptor, plus 40 unique non-null child descriptors.
  Check(snapshot.buffers.size() == 41u && specialization.buffers.size() == 41u,
        "hash-interned bounded table should deduplicate to 40 unique children + 1 root");
  const auto map_off = specialization.buffers[0].indirect_mapping_offset;
  Check(snapshot.flattened_srt[map_off + 1u + 0u] == 1u &&
            snapshot.flattened_srt[map_off + 1u + 39u] == 40u &&
            snapshot.flattened_srt[map_off + 1u + 40u] == 1u &&
            snapshot.flattened_srt[map_off + 1u + 62u] == 23u,
        "duplicate and unique ordinals mismatch after hash interning");
}

void TestRangeSetFindGapContaining() {
  using Libs::Graphics::RangeSet;
  RangeSet set;
  uint64_t lo = 0, hi = 0;

  // Empty set returns full [bound_lo, bound_hi).
  Check(set.FindGapContaining(0x4100u, 4u, 0x4000u, 0x8000u, lo, hi) && lo == 0x4000u &&
            hi == 0x8000u,
        "empty RangeSet should return full page bounds");

  // Two dirty ranges inside [0x4000, 0x8000): [0x4000, 0x4100) and [0x5000, 0x5200).
  set.Add(0x4000u, 0x100u);
  set.Add(0x5000u, 0x200u);
  Check(set.FindGapContaining(0x4100u, 4u, 0x4000u, 0x8000u, lo, hi) && lo == 0x4100u &&
            hi == 0x5000u,
        "gap starting at exact dirty end should return [0x4100, 0x5000)");
  Check(set.FindGapContaining(0x4ffcu, 4u, 0x4000u, 0x8000u, lo, hi) && lo == 0x4100u &&
            hi == 0x5000u,
        "gap ending at exact next dirty start should return [0x4100, 0x5000)");
  Check(set.FindGapContaining(0x6000u, 4u, 0x4000u, 0x8000u, lo, hi) && lo == 0x5200u &&
            hi == 0x8000u,
        "trailing gap should be clipped to bound_hi");
  Check(!set.FindGapContaining(0x40fcu, 4u, 0x4000u, 0x8000u, lo, hi),
        "range intersecting dirty prefix must return false");
  Check(!set.FindGapContaining(0x4ffeu, 4u, 0x4000u, 0x8000u, lo, hi),
        "range intersecting next dirty start must return false");
  Check(!set.FindGapContaining(0x7ffeu, 4u, 0x4000u, 0x8000u, lo, hi),
        "range crossing bound_hi must return false");
}

} // namespace

void TestSpeculativeValidatorDeferredControlScope() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;
  using Libs::Graphics::Prospero::ImageType;

  // Build a plan with BOTH non-empty control_flow and a workgroup_axis=0 indirect image table
  // (SmallBoundedSelectorMax). When the control predicate is CPU-clean, deferred_control must be
  // false; when it is GPU-dirty, deferred_control must be true.
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 1;

  auto &entry = AddValueBlock(program);
  auto &taken = AddValueBlock(program);
  auto &untaken = AddValueBlock(program);

  program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
  auto &pred_addr = entry.AppendNewInst(ValueOpcode::GetAddressResource,
                                        {Value(0x2000u), Value(0u)});
  auto &pred_val = entry.AppendNewInst(
      ValueOpcode::LoadAddressU32,
      {Value(&pred_addr), Value(0u), Value(0u), Value(true)});
  pred_val.SetFlags(MemoryFlags{.index = 0});
  auto &cond = entry.AppendNewInst(ValueOpcode::INotEqual32,
                                   {Value(&pred_val), Value(0u)});
  entry.SetCondition(Value(&cond));
  entry.terminator.kind =
      Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::ConditionalBranch;
  entry.terminator.true_block = &taken;
  entry.terminator.false_block = &untaken;
  taken.terminator.kind = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
  untaken.terminator.kind = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

  DescriptorSource sel_src;
  sel_src.dword_count = 4u;
  sel_src.dwords = {Value(0x4000u), Value(8u << 16u), Value(64u), Value(0u)};
  program.descriptor_sources.push_back(sel_src);

  DescriptorSource tbl_src;
  tbl_src.dword_count = 2u;
  tbl_src.dwords = {Value(0x6000u), Value(0u)};
  program.descriptor_sources.push_back(tbl_src);

  DescriptorSource ind_src;
  ind_src.dword_count = 8u;
  ind_src.dwords.fill(Value(0u));
  auto &ind = ind_src.indirect_descriptor.emplace();
  ind.table_source = 1u;
  ind.table_stride = 32u;
  ind.table_immediate = 16u;
  ind.workgroup_axis = 0u;
  ind.selector_first = Value(0u);
  ind.selector.emplace(DescriptorSource::IndirectDescriptor::SelectorRead{
      .source = 0u, .stride = 8u, .offset = 4u, .bit_offset = 16u, .bit_mask = 3u});
  program.descriptor_sources.push_back(ind_src);

  program.info.images.push_back(
      {.source = 2u,
       .resource_class = ImageResourceClass::Sampled,
       .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
       .read = true});

  auto plan = Extract(program);

  struct State {
    bool pred_dirty = false;
    uint32_t validator_calls = 0;
    bool last_deferred_control = false;
  } state;

  FakeGuestMemory fake(
      +[](void *, uint64_t address, std::span<uint32_t> words) {
        if (address == 0x2000u) {
          words[0] = 1u;
          return true;
        }
        return false;
      },
      &state,
      +[](void *ud, uint64_t address) {
        return static_cast<State *>(ud)->pred_dirty && address == 0x2000u;
      });

  const auto reader = +[](void *, uint64_t address, std::span<uint32_t> words) -> bool {
    if (address >= 0x6010u && address < 0x6010u + 4u * 32u && ((address - 0x6010u) % 32u) == 0u &&
        words.size() == 8u) {
      const auto slot = static_cast<uint32_t>((address - 0x6010u) / 32u);
      words[0] = 0x1000u + slot;
      words[1] = static_cast<uint32_t>(BufferFormat::k8_8_8_8UNorm) << 20u;
      words[2] = 0u;
      words[3] = (static_cast<uint32_t>(ImageType::kColor2D) << 28u) | ShaderImageIdentitySwizzle;
      words[4] = words[5] = words[6] = words[7] = 0u;
      return true;
    }
    return false;
  };
  const auto validator = +[](void *ud, const ResourcePlan &, const ResourceSnapshot &,
                             const ResourceSpecialization &, bool deferred_control) -> bool {
    auto &s = *static_cast<State *>(ud);
    ++s.validator_calls;
    s.last_deferred_control = deferred_control;
    return true;
  };

  const std::array<uint32_t, 1> user_data{0u};
  SrtRuntime runtime{
      .user_data = user_data,
      .userdata = &state,
      .read_specialization_memory = reader,
      .indirect_args_address = 0x9000u,
      .validate_speculative = validator,
  };
  ResourceSnapshot snapshot;
  ResourceSpecialization specialization;

  // Case A: clean control predicate + deferred indirect args -> deferred_control == false.
  state.pred_dirty = false;
  state.validator_calls = 0;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.validator_calls == 1u && !state.last_deferred_control,
        "clean control flow with deferred indirect args must pass deferred_control=false");

  // Case B: even if plan has a uniform_fill that evaluated to None, !deferred_control still validates.
  plan.uniform_fill.fill.kind = UniformFillKind::Buffer;
  plan.uniform_fill.fill.words = 0u;
  state.validator_calls = 0;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.validator_calls == 1u && !state.last_deferred_control,
        "exact control flow with deferred indirect args must not be blocked by uniform_fill gate");
  plan.uniform_fill = {};

  // Case C: GPU-dirty control predicate + deferred indirect args -> deferred_control == true.
  state.pred_dirty = true;
  state.validator_calls = 0;
  Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
            state.validator_calls == 1u && state.last_deferred_control,
        "GPU-dirty control predicate must pass deferred_control=true to validator");
}

void TestEmulatedDepthCompareSpecialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;
  using Libs::Graphics::Prospero::ImageType;
  using Libs::Graphics::Prospero::SamplerFilter;

  // Image 0: R8G8B8A8_UNORM depth_compare -> emulated_depth_compare=true, depth_compare=false.
  // Image 1: R32_FLOAT depth_compare -> hardware depth_compare=true, emulated_depth_compare=false.
  // Both share sampler 0 -> SamplerPlan must split sampler 0 into Float (for image 0) and
  // DepthCompare (for image 1), and capture depth_compare_func + linear filter on sampler 0.
  Program program;
  program.stage = Libs::Graphics::ShaderType::Compute;
  program.srt_plan_complete = true;
  program.resource_tracking_complete = true;
  program.user_data_count = 16;

  auto &entry = AddValueBlock(program);
  entry.terminator.kind = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

  auto make_img_src = [](BufferFormat fmt, uint32_t addr) {
    DescriptorSource src;
    src.dword_count = 8u;
    src.dwords.fill(Value(0u));
    src.dwords[0] = Value(addr);
    src.dwords[1] = Value(static_cast<uint32_t>(fmt) << 20u);
    src.dwords[3] =
        Value((static_cast<uint32_t>(ImageType::kColor2D) << 28u) | ShaderImageIdentitySwizzle);
    return src;
  };
  program.descriptor_sources.push_back(make_img_src(BufferFormat::k8_8_8_8UNorm, 0x1000u));
  program.descriptor_sources.push_back(make_img_src(BufferFormat::k32Float, 0x2000u));

  auto &ud0 = entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(8))});
  auto &ud2 = entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(10))});
  DescriptorSource smp_src;
  smp_src.dword_count = 4u;
  smp_src.dwords = {Value(&ud0), Value(0u), Value(&ud2), Value(0u)};
  program.descriptor_sources.push_back(smp_src);

  program.info.images.push_back(
      {.source = 0u,
       .resource_class = ImageResourceClass::Sampled,
       .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
       .read = true,
       .depth_compare = true});
  program.info.images.push_back(
      {.source = 1u,
       .resource_class = ImageResourceClass::Sampled,
       .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
       .read = true,
       .depth_compare = true});
  program.info.samplers.push_back({.source = 2u});
  program.info.sampled_pairs.push_back({.image = 0u, .sampler = 0u});
  program.info.sampled_pairs.push_back({.image = 1u, .sampler = 0u});

  const auto plan = Extract(program);
  std::array<uint32_t, 16> user_data{};
  user_data[8] = 6u << 12u; // GreaterEqual
  user_data[10] = (static_cast<uint32_t>(SamplerFilter::kBilinear) << 20u) |
                  (static_cast<uint32_t>(SamplerFilter::kBilinear) << 22u);
  SrtRuntime runtime{.user_data = user_data};
  ResourceSnapshot snapshot;
  ResourceSpecialization spec;
  Check(MaterializeResources(plan, runtime, snapshot, spec),
        "emulated depth-compare materialization failed");
  Check(spec.images.size() == 2u && spec.images[0].emulated_depth_compare &&
            !spec.images[1].emulated_depth_compare,
        "only non-depth float format should set emulated_depth_compare");
  Check(spec.samplers.size() == 1u && spec.samplers[0].depth_compare_func == 6u &&
            spec.samplers[0].emulated_depth_compare_linear,
        "emulated depth-compare sampler did not capture compare_func and linear filter");

  ApplyResourceSpecialization(program, spec);
  Check(program.info.images[0].emulated_depth_compare && !program.info.images[0].depth_compare &&
            !program.info.images[1].emulated_depth_compare && program.info.images[1].depth_compare,
        "ApplyResourceSpecialization did not clear depth_compare on emulated image");
  Check(program.info.samplers.size() == 2u,
        "shared sampler between emulated and hardware depth-compare images must split into two variants");
  const auto &s_emulated = program.info.samplers[program.info.sampled_pairs[0].sampler];
  const auto &s_hardware = program.info.samplers[program.info.sampled_pairs[1].sampler];
  Check(!s_emulated.depth_compare && s_emulated.depth_compare_func == 6u &&
            s_emulated.emulated_depth_compare_linear && s_hardware.depth_compare &&
            s_emulated.snapshot_index == 0u && s_hardware.snapshot_index == 0u,
        "split sampler variants do not have expected depth_compare/compare_func flags");
}

void TestUnnormalizedSamplerSpecialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::Prospero::BufferFormat;
  using Libs::Graphics::Prospero::ImageType;

  // Direct sampler: ForceUnormCoords bit 15 populates specialization & SamplerResource.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 12;

    DescriptorSource img_src;
    img_src.dword_count = 8u;
    for (uint32_t i = 0; i < 8u; ++i) img_src.dwords[i] = Value(0u);
    img_src.dwords[0] = Value(0x1000u);
    img_src.dwords[1] = Value(static_cast<uint32_t>(BufferFormat::k32Float) << 20u);
    img_src.dwords[3] =
        Value((static_cast<uint32_t>(ImageType::kColor2D) << 28u) | ShaderImageIdentitySwizzle);
    program.descriptor_sources.push_back(img_src);

    auto &entry = AddValueBlock(program);
    entry.terminator.kind = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;
    auto &ud0 = entry.AppendNewInst(ValueOpcode::GetUserData, {Value(ScalarReg(8))});
    DescriptorSource smp_src;
    smp_src.dword_count = 4u;
    smp_src.dwords = {Value(&ud0), Value(0u), Value(0u), Value(0u)};
    program.descriptor_sources.push_back(smp_src);

    program.info.images.push_back(
        {.source = 0u,
         .resource_class = ImageResourceClass::Sampled,
         .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
         .read = true});
    program.info.samplers.push_back({.source = 1u});
    program.info.sampled_pairs.push_back({.image = 0u, .sampler = 0u});

    const auto plan = Extract(program);
    std::array<uint32_t, 12> user_data{};
    SrtRuntime runtime{.user_data = user_data};
    ResourceSnapshot snap_norm, snap_unnorm;
    ResourceSpecialization spec_norm, spec_unnorm;

    user_data[8] = 0u;
    Check(MaterializeResources(plan, runtime, snap_norm, spec_norm) &&
              spec_norm.samplers.size() == 1u && !spec_norm.samplers[0].unnormalized_coords,
          "normalized direct sampler must clear unnormalized_coords");

    user_data[8] = 1u << 15u;
    Check(MaterializeResources(plan, runtime, snap_unnorm, spec_unnorm) &&
              spec_unnorm.samplers.size() == 1u && spec_unnorm.samplers[0].unnormalized_coords,
          "ForceUnormCoords direct sampler must set unnormalized_coords");
    Check(spec_norm != spec_unnorm,
          "unnormalized_coords must distinguish ResourceSpecialization entries");

    ApplyResourceSpecialization(program, spec_unnorm);
    Check(program.info.samplers.size() == 1u && program.info.samplers[0].unnormalized_coords,
          "ApplyResourceSpecialization must propagate unnormalized_coords to SamplerResource");
  }

  // Indirect sampler table: per-candidate ForceUnormCoords flags are captured independently.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 1;
    auto &entry = AddValueBlock(program);
    entry.terminator.kind = Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

    DescriptorSource img_src;
    img_src.dword_count = 8u;
    img_src.dwords.fill(Value(0u));
    img_src.dwords[0] = Value(0x1000u);
    img_src.dwords[1] = Value(static_cast<uint32_t>(BufferFormat::k32Float) << 20u);
    img_src.dwords[3] =
        Value((static_cast<uint32_t>(ImageType::kColor2D) << 28u) | ShaderImageIdentitySwizzle);
    program.descriptor_sources.push_back(img_src);

    DescriptorSource tbl_src;
    tbl_src.dword_count = 2u;
    tbl_src.dwords = {Value(0x7000u), Value(0u)};
    program.descriptor_sources.push_back(tbl_src);

    DescriptorSource ind_smp;
    ind_smp.dword_count = 4u;
    ind_smp.dwords.fill(Value(0u));
    auto &ind = ind_smp.indirect_descriptor.emplace();
    ind.table_source = 1u;
    ind.table_stride = 16u;
    ind.table_immediate = 0u;
    ind.selector_first = Value(0u);
    ind.key_count = Value(2u);
    program.descriptor_sources.push_back(ind_smp);

    program.info.images.push_back(
        {.source = 0u,
         .resource_class = ImageResourceClass::Sampled,
         .dimension = Libs::Graphics::ShaderRecompiler::Decoder::ImageDimension::Dim2D,
         .read = true});
    program.info.samplers.push_back({.source = 2u});
    program.info.sampled_pairs.push_back({.image = 0u, .sampler = 0u});

    const auto plan = Extract(program);
    const auto reader = +[](void *, uint64_t address, std::span<uint32_t> words) -> bool {
      if (words.size() == 4u && (address == 0x7000u || address == 0x7010u)) {
        words[0] = (address == 0x7010u) ? (1u << 15u) : 0u;
        words[1] = words[2] = words[3] = 0u;
        return true;
      }
      return false;
    };
    const std::array<uint32_t, 1> user_data{0u};
    SrtRuntime runtime{.user_data = user_data, .read_specialization_memory = reader};
    ResourceSnapshot snapshot;
    ResourceSpecialization specialization;
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              specialization.samplers.size() == 2u &&
              !specialization.samplers[0].unnormalized_coords &&
              specialization.samplers[1].unnormalized_coords,
          "indirect sampler candidates must preserve per-slot unnormalized_coords");

    ApplyResourceSpecialization(program, specialization);
    Check(program.info.samplers.size() == 2u &&
              !program.info.samplers[0].unnormalized_coords &&
              program.info.samplers[1].unnormalized_coords,
          "ApplyResourceSpecialization must preserve indirect sampler unnormalized_coords");
  }
}

void TestSpeculativeReachabilityDefiniteVsSpeculative() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  using Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind;

  // Subtest A: entry splits on UndefU1 into def_branch and dirty_branch.
  // dirty_branch branches on GPU-dirty predicate to spec_only (S_spec) and merge.
  // def_branch unconditionally reaches merge and feeds Phi(UndefU32 from def_branch,
  // dirty load from dirty_branch), whose comparison reaches def_use (S_def).
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 1;

    auto &entry = AddValueBlock(program);
    auto &def_branch = AddValueBlock(program);
    auto &dirty_branch = AddValueBlock(program);
    auto &spec_only = AddValueBlock(program);
    auto &merge = AddValueBlock(program);
    auto &def_use = AddValueBlock(program);
    auto &exit_blk = AddValueBlock(program);

    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
    auto &undef_u1 = entry.AppendNewInst(ValueOpcode::UndefU1);
    entry.SetCondition(Value(&undef_u1));
    entry.terminator.kind = TerminatorKind::ConditionalBranch;
    entry.terminator.true_block = &def_branch;
    entry.terminator.false_block = &dirty_branch;

    auto &undef_u32 = def_branch.AppendNewInst(ValueOpcode::UndefU32);
    def_branch.terminator.kind = TerminatorKind::Branch;
    def_branch.terminator.true_block = &merge;

    auto &dirty_addr = dirty_branch.AppendNewInst(ValueOpcode::GetAddressResource,
                                                  {Value(0x3000u), Value(0u)});
    auto &dirty_val = dirty_branch.AppendNewInst(
        ValueOpcode::LoadAddressU32, {Value(&dirty_addr), Value(0u), Value(0u), Value(true)});
    dirty_val.SetFlags(MemoryFlags{.index = 0});
    auto &dirty_cond =
        dirty_branch.AppendNewInst(ValueOpcode::INotEqual32, {Value(&dirty_val), Value(0u)});
    dirty_branch.SetCondition(Value(&dirty_cond));
    dirty_branch.terminator.kind = TerminatorKind::ConditionalBranch;
    dirty_branch.terminator.true_block = &spec_only;
    dirty_branch.terminator.false_block = &merge;

    spec_only.terminator.kind = TerminatorKind::Branch;
    spec_only.terminator.true_block = &exit_blk;

    auto &phi = merge.AppendNewInst(ValueOpcode::Phi);
    phi.AddPhiOperand(&def_branch, Value(&undef_u32));
    phi.AddPhiOperand(&dirty_branch, Value(&dirty_val));
    auto &merge_cond = merge.AppendNewInst(ValueOpcode::IEqual32, {Value(3u), Value(&phi)});
    merge.SetCondition(Value(&merge_cond));
    merge.terminator.kind = TerminatorKind::ConditionalBranch;
    merge.terminator.true_block = &def_use;
    merge.terminator.false_block = &exit_blk;

    def_use.terminator.kind = TerminatorKind::Branch;
    def_use.terminator.true_block = &exit_blk;
    exit_blk.terminator.kind = TerminatorKind::Return;

    // Source 0 = S_spec (used only in spec_only), Source 1 = S_def (used in def_use).
    for (uint32_t s = 0; s < 2u; ++s) {
      DescriptorSource ds;
      ds.dword_count = 4u;
      ds.dwords = {Value(0x4000u + s * 0x100u), Value(4u << 16u), Value(16u), Value(0u)};
      program.descriptor_sources.push_back(ds);
      program.info.buffers.push_back({.source = s, .max_byte_extent = 4u, .written = true});
    }
    program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0u});
    program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 1u});
    auto &h0 = spec_only.AppendNewInst(ValueOpcode::GetBufferResource,
                                       {Value(0u), Value(0u), Value(0u), Value(0u)}, 0u);
    auto &st0 = spec_only.AppendNewInst(
        ValueOpcode::StoreBufferU32, {Value(&h0), Value(0u), Value(0u), Value(0u), Value(1u), Value(true)});
    st0.SetFlags(MemoryFlags{.index = 1u});
    auto &h1 = def_use.AppendNewInst(ValueOpcode::GetBufferResource,
                                     {Value(0u), Value(0u), Value(0u), Value(0u)}, 1u);
    auto &st1 = def_use.AppendNewInst(
        ValueOpcode::StoreBufferU32, {Value(&h1), Value(0u), Value(0u), Value(0u), Value(2u), Value(true)});
    st1.SetFlags(MemoryFlags{.index = 2u});

    auto plan = Extract(program);

    struct State {
      bool dirty = true;
    } state;
    FakeGuestMemory fake(
        +[](void *, uint64_t address, std::span<uint32_t> words) {
          if (address == 0x3000u) {
            words[0] = 1u;
            return true;
          }
          return false;
        },
        &state,
        +[](void *ud, uint64_t address) {
          return static_cast<State *>(ud)->dirty && address == 0x3000u;
        });

    const std::array<uint32_t, 1> ud{0u};
    SrtRuntime runtime{.user_data = ud};
    std::vector<uint32_t> flat;
    bool deferred = false;

    state.dirty = true;
    Check(WalkSrt(plan, runtime, flat, nullptr, &deferred) && deferred,
          "dirty predicate must defer control read");
    Check(WalkedActive(plan, 1u) && !WalkedActiveSpeculative(plan, 1u),
          "definitely reachable S_def must not be marked speculative");
    Check(WalkedActive(plan, 0u) && WalkedActiveSpeculative(plan, 0u),
          "speculatively reachable S_spec must be marked speculative");

    deferred = false;
    state.dirty = false;
    Check(WalkSrt(plan, runtime, flat, nullptr, &deferred) && !deferred,
          "clean predicate must not defer control read");
    Check(WalkedActive(plan, 1u) && !WalkedActiveSpeculative(plan, 1u) &&
              WalkedActive(plan, 0u) && !WalkedActiveSpeculative(plan, 0u),
          "clean walk must mark all active sources definite");
  }

  // Subtest B: cached deferred-unknown predicate reused in a second block must still mark
  // the second block's targets as speculative.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 1;

    auto &entry = AddValueBlock(program);
    auto &b1 = AddValueBlock(program);
    auto &s1 = AddValueBlock(program);
    auto &b2 = AddValueBlock(program);
    auto &s2 = AddValueBlock(program);
    auto &end = AddValueBlock(program);

    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
    auto &undef_u1 = entry.AppendNewInst(ValueOpcode::UndefU1);
    auto &dirty_addr = entry.AppendNewInst(ValueOpcode::GetAddressResource,
                                           {Value(0x3100u), Value(0u)});
    auto &dirty_val = entry.AppendNewInst(
        ValueOpcode::LoadAddressU32, {Value(&dirty_addr), Value(0u), Value(0u), Value(true)});
    dirty_val.SetFlags(MemoryFlags{.index = 0});
    auto &shared_cond =
        entry.AppendNewInst(ValueOpcode::INotEqual32, {Value(&dirty_val), Value(0u)});
    entry.SetCondition(Value(&undef_u1));
    entry.terminator.kind = TerminatorKind::ConditionalBranch;
    entry.terminator.true_block = &b1;
    entry.terminator.false_block = &b2;

    b1.SetCondition(Value(&shared_cond));
    b1.terminator.kind = TerminatorKind::ConditionalBranch;
    b1.terminator.true_block = &s1;
    b1.terminator.false_block = &end;
    s1.terminator.kind = TerminatorKind::Branch;
    s1.terminator.true_block = &end;

    b2.SetCondition(Value(&shared_cond));
    b2.terminator.kind = TerminatorKind::ConditionalBranch;
    b2.terminator.true_block = &s2;
    b2.terminator.false_block = &end;
    s2.terminator.kind = TerminatorKind::Branch;
    s2.terminator.true_block = &end;
    end.terminator.kind = TerminatorKind::Return;

    for (uint32_t s = 0; s < 2u; ++s) {
      DescriptorSource ds;
      ds.dword_count = 4u;
      ds.dwords = {Value(0x5000u + s * 0x100u), Value(4u << 16u), Value(16u), Value(0u)};
      program.descriptor_sources.push_back(ds);
      program.info.buffers.push_back({.source = s, .max_byte_extent = 4u, .written = true});
      program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = s});
    }
    auto &h0 = s1.AppendNewInst(ValueOpcode::GetBufferResource,
                                {Value(0u), Value(0u), Value(0u), Value(0u)}, 0u);
    auto &st0 = s1.AppendNewInst(
        ValueOpcode::StoreBufferU32, {Value(&h0), Value(0u), Value(0u), Value(0u), Value(1u), Value(true)});
    st0.SetFlags(MemoryFlags{.index = 1u});
    auto &h1 = s2.AppendNewInst(ValueOpcode::GetBufferResource,
                                {Value(0u), Value(0u), Value(0u), Value(0u)}, 1u);
    auto &st1 = s2.AppendNewInst(
        ValueOpcode::StoreBufferU32, {Value(&h1), Value(0u), Value(0u), Value(0u), Value(2u), Value(true)});
    st1.SetFlags(MemoryFlags{.index = 2u});

    auto plan = Extract(program);
    FakeGuestMemory fake(
        nullptr, nullptr,
        +[](void *, uint64_t address) { return address == 0x3100u; });
    const std::array<uint32_t, 1> ud{0u};
    SrtRuntime runtime{.user_data = ud};
    std::vector<uint32_t> flat;
    bool deferred = false;
    Check(WalkSrt(plan, runtime, flat, nullptr, &deferred) && deferred,
          "shared dirty predicate must defer");
    Check(WalkedActiveSpeculative(plan, 0u) && WalkedActiveSpeculative(plan, 1u),
          "reused cached deferred predicate must still mark second branch speculative");
  }

  // Subtest C: descriptor dword depending on a control_phi is downgraded to speculative
  // whenever any control read was deferred.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 1;

    auto &entry = AddValueBlock(program);
    auto &a = AddValueBlock(program);
    auto &a1 = AddValueBlock(program);
    auto &b = AddValueBlock(program);
    auto &m = AddValueBlock(program);

    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
    auto &undef_u1 = entry.AppendNewInst(ValueOpcode::UndefU1);
    entry.SetCondition(Value(&undef_u1));
    entry.terminator.kind = TerminatorKind::ConditionalBranch;
    entry.terminator.true_block = &a;
    entry.terminator.false_block = &b;

    auto &dirty_addr = a.AppendNewInst(ValueOpcode::GetAddressResource, {Value(0x3200u), Value(0u)});
    auto &dirty_val = a.AppendNewInst(
        ValueOpcode::LoadAddressU32, {Value(&dirty_addr), Value(0u), Value(0u), Value(true)});
    dirty_val.SetFlags(MemoryFlags{.index = 0});
    auto &dirty_cond = a.AppendNewInst(ValueOpcode::INotEqual32, {Value(&dirty_val), Value(0u)});
    a.SetCondition(Value(&dirty_cond));
    a.terminator.kind = TerminatorKind::ConditionalBranch;
    a.terminator.true_block = &a1;
    a.terminator.false_block = &m;

    a1.terminator.kind = TerminatorKind::Branch;
    a1.terminator.true_block = &m;

    b.terminator.kind = TerminatorKind::Branch;
    b.terminator.true_block = &m;

    m.terminator.kind = TerminatorKind::Return;

    auto &phi_base = m.AppendNewInst(ValueOpcode::Phi);
    phi_base.AddPhiOperand(&a, Value(0x6000u));
    phi_base.AddPhiOperand(&a1, Value(0x6000u));
    phi_base.AddPhiOperand(&b, Value(0x6000u));

    DescriptorSource ds;
    ds.dword_count = 4u;
    ds.dwords = {Value(&phi_base), Value(4u << 16u), Value(16u), Value(0u)};
    program.descriptor_sources.push_back(ds);
    program.info.buffers.push_back({.source = 0u, .max_byte_extent = 4u, .written = true});
    program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0u});
    auto &h0 = m.AppendNewInst(ValueOpcode::GetBufferResource,
                               {Value(0u), Value(0u), Value(0u), Value(0u)}, 0u);
    auto &st0 = m.AppendNewInst(
        ValueOpcode::StoreBufferU32, {Value(&h0), Value(0u), Value(0u), Value(0u), Value(1u), Value(true)});
    st0.SetFlags(MemoryFlags{.index = 1u});

    // Manually attach control_phi_predecessors on the extracted plan for phi_base.
    auto plan = Extract(program);
    const Inst *cloned_phi = plan.descriptor_sources[0].dwords[0].TryInstruction();
    if (cloned_phi != nullptr && cloned_phi->GetOpcode() == ValueOpcode::Phi) {
      plan.control_phi_predecessors[cloned_phi] = {1u, 2u, 3u};
      CompileSrtWalker(plan);
      FakeGuestMemory fake(
          nullptr, nullptr,
          +[](void *, uint64_t address) { return address == 0x3200u; });
      const std::array<uint32_t, 1> ud{0u};
      SrtRuntime runtime{.user_data = ud};
      std::vector<uint32_t> flat;
      bool deferred = false;
      Check(WalkSrt(plan, runtime, flat, nullptr, &deferred) && deferred,
            "control_phi descriptor subtest must defer");
      Check(WalkedActive(plan, 0u) && WalkedActiveSpeculative(plan, 0u),
            "descriptor depending on control_phi must be downgraded to speculative when any control read defers");
    }
  }

  // Subtest D: no-op diamond on a GPU-dirty predicate skips evaluating the predicate.
  {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    program.user_data_count = 1;

    auto &entry = AddValueBlock(program);
    auto &empty_pass = AddValueBlock(program);
    auto &post = AddValueBlock(program);

    program.memory_info.push_back({.kind = ResourceKind::ScalarAddress});
    auto &dirty_addr =
        entry.AppendNewInst(ValueOpcode::GetAddressResource, {Value(0x3300u), Value(0u)});
    auto &dirty_val = entry.AppendNewInst(
        ValueOpcode::LoadAddressU32, {Value(&dirty_addr), Value(0u), Value(0u), Value(true)});
    dirty_val.SetFlags(MemoryFlags{.index = 0});
    auto &dirty_cond =
        entry.AppendNewInst(ValueOpcode::INotEqual32, {Value(&dirty_val), Value(0u)});
    entry.SetCondition(Value(&dirty_cond));
    entry.terminator.kind = TerminatorKind::ConditionalBranch;
    entry.terminator.true_block = &empty_pass;
    entry.terminator.false_block = &post;

    empty_pass.terminator.kind = TerminatorKind::Branch;
    empty_pass.terminator.true_block = &post;
    post.terminator.kind = TerminatorKind::Return;

    DescriptorSource ds;
    ds.dword_count = 4u;
    ds.dwords = {Value(0x7000u), Value(4u << 16u), Value(16u), Value(0u)};
    program.descriptor_sources.push_back(ds);
    program.info.buffers.push_back({.source = 0u, .max_byte_extent = 4u, .written = true});
    program.memory_info.push_back({.kind = ResourceKind::Buffer, .resource = 0u});
    auto &h0 = post.AppendNewInst(ValueOpcode::GetBufferResource,
                                  {Value(0u), Value(0u), Value(0u), Value(0u)}, 0u);
    auto &st0 = post.AppendNewInst(
        ValueOpcode::StoreBufferU32, {Value(&h0), Value(0u), Value(0u), Value(0u), Value(1u), Value(true)});
    st0.SetFlags(MemoryFlags{.index = 1u});

    auto plan = Extract(program);
    uint32_t dirty_checks = 0;
    FakeGuestMemory fake(
        nullptr, &dirty_checks,
        +[](void *ud, uint64_t address) {
          if (address == 0x3300u) ++*static_cast<uint32_t *>(ud);
          return address == 0x3300u;
        });
    const std::array<uint32_t, 1> ud{0u};
    SrtRuntime runtime{.user_data = ud};
    std::vector<uint32_t> flat;
    bool deferred = false;
    Check(WalkSrt(plan, runtime, flat, nullptr, &deferred) && !deferred && dirty_checks == 0u,
          "no-op diamond must skip evaluating GPU-dirty control predicate");
    Check(WalkedActive(plan, 0u) && !WalkedActiveSpeculative(plan, 0u),
          "post-diamond source must be definitely active");
  }
}

void TestUniformCopyAnalysisAndSerialization() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  const auto make_copy_program = [](uint32_t words, bool formatted, uint32_t group_stride,
                                    uint32_t src_res, uint32_t dst_res, bool mismatch_index,
                                    bool extra_written_buffer) {
    Program program;
    program.stage = Libs::Graphics::ShaderType::Compute;
    program.user_data_count = 8;
    program.srt_plan_complete = true;
    program.resource_tracking_complete = true;
    auto &block = AddValueBlock(program);
    block.terminator.kind =
        Libs::Graphics::ShaderRecompiler::CFG::TerminatorKind::Return;

    auto make_desc = [&](uint32_t base_reg) {
      DescriptorSource source;
      source.dword_count = 4;
      for (uint32_t i = 0; i < 4; ++i) {
        auto &ud = block.AppendNewInst(
            ValueOpcode::GetUserData,
            {Value(static_cast<ScalarReg>(base_reg + i))});
        source.dwords[i] = Value(&ud);
      }
      const auto index = static_cast<uint32_t>(program.descriptor_sources.size());
      program.descriptor_sources.push_back(source);
      return index;
    };
    const auto src_source = make_desc(0);
    const auto dst_source = make_desc(4);
    program.info.buffers.push_back(
        {.source = src_source, .read = true, .written = (src_res == dst_res)});
    if (dst_res != src_res) {
      program.info.buffers.push_back(
          {.source = dst_source, .read = false, .written = true});
    }
    if (extra_written_buffer) {
      program.info.buffers.push_back(
          {.source = dst_source, .read = false, .written = true});
    }

    auto &local_x = block.AppendNewInst(
        ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::LocalInvocationId)), Value(0u)});
    auto &group_x = block.AppendNewInst(
        ValueOpcode::GetBuiltin,
        {Value(static_cast<uint32_t>(StageInputKind::WorkgroupId)), Value(0u)});
    auto &scaled = block.AppendNewInst(
        ValueOpcode::IMul32, {Value(&group_x), Value(group_stride)});
    auto &index = block.AppendNewInst(
        ValueOpcode::IAdd32, {Value(&scaled), Value(&local_x)});
    Value load_index(&index);
    if (mismatch_index) {
      auto &shifted = block.AppendNewInst(ValueOpcode::IAdd32, {Value(&index), Value(1u)});
      load_index = Value(&shifted);
    }

    program.memory_info.push_back({.kind = ResourceKind::Buffer,
                                   .resource = src_res,
                                   .data_dwords = words,
                                   .data_bits = 32,
                                   .formatted = formatted,
                                   .idxen = true});
    program.memory_info.push_back({.kind = ResourceKind::Buffer,
                                   .resource = dst_res,
                                   .data_dwords = words,
                                   .data_bits = 32,
                                   .formatted = formatted,
                                   .idxen = true});
    constexpr std::array loads{ValueOpcode::LoadBufferU32, ValueOpcode::LoadBufferU32x2,
                               ValueOpcode::LoadBufferU32x3, ValueOpcode::LoadBufferU32x4};
    constexpr std::array stores{ValueOpcode::StoreBufferU32, ValueOpcode::StoreBufferU32x2,
                                ValueOpcode::StoreBufferU32x3, ValueOpcode::StoreBufferU32x4};
    auto &load = block.AppendNewInst(
        loads[words - 1], {Value(src_res), load_index, Value(0u), Value(0u), Value(true)});
    load.SetFlags(MemoryFlags{.index = 0});
    auto &store = block.AppendNewInst(
        stores[words - 1],
        {Value(dst_res), Value(&index), Value(0u), Value(0u), Value(&load), Value(true)});
    store.SetFlags(MemoryFlags{.index = 1});
    return program;
  };

  // Raw 1-dword copy (group_stride = 640): extracted, round-tripped, and materialized into snapshot.
  {
    const auto plan = Extract(make_copy_program(1, false, 640, 0, 1, false, false));
    Check(plan.uniform_copy.words == 1u && !plan.uniform_copy.formatted &&
              plan.uniform_copy.src_resource == 0u && plan.uniform_copy.dst_resource == 1u &&
              plan.uniform_copy.group_stride == 640u,
          "raw 1-dword UniformCopy was not extracted or preserved across serialization");
    const std::array<uint32_t, 8> user_data{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    SrtRuntime runtime{.user_data = user_data};
    ResourceSnapshot snapshot;
    ResourceSpecialization specialization;
    Check(MaterializeResources(plan, runtime, snapshot, specialization) &&
              snapshot.uniform_copy == plan.uniform_copy,
          "UniformCopy was not copied into ResourceSnapshot");
  }
  // Formatted 4-dword copy.
  {
    const auto plan = Extract(make_copy_program(4, true, 64, 0, 1, false, false));
    Check(plan.uniform_copy.words == 4u && plan.uniform_copy.formatted &&
              plan.uniform_copy.src_resource == 0u && plan.uniform_copy.dst_resource == 1u &&
              plan.uniform_copy.group_stride == 64u,
          "formatted 4-dword UniformCopy was not extracted");
  }
  // Negative cases: mismatched index, same resource, extra written buffer.
  {
    const auto mismatch = Extract(make_copy_program(1, false, 64, 0, 1, true, false));
    Check(mismatch.uniform_copy.words == 0u,
          "UniformCopy accepted mismatched src/dst element index");
    const auto same_res = Extract(make_copy_program(1, false, 64, 0, 0, false, false));
    Check(same_res.uniform_copy.words == 0u,
          "UniformCopy accepted identical src and dst buffer resources");
    const auto extra_wr = Extract(make_copy_program(1, false, 64, 0, 1, false, true));
    Check(extra_wr.uniform_copy.words == 0u,
          "UniformCopy accepted an extra written buffer resource");
  }
}

void TestStructuredFormattedBufferBindingSize() {
  using namespace Libs::Graphics::ShaderRecompiler::IR;
  Libs::Graphics::ShaderBufferResource desc{};
  // Match 0x8b91c681006e0586 buf[11]: stride=52, recs=147456, oob=0, fmt=k32_32Float (8 bytes).
  desc.fields[0] = 0x335c002cu;
  desc.fields[1] = 0x00340050u; // stride=52, base_hi=0x50
  desc.fields[2] = 147456u;
  desc.fields[3] = Libs::Graphics::DstSel(4, 5, 6, 7) |
                   (static_cast<uint32_t>(Libs::Graphics::Prospero::BufferFormat::k32_32Float) << 12u);

  BufferResource res{};
  res.written = true;
  res.formatted = true;
  res.raw_or_typed = false;
  res.scalar = false;
  res.has_record_byte_offset = false;
  Check(BufferBindingSize(res, desc) == (147456ull - 1ull) * 52ull + 8ull,
        "zero-offset structured formatted buffer size was not tightened");

  BufferResource with_offset = res;
  with_offset.has_record_byte_offset = true;
  Check(BufferBindingSize(with_offset, desc) == 147456ull * 52ull,
        "nonzero-offset structured formatted buffer size was erroneously tightened");

  BufferResource raw_res = res;
  raw_res.raw_or_typed = true;
  Check(BufferBindingSize(raw_res, desc) == 147456ull * 52ull,
        "raw/typed buffer size was erroneously tightened");

  Libs::Graphics::ShaderBufferResource oob_desc = desc;
  oob_desc.fields[3] |= (1u << 28u); // OOB_SELECT=1
  Check(BufferBindingSize(res, oob_desc) == 147456ull * 52ull,
        "non-OOB0 buffer size was erroneously tightened");
}

namespace Common {

void DbgExitHandler(const char *, int, std::string_view) { std::abort(); }

void DbgExitIfHandler(const char *, const char *, int) { std::abort(); }

} // namespace Common

int main() {
  TestWalkerLoadsBypassSpecializationReader();
  TestNativeNestedSrtRefresh();
  TestIntegerRuntimeValueFollowsSrtReads();
  TestSrtAliasesShareReads();
  TestUniformVectorDescriptorRead();
  TestUniformWideIndexedDescriptorRead();
  TestNarrowedExecConjunctDescriptorRead();
  TestExactReciprocalDescriptorArithmetic();
  TestUnbasedFlatCacheHitMaterializes();
  for (const bool memory_condition : {false, true})
    TestWrittenDescriptorPredicateReads(memory_condition);
  TestFailedMaterializationRejectsStage();
  TestSharedControlPredicates();
  TestNestedExecPredicatesReuseReads();
  TestFiniteImageRefreshReusesScalarReads();
  for (const bool independent_mask : {false, true})
    TestEmptyTraversalSkipsUnmappedDescriptor(independent_mask);
  TestEmptyTraversalSkipsUnmappedDescriptor(false, true);
  TestCyclicControlPredicatesRemainUnknown();
  TestBackEdgeReachesPhiPredecessor();
  TestEmptyScalarBufferSpecialization();
  TestMixedSamplerVariantsShareRuntimeDescriptor();
  TestIndirectStorageSwizzles();
  TestStorageFillSwizzle();
  TestSignedStorageSpecialization();
  for (const bool atomic64 : {false, true}) TestUnreachedImageIgnoresSharedDescriptor(atomic64);
  for (const bool mixed : {false, true}) TestIndirectImageSamplerClasses(mixed);
  TestShaderCacheRecords();
  TestSpeculativeControlFlowDefersGpuDirtyPredicate();
  TestSpeculativeControlFlowFallsBackWhenPredicateAlsoFeedsDescriptor();
  TestSpeculativeControlFlowFallsBackWhenSrtReadDependsOnDeferredPredicate();
  TestIndirectWorkgroupCountSkippedForEmptyTable();
  TestIndirectWorkgroupCountSkippedForSmallBoundedSelectorDomain();
  TestIndirectWorkgroupCountSkippedForCleanSelectorBuffer();
  TestIndirectWorkgroupCountCleanBoundedTableSingleEntryKeepsNullRoot();
  TestStrictOpChecksNonReadOperandBeforeMemoryRead();
  TestIndirectWorkgroupCountSpeculativeRejectsWriteOverlap();
  TestSrtCleanBackingCacheHitAndInvalidation();
  TestDerivedPlanDirectBufferUsageAndWorkgroupFlag();
  TestIndirectBoundedTableLargeHashIntern();
  TestRangeSetFindGapContaining();
  TestSpeculativeValidatorDeferredControlScope();
  TestSpeculativeReachabilityDefiniteVsSpeculative();
  TestUnnormalizedSamplerSpecialization();
  TestEmulatedDepthCompareSpecialization();
  TestUniformCopyAnalysisAndSerialization();
  TestStructuredFormattedBufferBindingSize();
  std::puts("ResourceMaterializationTests: all cases passed");
  return 0;
}

// Keep this focused standalone target self-contained by amalgamating its small
// typed-IR implementation set.
#include "graphics/shader/recompiler/ir/Block.cpp"
#include "graphics/shader/recompiler/ir/Program.cpp"
#include "graphics/shader/recompiler/ir/Type.cpp"
#include "graphics/shader/recompiler/ir/Value.cpp"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"
