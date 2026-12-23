  // Writes a guest BVH of header format `format` in 64-byte node units at `words`, header first.
  struct GuestBvh {
    static constexpr u32 Empty = ~0u;
    u32 *words;
    u32 format = 1;

    static u32 Link(u32 index, u32 kind) { return index << 3 | kind; }
    u32 *Node(u32 unit) const { return words + unit * 16; }
    void Header(u32 properties, u32 size) const {
      words[0] = 0x5f525350u; // "PSR_BVHL"
      words[1] = 0x4c485642u;
      words[0x10 / 4] = size;
      // Format 10 builders also write the base layout (0x20000) and a large build (0x2000000).
      words[0x18 / 4] = properties | (format == 10 ? 0x2020000u : 0u);
      words[0xfc / 4] = format;
    }
    // A BLAS's node units and records [begin, end), 8 bytes higher in format 10.
    void Records(u32 nodes, u32 begin, u32 end) const {
      u32 *at = words + (format == 10 ? 2 : 0);
      at[0x50 / 4] = nodes;
      at[0x58 / 4] = end;
      at[0x84 / 4] = begin;
    }
    // A TLAS's instance offset, 8 bytes higher in format 10, and count, at +0x74 in format 3.
    void Instances(u32 offset, u32 count) const {
      words[(format == 10 ? 0x30 : 0x28) / 4] = offset;
      words[(format == 3 ? 0x74 : 0x70) / 4] = count;
    }
    void Children(u32 unit, std::array<u32, 4> links) const {
      std::ranges::copy(links, Node(unit));
    }
    // Child bounds {min xyz, max xyz} of the FP32 box at `unit`.
    void Bounds(u32 unit, u32 child, std::array<float, 6> bounds) const {
      for (u32 i = 0; i < bounds.size(); ++i) {
        Node(unit)[4 + child * 6 + i] = std::bit_cast<u32>(bounds[i]);
      }
    }
    // Five vertices (x, y) at z = 5; word 15 holds each triangle's remap byte.
    void Fan(u32 unit, std::array<float, 10> xy, u32 remap) const {
      for (u32 vertex = 0; vertex < 5; ++vertex) {
        Node(unit)[vertex * 3] = std::bit_cast<u32>(xy[vertex * 2]);
        Node(unit)[vertex * 3 + 1] = std::bit_cast<u32>(xy[vertex * 2 + 1]);
        Node(unit)[vertex * 3 + 2] = std::bit_cast<u32>(5.0f);
      }
      Node(unit)[15] = remap;
    }
    void Record(u32 index, u32 unit, u32 triangle, bool last) const {
      words[index * 2] = Link(unit, triangle);
      words[index * 2 + 1] = index | (last ? 1u << 31 : 0u);
    }
    // An instance record at byte `offset`. Flags: mask in bits 8..15, bit 0 opaque, bit 1
    // non-opaque; object-to-world columns. Format 10 holds the BLAS >> 3 at +48 under the low
    // flags at bit 54, the mask in bits 24..31 and rows.
    u32 *Instance(u32 offset, uint64_t blas, u32 root, u32 flags,
                  std::array<float, 12> columns) const {
      u32 *at = words + offset / 4;
      const bool v10 = format == 10;
      const uint64_t encoded = v10 ? blas >> 3 | uint64_t{flags & 0xffu} << 54 : blas;
      at[v10 ? 12 : 0] = static_cast<u32>(encoded);
      at[v10 ? 13 : 1] = static_cast<u32>(encoded >> 32);
      at[56 / 4] = root;
      at[60 / 4] = v10 ? (flags >> 8 & 0xffu) << 24 : flags;
      for (u32 i = 0; i < columns.size(); ++i) {
        at[64 / 4 + (v10 ? i % 3 * 4 + i / 3 : i)] = std::bit_cast<u32>(columns[i]);
      }
      return at;
    }
  };

  // A BLAS of two fan nodes under a root box (unit 4) over boxes A (unit 6: records 96, 97) and
  // B (unit 8: records 98, 99).
  static void WriteFanBlas(const GuestBvh &bvh) {
    using G = GuestBvh;
    bvh.Header(0x40, 100 * 8);
    bvh.Records(12, 96, 100);
    bvh.Children(4, {G::Link(6, 5), G::Link(8, 5), G::Empty, G::Empty});
    bvh.Bounds(4, 0, {0, 0, 4.5f, 1, 1, 5.5f});
    bvh.Bounds(4, 1, {3, 0, 4.5f, 5, 4, 5.5f});
    bvh.Children(6, {G::Link(96, 0), G::Empty, G::Empty, G::Empty});
    bvh.Bounds(6, 0, {0, 0, 4.5f, 1, 1, 5.5f});
    bvh.Children(8, {G::Link(98, 0), G::Link(99, 0), G::Empty, G::Empty});
    bvh.Bounds(8, 0, {3, 2, 4.5f, 5, 4, 5.5f});
    bvh.Bounds(8, 1, {3, 0, 4.5f, 4, 4, 5.5f});
    // The guest's u and v weigh triangle vertices (2, 0), (0, 1), (1, 2) and (2, 1).
    bvh.Fan(10, {0, 0, 1, 0, 0, 1, 1, 1, 9, 9}, 0x02 | 0x04 << 8);
    bvh.Fan(11, {3, 0, 9, 9, 3, 2, 5, 2, 4, 4}, 0x09 << 16 | 0x06 << 24);
    bvh.Record(96, 10, 0, false);
    bvh.Record(97, 10, 1, true);
    bvh.Record(98, 11, 2, true);
    bvh.Record(99, 11, 3, true);
  }

  void CheckBvhMirror() {
    for (const u32 format : {1u, 3u, 10u}) {
      CheckBvhMirror(format);
    }
    CheckBvhMirrorTrinity();
    CheckStaticBlasCompaction();
  }

  // Builds a 512-triangle format-10 static BLAS (>16 KiB uncompacted), verifies async
  // compaction shrinks allocated BLAS VRAM while preserving bit-exact ray hits, and
  // verifies a subsequent vertex mutation falls back cleanly to an uncompacted dynamic rebuild.
  void CheckStaticBlasCompaction() {
    using G = GuestBvh;
    const char *name = "BvhMirror Static BLAS Compaction";
    constexpr auto page = BufferCache::CACHING_PAGESIZE;
    constexpr u32 Miss = ~0u;
    EnsureRuntimeContext();

    // Unit-test NVIDIA Blackwell / Ada detection and VODKA v0.9.0 compaction policy.
    Require(name, "blackwell detect",
            GraphicContext::IsNvidiaBlackwellDevice(0x10DEu, 0x2C02u, "NVIDIA GeForce RTX 5080") &&
                GraphicContext::IsNvidiaBlackwellDevice(0x10DEu, 0x2B85u, "NVIDIA GeForce RTX 5090") &&
                !GraphicContext::IsNvidiaBlackwellDevice(0x10DEu, 0x2684u, "NVIDIA GeForce RTX 4090") &&
                !GraphicContext::IsNvidiaBlackwellDevice(0x10DEu, 0x2206u, "NVIDIA GeForce RTX 3080") &&
                !GraphicContext::IsNvidiaBlackwellDevice(0x1002u, 0x2C02u, "AMD Radeon RX 9070 XT"),
            "IsNvidiaBlackwellDevice misclassified device IDs or vendors");
    Require(name, "ada/blackwell detect",
            GraphicContext::IsNvidiaAdaOrBlackwellDevice(0x10DEu, 0x2C02u, "NVIDIA GeForce RTX 5080") &&
                GraphicContext::IsNvidiaAdaOrBlackwellDevice(0x10DEu, 0x2684u, "NVIDIA GeForce RTX 4090") &&
                !GraphicContext::IsNvidiaAdaOrBlackwellDevice(0x10DEu, 0x2206u, "NVIDIA GeForce RTX 3080") &&
                !GraphicContext::IsNvidiaAdaOrBlackwellDevice(0x1002u, 0x2684u, "AMD Radeon"),
            "IsNvidiaAdaOrBlackwellDevice misclassified device IDs");
    Require(name, "compaction policy",
            !RayTracing::ResolveBlasCompactionPolicy(nullptr, false, true) &&
                RayTracing::ResolveBlasCompactionPolicy(nullptr, false, false) &&
                !RayTracing::ResolveBlasCompactionPolicy(nullptr, true, false) &&
                RayTracing::ResolveBlasCompactionPolicy("1", false, true) &&
                RayTracing::ResolveBlasCompactionPolicy("on", true, true) &&
                !RayTracing::ResolveBlasCompactionPolicy("0", false, false),
            "ResolveBlasCompactionPolicy violated Blackwell/Wine/override rules");

    // Cached VMA budget queries should remain coherent across repeated reads and invalidations.
    if (m_runtime_context.CanReportMemoryUsage()) {
      const uint64_t b0 = m_runtime_context.GetTotalMemoryBudget();
      const uint64_t u0 = m_runtime_context.GetDeviceMemoryUsage();
      const uint64_t b1 = m_runtime_context.GetTotalMemoryBudget();
      const uint64_t u1 = m_runtime_context.GetDeviceMemoryUsage();
      m_runtime_context.InvalidateMemoryBudgetCache();
      const uint64_t b2 = m_runtime_context.GetTotalMemoryBudget();
      Require(name, "vma budget cache",
              b0 > 0 && b0 == b1 && u0 == u1 && b2 > 0,
              "cached VMA budget snapshot returned zero or inconsistent values");
    }

    int64_t direct = -1;
    void *mapped = nullptr;
    bool allocated =
        LibKernel::Memory::KernelAllocateDirectMemory(
            0, LibKernel::Memory::KernelGetDirectMemorySize(), 4 * page, page, 0, &direct) == 0;
    if (allocated) {
      allocated =
          LibKernel::Memory::KernelMapDirectMemory(&mapped, 4 * page, 0x3, 0, direct, page) == 0;
    }
    Require(name, "allocation", allocated, "guest allocation failed");
    const auto blas = reinterpret_cast<uint64_t>(mapped);
    const auto tlas = blas + 2 * page;
    auto *words = static_cast<u32 *>(mapped);
    std::fill_n(words, 4 * page / sizeof(u32), 0u);

    // 16x16 grid of 2-triangle fans (256 fans = 512 triangles) under root box (unit 4) ->
    // 4 sub-boxes (units 6, 8, 10, 12) -> 16 row leaf chains (32 records each).
    constexpr u32 FirstFanUnit = 14;
    constexpr u32 FanCount = 256;
    constexpr u32 TotalNodes = FirstFanUnit + FanCount; // 270 units = 17,280 B
    constexpr u32 RecBegin = TotalNodes * 8;            // 2160
    constexpr u32 RecCount = FanCount * 2;              // 512
    constexpr u32 RecEnd = RecBegin + RecCount;         // 2672 -> 21,376 B < 64 KiB
    const G bottom{words, 10u};
    bottom.Header(0x40, RecEnd * 8);
    bottom.Records(TotalNodes, RecBegin, RecEnd);
    bottom.Children(4, {G::Link(6, 5), G::Link(8, 5), G::Link(10, 5), G::Link(12, 5)});
    for (u32 b = 0; b < 4; ++b) {
      const float y0 = static_cast<float>(b * 4);
      const float y1 = static_cast<float>((b + 1) * 4);
      bottom.Bounds(4, b, {0.0f, y0, 4.5f, 16.0f, y1, 5.5f});
      const u32 sub_unit = 6 + b * 2;
      std::array<u32, 4> row_links{};
      for (u32 c = 0; c < 4; ++c) {
        const u32 gy = b * 4 + c;
        const u32 row_rec_begin = RecBegin + gy * 32;
        row_links[c] = G::Link(row_rec_begin, 0);
        bottom.Bounds(sub_unit, c,
                      {0.0f, static_cast<float>(gy), 4.5f, 16.0f, static_cast<float>(gy + 1),
                       5.5f});
        for (u32 gx = 0; gx < 16; ++gx) {
          const u32 fan_idx = gy * 16 + gx;
          const u32 fan_unit = FirstFanUnit + fan_idx;
          const float fx = static_cast<float>(gx);
          const float fy = static_cast<float>(gy);
          bottom.Fan(fan_unit,
                     {fx, fy, fx + 1.0f, fy, fx, fy + 1.0f, fx + 1.0f, fy + 1.0f, 99.0f, 99.0f},
                     0x02 | (0x04 << 8));
          const u32 rec = row_rec_begin + gx * 2;
          bottom.Record(rec, fan_unit, 0, false);
          bottom.Record(rec + 1, fan_unit, 1, gx == 15);
        }
      }
      bottom.Children(sub_unit, row_links);
    }

    const G top{words + (2 * page) / sizeof(u32), 10u};
    top.Header(0x2c, 0x100 + 128);
    top.Instances(0x100, 1);
    constexpr std::array<float, 12> identity{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    top.Instance(0x100, blas, G::Link(4, 5), 0xff01, identity);

    RenderContext context(m_runtime_context);
    auto &scheduler = context.GetCommandScheduler();
    auto &cache = context.GetBufferCache();
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    scheduler.Begin(registers, user_config, shaders);
    context.MapMemory(blas, 4 * page);
    {
      // Verify default Blackwell containment when KYTY_RT_COMPACT is unset, then explicitly
      // enable KYTY_RT_COMPACT=1 for the live GPU compaction shrink + dynamic fallback test.
      struct ScopedCompactEnv {
        std::optional<std::string> prev;
        void Set(const char *value) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
          _putenv_s("KYTY_RT_COMPACT", value != nullptr ? value : "");
#else
          if (value != nullptr && value[0] != '\0') {
            setenv("KYTY_RT_COMPACT", value, 1);
          } else {
            unsetenv("KYTY_RT_COMPACT");
          }
#endif
        }
        ScopedCompactEnv() {
          if (const char *cur = std::getenv("KYTY_RT_COMPACT"); cur != nullptr) {
            prev = cur;
          }
          Set("");
        }
        ~ScopedCompactEnv() {
          Set(prev ? prev->c_str() : "");
        }
      } compact_env;

      if (m_runtime_context.IsNvidiaBlackwell()) {
        RayTracing default_mirror(context);
        Require(name, "blackwell default off",
                !RayTracingTestAccess::CompactionEnabled(default_mirror),
                "expected static BLAS compaction to default off on NVIDIA Blackwell");
      }
      compact_env.Set("1");

      RayTracing mirror(context);
      Require(name, "explicit compact override",
              RayTracingTestAccess::CompactionEnabled(mirror),
              "KYTY_RT_COMPACT=1 failed to enable static BLAS compaction");
      constexpr auto usage = vk::BufferUsageFlagBits::eShaderDeviceAddress;
      Libs::Graphics::Buffer origins(m_runtime_context, scheduler, MemoryUsage::Upload, 0, usage,
                                     16 * 8);
      Libs::Graphics::Buffer output(m_runtime_context, scheduler, MemoryUsage::Download, 0, usage,
                                    4 * (2 + 6 * 8));
      const vk::PushConstantRange range{vk::ShaderStageFlagBits::eCompute, 0, 32};
      vk::PipelineLayoutCreateInfo layout_info{};
      layout_info.pushConstantRangeCount = 1;
      layout_info.pPushConstantRanges = &range;
      vk::PipelineLayout layout = nullptr;
      RequireVk(name, "pipeline", m_device.createPipelineLayout(&layout_info, nullptr, &layout),
                "vkCreatePipelineLayout");
      const auto pipeline = CreateComputePipeline(m_device, GPU_TEST_RAY_QUERY_SPV, layout,
                                                  "create ray-query compaction test pipeline");

      struct Hit {
        std::array<float, 2> origin;
        u32 record = Miss;
        u32 index = 0;
        float t = 0, u = 0, v = 0;
      };
      const auto trace = [&](std::span<const Hit> hits) {
        auto *origin = reinterpret_cast<float *>(origins.Mapped().data());
        for (size_t i = 0; i < hits.size(); ++i) {
          origin[i * 4] = hits[i].origin[0];
          origin[i * 4 + 1] = hits[i].origin[1];
          origin[i * 4 + 2] = 0.0f;
        }
        origins.Flush(0, origins.Size());
        context.PrepareBda();
        const auto read = mirror.Prepare(tlas);
        const struct {
          vk::DeviceAddress context, origins, output;
          u32 count, unused;
        } push{read, origins.BufferDeviceAddress(), output.BufferDeviceAddress(),
               static_cast<u32>(hits.size()), 0};
        const auto command = scheduler.Current().Handle();
        command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        command.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        command.dispatch(1, 1, 1);
        const vk::MemoryBarrier barrier{.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                                        .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0, nullptr, 0,
                                nullptr);
        scheduler.Finish();
        cache.ProcessFaultBuffer();
        scheduler.Finish();
        output.Invalidate(0, output.Size());
        std::vector<u32> result(2 + 6 * hits.size());
        std::memcpy(result.data(), output.Mapped().data(), result.size() * sizeof(u32));
        return result;
      };
      const auto expect = [&](const char *step, const std::vector<u32> &result,
                              std::span<const Hit> hits) {
        Require(name, step, result[0] == 1 && result[1] == 1, "the mirror is not valid");
        const auto close_to = [](u32 value, float wanted) {
          return std::abs(std::bit_cast<float>(value) - wanted) < 1e-4f;
        };
        for (size_t i = 0; i < hits.size(); ++i) {
          const u32 *hit = result.data() + 2 + 6 * i;
          const auto &wanted = hits[i];
          const bool ok = wanted.record == Miss
                              ? hit[0] == 0
                              : hit[0] == 1 && hit[4] == wanted.index && hit[5] == wanted.record &&
                                    close_to(hit[1], wanted.t) && close_to(hit[2], wanted.u) &&
                                    close_to(hit[3], wanted.v);
          if (!ok) {
            std::printf("[gpu]     %s ray %zu: hit %u t %f u %f v %f index %u record %u\n", step,
                        i, hit[0], std::bit_cast<float>(hit[1]), std::bit_cast<float>(hit[2]),
                        std::bit_cast<float>(hit[3]), hit[4], hit[5]);
          }
          Require(name, step, ok, "a ray hit the wrong triangle, instance or barycentrics");
        }
      };

      std::array<Hit, 4> hits{{
          {{0.2f, 0.3f}, RecBegin, 0, 5.0f, 0.3f, 0.5f},                // Fan (0,0) tri 0
          {{0.9f, 0.6f}, RecBegin + 1, 0, 5.0f, 0.4f, 0.5f},            // Fan (0,0) tri 1
          {{15.2f, 15.3f}, RecBegin + 255 * 2, 0, 5.0f, 0.3f, 0.5f},    // Fan (15,15) tri 0
          {{17.5f, 17.5f}},                                             // Outside grid -> miss
      }};

      // Step 1: Settle until the initial uncompacted static BLAS build completes.
      std::vector<u32> res;
      for (u32 call = 0; call < 12; ++call) {
        res = trace(hits);
        if (res[0] == 1) {
          break;
        }
      }
      expect("initial static build", res, hits);
      const uint64_t uncompacted_bytes = RayTracingTestAccess::AllocatedBlasBytes(mirror);
      Require(name, "initial uncompacted",
              RayTracingTestAccess::CompactedPairs(mirror) == 0 && uncompacted_bytes >= 16384ull,
              "expected an uncompacted static BLAS >= 16 KiB after initial build");

      // Step 2: Next trace collects the completed compaction query and compacts the BLAS.
      const auto compacted_res = trace(hits);
      expect("compacted trace", compacted_res, hits);
      const size_t compacted_pairs = RayTracingTestAccess::CompactedPairs(mirror);
      const uint64_t compacted_bytes = RayTracingTestAccess::AllocatedBlasBytes(mirror);
      Require(name, "compaction shrink",
              compacted_pairs >= 1 && compacted_bytes < uncompacted_bytes,
              "static BLAS did not compact or did not reduce allocated VRAM");
      expect("compacted reuse", trace(hits), hits);
      Require(name, "compacted stable", RayTracingTestAccess::CompactedPairs(mirror) == compacted_pairs,
              "compacted static BLAS unexpectedly uncompacted on clean reuse");

      // Step 3: Mutate fan (0,0) vertices from z=5 to z=7 -> must fall back from compacted
      // static BLAS to full uncompacted dynamic rebuild (never eUpdate a compacted BLAS).
      cache.InvalidateMemory(blas, 2 * page);
      for (u32 v = 0; v < 4; ++v) {
        bottom.Node(FirstFanUnit)[v * 3 + 2] = std::bit_cast<u32>(7.0f);
      }
      hits[0].t = 7.0f;
      hits[1].t = 7.0f;
      res = trace(hits);
      Require(name, "dynamic detect", res[0] == 0,
              "compacted BLAS stayed valid over a geometry mutation");
      for (u32 call = 0; call < 8 && res[0] == 0; ++call) {
        res = trace(hits);
      }
      expect("compacted->dynamic rebuild", res, hits);
      Require(name, "uncompacted after dynamic",
              RayTracingTestAccess::CompactedPairs(mirror) == 0,
              "dynamic BLAS remained marked compacted after geometry mutation");
      expect("dynamic reuse", trace(hits), hits);

      scheduler.Finish();
      m_device.destroyPipeline(pipeline, nullptr);
      m_device.destroyPipelineLayout(layout, nullptr);
    }
    context.UnmapMemory(blas, 4 * page);
    scheduler.Finish();
    bool released = LibKernel::Memory::KernelMunmap(blas, 4 * page) == 0;
    if (released) {
      released = LibKernel::Memory::KernelReleaseDirectMemory(direct, 4 * page) == 0;
    }
    Require(name, "release", released, "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }

  // Writes a Format 10 Trinity BVH8 at `words` with a 256-byte header followed by 64-byte nodes.
  struct TrinityBvh {
    static constexpr u32 NodeOffset = 0x100;
    static constexpr u32 Empty = 7u;
    u32 *words;

    static u32 Link(u32 unit, u32 kind) { return (unit << 3) | kind; }
    u32 *Node(u32 unit) const { return words + (NodeOffset / 4) + unit * 16; }

    static void SetBits(u32 *dst, u32 offset, u32 count, u32 value) {
      for (u32 bit = 0; bit < count; ++bit) {
        dst[(offset + bit) / 32] |= ((value >> bit) & 1u) << ((offset + bit) % 32);
      }
    }

    void Header(u32 properties, u32 nodes, u32 root) const {
      words[0] = 0x5f525350u; // "PSR_BVHL"
      words[1] = 0x4c485642u;
      words[0x10 / 4] = NodeOffset + nodes * 64;
      words[0x18 / 4] = properties;
      words[0x20 / 4] = NodeOffset;
      words[0x58 / 4] = nodes;
      words[0xc4 / 4] = root;
      words[0xfc / 4] = 10u;
    }

    // Writes one 4-child compressed box block (64B) at `unit` with shared exponent 132 (range
    // [-32, 32], step 1/2048). `bounds[c]` is {minx, miny, minz, maxx, maxy, maxz}.
    void CompressedBlock(u32 unit, u32 internal_base, std::array<u32, 4> kinds,
                         std::array<std::array<float, 6>, 4> bounds) const {
      u32 *dst = Node(unit);
      std::fill_n(dst, 16, 0u);
      SetBits(dst, 0, 29, internal_base);
      for (u32 c = 0; c < 4; ++c) {
        SetBits(dst, 29 + c * 3, 3, kinds[c]);
        if (kinds[c] == Empty) {
          SetBits(dst, 41 + c * 4, c == 3 ? 3 : 4, 3u);
        }
      }
      SetBits(dst, 56, 8, 132u);
      SetBits(dst, 64, 8, 132u);
      SetBits(dst, 72, 8, 132u);
      const auto quant = [](float v) -> u32 {
        const u32 neg = v < 0.0f ? 0x20000u : 0u;
        const u32 mag = static_cast<u32>(std::abs(v) * 2048.0f + 0.5f);
        return neg | std::min(mag, 0x1ffffu);
      };
      for (u32 c = 0; c < 4; ++c) {
        if (kinds[c] == Empty) continue;
        for (u32 axis = 0; axis < 6; ++axis) {
          SetBits(dst, 80 + c * 108 + axis * 18, 18, quant(bounds[c][axis]));
        }
      }
    }

    // Writes an FP32 4-child box (128B, units `unit` and `unit + 1`).
    void Fp32Box4(u32 unit, std::array<u32, 4> links,
                  std::array<std::array<float, 6>, 4> bounds) const {
      u32 *dst = Node(unit);
      std::fill_n(dst, 32, 0u);
      for (u32 c = 0; c < 4; ++c) {
        dst[c] = links[c];
        for (u32 axis = 0; axis < 6; ++axis) {
          dst[4 + c * 6 + axis] = std::bit_cast<u32>(bounds[c][axis]);
        }
      }
    }

    // Writes a triangle node (64B) at `unit` with up to 4 vertices (slot 0: v0,v1,v2; slot 1:
    // v1,v3,v2), `shape` (w[14], chaining delta in bits 24..31 masked by 0xf9) and `flags` (w[15]).
    void Triangles(u32 unit, std::array<float, 12> verts, u32 shape, u32 flags) const {
      u32 *dst = Node(unit);
      std::fill_n(dst, 16, 0u);
      for (u32 i = 0; i < 12; ++i) {
        dst[i] = std::bit_cast<u32>(verts[i]);
      }
      dst[14] = shape;
      dst[15] = flags;
    }

    // Writes a 128-byte Trinity TLAS instance node (kind = 6) at `unit` (occupies `unit..unit+1`).
    // `w2o` is world-to-object 3x4 row-major; `o2w` is object-to-world 3x4 row-major.
    u32 *Instance(u32 unit, uint64_t blas_node_base, u32 blas_root, u32 inst_flags, u32 mask,
                  std::array<float, 12> w2o, std::array<float, 12> o2w, u32 user_id = 0) const {
      u32 *dst = Node(unit);
      std::fill_n(dst, 32, 0u);
      for (u32 i = 0; i < 12; ++i) {
        dst[i] = std::bit_cast<u32>(w2o[i]);
        dst[16 + i] = std::bit_cast<u32>(o2w[i]);
      }
      const uint64_t encoded = (blas_node_base >> 3) | (uint64_t{inst_flags & 0x3ffu} << 54);
      dst[12] = static_cast<u32>(encoded);
      dst[13] = static_cast<u32>(encoded >> 32);
      dst[14] = blas_root;
      dst[15] = (mask << 24) | (user_id & 0xffffffu);
      dst[28] = user_id;
      return dst;
    }
  };

  // Writes a Trinity BVH8 BLAS with compressed 8-box root (units 0..1), compressed 4-box A (unit 2:
  // unit 5 slot-0 opaque + slot-1 non-opaque chained to unit 6 opaque), and FP32 4-box B (units
  // 3..4: unit 7 back-facing opaque + unit 8 front-facing non-opaque).
  static void WriteTrinityTestBlas(const TrinityBvh &bvh) {
    using T = TrinityBvh;
    constexpr std::array<float, 6> empty_b{0, 0, 0, 0, 0, 0};
    bvh.Header(0x020c0040u, 10u, T::Link(0, 3));
    bvh.CompressedBlock(0, 2, {4u, 5u, T::Empty, T::Empty},
                        {{{0, 0, 4.5f, 3, 1, 5.5f}, {3, 0, 4.5f, 5, 4, 5.5f}, empty_b, empty_b}});
    bvh.CompressedBlock(1, 0, {T::Empty, T::Empty, T::Empty, T::Empty},
                        {{empty_b, empty_b, empty_b, empty_b}});
    bvh.CompressedBlock(2, 5, {1u, T::Empty, T::Empty, T::Empty},
                        {{{0, 0, 4.5f, 3, 1, 5.5f}, empty_b, empty_b, empty_b}});
    bvh.Fp32Box4(3, {T::Link(7, 1), T::Link(8, 0), ~0u, ~0u},
                 {{{3, 0, 4.5f, 5, 2, 5.5f}, {3, 2, 4.5f, 5, 4, 5.5f}, empty_b, empty_b}});
    // Unit 5: slot 0 opaque (0,0,5)-(0,1,5)-(1,0,5), slot 1 non-opaque (0,1,5)-(1,1,5)-(1,0,5),
    // chained to unit 6 kind 0 via delta = 0x08 ((5<<3) + 8 = 6<<3 | 0).
    bvh.Triangles(5, {0, 0, 5, 0, 1, 5, 1, 0, 5, 1, 1, 5}, 0x08000000u, 0x00000989u);
    // Unit 6: chained opaque triangle (2,0,5)-(2,1,5)-(3,0,5).
    bvh.Triangles(6, {2, 0, 5, 2, 1, 5, 3, 0, 5, 0, 0, 0}, 0u, 0x00000089u);
    // Unit 7: kind-1 node with valid back-facing opaque slot 0 (3,0,5)-(5,0,5)-(3,2,5) and an
    // inactive/degenerate slot 1 (v3 == v2, tf = 0x80 with u == v, shape = 0x02000000).
    bvh.Triangles(7, {3, 0, 5, 5, 0, 5, 3, 2, 5, 3, 2, 5}, 0x02000000u, 0x00008089u);
    // Unit 8: front-facing non-opaque triangle (3,2,5)-(3,4,5)-(5,2,5).
    bvh.Triangles(8, {3, 2, 5, 3, 4, 5, 5, 2, 5, 0, 0, 0}, 0u, 0x00000009u);
  }

  void CheckBvhMirrorTrinity() {
    using T = TrinityBvh;
    const char *name = "BvhMirror Trinity BVH8";
    constexpr auto page = BufferCache::CACHING_PAGESIZE;
    constexpr u32 Miss = ~0u;
    EnsureRuntimeContext();
    int64_t direct = -1;
    void *mapped = nullptr;
    bool allocated =
        LibKernel::Memory::KernelAllocateDirectMemory(
            0, LibKernel::Memory::KernelGetDirectMemorySize(), 2 * page, page, 0, &direct) == 0;
    if (allocated) {
      allocated =
          LibKernel::Memory::KernelMapDirectMemory(&mapped, 2 * page, 0x3, 0, direct, page) == 0;
    }
    Require(name, "allocation", allocated, "guest allocation failed");
    const auto blas = reinterpret_cast<uint64_t>(mapped);
    const auto blas_base = blas + T::NodeOffset;
    const auto tlas = blas + page;
    auto *words = static_cast<u32 *>(mapped);
    std::fill_n(words, 2 * page / sizeof(u32), 0u);
    const T bottom{words};
    WriteTrinityTestBlas(bottom);
    const T top{words + page / sizeof(u32)};
    constexpr std::array<float, 6> empty_b{0, 0, 0, 0, 0, 0};
    constexpr std::array<float, 12> id{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    constexpr std::array<float, 12> o2w_b{2, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 1};
    constexpr std::array<float, 12> w2o_b{0.5f, 0, 0, -5, 0, 1, 0, 0, 0, 0, 1, -1};
    top.Header(0x020c0024u, 10u, T::Link(0, 3));
    top.CompressedBlock(0, 2, {6u, 6u, 6u, 6u},
                        {{{0, 0, 4.5f, 3, 1, 5.5f},
                          {16, 0, 5.5f, 20, 4, 6.5f},
                          {0, 0, 4.5f, 5, 4, 5.5f},
                          {0, 0, 4.5f, 1, 1, 5.5f}}});
    top.CompressedBlock(1, 0, {T::Empty, T::Empty, T::Empty, T::Empty},
                        {{empty_b, empty_b, empty_b, empty_b}});
    top.Instance(2, blas_base, T::Link(2, 4), 0u, 0xffu, id, id, 0x10);
    top.Instance(4, blas_base, T::Link(3, 5), 4u, 0xffu, w2o_b, o2w_b, 0x11);
    top.Instance(6, blas_base, T::Link(0, 3), 0u, 0x00u, id, id, 0x12);
    top.Instance(8, blas_base, T::Empty, 0u, 0xffu, id, id, 0x13);

    RenderContext context(m_runtime_context);
    auto &scheduler = context.GetCommandScheduler();
    auto &cache = context.GetBufferCache();
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    scheduler.Begin(registers, user_config, shaders);
    context.MapMemory(blas, 2 * page);
    {
      RayTracing mirror(context);
      constexpr auto usage = vk::BufferUsageFlagBits::eShaderDeviceAddress;
      Libs::Graphics::Buffer origins(m_runtime_context, scheduler, MemoryUsage::Upload, 0, usage,
                                     16 * 8);
      Libs::Graphics::Buffer output(m_runtime_context, scheduler, MemoryUsage::Download, 0, usage,
                                    4 * (2 + 6 * 8));
      const vk::PushConstantRange range{vk::ShaderStageFlagBits::eCompute, 0, 32};
      vk::PipelineLayoutCreateInfo layout_info{};
      layout_info.pushConstantRangeCount = 1;
      layout_info.pPushConstantRanges = &range;
      vk::PipelineLayout layout = nullptr;
      RequireVk(name, "pipeline", m_device.createPipelineLayout(&layout_info, nullptr, &layout),
                "vkCreatePipelineLayout");
      const auto pipeline = CreateComputePipeline(m_device, GPU_TEST_RAY_QUERY_SPV, layout,
                                                  "create ray-query test pipeline");

      struct Hit {
        std::array<float, 2> origin;
        u32 slot = Miss;
        float t = 0, u = 0, v = 0;
      };
      vk::DeviceAddress last_ctx = 0;
      const auto trace = [&](std::span<const Hit> hits, vk::DeviceAddress read = 0) {
        auto *origin = reinterpret_cast<float *>(origins.Mapped().data());
        for (size_t i = 0; i < hits.size(); ++i) {
          origin[i * 4] = hits[i].origin[0];
          origin[i * 4 + 1] = hits[i].origin[1];
          origin[i * 4 + 2] = 0;
        }
        origins.Flush(0, origins.Size());
        if (read == 0) {
          context.PrepareBda();
          read = mirror.Prepare(tlas);
          last_ctx = read;
        }
        const struct {
          vk::DeviceAddress context, origins, output;
          u32 count, unused;
        } push{read, origins.BufferDeviceAddress(), output.BufferDeviceAddress(),
               static_cast<u32>(hits.size()), 0};
        const auto command = scheduler.Current().Handle();
        command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        command.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        command.dispatch(1, 1, 1);
        const vk::MemoryBarrier barrier{.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                                        .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0, nullptr, 0,
                                nullptr);
        scheduler.Finish();
        cache.ProcessFaultBuffer();
        scheduler.Finish();
        output.Invalidate(0, output.Size());
        std::vector<u32> result(2 + 6 * hits.size());
        std::memcpy(result.data(), output.Mapped().data(), result.size() * sizeof(u32));
        return result;
      };
      const auto expect = [&](const char *step, const std::vector<u32> &result,
                              std::span<const Hit> hits) {
        Require(name, step, result[0] == 1 && result[1] == 4, "the Trinity mirror is not valid");
        const auto close_to = [](u32 value, float wanted) {
          return std::abs(std::bit_cast<float>(value) - wanted) < 1e-4f;
        };
        for (size_t i = 0; i < hits.size(); ++i) {
          const u32 *hit = result.data() + 2 + 6 * i;
          const auto &wanted = hits[i];
          const bool ok = wanted.slot == Miss
                              ? hit[0] == 0
                              : hit[0] == 1 && hit[4] == wanted.slot &&
                                    close_to(hit[1], wanted.t) && close_to(hit[2], wanted.u) &&
                                    close_to(hit[3], wanted.v);
          if (!ok) {
            std::printf("[gpu]     %s ray %zu: hit %u t %f u %f v %f slot %u prim %u\n", step, i,
                        hit[0], std::bit_cast<float>(hit[1]), std::bit_cast<float>(hit[2]),
                        std::bit_cast<float>(hit[3]), hit[4], hit[5]);
          }
          Require(name, step, ok, "a ray hit the wrong Trinity triangle, instance or barycentrics");
        }
      };
      const auto settle = [&](const char *step, std::span<const Hit> hits) {
        auto result = trace(hits);
        Require(name, step, result[0] == 0, "the Trinity mirror stayed valid over a changed BVH");
        for (u32 call = 0; call < 8 && result[0] == 0; ++call) {
          result = trace(hits);
        }
        expect(step, result, hits);
        expect(step, trace(hits), hits);
      };

      const std::array<Hit, 6> built{{
          {{0.2f, 0.3f}, 0, 5.0f, 0.3f, 0.2f},   // Unit 5 slot 0 (opaque)
          {{0.9f, 0.6f}, 0, 5.0f, 0.5f, 0.4f},   // Unit 5 slot 1 (non-opaque)
          {{2.2f, 0.3f}, 0, 5.0f, 0.3f, 0.2f},   // Unit 6 (chained opaque)
          {{16.8f, 0.6f}, 1, 6.0f, 0.2f, 0.3f},  // Unit 7 (scaled + cull-disable)
          {{17.2f, 2.4f}, 1, 6.0f, 0.2f, 0.3f},  // Unit 8 (non-opaque)
          {{3.4f, 0.6f}},                        // Covered only by mask=0 instance 2
      }};
      settle("build", built);

      // Verify Context.records (tlas_node_base), Context.inst_meta, and InstMeta entries.
      const auto rec_words = trace({}, last_ctx + 24);
      const uint64_t ctx_records = rec_words[0] | (uint64_t{rec_words[1]} << 32);
      Require(name, "inst_meta", ctx_records == tlas + T::NodeOffset,
              "Context.records did not match TLAS node base");
      const auto meta_words = trace({}, last_ctx + 32);
      const uint64_t inst_meta = meta_words[0] | (uint64_t{meta_words[1]} << 32);
      Require(name, "inst_meta", inst_meta != 0, "Context.inst_meta was null");
      const auto m0_lo = trace({}, inst_meta);
      const auto m0_hi = trace({}, inst_meta + 8);
      const auto m1_hi = trace({}, inst_meta + 24);
      Require(name, "inst_meta",
              (m0_lo[0] != 0 || m0_lo[1] != 0) && m0_hi[1] == 2u && m1_hi[1] == 4u,
              "InstMeta entries did not record tri_nodes and inst_unit");

      // Relink: swap box A (unit 2) and box B (unit 3) children.
      cache.InvalidateMemory(blas, page);
      bottom.CompressedBlock(2, 7, {1u, 0u, T::Empty, T::Empty},
                             {{{3, 0, 4.5f, 5, 2, 5.5f}, {3, 2, 4.5f, 5, 4, 5.5f}, empty_b, empty_b}});
      bottom.Fp32Box4(3, {T::Link(5, 1), ~0u, ~0u, ~0u},
                      {{{0, 0, 4.5f, 3, 1, 5.5f}, empty_b, empty_b, empty_b}});
      std::array<Hit, 6> relinked{{
          {{3.4f, 0.6f}, 0, 5.0f, 0.2f, 0.3f},
          {{3.6f, 2.4f}, 0, 5.0f, 0.2f, 0.3f},
          {{10.4f, 0.3f}, 1, 6.0f, 0.3f, 0.2f},
          {{11.8f, 0.6f}, 1, 6.0f, 0.5f, 0.4f},
          {{14.4f, 0.3f}, 1, 6.0f, 0.3f, 0.2f},
          {{0.2f, 0.3f}},
      }};
      settle("relink", relinked);

      // Refit: raise Unit 5 vertex z from 5 to 7 and bump compressed box unit 2's shared X
      // exponent (w1 bits 24..31), which is pure AABB geometry and must not force a re-walk.
      cache.InvalidateMemory(blas, page);
      bottom.Node(2)[1] = (bottom.Node(2)[1] & 0x00ffffffu) | (133u << 24);
      for (u32 v = 0; v < 4; ++v) {
        bottom.Node(5)[v * 3 + 2] = std::bit_cast<u32>(7.0f);
      }
      relinked[2].t = 8.0f;
      relinked[3].t = 8.0f;
      settle("refit", relinked);

      // Consecutive clean traces reuse the prepared Trinity TLAS, and a subsequent dynamic refit
      // (plus another X-exponent update) invalidates via OnMemoryWrite and updates in one call.
      expect("reuse", trace(relinked), relinked);
      expect("reuse", trace(relinked), relinked);
      cache.InvalidateMemory(blas, page);
      bottom.Node(2)[1] = (bottom.Node(2)[1] & 0x00ffffffu) | (134u << 24);
      for (u32 v = 0; v < 4; ++v) {
        bottom.Node(5)[v * 3 + 2] = std::bit_cast<u32>(8.0f);
      }
      relinked[2].t = 9.0f;
      relinked[3].t = 9.0f;
      expect("dynamic refit", trace(relinked), relinked);

      // Inline reshape: overwrite unit 5 with invalid triangle flags while repointing unit 3 to a
      // fresh triangle at unit 9 (simulating an in-place guest BVH8 rebuild). The first trace
      // detects ps_malformed and promotes the pair to reshaped; the next trace rebuilds inline in
      // one call, and a subsequent topology + opaque/non-opaque triangle-count change within
      // headroom succeeds on the very first call with zero fallback frames.
      cache.InvalidateMemory(blas, page);
      bottom.Node(5)[15] = 0x00000040u;
      bottom.Fp32Box4(3, {T::Link(9, 0), ~0u, ~0u, ~0u},
                      {{{0, 0, 5.5f, 1, 1, 6.5f}, empty_b, empty_b, empty_b}});
      bottom.Triangles(9, {0, 0, 6, 0, 1, 6, 1, 0, 6, 0, 0, 0}, 0u, 0x00000089u);
      const std::array<Hit, 5> reshaped1{{
          relinked[0],
          relinked[1],
          {{10.4f, 0.3f}, 1, 7.0f, 0.3f, 0.2f},
          {{11.8f, 0.6f}},
          {{14.4f, 0.3f}},
      }};
      const auto malf_res = trace(reshaped1);
      Require(name, "inline reshape", malf_res[0] == 0,
              "the Trinity mirror stayed valid over a malformed in-place rebuild");
      expect("inline reshape", trace(reshaped1), reshaped1);
      expect("inline reshape reuse", trace(reshaped1), reshaped1);

      cache.InvalidateMemory(blas, page);
      bottom.Fp32Box4(3, {T::Link(9, 1), ~0u, ~0u, ~0u},
                      {{{0, 0, 4.5f, 3, 1, 7.5f}, empty_b, empty_b, empty_b}});
      bottom.Triangles(9, {0, 0, 7, 0, 1, 7, 1, 0, 7, 1, 1, 7}, 0x08000000u, 0x00000989u);
      bottom.Triangles(10, {2, 0, 5, 2, 1, 5, 3, 0, 5, 0, 0, 0}, 0u, 0x00000089u);
      const std::array<Hit, 5> reshaped2{{
          relinked[0],
          relinked[1],
          {{10.4f, 0.3f}, 1, 8.0f, 0.3f, 0.2f},
          {{11.8f, 0.6f}, 1, 8.0f, 0.5f, 0.4f},
          {{14.4f, 0.3f}, 1, 6.0f, 0.3f, 0.2f},
      }};
      expect("inline reshape 0-fallback", trace(reshaped2), reshaped2);
      expect("inline reshape 0-fallback reuse", trace(reshaped2), reshaped2);
      expect("inline reshape 0-fallback clean", trace(reshaped2), reshaped2);

      // Eviction: verify live Trinity pairs survive, dropped pair is evicted, and idle mirror clears.
      const auto counts = [&](std::array<size_t, 4> wanted) {
        return RayTracingTestAccess::Counts(mirror) == wanted;
      };
      RayTracingTestAccess::Evict(mirror);
      Require(name, "eviction", counts({1, 2, 0, 0}), "eviction dropped a used Trinity mirror");
      cache.InvalidateMemory(tlas, page);
      top.Instance(4, blas_base, T::Empty, 4u, 0xffu, w2o_b, o2w_b, 0x11);
      const std::array<Hit, 2> only_a{relinked[0], {{10.4f, 0.3f}}};
      trace(only_a);
      RayTracingTestAccess::Evict(mirror);
      Require(name, "eviction", counts({1, 1, 0, 0}), "eviction kept an unused Trinity pair");
      expect("eviction", trace(only_a), only_a);
      RayTracingTestAccess::Evict(mirror);
      RayTracingTestAccess::Evict(mirror);
      Require(name, "eviction", counts({0, 0, 0, 0}), "eviction kept an unused Trinity mirror");

      scheduler.Finish();
      m_device.destroyPipeline(pipeline, nullptr);
      m_device.destroyPipelineLayout(layout, nullptr);
    }
    context.UnmapMemory(blas, 2 * page);
    scheduler.Finish();
    bool released = LibKernel::Memory::KernelMunmap(blas, 2 * page) == 0;
    if (released) {
      released = LibKernel::Memory::KernelReleaseDirectMemory(direct, 2 * page) == 0;
    }
    Require(name, "release", released, "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }

  // The fan BLAS and a TLAS naming A, B scaled and moved, the whole BLAS with an empty mask, and
  // an empty root, in a header format. Rays along +z must hit the mirror as the guest's own walk
  // would, after a relink and after a refit too.
  void CheckBvhMirror(u32 format) {
    using G = GuestBvh;
    const auto label = "BvhMirror format " + std::to_string(format);
    const char *name = label.c_str();
    constexpr auto page = BufferCache::CACHING_PAGESIZE;
    constexpr u32 Miss = ~0u;
    EnsureRuntimeContext();
    int64_t direct = -1;
    void *mapped = nullptr;
    bool allocated =
        LibKernel::Memory::KernelAllocateDirectMemory(
            0, LibKernel::Memory::KernelGetDirectMemorySize(), 2 * page, page, 0, &direct) == 0;
    if (allocated) {
      allocated =
          LibKernel::Memory::KernelMapDirectMemory(&mapped, 2 * page, 0x3, 0, direct, page) == 0;
    }
    Require(name, "allocation", allocated, "guest allocation failed");
    const auto blas = reinterpret_cast<uint64_t>(mapped);
    const auto tlas = blas + page;
    auto *words = static_cast<u32 *>(mapped);
    std::fill_n(words, 2 * page / sizeof(u32), 0u);
    const G bottom{words, format};
    WriteFanBlas(bottom);
    const G top{words + page / sizeof(u32), format};
    top.Header(0x2c, 0x100 + 4 * 128);
    top.Instances(0x100, 4);
    constexpr std::array<float, 12> identity{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    top.Instance(0x100, blas, G::Link(6, 5), 0xff01, identity);
    top.Instance(0x180, blas, G::Link(8, 5), 0xff02, {2, 0, 0, 0, 1, 0, 0, 0, 1, 10, 0, 1});
    top.Instance(0x200, blas, G::Link(4, 5), 0x0001, identity);
    top.Instance(0x280, blas, G::Empty, 0xff01, identity);

    RenderContext context(m_runtime_context);
    auto &scheduler = context.GetCommandScheduler();
    auto &cache = context.GetBufferCache();
    HW::Context registers{};
    HW::UserConfig user_config{};
    HW::Shader shaders{};
    scheduler.Begin(registers, user_config, shaders);
    context.MapMemory(blas, 2 * page);
    {
      RayTracing mirror(context);
      constexpr auto usage = vk::BufferUsageFlagBits::eShaderDeviceAddress;
      Libs::Graphics::Buffer origins(m_runtime_context, scheduler, MemoryUsage::Upload, 0, usage,
                                     16 * 8);
      Libs::Graphics::Buffer output(m_runtime_context, scheduler, MemoryUsage::Download, 0, usage,
                                    4 * (2 + 6 * 8));
      const vk::PushConstantRange range{vk::ShaderStageFlagBits::eCompute, 0, 32};
      vk::PipelineLayoutCreateInfo layout_info{};
      layout_info.pushConstantRangeCount = 1;
      layout_info.pPushConstantRanges = &range;
      vk::PipelineLayout layout = nullptr;
      RequireVk(name, "pipeline", m_device.createPipelineLayout(&layout_info, nullptr, &layout),
                "vkCreatePipelineLayout");
      const auto pipeline = CreateComputePipeline(m_device, GPU_TEST_RAY_QUERY_SPV, layout,
                                                  "create ray-query test pipeline");

      struct Hit {
        std::array<float, 2> origin;
        u32 record = Miss;
        u32 index = 0;
        float t = 0, u = 0, v = 0;
      };
      // Mirrors the TLAS, or reads two words at `read`, and traces each origin; returns {valid,
      // instances, hit words...}.
      const auto trace = [&](std::span<const Hit> hits, vk::DeviceAddress read = 0) {
        auto *origin = reinterpret_cast<float *>(origins.Mapped().data());
        for (size_t i = 0; i < hits.size(); ++i) {
          origin[i * 4] = hits[i].origin[0];
          origin[i * 4 + 1] = hits[i].origin[1];
          origin[i * 4 + 2] = 0;
        }
        origins.Flush(0, origins.Size());
        if (read == 0) {
          context.PrepareBda();
          read = mirror.Prepare(tlas);
        }
        const struct {
          vk::DeviceAddress context, origins, output;
          u32 count, unused;
        } push{read, origins.BufferDeviceAddress(), output.BufferDeviceAddress(),
               static_cast<u32>(hits.size()), 0};
        const auto command = scheduler.Current().Handle();
        command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        command.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
        command.dispatch(1, 1, 1);
        const vk::MemoryBarrier barrier{.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                                        .dstAccessMask = vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eHost, {}, 1, &barrier, 0, nullptr, 0,
                                nullptr);
        scheduler.Finish();
        // Creates buffers for the pages the job faulted on.
        cache.ProcessFaultBuffer();
        scheduler.Finish();
        output.Invalidate(0, output.Size());
        std::vector<u32> result(2 + 6 * hits.size());
        std::memcpy(result.data(), output.Mapped().data(), result.size() * sizeof(u32));
        return result;
      };
      const auto expect = [&](const char *step, const std::vector<u32> &result,
                              std::span<const Hit> hits) {
        Require(name, step, result[0] == 1 && result[1] == 4, "the mirror is not valid");
        const auto close_to = [](u32 value, float wanted) {
          return std::abs(std::bit_cast<float>(value) - wanted) < 1e-4f;
        };
        for (size_t i = 0; i < hits.size(); ++i) {
          const u32 *hit = result.data() + 2 + 6 * i;
          const auto &wanted = hits[i];
          const bool ok = wanted.record == Miss
                              ? hit[0] == 0
                              : hit[0] == 1 && hit[4] == wanted.index && hit[5] == wanted.record &&
                                    close_to(hit[1], wanted.t) && close_to(hit[2], wanted.u) &&
                                    close_to(hit[3], wanted.v);
          if (!ok) {
            std::printf("[gpu]     %s ray %zu: hit %u t %f u %f v %f index %u "
                        "record %u\n",
                        step, i, hit[0], std::bit_cast<float>(hit[1]), std::bit_cast<float>(hit[2]),
                        std::bit_cast<float>(hit[3]), hit[4], hit[5]);
          }
          Require(name, step, ok, "a ray hit the wrong triangle, instance or barycentrics");
        }
      };
      // The call after a guest change finds it, writing no triangles: the word at `kept`, if any,
      // keeps the fan's z = 5. A few calls later the mirror holds the change.
      const auto settle = [&](const char *step, std::span<const Hit> hits,
                              vk::DeviceAddress kept = 0) {
        auto result = trace(hits);
        Require(name, step, result[0] == 0, "the mirror stayed valid over a changed guest BVH");
        if (kept != 0) {
          Require(name, step, trace({}, kept)[0] == std::bit_cast<u32>(5.0f),
                  "a call that built nothing wrote triangles");
        }
        for (u32 call = 0; call < 8 && result[0] == 0; ++call) {
          result = trace(hits);
        }
        expect(step, result, hits);
        expect(step, trace(hits), hits);
      };

      const std::array<Hit, 5> built{{
          {{0.2f, 0.3f}, 96, 0, 5.0f, 0.3f, 0.5f},
          {{0.9f, 0.6f}, 97, 0, 5.0f, 0.4f, 0.5f},
          {{19.0f, 2.5f}, 98, 1, 6.0f, 0.625f, 0.25f},
          {{16.4f, 1.0f}, 99, 1, 6.0f, 0.7f, 0.2f},
          {{4.5f, 2.5f}}, // Only the instance with an empty mask covers it.
      }};
      settle("build", built);

      // A call with every readback area of its tick in flight neither submits nor waits, unless
      // its TLAS has none of them, like the BLAS header prepared as a second TLAS.
      const auto tick = scheduler.CurrentTick();
      for (u32 call = 0; call <= 8; ++call) {
        (void)mirror.Prepare(tlas);
      }
      Require(name, "busy areas", scheduler.CurrentTick() == tick,
              "a call waited for a readback area");
      (void)mirror.Prepare(blas);
      Require(name, "busy areas", scheduler.CurrentTick() != tick,
              "a TLAS without a readback in flight went without one");
      expect("busy areas", trace(built), built);

      // A rebuild that keeps the records: A takes records 98, 99 and B 96, 97.
      cache.InvalidateMemory(blas, page);
      bottom.Children(6, {G::Link(98, 0), G::Link(99, 0), G::Empty, G::Empty});
      bottom.Children(8, {G::Link(96, 0), G::Empty, G::Empty, G::Empty});
      std::array<Hit, 6> relinked{{
          {{4.5f, 2.5f}, 98, 0, 5.0f, 0.625f, 0.25f},
          {{3.2f, 1.0f}, 99, 0, 5.0f, 0.7f, 0.2f},
          {{10.4f, 0.3f}, 96, 1, 6.0f, 0.3f, 0.5f},
          {{11.8f, 0.6f}, 97, 1, 6.0f, 0.4f, 0.5f},
          {{0.2f, 0.3f}},
          {{19.0f, 2.5f}},
      }};
      settle("relink", relinked);

      // A refit raises vertex 0 of unit 10, word 8 of the triangles, to z = 7; the mirror then
      // updates on every call.
      cache.InvalidateMemory(blas, page);
      bottom.Node(10)[2] = std::bit_cast<u32>(7.0f);
      relinked[2].t = 7.0f;
      settle("refit", relinked, RayTracingTestAccess::Triangles(mirror, 0) + 32);

      // An eviction pass keeps what calls used since the last one. Then A loses record 99 and B
      // its root: the next pass drops B and the readback in flight with A's new walk, which A
      // takes again. With no call before two more passes, everything goes.
      const auto counts = [&](std::array<size_t, 4> wanted) {
        return RayTracingTestAccess::Counts(mirror) == wanted;
      };
      RayTracingTestAccess::Evict(mirror);
      Require(name, "eviction", counts({2, 2, 1, 0}), "an eviction pass dropped a used mirror");
      cache.InvalidateMemory(blas, 2 * page);
      bottom.Children(6, {G::Link(98, 0), G::Empty, G::Empty, G::Empty});
      top.Instance(0x180, blas, G::Empty, 0xff02, identity);
      const std::array<Hit, 2> only_a{relinked[0], {{3.2f, 1.0f}}};
      trace(only_a);
      (void)mirror.Prepare(tlas);
      RayTracingTestAccess::Evict(mirror);
      Require(name, "eviction", counts({1, 1, 1, 0}),
              "an eviction pass kept an unused pair or a readback");
      settle("eviction", only_a);
      RayTracingTestAccess::Evict(mirror);
      RayTracingTestAccess::Evict(mirror);
      Require(name, "eviction", counts({0, 0, 0, 0}), "an eviction pass kept an unused mirror");

      // A format 10 TLAS in the Trinity layout is not mirrored, even once its page is synchronized.
      if (format == 10) {
        cache.InvalidateMemory(tlas, page);
        top.words[0x18 / 4] |= 0x40000u;
        trace(relinked);
        trace(relinked);
        const auto result = trace(relinked);
        Require(name, "layout", result[0] == 0 && result[1] == ~0u,
                "a TLAS in another node layout was mirrored");
      }

      scheduler.Finish();
      m_device.destroyPipeline(pipeline, nullptr);
      m_device.destroyPipelineLayout(layout, nullptr);
    }
    context.UnmapMemory(blas, 2 * page);
    scheduler.Finish();
    bool released = LibKernel::Memory::KernelMunmap(blas, 2 * page) == 0;
    if (released) {
      released = LibKernel::Memory::KernelReleaseDirectMemory(direct, 2 * page) == 0;
    }
    Require(name, "release", released, "guest allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
