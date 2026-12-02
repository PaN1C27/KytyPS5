#include "common/common.h"
#include "loader/x64InstructionEmulator.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <xbyak/xbyak.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <ucontext.h>
#endif

namespace {

void Require(bool cond, const char* what) {
	if (!cond) {
		std::fprintf(stderr, "X64CleanMemoryEmulationTests FAILED: %s\n", what);
		std::abort();
	}
}

struct MockMemory {
	static constexpr uint64_t Base = 0x0000500000010000ull;
	alignas(64) std::array<uint8_t, 256> bytes {};
	bool     allow_read = true;
	uint32_t read_count = 0;

	static bool ReadCb(void* ud, uint64_t addr, void* out, size_t size) {
		auto* self = static_cast<MockMemory*>(ud);
		if (!self->allow_read || addr < Base || addr - Base + size > self->bytes.size()) {
			return false;
		}
		std::memcpy(out, self->bytes.data() + (addr - Base), size);
		++self->read_count;
		return true;
	}
};

struct TestContext {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	std::vector<uint8_t> storage;
	PCONTEXT             ctx = nullptr;
	bool                 has_avx_xstate = false;

	TestContext() {
		DWORD ctx_len = 0;
		InitializeContext(nullptr, CONTEXT_FULL | CONTEXT_XSTATE, nullptr, &ctx_len);
		if (ctx_len != 0) {
			storage.assign(ctx_len, 0u);
			if (InitializeContext(storage.data(), CONTEXT_FULL | CONTEXT_XSTATE, &ctx, &ctx_len)) {
				DWORD64 enabled = GetEnabledXStateFeatures();
				if ((enabled & XSTATE_MASK_AVX) != 0 &&
				    SetXStateFeaturesMask(ctx, XSTATE_MASK_AVX)) {
					DWORD size = 0;
					if (LocateXStateFeature(ctx, XSTATE_AVX, &size) != nullptr &&
					    size >= 16u * sizeof(M128A)) {
						has_avx_xstate = true;
					}
				}
			}
		}
		if (ctx == nullptr) {
			storage.assign(sizeof(CONTEXT), 0u);
			ctx               = reinterpret_cast<PCONTEXT>(storage.data());
			ctx->ContextFlags = CONTEXT_FULL;
		}
	}

	void*    Native() { return ctx; }
	void     SetRip(uint64_t v) { ctx->Rip = v; }
	uint64_t Rip() const { return ctx->Rip; }
	void     SetFlags(uint64_t v) { ctx->EFlags = static_cast<DWORD>(v); }
	uint64_t Flags() const { return ctx->EFlags; }
	uint64_t& Gpr(uint8_t i) {
		DWORD64* regs[] = {&ctx->Rax, &ctx->Rcx, &ctx->Rdx, &ctx->Rbx, &ctx->Rsp, &ctx->Rbp,
		                   &ctx->Rsi, &ctx->Rdi, &ctx->R8,  &ctx->R9,  &ctx->R10, &ctx->R11,
		                   &ctx->R12, &ctx->R13, &ctx->R14, &ctx->R15};
		return *reinterpret_cast<uint64_t*>(regs[i]);
	}
	void SetXmm(uint8_t idx, const uint8_t in[16]) { std::memcpy(&ctx->Xmm0 + idx, in, 16u); }
	void GetXmm(uint8_t idx, uint8_t out[16]) const { std::memcpy(out, &ctx->Xmm0 + idx, 16u); }
	void SetUpperYmm(uint8_t idx, const uint8_t in[16]) {
		if (!has_avx_xstate) return;
		DWORD size = 0;
		auto* ymm  = static_cast<M128A*>(LocateXStateFeature(ctx, XSTATE_AVX, &size));
		std::memcpy(&ymm[idx], in, 16u);
	}
	void GetUpperYmm(uint8_t idx, uint8_t out[16]) const {
		std::memset(out, 0, 16u);
		if (!has_avx_xstate) return;
		DWORD64 features = 0;
		if (!GetXStateFeaturesMask(ctx, &features) || (features & XSTATE_MASK_AVX) == 0) return;
		DWORD size = 0;
		auto* ymm  = static_cast<M128A*>(LocateXStateFeature(ctx, XSTATE_AVX, &size));
		std::memcpy(out, &ymm[idx], 16u);
	}
#else
	ucontext_t uctx {};
	bool       has_avx_xstate = false;
	void*      Native() { return &uctx; }
	void       SetRip(uint64_t v) { uctx.uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(v); }
	uint64_t   Rip() const { return static_cast<uint64_t>(uctx.uc_mcontext.gregs[REG_RIP]); }
	void       SetFlags(uint64_t v) { uctx.uc_mcontext.gregs[REG_EFL] = static_cast<greg_t>(v); }
	uint64_t   Flags() const { return static_cast<uint64_t>(uctx.uc_mcontext.gregs[REG_EFL]); }
#endif
};

template <typename EmitFn>
size_t Assemble(Xbyak::CodeGenerator& cg, EmitFn&& fn) {
	cg.resetSize();
	fn(cg);
	return cg.getSize();
}

// Execute native CMP/TEST on the host CPU and return the 6 arithmetic flags (0x8d5).
uint64_t NativeCmpFlags(uint64_t a, uint64_t b, uint32_t bits) {
	Xbyak::CodeGenerator cg(256);
	using Fn = uint64_t (*)(uint64_t, uint64_t);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const auto arg0 = cg.rcx;
	const auto arg1 = cg.rdx;
#else
	const auto arg0 = cg.rdi;
	const auto arg1 = cg.rsi;
#endif
	if (bits == 8u) {
		cg.cmp(arg0.cvt8(), arg1.cvt8());
	} else if (bits == 16u) {
		cg.cmp(arg0.cvt16(), arg1.cvt16());
	} else if (bits == 32u) {
		cg.cmp(arg0.cvt32(), arg1.cvt32());
	} else {
		cg.cmp(arg0, arg1);
	}
	cg.pushfq();
	cg.pop(cg.rax);
	cg.and_(cg.eax, 0x8d5u);
	cg.ret();
	cg.readyRE();
	return cg.getCode<Fn>()(a, b);
}

uint64_t NativeTestFlags(uint64_t a, uint64_t b, uint32_t bits) {
	Xbyak::CodeGenerator cg(256);
	using Fn = uint64_t (*)(uint64_t, uint64_t);
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const auto arg0 = cg.rcx;
	const auto arg1 = cg.rdx;
#else
	const auto arg0 = cg.rdi;
	const auto arg1 = cg.rsi;
#endif
	if (bits == 8u) {
		cg.test(arg0.cvt8(), arg1.cvt8());
	} else if (bits == 16u) {
		cg.test(arg0.cvt16(), arg1.cvt16());
	} else if (bits == 32u) {
		cg.test(arg0.cvt32(), arg1.cvt32());
	} else {
		cg.test(arg0, arg1);
	}
	cg.pushfq();
	cg.pop(cg.rax);
	cg.and_(cg.eax, 0x8c5u); // AF is undefined for TEST; compare CF, PF, ZF, SF, OF.
	cg.ret();
	cg.readyRE();
	return cg.getCode<Fn>()(a, b);
}

void TestGprLoads() {
	using namespace Loader::X64InstructionEmulator;
	Xbyak::CodeGenerator cg(4096);
	MockMemory           mem;
	const uint64_t       sample = 0x1122334455667788ull;
	std::memcpy(mem.bytes.data() + 16, &sample, sizeof(sample));

	// 1. MOV r64, [rax+16]
	{
		const size_t len = Assemble(cg, [](auto& c) { c.mov(c.r9, c.qword[c.rax + 16]); });
		TestContext  tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "MOV r64, [mem]");
		Require(tc.Gpr(9) == sample && tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()) + len,
		        "MOV r64 value/rip");
	}
	// 2. MOV r32, [rax+16] zero-extends upper 32 bits
	{
		const size_t len = Assemble(cg, [](auto& c) { c.mov(c.ebx, c.dword[c.rax + 16]); });
		TestContext  tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		tc.Gpr(3) = 0xdeadbeefcafebabeull;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 18, MockMemory::ReadCb, &mem),
		        "MOV r32, [mem] with interior fault offset");
		Require(tc.Gpr(3) == 0x0000000055667788ull &&
		            tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()) + len,
		        "MOV r32 zero-extend");
	}
	// 3. MOV r16, [rax+16] preserves upper 48 bits
	{
		const size_t len = Assemble(cg, [](auto& c) { c.mov(c.dx, c.word[c.rax + 16]); });
		TestContext  tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		tc.Gpr(2) = 0xabcdef012345ffffull;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "MOV r16, [mem]");
		Require(tc.Gpr(2) == 0xabcdef0123457788ull &&
		            tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()) + len,
		        "MOV r16 preserve upper");
	}
	// 4. MOV ah, [rax+16] preserves other 56 bits
	{
		const size_t len = Assemble(cg, [](auto& c) { c.mov(c.ah, c.byte[c.rcx + 16]); });
		TestContext  tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(1) = MockMemory::Base;
		tc.Gpr(0) = 0xfedcba9876543210ull;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "MOV ah, [mem]");
		Require(tc.Gpr(0) == 0xfedcba9876548810ull &&
		            tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()) + len,
		        "MOV ah preserve");
	}
	// 5. MOVZX r32, byte [rax+16] & MOVZX r64, word [rax+16]
	{
		Assemble(cg, [](auto& c) { c.movzx(c.r10d, c.byte[c.rax + 16]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0)  = MockMemory::Base;
		tc.Gpr(10) = UINT64_MAX;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "MOVZX r32, byte");
		Require(tc.Gpr(10) == 0x88ull, "MOVZX r32, byte value");
	}
	// 6. MOVSX r64, byte [rax+16] (0x88 -> sign-extended -120) and MOVSXD r64, dword [rax+32]
	{
		Assemble(cg, [](auto& c) { c.movsx(c.r11, c.byte[c.rax + 16]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "MOVSX r64, byte");
		Require(tc.Gpr(11) == 0xffffffffffffff88ull, "MOVSX negative sign-extend");
	}
	{
		const uint32_t neg32 = 0x80001234u;
		std::memcpy(mem.bytes.data() + 32, &neg32, sizeof(neg32));
		Assemble(cg, [](auto& c) { c.movsxd(c.r12, c.dword[c.rax + 32]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 32, MockMemory::ReadCb, &mem),
		        "MOVSXD r64, dword");
		Require(tc.Gpr(12) == 0xffffffff80001234ull, "MOVSXD negative sign-extend");
	}
}

void TestCmpAndTestFlags() {
	using namespace Loader::X64InstructionEmulator;
	Xbyak::CodeGenerator cg(4096);
	MockMemory           mem;

	const std::array<std::pair<uint64_t, uint64_t>, 10> pairs {{
	    {0u, 0u},
	    {0u, 1u},
	    {1u, 0u},
	    {0x7fu, 0x80u},
	    {0x80u, 0x7fu},
	    {0x7fffu, 0xffffu},
	    {0x7fffffffu, 0x80000000u},
	    {0x80000000u, 1u},
	    {0x7fffffffffffffffull, 0x8000000000000000ull},
	    {0x123456789abcdef0ull, 0x123456789abcdef0ull},
	}};

	for (const uint32_t bits: {8u, 16u, 32u, 64u}) {
		for (const auto [lhs, rhs]: pairs) {
			std::memcpy(mem.bytes.data() + 16, &lhs, 8u);
			// CMP [mem], reg
			Assemble(cg, [&](auto& c) {
				if (bits == 8u) c.cmp(c.byte[c.rax + 16], c.cl);
				else if (bits == 16u) c.cmp(c.word[c.rax + 16], c.cx);
				else if (bits == 32u) c.cmp(c.dword[c.rax + 16], c.ecx);
				else c.cmp(c.qword[c.rax + 16], c.rcx);
			});
			TestContext tc;
			tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
			tc.SetFlags(0x202u);
			tc.Gpr(0) = MockMemory::Base;
			tc.Gpr(1) = rhs;
			Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16,
			                                  MockMemory::ReadCb, &mem),
			        "CMP [mem], reg");
			const uint64_t expected_cmp = NativeCmpFlags(lhs, rhs, bits);
			Require((tc.Flags() & 0x8d5u) == expected_cmp, "CMP [mem], reg flags exact match");
			Require((tc.Flags() & 0x202u) == 0x202u, "CMP preserves non-arith flags");

			// CMP reg, [mem] (reversed operands!)
			std::memcpy(mem.bytes.data() + 16, &rhs, 8u);
			Assemble(cg, [&](auto& c) {
				if (bits == 8u) c.cmp(c.cl, c.byte[c.rax + 16]);
				else if (bits == 16u) c.cmp(c.cx, c.word[c.rax + 16]);
				else if (bits == 32u) c.cmp(c.ecx, c.dword[c.rax + 16]);
				else c.cmp(c.rcx, c.qword[c.rax + 16]);
			});
			tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
			tc.SetFlags(0x202u);
			tc.Gpr(1) = lhs;
			Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16,
			                                  MockMemory::ReadCb, &mem),
			        "CMP reg, [mem]");
			Require((tc.Flags() & 0x8d5u) == expected_cmp, "CMP reg, [mem] flags exact match");

			// TEST [mem], reg
			std::memcpy(mem.bytes.data() + 16, &lhs, 8u);
			Assemble(cg, [&](auto& c) {
				if (bits == 8u) c.test(c.byte[c.rax + 16], c.cl);
				else if (bits == 16u) c.test(c.word[c.rax + 16], c.cx);
				else if (bits == 32u) c.test(c.dword[c.rax + 16], c.ecx);
				else c.test(c.qword[c.rax + 16], c.rcx);
			});
			tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
			tc.SetFlags(0x202u | 0x801u); // Seed CF & OF to verify TEST clears them
			tc.Gpr(1) = rhs;
			Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16,
			                                  MockMemory::ReadCb, &mem),
			        "TEST [mem], reg");
			const uint64_t expected_test = NativeTestFlags(lhs, rhs, bits);
			Require((tc.Flags() & 0x8c5u) == expected_test, "TEST [mem], reg flags exact match");
		}
	}

	// CMP qword [mem], imm8 (-1)
	{
		const uint64_t minus_one = UINT64_MAX;
		std::memcpy(mem.bytes.data() + 16, &minus_one, 8u);
		Assemble(cg, [](auto& c) { c.cmp(c.qword[c.rax + 16], -1); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "CMP qword [mem], imm8(-1)");
		Require((tc.Flags() & 0x8d5u) == NativeCmpFlags(minus_one, minus_one, 64u),
		        "CMP qword [mem], -1 ZF match");
	}
}

void TestSseAndAvx() {
	using namespace Loader::X64InstructionEmulator;
	Xbyak::CodeGenerator cg(4096);
	MockMemory           mem;
	for (size_t i = 0; i < mem.bytes.size(); ++i) {
		mem.bytes[i] = static_cast<uint8_t>(i ^ 0x5au);
	}

	const std::array<uint8_t, 16> sentinel_hi {0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8,
	                                           0xa9, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf, 0xb0};

	// 1. Legacy SSE MOVUPS xmm2, [rax+3] preserves upper YMM2
	{
		Assemble(cg, [](auto& c) { c.movups(c.xmm2, c.ptr[c.rax + 3]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		tc.SetUpperYmm(2, sentinel_hi.data());
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 3, MockMemory::ReadCb, &mem),
		        "SSE MOVUPS load");
		uint8_t lo[16] {}, hi[16] {};
		tc.GetXmm(2, lo);
		tc.GetUpperYmm(2, hi);
		Require(std::memcmp(lo, mem.bytes.data() + 3, 16u) == 0, "SSE MOVUPS data");
		if (tc.has_avx_xstate) {
			Require(std::memcmp(hi, sentinel_hi.data(), 16u) == 0, "SSE MOVUPS preserves upper YMM");
		}
	}

	// 2. Legacy SSE MOVAPS rejects misaligned address, accepts 16B-aligned
	{
		Assemble(cg, [](auto& c) { c.movaps(c.xmm3, c.ptr[c.rax + 4]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 4, MockMemory::ReadCb, &mem),
		        "SSE MOVAPS rejects misaligned");
		Require(tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()), "rejected MOVAPS leaves RIP");
	}
	{
		Assemble(cg, [](auto& c) { c.movaps(c.xmm3, c.ptr[c.rax + 16]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "SSE MOVAPS aligned");
		uint8_t lo[16] {};
		tc.GetXmm(3, lo);
		Require(std::memcmp(lo, mem.bytes.data() + 16, 16u) == 0, "SSE MOVAPS aligned data");
	}

	// 3. VEX 128-bit VMOVDQU xmm4, [rax+5] clears upper YMM4
	{
		Assemble(cg, [](auto& c) { c.vmovdqu(c.xmm4, c.ptr[c.rax + 5]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		tc.SetUpperYmm(4, sentinel_hi.data());
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 5, MockMemory::ReadCb, &mem),
		        "VEX VMOVDQU 128 load");
		uint8_t lo[16] {}, hi[16] {}, zeros[16] {};
		tc.GetXmm(4, lo);
		tc.GetUpperYmm(4, hi);
		Require(std::memcmp(lo, mem.bytes.data() + 5, 16u) == 0, "VEX VMOVDQU 128 data");
		Require(std::memcmp(hi, zeros, 16u) == 0, "VEX VMOVDQU 128 zeroes upper YMM");
	}

	// 4. VEX 256-bit VMOVDQU ymm5 load
	{
		TestContext tc;
		if (tc.has_avx_xstate) {
			Assemble(cg, [](auto& c) { c.vmovdqu(c.ymm5, c.ptr[c.rax + 32]); });
			tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
			tc.Gpr(0) = MockMemory::Base;
			Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 48,
			                                  MockMemory::ReadCb, &mem),
			        "VEX VMOVDQU 256 load");
			uint8_t lo[16] {}, hi[16] {};
			tc.GetXmm(5, lo);
			tc.GetUpperYmm(5, hi);
			Require(std::memcmp(lo, mem.bytes.data() + 32, 16u) == 0 &&
			            std::memcmp(hi, mem.bytes.data() + 48, 16u) == 0,
			        "VEX VMOVDQU 256 load data");
		}
	}

	// 5. SSE MOVHPS load
	{
		Assemble(cg, [](auto& c) { c.movhps(c.xmm6, c.ptr[c.rax + 8]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		tc.SetXmm(6, sentinel_hi.data());
		Require(TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 8, MockMemory::ReadCb, &mem),
		        "SSE MOVHPS load");
		uint8_t got[16] {};
		tc.GetXmm(6, got);
		Require(std::memcmp(got, sentinel_hi.data(), 8u) == 0 &&
		            std::memcmp(got + 8u, mem.bytes.data() + 8, 8u) == 0,
		        "SSE MOVHPS load preserves low 8B and updates high 8B");
	}
}

void TestRejections() {
	using namespace Loader::X64InstructionEmulator;
	Xbyak::CodeGenerator cg(4096);
	MockMemory           mem;

	// 1. LOCK XADD must be rejected
	{
		Assemble(cg, [](auto& c) {
			c.lock();
			c.xadd(c.dword[c.rax + 16], c.ecx);
		});
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "LOCK XADD rejected");
		Require(tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()), "LOCK XADD preserves RIP");
	}
	// 2. REP MOVSB must be rejected
	{
		Assemble(cg, [](auto& c) {
			c.rep();
			c.movsb();
		});
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(6) = MockMemory::Base;
		tc.Gpr(7) = MockMemory::Base + 32;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base, MockMemory::ReadCb, &mem),
		        "REP MOVSB rejected");
	}
	// 3. FS segment override must be rejected
	{
		Assemble(cg, [](auto& c) {
			c.putSeg(c.fs);
			c.mov(c.ecx, c.dword[c.rax + 16]);
		});
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16,
		                                   MockMemory::ReadCb, &mem),
		        "FS segment rejected");
	}
	// 4. fault_vaddr outside operand span rejected
	{
		Assemble(cg, [](auto& c) { c.mov(c.ecx, c.dword[c.rax + 16]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 20,
		                                   MockMemory::ReadCb, &mem),
		        "fault_vaddr outside span rejected");
	}
	// 5. Store instruction must be rejected by read-only emulator
	{
		Assemble(cg, [](auto& c) { c.mov(c.dword[c.rax + 16], c.ecx); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0) = MockMemory::Base;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16, MockMemory::ReadCb, &mem),
		        "store rejected");
	}
	// 6. Callback rejection leaves RIP and registers untouched
	{
		Assemble(cg, [](auto& c) { c.mov(c.ecx, c.dword[c.rax + 16]); });
		TestContext tc;
		tc.SetRip(reinterpret_cast<uint64_t>(cg.getCode()));
		tc.Gpr(0)      = MockMemory::Base;
		tc.Gpr(1)      = 0x1234567890abcdefull;
		mem.allow_read = false;
		Require(!TryEmulateCleanMemoryRead(tc.Native(), MockMemory::Base + 16,
		                                   MockMemory::ReadCb, &mem),
		        "callback false rejected");
		Require(tc.Rip() == reinterpret_cast<uint64_t>(cg.getCode()) &&
		            tc.Gpr(1) == 0x1234567890abcdefull,
		        "callback false leaves context untouched");
	}
}

} // namespace

int main() {
	TestGprLoads();
	TestCmpAndTestFlags();
	TestSseAndAvx();
	TestRejections();
	std::printf("X64CleanMemoryEmulationTests: all checks passed\n");
	return 0;
}
