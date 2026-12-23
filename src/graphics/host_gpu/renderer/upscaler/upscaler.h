#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_UPSCALER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_UPSCALER_H_

#include "graphics/host_gpu/renderer/upscaler/dlss.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

// PSSR's temporal upscaler: DLSS or FSR, whichever the config selects and loads.
namespace Libs::Graphics::Upscaler {

// Pure, unit-testable VRAM-budget-aware idle eviction and bounded exponential thrash-backoff
// policy modeled on VODKA v0.9.1 (dlss.rs).
class BudgetPolicy {
public:
	static constexpr uint64_t                  kPressureHeadroomBytes = 1024ull * 1024 * 1024;
	static constexpr uint64_t                  kPressureIdleGcTicks   = 180;
	static constexpr uint64_t                  kOverBudgetIdleGcTicks = 2;
	static constexpr std::chrono::milliseconds kPressureIdleDuration {3000};
	static constexpr std::chrono::milliseconds kNormalIdleDuration {15000};
	static constexpr std::chrono::milliseconds kThrashWindow {15000};
	static constexpr std::chrono::milliseconds kMinHoldBackoff {60000};
	static constexpr std::chrono::milliseconds kMaxHoldBackoff {600000};
	static constexpr std::chrono::milliseconds kPressureHoldFloor {15000};

	enum class Pressure : uint8_t { Normal, LowHeadroom, OverBudget };

	[[nodiscard]] static constexpr Pressure ClassifyPressure(uint64_t budget_bytes,
	                                                         uint64_t used_bytes) noexcept {
		if (budget_bytes == 0) {
			return Pressure::Normal;
		}
		if (used_bytes > budget_bytes) {
			return Pressure::OverBudget;
		}
		if ((budget_bytes - used_bytes) < kPressureHeadroomBytes) {
			return Pressure::LowHeadroom;
		}
		return Pressure::Normal;
	}

	[[nodiscard]] std::chrono::milliseconds EffectiveIdleHold(Pressure pressure) const noexcept {
		if (pressure == Pressure::OverBudget) {
			return std::chrono::milliseconds {0};
		}
		if (pressure == Pressure::LowHeadroom) {
			if (m_hold_backoff.count() > 0) {
				return std::max(kPressureHoldFloor, m_hold_backoff / 4);
			}
			return kPressureIdleDuration;
		}
		return std::max(kNormalIdleDuration, m_hold_backoff);
	}

	[[nodiscard]] bool ShouldEvict(Pressure pressure, uint64_t idle_gc_ticks,
	                               std::chrono::milliseconds idle_time) const noexcept {
		if (pressure == Pressure::OverBudget) {
			return idle_gc_ticks >= kOverBudgetIdleGcTicks;
		}
		if (pressure == Pressure::LowHeadroom) {
			return idle_gc_ticks >= kPressureIdleGcTicks &&
			       idle_time >= EffectiveIdleHold(pressure);
		}
		return idle_time >= EffectiveIdleHold(pressure);
	}

	void RecordEviction(uint64_t context_id, const Dlss::Creation& creation,
	                    std::chrono::steady_clock::time_point now) noexcept {
		m_recent[m_next_slot] = {context_id, creation, now, true};
		m_next_slot           = (m_next_slot + 1u) % m_recent.size();
	}

	// Returns true when rapid re-creation within kThrashWindow extends the bounded hold backoff
	// (60 s -> 120 s -> 240 s -> 480 s -> 600 s cap).
	[[nodiscard]] bool NoteCreation(uint64_t context_id, const Dlss::Creation& creation,
	                                std::chrono::steady_clock::time_point now) noexcept {
		for (auto& entry: m_recent) {
			if (!entry.valid || entry.context_id != context_id || !(entry.creation == creation)) {
				continue;
			}
			entry.valid = false;
			if (now >= entry.evicted_at &&
			    std::chrono::duration_cast<std::chrono::milliseconds>(now - entry.evicted_at) <
			        kThrashWindow) {
				if (m_hold_backoff.count() == 0) {
					m_hold_backoff = kMinHoldBackoff;
				} else {
					m_hold_backoff = std::min(m_hold_backoff * 2, kMaxHoldBackoff);
				}
				return true;
			}
		}
		return false;
	}

	[[nodiscard]] bool EvictionSuppressed() const noexcept { return m_hold_backoff.count() > 0; }
	[[nodiscard]] std::chrono::milliseconds HoldBackoff() const noexcept { return m_hold_backoff; }

	void Reset() noexcept {
		m_recent       = {};
		m_next_slot    = 0;
		m_hold_backoff = std::chrono::milliseconds {0};
	}

private:
	struct EvictionRecord {
		uint64_t                              context_id = 0;
		Dlss::Creation                        creation {};
		std::chrono::steady_clock::time_point evicted_at {};
		bool                                  valid = false;
	};

	std::array<EvictionRecord, 8> m_recent {};
	size_t                        m_next_slot = 0;
	std::chrono::milliseconds     m_hold_backoff {0};
};

// A PSSR context's history; destroying it releases the upscaler's resources.
class Feature {
public:
	virtual ~Feature()                                                    = default;
	[[nodiscard]] virtual bool Evaluate(vk::CommandBuffer command, const Pssr::Request& request,
	                                    Dlss::Inputs& inputs, bool reset) = 0;
};

[[nodiscard]] bool                          Enabled();
[[nodiscard]] std::optional<Dlss::Creation> Choose(const Pssr::Request& request,
                                                   const Dlss::Inputs&  inputs);
// Null when the upscaler refuses the creation.
[[nodiscard]] std::unique_ptr<Feature> Create(vk::CommandBuffer     command,
                                              const Dlss::Creation& creation);

} // namespace Libs::Graphics::Upscaler

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_UPSCALER_UPSCALER_H_
