#ifndef KYTY_GRAPHICS_PRESENTATION_FRAMEPACER_H_
#define KYTY_GRAPHICS_PRESENTATION_FRAMEPACER_H_

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <stop_token>
#include <string>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace Libs::VideoOut {

// Pure, deterministic absolute-deadline frame pacer modeled on VODKA v0.8.1 (frame.rs).
// Eliminates cumulative rounding drift, collapses multi-tick hitch backlogs in one step,
// optionally rebases the tick origin after a hitch to prevent post-hitch micro-frames,
// and absorbs OS timer wakeup jitter with a 1.5 ms coarse-sleep + spin-wait tail.
class FramePacer {
public:
	static constexpr std::chrono::microseconds kSpinMargin {1500};

	struct WaitSplit {
		std::chrono::nanoseconds coarse_sleep {};
		std::chrono::nanoseconds spin_tail {};
	};

	struct TickPlan {
		uint64_t                              tick = 0;
		std::chrono::steady_clock::time_point deadline {};
		std::chrono::nanoseconds              wait {};
		bool                                  missed        = false;
		bool                                  rebased       = false;
		uint64_t                              skipped_ticks = 0;
	};

	explicit FramePacer(bool rebase = true) noexcept: m_rebase(rebase) {}

	[[nodiscard]] static bool ParseRebaseEnv(const char* value) noexcept {
		if (value == nullptr) {
			return true;
		}
		const char* begin = value;
		while (*begin != '\0' && std::isspace(static_cast<unsigned char>(*begin)) != 0) {
			++begin;
		}
		const char* end = begin;
		while (*end != '\0') {
			++end;
		}
		while (end > begin && std::isspace(static_cast<unsigned char>(*(end - 1))) != 0) {
			--end;
		}
		if (begin == end) {
			return true;
		}
		std::string lower;
		lower.reserve(static_cast<size_t>(end - begin));
		for (const char* p = begin; p < end; ++p) {
			lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
		}
		return !(lower == "0" || lower == "off" || lower == "false" || lower == "no");
	}

	[[nodiscard]] static constexpr WaitSplit SplitWait(
	    std::chrono::nanoseconds wait,
	    std::chrono::nanoseconds spin_margin = kSpinMargin) noexcept {
		if (wait.count() <= 0) {
			return {};
		}
		if (spin_margin.count() > 0 && wait > spin_margin) {
			return {wait - spin_margin, spin_margin};
		}
		if (spin_margin.count() <= 0) {
			return {wait, std::chrono::nanoseconds {0}};
		}
		return {std::chrono::nanoseconds {0}, wait};
	}

	void Reset(std::chrono::steady_clock::time_point now,
	           std::chrono::nanoseconds              period) noexcept {
		m_origin      = now;
		m_origin_tick = 0;
		m_last_tick   = 0;
		m_period      = period.count() > 0 ? period : std::chrono::nanoseconds {1};
		m_initialized = true;
	}

	void SetRebase(bool rebase) noexcept { m_rebase = rebase; }
	[[nodiscard]] bool RebaseEnabled() const noexcept { return m_rebase; }
	[[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }

	[[nodiscard]] TickPlan PlanNextTick(std::chrono::steady_clock::time_point now) noexcept {
		if (!m_initialized) {
			Reset(now, std::chrono::nanoseconds {16'666'666});
		}
		const uint64_t period_ns = static_cast<uint64_t>(m_period.count());
		const uint64_t elapsed_ns =
		    now > m_origin
		        ? static_cast<uint64_t>(
		              std::chrono::duration_cast<std::chrono::nanoseconds>(now - m_origin).count())
		        : 0ull;
		const uint64_t next_tick = m_last_tick + 1u;
		const uint64_t steps     = next_tick - m_origin_tick;
		const uint64_t scheduled_ns =
		    steps <= (UINT64_MAX / period_ns) ? steps * period_ns : UINT64_MAX;

		if (elapsed_ns < scheduled_ns) {
			const uint64_t wait_ns = scheduled_ns - elapsed_ns;
			m_last_tick            = next_tick;
			return TickPlan {
			    .tick          = next_tick,
			    .deadline      = m_origin + std::chrono::nanoseconds(scheduled_ns),
			    .wait          = std::chrono::nanoseconds(wait_ns),
			    .missed        = false,
			    .rebased       = false,
			    .skipped_ticks = 0,
			};
		}

		// Missed one or more ticks: collapse the backlog to the latest passed tick so we never
		// fire a burst of rapid zero-sleep catch-up ticks.
		const uint64_t elapsed_ticks = elapsed_ns / period_ns;
		const uint64_t latest_passed = std::max(next_tick, m_origin_tick + elapsed_ticks);
		const uint64_t skipped       = latest_passed - next_tick;
		m_last_tick                  = latest_passed;

		bool rebased = false;
		if (m_rebase) {
			m_origin      = now;
			m_origin_tick = latest_passed;
			rebased       = true;
		}
		return TickPlan {
		    .tick          = latest_passed,
		    .deadline      = now,
		    .wait          = std::chrono::nanoseconds {0},
		    .missed        = true,
		    .rebased       = rebased,
		    .skipped_ticks = skipped,
		};
	}

	template <typename ClockFn, typename SleepFn>
	static void WaitUntilDeadline(std::chrono::steady_clock::time_point deadline, ClockFn&& now_fn,
	                              SleepFn&&                sleep_fn,
	                              std::chrono::nanoseconds spin_margin = kSpinMargin,
	                              const std::stop_token*   stop        = nullptr) {
		auto cur = now_fn();
		if (cur >= deadline || (stop != nullptr && stop->stop_requested())) {
			return;
		}
		const auto split = SplitWait(deadline - cur, spin_margin);
		if (split.coarse_sleep.count() > 0) {
			sleep_fn(split.coarse_sleep);
		}
		while ((stop == nullptr || !stop->stop_requested()) && now_fn() < deadline) {
			PauseCpu();
		}
	}

private:
	static void PauseCpu() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
		_mm_pause();
#else
		std::this_thread::yield();
#endif
	}

	std::chrono::steady_clock::time_point m_origin {};
	uint64_t                              m_origin_tick = 0;
	uint64_t                              m_last_tick   = 0;
	std::chrono::nanoseconds              m_period {16'666'666};
	bool                                  m_initialized = false;
	bool                                  m_rebase      = true;
};

} // namespace Libs::VideoOut

#endif // KYTY_GRAPHICS_PRESENTATION_FRAMEPACER_H_
