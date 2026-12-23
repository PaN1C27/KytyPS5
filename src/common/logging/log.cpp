#include "common/logging/log.h"

#include "common/emulatorConfig.h"
#include "common/threads.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iterator>
#include <memory>
#include <mutex>
#include <spdlog/logger.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_sinks.h>
#include <string>
#include <thread>
#include <vector>

namespace Log {

namespace {

constexpr size_t kMaxQueueEntries   = 1024;
constexpr size_t kMaxQueueBytes     = 4ull * 1024 * 1024;
constexpr size_t kBatchSize         = 64;
constexpr auto   kFlushTimeout      = std::chrono::milliseconds(500);

struct LogEntry {
	std::string text;
	uint64_t    seq         = 0;
	bool        also_stdout = false;
};

struct AsyncState {
	std::mutex              logger_mutex;
	std::mutex              queue_mutex;
	std::condition_variable queue_cv;
	std::condition_variable drained_cv;
	std::deque<LogEntry>    queue;
	size_t                  queued_bytes  = 0;
	uint64_t                submitted_seq = 0;
	uint64_t                drained_seq   = 0;
	std::atomic<uint64_t>   dropped_count {0};
	bool                    worker_started = false;
};

static std::atomic<bool> g_initialized {false};
static std::atomic<bool> g_console {false};
static std::atomic<bool> g_direct_mode {false};
// Never destroyed, since threads keep logging while exit runs static destructors.
static spdlog::logger* g_logger = nullptr;
static AsyncState*     g_async  = nullptr;

AsyncState& GetAsyncState() {
	static std::once_flag once;
	std::call_once(once, [] { g_async = new AsyncState(); });
	return *g_async;
}

bool SyncLogEnvEnabled() noexcept {
	const char* env = std::getenv("KYTY_SYNC_LOG");
	return env != nullptr && std::strcmp(env, "1") == 0;
}

static void WriteStdout(std::string_view text, fmt::text_style style) {
	if (style == fmt::text_style {}) {
		std::fwrite(text.data(), 1, text.size(), stdout);
	} else {
		fmt::print(stdout, style, "{}", text);
	}
	std::fflush(stdout);
}

void EmitEntryLocked(const LogEntry& entry) {
	if (entry.also_stdout) {
		WriteStdout(entry.text, {});
	}
	if (g_logger != nullptr) {
		g_logger->log(spdlog::level::info,
		              spdlog::string_view_t(entry.text.data(), entry.text.size()));
	}
}

void EnsureWorkerStarted(AsyncState& state) {
	std::lock_guard lock(state.queue_mutex);
	if (state.worker_started) {
		return;
	}
	state.worker_started = true;
	std::thread([&state] {
		Common::Thread::BindBackgroundToEfficiencyCores();
		std::vector<LogEntry> batch;
		batch.reserve(kBatchSize);
		for (;;) {
			batch.clear();
			{
				std::unique_lock lock(state.queue_mutex);
				state.queue_cv.wait(lock, [&state] { return !state.queue.empty(); });
				while (!state.queue.empty() && batch.size() < kBatchSize) {
					auto& front = state.queue.front();
					const size_t sz = front.text.size();
					state.queued_bytes =
					    state.queued_bytes >= sz ? state.queued_bytes - sz : 0;
					batch.push_back(std::move(front));
					state.queue.pop_front();
				}
			}

			bool     flush_now = false;
			uint64_t max_seq   = 0;
			{
				std::lock_guard logger_lock(state.logger_mutex);
				const uint64_t  dropped =
				    state.dropped_count.exchange(0, std::memory_order_acq_rel);
				if (dropped != 0 && g_logger != nullptr) {
					const auto note = fmt::format(
					    "WARNING: async logger dropped {} messages under backpressure\n",
					    dropped);
					g_logger->log(spdlog::level::info,
					              spdlog::string_view_t(note.data(), note.size()));
				}
				for (const auto& entry: batch) {
					EmitEntryLocked(entry);
					if (entry.also_stdout) {
						flush_now = true;
					}
					max_seq = entry.seq;
				}
				if (flush_now && g_logger != nullptr) {
					g_logger->flush();
				}
			}

			{
				std::lock_guard lock(state.queue_mutex);
				if (max_seq > state.drained_seq) {
					state.drained_seq = max_seq;
				}
			}
			state.drained_cv.notify_all();
		}
	}).detach();
}

} // namespace

void Initialize() {
	auto& state = GetAsyncState();
	// Drain any messages queued for a previous logger before replacing g_logger.
	Flush();

	const auto direction = Config::GetPrintfDirection();
	const auto path      = Config::GetPrintfOutputFile();
	const bool is_console = (direction == Config::LogDirection::Console);

	spdlog::sink_ptr sink;
	if (is_console) {
		sink = std::make_shared<spdlog::sinks::stdout_sink_mt>();
	} else if (direction == Config::LogDirection::File && !path.empty()) {
		if (path.has_parent_path()) {
			std::filesystem::create_directories(path.parent_path());
		}
		const bool truncate = std::getenv(RelaunchedVariable) == nullptr;
		sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(path.native(), truncate);
	}

	spdlog::logger* new_logger = nullptr;
	if (sink != nullptr) {
		sink->set_formatter(std::make_unique<spdlog::pattern_formatter>(
		    "%v", spdlog::pattern_time_type::local, ""));
		new_logger = new spdlog::logger("kyty", std::move(sink));
	}

	{
		std::lock_guard logger_lock(state.logger_mutex);
		delete g_logger;
		g_logger = new_logger;
		g_console.store(is_console, std::memory_order_release);
		g_direct_mode.store(SyncLogEnvEnabled(), std::memory_order_release);
		g_initialized.store(true, std::memory_order_release);
	}

	if (!g_direct_mode.load(std::memory_order_acquire) && new_logger != nullptr) {
		EnsureWorkerStarted(state);
	}
}

void EnterDirectMode() noexcept {
	g_direct_mode.store(true, std::memory_order_release);
}

void Flush() {
	if (g_async == nullptr) {
		return;
	}
	auto& state = *g_async;
	// Always drain already-queued async entries even after entering direct mode
	// (e.g. EmergencyFlush -> EnterDirectMode -> Flush) so pre-crash logs are preserved.
	{
		uint64_t target      = 0;
		bool     should_wait = false;
		{
			std::unique_lock lock(state.queue_mutex);
			target      = state.submitted_seq;
			should_wait = state.worker_started && state.drained_seq < target;
		}
		if (should_wait) {
			state.queue_cv.notify_one();
			std::unique_lock lock(state.queue_mutex);
			state.drained_cv.wait_for(lock, kFlushTimeout, [&state, target] {
				return state.drained_seq >= target;
			});
		}
	}
	std::lock_guard logger_lock(state.logger_mutex);
	if (g_logger != nullptr) {
		g_logger->flush();
	}
}

void EmergencyFlush() {
	EnterDirectMode();
	Flush();
}

bool IsSilent() {
	// Before Initialize the text goes to stdout.
	return g_initialized.load(std::memory_order_acquire) && g_logger == nullptr;
}

void Write(fmt::text_style style, std::string_view text) {
	if (!g_initialized.load(std::memory_order_acquire)) {
		WriteStdout(text, style);
		return;
	}
	if (g_logger == nullptr) {
		return;
	}

	std::string formatted;
	const bool  use_style = g_console.load(std::memory_order_acquire) && style != fmt::text_style {};
	if (use_style) {
		fmt::memory_buffer styled;
		fmt::format_to(std::back_inserter(styled), style, "{}", text);
		formatted.assign(styled.data(), styled.size());
	}

	auto& state = GetAsyncState();
	if (g_direct_mode.load(std::memory_order_acquire)) {
		std::lock_guard logger_lock(state.logger_mutex);
		if (g_logger != nullptr) {
			const auto sv = use_style ? spdlog::string_view_t(formatted.data(), formatted.size())
			                          : spdlog::string_view_t(text.data(), text.size());
			g_logger->log(spdlog::level::info, sv);
		}
		return;
	}

	EnsureWorkerStarted(state);
	const size_t msg_bytes = use_style ? formatted.size() : text.size();
	{
		std::lock_guard lock(state.queue_mutex);
		if (state.queue.size() >= kMaxQueueEntries ||
		    state.queued_bytes + msg_bytes > kMaxQueueBytes) {
			state.dropped_count.fetch_add(1, std::memory_order_relaxed);
			return;
		}
		LogEntry entry;
		entry.text = use_style ? std::move(formatted) : std::string(text);
		entry.seq  = ++state.submitted_seq;
		state.queued_bytes += entry.text.size();
		state.queue.push_back(std::move(entry));
	}
	state.queue_cv.notify_one();
}

void WriteToConsoleAndLog(std::string_view text) {
	const bool init    = g_initialized.load(std::memory_order_acquire);
	const bool console = g_console.load(std::memory_order_acquire);
	if (!init || g_direct_mode.load(std::memory_order_acquire)) {
		if (init && !console) {
			WriteStdout(text, {});
		}
		Write({}, text);
		Flush();
		return;
	}

	auto& state = GetAsyncState();
	EnsureWorkerStarted(state);
	{
		std::lock_guard lock(state.queue_mutex);
		LogEntry entry;
		entry.text        = std::string(text);
		entry.seq         = ++state.submitted_seq;
		entry.also_stdout = !console;
		state.queued_bytes += entry.text.size();
		state.queue.push_back(std::move(entry));
	}
	state.queue_cv.notify_one();
	Flush();
}

} // namespace Log
