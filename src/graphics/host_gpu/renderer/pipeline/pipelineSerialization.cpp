#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/host_gpu/renderer/driverCacheTrim.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/Serialize.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fmt/format.h>
#include <ranges>
#include <type_traits>
#include <xxhash.h>
#include <zstd.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

// The shader store: a header, then zstd-compressed records of everything a run created first.
// Records are only appended, so a store cut short by a crash keeps every complete record.
namespace Libs::Graphics {

namespace {

using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

enum class Record : uint8_t { Module, GraphicsPipeline, TessellationLayout };

// Precedes each record's zstd frame.
struct Frame {
	uint32_t compressed_size = 0;
	uint32_t raw_size        = 0;
	uint64_t checksum        = 0; // XXH3 of the compressed bytes.
};

// Changes with every build, so records never meet code that encodes them differently. Zero when
// the executable cannot be found.
uint64_t BuildStamp() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	std::array<wchar_t, 32768> name {};
	GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
	const std::filesystem::path path = name.data();
#elif defined(__APPLE__)
	std::array<char, 4096> name {};
	auto size = static_cast<uint32_t>(name.size());
	_NSGetExecutablePath(name.data(), &size);
	const std::filesystem::path path = name.data();
#else
	const std::filesystem::path path = "/proc/self/exe";
#endif
	std::error_code error;
	const auto      time = std::filesystem::last_write_time(path, error).time_since_epoch().count();
	return error ? 0 : static_cast<uint64_t>(time);
}

// What every record depends on besides its own fields; empty when the build is unknown.
std::vector<uint8_t> StoreHeader(const GraphicContext& graphics) {
	const auto stamp = BuildStamp();
	if (stamp == 0) {
		return {};
	}
	Writer header;
	IoAll(header, stamp, SpirvProfile(graphics),
	      graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize);
	return std::move(header.bytes);
}

// Record fields, shared by writing and reading.
template <class S, class Key> void IoKey(S& io, Key& key) {
	auto& [stage, hash, user_data_count, static_state] = key;
	IoAll(io, stage, hash, user_data_count, static_state);
}

template <class S, class Module> void IoModule(S& io, Module& stage) {
	// The handle comes from the SPIR-V; stored programs have no function code.
	// compat is derived in memory on load via PrepareModuleCompatCache.
	auto& [id, handle, info, specialization, function_code, rect_parameters, mesh_task, compat] =
	    stage;
	static_assert(std::is_same_v<std::remove_cvref_t<decltype(rect_parameters)>,
	                             std::vector<RectListParameter>>);
	static_assert(std::is_same_v<std::remove_cvref_t<decltype(mesh_task)>, bool>);
	static_assert(std::is_same_v<std::remove_cvref_t<decltype(compat)>, ModuleCompatCache>);
	(void)handle;
	(void)function_code;
	(void)compat;
	IoAll(io, id, info, specialization, rect_parameters, mesh_task);
}

} // namespace

void ShaderStoreWriter::Open(const std::filesystem::path& path, std::span<const uint8_t> header,
                             uint64_t kept) {
	Common::File::CreateDirectories(path.parent_path());
	if (kept == 0) {
		if (m_file.Create(path)) {
			m_file.Write(header.data(), static_cast<uint32_t>(header.size()));
		}
	} else if (m_file.Open(path, Common::File::Mode::ReadWrite)) {
		m_file.Truncate(kept);
		m_file.Seek(kept);
	}
}

ShaderStoreWriter::ShaderStoreWriter() {
	m_thread = std::jthread([this](std::stop_token stop) {
		Common::Thread::BindBackgroundToEfficiencyCores();
		std::unique_lock lock(m_mutex);
		// Once stop is requested the wait returns false only when the queue is empty.
		while (m_ready.wait(lock, stop, [this] { return !m_jobs.empty(); })) {
			auto entry = std::move(m_jobs.front());
			m_jobs.pop();
			const size_t freed = entry.bytes;
			m_queued_bytes     = m_queued_bytes >= freed ? m_queued_bytes - freed : 0;
			if (freed != 0) {
				m_space_available.notify_all();
			}
			lock.unlock();
			entry.fn();
			lock.lock();
		}
	});
}

void ShaderStoreWriter::Finish() {
	{
		std::scoped_lock lock(m_mutex);
		m_finishing = true;
	}
	m_space_available.notify_all();
	m_thread = {};
}

void ShaderStoreWriter::Append(std::vector<uint8_t>&& record) {
	const size_t record_bytes = record.size();
	Post(
	    [this, record = std::move(record)] {
		    std::vector<uint8_t> bytes(sizeof(Frame) + ZSTD_compressBound(record.size()));
		    const auto           size = ZSTD_compress(
                bytes.data() + sizeof(Frame), bytes.size() - sizeof(Frame), record.data(),
                record.size(), 3);
		    EXIT_IF(ZSTD_isError(size));
		    const Frame frame {.compressed_size = static_cast<uint32_t>(size),
		                       .raw_size        = static_cast<uint32_t>(record.size()),
		                       .checksum        = XXH3_64bits(bytes.data() + sizeof(Frame), size)};
		    std::memcpy(bytes.data(), &frame, sizeof(frame));
		    // A failed write leaves a partial record; the next run drops it and everything after it.
		    m_file.Write(bytes.data(), static_cast<uint32_t>(sizeof(Frame) + size));
	    },
	    record_bytes);
}

void ShaderStoreWriter::Post(Common::UniqueFunction<void>&& job, size_t queued_bytes) {
	constexpr size_t kMaxQueuedStoreBytes = 256ull * 1024 * 1024;
	{
		std::unique_lock lock(m_mutex);
		if (queued_bytes != 0) {
			m_space_available.wait(lock, [this, queued_bytes] {
				return m_finishing || m_jobs.empty() ||
				       m_queued_bytes + queued_bytes <= kMaxQueuedStoreBytes;
			});
		}
		m_jobs.push(QueuedJob {std::move(job), queued_bytes});
		m_queued_bytes += queued_bytes;
	}
	m_ready.notify_one();
}

void PipelineCache::WarmUp(const std::filesystem::path& path) {
	if (path.empty()) {
		return;
	}
	const auto header = StoreHeader(m_graphics);
	if (header.empty()) {
		return;
	}
	const auto           start = std::chrono::steady_clock::now();
	std::vector<uint8_t> bytes;
	if (Common::File file;
	    Common::File::IsFileExisting(path) && file.Open(path, Common::File::Mode::Read)) {
		bytes.resize(file.Size());
		uint32_t read = 0;
		file.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
		bytes.resize(read);
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: compiling shaders and pipelines from {} ({:.1f} MB) with {} threads\n",
	    Common::PathToString(path), static_cast<double>(bytes.size()) / 1'000'000.0,
	    Common::ParallelThreads()));
	auto       records = std::span<const uint8_t>(bytes);
	const bool reusable =
	    records.size() >= header.size() && std::ranges::equal(records.first(header.size()), header);
	if (reusable) {
		records = records.subspan(header.size());
		while (LoadRecord(records)) {
		}
	}
	// A damaged record ends the store; the records before it stay.
	m_store.Open(path, header, reusable ? bytes.size() - records.size() : 0);

	const auto modules = MapModules();
	std::vector<Common::UniqueFunction<void>> jobs;
	jobs.reserve(m_graphics_pipelines.size() + modules.size());
	for (auto& node: m_graphics_pipelines) {
		jobs.emplace_back([this, &modules, &node] {
			CreateGraphicsPipeline(node.second, node.first, modules);
		});
	}
	// A compute pipeline depends only on its module.
	for (const auto* module: modules | std::views::values) {
		if (module != nullptr && module->info.stage == ShaderType::Compute) {
			jobs.emplace_back([this, module, &pipeline = m_compute_pipelines[module->id]] {
				CreatePipelineInternal(m_graphics, pipeline, *module, m_driver_cache);
			});
		}
	}
	{
		std::atomic_size_t next           = 0;
		std::atomic<bool>  warmup_trimmed = false;
		const size_t       count          = jobs.size();
		const auto         worker         = [&](size_t worker_index) {
			for (;;) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
				if (worker_index >= 1) {
					constexpr DWORDLONG kPauseThreshold  = 2ull * 1024 * 1024 * 1024;
					constexpr DWORDLONG kResumeThreshold = 3ull * 1024 * 1024 * 1024;
					MEMORYSTATUSEX      mem {};
					mem.dwLength = sizeof(mem);
					if (GlobalMemoryStatusEx(&mem) != 0 &&
					    (mem.ullAvailPhys < kPauseThreshold ||
					     mem.ullAvailPageFile < kPauseThreshold)) {
						if (mem.ullAvailPhys < kPauseThreshold &&
						    mem.ullAvailPageFile >= kPauseThreshold &&
						    !warmup_trimmed.exchange(true, std::memory_order_acq_rel)) {
							(void)DriverCacheTrimmer::TrimNowForWarmup();
							mem.dwLength = sizeof(mem);
							if (GlobalMemoryStatusEx(&mem) != 0 &&
							    mem.ullAvailPhys >= kPauseThreshold &&
							    mem.ullAvailPageFile >= kPauseThreshold) {
								const size_t i = next.fetch_add(1, std::memory_order_relaxed);
								if (i >= count) {
									break;
								}
								jobs[i]();
								continue;
							}
						}
						while (next.load(std::memory_order_relaxed) < count) {
							std::this_thread::sleep_for(std::chrono::milliseconds(50));
							mem.dwLength = sizeof(mem);
							if (GlobalMemoryStatusEx(&mem) == 0 ||
							    (mem.ullAvailPhys >= kResumeThreshold &&
							     mem.ullAvailPageFile >= kResumeThreshold)) {
								break;
							}
						}
					}
				}
#else
				(void)worker_index;
#endif
				const size_t i = next.fetch_add(1, std::memory_order_relaxed);
				if (i >= count) {
					break;
				}
				jobs[i]();
			}
		};
		std::vector<std::jthread> helpers;
		const size_t              workers = std::min(count, Common::ParallelThreads());
		for (size_t w = 1; w < workers; ++w) {
			helpers.emplace_back([&, w] { worker(w); });
		}
		worker(0);
	}
	// A key with a stage missing from the store keeps no pipeline.
	std::erase_if(m_graphics_pipelines,
	              [](const auto& entry) { return entry.second.pipeline == nullptr; });
	if (!m_graphics_pipelines.empty() || !m_compute_pipelines.empty()) {
		CheckpointDriverCache();
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "Shader cache: loaded {} programs, {} modules, {} pipelines in {} ms\n",
	    m_program_cache.size(), modules.size() - 1,
	    m_graphics_pipelines.size() + m_compute_pipelines.size(),
	    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
	                                                          start)
	        .count()));
}

bool PipelineCache::LoadRecord(std::span<const uint8_t>& records) {
	Frame frame;
	if (records.size() < sizeof(frame)) {
		return false;
	}
	std::memcpy(&frame, records.data(), sizeof(frame));
	if (records.size() - sizeof(frame) < frame.compressed_size) {
		return false;
	}
	const auto compressed = records.subspan(sizeof(frame), frame.compressed_size);
	if (XXH3_64bits(compressed.data(), compressed.size()) != frame.checksum ||
	    ZSTD_getFrameContentSize(compressed.data(), compressed.size()) != frame.raw_size) {
		return false;
	}
	std::vector<uint8_t> raw(frame.raw_size);
	if (ZSTD_decompress(raw.data(), raw.size(), compressed.data(), compressed.size()) != raw.size()) {
		return false;
	}
	Reader     reader {raw};
	auto       type     = Record::Module;
	const auto complete = [&] { return reader.ok && reader.bytes.empty(); };
	IoAll(reader, type);
	switch (type) {
		case Record::Module: {
			ProgramKey            key;
			std::vector<uint8_t>  plan;
			ShaderModule          module;
			std::vector<uint32_t> spirv;
			IoKey(reader, key);
			IoAll(reader, plan);
			IoModule(reader, module);
			IoAll(reader, spirv);
			if (!complete()) {
				return false;
			}
			const auto [program, inserted] = m_program_cache.try_emplace(std::move(key));
			if (inserted) {
				if (!ShaderRecompiler::IR::LoadResourcePlan(plan, program->second.resource_plan)) {
					m_program_cache.erase(program);
					return false;
				}
			} else {
				ShaderRecompiler::IR::ResourcePlan loaded_plan;
				if (!ShaderRecompiler::IR::LoadResourcePlan(plan, loaded_plan)) {
					return false;
				}
				if (loaded_plan.keep_payload_scalar_reads_on_gpu &&
				    !program->second.resource_plan.keep_payload_scalar_reads_on_gpu) {
					for (const auto& old_module: program->second.modules) {
						m_retired_modules.push_back(old_module.module);
					}
					program->second.modules.clear();
					program->second.last_module_index = 0;
					program->second.resource_plan = std::move(loaded_plan);
				} else if (loaded_plan.keep_payload_scalar_reads_on_gpu !=
				           program->second.resource_plan.keep_payload_scalar_reads_on_gpu) {
					break;
				}
			}
			module.module = CompileSPV(spirv, m_graphics.device);
			PrepareModuleCompatCache(program->second.resource_plan, module);
			program->second.modules.push_back(std::move(module));
			break;
		}
		case Record::GraphicsPipeline: {
			GraphicsPipelineKey key;
			reader.Raw(&key, sizeof(key));
			if (!complete()) {
				return false;
			}
			// WarmUp creates the pipeline once every record is loaded.
			m_graphics_pipelines.try_emplace(key);
			break;
		}
		case Record::TessellationLayout: {
			uint64_t                    key = 0;
			ShaderTessellationInputInfo layout;
			IoAll(reader, key, layout);
			if (!complete()) {
				return false;
			}
			m_tess_layouts.try_emplace(key, layout);
			break;
		}
		default: return false;
	}
	records = records.subspan(sizeof(frame) + compressed.size());
	return true;
}

// Records are encoded here, since programs and modules change later.
void PipelineCache::StoreModule(const ProgramKey& key, const Program& program,
                                const ShaderModule& module, const std::vector<uint32_t>& spirv) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::Module);
	IoKey(record, key);
	IoAll(record, ShaderRecompiler::IR::SaveResourcePlan(program.resource_plan));
	IoModule(record, module);
	IoAll(record, spirv);
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StorePipeline(const GraphicsPipelineKey& key) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::GraphicsPipeline);
	record.Raw(&key, sizeof(key));
	m_store.Append(std::move(record.bytes));
}

void PipelineCache::StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout) {
	if (!m_store) {
		return;
	}
	Writer record;
	IoAll(record, Record::TessellationLayout, key, layout);
	m_store.Append(std::move(record.bytes));
}

PipelineCache::ModuleMap PipelineCache::MapModules() const {
	ModuleMap modules {{0, nullptr}};
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			modules.emplace(module.id, &module);
		}
	}
	return modules;
}

bool PipelineCache::CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
                                           const ModuleMap& modules) {
	std::array<const ShaderModule*, 4> stages {};
	for (size_t i = 0; i < stages.size(); i++) {
		const auto found = modules.find(key.stage_ids[i]);
		if (found == modules.end()) {
			return false;
		}
		stages[i] = found->second;
	}
	CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	return true;
}

} // namespace Libs::Graphics
