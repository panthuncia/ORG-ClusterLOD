// The disk streaming pipeline's tasks and its end (CLodDiskStreamingPipeline): a read that runs keeps the pipeline until it is done, and
// one that has not started never runs once the pipeline is gone.
//
//   disk_read_lifetime running|waiting|stopped|refused
//
// running: a read is held in the middle while the pipeline is destroyed. waiting: its tasks have not started. stopped: the task runner has
// ended, with all its threads, before the pipeline. refused: no scope yet, and then a runner that takes no tasks: every read is still answered.
// No device: the reads are of a file that is not there, which ends in the file service's read into memory.
// Exit code: 0 pass, 1 the bug is there, 2 the setup failed.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/FileReadService.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/Runtime/CLodDiskStreaming.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPartPages.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>

namespace {

namespace clod = org::clod;
namespace modules = org::modules;
using namespace std::chrono_literals;

constexpr int kPass = 0, kBug = 1, kBroken = 2;

class NoPipelines final : public modules::IModulePipelineService {
public:
	bool RegisterShaderRoot(const modules::ShaderRootDesc&) override { return true; }
	modules::ModulePipeline DeclarePipeline(const modules::ComputePipelineDesc&) override { return {}; }
	modules::ModulePipeline DeclarePipeline(const modules::GraphicsPipelineDesc&) override { return {}; }
	modules::ModuleCommandSignature DeclareCommandSignature(const modules::CommandSignatureDesc&) override { return {}; }
};

class NoFrames final : public clod::ICLodFrameSource {
public:
	std::shared_ptr<const clod::CLodFrame> ReadBuildSeed() const override { return nullptr; }
	clod::CLodRenderSize BuildRenderSize() const override { return {}; }
};

class NoPublishedState final : public clod::ICLodPublishedState {
public:
	void DeclareCullingInputs(org::RenderPassBuilder&, const clod::CLodPhase&, bool) const override {}
};

// Starts tasks when the test says so, each on a thread of its own. A scope's tasks that have not started when it is cancelled never do.
class Threads final : public clod::ICLodTaskRunner {
	struct Scope final : clod::ICLodTaskScope {
		void Cancel() noexcept override { cancelled = true; }
		void Wait() override {
			std::unique_lock lock(mutex);
			ended.wait(lock, [&] { return running == 0u; });
		}
		void CancelAndWait() override {
			Cancel();
			Wait();
		}
		std::atomic<bool> cancelled{ false };
		std::mutex mutex;
		std::condition_variable ended;
		uint32_t running = 0;
	};
	struct Context final : clod::CLodTaskContext {
		explicit Context(const Scope* of) : scope(of) {}
		bool StopRequested() const noexcept override { return scope != nullptr && scope->cancelled; }
		const Scope* scope;
	};

public:
	~Threads() override { Join(); }
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return scopes ? std::make_shared<Scope>() : nullptr; }
	bool Submit(const std::shared_ptr<clod::ICLodTaskScope>& scope, clod::CLodTaskLane, clod::CLodTaskKind, std::string_view, clod::CLodTask task) override {
		if (!accepts) return false;
		m_waiting.emplace_back(std::static_pointer_cast<Scope>(scope), std::move(task));
		return true;
	}
	bool SubmitBlockingIo(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskKind, std::string_view, clod::CLodTask, clod::CLodTaskLane, clod::CLodTask) override {
		return false;
	}
	void ParallelFor(std::string_view, size_t count, const std::function<void(size_t)>& func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	uint32_t BlockingThreadCount() const noexcept override { return 1; }

	// How many of the waiting tasks started.
	uint32_t Start() {
		uint32_t started = 0;
		for (auto& [scope, task] : std::exchange(m_waiting, {})) {
			if (scope) {
				std::lock_guard lock(scope->mutex);
				if (scope->cancelled) continue;
				++scope->running;
			}
			++started;
			m_threads.emplace_back([scope = scope, task = std::move(task)] {
				task(Context(scope.get()));
				if (!scope) return;
				std::lock_guard lock(scope->mutex);
				--scope->running;
				scope->ended.notify_all();
			});
		}
		return started;
	}
	void Join() {
		for (std::thread& thread : m_threads) thread.join();
		m_threads.clear();
	}
	bool scopes = true, accepts = true;

private:
	std::vector<std::pair<std::shared_ptr<Scope>, clod::CLodTask>> m_waiting;
	std::vector<std::thread> m_threads;
};

// Reads nothing, and holds the first read until the test lets go of it.
class HeldReads final : public modules::IFileReadService {
public:
	bool CanReadToGpu() const override { return false; }
	bool PrimeFile(const std::wstring&) override { return false; }
	modules::FileReadTicket SubmitGpuReads(std::span<const modules::FileReadBatchEntry>, modules::FileReadFencePoint, modules::FileReadFencePoint,
		std::vector<bool>&, std::string*) override {
		return {};
	}
	modules::FileReadStatus Poll(const modules::FileReadTicket&) const override { return {}; }
	bool Wait(std::span<const modules::FileReadTicket>, std::string*) const override { return true; }
	bool CanReadToMemory() const override { return true; }
	bool ReadToMemory(std::wstring_view, std::span<const modules::FileMemoryReadRegion>, std::string*) override {
		if (reads++ == 0u) {
			inside.set_value();
			letGo.get_future().wait();
		}
		return false;
	}
	std::atomic<uint32_t> reads{ 0 };
	std::promise<void> inside, letGo;
};

class OnePart final : public clod::ICLodDiskStreamingStorage {
public:
	OnePart() : m_source(std::make_shared<clod::CLodMeshDiskSource>()) {
		m_source->resolvedContainerPath = L"disk_read_lifetime_no_such_file.clodbin";
		auto pages = std::make_shared<clod::CLodPartPages>();
		pages->pages.resize(8u, { .bytes = 64u });
		m_source->partPages = std::move(pages);
	}
	std::shared_ptr<clod::CLodMeshDiskSource> FindCLodDiskSource(uint32_t) override { return m_source; }
	clod::PagePool* GetCLodPagePool() const override { return nullptr; }

private:
	std::shared_ptr<clod::CLodMeshDiskSource> m_source;
};

std::shared_ptr<Threads> g_tasks = std::make_shared<Threads>();

void InstallHost() {
	static NoPipelines pipelines;
	static modules::DefaultModuleHost host;
	host.Provide<modules::IModulePipelineService>(&pipelines);
	clod::CLodHostServices services;
	services.moduleHost = &host;
	services.frameSource = std::make_shared<NoFrames>();
	services.taskRunner = g_tasks;
	services.device = [] { return rhi::Device{}; };
	services.publishedState = std::make_shared<NoPublishedState>();
	services.frameProgress = [] { return clod::CLodFrameProgress{}; };
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

bool Queue(clod::CLodDiskStreamingPipeline& pipeline, uint32_t count) {
	std::vector<clod::CLodPageReadRequest> requests(count);
	for (uint32_t i = 0; i < count; ++i) requests[i].page = 1u + i; // entries of part 0
	std::vector<bool> accepted;
	pipeline.Queue(std::move(requests), accepted);
	return accepted == std::vector<bool>(count, true);
}

int Bug(const char* what) {
	std::printf("BUG disk-read-lifetime: expected %s\n", what);
	std::fflush(stdout);
	return kBug;
}

int Run(const std::string& mode) {
	InstallHost();
	HeldReads files;
	OnePart storage;
	auto pipeline = std::make_unique<clod::CLodDiskStreamingPipeline>(storage, rhi::Device{}, &files);
	if (mode == "refused") {
		g_tasks->scopes = false;
		if (!Queue(*pipeline, 4u)) return kBroken;
		pipeline->ProcessIO();
		std::vector<clod::CLodPageReadCompletion> answers;
		pipeline->DrainCompletions(answers);
		files.letGo.set_value();
		if (g_tasks->Start() != 0u || !answers.empty()) return Bug("reads to wait while there is no scope for them");
		g_tasks->scopes = true;
		g_tasks->accepts = false;
		pipeline->ProcessIO();
		pipeline->DrainCompletions(answers);
		if (answers.size() != 4u) return Bug("an answer to each read that the runner refused");
		for (const auto& answer : answers) {
			if (!answer.cancelled) return Bug("refused reads to be cancelled, not failed");
		}
		return kPass;
	}
	if (!Queue(*pipeline, 4u)) return kBroken;
	pipeline->ProcessIO();
	if (mode == "waiting") {
		pipeline.reset();
		// Without a scope they would start now, and use what is gone: say so in their place.
		files.letGo.set_value();
		if (g_tasks->Start() != 0u) {
			(void)Bug("no read to start after its pipeline has gone");
			std::_Exit(kBug);
		}
		return kPass;
	}
	if (g_tasks->Start() == 0u) return kBroken;
	if (files.inside.get_future().wait_for(20s) != std::future_status::ready) return kBroken;
	if (mode == "stopped") {
		files.letGo.set_value();
		g_tasks->Join();
		auto gone = std::async(std::launch::async, [&] { pipeline.reset(); });
		if (gone.wait_for(20s) == std::future_status::ready) return kPass;
		(void)Bug("a pipeline that ends after its task runner has");
		std::_Exit(kBug);
	}
	auto gone = std::async(std::launch::async, [&] { pipeline.reset(); });
	if (gone.wait_for(300ms) == std::future_status::ready) {
		(void)Bug("the pipeline to stay until the read that runs is done");
		std::_Exit(kBug); // the read must not go on
	}
	files.letGo.set_value();
	if (gone.wait_for(20s) != std::future_status::ready) {
		(void)Bug("the pipeline to go once the read is done");
		std::_Exit(kBug);
	}
	// All four are one task.
	return files.reads == 1u ? kPass : Bug("the reads behind the one that ran to be left out");
}

} // namespace

int main(int argc, char** argv) {
	const std::string mode = argc > 1 ? argv[1] : "";
	if (mode != "running" && mode != "waiting" && mode != "stopped" && mode != "refused") {
		std::puts("usage: disk_read_lifetime running|waiting|stopped|refused");
		return kBroken;
	}
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	try {
		return Run(mode);
	} catch (const std::exception& e) {
		std::printf("unexpected exception: %s\n", e.what());
		return kBroken;
	}
}
