// A page damaged in its cache file must fail the group's read, by whichever path it is read; a group with whole pages loads.
//
// Saves an entry, flips one byte of a page in the container, and reads the groups through CLod's disk streaming. CPU only: no device,
// tasks run inline. Exit code: 0 pass, 1 bug, 2 broken control or setup.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include "../Support/TinyPart.h"

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodDiskStreaming.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>

namespace {

namespace clod = org::clod;
namespace modules = org::modules;
namespace fs = std::filesystem;
using namespace org::clod; // the hierarchy types

constexpr int kPass = 0, kBug = 1, kBroken = 2;

int Broken(const char* what) {
	std::printf("CONTROL FAILED: %s\n", what);
	return kBroken;
}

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

class InlineTasks final : public clod::ICLodTaskRunner {
	struct Scope final : clod::ICLodTaskScope {
		void Cancel() noexcept override {}
		void Wait() override {}
		void CancelAndWait() override {}
	};
	struct Context final : clod::CLodTaskContext {
		bool StopRequested() const noexcept override { return false; }
	};

public:
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(); }
	bool Submit(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskLane, clod::CLodTaskKind, std::string_view, clod::CLodTask task) override {
		task(Context{});
		return true;
	}
	bool SubmitBlockingIo(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskKind, std::string_view, clod::CLodTask, clod::CLodTaskLane,
		clod::CLodTask) override {
		return false;
	}
	void ParallelFor(std::string_view, size_t count, const std::function<void(size_t)>& func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	uint32_t BlockingThreadCount() const noexcept override { return 0; }
};

class NoPublishedState final : public clod::ICLodPublishedState {
public:
	void DeclareCullingInputs(org::RenderPassBuilder&, const clod::CLodPhase&, bool) const override {}
};

void InstallHost() {
	static NoPipelines pipelines;
	static modules::DefaultModuleHost host;
	host.Provide<modules::IModulePipelineService>(&pipelines);
	clod::CLodHostServices services;
	services.moduleHost = &host;
	services.frameSource = std::make_shared<NoFrames>();
	services.taskRunner = std::make_shared<InlineTasks>();
	services.device = [] { return rhi::Device{}; };
	services.publishedState = std::make_shared<NoPublishedState>();
	services.frameProgress = [] { return clod::CLodFrameProgress{}; };
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

// One part whose group i has page i.
class OneMesh final : public clod::ICLodDiskStreamingStorage {
public:
	explicit OneMesh(std::shared_ptr<clod::CLodMeshDiskSource> source) : m_source(std::move(source)) {}
	std::shared_ptr<clod::CLodMeshDiskSource> FindCLodDiskSource(uint32_t part) override { return part == 0u ? m_source : nullptr; }
	clod::PagePool* GetCLodPagePool() const override { return nullptr; }

private:
	std::shared_ptr<clod::CLodMeshDiskSource> m_source;
};

constexpr uint32_t kPages = 3u, kDamaged = 1u;

// Whether each group's page was read; empty when a read did not complete. pipeline: through CLod's disk streaming, which gives views of the
// mapped file; otherwise by the copying read that disk streaming falls back to.
std::vector<bool> Read(const std::shared_ptr<clod::CLodMeshDiskSource>& source, bool throughPipeline) {
	std::vector<bool> loaded(kPages, false);
	if (!throughPipeline) {
		for (uint32_t group = 0; group < kPages; ++group) {
			CLodCache::LoadedGroupPayload payload;
			const uint32_t page[] = { group };
			loaded[group] = CLodCache::LoadMeshPagesSelectiveMapped(source->resolvedContainerPath, source->pageDiskLocators, page, {}, payload);
		}
		return loaded;
	}
	if (source->partPages == nullptr || source->partPages->entryOfGroup.size() != kPages) return {};
	OneMesh storage(source);
	clod::CLodDiskStreamingPipeline pipeline(storage, rhi::Device{}, nullptr);
	std::vector<clod::CLodPageReadRequest> requests(kPages);
	for (uint32_t group = 0; group < kPages; ++group) requests[group].page = CLodPackEntryName(source->partPages->entryOfGroup[group], 0u);
	std::vector<bool> accepted;
	pipeline.Queue(requests, accepted);
	if (accepted != std::vector<bool>(kPages, true)) return {};
	std::vector<clod::CLodPageReadCompletion> completions;
	for (uint32_t step = 0; step < 16u && completions.size() < kPages; ++step) {
		pipeline.ProcessIO();
		std::vector<clod::CLodPageReadCompletion> some;
		pipeline.DrainCompletions(some);
		for (auto& completion : some) completions.push_back(std::move(completion));
	}
	if (completions.size() != kPages) return {};
	for (const auto& completion : completions) {
		for (uint32_t group = 0; group < kPages; ++group) {
			if (completion.page == requests[group].page) loaded[group] = completion.success && !completion.Content(0).empty();
		}
	}
	return loaded;
}

int Run() {
	const clod_test::TinyPart part = clod_test::MakeTinyPart(std::vector<uint32_t>(kPages, 60u));
	const CLodCache::CacheKey key{ "d254_source", "/mesh", "" };
	constexpr uint64_t kHash = 0x1234u;
	ClusterLODPrebuiltData saved;
	if (!CLodCache::Save(key, kHash, part.data, ClusterLODCacheBuildPayload{ .meshPageBlobs = &part.pages }, &saved)) return Broken("the entry is saved");
	if (saved.pageDiskLocators.size() != kPages) return Broken("the saved entry has a locator per page");
	const auto entry = CLodCache::TryLoad(key, kHash);
	if (!entry) return Broken("the saved entry loads");
	const std::wstring container = CLodCache::BuildCacheLookup(key, kHash).containerPath;
	const auto source = [&] {
		auto result = std::make_shared<clod::CLodMeshDiskSource>();
		result->cacheSource = saved.cacheSource;
		result->resolvedContainerPath = container;
		result->pageDiskLocators = saved.pageDiskLocators;
		result->partPages = entry->prebuiltData.partPages;
		return result;
	};
	const std::vector<bool> all(kPages, true);
	if (Read(source(), true) != all || Read(source(), false) != all) return Broken("every group of the whole file loads, by both paths");

	{
		std::fstream file(fs::path(container), std::ios::binary | std::ios::in | std::ios::out);
		const auto at = static_cast<std::streamoff>(saved.pageDiskLocators[kDamaged].blobOffset + 2345u);
		file.seekg(at);
		char byte = 0;
		file.read(&byte, 1);
		byte = static_cast<char>(byte ^ 0x10);
		file.seekp(at);
		file.write(&byte, 1);
		file.flush();
		if (!file.good()) return Broken("a byte of the container is changed");
	}

	int result = kPass;
	for (const bool mapped : { true, false }) {
		const char* const path = mapped ? "mapped views" : "copies";
		const std::vector<bool> loaded = Read(source(), mapped);
		if (loaded.size() != kPages) return Broken("every group of the damaged file completes");
		for (uint32_t group = 0; group < kPages; ++group) {
			if (group != kDamaged && !loaded[group]) return Broken("the groups with whole pages still load");
		}
		if (loaded[kDamaged]) {
			std::printf("BUG d254: expected the group with the damaged page to fail (%s), it loaded\n", path);
			result = kBug;
		}
	}
	return result;
}

} // namespace

int main() {
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	std::error_code ec;
	const fs::path root = fs::temp_directory_path(ec) / ("d254_" + std::to_string(stamp));
	fs::create_directories(root, ec);
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	int result = kBroken;
	if (!SetCacheRootPath(root)) {
		std::puts("CONTROL FAILED: the cache root was already chosen");
	} else {
		try {
			InstallHost();
			result = Run();
		} catch (const std::exception& error) {
			std::printf("CONTROL FAILED: unexpected exception: %s\n", error.what());
		}
	}
	fs::remove_all(root, ec);
	std::fflush(stdout);
	return result;
}
