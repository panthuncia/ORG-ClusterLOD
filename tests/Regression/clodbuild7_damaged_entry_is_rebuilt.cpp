// Review round 7, 2026-12-26, area clodbuild, F2: a cache entry with a damaged page must be built again by the next run that imports it,
// from loose files and from the cache pack.
//
// Runs itself once a step, because a run keeps using an entry it found damaged: "damage" saves an entry and flips a byte of a page (and
// packs it), "stream" reads its groups, "import" asks for the entry as an importer does and saves it again on a miss, "later" reads the
// result. CPU only: no device, tasks run inline. Exit code: 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <process.h>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CachePack.h>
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
	struct Context final : clod::CLodTaskContext {
		bool StopRequested() const noexcept override { return false; }
	};

public:
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return nullptr; }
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
	std::shared_ptr<clod::ICLodNonResidentBitsBinding> BindNonResidentBits(std::shared_ptr<org::Buffer>) const override { return nullptr; }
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
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

// One mesh whose group i has page i.
class OneMesh final : public clod::ICLodDiskStreamingStorage {
public:
	explicit OneMesh(std::shared_ptr<clod::CLodMeshDiskSource> source) : m_source(std::move(source)) {}
	bool ResolveCLodDiskReadGroup(uint32_t group, clod::CLodDiskReadGroup& out) override {
		if (group >= m_source->pageDiskLocators.size()) return false;
		out.groupLocalIndex = group;
		out.meshPageIndices = { group };
		out.source = m_source;
		return true;
	}
	std::unique_lock<std::mutex> LockCLodResidency() override { return std::unique_lock(m_mutex); }
	bool GetCLodCompletionTarget(uint32_t group, clod::CLodDiskCompletionTarget& out) override {
		out.groupLocalIndex = group;
		out.source = m_source;
		return true;
	}
	clod::PagePool* GetCLodPagePool() const override { return nullptr; }

private:
	std::shared_ptr<clod::CLodMeshDiskSource> m_source;
	std::mutex m_mutex;
};

constexpr uint32_t kPages = 3u, kDamaged = 1u;

// Whether each group's read succeeded; empty when a group did not complete. mapped: the read gives views of the mapped file, else copies.
std::vector<bool> Read(const std::shared_ptr<clod::CLodMeshDiskSource>& source, bool mapped) {
	OneMesh storage(source);
	clod::CLodDiskStreamingPipeline pipeline(storage, rhi::Device{}, nullptr);
	std::vector<clod::CLodGroupDiskIOBatchRequest> requests(kPages);
	for (uint32_t group = 0; group < kPages; ++group) {
		requests[group].groupGlobalIndex = group;
		requests[group].segmentNeedsFetch = { true };
		requests[group].deferCpuPayloadCopy = mapped;
	}
	if (pipeline.QueueBatch(requests) != kPages) return {};
	std::vector<clod::CLodDiskStreamingCompletion> completions;
	for (uint32_t step = 0; step < 16u && completions.size() < kPages; ++step) {
		pipeline.ProcessIO();
		std::vector<clod::CLodDiskStreamingCompletion> some;
		pipeline.DrainCompletions(some);
		for (auto& completion : some) completions.push_back(std::move(completion));
	}
	if (completions.size() != kPages) return {};
	std::vector<bool> loaded(kPages, false);
	for (const auto& completion : completions) {
		if (completion.groupGlobalIndex < kPages) loaded[completion.groupGlobalIndex] = completion.success;
	}
	return loaded;
}

const CLodCache::CacheKey kKey{ "r7_clodbuild_source", "/mesh", "" };

std::vector<std::vector<std::byte>> Pages() {
	std::vector<std::vector<std::byte>> pages(kPages);
	for (uint32_t page = 0; page < kPages; ++page) {
		pages[page].resize(5000u + 333u * page);
		for (size_t i = 0; i < pages[page].size(); ++i) pages[page][i] = static_cast<std::byte>((i * 31u + page * 7u + (i >> 8u)) & 0xFFu);
	}
	return pages;
}

uint64_t BuildHash() {
	return CLodCache::ComputeBuildConfigHash(kKey.sourceIdentifier); // the pack takes current entries only
}

bool SaveEntry() {
	const std::vector<std::vector<std::byte>> pages = Pages();
	ClusterLODPrebuiltData data;
	data.groups.resize(kPages);
	data.trianglePageCount = kPages;
	data.voxelPageBase = kPages;
	return CLodCache::Save(kKey, BuildHash(), data, ClusterLODCacheBuildPayload{ .meshPageBlobs = &pages });
}

std::shared_ptr<clod::CLodMeshDiskSource> Source(const CLodCache::CacheData& entry) {
	auto source = std::make_shared<clod::CLodMeshDiskSource>();
	source->cacheSource = entry.prebuiltData.cacheSource;
	source->resolvedContainerPath = CLodCache::BuildCacheLookup(kKey, BuildHash()).containerPath;
	source->pageDiskLocators = entry.prebuiltData.pageDiskLocators;
	return source;
}

int Damage(bool packed) {
	if (!SaveEntry()) return Broken("the entry is saved");
	const auto entry = CLodCache::TryLoad(kKey, BuildHash());
	if (!entry || entry->prebuiltData.pageDiskLocators.size() != kPages) return Broken("the saved entry loads with a locator per page");
	{
		std::fstream file(fs::path(CLodCache::BuildCacheLookup(kKey, BuildHash()).containerPath), std::ios::binary | std::ios::in | std::ios::out);
		const auto at = static_cast<std::streamoff>(entry->prebuiltData.pageDiskLocators[kDamaged].blobOffset + 2345u);
		file.seekg(at);
		char byte = 0;
		file.read(&byte, 1);
		byte = static_cast<char>(byte ^ 0x10);
		file.seekp(at);
		file.write(&byte, 1);
		file.flush();
		if (!file.good()) return Broken("a byte of the container is changed");
	}
	if (packed) {
		std::string summary;
		CachePack::BuildOptions options;
		options.removeLooseFiles = true;
		if (!CachePack::Build(summary, options)) return Broken("the pack is built");
		if (fs::exists(CLodCache::BuildCacheLookup(kKey, BuildHash()).metadataPath)) return Broken("the pack is the only copy");
	}
	return kPass;
}

int Stream() {
	const auto entry = CLodCache::TryLoad(kKey, BuildHash());
	if (!entry) return Broken("the damaged entry loads: only reading its pages shows the damage");
	std::vector<bool> expected(kPages, true);
	expected[kDamaged] = false;
	if (Read(Source(*entry), true) != expected) return Broken("only the group with the damaged page fails (mapped views)");
	if (Read(Source(*entry), false) != expected) return Broken("only the group with the damaged page fails (copies)");
	if (!CLodCache::TryLoad(kKey, BuildHash())) return Broken("the run that found the damage keeps the entry");
	return kPass;
}

int Import() {
	if (CLodCache::TryLoad(kKey, BuildHash())) {
		std::puts("BUG clodbuild-F2: expected the entry with the damaged page to be a miss for the next run, it loads");
		return kBug;
	}
	if (!SaveEntry()) {
		std::puts("BUG clodbuild-F2: expected the rebuilt entry to replace the damaged one, Save refused");
		return kBug;
	}
	return kPass;
}

int Later() {
	const auto entry = CLodCache::TryLoad(kKey, BuildHash());
	if (!entry || Read(Source(*entry), true) != std::vector<bool>(kPages, true)) {
		std::printf("BUG clodbuild-F2: expected the rebuilt entry to load with whole pages, it %s\n", entry ? "has a page that fails" : "is still a miss");
		return kBug;
	}
	return kPass;
}

int Step(std::string_view step, const fs::path& root, bool packed) {
	_putenv_s("ORGCLOD_CACHE_PACK", packed ? "1" : "0");
	if (!SetCacheRootPath(root)) return Broken("the cache root is still to choose");
	InstallHost();
	if (step == "damage") return Damage(packed);
	if (step == "stream") return Stream();
	if (step == "import") return Import();
	return Later();
}

int Run(const char* self) {
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	int result = kPass;
	for (const bool packed : { false, true }) {
		std::error_code ec;
		const fs::path root = fs::temp_directory_path(ec) / ("r7_clodbuild_f2_" + std::to_string(stamp) + (packed ? "_packed" : "_loose"));
		fs::create_directories(root, ec);
		const std::string quotedSelf = '"' + std::string(self) + '"', quotedRoot = '"' + root.string() + '"';
		for (const char* const step : { "damage", "stream", "import", "later" }) {
			const auto code = _spawnl(_P_WAIT, self, quotedSelf.c_str(), step, quotedRoot.c_str(), packed ? "packed" : "loose", nullptr);
			if (code != kPass) {
				std::printf("%s, step %s: exit code %d\n", packed ? "packed" : "loose", step, static_cast<int>(code));
				result = (std::max)(result, code == kBug ? kBug : kBroken);
				break;
			}
		}
		fs::remove_all(root, ec);
	}
	if (result == kPass) std::puts("PASS clodbuild-F2");
	return result;
}

} // namespace

int main(int argc, char** argv) {
	int result = kBroken;
	try {
		char self[4096]{};
		char* path = nullptr;
		if (_get_pgmptr(&path) != 0 || path == nullptr || strcpy_s(self, path) != 0) return Broken("the test knows its own path");
		result = argc == 4 ? Step(argv[1], argv[2], std::string_view(argv[3]) == "packed") : Run(self);
	} catch (const std::exception& error) {
		std::printf("CONTROL FAILED: unexpected exception: %s\n", error.what());
	}
	std::fflush(stdout);
	return result;
}
