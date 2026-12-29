// Review 2026-12-26, area clodrt: CLod's streaming residency on the CPU, over the real CLodStreamingSystem, PagePool and
// CLodGeometryStore. The device is WARP and gets no command list: it only backs the buffers and timelines those classes own.
//   F1  a mesh removed and added again while its pinned coarsest group loads must still get that group
//   F2  a mesh removed while a group waits for its upload fence must give the group's pages back
//   F4  the streaming domain snapshot must hold every active range, a hierarchy root's portal parts included
//   F5  the store must name the same edges from both ends, whichever branches are drawn, for a mesh without forks
//   grow  the page pool grows over all its buffers: no page moves, no two pages share bytes, and a full pool says so
// The argument names the one to run. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <OpenRenderGraph/Runtime.h>
#include <Render/Runtime/ITaskService.h>
#include <Render/Runtime/ScopedActiveGraphServices.h>
#include <Render/Runtime/UploadPolicyServiceAccess.h>
#include <Render/Runtime/IUploadPolicyService.h>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>

#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#include "VirtualGeometry/Streaming/CLodUploadStream.h"

#include "FakeSlabMemory.h"
#include "Managers/Singletons/DeletionManager.h"

// The streaming service's steps are private and normally run on its worker. An explicit instantiation may name private
// members, so the test calls the real ones, in the order RunStreamingServiceWork does.
template <class Tag, typename Tag::type Member>
struct ClodrtExpose {
	friend typename Tag::type Get(Tag) { return Member; }
};

#define CLODRT_EXPOSE(tag, member, ...)      \
	struct tag {                             \
		using type = __VA_ARGS__;            \
		friend type Get(tag);                \
	};                                       \
	template struct ClodrtExpose<tag, &org::clod::CLodStreamingSystem::member>

using ClodrtSystem = org::clod::CLodStreamingSystem;
using ClodrtGroupPages = std::unordered_map<uint32_t, std::vector<uint32_t>>;
using ClodrtGroupFences = std::unordered_map<uint32_t, uint64_t>;

CLODRT_EXPOSE(ClodrtProcessEvents, ProcessStreamingDomainEvents, void (ClodrtSystem::*)());
CLODRT_EXPOSE(ClodrtMarkDiskIo, MarkStreamingRequestDiskIo, void (ClodrtSystem::*)(uint32_t));
CLODRT_EXPOSE(ClodrtApplyCompletions, ApplyDiskStreamingCompletions, void (ClodrtSystem::*)(org::clod::ICLodGeometryStorage*));
CLODRT_EXPOSE(ClodrtCommitPromotions, CommitPendingResidencyPromotions, void (ClodrtSystem::*)(org::clod::ICLodGeometryStorage*));
CLODRT_EXPOSE(ClodrtIsResident, IsGroupResident, bool (ClodrtSystem::*)(uint32_t) const);
CLODRT_EXPOSE(ClodrtUploadStream, m_uploadStream, std::unique_ptr<org::clod::CLodUploadStream> ClodrtSystem::*);
CLODRT_EXPOSE(ClodrtOwnedPages, m_groupOwnedPages, ClodrtGroupPages ClodrtSystem::*);
CLODRT_EXPOSE(ClodrtPendingCommits, m_pendingResidencyCommitGroups, std::unordered_set<uint32_t> ClodrtSystem::*);
CLODRT_EXPOSE(ClodrtPendingFences, m_pendingResidencyUploadFenceByGroup, ClodrtGroupFences ClodrtSystem::*);

namespace {

namespace clod = org::clod;
namespace modules = org::modules;
using namespace org::clod; // the hierarchy and page types

constexpr int kPass = 0, kBug = 1, kBroken = 2;

// ---- The host (as RenderingModuleHostTests.cpp and GraphJobTests.cpp make theirs).

class InlineTaskService final : public org::runtime::ITaskService {
	struct Scope final : org::runtime::ITaskScope {
		void Cancel() noexcept override {}
		void Wait() override {}
		void CancelAndWait() override {}
		bool Idle() const noexcept override { return true; }
	};

public:
	void ParallelFor(std::string_view, size_t count, std::function<void(size_t)> func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	void ParallelForLimited(std::string_view, size_t count, size_t, std::function<void(size_t)> func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	std::shared_ptr<org::runtime::ITaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(); }
	bool Submit(const std::shared_ptr<org::runtime::ITaskScope>&, org::runtime::TaskPriority, std::string_view, std::function<void()>&& func) override {
		func();
		return true;
	}
	bool ScheduleAfter(const std::shared_ptr<org::runtime::ITaskScope>&, std::chrono::steady_clock::duration delay, org::runtime::TaskPriority,
		std::string_view, std::function<void()>&& func) override {
		std::this_thread::sleep_for(delay);
		func();
		return true;
	}
};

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

// No scheduler: the streaming service never starts, and the test runs its steps.
class NoTasks final : public clod::ICLodTaskRunner {
public:
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return nullptr; }
	bool Submit(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskLane, clod::CLodTaskKind, std::string_view, clod::CLodTask) override { return false; }
	bool SubmitBlockingIo(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskKind, std::string_view, clod::CLodTask, clod::CLodTaskLane,
		clod::CLodTask) override {
		return false;
	}
	void ParallelFor(std::string_view, size_t, const std::function<void(size_t)>&) override {}
	uint32_t BlockingThreadCount() const noexcept override { return 0; }
};

class NoPublishedState final : public clod::ICLodPublishedState {
public:
	std::shared_ptr<clod::ICLodNonResidentBitsBinding> BindNonResidentBits(std::shared_ptr<org::Buffer>) const override { return nullptr; }
	void DeclareCullingInputs(org::RenderPassBuilder&, const clod::CLodPhase&, bool) const override {}
};

void InstallHost(rhi::Device device) {
	static NoPipelines pipelines;
	static modules::DefaultModuleHost host;
	host.Provide<modules::IModulePipelineService>(&pipelines);
	clod::CLodHostServices services;
	services.moduleHost = &host;
	services.frameSource = std::make_shared<NoFrames>();
	services.taskRunner = std::make_shared<NoTasks>();
	services.device = [device] { return device; };
	services.publishedState = std::make_shared<NoPublishedState>();
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

// ---- Geometry storage whose disk reads finish when the test says so.

constexpr uint32_t kPageBytes = 1000; // Fits every page size class.

struct FakeMesh {
	uint32_t groupsBase = 0;
	uint32_t groupCount = 0;
};

class FakeStorage final : public clod::ICLodGeometryStorage {
public:
	explicit FakeStorage(std::vector<FakeMesh> meshes) : m_meshes(std::move(meshes)) {
		clod::PagePool::Config config;
		config.streamingBytes = config.slabSize;
		config.pinnedBytes = 16ull << 20u;
		config.debugName = "ClodrtPool";
		fakeslabs::Install(config);
		m_pool = std::make_unique<clod::PagePool>(config);
		// Memory comes with the service's ticks, which the test does not run.
		fakeslabs::GiveSlab(*m_pool, clod::PagePool::Role::Streaming, 0u);
		fakeslabs::GiveSlab(*m_pool, clod::PagePool::Role::Pinned, 0u);
	}

	std::vector<clod::CLodStreamingDomainEvent> events;
	std::vector<clod::CLodDiskStreamingCompletion> completions;

	void SetActive(uint32_t groupsBase, bool active, bool pinFirstGroup) {
		clod::CLodStreamingDomainEvent event;
		event.kind = active ? clod::CLodStreamingDomainEventKind::ActiveRangeAdded : clod::CLodStreamingDomainEventKind::ActiveRangeRemoved;
		event.groupsBase = groupsBase;
		event.groupCount = MeshOf(groupsBase)->groupCount;
		event.maxTraversalDepth = 1;
		if (pinFirstGroup) event.baseRanges.push_back({ .groupsBase = groupsBase, .groupCount = 1u, .branches = 3u });
		events.push_back(std::move(event));
	}

	// The read of a group's one page finished. ReusedExistingPages is the payload kind that carries no bytes, which spares the
	// test a real page: the residency state machine treats it as any other successful read.
	void FinishRead(uint32_t group) {
		clod::CLodDiskStreamingCompletion completion;
		completion.groupGlobalIndex = group;
		completion.groupsBase = MeshOf(group)->groupsBase;
		completion.success = true;
		completion.payloadKind = clod::CLodDiskStreamingPayloadKind::ReusedExistingPages;
		completion.meshPageIndices = { group - completion.groupsBase };
		completion.mappedPageBlobSizes = { kPageBytes };
		completions.push_back(std::move(completion));
	}

	void GetCLodStreamingDomainSnapshot(clod::CLodStreamingDomainSnapshot& snapshot) const override { snapshot = {}; }
	void DrainCLodStreamingDomainEvents(std::vector<clod::CLodStreamingDomainEvent>& out, uint64_t& generation) override {
		out = std::exchange(events, {});
		generation = ++m_generation;
	}
	void GetCLodParentGroups(uint32_t, std::vector<uint32_t>& out) const override { out.clear(); }
	void GetCLodChildGroups(uint32_t, std::vector<uint32_t>& out) const override { out.clear(); }
	void SetCLodActiveBranches(uint32_t) override {}
	clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const override { return {}; }
	void ProcessCLodDiskStreamingIO() override {}
	void DrainCompletedCLodDiskStreamingGroups(std::vector<clod::CLodDiskStreamingCompletion>& out) override { out = std::exchange(completions, {}); }
	bool EvictCLodGroupResidency(uint32_t, bool) override { return true; }
	bool CommitCLodGroupResidency(uint32_t, const ClusterLODGroupChunk&, std::span<const uint32_t>, std::span<const GroupPageMapEntry>,
		std::span<const clod::PagePool::PageAllocation>, uint64_t) override {
		return true;
	}
	uint32_t QueueCLodGroupDiskIOBatch(const std::vector<clod::CLodGroupDiskIOBatchRequest>& requests, std::vector<bool>* queued) override {
		if (queued) queued->assign(requests.size(), true);
		return static_cast<uint32_t>(requests.size());
	}
	// As the disk streaming pipeline's QueueBatch: a group already in flight counts as queued, and stays one read.
	bool QueueCLodGroupDiskIO(uint32_t, const std::vector<bool>&, const std::vector<uint32_t>&, uint32_t, const CLodCache::GroupPayloadLayoutMetadata*) override {
		return true;
	}
	bool TryGetCLodGroupPayloadLayout(uint32_t, CLodCache::GroupPayloadLayoutMetadata&, std::string*) override { return false; }
	bool IsCLodGpuDirectReadEnabled() const override { return false; }
	std::pair<std::size_t, std::size_t> GetPendingCLodGpuReadCounts() const override { return { 0u, 0u }; }
	bool LaunchPendingCLodGpuReads(org::modules::FileReadFencePoint) override { return false; }
	void InvalidateCLodDiskStreamingPipeline() override {}
	clod::CLodGroupStreamingInfo GetCLodGroupStreamingInfo(uint32_t group) const override {
		clod::CLodGroupStreamingInfo info;
		const FakeMesh* mesh = MeshOf(group);
		if (!mesh) return info;
		info.groupsBase = mesh->groupsBase;
		info.pageCount = 1;
		info.group.pageCount = 1;
		info.meshPageIndices = { group - mesh->groupsBase };
		info.meshPageBlobSizes = { kPageBytes };
		info.valid = true;
		return info;
	}
	clod::PagePool* GetCLodPagePool() const override { return m_pool.get(); }
	void SetCLodStreamingUploadFunction(clod::PagePool::UploadFn) override {}
	void SetCLodStreamingWakeFunction(std::function<void()>) override {}
	std::shared_ptr<clod::ICLodResidencyPublisher> GetCLodResidencyStorages() const override { return nullptr; }

private:
	const FakeMesh* MeshOf(uint32_t group) const {
		for (const FakeMesh& mesh : m_meshes) {
			if (group >= mesh.groupsBase && group < mesh.groupsBase + mesh.groupCount) return &mesh;
		}
		return nullptr;
	}

	std::vector<FakeMesh> m_meshes;
	std::unique_ptr<clod::PagePool> m_pool;
	uint64_t m_generation = 0;
};

// One streaming system over the storage, stepped by the test.
class Streaming {
public:
	explicit Streaming(std::vector<FakeMesh> meshes) : storage(std::move(meshes)) { system.SetGeometryStorage(&storage); }

	void ProcessEvents() {
		(system.*Get(ClodrtProcessEvents{}))();
		// Made in AttachGraph otherwise. Nothing is uploaded through it here.
		auto& stream = system.*Get(ClodrtUploadStream{});
		if (!stream) stream = std::make_unique<clod::CLodUploadStream>();
	}
	// Admission's last step for a group that is not pinned: its read is in flight.
	void RequestGroup(uint32_t group) { (system.*Get(ClodrtMarkDiskIo{}))(group); }
	void FinishRead(uint32_t group) {
		storage.FinishRead(group);
		(system.*Get(ClodrtApplyCompletions{}))(&storage);
	}
	// The upload batches of every group that waits for one completed (timelines start at 0), then the promotions.
	void FinishUploads() {
		for (const uint32_t group : system.*Get(ClodrtPendingCommits{})) (system.*Get(ClodrtPendingFences{}))[group] = 0u;
		Commit();
	}
	void Commit() { (system.*Get(ClodrtCommitPromotions{}))(&storage); }
	// Service ticks in which nothing new arrives.
	void Settle() {
		for (int tick = 0; tick < 8; ++tick) {
			ProcessEvents();
			(system.*Get(ClodrtApplyCompletions{}))(&storage);
			FinishUploads();
		}
	}
	bool Resident(uint32_t group) const { return (system.*Get(ClodrtIsResident{}))(group); }
	bool OwnsPages(uint32_t group) const { return (system.*Get(ClodrtOwnedPages{})).contains(group); }

	FakeStorage storage;
	clod::CLodStreamingSystem system;
};

// ---- F1

int TestReaddWhileLoading() {
	constexpr uint32_t kMesh = 64;
	{
		Streaming control({ { kMesh, 1 } });
		control.storage.SetActive(kMesh, true, true);
		control.ProcessEvents();
		if (control.Resident(kMesh)) {
			std::puts("CONTROL broken: the coarsest group is resident before its read");
			return kBroken;
		}
		control.FinishRead(kMesh);
		control.FinishUploads();
		if (!control.Resident(kMesh)) {
			std::puts("CONTROL broken: a coarsest group whose read and upload finished is not resident");
			return kBroken;
		}
	}
	std::puts("CONTROL ok");

	Streaming streaming({ { kMesh, 1 } });
	streaming.storage.SetActive(kMesh, true, true);
	streaming.ProcessEvents();
	// The mesh's only instance goes and comes back while the read is in flight.
	streaming.storage.SetActive(kMesh, false, true);
	streaming.ProcessEvents();
	streaming.storage.SetActive(kMesh, true, true);
	streaming.ProcessEvents();
	streaming.FinishRead(kMesh);
	streaming.FinishUploads();
	streaming.Settle();
	if (!streaming.Resident(kMesh)) {
		std::puts("BUG clodrt-F1: expected the active mesh's coarsest group resident after its read and upload, as without the removal, got not resident");
		return kBug;
	}
	std::puts("PASS clodrt-F1");
	return kPass;
}

// ---- F2

int TestRemoveWhileUploading() {
	constexpr uint32_t kKept = 64, kRemoved = 66; // Two meshes of two groups; the second group of each is loaded.
	Streaming streaming({ { kKept, 2 }, { kRemoved, 2 } });
	streaming.storage.SetActive(kKept, true, false);
	streaming.storage.SetActive(kRemoved, true, false);
	streaming.ProcessEvents();
	for (const uint32_t group : { kKept + 1u, kRemoved + 1u }) {
		streaming.RequestGroup(group);
		streaming.FinishRead(group);
	}
	const bool bothOwn = streaming.OwnsPages(kKept + 1u) && streaming.OwnsPages(kRemoved + 1u);
	streaming.storage.SetActive(kRemoved, false, false);
	streaming.ProcessEvents();
	streaming.FinishUploads();
	if (!bothOwn || !streaming.Resident(kKept + 1u)) {
		std::printf("CONTROL broken: both groups own pages after their reads %d, the kept mesh's group is resident %d\n", bothOwn, streaming.Resident(kKept + 1u));
		return kBroken;
	}
	std::puts("CONTROL ok");

	streaming.Settle();
	const bool leaked = streaming.OwnsPages(kRemoved + 1u);

	// The mesh comes back and the group is asked for again.
	streaming.storage.SetActive(kRemoved, true, false);
	streaming.ProcessEvents();
	streaming.RequestGroup(kRemoved + 1u);
	streaming.FinishRead(kRemoved + 1u);
	streaming.FinishUploads();
	streaming.Settle();
	const bool reloaded = streaming.Resident(kRemoved + 1u);
	if (leaked || !reloaded) {
		std::printf("BUG clodrt-F2: expected the removed mesh's group to own no pages and to load again after the mesh returns, got owns pages %d, loads again %d\n",
			leaked, reloaded);
		return kBug;
	}
	std::puts("PASS clodrt-F2");
	return kPass;
}

// ---- F4

// Groups of one segment each, every one refining into the one before it.
std::shared_ptr<clod::CLodMeshAsset> ChainAsset(uint32_t groupCount) {
	ClusterLODPrebuiltData data;
	for (uint32_t g = 0; g < groupCount; ++g) {
		ClusterLODGroup group{};
		group.bounds.radius = 1.0f;
		group.firstSegment = g;
		group.segmentCount = 1;
		group.meshletCount = 1;
		group.parentGroupId = -1;
		data.groups.push_back(group);
		ClusterLODGroupSegment segment{};
		segment.refinedGroup = static_cast<int32_t>(g) - 1;
		segment.meshletCount = 1;
		data.segments.push_back(segment);
	}
	data.groupChunks.resize(groupCount);
	ClusterLODNode node{};
	node.range.kind = CLOD_NODE_SEGMENT_LEAF;
	data.nodes = { node };
	data.lodNodeRanges = { { 0u, 1u } };
	data.lodLevelRoots = { 0u };
	data.maxDepth = 1;
	return std::make_shared<clod::CLodMeshAsset>(std::optional<ClusterLODPrebuiltData>(std::move(data)));
}

std::shared_ptr<clod::CLodMeshAsset> OneGroupAsset() { return ChainAsset(1); }

bool Holds(const clod::CLodStreamingDomainSnapshot& snapshot, const clod::CLodStreamingDomainEvent& range) {
	return std::any_of(snapshot.activeRanges.begin(), snapshot.activeRanges.end(), [&](const clod::CLodActiveGroupRange& active) {
		return active.groupsBase == range.groupsBase && active.groupCount == range.groupCount;
	});
}

int TestPortalPartSnapshot() {
	clod::CLodGeometryStore store;
	const auto part = OneGroupAsset(), root = OneGroupAsset();
	{
		std::lock_guard lock(store.AuthoringMutex());
		clod::CLodMeshRegistration partRegistration;
		partRegistration.asset = part;
		partRegistration.meshIdentity = 1;
		clod::CLodMeshRegistration rootRegistration;
		rootRegistration.asset = root;
		rootRegistration.meshIdentity = 2;
		rootRegistration.portalParts = { part.get() };
		if (!store.RegisterMesh(partRegistration) || !store.RegisterMesh(rootRegistration)) {
			std::puts("CONTROL broken: the store refused a mesh");
			return kBroken;
		}
	}
	std::vector<clod::CLodStreamingDomainEvent> events;
	uint64_t generation = 0;
	store.DrainCLodStreamingDomainEvents(events, generation);

	clod::CLodStaticTemplateDesc desc;
	desc.asset = root.get();
	const auto templates = store.CreateStaticTemplates({ &desc, 1 });
	store.DrainCLodStreamingDomainEvents(events, generation);
	// The store's own events say what is active: the root's range first, then its part's, and none was removed.
	std::vector<clod::CLodStreamingDomainEvent> added;
	for (const auto& event : events) {
		if (event.kind == clod::CLodStreamingDomainEventKind::ActiveRangeAdded) added.push_back(event);
	}
	clod::CLodStreamingDomainSnapshot snapshot;
	store.GetCLodStreamingDomainSnapshot(snapshot);
	if (templates.size() != 1 || !templates[0].valid || added.size() != 2 || !Holds(snapshot, added[0])) {
		std::printf("CONTROL broken: templates %zu, ranges the store reported active %zu, the root's range is in the snapshot %d\n", templates.size(), added.size(),
			!added.empty() && Holds(snapshot, added[0]));
		return kBroken;
	}
	std::puts("CONTROL ok");
	if (!Holds(snapshot, added[1])) {
		std::printf("BUG clodrt-F4: expected both ranges the store reported active in its snapshot, got %zu, without the portal part's [%u, +%u)\n",
			snapshot.activeRanges.size(), added[1].groupsBase, added[1].groupCount);
		return kBug;
	}

	// A mesh drawn by an instance of its own instead of a template: the same ranges, for as long as something draws it.
	const auto draw = [&](uint32_t row) { return store.TrackInstance(row, root.get(), store.ActivateMesh(root.get()).wasInactive); };
	if (!draw(1u)) return kBroken;
	store.UntrackInstance(templates[0].meshTemplateIndex);
	store.GetCLodStreamingDomainSnapshot(snapshot);
	const bool held = Holds(snapshot, added[0]) && Holds(snapshot, added[1]);
	store.UntrackInstance(1u);
	store.GetCLodStreamingDomainSnapshot(snapshot);
	const bool released = !Holds(snapshot, added[0]) && !Holds(snapshot, added[1]);
	const bool again = draw(2u);
	store.GetCLodStreamingDomainSnapshot(snapshot);
	if (!held || !released || !again || !Holds(snapshot, added[0]) || !Holds(snapshot, added[1])) {
		std::printf("BUG clodrt-F4: an instance keeps the root's and its part's ranges active: %d, their end releases both: %d, and another brings them back: %d\n",
			held, released, again && Holds(snapshot, added[1]));
		return kBug;
	}
	std::puts("PASS clodrt-F4");
	return kPass;
}

// ---- F5

int TestRelatedGroups() {
	constexpr uint32_t kGroups = 3;
	clod::CLodGeometryStore store;
	const auto asset = ChainAsset(kGroups);
	{
		std::lock_guard lock(store.AuthoringMutex());
		clod::CLodMeshRegistration registration;
		registration.asset = asset;
		registration.meshIdentity = 1;
		if (!store.RegisterMesh(registration)) {
			std::puts("CONTROL broken: the store refused the mesh");
			return kBroken;
		}
	}
	clod::CLodStaticTemplateDesc desc;
	desc.asset = asset.get();
	store.CreateStaticTemplates({ &desc, 1 });
	std::vector<clod::CLodStreamingDomainEvent> events;
	uint64_t generation = 0;
	store.DrainCLodStreamingDomainEvents(events, generation);
	const auto range = std::ranges::find(events, clod::CLodStreamingDomainEventKind::ActiveRangeAdded, &clod::CLodStreamingDomainEvent::kind);
	if (range == events.end() || range->groupCount != kGroups) {
		std::puts("CONTROL broken: the mesh's groups are not active");
		return kBroken;
	}
	std::puts("CONTROL ok");
	for (const uint32_t branches : { CLOD_BRANCH_TRIANGLE, CLOD_BRANCH_VOXEL, CLOD_BRANCH_ALL }) {
		store.SetCLodActiveBranches(branches);
		for (uint32_t g = 0; g < kGroups; ++g) {
			std::vector<uint32_t> parents, children;
			store.GetCLodParentGroups(range->groupsBase + g, parents);
			store.GetCLodChildGroups(range->groupsBase + g, children);
			const std::vector<uint32_t> coarser = g + 1u < kGroups ? std::vector{ range->groupsBase + g + 1u } : std::vector<uint32_t>{};
			const std::vector<uint32_t> finer = g > 0u ? std::vector{ range->groupsBase + g - 1u } : std::vector<uint32_t>{};
			if (parents != coarser || children != finer) {
				std::printf("BUG clodrt-F5: with branches %u, group %u has %zu parents (expected %zu) and %zu children (expected %zu)\n", branches, g, parents.size(),
					coarser.size(), children.size(), finer.size());
				return kBug;
			}
		}
	}
	std::puts("PASS clodrt-F5");
	return kPass;
}

// The real memory, on the device: slabs come as pages are asked for, up to the limits, and go when they are empty.
int TestPoolGrowth() {
	constexpr uint64_t kMiB = 1ull << 20u;
	using Role = clod::PagePool::Role;
	clod::PagePool::Config config;
	config.slabSize = config.pinnedSlabSize = kMiB;
	config.streamingBytes = 6u * kMiB;
	config.pinnedBytes = 4u * kMiB;
	config.bufferBytes = 4u * kMiB; // two for streaming, one for pinned pages
	config.settleTicks = 4u;
	config.quietTicks = 2u;
	config.debugName = "ClodrtGrowingPool";
	clod::PagePool pool(config);
	const auto fail = [](const char* what, uint32_t page) {
		std::printf("BUG clodrt-grow: %s (page %u)\n", what, page);
		return kBug;
	};
	if (pool.GetBufferCount() != 3u || pool.GetGeneralSlabBytes() + pool.GetPinnedSlabBytes() != 0u) return fail("memory before a page needs it", 0u);
	std::set<uint32_t> pages;
	std::set<std::pair<uint32_t, uint64_t>> used; // 4 KiB steps by buffer
	const auto take = [&](Role role, uint32_t classIndex) -> uint32_t {
		const uint32_t page = pool.TakePage(role, classIndex);
		if (page == clod::PagePool::kNoPage) return page;
		const uint32_t address = pool.GetPageAddress(page), size = pool.GetPageSize(page);
		const uint32_t buffer = address >> clod::PagePool::kPageAddressOffsetBits;
		const uint64_t offset = uint64_t{ address & ((1u << clod::PagePool::kPageAddressOffsetBits) - 1u) } << clod::PagePool::kPageAddressStepShift;
		if (address == 0u || offset != pool.GetPageByteOffset(page) || pool.GetBuffer(buffer) != pool.GetPageBuffer(page)) throw std::runtime_error("an address names another place");
		if (!pages.insert(page).second || offset + size > pool.GetPageBuffer(page)->GetSize()) throw std::runtime_error("a page twice, or past the end");
		for (uint64_t step = offset; step < offset + size; step += 4096u)
			if (!used.emplace(buffer, step).second) throw std::runtime_error("bytes of another page");
		return page;
	};
	uint32_t waits = 0u;
	const auto fill = [&](Role role, uint32_t classIndex, uint32_t ticks) {
		uint32_t taken = 0u;
		for (uint32_t tick = 0u; tick < ticks; ++tick) {
			while (take(role, classIndex) != clod::PagePool::kNoPage) ++taken;
			pool.Want(role, classIndex, pool.GetClassPageSize(classIndex));
			pool.Update({});
			++waits;
			fakeslabs::Settle(pool);
		}
		return taken;
	};
	// The first page of the first slab is left out: address 0.
	if (const uint32_t taken = fill(Role::Streaming, 4u, 20u); taken != 6u * 16u - 1u) return fail("the streaming limit is not reached, or passed", taken);
	if (const uint32_t taken = fill(Role::Pinned, 0u, 20u); taken != 4u * 256u) return fail("the pinned limit is not reached, or passed", taken);
	if (pool.CanGrow() || pool.GetGeneralSlabBytes() != 6u * kMiB || pool.GetPinnedSlabBytes() != 4u * kMiB) return fail("a full pool still grows", 0u);
	for (const uint32_t page : pages) pool.GivePage(page);
	for (uint32_t tick = 0u; tick < 40u; ++tick) {
		pool.Update({ .seconds = 1.0 + tick });
		org::DeletionManager::GetInstance().DrainAll(); // what frames do, once the queues are past them
		fakeslabs::Settle(pool);
	}
	if (pool.GetGeneralSlabBytes() + pool.GetPinnedSlabBytes() != 0u) return fail("an empty pool keeps memory", 0u);
	for (const uint32_t page : pages) if (pool.GetPageAddress(page) != 0u) return fail("a page without memory has an address", page);
	std::printf("PASS clodrt-grow: %zu pages\n", pages.size());
	return kPass;
}

// Sixteen times the pages in the same slabs: opening, closing and choosing a slab cost the same.
int TestPoolCost() {
	using Role = clod::PagePool::Role;
	const auto measure = [](uint32_t scale, uint32_t& pages) {
		clod::PagePool::Config config;
		for (uint32_t& size : config.pageSizes) size *= scale;
		config.streamingBytes = 2304ull << 20u;
		config.pinnedSlabSize = 8u << 20u;
		config.pinnedBytes = 1024ull << 20u;
		config.debugName = "ClodrtCostPool";
		fakeslabs::Install(config, false);
		clod::PagePool pool(config);
		std::vector<uint32_t> taken;
		for (uint32_t classIndex = 0u; classIndex < clod::PagePool::kPageSizeClassCount; ++classIndex) {
			pool.Want(Role::Streaming, classIndex, 20ull * config.slabSize); // seven times 20 of 144 slabs
			pool.Want(Role::Pinned, classIndex, 18ull * config.pinnedSlabSize);
		}
		pool.Update({});
		fakeslabs::Settle(pool);
		pool.Update({});
		for (const Role role : { Role::Streaming, Role::Pinned })
			for (uint32_t classIndex = 0u; classIndex < clod::PagePool::kPageSizeClassCount; ++classIndex)
				for (uint32_t page; (page = pool.TakePage(role, classIndex)) != clod::PagePool::kNoPage;) taken.push_back(page);
		pages = static_cast<uint32_t>(taken.size());
		double best = 1e9;
		for (uint32_t round = 0; round < 9u; ++round) {
			const auto start = std::chrono::steady_clock::now();
			for (uint32_t step = 0; step < 1000u; ++step) {
				pool.Update({});
				(void)pool.MoveSlabTo(step % clod::PagePool::kPageSizeClassCount); // looks at every slab: none has anything to spare
			}
			best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
		}
		return best; // us per tick
	};
	uint32_t few = 0u, many = 0u;
	const double fewUs = measure(16u, few), manyUs = measure(1u, many);
	std::printf("a tick and a choice: %.2f us with %u pages, %.2f us with %u\n", fewUs, few, manyUs, many);
	if (many < 10u * few) {
		std::puts("CONTROL broken: not ten times the pages");
		return kBroken;
	}
	if (manyUs > 2.0 * fewUs) {
		std::puts("BUG clodrt-cost: the pool's cost follows its pages");
		return kBug;
	}
	std::puts("PASS clodrt-cost");
	return kPass;
}

int Run(std::string_view id) {
	Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter> warp;
	rhi::DevicePtr device;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) {
		std::puts("no WARP adapter");
		return kBroken;
	}
	rhi::DeviceCreateInfo create{};
	create.backend = rhi::Backend::D3D12;
	create.nativeAdapter = warp.Get();
	create.framesInFlight = 2;
	if (rhi::Failed(rhi::CreateD3D12Device(create, device)) || !device) {
		std::puts("no WARP device");
		return kBroken;
	}
	auto runtime = org::Runtime::Create({ .device = device.Get(), .backend = rhi::Backend::D3D12, .tasks = std::make_shared<InlineTaskService>() });
	InstallHost(device.Get());
	const org::runtime::ScopedActiveGraphServices active(runtime->Uploads().get(), runtime->Descriptors().get());
	// As RendererLifecycle.cpp: a buffer that grows copies its old contents through the policy's upload service.
	const auto policy = org::runtime::CreateDefaultUploadPolicyService(runtime->Uploads());
	policy->Initialize();
	org::runtime::SetActiveUploadPolicyService(policy.get());
	struct Reset { ~Reset() { org::runtime::SetActiveUploadPolicyService(nullptr); } } reset;
	if (id == "F1") return TestReaddWhileLoading();
	if (id == "F2") return TestRemoveWhileUploading();
	if (id == "F4") return TestPortalPartSnapshot();
	if (id == "F5") return TestRelatedGroups();
	if (id == "grow") return TestPoolGrowth();
	if (id == "cost") return TestPoolCost();
	std::puts("usage: Regression_clodrt_streaming F1|F2|F4|F5|grow|cost");
	return kBroken;
}

} // namespace

int main(int argc, char** argv) {
	int result = kBroken;
	try {
		result = Run(argc > 1 ? argv[1] : "");
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
