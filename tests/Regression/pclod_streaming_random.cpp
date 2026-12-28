// Review 2026-12-26 round 4, area pclod: CLod's streaming over random requests, reads and mesh changes, against simple models.
//
//   pclod_streaming_random <property> [seed] [count]
//
//   residency   the real CLodStreamingSystem and PagePool with a storage whose reads, failures and upload fences come at random. A
//               model GPU applies the upload batches: a group it may draw has its parents, and its pages hold its own mesh pages
//   cancelled   the same, with frames that give their upload batches back or lose them on the submission thread
//   parents     both, with groups that several coarser ones refine into: resident only with all of them, and every surface drawn once
//   portals     the same, some without several parents, with merged roots whose link groups have portals into shared parts: what the GPU sees draws every surface once
//               at any cut, whichever parts are in, and enters a part only when it is in as far as the portal needs. A shadow page
//               drawn without a group is given to the redraw when the group comes in
//   lateparts   the same, with parts that are loaded when a view asks for them, at any time and some never: until then a group that is
//               never resident stands for the part, and what stands in for its portals is drawn
//   smallpool   a root and parts larger than the pool, looked at without moving: what is drawn comes to rest
//   lru         CLodPageLRU against a std::list
//   budget      AllocateProportionalBudget: bounds, quanta, sums, flags and shares
//   pagepool    PagePool's pages never overlap and keep their places while others come, go and change size
//
// The device is WARP and gets no command list: it only backs the buffers and timelines those classes own.
// Exit code: 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <memory>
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
#include <psapi.h>
#include <wrl/client.h>

#include <spdlog/spdlog.h>

#include <OpenRenderGraph/Runtime.h>
#include <Render/Runtime/ITaskService.h>
#include <Render/Runtime/IUploadPolicyService.h>
#include <Render/Runtime/ScopedActiveGraphServices.h>
#include <Render/Runtime/UploadPolicyServiceAccess.h>

#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Util/ProportionalBudgetAllocator.h>

#include "VirtualGeometry/Streaming/CLodPageLRU.h"
#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#include "VirtualGeometry/Streaming/CLodUploadStream.h"

// The streaming service's steps are private and normally run on its worker. An explicit instantiation may name private
// members, so the test calls the real ones (as clodrt_streaming_tests.cpp does).
template <class Tag, typename Tag::type Member>
struct PclodExpose {
	friend typename Tag::type Get(Tag) { return Member; }
};

#define PCLOD_EXPOSE(tag, member, ...)       \
	struct tag {                             \
		using type = __VA_ARGS__;            \
		friend type Get(tag);                \
	};                                       \
	template struct PclodExpose<tag, &org::clod::CLodStreamingSystem::member>

using PclodSystem = org::clod::CLodStreamingSystem;
using PclodBatchQueue = org::clod::BoundedSpscQueue<std::shared_ptr<org::clod::CLodUploadBatch>, 16>;
using PclodGroupPages = std::unordered_map<uint32_t, std::vector<uint32_t>>;
using PclodGroupKeys = std::unordered_map<uint32_t, std::vector<uint64_t>>;

PCLOD_EXPOSE(PclodServiceWork, RunStreamingServiceWork, void (PclodSystem::*)());
PCLOD_EXPOSE(PclodQueueLoad, QueueLoadRequestWithParents, uint32_t (PclodSystem::*)(const org::clod::CLodStreamingRequest&, uint32_t, uint64_t));
PCLOD_EXPOSE(PclodIsResident, IsGroupResident, bool (PclodSystem::*)(uint32_t) const);
PCLOD_EXPOSE(PclodInProgress, IsStreamingRequestInProgress, bool (PclodSystem::*)(uint32_t) const);
PCLOD_EXPOSE(PclodLruSize, TotalPageLruSize, uint32_t (PclodSystem::*)() const);
PCLOD_EXPOSE(PclodUploadStream, m_uploadStream, std::unique_ptr<org::clod::CLodUploadStream> PclodSystem::*);
PCLOD_EXPOSE(PclodUsedGroups, m_decodedUsedGroupsBatch, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodUsedGeneration, m_decodedUsedGroupsSampleGeneration, uint64_t PclodSystem::*);
PCLOD_EXPOSE(PclodBatches, m_uploadBatchQueue, PclodBatchQueue PclodSystem::*);
PCLOD_EXPOSE(PclodNextBatch, m_nextUploadBatchId, std::atomic<uint64_t> PclodSystem::*);
PCLOD_EXPOSE(PclodUploadFence, m_streamingUploadCompletionFenceHandle, rhi::Timeline PclodSystem::*);
PCLOD_EXPOSE(PclodResidencyBuffer, m_initialResidencyStorage, std::shared_ptr<org::Buffer> PclodSystem::*);
PCLOD_EXPOSE(PclodNonResidentBits, m_streamingNonResidentBitsCpu, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodInProgressCount, m_streamingRequestsInProgressCount, uint32_t PclodSystem::*);
PCLOD_EXPOSE(PclodOwnedPages, m_groupOwnedPages, PclodGroupPages PclodSystem::*);
PCLOD_EXPOSE(PclodOwnedKeys, m_groupOwnedMeshPageKeys, PclodGroupKeys PclodSystem::*);
PCLOD_EXPOSE(PclodPageKeys, m_pageOwnerMeshPageKey, std::vector<uint64_t> PclodSystem::*);
PCLOD_EXPOSE(PclodPageFetchers, m_pendingPageOwnerGroup, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodPendingCommits, m_pendingResidencyCommitGroups, std::unordered_set<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodReadInFlight, IsGroupReadInFlight, bool (PclodSystem::*)(uint32_t) const);
PCLOD_EXPOSE(PclodHeapIndices, m_pendingStreamingRequestHeapIndexByGroup, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodPageWaits, m_waitingForPagesRequestIndexByGroup, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodReady, m_readyStreamingCompletionsByGroup, std::unordered_map<uint32_t, org::clod::CLodDiskStreamingCompletion> PclodSystem::*);
PCLOD_EXPOSE(PclodReadyRetries, m_readyStreamingCompletionRetryGroups, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodReadyCredits, m_readyStreamingCompletionPageCreditWaitGroups, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodReadyWaitPages, m_readyStreamingCompletionWaitPageByGroup, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodReadyWaitParents, m_readyStreamingCompletionWaitParentByGroup, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodUnsealed, m_residencyGroupsAwaitingUploadFence, std::vector<uint32_t> PclodSystem::*);
PCLOD_EXPOSE(PclodCommitFences, m_pendingResidencyUploadFenceByGroup, std::unordered_map<uint32_t, uint64_t> PclodSystem::*);
PCLOD_EXPOSE(PclodPinnedGroups, m_groupsUsingPinnedStorage, std::unordered_set<uint32_t> PclodSystem::*);
#if CLOD_WITH_VIRTUAL_SHADOWS
PCLOD_EXPOSE(PclodRecordShadows, RecordVirtualShadowUpgradeDependencies, void (PclodSystem::*)(std::span<const org::vsm::VsmPredictedPage>));
PCLOD_EXPOSE(PclodReadyShadows, m_virtualShadowReadyFlagsByPhysicalPage, std::vector<uint8_t> PclodSystem::*);
#endif
PCLOD_EXPOSE(PclodRequestBudget, m_getStreamingCpuUploadBudgetRequests, std::function<int64_t()> PclodSystem::*);

namespace {

namespace clod = org::clod;
namespace modules = org::modules;
using namespace org::clod;

constexpr int kPass = 0, kBug = 1, kBroken = 2;
constexpr int kMaxFailures = 10;
constexpr double kSecondsPerProperty = 14.0; // stops early on a slow machine; the count reached is printed

struct Random {
	uint64_t state;
	explicit Random(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
	uint64_t Next() {
		state += 0x9E3779B97F4A7C15ull;
		uint64_t z = state;
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31u);
	}
	uint32_t Below(uint32_t n) { return n == 0u ? 0u : static_cast<uint32_t>(Next() % n); }
	uint32_t Range(uint32_t low, uint32_t high) { return low + Below(high - low + 1u); }
	bool Chance(uint32_t percent) { return Below(100u) < percent; }
};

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
	// The upload stream copies its pages' payloads through this one.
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

// ---- Geometry storage: meshes that are trees of groups, whose reads end when the test says so.

struct FakeMesh {
	uint32_t base = 0;
	uint32_t branching = 2;
	std::vector<uint32_t> pageSizes;               // by mesh page
	std::vector<std::vector<uint32_t>> groupPages; // by local group: mesh pages. Group 0 is the coarsest, always wanted.
	bool active = false;
	bool wanted = false;    // active, or will be once it is loaded
	uint32_t changedAt = 0; // the tick active last changed
	bool placed = true;     // drawn itself, not only through portals: its coarsest group is pinned
	struct Portal {
		uint32_t part = 0;         // the base of the mesh it enters
		float entryError = 0.0f;   // in that mesh
	};
	std::map<uint32_t, std::vector<Portal>> portals; // by local group: the link groups, which have no pages and no children
	std::set<uint32_t> tops;                         // link groups that nothing stands in for
	uint32_t standIn = 0;    // of a part that is loaded by name (PartNamed): the group that stands for it. 0: it was there from the start
	enum class Load : uint8_t { No, Asked, Done, Failed } load = Load::Done;
	uint32_t loadTicks = 0;  // until the load that was asked for ends
	uint32_t loadPriority = 0;
	bool failureTold = false; // the system has taken the event of the failure
	std::map<uint32_t, uint32_t> secondParents;      // by local group: another group whose clusters refine into it, before it in order
	uint32_t Count() const { return static_cast<uint32_t>(groupPages.size()); }
	bool Top(uint32_t local) const { return local == 0u || tops.contains(local); }
	std::vector<uint32_t> Parents(uint32_t local) const {
		if (Top(local)) return {};
		std::vector<uint32_t> parents{ (local - 1u) / branching };
		if (const auto second = secondParents.find(local); second != secondParents.end()) parents.push_back(second->second);
		return parents;
	}
	std::set<uint32_t> Ancestors(uint32_t local) const {
		std::set<uint32_t> all;
		for (const uint32_t parent : Parents(local)) {
			all.insert(parent);
			all.merge(Ancestors(parent));
		}
		return all;
	}
	// Of what stands in for the group. A parent comes before its children.
	float Error(uint32_t local) const { return Top(local) ? FLT_MAX : static_cast<float>(Count() - local); }
};

uint64_t PageKey(uint32_t base, uint32_t meshPage) { return uint64_t{ base } << 32u | meshPage; } // the streaming system's own

constexpr uint64_t kPageMark = 0x21454741502D4350ull; // follows the key at a page's start
constexpr size_t kMarkStep = 4096u;                   // every page starts on a multiple of this

// Where the model GPU finds a group's page.
struct MappedPage {
	const org::Resource* slab = nullptr;
	uint64_t offset = 0;
	uint32_t size = 0;
	uint64_t key = 0;
	bool operator==(const MappedPage&) const = default;
};
using PageMap = std::vector<MappedPage>;

class FakeStorage final : public clod::ICLodGeometryStorage {
public:
	struct Publisher final : clod::ICLodResidencyPublisher {
		void PublishStorage(uint32_t, std::shared_ptr<org::Buffer> bits) override { published = std::move(bits); }
		uint32_t RequestedCapacity() const noexcept override { return 0u; }
		void AttachProducer() noexcept override {}
		std::shared_ptr<org::Buffer> published;
	};

	FakeStorage(std::vector<FakeMesh> meshes, const clod::PagePool::Config& pool, uint64_t seed)
		: m_meshes(std::move(meshes)), m_pool(std::make_unique<clod::PagePool>(pool)), m_publisher(std::make_shared<Publisher>()), m_random(seed) {
		for (const FakeMesh& mesh : m_meshes) {
			if (mesh.standIn != 0u) PartEvent(clod::CLodStreamingDomainEventKind::PartNamed, mesh);
		}
	}
	void PartEvent(clod::CLodStreamingDomainEventKind kind, const FakeMesh& part) {
		clod::CLodStreamingDomainEvent event;
		event.kind = kind;
		event.groupsBase = part.standIn;
		event.groupCount = 1u;
		event.priority = part.loadPriority;
		if (kind == clod::CLodStreamingDomainEventKind::PartLoaded) event.baseRanges.push_back({ .groupsBase = part.base, .groupCount = 1u, .branches = 3u });
		m_events.push_back(std::move(event));
	}
	void RequestCLodPart(uint32_t standInGroup, uint32_t priority) override {
		const auto part = std::ranges::find(m_meshes, standInGroup, &FakeMesh::standIn);
		if (part == m_meshes.end()) {
			error = "a request for a part by its stand-in group, got group " + std::to_string(standInGroup);
			return;
		}
		if (part->failureTold) error = "no request for a part that failed, got one for group " + std::to_string(standInGroup);
		part->loadPriority = std::max(part->loadPriority, priority);
		if (part->load != FakeMesh::Load::No) return;
		part->load = FakeMesh::Load::Asked;
		part->loadTicks = m_random.Below(20u);
	}
	// As CLodGeometryStore: the part is in the roots' portals, and active with them, before its event.
	void ServiceCLodParts() override {
		for (FakeMesh& part : m_meshes) {
			if (part.load != FakeMesh::Load::Asked || part.loadTicks-- != 0u) continue;
			if (faults && m_random.Chance(10)) {
				part.load = FakeMesh::Load::Failed;
				PartEvent(clod::CLodStreamingDomainEventKind::PartFailed, part);
				continue;
			}
			part.load = FakeMesh::Load::Done;
			if (part.wanted) SetActive(part, true);
			PartEvent(clod::CLodStreamingDomainEventKind::PartLoaded, part);
		}
	}

	uint32_t admission = 8;
	uint32_t maxReadTicks = 4;
	bool faults = true;
	bool onlyFirstParents = false; // the fault that the controls look for: the system is told of one parent per group
	std::unordered_map<uint32_t, PageMap> maps; // what the last commit of each group said
	std::set<uint32_t> known;                   // the bases of the meshes that are there, by the events the system has taken
	std::string error;                          // a commit that makes no sense
	clod::PagePool::UploadFn uploadPageMap;     // the system's upload stream

	std::vector<FakeMesh>& Meshes() { return m_meshes; }
	const std::vector<FakeMesh>& Meshes() const { return m_meshes; }
	const FakeMesh* MeshOf(uint32_t group) const {
		for (const FakeMesh& mesh : m_meshes) {
			if (group >= mesh.base && group < mesh.base + mesh.Count()) return &mesh;
		}
		return nullptr;
	}
	void SetActive(FakeMesh& mesh, bool active) {
		mesh.wanted = active;
		if (mesh.load != FakeMesh::Load::Done) return;
		mesh.active = active;
		mesh.changedAt = m_ticks;
		clod::CLodStreamingDomainEvent event;
		event.kind = active ? clod::CLodStreamingDomainEventKind::ActiveRangeAdded : clod::CLodStreamingDomainEventKind::ActiveRangeRemoved;
		event.groupsBase = mesh.base;
		event.groupCount = mesh.Count();
		event.maxTraversalDepth = 8;
		if (mesh.placed) {
			event.baseRanges.push_back({ .groupsBase = mesh.base, .groupCount = 1u, .branches = 3u });
			// Never a link group: those have nothing to read.
			for (uint32_t local = 1u; local < mesh.Count(); ++local) {
				if (mesh.portals.contains(local)) continue;
				event.earlyRanges.push_back({ .groupsBase = mesh.base + local, .groupCount = 1u, .branches = 3u });
				break;
			}
		}
		m_events.push_back(std::move(event));
	}
	bool Idle() const { return m_reads.empty() && m_completions.empty(); }

	// A tick of the disk: reads end in any order.
	void Tick() {
		++m_ticks;
		for (auto it = m_reads.begin(); it != m_reads.end();) {
			if (it->second > 0u) {
				--it->second;
				++it;
				continue;
			}
			m_completions.push_back(Finish(it->first));
			it = m_reads.erase(it);
		}
	}

	void GetCLodStreamingDomainSnapshot(clod::CLodStreamingDomainSnapshot& snapshot) const override { // read once, before any mesh
		snapshot = {};
		for (const FakeMesh& mesh : m_meshes) {
			if (mesh.standIn == 0u) continue;
			snapshot.parts.push_back({ .standInGroup = mesh.standIn });
			snapshot.maxGroupIndex = std::max(snapshot.maxGroupIndex, mesh.standIn + 1u);
		}
	}
	void DrainCLodStreamingDomainEvents(std::vector<clod::CLodStreamingDomainEvent>& out, uint64_t& generation) override {
		known.clear();
		for (FakeMesh& mesh : m_meshes) {
			if (mesh.active) known.insert(mesh.base);
			mesh.failureTold = mesh.load == FakeMesh::Load::Failed;
		}
		out = std::exchange(m_events, {});
		generation = ++m_generation;
	}
	std::vector<uint32_t> Parents(uint32_t group) const {
		const FakeMesh* mesh = MeshOf(group);
		if (!mesh) return {};
		std::vector<uint32_t> parents = mesh->Parents(group - mesh->base);
		for (uint32_t& parent : parents) parent += mesh->base;
		return parents;
	}
	std::set<uint32_t> WithAncestors(uint32_t group) const {
		std::set<uint32_t> all{ group };
		if (const FakeMesh* mesh = MeshOf(group)) {
			for (const uint32_t local : mesh->Ancestors(group - mesh->base)) all.insert(mesh->base + local);
		}
		return all;
	}
	void GetCLodParentGroups(uint32_t group, std::vector<uint32_t>& out) const override {
		out = Parents(group);
		if (onlyFirstParents && out.size() > 1u) out.resize(1u);
	}
	void GetCLodChildGroups(uint32_t group, std::vector<uint32_t>& out) const override {
		out.clear();
		const FakeMesh* mesh = MeshOf(group);
		if (!mesh) return;
		std::vector<uint32_t> parents;
		for (uint32_t child = group + 1u; child < mesh->base + mesh->Count(); ++child) {
			GetCLodParentGroups(child, parents);
			if (std::ranges::contains(parents, group)) out.push_back(child);
		}
	}
	// The groups a portal needs: all that are coarser than what it replaced.
	std::set<uint32_t> Needed(const FakeMesh::Portal& portal) const {
		const FakeMesh& part = *MeshOf(portal.part);
		std::set<uint32_t> needed;
		for (uint32_t local = 0; local < part.Count(); ++local) {
			if (part.Error(local) > portal.entryError || part.Top(local)) needed.insert(part.base + local);
		}
		return needed;
	}
	// A link group's targets, as CLodGeometryStore::ResolveLinkTargets finds them: of those groups, the ones no other implies. Empty
	// for any other group.
	std::vector<uint32_t> Targets(uint32_t group) const {
		std::vector<uint32_t> out;
		const FakeMesh* mesh = MeshOf(group);
		const auto portals = mesh ? mesh->portals.find(group - mesh->base) : decltype(mesh->portals.end()){};
		if (!mesh || portals == mesh->portals.end()) return out;
		for (const FakeMesh::Portal& portal : portals->second) {
			if (const FakeMesh& part = *MeshOf(portal.part); part.load != FakeMesh::Load::Done) {
				out.push_back(part.standIn);
				continue;
			}
			std::set<uint32_t> needed = Needed(portal), implied;
			for (const uint32_t each : needed) {
				implied.insert_range(Parents(each));
			}
			std::set_difference(needed.begin(), needed.end(), implied.begin(), implied.end(), std::back_inserter(out));
		}
		return out;
	}
	bool IsLink(uint32_t group) const {
		const FakeMesh* mesh = MeshOf(group);
		return mesh && mesh->portals.contains(group - mesh->base);
	}
	// What a view that wants a group asks for: the group, or a link group's targets and the group whose clusters stand for it.
	std::vector<uint32_t> Asked(uint32_t group) const {
		if (!IsLink(group)) return { group };
		std::vector<uint32_t> out = Targets(group);
		out.append_range(Parents(group));
		return out;
	}
	void SetCLodActiveBranches(uint32_t) override {}
	clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const override {
		clod::CLodStreamingDebugStats stats;
		stats.queuedRequests = static_cast<uint32_t>(m_reads.size());
		stats.queuedOrInFlightGroups = static_cast<uint32_t>(m_reads.size());
		stats.completedResults = static_cast<uint32_t>(m_completions.size());
		stats.ioAdmissionTarget = admission;
		stats.ioWorkerCount = 1;
		stats.ioTaskBatchSize = 1;
		return stats;
	}
	void ProcessCLodDiskStreamingIO() override {}
	void DrainCompletedCLodDiskStreamingGroups(std::vector<clod::CLodDiskStreamingCompletion>& out) override { out = std::exchange(m_completions, {}); }
	bool EvictCLodGroupResidency(uint32_t group, bool) override {
		maps.erase(group);
		return true;
	}
	bool CommitCLodGroupResidency(uint32_t group, const ClusterLODGroupChunk&, std::span<const uint32_t> meshPages, std::span<const GroupPageMapEntry> entries,
		std::span<const clod::PagePool::PageAllocation> pages, uint64_t) override {
		const FakeMesh* mesh = MeshOf(group);
		if (!mesh) {
			error = "a commit of a group that is there, got group " + std::to_string(group);
			return false;
		}
		const std::vector<uint32_t>& own = mesh->groupPages[group - mesh->base];
		if (!std::equal(meshPages.begin(), meshPages.end(), own.begin(), own.end()) || entries.size() != own.size() || pages.size() != own.size()) {
			error = "a commit of all " + std::to_string(own.size()) + " pages of group " + std::to_string(group) + ", got " + std::to_string(pages.size());
			return false;
		}
		PageMap map;
		for (size_t slot = 0; slot < own.size(); ++slot) {
			const uint32_t page = pages[slot].firstPageID;
			const auto slab = m_pool->GetPageBuffer(page);
			if (!slab || pages[slot].pageCount != 1u || entries[slot].pageAddress == 0u ||
				entries[slot].pageAddress != m_pool->GetPageAddress(page) || m_pool->GetPageSize(page) < mesh->pageSizes[own[slot]]) {
				error = "a page map entry of group " + std::to_string(group) + " at its page's place, got another";
				return false;
			}
			map.push_back({ slab.get(), static_cast<uint32_t>(m_pool->GetPageByteOffset(page)), mesh->pageSizes[own[slot]], PageKey(mesh->base, own[slot]) });
		}
		maps[group] = std::move(map);
		// As CLodGeometryStore: each commit uploads its page map entries, even when all its pages are there already. The group waits for
		// the batch that carries them. The contents are not looked at here: ArriveMaps follows them.
		if (!m_pageMap) m_pageMap = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, kMapEntries * (m_meshes.back().base + m_meshes.back().Count()), false);
		const std::array<std::byte, kMapEntries> none{};
		uploadPageMap(none.data(), none.size(), org::runtime::UploadTarget::FromShared(m_pageMap), size_t{ group } * kMapEntries);
		return true;
	}
	bool Reading(uint32_t group) const { return m_reads.contains(group); }
	uint32_t QueueCLodGroupDiskIOBatch(const std::vector<clod::CLodGroupDiskIOBatchRequest>& requests, std::vector<bool>* queued) override {
		uint32_t count = 0;
		if (queued) queued->clear();
		for (const auto& request : requests) {
			const bool accepted = Queue(request.groupGlobalIndex);
			if (queued) queued->push_back(accepted);
			count += accepted ? 1u : 0u;
		}
		return count;
	}
	bool QueueCLodGroupDiskIO(uint32_t group, const std::vector<bool>&, const std::vector<uint32_t>&, uint32_t, const CLodCache::GroupPayloadLayoutMetadata*) override {
		return Queue(group);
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
		info.groupsBase = mesh->base;
		info.meshPageIndices = mesh->groupPages[group - mesh->base];
		info.pageCount = static_cast<uint32_t>(info.meshPageIndices.size());
		info.group.pageCount = info.pageCount;
		for (const uint32_t page : info.meshPageIndices) info.meshPageBlobSizes.push_back(mesh->pageSizes[page]);
		info.valid = true;
		return info;
	}
	clod::PagePool* GetCLodPagePool() const override { return m_pool.get(); }
	void SetCLodStreamingUploadFunction(clod::PagePool::UploadFn) override {}
	void SetCLodStreamingWakeFunction(std::function<void()>) override {}
	std::shared_ptr<clod::ICLodResidencyPublisher> GetCLodResidencyStorages() const override { return m_publisher; }

private:
	// As the disk streaming pipeline's QueueBatch: a group already in flight counts as queued, and stays one read.
	bool Queue(uint32_t group) {
		if (faults && m_random.Chance(3)) return false;
		m_reads.try_emplace(group, m_random.Below(maxReadTicks + 1u));
		return true;
	}
	clod::CLodDiskStreamingCompletion Finish(uint32_t group) {
		const FakeMesh& mesh = *MeshOf(group);
		clod::CLodDiskStreamingCompletion completion;
		completion.groupGlobalIndex = group;
		completion.groupsBase = mesh.base;
		completion.partIndex = mesh.base;
		completion.meshPageIndices = mesh.groupPages[group - mesh.base];
		const uint32_t dice = m_random.Below(100u);
		if (faults && dice < 5u) return completion; // failed
		if ((faults && dice < 10u) || (!mesh.active && dice < 50u)) {
			completion.cancelled = true;
			return completion;
		}
		completion.success = true;
		completion.payloadKind = clod::CLodDiskStreamingPayloadKind::CpuPageBlobs;
		completion.fetchedPageCount = static_cast<uint32_t>(completion.meshPageIndices.size());
		for (const uint32_t page : completion.meshPageIndices) {
			const uint32_t size = mesh.pageSizes[page];
			std::vector<std::byte> bytes(size);
			const uint64_t start[2] = { PageKey(mesh.base, page), kPageMark };
			std::memcpy(bytes.data(), start, sizeof(start));
			completion.pageBlobs.push_back(std::move(bytes));
			completion.mappedPageBlobSizes.push_back(size);
			completion.totalStreamedBytes += size;
		}
		return completion;
	}

	std::vector<FakeMesh> m_meshes;
	std::unique_ptr<clod::PagePool> m_pool;
	std::shared_ptr<Publisher> m_publisher;
	static constexpr uint32_t kMapEntries = 32u; // bytes for a group's entries
	std::shared_ptr<org::Buffer> m_pageMap;
	Random m_random;
	std::vector<clod::CLodStreamingDomainEvent> m_events;
	std::vector<clod::CLodDiskStreamingCompletion> m_completions;
	std::map<uint32_t, uint32_t> m_reads; // group -> ticks left
	uint64_t m_generation = 0;
	uint32_t m_ticks = 0;
};

// ---- The model GPU: applies upload batches in the order they are submitted, as the copy queue does, and holds what a frame would read.
//
// Contract (CLodStreamingSystem's residency commit and page retirement): traversal draws a group whose bit says resident, so its
// parent's must too ("Residency must remain ancestor-closed"), its page map must lead to its own mesh pages, and no page is written
// over while a group the GPU still sees resident maps it ("a page's reuse waits for the non-resident bits' upload").
class ModelGpu {
public:
	explicit ModelGpu(const FakeStorage& storage) : m_storage(storage) {}

	// The meshes that frames draw. A mesh that is gone keeps groups resident until their pages are wanted, without its root: nothing
	// draws them, and their bits are cleared when it returns.
	std::set<uint32_t> drawn;
	// Between a batch that was lost and its replay the bits may be ahead of the pages: only what is written over is looked at.
	bool inTransit = false;

	std::string Apply(const clod::CLodUploadBatch& batch, const org::Resource* residency, const std::unordered_map<uint32_t, PageMap>& maps) {
		const std::string id = " (upload batch " + std::to_string(batch.ticket->batchId) + ")";
		for (const clod::CLodUploadCopy& copy : batch.copies) {
			void* mapped = nullptr;
			copy.staging->GetAPIResource().Map(&mapped, 0, 0);
			if (mapped == nullptr) return "a staging page to map" + id;
			const std::byte* source = static_cast<const std::byte*>(mapped) + copy.stagingOffset;
			std::string error;
			if (copy.destination.get() == residency) {
				if (m_nonResident.size() * 4u < copy.destinationOffset + copy.size) m_nonResident.resize((copy.destinationOffset + copy.size + 3u) / 4u, ~0u);
				std::memcpy(reinterpret_cast<std::byte*>(m_nonResident.data()) + copy.destinationOffset, source, copy.size);
			} else {
				error = WritePages(copy, source);
			}
			copy.staging->GetAPIResource().Unmap(0, 0);
			if (!error.empty()) return error + id;
		}
		const std::string error = Look(maps);
		return error.empty() || inTransit ? std::string() : error + id;
	}

	bool Resident(uint32_t group) const {
		const uint32_t word = group / 32u;
		return word < m_nonResident.size() && (m_nonResident[word] >> (group % 32u) & 1u) == 0u;
	}

private:
	std::string WritePages(const clod::CLodUploadCopy& copy, const std::byte* source) {
		const org::Resource* slab = copy.destination.get();
		const uint64_t begin = copy.destinationOffset, end = begin + copy.size;
		std::map<uint64_t, uint64_t>& tags = m_tags[slab];
		tags.erase(tags.lower_bound(begin), tags.lower_bound(end));
		for (uint64_t at = (begin + kMarkStep - 1u) / kMarkStep * kMarkStep; at + 16u <= end; at += kMarkStep) {
			uint64_t start[2];
			std::memcpy(start, source + (at - begin), sizeof(start));
			if (start[1] != kPageMark) continue;
			uint32_t owner = 0u; // written by the upload: without its own part's number, a page is nobody's
			std::memcpy(&owner, source + (at - begin) + clod::PagePool::kPageOwnerByteOffset, sizeof(owner));
			if (owner == start[0] >> 32u) tags[at] = start[0];
		}
		for (const auto& [group, map] : m_seen) {
			for (const MappedPage& page : map) {
				if (page.slab != slab || page.offset >= end || page.offset + page.size <= begin) continue;
				const auto tag = tags.find(page.offset);
				if (tag == tags.end() || tag->second != page.key) {
					return "no write to the pages of a group the GPU sees resident, got one over mesh page " + std::to_string(page.key & 0xFFFFFFFFu) + " of group " +
						std::to_string(group) + " at " + std::to_string(page.offset);
				}
			}
		}
		return {};
	}
	// How often a view that wants the groups with errors above wanted draws each surface, by the shaders' rule: a cluster hides when the
	// group it refines into is wanted and in, or for a link group its targets are (CLodRefinedGroupUsable). A group's clusters draw when it
	// is wanted and in (CLodPrepareRenderableLeaf). A link group's portals open when it is wanted, its targets are in, and so is the group
	// whose clusters stand for it (CLodPortalWanted). A surface is a group's own finest clusters, here one per group, or what a link
	// group's portals enter. A group with several parents was simplified in pieces, and each piece of its surface is behind the clusters of
	// one line of ancestors. The sides are evaluated apart, as the shaders do.
	bool Usable(uint32_t group, float error, float wanted) const {
		if (error <= wanted) return false;
		if (!m_storage.IsLink(group)) return Resident(group);
		const std::vector<uint32_t> targets = m_storage.Targets(group);
		return std::all_of(targets.begin(), targets.end(), [this](uint32_t target) { return Resident(target); });
	}
	std::string Cover(const FakeMesh& mesh, float wanted, const std::string& path, float partWanted) const {
		for (uint32_t local = 0; local < mesh.Count(); ++local) {
			const auto usable = [&](uint32_t g) { return Usable(mesh.base + g, mesh.Error(g), wanted); };
			const std::string name = path + "group " + std::to_string(mesh.base + local);
			const auto portals = mesh.portals.find(local);
			const bool open = usable(local) && (portals == mesh.portals.end() || mesh.Top(local) || Resident(mesh.base + (local - 1u) / mesh.branching));
			// The clusters over a piece of the surface: the group's own, and in each coarser group those that refine into the next.
			std::string wrong;
			const auto climb = [&](const auto& self, uint32_t child, uint32_t draws, const std::string& line) -> void {
				for (const uint32_t parent : mesh.Parents(child)) {
					self(self, parent, draws + (usable(parent) && !usable(child) ? 1u : 0u), line + " under " + std::to_string(mesh.base + parent));
				}
				// Nothing stands in for a group at the top before it is in; until then it is missing.
				if (mesh.Top(child) && draws != (usable(child) ? 1u : 0u)) {
					wrong = "each surface drawn once, got " + std::to_string(draws) + " draws of that of " + line + " in a view that wants errors above " + std::to_string(wanted);
				}
			};
			climb(climb, local, open ? 1u : 0u, name);
			if (!wrong.empty()) return wrong;
			if (portals == mesh.portals.end() || !open) continue;
			for (const FakeMesh::Portal& portal : portals->second) {
				const FakeMesh& part = *m_storage.MeshOf(portal.part);
				for (const uint32_t needed : m_storage.Needed(portal)) {
					if (!Resident(needed)) return "a part no coarser than what the portal replaced, got group " + std::to_string(needed) + " missing behind a portal of " + name;
				}
				if (!Resident(part.base)) return "a portal's part to be there, got none behind " + name;
				if (std::string error = Cover(part, partWanted, name + " > ", partWanted); !error.empty()) return error;
			}
		}
		return {};
	}

	// The first thing wrong with the groups resident on the GPU.
	std::string Look(const std::unordered_map<uint32_t, PageMap>& maps) {
		std::string error;
		for (const FakeMesh& mesh : m_storage.Meshes()) {
			for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) {
				const auto map = maps.find(group);
				if (!Resident(group) || map == maps.end()) {
					m_seen.erase(group);
				} else {
					m_seen[group] = map->second;
				}
				if (Resident(group) && error.empty()) error = LookAt(mesh, group, map == maps.end() ? nullptr : &map->second);
			}
		}
		for (const FakeMesh& mesh : m_storage.Meshes()) {
			if (!mesh.placed || !drawn.contains(mesh.base)) continue;
			for (const float wanted : { 0.0f, 3.0f, 9.0f }) {
				if (error.empty()) error = Cover(mesh, wanted, "", 9.0f - wanted);
			}
		}
		return error;
	}
	std::string LookAt(const FakeMesh& mesh, uint32_t group, const PageMap* map) {
		const std::string name = "group " + std::to_string(group) + " (local " + std::to_string(group - mesh.base) + ")";
		if (drawn.contains(mesh.base)) {
			for (const uint32_t parent : m_storage.Parents(group)) {
				if (!Resident(parent)) return "the parents of a group the GPU sees resident to be resident, got " + name + " without group " + std::to_string(parent);
			}
		}
		if (map == nullptr) return "a page map for a group the GPU sees resident, got none for " + name;
		for (const MappedPage& page : *map) {
			const auto& tags = m_tags[page.slab];
			const auto tag = tags.find(page.offset);
			if (tag == tags.end() || tag->second != page.key) {
				return "mesh page " + std::to_string(page.key & 0xFFFFFFFFu) + " in the slab where resident " + name + " maps it, got " +
					(tag == tags.end() ? std::string("nothing") : "mesh page " + std::to_string(tag->second & 0xFFFFFFFFu) + " of the mesh at " + std::to_string(tag->second >> 32u));
			}
		}
		return {};
	}

	const FakeStorage& m_storage;
	std::vector<uint32_t> m_nonResident;
	std::unordered_map<const org::Resource*, std::map<uint64_t, uint64_t>> m_tags; // slab -> page offset -> key
	std::map<uint32_t, PageMap> m_seen;                                            // the groups resident on the GPU
};

// ---- residency, cancelled

struct Scene {
	std::vector<FakeMesh> meshes;
	clod::PagePool::Config pool;
	uint32_t admission = 1, readTicks = 0, budget = 1, uploadLag = 0, ticks = 0;
	std::string text;
};

Scene MakeScene(uint64_t seed) {
	Random random(seed);
	Scene scene;
	uint32_t base = 64u;
	const uint32_t meshCount = random.Range(1u, 4u);
	const bool large = random.Chance(30);
	uint32_t totalGroups = 0, largePages = 0;
	for (uint32_t m = 0; m < meshCount; ++m) {
		FakeMesh mesh;
		mesh.base = base;
		mesh.branching = random.Range(2u, 4u);
		const uint32_t groups = random.Chance(10) ? 1u : random.Range(2u, mesh.branching == 2u ? 15u : 40u); // at most 3 groups between a leaf and the root
		const auto add = [&](uint32_t size) {
			mesh.pageSizes.push_back(size);
			return static_cast<uint32_t>(mesh.pageSizes.size()) - 1u;
		};
		mesh.groupPages.push_back({ add(random.Range(68u, 20000u)) }); // the root's own: it lives in pinned pages
		for (uint32_t g = 1; g < groups; ++g) {
			std::set<uint32_t> pages;
			for (uint32_t i = random.Range(1u, 2u); i > 0u; --i) {
				// Pages hold clusters of several groups: a third of them is another group's too.
				const uint32_t count = static_cast<uint32_t>(mesh.pageSizes.size());
				if (count > 1u && random.Chance(35)) {
					pages.insert(random.Chance(70) ? count - 1u : random.Range(1u, count - 1u));
				} else {
					static constexpr uint32_t kSizes[] = { 68u, 1000u, 16383u, 16384u, 16385u, 20000u, 32768u };
					const bool big = large && largePages < 2u && random.Chance(3); // two fill their slab
					largePages += big ? 1u : 0u;
					pages.insert(add(big ? 70000u : kSizes[random.Below(static_cast<uint32_t>(std::size(kSizes)))]));
				}
			}
			mesh.groupPages.emplace_back(pages.begin(), pages.end());
		}
		base += groups + (random.Chance(50) ? 0u : random.Below(40u)); // neighbours, or apart
		totalGroups += groups;
		scene.meshes.push_back(std::move(mesh));
	}
	scene.pool.slabSize = 256u * 1024u;
	scene.pool.pinnedSlabSize = 256u * 1024u;
	scene.pool.bufferBytes.fill(16ull << 20u); // more than a scene pins
	scene.pool.initialStreamingSlabs = { 1u, 1u, 1u, 1u, 0u, large ? 1u : 0u, 0u };
	const uint32_t initial = large ? 5u : 4u;
	scene.pool.numStreamingSlabs = initial + (random.Chance(50) ? 0u : random.Below(4u));
	scene.pool.debugName = "PclodPool";
	scene.admission = random.Chance(20) ? 1u : random.Range(2u, 32u);
	scene.readTicks = random.Below(8u);
	scene.budget = random.Chance(20) ? 1u : random.Range(2u, 64u);
	scene.uploadLag = random.Below(5u);
	scene.ticks = random.Range(60u, 260u);
	scene.text = std::to_string(meshCount) + " meshes of " + std::to_string(totalGroups) + " groups, at most " + std::to_string(scene.pool.numStreamingSlabs) + " slabs, " +
		std::to_string(scene.admission) + " reads of up to " + std::to_string(scene.readTicks) + " ticks, budget " + std::to_string(scene.budget) + ", upload lag " +
		std::to_string(scene.uploadLag);
	return scene;
}

// Gives some groups a second parent, as regrouping the clusters of a level does. A group then waits for at most six others, which fit the
// smallest pool.
void AddSecondParents(Scene& scene, uint64_t seed) {
	Random random(seed ^ 0x5EC0Dull);
	uint32_t added = 0;
	for (FakeMesh& mesh : scene.meshes) {
		for (uint32_t local = 2u; local < mesh.Count(); ++local) {
			const uint32_t second = random.Range(1u, local - 1u), first = (local - 1u) / mesh.branching;
			if (!random.Chance(50) || mesh.portals.contains(local) || mesh.portals.contains(second) || second == first) continue;
			mesh.secondParents[local] = second;
			if (mesh.Ancestors(local).size() > 6u) mesh.secondParents.erase(local);
			else ++added;
		}
	}
	scene.text += ", " + std::to_string(added) + " groups with two parents";
}

// Behind the scene's meshes, which become the parts, one to three roots: trees of groups whose leaves are link groups in part, some with
// nothing to stand in for them.
void AddRoots(Scene& scene, uint64_t seed) {
	Random random(seed ^ 0x90B7A15ull);
	const uint32_t partCount = static_cast<uint32_t>(scene.meshes.size());
	for (uint32_t p = 0; p < partCount; ++p) scene.meshes[p].placed = random.Chance(15);
	uint32_t base = scene.meshes.back().base + scene.meshes.back().Count() + random.Below(40u);
	for (uint32_t r = random.Range(1u, 3u); r > 0u; --r) {
		FakeMesh mesh;
		mesh.base = base;
		mesh.branching = random.Range(2u, 4u);
		mesh.pageSizes.push_back(16000u);
		mesh.groupPages.push_back({ 0u });
		const uint32_t groups = random.Range(3u, 16u);
		for (uint32_t g = 1; g < groups; ++g) {
			mesh.groupPages.emplace_back();
			if (g * mesh.branching + 1u < groups || random.Chance(30)) {
				mesh.groupPages.back().push_back(static_cast<uint32_t>(mesh.pageSizes.size()));
				mesh.pageSizes.push_back(random.Range(68u, 16384u));
				continue;
			}
			if (random.Chance(15)) mesh.tops.insert(g);
			for (uint32_t i = random.Range(1u, 3u); i > 0u; --i) {
				const FakeMesh& part = scene.meshes[random.Below(partCount)];
				// The coarsest group and up to three more.
				const float entry = random.Chance(40) ? FLT_MAX : static_cast<float>(part.Count()) - 0.5f - static_cast<float>(random.Below(std::min(part.Count(), 4u)));
				mesh.portals[g].push_back({ part.base, entry });
			}
		}
		base += groups + random.Below(40u);
		scene.meshes.push_back(std::move(mesh));
	}
	scene.text += ", " + std::to_string(scene.meshes.size() - partCount) + " roots over them";
}

// Some of the parts are not there until a view asks for them. A group stands for each, behind all the meshes.
void NameParts(Scene& scene, uint64_t seed) {
	Random random(seed ^ 0x1A7Eull);
	uint32_t next = scene.meshes.back().base + scene.meshes.back().Count() + 1u + random.Below(70u), named = 0;
	for (FakeMesh& mesh : scene.meshes) {
		if (mesh.placed || !random.Chance(80)) continue;
		mesh.standIn = next++;
		mesh.load = FakeMesh::Load::No;
		++named;
	}
	scene.text += ", " + std::to_string(named) + " parts by name";
}

class StreamingRun {
public:
	StreamingRun(const Scene& scene, uint64_t seed, bool cancelFrames)
		: storage(scene.meshes, scene.pool, seed ^ 0x51u), gpu(storage), m_random(seed ^ 0xA7u), m_scene(scene), m_cancelFrames(cancelFrames) {
		storage.admission = scene.admission;
		storage.maxReadTicks = scene.readTicks;
		system.SetGeometryStorage(&storage);
		auto& stream = system.*Get(PclodUploadStream{});
		stream = std::make_unique<clod::CLodUploadStream>(256u * 1024u);
		storage.GetCLodPagePool()->SetUploadFunction([&stream](const void* data, size_t size, org::runtime::UploadTarget target, size_t offset, const uint32_t* part) {
			stream->UploadPageData(data, size, std::move(target), offset, part);
		});
		storage.uploadPageMap = [&stream](const void* data, size_t size, org::runtime::UploadTarget target, size_t offset) {
			stream->UploadData(data, size, std::move(target), offset);
		};
		system.*Get(PclodRequestBudget{}) = [budget = scene.budget] { return static_cast<int64_t>(budget); };
	}

	std::string All() {
		// The first tick builds the domain from the storage's (empty) snapshot.
		if (std::string error = Tick(); !error.empty()) return error;
		for (uint32_t t = 0; t < m_scene.ticks; ++t) {
			for (FakeMesh& mesh : storage.Meshes()) {
				if (!mesh.placed) continue; // there while a root over it is
				if (m_random.Chance(m_shown.contains(mesh.base) ? 2u : 12u)) Toggle(mesh);
				if (m_random.Chance(1u)) { // gone and back, or the reverse, between two ticks
					Toggle(mesh);
					Toggle(mesh);
				}
			}
			LookAround();
			if (std::string error = Tick(); !error.empty()) return error;
			// The render thread stops for a while sometimes: batches queue up and the queue fills.
			if (m_stall > 0u) --m_stall;
			else if (m_random.Chance(1u)) m_stall = m_random.Range(5u, 40u);
		}
		// Everything ends: the reads, the uploads, the meshes. The reads and frames succeed from here on.
		storage.faults = false;
		m_calm = true;
		m_stall = 0u;
		for (FakeMesh& mesh : storage.Meshes()) {
			if (m_shown.contains(mesh.base)) Toggle(mesh);
		}
		std::string left;
		for (uint32_t t = 0; t < 600u; ++t) {
			if (std::string error = Tick(); !error.empty()) return error;
			left = Left();
			if (left.empty()) break;
		}
		if (!left.empty()) return "nothing held once every mesh is gone, got " + left + " 600 ticks later";
		// One mesh comes back, and one of its groups is looked at until it is there. Its chain fits the pool by far.
		FakeMesh* returning = nullptr;
		do returning = &storage.Meshes()[m_random.Below(static_cast<uint32_t>(storage.Meshes().size()))];
		while (!returning->placed);
		FakeMesh& mesh = *returning;
		if (!mesh.portals.empty() && !FitsHalf(mesh)) return {};
		// Its stand-in stays for a part that failed.
		for (const auto& [_, portals] : mesh.portals) {
			for (const FakeMesh::Portal& portal : portals) {
				if (storage.MeshOf(portal.part)->load == FakeMesh::Load::Failed) return {};
			}
		}
		Toggle(mesh);
		m_views.clear();
		m_views[mesh.base] = { mesh.base + mesh.Count() - 1u };
		const uint32_t wanted = mesh.base + mesh.Count() - 1u;
		bool there = false;
		for (uint32_t t = 0; t < 600u && !there; ++t) {
			LookAround();
			if (std::string error = Tick(); !error.empty()) return error;
			const std::vector<uint32_t> asked = storage.Asked(wanted); // they may still have been there from before, until the first tick
			there = std::all_of(asked.begin(), asked.end(), [this](uint32_t group) { return IsResident(group) && gpu.Resident(group); });
		}
		if (!there) {
			std::string chain;
			for (const uint32_t group : storage.Asked(wanted)) {
				for (const uint32_t each : storage.WithAncestors(group)) chain += " " + Describe(each);
			}
			return "a group asked for each tick to be resident within 600 ticks of a mesh's return, got its chain at" + chain + ", with " + std::to_string((system.*Get(PclodLruSize{}))()) +
				" pages in the LRU, batches closed up to " + std::to_string(m_sealed) + " and there up to " + std::to_string(m_applied);
		}
		// The GPU's bits are the system's once the uploads are through.
		for (uint32_t t = 0; t < 30u; ++t) {
			if (std::string error = Tick(); !error.empty()) return error;
		}
		for (const FakeMesh& each : storage.Meshes()) {
			for (uint32_t group = each.base; group < each.base + each.Count(); ++group) {
				if (gpu.Resident(group) != IsResident(group)) {
					return "the GPU's residency bits to be the system's once all uploads are done, got group " + std::to_string(group) + (gpu.Resident(group) ? " resident" : " not resident") + " on the GPU alone";
				}
			}
		}
		return {};
	}

	// Every mesh stays, and a view wants all of it. Only as much as fits can come in; then what is drawn must stop changing.
	std::string Rest() {
		storage.faults = false;
		m_calm = true;
		if (std::string error = Tick(); !error.empty()) return error;
		for (FakeMesh& mesh : storage.Meshes()) {
			if (mesh.placed) Toggle(mesh);
			for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) m_views[mesh.base].push_back(group);
		}
		std::map<uint32_t, uint32_t> changes;
		std::vector<bool> before;
		uint32_t resident = 0;
		for (uint32_t t = 0; t < 1500u; ++t) {
			LookAround();
			if (std::string error = Tick(); !error.empty()) return error;
			std::vector<bool> now;
			resident = 0;
			for (const FakeMesh& mesh : storage.Meshes()) {
				for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) {
					now.push_back(gpu.Resident(group));
					resident += now.back() ? 1u : 0u;
				}
			}
			for (size_t i = 0; t >= 900u && i < now.size(); ++i) {
				if (now[i] != before[i]) ++changes[static_cast<uint32_t>(i)];
			}
			before = std::move(now);
		}
		text = std::to_string(resident) + " of " + std::to_string(before.size()) + " groups in at the end";
		uint32_t portalGroups = 0, portalGroupsIn = 0, roots = 0;
		for (const FakeMesh& mesh : storage.Meshes()) {
			for (const auto& [local, _] : mesh.portals) {
				const std::vector<uint32_t> asked = storage.Asked(mesh.base + local);
				++portalGroups;
				portalGroupsIn += std::all_of(asked.begin(), asked.end(), [this](uint32_t group) { return gpu.Resident(group); }) ? 1u : 0u;
			}
			if (mesh.placed && !gpu.Resident(mesh.base)) ++roots;
		}
		text += ", " + std::to_string(portalGroupsIn) + " of " + std::to_string(portalGroups) + " link groups open";
		if (roots != 0u) return "the coarsest group of every mesh in, got " + std::to_string(roots) + " missing";
		if (!changes.empty()) {
			uint32_t total = 0;
			for (const auto& [_, count] : changes) total += count;
			return "no change of what is drawn once the pool is full, got " + std::to_string(total) + " in 600 ticks, of " + std::to_string(changes.size()) + " groups";
		}
		return {};
	}
	std::string text;

	uint32_t tick = 0;
	FakeStorage storage;
	clod::CLodStreamingSystem system;
	ModelGpu gpu;

private:
	bool IsResident(uint32_t group) const { return (system.*Get(PclodIsResident{}))(group); }
	// A root's parts become active after it does, and go after it.
	void Toggle(FakeMesh& mesh) {
		const bool show = !m_shown.contains(mesh.base);
		if (show) m_shown.insert(mesh.base);
		else m_shown.erase(mesh.base);
		const auto use = [&](FakeMesh& used) {
			uint32_t& uses = m_uses[used.base];
			if (show ? uses++ == 0u : --uses == 0u) storage.SetActive(used, show);
		};
		use(mesh);
		for (const auto& [_, portals] : mesh.portals) {
			for (const FakeMesh::Portal& portal : portals) use(*const_cast<FakeMesh*>(storage.MeshOf(portal.part)));
		}
	}
	// Whether all a root's link groups can need is at most half the pool.
	bool FitsHalf(const FakeMesh& mesh) const {
		std::set<uint32_t> needed;
		for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) {
			if (!storage.IsLink(group)) needed.insert(group);
		}
		for (const auto& [_, portals] : mesh.portals) {
			for (const FakeMesh::Portal& portal : portals) needed.merge(storage.Needed(portal));
		}
		uint64_t bytes = 0;
		for (const uint32_t group : needed) {
			const FakeMesh& owner = *storage.MeshOf(group);
			for (const uint32_t page : owner.groupPages[group - owner.base]) bytes += owner.pageSizes[page] > 16384u ? 65536u : 16384u;
		}
		return bytes <= 128u * 1024u;
	}
	bool InProgress(uint32_t group) const { return (system.*Get(PclodInProgress{}))(group); }

	// What a frame reports: the groups it wants, and the resident ones it drew instead.
	void LookAround() {
		std::vector<uint32_t> used;
		for (const FakeMesh& mesh : storage.Meshes()) {
			std::vector<uint32_t>& view = m_views[mesh.base];
			if (!m_calm && (view.empty() || m_random.Chance(12))) {
				view.clear();
				for (uint32_t i = m_random.Below(5u); i > 0u; --i) view.push_back(mesh.base + m_random.Below(mesh.Count()));
			}
			if (!mesh.active && !m_random.Chance(3)) continue; // a late report still names a mesh that is gone
			std::vector<uint32_t> asked;
			for (const uint32_t wanted : view) std::ranges::copy(storage.Asked(wanted), std::back_inserter(asked));
			for (const uint32_t wanted : asked) {
#if CLOD_WITH_VIRTUAL_SHADOWS
				// The readback trails: the group may be in by now, and then the page is redrawn at once.
				if (!gpu.Resident(wanted) && m_shadowPages.emplace(wanted, m_nextShadowPage).second) {
					org::vsm::VsmPredictedPage page;
					page.dependencyKey = wanted;
					page.physicalClipmapVirtualLow = m_nextShadowPage++ & 0x3FFFu;
					(system.*Get(PclodRecordShadows{}))({ &page, 1u });
				}
#endif
				if (!gpu.Resident(wanted)) {
					clod::CLodStreamingRequest request;
					request.groupGlobalIndex = wanted;
					(system.*Get(PclodQueueLoad{}))(request, m_random.Range(1u, 65535u), 0u);
				}
				for (const uint32_t group : storage.WithAncestors(wanted)) {
					if (gpu.Resident(group)) used.push_back(group);
				}
			}
		}
		// A frame with tables from before a part was loaded still names its stand-in.
		for (const FakeMesh& part : storage.Meshes()) {
			if (m_calm || part.standIn == 0u || part.load != FakeMesh::Load::Done || !m_random.Chance(3)) continue;
#if CLOD_WITH_VIRTUAL_SHADOWS
			if (m_shadowPages.emplace(part.base, m_nextShadowPage).second) {
				org::vsm::VsmPredictedPage page;
				page.dependencyKey = part.standIn;
				page.physicalClipmapVirtualLow = m_nextShadowPage++ & 0x3FFFu;
				(system.*Get(PclodRecordShadows{}))({ &page, 1u });
			}
#endif
			clod::CLodStreamingRequest request;
			request.groupGlobalIndex = part.standIn;
			(system.*Get(PclodQueueLoad{}))(request, m_random.Range(1u, 65535u), 0u);
		}
		if (m_calm || m_random.Chance(80)) {
			system.*Get(PclodUsedGroups{}) = std::move(used);
			++(system.*Get(PclodUsedGeneration{}));
		}
	}

	std::string Tick() {
		++tick;
		storage.Tick();
		for (const FakeMesh& part : storage.Meshes()) {
			if (part.standIn != 0u && part.load == FakeMesh::Load::Done) m_partsKnown.insert(part.standIn); // the service takes the events first
		}
		(system.*Get(PclodServiceWork{}))();
		if (!storage.error.empty()) return storage.error;
		// The page maps go to the GPU with the batch that was closed in this tick, if one was.
		const uint64_t sealed = (system.*Get(PclodNextBatch{})).load();
		if (sealed != m_sealed) {
			Sealed& now = m_atSeal[sealed];
			now.drawn = storage.known;
			for (const auto& [group, map] : storage.maps) {
				const auto before = m_lastMaps.find(group);
				if (before == m_lastMaps.end() || before->second != map) now.changed.emplace_back(group, map);
			}
			for (const auto& [group, map] : m_lastMaps) {
				if (!storage.maps.contains(group)) now.changed.emplace_back(group, std::nullopt);
			}
			m_lastMaps = storage.maps;
			m_sealed = sealed;
		}
		if (std::string error = CheckSystem(); !error.empty()) return error;
		return Render();
	}

	// What was said with a batch reaches the GPU's page maps, but for what a later batch has said since.
	void ArriveMaps(uint64_t id) {
		const auto sealed = m_atSeal.find(id);
		if (sealed == m_atSeal.end()) return;
		for (auto& [group, map] : sealed->second.changed) {
			uint64_t& writer = m_mapWriter[group];
			if (writer > id) continue;
			writer = id;
			if (map) m_gpuMaps[group] = *map;
			else m_gpuMaps.erase(group);
		}
		if (id > m_drawnWriter) {
			m_drawnWriter = id;
			gpu.drawn = sealed->second.drawn;
		}
		m_atSeal.erase(sealed);
	}

	// The render thread: takes the batches, submits their copies in order, and its fence follows some ticks later. A frame can give its
	// batches back, or lose them on the submission thread, which signals their fence all the same: later batches go on in both cases.
	std::string Render() {
		// A lost batch whose bytes were all in later ones does not come back.
		std::erase_if(m_lost, [this](const auto& lost) {
			if (lost.second->ticket->state.load() != clod::CLodUploadTicketState::Completed) return false;
			m_needed = std::max(m_needed, lost.second->supersededBy); // which can still be in the queue
			ArriveMaps(lost.first);
			return true;
		});
		if (m_stall == 0u) {
			auto& queue = system.*Get(PclodBatches{});
			const bool faults = m_cancelFrames && !m_calm;
			const bool cancelled = faults && m_random.Chance(6), failed = faults && !cancelled && m_random.Chance(6);
			std::shared_ptr<clod::CLodUploadBatch> batch;
			for (uint32_t taken = m_random.Range(1u, 16u); taken > 0u && queue.TryPop(batch); --taken) {
				const uint64_t id = batch->ticket->batchId;
				if (!m_atSeal.contains(id)) return "every batch closed by a tick, once, got batch " + std::to_string(id) + " again or from nowhere";
				if (cancelled) {
					m_lost[id] = batch;
					batch->ticket->state.store(clod::CLodUploadTicketState::Cancelled);
					continue;
				}
				batch->ticket->failed = std::make_shared<std::atomic<bool>>(failed);
				if (failed) {
					m_lost[id] = batch;
				} else {
					m_lost.erase(id);
					ArriveMaps(id);
					// The GPU has the state of its newest batch once no batch up to it, or up to one that took over some of its bytes, is lost.
					m_needed = std::max({ m_needed, id, batch->supersededBy });
					m_applied = std::max(m_applied, id);
					gpu.inTransit = m_applied < m_needed || (!m_lost.empty() && m_lost.begin()->first <= m_needed);
					if (std::string error = gpu.Apply(*batch, (system.*Get(PclodResidencyBuffer{})).get(), m_gpuMaps); !error.empty()) {
						error += ", which gave up bytes to batch " + std::to_string(batch->supersededBy) + "; newest there " + std::to_string(m_applied) + ", newest needed " + std::to_string(m_needed) +
							", meshes drawn as of batch " + std::to_string(m_drawnWriter) + ", lost:";
						for (const auto& lost : m_lost) error += " " + std::to_string(lost.first);
						return error;
					}
				}
				batch->ticket->completionValue.store(++m_submitted);
				batch->ticket->state.store(clod::CLodUploadTicketState::Submitted);
				m_fences.push_back({ m_submitted, tick + m_random.Below(m_scene.uploadLag + 1u) });
			}
		}
		uint64_t completed = 0;
		while (!m_fences.empty() && (m_fences.front().second <= tick)) {
			completed = m_fences.front().first;
			m_fences.pop_front();
		}
		if (completed != 0u) (system.*Get(PclodUploadFence{})).HostSignal(completed);
		return {};
	}

	// Where a group's request is, and what it waits for.
	std::string Request(uint32_t group) const {
		const auto at = [group](const std::vector<uint32_t>& values) { return group < values.size() ? values[group] : ~0u; };
		const auto in = [group](const std::vector<uint32_t>& values) { return std::find(values.begin(), values.end(), group) != values.end(); };
		std::string text = InProgress(group) ? ", in progress" : ", no request";
		if (at(system.*Get(PclodHeapIndices{})) != ~0u) text += ", queued";
		if (at(system.*Get(PclodPageWaits{})) != ~0u) text += ", waiting for pages before its read";
		if ((system.*Get(PclodReadInFlight{}))(group)) text += ", read under way";
		if (storage.Reading(group)) text += ", read by the disk";
		if ((system.*Get(PclodReady{})).contains(group)) {
			text += ", read and parked";
			if (in(system.*Get(PclodReadyRetries{}))) text += " for the next tick";
			if (in(system.*Get(PclodReadyCredits{}))) text += " for free pages";
			if (const uint32_t page = at(system.*Get(PclodReadyWaitPages{})); page != ~0u) text += " for page " + std::to_string(page);
			if (const uint32_t parent = at(system.*Get(PclodReadyWaitParents{})); parent != ~0u) text += " for group " + std::to_string(parent);
		}
		if ((system.*Get(PclodPendingCommits{})).contains(group)) {
			text += ", committed";
			if (in(system.*Get(PclodUnsealed{}))) text += ", no upload batch closed since";
			text += (system.*Get(PclodCommitFences{})).contains(group) ? ", its uploads there" : ", its uploads not there";
		}
		return text;
	}

	// After a tick, on the system's own side.
	std::string Describe(uint32_t group) const {
		const FakeMesh& mesh = *storage.MeshOf(group);
		std::string text = "group " + std::to_string(group) + " (local " + std::to_string(group - mesh.base) + ": mesh " + (mesh.active ? "there" : "gone") +
			(storage.known.contains(mesh.base) == mesh.active ? "" : ", not told yet") + ", last changed at tick " + std::to_string(mesh.changedAt) +
			(IsResident(group) ? ", resident" : ", not resident") + (gpu.Resident(group) ? ", resident on the GPU" : ", not on the GPU") +
			Request(group) + ", pages";
		const auto& owned = system.*Get(PclodOwnedPages{});
		const auto pages = owned.find(group);
		if (pages == owned.end()) return text + " none)";
		const std::vector<uint64_t>& keys = system.*Get(PclodPageKeys{});
		const std::vector<uint32_t>& fetchers = system.*Get(PclodPageFetchers{});
		const auto& own = mesh.groupPages[group - mesh.base];
		for (size_t slot = 0; slot < pages->second.size() && slot < own.size(); ++slot) {
			const uint32_t page = pages->second[slot];
			text += " " + std::to_string(page) + " with mesh page " + std::to_string(own[slot]);
			if (page >= keys.size() || page >= fetchers.size()) continue;
			if (keys[page] == ~uint64_t{ 0 }) text += " (nobody's by now)";
			else if (keys[page] != PageKey(mesh.base, own[slot])) text += " (by now mesh page " + std::to_string(keys[page] & 0xFFFFFFFFu) + " of the mesh at " + std::to_string(keys[page] >> 32u) + ")";
			if (fetchers[page] != ~0u) text += " (being fetched by group " + std::to_string(fetchers[page]) + ")";
		}
		return text + (storage.maps.contains(group) ? ")" : ", no page map)");
	}

	std::string CheckSystem() {
#if CLOD_WITH_VIRTUAL_SHADOWS
		for (auto it = m_shadowPages.begin(); it != m_shadowPages.end();) {
			const auto part = std::ranges::find(storage.Meshes(), it->first, &FakeMesh::standIn);
			// Drawn without a part: again as soon as the system knows that the part is there.
			if (part != storage.Meshes().end() ? !m_partsKnown.contains(it->first) : !IsResident(it->first)) {
				++it;
				continue;
			}
			const auto& ready = system.*Get(PclodReadyShadows{});
			const uint32_t page = it->second & 0x3FFFu;
			if (page >= ready.size() || ready[page] == 0u) return "the shadow page drawn without " + Describe(it->first) + " to be redrawn once it is in, got no redraw";
			it = m_shadowPages.erase(it);
		}
#endif
		uint32_t inProgress = 0;
		std::map<uint32_t, std::pair<uint64_t, uint32_t>> keyOfPage; // page -> key, group
		const auto& ownedPages = system.*Get(PclodOwnedPages{});
		const auto& ownedKeys = system.*Get(PclodOwnedKeys{});
		for (const FakeMesh& mesh : storage.Meshes()) {
			for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) {
				inProgress += InProgress(group) ? 1u : 0u;
				const bool resident = IsResident(group);
				const std::string name = "group " + std::to_string(group) + " (local " + std::to_string(group - mesh.base) + ")";
				// A mesh that is gone keeps what no other group needs the room for (ReleaseUnwantedGroup), but not its pinned root.
				for (const uint32_t parent : storage.Parents(group)) {
					if (resident && storage.known.contains(mesh.base) && !IsResident(parent)) return "a resident group's parents resident, got " + name + " without group " + std::to_string(parent);
				}
				const auto pages = ownedPages.find(group);
				const auto keys = ownedKeys.find(group);
				if (resident && (pages == ownedPages.end() || !storage.maps.contains(group))) return "a resident group to own its pages and have a page map, got " + Describe(group);
				if (resident && storage.IsLink(group)) return "a link group with no residency of its own, got " + Describe(group) + " resident";
				if (pages == ownedPages.end()) continue;
				if (keys == ownedKeys.end() || keys->second.size() != pages->second.size() || keys->second.size() != mesh.groupPages[group - mesh.base].size()) return "a key for every page " + name + " owns, got another count";
				for (size_t slot = 0; slot < pages->second.size(); ++slot) {
					if (keys->second[slot] != PageKey(mesh.base, mesh.groupPages[group - mesh.base][slot])) return "the keys of " + name + "'s own mesh pages, got others";
					const auto [other, added] = keyOfPage.try_emplace(pages->second[slot], keys->second[slot], group);
					if (!added && other->second.first != keys->second[slot]) {
						return "one mesh page in physical page " + std::to_string(pages->second[slot]) + ", got two: of " + Describe(group) + " and " + Describe(other->second.second);
					}
				}
			}
		}
		const uint32_t counted = system.*Get(PclodInProgressCount{});
		if (counted != inProgress) return "the count of requests in progress to be " + std::to_string(inProgress) + ", got " + std::to_string(counted);
		return {};
	}

	// What is still held after every mesh is gone. Groups may keep pages that the LRU can give to others.
	std::string Left() const {
		if (!storage.Idle()) return "reads under way";
		if (const uint32_t n = system.*Get(PclodInProgressCount{}); n != 0u) return std::to_string(n) + " requests in progress";
		if (const size_t n = (system.*Get(PclodPendingCommits{})).size(); n != 0u) return std::to_string(n) + " groups waiting for their commit";
		if (const size_t n = (system.*Get(PclodPinnedGroups{})).size(); n != 0u) return std::to_string(n) + " groups in pinned pages";
		const uint32_t free = (system.*Get(PclodLruSize{}))(), pages = storage.GetCLodPagePool()->GetGeneralPageCount();
		if (free != pages) return std::to_string(free) + " of " + std::to_string(pages) + " pages free for reuse";
		return {};
	}

	Random m_random;
	const Scene& m_scene;
	bool m_cancelFrames = false, m_calm = false;
	uint32_t m_stall = 0;
	std::map<uint32_t, std::vector<uint32_t>> m_views;
	std::map<uint32_t, uint32_t> m_shadowPages; // by group: the page a shadow view drew without it
	uint32_t m_nextShadowPage = 0;
	std::set<uint32_t> m_partsKnown;     // the stand-ins of the parts whose load the system has heard of
	std::set<uint32_t> m_shown;          // the bases of the meshes that are drawn themselves
	std::map<uint32_t, uint32_t> m_uses; // by base: those draws, and the portals of shown meshes
	struct Sealed {
		std::vector<std::pair<uint32_t, std::optional<PageMap>>> changed; // the groups' page maps since the batch before; none: evicted
		std::set<uint32_t> drawn;
	};
	std::map<uint64_t, Sealed> m_atSeal; // by batch, until it arrives
	std::unordered_map<uint32_t, PageMap> m_lastMaps, m_gpuMaps;
	std::map<uint32_t, uint64_t> m_mapWriter;
	std::map<uint64_t, std::shared_ptr<clod::CLodUploadBatch>> m_lost; // given back or failed, and not there yet
	uint64_t m_sealed = 0, m_submitted = 0, m_needed = 0, m_applied = 0, m_drawnWriter = 0;
	std::list<std::pair<uint64_t, uint32_t>> m_fences; // value, tick
};

std::string RunAll(const Scene& scene, uint64_t seed, bool cancelFrames, bool onlyFirstParents, std::string& text) {
	text = scene.text;
	auto run = std::make_unique<StreamingRun>(scene, seed, cancelFrames);
	run->storage.onlyFirstParents = onlyFirstParents;
	std::string error;
	try {
		error = run->All();
	} catch (const std::exception& e) {
		error = std::string("no exception, got: ") + e.what();
	}
	text += ", tick " + std::to_string(run->tick) + " of " + std::to_string(scene.ticks);
	return error;
}

std::string CasePortals(uint64_t seed, std::string& text) {
	Scene scene = MakeScene(seed);
	AddRoots(scene, seed);
	if (seed % 2u == 0u) AddSecondParents(scene, seed);
	return RunAll(scene, seed, seed % 3u == 0u, false, text);
}
std::string CaseLateParts(uint64_t seed, std::string& text) {
	Scene scene = MakeScene(seed);
	AddRoots(scene, seed);
	if (seed % 2u == 0u) AddSecondParents(scene, seed);
	NameParts(scene, seed);
	return RunAll(scene, seed, seed % 3u == 0u, false, text);
}
// Ordinary meshes whose groups have several parents.
Scene MakeParentsScene(uint64_t seed) {
	Scene scene = MakeScene(seed);
	AddSecondParents(scene, seed);
	return scene;
}
std::string CaseParents(uint64_t seed, std::string& text) { return RunAll(MakeParentsScene(seed), seed, seed % 3u == 0u, false, text); }
// The same scenes find a system that knows one parent per group.
int ControlParents() {
	std::string text;
	uint32_t found = 0;
	for (uint64_t seed = 1000u; seed < 1005u; ++seed) found += RunAll(MakeParentsScene(seed), seed, false, true, text).empty() ? 0u : 1u;
	std::printf("CONTROL: one parent per group is found wrong in %u of 5 cases\n", found);
	return found >= 3u ? kPass : kBroken;
}
std::string CaseSmallPool(uint64_t seed, std::string& text) {
	Scene scene = MakeScene(seed);
	AddRoots(scene, seed);
	if (seed % 2u == 0u) AddSecondParents(scene, seed);
	auto run = std::make_unique<StreamingRun>(scene, seed, false);
	const std::string error = run->Rest();
	text = scene.text + ", " + run->text;
	return error;
}
std::string CaseResidency(uint64_t seed, std::string& text) { return RunAll(MakeScene(seed), seed, false, false, text); }
// Contract (ObserveUploadBatchTickets, RemoveSupersededCopies): a batch that was cancelled or failed is submitted again behind later ones,
// so nothing it carried is lost, and it brings back nothing they have written over.
std::string CaseCancelled(uint64_t seed, std::string& text) { return RunAll(MakeScene(seed), seed, true, false, text); }

// The model GPU notices what it is for: a resident group without its parent, one with another's page, and a write over a page in use.
int ControlResidency() {
	std::vector<FakeMesh> meshes(1);
	meshes[0].base = 64u;
	meshes[0].pageSizes = { 100u, 100u };
	meshes[0].groupPages = { { 0u }, { 1u } };
	clod::PagePool::Config config;
	config.slabSize = config.pinnedSlabSize = 256u * 1024u;
	config.bufferBytes.fill(1ull << 20u);
	config.numStreamingSlabs = 1u;
	config.initialStreamingSlabs = { 1u, 0u, 0u, 0u, 0u, 0u, 0u };
	FakeStorage storage(meshes, config, 1u);
	const auto slab = storage.GetCLodPagePool()->GetBuffer(0u);
	const auto bits = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, 64u, false);
	uint64_t batchId = 0;
	// One batch through the real upload stream: page contents, then the residency bits of groups 64 and 65.
	const auto apply = [&](ModelGpu& gpu, const std::vector<std::pair<uint64_t, uint64_t>>& pages, uint32_t nonResident, const std::unordered_map<uint32_t, PageMap>& maps) {
		clod::CLodUploadStream stream(64u * 1024u);
		for (const auto& [offset, key] : pages) {
			const uint64_t start[13] = { key, kPageMark, 0u, 0u, 0u, 0u, 0u, 0u, key >> 32u };
			stream.UploadData(start, sizeof(start), org::runtime::UploadTarget::FromShared(slab), offset);
		}
		const uint32_t words[3] = { ~0u, ~0u, nonResident };
		stream.UploadData(words, sizeof(words), org::runtime::UploadTarget::FromShared(bits), 0u);
		std::vector<uint32_t> none, retiring;
		const auto batch = stream.Seal(1u, ++batchId, none, retiring, 0u);
		return batch ? gpu.Apply(*batch, bits.get(), maps) : std::string("no batch");
	};
	const uint64_t root = PageKey(64u, 0u), leaf = PageKey(64u, 1u);
	const std::unordered_map<uint32_t, PageMap> maps{ { 64u, { { slab.get(), 0u, 100u, root } } }, { 65u, { { slab.get(), 16384u, 100u, leaf } } } };
	ModelGpu good(storage), alone(storage), wrong(storage);
	good.drawn = alone.drawn = wrong.drawn = { 64u };
	const std::string first = apply(good, { { 0u, root }, { 16384u, leaf } }, ~3u, maps);
	const bool orphan = !apply(alone, { { 0u, root }, { 16384u, leaf } }, ~2u, maps).empty();
	const bool mixed = !apply(wrong, { { 0u, root }, { 16384u, root } }, ~3u, maps).empty();
	const bool overwritten = !apply(good, { { 16384u, root } }, ~3u, maps).empty();
	if (!first.empty() || !orphan || !mixed || !overwritten) {
		std::printf("CONTROL FAILED: the model GPU: a good batch '%s', an orphan seen %d, a wrong page seen %d, an overwritten page seen %d\n", first.c_str(), orphan, mixed, overwritten);
		return kBroken;
	}
	return kPass;
}

// ---- lru

// Contract (CLodPageLRU.h): the front is the least recently used; Insert and Touch move a page to the back, Touch and Remove do
// nothing for an absent page, PopOldest returns the front and rotates it to the back, ~0u when there is none.
std::string CaseLru(uint64_t seed, std::string& text) {
	Random random(seed);
	clod::CLodPageLRU lru;
	std::list<uint32_t> model;
	const uint32_t pages = random.Chance(20) ? random.Range(1u, 2u) : random.Range(3u, 300u), steps = random.Range(1u, 2000u);
	const auto drop = [&](uint32_t page) {
		const auto it = std::find(model.begin(), model.end(), page);
		if (it == model.end()) return false;
		model.erase(it);
		return true;
	};
	for (uint32_t step = 0; step < steps; ++step) {
		const uint32_t page = random.Below(pages), op = random.Below(100u);
		text = std::to_string(pages) + " pages, step " + std::to_string(step) + ", operation " + std::to_string(op) + " on page " + std::to_string(page);
		if (op < 30u) {
			lru.Insert(page);
			drop(page);
			model.push_back(page);
		} else if (op < 50u) {
			lru.Touch(page);
			if (drop(page)) model.push_back(page);
		} else if (op < 70u) {
			lru.Remove(page);
			drop(page);
		} else if (op < 99u) {
			const uint32_t expected = model.empty() ? ~0u : model.front();
			if (!model.empty()) model.splice(model.end(), model, model.begin());
			if (const uint32_t got = lru.PopOldest(); got != expected) return "page " + std::to_string(expected) + " as the oldest, got " + std::to_string(got);
		} else {
			lru.Clear();
			model.clear();
		}
		if (lru.Size() != model.size()) return std::to_string(model.size()) + " pages tracked, got " + std::to_string(lru.Size());
		const bool has = std::find(model.begin(), model.end(), page) != model.end();
		if (lru.Contains(page) != has) return std::string("the page ") + (has ? "tracked" : "absent") + ", got the other";
	}
	for (const uint32_t expected : model) {
		if (const uint32_t got = lru.PopOldest(); got != expected) return "page " + std::to_string(expected) + " next in the final order, got " + std::to_string(got);
	}
	return {};
}

// ---- budget

// Contract (the result's names): each item gets between its minimum and its ideal, in its quanta; the total is what was handed out and
// stays in the budget unless the minima alone do not fit; with room for all, all get their ideal; else headroom is shared in proportion.
std::string CaseBudget(uint64_t seed, std::string& text) {
	Random random(seed);
	const uint32_t count = random.Chance(5) ? 0u : random.Range(1u, 12u);
	const uint32_t scale = random.Range(4u, 40u); // values up to 2^scale bytes
	const auto value = [&] { return random.Chance(15) ? 0u : random.Next() >> (64u - random.Range(1u, scale)); };
	std::vector<std::string> names;
	for (uint32_t i = 0; i < count; ++i) names.push_back("item" + std::to_string(i));
	std::vector<budget::ProportionalBudgetItem> items;
	std::vector<uint64_t> low, high, quanta;
	uint64_t minimum = 0, requested = 0;
	for (uint32_t i = 0; i < count; ++i) {
		budget::ProportionalBudgetItem item;
		item.id = names[i];
		item.idealBytes = value();
		item.minBytes = random.Chance(40) ? 0u : value() / 4u;
		if (random.Chance(40)) item.maxBytes = value();
		item.quantumBytes = random.Chance(30) ? random.Below(2u) : random.Chance(50) ? uint64_t{ 1 } << random.Below(17u) : random.Range(1u, 5000u);
		const uint64_t q = std::max<uint64_t>(item.quantumBytes, 1u);
		// The minimum up to a quantum, the rest down to one, and the minimum wins.
		const uint64_t least = (item.minBytes + q - 1u) / q * q;
		const uint64_t most = std::max(least, std::min(item.idealBytes, item.maxBytes) / q * q);
		low.push_back(least);
		high.push_back(most);
		quanta.push_back(q);
		minimum += least;
		requested += most;
		items.push_back(item);
	}
	uint64_t total = 0;
	switch (random.Below(6u)) {
	case 0: total = requested; break;
	case 1: total = requested - (requested > 0u ? 1u : 0u); break;
	case 2: total = minimum; break;
	case 3: total = minimum - (minimum > 0u ? 1u : 0u); break;
	case 4: total = value(); break;
	default: total = minimum + (requested > minimum ? random.Next() % (requested - minimum + 1u) : 0u); break;
	}
	text = std::to_string(count) + " items asking for " + std::to_string(requested) + " with minima of " + std::to_string(minimum) + ", budget " + std::to_string(total);
	const budget::ProportionalBudgetResult result = budget::AllocateProportionalBudget(items, total);
	if (result.requestedTotalBytes != requested || result.minimumTotalBytes != minimum) {
		return "totals of " + std::to_string(requested) + " and " + std::to_string(minimum) + ", got " + std::to_string(result.requestedTotalBytes) + " and " + std::to_string(result.minimumTotalBytes);
	}
	if (result.allocations.size() != count) return "one allocation an item, got " + std::to_string(result.allocations.size());
	if (result.fitsRequestedBudget != (total >= requested) || result.satisfiesMinimumBudget != (total >= minimum)) return "flags for what fits, got others";
	uint64_t sum = 0;
	for (uint32_t i = 0; i < count; ++i) {
		const budget::ProportionalBudgetAllocation& got = result.Find(names[i]);
		const std::string name = names[i] + " (from " + std::to_string(low[i]) + " to " + std::to_string(high[i]) + " in steps of " + std::to_string(quanta[i]) + ")";
		if (got.idealBytes != high[i] || got.allocatedBytes < low[i] || got.allocatedBytes > high[i]) return name + " inside its bounds, got " + std::to_string(got.allocatedBytes);
		if (got.allocatedBytes % quanta[i] != 0u) return name + " in whole steps, got " + std::to_string(got.allocatedBytes);
		if (total >= requested && got.allocatedBytes != high[i]) return name + " at its ideal when all fits, got " + std::to_string(got.allocatedBytes);
		if (total < minimum && got.allocatedBytes != low[i]) return name + " at its minimum when not even those fit, got " + std::to_string(got.allocatedBytes);
		if (total >= minimum && total < requested) {
			const double share = static_cast<double>(low[i]) + static_cast<double>(total - minimum) * (static_cast<double>(high[i] - low[i]) / static_cast<double>(requested - minimum));
			if (std::fabs(static_cast<double>(got.allocatedBytes) - share) > 2.0 * static_cast<double>(quanta[i]) + 1.0) {
				return name + " within two steps of its share " + std::to_string(share) + ", got " + std::to_string(got.allocatedBytes);
			}
		}
		sum += got.allocatedBytes;
	}
	if (result.allocatedTotalBytes != sum) return "a total of " + std::to_string(sum) + ", got " + std::to_string(result.allocatedTotalBytes);
	if (total >= minimum && sum > total) return "no more than the budget handed out, got " + std::to_string(sum);
	return {};
}

// ---- pagepool

// Contract (CLodPagePool.h): a page is a place of its class's size in one slab; growth stops at numStreamingSlabs, or when the last
// of the pool's buffers is full; a page's address is never 0 and names its buffer and offset; a converted slab keeps its place, and its first page ID while it has enough of them; nothing else moves.
std::string CasePagePool(uint64_t seed, std::string& text) {
	Random random(seed);
	clod::PagePool::Config config;
	config.slabSize = 256u * 1024u << random.Below(2u);
	config.pinnedSlabSize = 256u * 1024u;
	config.numStreamingSlabs = random.Range(1u, 6u);
	config.initialStreamingSlabs = {};
	for (uint32_t i = random.Below(config.numStreamingSlabs + 1u); i > 0u; --i) ++config.initialStreamingSlabs[random.Range(0u, 6u)];
	// From buffers that hold one slab to buffers that hold them all.
	for (uint64_t& bytes : config.bufferBytes) bytes = 512ull * 1024u << random.Below(6u);
	config.debugName = "PclodPagePool";
	clod::PagePool pool(config);
	struct Place {
		const org::Resource* slab = nullptr;
		uint64_t offset = 0;
		uint32_t size = 0;
		bool operator==(const Place&) const = default;
	};
	const auto placeOf = [&](uint32_t page) { return Place{ pool.GetPageBuffer(page).get(), pool.GetPageByteOffset(page), pool.GetPageSize(page) }; };
	std::map<uint32_t, Place> general, pinned; // page -> where it was when it came
	const auto adopt = [&](const std::vector<uint32_t>& pages, uint32_t size) -> std::string {
		if (pages.size() != config.slabSize / size) return std::to_string(config.slabSize / size) + " pages of " + std::to_string(size) + " bytes, got " + std::to_string(pages.size());
		for (const uint32_t page : pages) {
			if (!general.try_emplace(page, placeOf(page)).second || pinned.contains(page)) return "new page IDs, got " + std::to_string(page) + " again";
			if (placeOf(page).size != size) return "pages of the class asked for, got " + std::to_string(placeOf(page).size) + " bytes";
		}
		return {};
	};
	for (const auto& slab : pool.GetGeneralSlabs()) {
		for (uint32_t i = 0; i < slab.pageCount; ++i) general.emplace(slab.firstPageID + i, placeOf(slab.firstPageID + i));
	}
	const uint32_t steps = random.Range(5u, 60u);
	for (uint32_t step = 0; step < steps; ++step) {
		const uint32_t op = random.Below(100u), before = pool.GetGeneralSlabCount();
		text = std::to_string(before) + " of " + std::to_string(config.numStreamingSlabs) + " slabs, step " + std::to_string(step) + ", operation " + std::to_string(op);
		static constexpr uint32_t kSizes[] = { 0u, 4096u, 8192u, 16384u, 16385u, 32768u, 65536u, 131072u, 262144u, 262145u, 524288u };
		const uint32_t size = kSizes[random.Below(static_cast<uint32_t>(std::size(kSizes)))];
		const bool valid = size >= 4096u && size <= 262144u && (size & (size - 1u)) == 0u; // a class
		if (op < 20u) {
			const std::vector<uint32_t> pages = pool.GrowGeneralPageClass(size);
			if (!valid || before == config.numStreamingSlabs) {
				if (!pages.empty() || pool.GetGeneralSlabCount() != before) return "a growth by " + std::to_string(size) + "-byte pages refused, got " + std::to_string(pages.size()) + " pages";
			} else if (pages.empty()) {
				if (pool.GetBufferCount() != clod::PagePool::kMaxBuffers || pool.CanGrow()) return "a slab while the pool can add a buffer, got none";
			} else if (std::string error = adopt(pages, size); !error.empty()) {
				return error;
			}
		} else if (op < 40u) {
			const uint32_t slab = random.Below(pool.GetSlabCount() + 2u);
			const auto slabs = pool.GetGeneralSlabs();
			const auto info = std::find_if(slabs.begin(), slabs.end(), [&](const auto& each) { return each.slabIndex == slab; });
			const Place before = info == slabs.end() ? Place{} : placeOf(info->firstPageID);
			const std::vector<uint32_t> pages = pool.ConvertGeneralSlab(slab, size);
			if (!valid || info == slabs.end()) {
				if (!pages.empty()) return "a conversion of slab " + std::to_string(slab) + " to " + std::to_string(size) + "-byte pages refused, got " + std::to_string(pages.size()) + " pages";
			} else {
				for (uint32_t i = 0; i < info->pageCount; ++i) general.erase(info->firstPageID + i);
				if (std::string error = adopt(pages, size); !error.empty()) return error;
				if (general[pages.front()].slab != before.slab || general[pages.front()].offset != before.offset) return "a converted slab in its place, got another";
				if (pages.size() <= info->pageCount && pages.front() != info->firstPageID) return "a converted slab with its first page, got another";
				// A page number the slab no longer uses is no page.
				if (info->pageCount > pages.size() && pool.GetPageSize(info->firstPageID + info->pageCount - 1u) != 0u) return "no page past a converted slab's last, got one";
			}
		} else if (op < 75u) {
			std::vector<uint32_t> bytes(random.Range(1u, 6u));
			for (uint32_t& b : bytes) b = random.Range(0u, 262144u) >> random.Below(8u);
			const std::vector<uint32_t> pages = pool.AllocatePinnedPages(bytes);
			if (pages.empty() && pool.GetBufferCount() == clod::PagePool::kMaxBuffers) continue; // full
			if (pages.size() != bytes.size()) return std::to_string(bytes.size()) + " pinned pages, got " + std::to_string(pages.size());
			for (size_t i = 0; i < pages.size(); ++i) {
				if (general.contains(pages[i]) || !pinned.try_emplace(pages[i], placeOf(pages[i])).second) return "pinned pages of nobody else, got page " + std::to_string(pages[i]) + " again";
				if (placeOf(pages[i]).size < bytes[i]) return "a pinned page for " + std::to_string(bytes[i]) + " bytes, got one of " + std::to_string(placeOf(pages[i]).size);
			}
		} else {
			std::vector<uint32_t> pages;
			for (const auto& [page, place] : pinned) {
				if (random.Chance(40)) pages.push_back(page);
			}
			pool.FreePinnedPages(pages);
			for (const uint32_t page : pages) pinned.erase(page);
		}

		if (pool.GetGeneralSlabCount() > config.numStreamingSlabs || pool.GetGeneralSlabs().size() != pool.GetGeneralSlabCount()) return "at most the configured streaming slabs, got more";
		if (pool.GetGeneralPageCount() != general.size()) return std::to_string(general.size()) + " general pages, got " + std::to_string(pool.GetGeneralPageCount());
		std::map<std::pair<const org::Resource*, uint64_t>, uint32_t> places; // no two at one place, and none reaching into the next
		for (const auto* pages : { &general, &pinned }) {
			for (const auto& [page, place] : *pages) {
				if (!(placeOf(page) == place)) return "page " + std::to_string(page) + " where it was, got it elsewhere";
				if (place.slab == nullptr || place.size == 0u) return "page " + std::to_string(page) + " in a slab, got none";
				const uint32_t address = pool.GetPageAddress(page);
				if (address == 0u || address >> clod::PagePool::kPageAddressBits != 0u ||
					pool.GetBuffer(address >> clod::PagePool::kPageAddressOffsetBits).get() != place.slab ||
					uint64_t{ address & ((1u << clod::PagePool::kPageAddressOffsetBits) - 1u) } << clod::PagePool::kPageAddressStepShift != place.offset) {
					return "an address that names the place of page " + std::to_string(page) + ", got " + std::to_string(address);
				}
				if (!places.emplace(std::pair{ place.slab, place.offset }, place.size).second) return "pages at places of their own, got two at one";
			}
		}
		for (auto it = places.begin(); it != places.end(); ++it) {
			const auto next = std::next(it);
			if (next != places.end() && next->first.first == it->first.first && it->first.second + it->second > next->first.second) return "pages apart, got one reaching into the next";
			if (it->first.second + it->second > dynamic_cast<const org::BufferBase*>(it->first.first)->GetBufferSize()) return "pages inside their slab, got one past its end";
		}
	}
	return {};
}

// ----

struct Property {
	const char* name;
	std::string (*run)(uint64_t seed, std::string& text);
	uint32_t count;
	std::vector<uint64_t> known; // seeds that found a bug, run first by default
};

constexpr uint64_t kMaxGrowth = 2ull << 30u; // bytes the cases may leave behind in all

uint64_t PrivateBytes() {
	PROCESS_MEMORY_COUNTERS_EX counters{};
	counters.cb = sizeof(counters);
	if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) return 0u;
	return counters.PrivateUsage;
}

const Property kProperties[] = {
	// Chains with three pages of a class at the slab cap (pclod-10).
	{ "residency", &CaseResidency, 60u, { 50087u, 50246u, 50679u, 50928u, 50954u } },
	{ "cancelled", &CaseCancelled, 40u, { 50503u, 50679u } },
	{ "parents", &CaseParents, 60u, {} },
	{ "portals", &CasePortals, 60u, {} },
	{ "lateparts", &CaseLateParts, 100u, {} },
	{ "smallpool", &CaseSmallPool, 20u, {} },
	{ "lru", &CaseLru, 400u, {} },
	{ "budget", &CaseBudget, 200000u, {} },
	{ "pagepool", &CasePagePool, 100u, {} },
};

int RunProperty(int argc, char** argv, org::Runtime& runtime) {
	const std::string_view name = argc > 1 ? argv[1] : "";
	const auto property = std::find_if(std::begin(kProperties), std::end(kProperties), [&](const Property& p) { return name == p.name; });
	if (property == std::end(kProperties)) {
		std::puts("usage: pclod_streaming_random residency|cancelled|parents|portals|lateparts|smallpool|lru|budget|pagepool [seed] [count]");
		return kBroken;
	}
	const uint64_t firstSeed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000u;
	const bool counted = argc > 3;
	const uint32_t count = counted ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : property->count;
	if (const int control = ControlResidency(); control != kPass) return control;
	if (property->run == &CaseParents) {
		if (const int control = ControlParents(); control != kPass) return control;
	}
	std::puts("CONTROL ok");

	const auto start = std::chrono::steady_clock::now();
	const uint64_t before = PrivateBytes();
	const uint32_t known = counted ? 0u : static_cast<uint32_t>(property->known.size());
	int failures = 0;
	uint32_t done = 0;
	for (; done < known + count && failures < kMaxFailures; ++done) {
		if (!counted && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > kSecondsPerProperty) break;
		const uint64_t seed = done < known ? property->known[done] : firstSeed + (done - known);
		std::string text;
		const std::string error = property->run(seed, text);
		if (counted && count <= 20u) std::printf("case %llu: %s\n", static_cast<unsigned long long>(seed), text.c_str());
		if (!error.empty()) {
			++failures;
			std::printf("BUG pclod_%s: expected %s [seed %llu; %s]\n", property->name, error.c_str(), static_cast<unsigned long long>(seed), text.c_str());
		}
		// No frame ends here, so the case's buffers are freed now. One call seals what is marked, the next frees it, and that can mark more.
		if (done % 16u == 15u || property->count < 1000u) {
			for (int i = 0; i < 4; ++i) runtime.Retire();
			if (const uint64_t now = PrivateBytes(); now > before + kMaxGrowth) {
				std::printf("stopped after %u of %u cases: they left %llu MB behind; run fewer at a time\n", done + 1u, known + count,
					static_cast<unsigned long long>((now - before) >> 20u));
				return kBroken;
			}
		}
	}
	std::printf("%s: %u cases, %d failures\n", property->name, done, failures);
	return failures == 0 ? kPass : kBug;
}

int Run(int argc, char** argv) {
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
	const auto policy = org::runtime::CreateDefaultUploadPolicyService(runtime->Uploads());
	policy->Initialize();
	org::runtime::SetActiveUploadPolicyService(policy.get());
	struct Reset {
		~Reset() { org::runtime::SetActiveUploadPolicyService(nullptr); }
	} reset;
	return RunProperty(argc, argv, *runtime);
}

} // namespace

int main(int argc, char** argv) {
	spdlog::set_level(spdlog::level::off); // refused and failed reads are warned about by design
	int result = kBroken;
	try {
		result = Run(argc, argv);
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
