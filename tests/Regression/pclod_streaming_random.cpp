// Review 2026-12-26 round 4, area pclod: CLod's streaming over random requests, reads and mesh changes, against simple models.
//
//   pclod_streaming_random <property> [seed] [count]
//
//   residency   the real CLodStreamingSystem and PagePool with a storage whose reads, failures and upload fences come at random. A
//               model GPU applies the upload batches: what a part's directory says is there is there, contents and owner; the old bits
//               and page map say the same; a group it may draw has its parents; and no page is written over that a frame can still
//               find. Some parts are forked, and the active branches change. Reports of use come late, cut short, or not at all
//   cancelled   the same, with frames that give their upload batches back or lose them on the submission thread
//   parents     both, with groups that several coarser ones refine into: resident only with all of them, and every surface drawn once
//   portals     the same, some without several parents, with merged roots whose link groups have portals into shared parts: what the GPU sees draws every surface once
//               at any cut, whichever parts are in, and enters a part only when it is in as far as the portal needs. A shadow page
//               drawn without a group is given to the redraw when the group comes in
//   lateparts   the same, with parts that are loaded when a view asks for them, at any time and some never: until then a group that is
//               never resident stands for the part, and what stands in for its portals is drawn
//   smallpool   a root and parts larger than the pool, looked at without moving: what is drawn comes to rest
//   model       CLodPageResidency over random parts: after every step the old tables' bits, made from its changes, are its state and keep their rule
//   tickcost    a service pass costs the same with ten times the pages in, all in use and nothing changing
//   budget      AllocateProportionalBudget: bounds, quanta, sums, flags and shares
//   pagepool    PagePool's pages never overlap, stay where they are and always have memory while slabs come, go and change class
//   fullpool    with every class wanting more than there is, each gets pages and the slabs come to rest
//   pack        the pages of a whole cache take what their classes say, and few slabs more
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
#include <deque>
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

#include "VirtualGeometry/Streaming/CLodPageStreamer.h"
#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#include "VirtualGeometry/Streaming/CLodUploadStream.h"

#include "../Support/RandomPart.h"
#include "FakeSlabMemory.h"
#include "pclod_page_residency.h"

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
PCLOD_EXPOSE(PclodIdleMs, m_idlePageMs, uint64_t PclodSystem::*);
PCLOD_EXPOSE(PclodSeconds, m_seconds, std::function<double()> PclodSystem::*);
PCLOD_EXPOSE(PclodServiceWork, RunStreamingServiceWork, void (PclodSystem::*)());
PCLOD_EXPOSE(PclodUploadStream, m_uploadStream, std::unique_ptr<org::clod::CLodUploadStream> PclodSystem::*);
PCLOD_EXPOSE(PclodStreamer, m_streamer, org::clod::CLodPageStreamer PclodSystem::*);
PCLOD_EXPOSE(PclodRequests, m_decodedRequests, std::vector<org::clod::CLodDecodedRequest> PclodSystem::*);
PCLOD_EXPOSE(PclodUseReports, m_useReports, org::clod::CLodUseReportReader PclodSystem::*);
PCLOD_EXPOSE(PclodUseBatch, m_decodedUseReports, std::vector<std::vector<uint32_t>> PclodSystem::*);
PCLOD_EXPOSE(PclodBatches, m_uploadBatchQueue, PclodBatchQueue PclodSystem::*);
PCLOD_EXPOSE(PclodNextBatch, m_nextUploadBatchId, std::atomic<uint64_t> PclodSystem::*);
PCLOD_EXPOSE(PclodUploadFence, m_streamingUploadCompletionFenceHandle, rhi::Timeline PclodSystem::*);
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
constexpr double kSecondsPerTick = 1.0 / 120.0; // of the services under test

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

std::atomic<uint64_t> g_framesSubmitted = 0; // one with every tick; three are in flight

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
	services.frameProgress = [] { return clod::CLodFrameProgress{ g_framesSubmitted, g_framesSubmitted - std::min<uint64_t>(g_framesSubmitted, 3u) }; };
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

// ---- Geometry storage: meshes that are random parts (RandomPart.h), whose reads end when the test says so.

constexpr uint64_t kPageMark = 0x21454741502D4350ull; // follows the key, at every step of a page
constexpr uint32_t kMarkStep = 4096u;                 // every page starts on a multiple of this
constexpr uint32_t kDirectoryOffset = 192u;           // in a root page
constexpr uint32_t kReferences = 3u;                  // in front of it, the first one last

uint64_t PageKey(uint32_t part, uint32_t entry) { return uint64_t{ part } << 32u | entry; }

struct FakeMesh {
	uint32_t base = 0;      // its first group
	uint32_t part = 0;      // its number
	randompart::Part tree;
	bool active = false;
	bool wanted = false;    // active, or will be once it is loaded
	uint32_t changedAt = 0; // the tick active last changed
	bool placed = true;     // drawn itself, not only through portals: its base is kept
	struct Portal {
		uint32_t part = 0;         // the base of the mesh it enters
		float entryError = 0.0f;   // in that mesh
	};
	std::map<uint32_t, std::vector<Portal>> portals; // by local group: the link groups, which have no pages and no children
	uint32_t standIn = 0;    // of a part that is loaded by name (PartNamed): the group that stands for it. 0: it was there from the start
	uint32_t standInPart = 0; // its number, before it is loaded and after
	enum class Load : uint8_t { No, Asked, Done, Failed } load = Load::Done;
	uint32_t loadTicks = 0;  // until the load that was asked for ends
	uint32_t loadPriority = 0;
	bool failureTold = false; // the system has taken the event of the failure
	const clod::CLodPartPages& Pages() const { return *tree.pages; }
	clod::CLodPartReference Reference(uint32_t place) const { return { part * 7u + place + 1u, part * 5u + place + 1u }; }
	uint32_t Count() const { return static_cast<uint32_t>(tree.groups.size()); }
	uint32_t EntryOf(uint32_t local) const { return Pages().entryOfGroup[local]; }
	const std::vector<uint32_t>& Parents(uint32_t local, uint32_t branches) const { return tree.ParentsOf(local, branches); }
	bool Top(uint32_t local, uint32_t branches = 3u) const { return Parents(local, branches).empty(); }
	std::set<uint32_t> Ancestors(uint32_t local, uint32_t branches) const {
		std::set<uint32_t> all;
		for (const uint32_t parent : Parents(local, branches)) {
			all.insert(parent);
			all.merge(Ancestors(parent, branches));
		}
		return all;
	}
	// Of what stands in for the group. A parent comes before its children.
	float Error(uint32_t local) const { return Top(local) ? FLT_MAX : static_cast<float>(Count() - local); }
	// A page as its file has it: nobody's, with an empty directory in the root page.
	std::vector<std::byte> Content(uint32_t entry) const {
		std::vector<std::byte> bytes(Pages().pages[entry].bytes);
		for (uint32_t at = 0; at + 2u * sizeof(uint64_t) <= bytes.size(); at += kMarkStep) {
			const uint64_t mark[2] = { PageKey(part, entry), kPageMark + at };
			std::memcpy(bytes.data() + at, mark, sizeof(mark));
		}
		clod::CLodPartPageHeader header;
		header.contentStamp = 1u;
		header.entry = static_cast<uint16_t>(entry);
		if (entry == 0u) {
			header.directoryEntries = static_cast<uint16_t>(Pages().EntryCount());
			header.directoryOffset = static_cast<uint16_t>(kDirectoryOffset / clod::CLOD_PAGE_SECTION_UNIT);
		}
		std::memcpy(bytes.data() + clod::PagePool::kPageOwnerByteOffset, &header, sizeof(header));
		return bytes;
	}
};

class FakeStorage final : public clod::ICLodGeometryStorage {
public:
	FakeStorage(std::vector<FakeMesh> meshes, const clod::PagePool::Config& pool, uint64_t seed)
		: m_meshes(std::move(meshes)), m_pool(std::make_unique<clod::PagePool>(pool)), m_random(seed) {
		uint32_t parts = 0u;
		for (const FakeMesh& mesh : m_meshes) {
			parts = std::max({ parts, mesh.part + 1u, mesh.standInPart + 1u });
			if (mesh.standIn != 0u) PartEvent(clod::CLodStreamingDomainEventKind::PartNamed, mesh);
		}
		roots = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, uint64_t{ parts } * 4u, false);
	}
	void PartEvent(clod::CLodStreamingDomainEventKind kind, const FakeMesh& part) {
		clod::CLodStreamingDomainEvent event;
		event.kind = kind;
		event.standInPart = part.standInPart;
		event.priority = part.loadPriority;
		m_events.push_back(std::move(event));
	}
	void RequestCLodPart(uint32_t standInPart, uint32_t priority) override {
		const auto part = std::ranges::find_if(m_meshes, [&](const FakeMesh& mesh) { return mesh.standIn != 0u && mesh.standInPart == standInPart; });
		if (part == m_meshes.end()) {
			error = "a request for a part by the number that stands for it, got part " + std::to_string(standInPart);
			return;
		}
		if (part->failureTold) error = "no request for a part that failed, got one for part " + std::to_string(standInPart);
		part->loadPriority = std::max(part->loadPriority, priority);
		if (part->load != FakeMesh::Load::No) return;
		part->load = FakeMesh::Load::Asked;
		part->loadTicks = m_random.Below(20u);
	}
	// As CLodGeometryStore: the part is in the roots' portals, and active with them, before its event.
	void ServiceCLodParts() override {
		if (timed) return;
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
	bool timed = false;        // do nothing for each mesh in a pass: its time is taken
	bool straight = false;     // reads for kept pages go into the pool, not through the CPU
	uint32_t branches = 3u;    // that the system said last
	std::set<uint32_t> known;  // the bases of the meshes that are there, by the events the system has taken
	std::string error;         // a call that makes no sense
	std::function<std::string(uint32_t, std::span<const std::byte>)> writeStraight; // to a page of the pool
	std::shared_ptr<org::Buffer> roots; // on the GPU, a word by part

	std::vector<FakeMesh>& Meshes() { return m_meshes; }
	const std::vector<FakeMesh>& Meshes() const { return m_meshes; }
	const FakeMesh* MeshOf(uint32_t group) const {
		for (const FakeMesh& mesh : m_meshes) {
			if (group >= mesh.base && group < mesh.base + mesh.Count()) return &mesh;
		}
		return nullptr;
	}
	const FakeMesh* OfPart(uint32_t part) const {
		const auto found = std::ranges::find(m_meshes, part, &FakeMesh::part);
		return found == m_meshes.end() ? nullptr : &*found;
	}
	void SetActive(FakeMesh& mesh, bool active) {
		mesh.wanted = active;
		if (mesh.load != FakeMesh::Load::Done) return;
		mesh.active = active;
		mesh.changedAt = m_ticks;
		clod::CLodStreamingDomainEvent event;
		event.kind = active ? clod::CLodStreamingDomainEventKind::PartActivated : clod::CLodStreamingDomainEventKind::PartDeactivated;
		event.maxTraversalDepth = 8;
		event.streamed = { .part = mesh.part, .pages = mesh.tree.pages, .keepBase = mesh.placed };
		event.streamed.references = std::make_shared<const std::vector<clod::CLodPartReference>>(std::vector{ mesh.Reference(0u), mesh.Reference(1u), mesh.Reference(2u) });
		if (mesh.placed) {
			// Never a link group: those have nothing to read.
			for (uint32_t local = 1u; local < mesh.Count(); ++local) {
				if (mesh.EntryOf(local) == clod::CLodPartPages::kNoEntry) continue;
				event.streamed.earlyPages.push_back({ .page = CLodPackEntryName(mesh.EntryOf(local), mesh.part), .branches = 3u });
				break;
			}
		}
		m_events.push_back(std::move(event));
	}
	bool Idle() const { return m_reads.empty() && m_completions.empty(); }

	// A tick of the disk: reads end in any order.
	void Tick() {
		++m_ticks;
		++g_framesSubmitted;
		for (auto it = m_reads.begin(); it != m_reads.end();) {
			if (it->second.ticks > 0u) {
				--it->second.ticks;
				++it;
				continue;
			}
			m_completions.push_back(Finish(it->second.request));
			it = m_reads.erase(it);
		}
	}

	void GetCLodStreamingDomainSnapshot(clod::CLodStreamingDomainSnapshot& snapshot) const override { // read once, before any mesh
		snapshot = {};
		for (const FakeMesh& mesh : m_meshes) {
			if (mesh.standIn == 0u) continue;
			snapshot.parts.push_back({ .standInPart = mesh.standInPart });
		}
	}
	void DrainCLodStreamingDomainEvents(std::vector<clod::CLodStreamingDomainEvent>& out, uint64_t& generation) override {
		if (!timed) known.clear();
		for (FakeMesh& mesh : std::span(m_meshes).first(timed ? 0u : m_meshes.size())) {
			if (mesh.active) known.insert(mesh.base);
			mesh.failureTold = mesh.load == FakeMesh::Load::Failed;
		}
		out = std::exchange(m_events, {});
		generation = ++m_generation;
	}
	std::vector<uint32_t> Parents(uint32_t group, uint32_t ofBranches) const {
		const FakeMesh* mesh = MeshOf(group);
		if (!mesh) return {};
		std::vector<uint32_t> parents = mesh->Parents(group - mesh->base, ofBranches);
		for (uint32_t& parent : parents) parent += mesh->base;
		return parents;
	}
	std::set<uint32_t> WithAncestors(uint32_t group) const {
		std::set<uint32_t> all{ group };
		if (const FakeMesh* mesh = MeshOf(group)) {
			for (const uint32_t local : mesh->Ancestors(group - mesh->base, branches)) all.insert(mesh->base + local);
		}
		return all;
	}
	// What traversal asks for when it wants a group: its first page, or the number that stands for a part that is not loaded.
	uint32_t PageOf(uint32_t group) const {
		if (const FakeMesh* mesh = MeshOf(group)) return CLodPackEntryName(mesh->EntryOf(group - mesh->base), mesh->part);
		const auto part = std::ranges::find(m_meshes, group, &FakeMesh::standIn);
		return CLodPackEntryName(0u, part->standInPart);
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
	// A link group's targets, as the page writer finds them: of those groups, the ones no other implies. Empty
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
				implied.insert_range(Parents(each, 3u));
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
		out.append_range(Parents(group, 3u));
		return out;
	}
	void SetCLodActiveBranches(uint32_t active) override { branches = active; }
	clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const override {
		clod::CLodStreamingDebugStats stats;
		stats.queuedRequests = static_cast<uint32_t>(m_reads.size());
		stats.queuedOrInFlightReads = static_cast<uint32_t>(m_reads.size());
		stats.completedResults = static_cast<uint32_t>(m_completions.size());
		stats.ioAdmissionTarget = admission;
		stats.ioWorkerCount = 1;
		stats.ioTaskBatchSize = 1;
		return stats;
	}
	void ProcessCLodDiskStreamingIO() override {}
	void QueueCLodPageReads(std::vector<clod::CLodPageReadRequest> requests, std::vector<bool>& accepted) override {
		accepted.clear();
		for (clod::CLodPageReadRequest& request : requests) {
			const FakeMesh* mesh = OfPart(CLodEntryNamePart(request.page));
			const uint32_t entry = CLodEntryNameEntry(request.page);
			const std::string name = "page " + std::to_string(entry) + " of part " + std::to_string(CLodEntryNamePart(request.page));
			if (!mesh || entry >= mesh->Pages().EntryCount() || mesh->Pages().pages[entry].setPlace != 0u) {
				error = "reads of pages that are there, by the first of a set, got " + name;
				return;
			}
			if (!request.poolPages.empty() && request.poolPages.size() != mesh->Pages().pages[entry].setCount) error = "a pool page for each page of the set at " + name;
			if (m_reads.contains(request.page)) error = "one read at a time of a page, got two of " + name;
			accepted.push_back(!(faults && m_random.Chance(3)));
			if (accepted.back()) m_reads.try_emplace(request.page, std::move(request), m_random.Below(maxReadTicks + 1u));
		}
	}
	void DrainCompletedCLodPageReads(std::vector<clod::CLodPageReadCompletion>& out) override { out = std::exchange(m_completions, {}); }
	void SetCLodRootPageAddress(uint32_t part, uint32_t address) override {
		if (m_upload) m_upload(&address, sizeof(address), org::runtime::UploadTarget::FromShared(roots), size_t{ part } * 4u);
	}
	void SetCLodPageAddresses(uint32_t, uint32_t, std::span<const uint32_t>) override {}
	bool Reading(uint32_t page) const { return m_reads.contains(page); }
	bool IsCLodGpuDirectReadEnabled() const override { return straight; }
	std::pair<std::size_t, std::size_t> GetPendingCLodGpuReadCounts() const override { return { 0u, 0u }; }
	bool LaunchPendingCLodGpuReads(org::modules::FileReadFencePoint) override { return false; }
	void InvalidateCLodDiskStreamingPipeline() override {}
	clod::PagePool* GetCLodPagePool() const override { return m_pool.get(); }
	void SetCLodStreamingUploadFunction(clod::PagePool::UploadFn fn) override { m_upload = std::move(fn); }
	void SetCLodStreamingWakeFunction(std::function<void()>) override {}

private:
	struct Read {
		clod::CLodPageReadRequest request;
		uint32_t ticks = 0; // left
	};
	clod::CLodPageReadCompletion Finish(const clod::CLodPageReadRequest& request) {
		const FakeMesh& mesh = *OfPart(CLodEntryNamePart(request.page));
		const uint32_t entry = CLodEntryNameEntry(request.page);
		clod::CLodPageReadCompletion completion;
		completion.page = request.page;
		const uint32_t dice = m_random.Below(100u);
		completion.success = !(faults && dice < 5u);
		if ((faults && dice >= 5u && dice < 10u) || (!mesh.active && dice >= 10u && dice < 50u)) {
			completion.success = false;
			completion.cancelled = true;
		}
		if (!completion.success && (request.poolPages.empty() || m_random.Chance(50))) return completion;
		for (uint32_t i = 0; i < mesh.Pages().pages[entry].setCount; ++i) {
			std::vector<std::byte> bytes = mesh.Content(entry + i);
			completion.bytes += bytes.size();
			// A read that fails can have written before.
			if (!request.poolPages.empty()) {
				if (std::string wrong = writeStraight(request.poolPages[i], bytes); !wrong.empty()) error = wrong;
			} else {
				completion.pageBlobs.push_back(std::move(bytes));
			}
		}
		completion.inPool = completion.success && !request.poolPages.empty();
		if (entry == 0u) completion.directoryByteOffset = kDirectoryOffset;
		return completion;
	}

	std::vector<FakeMesh> m_meshes;
	std::unique_ptr<clod::PagePool> m_pool;
	clod::PagePool::UploadFn m_upload;      // the system's upload stream; none once it shuts down
	Random m_random;
	std::vector<clod::CLodStreamingDomainEvent> m_events;
	std::vector<clod::CLodPageReadCompletion> m_completions;
	std::map<uint32_t, Read> m_reads; // by page
	uint64_t m_generation = 0;
	uint32_t m_ticks = 0;
};

// ---- The model GPU: applies upload batches in the order they are submitted, as the copy queue does, and reads as a frame would.
//
// Contract (CLodPageStreamer.h): what a part's directory says is there is there, with its contents and its owner; traversal draws a group
// whose page is there, so the pages of its parents must be too; and no page is written over before the frames are done that could find it.
class ModelGpu {
public:
	ModelGpu(const FakeStorage& storage, fakeslabs::Memories memories) : m_storage(storage), m_memories(std::move(memories)) {
		for (uint32_t i = 0; i < storage.GetCLodPagePool()->GetBufferCount(); ++i) m_buffers.push_back(storage.GetCLodPagePool()->GetBuffer(i).get());
	}

	std::set<uint32_t> drawn;  // the meshes that frames draw
	uint32_t branches = 3u;    // and in which branches
	uint32_t tick = 0;
	// Between a batch that was lost and its replay the state may be a mixture: only what is written over is looked at.
	bool inTransit = false;

	std::string Apply(const clod::CLodUploadBatch& batch) {
		const std::string id = " (upload batch " + std::to_string(batch.ticket->batchId) + ")";
		for (const clod::CLodUploadCopy& copy : batch.copies) {
			void* mapped = nullptr;
			copy.staging->GetAPIResource().Map(&mapped, 0, 0);
			if (mapped == nullptr) return "a staging page to map" + id;
			const std::string error = Write(copy.destination.get(), copy.destinationOffset, { static_cast<const std::byte*>(mapped) + copy.stagingOffset, copy.size });
			copy.staging->GetAPIResource().Unmap(0, 0);
			if (!error.empty()) return error + id;
		}
		const std::string error = Look();
		return error.empty() || inTransit ? std::string() : error + id;
	}
	// As a read straight into the pool does, on a queue of its own.
	std::string WriteStraight(uint32_t poolPage, std::span<const std::byte> bytes) {
		const uint32_t address = m_storage.GetCLodPagePool()->GetPageAddress(poolPage);
		return Write(m_buffers[Buffer(address)], Offset(address), bytes);
	}

	// Not for a link group, which has no page, nor for the number that stands for a part.
	bool Resident(uint32_t group) const {
		const FakeMesh* mesh = m_storage.MeshOf(group);
		const uint32_t entry = mesh != nullptr ? mesh->EntryOf(group - mesh->base) : clod::CLodPartPages::kNoEntry;
		return entry != clod::CLodPartPages::kNoEntry && FindPage(mesh->part, entry) != 0u;
	}

	// CLodFindPage of clodPartAccess.hlsli.
	uint32_t FindPage(uint32_t part, uint32_t entry) const {
		const uint32_t root = Load(m_storage.roots.get(), part * 4u, 0u);
		if (root == 0u || root == clod::CLOD_DIRECTORY_UNLOADABLE) return 0u; // the latter of a part that cannot be loaded
		clod::CLodPartPageHeader header;
		const std::vector<std::byte>& memory = Memory(m_buffers[Buffer(root)]);
		const uint64_t at = Offset(root);
		if (at + clod::PagePool::kPageOwnerByteOffset + sizeof(header) > memory.size()) return 0u;
		std::memcpy(&header, memory.data() + at + clod::PagePool::kPageOwnerByteOffset, sizeof(header));
		if (header.owner != part || header.entry != 0u || entry >= header.directoryEntries) return 0u;
		if (entry == 0u) return root;
		const uint32_t word = Load(m_buffers[Buffer(root)], at + header.directoryOffset * clod::CLOD_PAGE_SECTION_UNIT + entry * 4u, 0u);
		return word == clod::CLOD_DIRECTORY_UNLOADABLE ? 0u : word;
	}

private:
	static constexpr uint32_t kFramesInFlight = 3u;
	struct Seen {
		uint32_t size = 0;
		uint64_t key = 0;
		uint32_t directoryEntries = 0; // of a root page
	};

	static uint32_t Buffer(uint32_t address) { return address >> clod::PagePool::kPageAddressOffsetBits; }
	static uint64_t Offset(uint32_t address) { return uint64_t{ address & ((1u << clod::PagePool::kPageAddressOffsetBits) - 1u) } << clod::PagePool::kPageAddressStepShift; }
	const std::vector<std::byte>& Memory(const org::Resource* resource) const {
		static const std::vector<std::byte> none;
		const auto found = m_memory.find(resource);
		return found == m_memory.end() ? none : found->second;
	}
	uint32_t Load(const org::Resource* resource, uint64_t offset, uint32_t otherwise) const {
		const std::vector<std::byte>& memory = Memory(resource);
		uint32_t word = otherwise;
		if (offset + 4u <= memory.size()) std::memcpy(&word, memory.data() + offset, 4u);
		return word;
	}
	// A word of a root page's directory, or a reference in front of it, is written in place, whether or not frames read it.
	static bool InDirectory(const Seen& page, uint64_t at, uint64_t begin, uint64_t end) {
		return page.directoryEntries != 0u && begin >= at + kDirectoryOffset - kReferences * sizeof(clod::CLodPartReference) && end <= at + kDirectoryOffset + page.directoryEntries * 4u;
	}
	static std::string Name(uint64_t key) { return "page " + std::to_string(key & 0xFFFFFFFFu) + " of part " + std::to_string(key >> 32u); }

	std::string Write(const org::Resource* resource, uint64_t begin, std::span<const std::byte> bytes) {
		const uint64_t end = begin + bytes.size();
		std::string error;
		if (const auto buffer = std::ranges::find(m_buffers, resource); buffer != m_buffers.end()) {
			const uint32_t index = static_cast<uint32_t>(buffer - m_buffers.begin());
			if (!(*m_memories)[index]->Has(begin) || !(*m_memories)[index]->Has(end - 1u)) return "writes to memory that is there, got one at " + std::to_string(begin);
			for (const auto& [address, page] : m_seen) {
				const uint64_t at = Offset(address);
				if (Buffer(address) != index || at >= end || at + page.size <= begin) continue;
				if (InDirectory(page, at, begin, end)) continue;
				return "no write to a page that the GPU can find, got one over " + Name(page.key);
			}
			for (auto gone = m_gone.begin(); gone != m_gone.end();) {
				const auto& [since, page] = gone->second;
				if (since + kFramesInFlight <= tick) {
					gone = m_gone.erase(gone);
					continue;
				}
				const uint64_t at = Offset(gone->first);
				if (Buffer(gone->first) == index && at < end && at + page.size > begin && !InDirectory(page, at, begin, end))
					return "no write to a page that frames in flight can have found, got one over " + Name(page.key) + " " + std::to_string(tick - since) + " ticks later";
				++gone;
			}
		}
		std::vector<std::byte>& memory = m_memory[resource];
		if (memory.size() < end) memory.resize(end, std::byte{ 0 });
		std::memcpy(memory.data() + begin, bytes.data(), bytes.size());
		return error;
	}

	// How often a view that wants the groups with errors above wanted draws each surface, by the shaders' rule: a cluster hides when the
	// group it refines into is wanted and in, or for a link group its targets are. A group's clusters draw when it
	// is wanted and in. A link group's portals open when it is wanted, its targets are in, and so is the group
	// whose clusters stand for it. A surface is a group's own finest clusters, here one per group, or what a link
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
			const bool open = usable(local) && (portals == mesh.portals.end() || mesh.Top(local) || Resident(mesh.base + mesh.Parents(local, 3u).front()));
			// The clusters over a piece of the surface: the group's own, and in each coarser group those that refine into the next.
			std::string wrong;
			const auto climb = [&](const auto& self, uint32_t child, uint32_t draws, const std::string& line) -> void {
				for (const uint32_t parent : mesh.Parents(child, 3u)) {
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

	// The first thing wrong with what a frame would find.
	std::string Look() {
		std::string error;
		std::map<uint32_t, Seen> seen;
		for (const FakeMesh& mesh : m_storage.Meshes()) {
			const clod::CLodPartPages& pages = mesh.Pages();
			for (uint32_t entry = 0; entry < pages.EntryCount(); ++entry) {
				const uint32_t address = FindPage(mesh.part, entry);
				if (address == 0u) continue;
				const auto [other, isNew] = seen.try_emplace(address, Seen{ pages.pages[entry].bytes, PageKey(mesh.part, entry), entry == 0u ? pages.EntryCount() : 0u });
				if (!isNew && error.empty()) error = "one page at a place, got two: " + Name(other->second.key) + " and " + Name(PageKey(mesh.part, entry));
				if (error.empty()) error = LookAt(address, other->second);
			}
			if (error.empty()) error = LookAtPart(mesh);
		}
		for (const auto& [address, page] : m_seen) {
			if (!seen.contains(address)) m_gone[address] = { tick, page };
		}
		m_seen = std::move(seen);
		for (const FakeMesh& mesh : m_storage.Meshes()) {
			if (!mesh.placed || !drawn.contains(mesh.base) || mesh.Pages().forked) continue;
			for (const float wanted : { 0.0f, 3.0f, 9.0f }) {
				if (error.empty()) error = Cover(mesh, wanted, "", 9.0f - wanted);
			}
		}
		return error;
	}
	std::string LookAt(uint32_t address, const Seen& page) const {
		if (!(*m_memories)[Buffer(address)]->Has(Offset(address))) return "memory where the GPU finds " + Name(page.key);
		const org::Resource* const buffer = m_buffers[Buffer(address)];
		const std::vector<std::byte>& memory = Memory(buffer);
		const uint64_t begin = Offset(address);
		if (begin + page.size > memory.size()) return "the contents of " + Name(page.key) + " where the GPU finds it, got nothing";
		if (const uint32_t owner = Load(buffer, begin + clod::PagePool::kPageOwnerByteOffset, 0u); owner != page.key >> 32u) return "the owner of " + Name(page.key) + ", got part " + std::to_string(owner);
		for (uint32_t at = 0; at + 2u * sizeof(uint64_t) <= page.size; at += kMarkStep) {
			uint64_t mark[2];
			std::memcpy(mark, memory.data() + begin + at, sizeof(mark));
			if (mark[0] != page.key || mark[1] != kPageMark + at) return "the contents of " + Name(page.key) + " where the GPU finds it, got " + (mark[1] - kPageMark < page.size ? Name(mark[0]) : "others") + " at " + std::to_string(at);
		}
		return {};
	}
	// A part's references, sets and parents.
	std::string LookAtPart(const FakeMesh& mesh) const {
		const clod::CLodPartPages& pages = mesh.Pages();
		if (const uint32_t root = FindPage(mesh.part, 0u); root != 0u) {
			for (uint32_t place = 0; place < kReferences; ++place) {
				const uint64_t at = Offset(root) + kDirectoryOffset - (place + 1u) * sizeof(clod::CLodPartReference);
				const clod::CLodPartReference wanted = mesh.Reference(place), got{ Load(m_buffers[Buffer(root)], at, 0u), Load(m_buffers[Buffer(root)], at + 4u, 0u) };
				if (got.part != wanted.part || got.rootSlot != wanted.rootSlot) return "reference " + std::to_string(place) + " of part " + std::to_string(mesh.part) + " with its root page";
			}
		}
		for (uint32_t entry = 0; entry < pages.EntryCount(); entry += pages.pages[entry].setCount) {
			const std::string name = Name(PageKey(mesh.part, entry));
			const bool in = FindPage(mesh.part, entry) != 0u;
			for (uint32_t i = 0; i < pages.pages[entry].setCount; ++i) {
				const uint32_t address = FindPage(mesh.part, entry + i);
				if ((address != 0u) != in) return "all pages of a set or none, got only some of that at " + name;
			}
			if (!in) continue;
			for (const uint32_t local : pages.Groups(entry)) {
				const uint32_t group = mesh.base + local;
				for (const uint32_t parent : m_storage.Parents(group, branches)) {
					if (!Resident(parent)) return "the parents of a group the GPU sees resident to be resident, got group " + std::to_string(group) + " without group " + std::to_string(parent);
				}
			}
		}
		return {};
	}

	const FakeStorage& m_storage;
	fakeslabs::Memories m_memories;
	std::vector<const org::Resource*> m_buffers; // the pool's
	std::unordered_map<const org::Resource*, std::vector<std::byte>> m_memory;
	std::map<uint32_t, Seen> m_seen;                         // by address: what the last frame could find
	std::map<uint32_t, std::pair<uint32_t, Seen>> m_gone;    // by address: what it could until then, and since when it cannot
};

// What shaders/clodUsedPages.hlsl reports, frame by frame.
class ModelUse {
public:
	std::vector<uint32_t> Frame(uint32_t wantedRestart, const std::set<uint32_t>& now, uint32_t capacity) {
		const bool restart = m_restart != wantedRestart;
		m_restart = wantedRestart;
		m_sequence = restart ? 1u : m_sequence + 1u;
		m_epochFrame = restart ? 1u : m_epochFrame + 1u;
		const bool epochEnds = m_epochFrame >= CLOD_USE_EPOCH_FRAMES;
		if (epochEnds) m_epochFrame = 0u;
		if (restart) {
			m_known.clear();
			m_epoch.clear();
		}
		m_epoch.insert(now.begin(), now.end());
		std::vector<uint32_t> changes;
		for (const uint32_t address : now) if (!m_known.contains(address)) changes.push_back(address | CLOD_USE_REPORT_STARTED);
		for (const uint32_t address : m_known) if (epochEnds && !m_epoch.contains(address)) changes.push_back(address);
		std::vector<uint32_t> report(CLOD_USE_REPORT_HEADER_WORDS);
		report[CLOD_USE_REPORT_COUNT] = static_cast<uint32_t>(changes.size()); // also those that do not fit
		report[CLOD_USE_REPORT_SEQUENCE] = m_sequence;
		report[CLOD_USE_REPORT_RESTART] = m_restart;
		if (changes.size() > capacity) changes.resize(capacity);
		for (const uint32_t change : changes) {
			const uint32_t address = change & ~CLOD_USE_REPORT_STARTED;
			if ((change & CLOD_USE_REPORT_STARTED) != 0u) m_known.insert(address);
			else m_known.erase(address);
		}
		report.append_range(changes);
		if (epochEnds) m_epoch.clear();
		return report;
	}

private:
	uint32_t m_restart = 0, m_sequence = 0, m_epochFrame = 0;
	std::set<uint32_t> m_known, m_epoch;
};

// ---- residency, cancelled

struct Scene {
	std::vector<FakeMesh> meshes;
	clod::PagePool::Config pool;
	fakeslabs::Memories memories;
	uint32_t slabs = 0;
	uint32_t admission = 1, readTicks = 0, budget = 1, uploadLag = 0, ticks = 0, reportCapacity = 0;
	bool straight = false;
	std::string text;
};

struct SceneKind {
	bool secondParents = false;
	bool roots = false;          // over the meshes, which are then the parts that their portals open
	bool named = false;          // some of the parts are not there until a view asks for them
	bool forgetSecondParents = false;
};

// The slabs that all pages of a class together need, if nothing else is in them.
std::vector<uint32_t> StreamingSizes(const clod::PagePool::Config& pool) {
	std::vector<uint32_t> sizes;
	for (uint32_t c = 0u; c < pool.pageSizes.size(); ++c)
		if ((pool.classes[0] >> c & 1u) != 0u) sizes.push_back(pool.pageSizes[c]);
	return sizes;
}
uint32_t SlabBytesFor(const clod::PagePool::Config& pool, uint32_t size) { return size <= pool.largestSmallPage ? std::min(pool.smallSlabSize, pool.slabSize) : pool.slabSize; }
uint32_t SlabsFor(const clod::PagePool::Config& pool, const std::vector<uint32_t>& pageBytes) {
	uint32_t slabs = 0;
	uint64_t smallBytes = 0; // bytes of small slabs
	uint32_t below = 0;
	for (const uint32_t size : StreamingSizes(pool)) {
		const uint32_t count = static_cast<uint32_t>(std::ranges::count_if(pageBytes, [&](uint32_t bytes) { return bytes > below && bytes <= size; }));
		const uint32_t slab = SlabBytesFor(pool, size), needed = (count + slab / size - 1u) / (slab / size);
		if (slab < pool.slabSize) smallBytes += uint64_t{ needed } * slab;
		else slabs += needed;
		below = size;
	}
	return slabs + static_cast<uint32_t>((smallBytes + pool.slabSize - 1u) / pool.slabSize);
}

// The sizes of all pages that a group's page needs, with it: what it waits for, and the base.
void AddClosure(const FakeMesh& mesh, uint32_t entry, std::set<uint32_t>& entries) {
	const clod::CLodPartPages& pages = mesh.Pages();
	const auto add = [&](const auto& self, uint32_t each) -> void {
		if (!entries.insert(each).second) return;
		for (const uint32_t word : pages.Dependencies(each)) self(self, CLodCache::PartDependencyEntry(word));
	};
	add(add, 0u);
	for (const uint32_t base : pages.baseEntries) add(add, base);
	add(add, entry);
}
std::vector<uint32_t> BytesOf(const FakeMesh& mesh, const std::set<uint32_t>& entries) {
	std::vector<uint32_t> bytes;
	for (const uint32_t entry : entries) {
		for (uint32_t i = 0; i < mesh.Pages().pages[entry].setCount; ++i) bytes.push_back(mesh.Pages().pages[entry + i].bytes);
	}
	return bytes;
}

// A mesh of which every group fits a slab of each class, with all that it waits for.
FakeMesh MakeMesh(Random& random, const randompart::Shape& wanted, const clod::PagePool::Config& pool, uint32_t& bigPages) {
	randompart::Shape shape = wanted;
	for (;;) {
		FakeMesh mesh;
		uint32_t big = bigPages, page = 0;
		mesh.tree = randompart::Make(shape, [&](uint32_t n) { return random.Below(n); }, [&]() -> uint32_t {
			if (page++ == 0u) return random.Range(600u, 20000u); // the root page's directory has to fit
			static constexpr uint32_t kSizes[] = { 128u, 1000u, 16383u, 16384u, 16385u, 20000u, 32768u };
			if (big != 0u && random.Chance(3)) { // two fill their slab
				--big;
				return 70000u;
			}
			return kSizes[random.Below(static_cast<uint32_t>(std::size(kSizes)))];
		});
		bool fits = mesh.tree.pages != nullptr;
		for (uint32_t local = 0; fits && local < mesh.Count(); ++local) {
			if (mesh.EntryOf(local) == clod::CLodPartPages::kNoEntry) continue;
			std::set<uint32_t> entries;
			AddClosure(mesh, mesh.EntryOf(local), entries);
			std::map<uint32_t, uint32_t> classes;
			const std::vector<uint32_t> sizes = StreamingSizes(pool);
			for (const uint32_t bytes : BytesOf(mesh, entries)) ++classes[*std::ranges::lower_bound(sizes, bytes)];
			for (const auto& [size, count] : classes) fits &= count <= SlabBytesFor(pool, size) / size;
			fits &= mesh.Ancestors(local, 3u).size() <= 8u;
		}
		if (fits) {
			bigPages = big;
			return mesh;
		}
		shape.groups = std::max(shape.groups * 3u / 4u, shape.links + 2u);
	}
}

Scene MakeScene(uint64_t seed, const SceneKind& kind) {
	Random random(seed);
	Scene scene;
	const bool large = random.Chance(30);
	scene.pool.slabSize = 256u * 1024u;
	scene.pool.smallSlabSize = scene.pool.slabSize >> random.Below(2u);
	scene.pool.pinnedSlabSize = 256u * 1024u;
	for (uint32_t c = 8u; c < scene.pool.pageSizes.size(); ++c) scene.pool.pageSizes[c] = (c - 7u) * 16u * 1024u + 64u * 1024u; // to 128 KiB: a slab has two pages at least
	const bool halfSteps = random.Chance(50);
	scene.pool.classes[0] = halfSteps ? clod::PagePool::kAllClasses : clod::PagePool::PowersOfTwo(scene.pool.pageSizes);
	scene.pool.pinnedBytes = 16ull << 20u; // more than a scene pins
	// As many slabs as there are classes, or a few more.
	scene.slabs = (large ? 5u : 4u) + (halfSteps ? 2u : 0u) + (random.Chance(50) ? 0u : random.Below(4u));
	scene.pool.streamingBytes = uint64_t{ scene.slabs } * scene.pool.slabSize;
	scene.memories = fakeslabs::Install(scene.pool);
	scene.pool.debugName = "PclodPool";

	uint32_t base = 64u, part = random.Below(5u), bigPages = large ? 2u : 0u, totalGroups = 0;
	const auto place = [&](FakeMesh mesh) {
		mesh.base = base;
		mesh.part = part;
		base += mesh.Count() + (random.Chance(50) ? 0u : random.Below(40u)); // neighbours, or apart
		part += random.Range(1u, 3u);
		totalGroups += mesh.Count();
		scene.meshes.push_back(std::move(mesh));
	};
	const auto shapeOf = [&](uint32_t groups) {
		randompart::Shape shape;
		shape.groups = groups;
		shape.hierarchyPages = random.Chance(50) ? 0u : random.Range(1u, 3u);
		shape.secondParentChance = kind.secondParents ? 50u : 0u;
		shape.forgetSecondParents = kind.forgetSecondParents;
		return shape;
	};
	const uint32_t meshCount = random.Range(1u, 4u);
	for (uint32_t m = 0; m < meshCount; ++m) {
		randompart::Shape shape = shapeOf(random.Chance(10) ? 1u : random.Range(2u, 40u));
		shape.forked = !kind.roots && !kind.secondParents && random.Chance(25);
		place(MakeMesh(random, shape, scene.pool, bigPages));
	}
	if (kind.roots) {
		for (FakeMesh& mesh : scene.meshes) mesh.placed = random.Chance(15);
		// One to three roots, whose last groups are link groups, some with nothing to stand in for them.
		for (uint32_t r = random.Range(1u, 3u); r > 0u; --r) {
			randompart::Shape shape = shapeOf(random.Range(3u, 16u));
			shape.links = random.Range(1u, shape.groups / 2u);
			FakeMesh root = MakeMesh(random, shape, scene.pool, bigPages);
			for (uint32_t local = 0; local < root.Count(); ++local) {
				if (root.EntryOf(local) != clod::CLodPartPages::kNoEntry) continue;
				for (uint32_t i = random.Range(1u, 3u); i > 0u; --i) {
					const FakeMesh& into = scene.meshes[random.Below(meshCount)];
					// The coarsest groups and up to three more.
					const float entry = random.Chance(40) ? FLT_MAX : static_cast<float>(into.Count()) - 0.5f - static_cast<float>(random.Below(std::min(into.Count(), 4u)));
					root.portals[local].push_back({ into.base, entry });
				}
			}
			place(std::move(root));
		}
	}
	uint32_t named = 0;
	if (kind.named) {
		// A group stands for each, behind all the meshes.
		uint32_t next = base + 1u + random.Below(70u);
		for (FakeMesh& mesh : scene.meshes) {
			if (mesh.placed || !random.Chance(80)) continue;
			mesh.standIn = next++;
			mesh.standInPart = mesh.part;
			mesh.load = FakeMesh::Load::No;
			++named;
		}
	}
	scene.admission = random.Chance(20) ? 1u : random.Range(2u, 32u);
	scene.readTicks = random.Below(8u);
	scene.budget = random.Chance(20) ? 1u : random.Range(2u, 64u);
	scene.uploadLag = random.Below(5u);
	scene.ticks = random.Range(60u, 260u);
	scene.reportCapacity = random.Chance(30) ? random.Range(1u, 6u) : 1000u;
	scene.straight = random.Chance(40);
	scene.text = std::to_string(scene.meshes.size()) + " meshes of " + std::to_string(totalGroups) + " groups, " + std::to_string(scene.meshes.size() - meshCount) + " roots, " +
		std::to_string(named) + " parts by name, at most " + std::to_string(scene.slabs) + " slabs, " + std::to_string(scene.admission) + " reads of up to " +
		std::to_string(scene.readTicks) + " ticks" + (scene.straight ? ", kept pages straight into the pool" : "") + ", budget " + std::to_string(scene.budget) + ", upload lag " +
		std::to_string(scene.uploadLag) + ", reports of " + std::to_string(scene.reportCapacity);
	return scene;
}

class StreamingRun {
public:
	StreamingRun(const Scene& scene, uint64_t seed, bool cancelFrames)
		: storage(scene.meshes, scene.pool, seed ^ 0x51u), gpu(storage, scene.memories), m_random(seed ^ 0xA7u), m_scene(scene), m_cancelFrames(cancelFrames) {
		storage.admission = scene.admission;
		storage.maxReadTicks = scene.readTicks;
		storage.straight = scene.straight;
		storage.writeStraight = [this](uint32_t page, std::span<const std::byte> bytes) { return gpu.WriteStraight(page, bytes); };
		system.SetGeometryStorage(&storage);
		system.*Get(PclodUploadStream{}) = std::make_unique<clod::CLodUploadStream>(256u * 1024u);
		system.*Get(PclodSeconds{}) = [this] { return tick * kSecondsPerTick; };
		// Pages go while the pool has room too, at any moment of a run.
		if (seed % 3u != 0u) system.*Get(PclodIdleMs{}) = seed % 3u * 350u;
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
			if (m_random.Chance(1u)) {
				// Another view mode. Views of the old one have ended.
				system.SetActiveBranches(m_random.Range(1u, 3u));
				m_views.clear();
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
		// One mesh comes back, and one of its groups is looked at until it is there. Its chain fits the pool.
		FakeMesh* returning = nullptr;
		do returning = &storage.Meshes()[m_random.Below(static_cast<uint32_t>(storage.Meshes().size()))];
		while (!returning->placed);
		FakeMesh& mesh = *returning;
		if (!mesh.portals.empty() && !PortalsFit(mesh)) return {};
		// Its stand-in stays for a part that failed.
		for (const auto& [_, portals] : mesh.portals) {
			for (const FakeMesh::Portal& portal : portals) {
				if (storage.MeshOf(portal.part)->load == FakeMesh::Load::Failed) return {};
			}
		}
		Toggle(mesh);
		m_views.clear();
		const uint32_t wanted = mesh.base + mesh.Count() - 1u;
		if ((ClusterLODGroupBranches(mesh.tree.groups.back().flags) & storage.branches) == 0u) system.SetActiveBranches(3u); // else no view asks for it
		m_views[mesh.base] = { wanted };
		bool there = false;
		for (uint32_t t = 0; t < 600u && !there; ++t) {
			LookAround();
			if (std::string error = Tick(); !error.empty()) return error;
			const std::vector<uint32_t> asked = storage.Asked(wanted);
			there = std::all_of(asked.begin(), asked.end(), [this](uint32_t group) { return IsResident(group) && gpu.Resident(group); });
		}
		if (!there) {
			std::string chain;
			for (const uint32_t group : storage.Asked(wanted)) {
				for (const uint32_t each : storage.WithAncestors(group)) chain += " | " + Describe(each);
			}
			return "a group asked for each tick to be resident within 600 ticks of a mesh's return, got its chain at" + chain + ", batches closed up to " +
				std::to_string(m_sealed) + " and there up to " + std::to_string(m_applied);
		}
		// The GPU's state is the system's once the uploads are through.
		for (uint32_t t = 0; t < 30u; ++t) {
			if (std::string error = Tick(); !error.empty()) return error;
		}
		for (const FakeMesh& each : storage.Meshes()) {
			for (uint32_t entry = 0; entry < each.Pages().EntryCount(); ++entry) {
				const bool there = gpu.FindPage(each.part, entry) != 0u;
				if (there != Streamer().IsPublished(CLodPackEntryName(entry, each.part))) {
					return "the GPU to find what the system says once all uploads are done, got otherwise " + Streamer().Describe(CLodPackEntryName(entry, each.part));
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
		// Slabs that a class does not need any more go to another only after they were idle for the pool's settle time, and that happens for
		// one class after the other before all have what they need.
		std::map<uint32_t, uint32_t> changes;
		std::vector<bool> before;
		uint32_t resident = 0;
		for (uint32_t t = 0; t < 3000u; ++t) {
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
			for (size_t i = 0; t >= 2400u && i < now.size(); ++i) {
				if (now[i] != before[i]) ++changes[static_cast<uint32_t>(i)];
			}
			before = std::move(now);
		}
		text = std::to_string(resident) + " of " + std::to_string(before.size()) + " groups in at the end";
		uint32_t portalGroups = 0, portalGroupsIn = 0, coarsest = 0;
		for (const FakeMesh& mesh : storage.Meshes()) {
			for (const auto& [local, _] : mesh.portals) {
				const std::vector<uint32_t> asked = storage.Asked(mesh.base + local);
				++portalGroups;
				portalGroupsIn += std::all_of(asked.begin(), asked.end(), [this](uint32_t group) { return gpu.Resident(group); }) ? 1u : 0u;
			}
			for (uint32_t local = 0; mesh.placed && local < mesh.Count(); ++local) coarsest += mesh.Top(local) && !storage.IsLink(mesh.base + local) && !gpu.Resident(mesh.base + local) ? 1u : 0u;
		}
		text += ", " + std::to_string(portalGroupsIn) + " of " + std::to_string(portalGroups) + " link groups open";
		if (coarsest != 0u) return "the coarsest groups of every mesh in, got " + std::to_string(coarsest) + " missing";
		// Contract (CLodPageStreamer::IsShortOfPages): what was read and finds no page in a full pool says so, and nothing does where all is in.
		const uint32_t refused = Streamer().GetFigures().ready;
		text += ", " + std::to_string(refused) + " loads without a page";
		if (refused != 0u && !Streamer().IsShortOfPages()) return "short of pages, got not short with " + text;
		if (resident == before.size() && Streamer().IsShortOfPages()) return "not short of pages with all in, got short with " + text;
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
	const clod::CLodPageStreamer& Streamer() const { return system.*Get(PclodStreamer{}); }
	bool IsResident(uint32_t group) const {
		const FakeMesh* mesh = storage.MeshOf(group);
		return mesh != nullptr && mesh->EntryOf(group - mesh->base) != clod::CLodPartPages::kNoEntry && Streamer().IsPublished(storage.PageOf(group));
	}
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
	// Whether all that a root's link groups can need fits the pool with a slab to spare.
	bool PortalsFit(const FakeMesh& mesh) const {
		std::set<uint32_t> needed;
		for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) {
			if (!storage.IsLink(group)) needed.insert(group);
		}
		for (const auto& [_, portals] : mesh.portals) {
			for (const FakeMesh::Portal& portal : portals) needed.merge(storage.Needed(portal));
		}
		std::vector<uint32_t> bytes;
		for (const FakeMesh& owner : storage.Meshes()) {
			std::set<uint32_t> entries;
			for (const uint32_t group : needed) {
				if (storage.MeshOf(group) == &owner && !storage.IsLink(group)) AddClosure(owner, owner.EntryOf(group - owner.base), entries);
			}
			bytes.append_range(BytesOf(owner, entries));
		}
		return SlabsFor(m_scene.pool, bytes) < m_scene.slabs;
	}

	// What a frame reports: the pages it wants, and those that it drew from.
	void LookAround() {
		auto& requests = system.*Get(PclodRequests{});
		const auto ask = [&](uint32_t page) { requests.push_back({ .page = page, .priority = m_random.Range(1u, 65535u) }); };
#if CLOD_WITH_VIRTUAL_SHADOWS
		const auto drawShadow = [&](uint32_t waitsFor, uint32_t names) {
			if (!m_shadowPages.emplace(waitsFor, m_nextShadowPage).second) return;
			if (CLodEntryNameEntry(waitsFor) == 0u && !m_partsKnown.contains(CLodEntryNamePart(waitsFor)) && std::ranges::any_of(storage.Meshes(), [&](const FakeMesh& mesh) { return mesh.standIn != 0u && mesh.part == CLodEntryNamePart(waitsFor); }))
				m_shadowsWithoutPart.insert(waitsFor);
			org::vsm::VsmPredictedPage page;
			page.dependencyKey = names;
			page.physicalClipmapVirtualLow = m_nextShadowPage++ & 0x3FFFu;
			(system.*Get(PclodRecordShadows{}))({ &page, 1u });
		};
#endif
		std::set<uint32_t> used;
		for (const FakeMesh& mesh : storage.Meshes()) {
			std::vector<uint32_t>& view = m_views[mesh.base];
			if (!m_calm && (view.empty() || m_random.Chance(12))) {
				view.clear();
				for (uint32_t i = m_random.Below(5u); i > 0u; --i) view.push_back(mesh.base + m_random.Below(mesh.Count()));
			}
			if (!mesh.active && !m_random.Chance(3)) continue; // a late report still names a mesh that is gone
			std::vector<uint32_t> asked;
			for (const uint32_t wanted : view) {
				if (mesh.Pages().forked && (ClusterLODGroupBranches(mesh.tree.groups[wanted - mesh.base].flags) & storage.branches) == 0u) continue;
				std::ranges::copy(storage.Asked(wanted), std::back_inserter(asked));
			}
			for (const uint32_t wanted : asked) {
				const uint32_t page = storage.PageOf(wanted);
				if (!gpu.Resident(wanted)) {
#if CLOD_WITH_VIRTUAL_SHADOWS
					// The readback trails: the page may be in by now, and then the shadow page is redrawn at once.
					drawShadow(page, page);
#endif
					ask(page);
				}
				for (const uint32_t group : storage.WithAncestors(wanted)) {
					if (!gpu.Resident(group)) continue;
					const uint32_t name = storage.PageOf(group);
					if (const uint32_t address = gpu.FindPage(CLodEntryNamePart(name), CLodEntryNameEntry(name)); address != 0u) used.insert(address);
				}
			}
		}
		// A frame with tables from before a part was loaded still names its stand-in.
		for (const FakeMesh& part : storage.Meshes()) {
			if (m_calm || part.standIn == 0u || part.load != FakeMesh::Load::Done || !m_random.Chance(3)) continue;
			const uint32_t standIn = CLodPackEntryName(0u, part.standInPart);
#if CLOD_WITH_VIRTUAL_SHADOWS
			if (m_partsKnown.contains(part.standInPart)) drawShadow(standIn, standIn);
#endif
			ask(standIn);
		}
		// The report comes later, and some are lost.
		m_reports.push_back(m_use.Frame((system.*Get(PclodUseReports{})).RestartNumber(), used, m_scene.reportCapacity));
		if (!m_calm && m_random.Chance(4)) m_reports.erase(m_reports.begin() + m_random.Below(static_cast<uint32_t>(m_reports.size())));
		while (m_reports.size() > 3u || (!m_reports.empty() && m_random.Chance(50))) {
			(system.*Get(PclodUseBatch{})).push_back(std::move(m_reports.front()));
			m_reports.pop_front();
		}
	}

	std::string Tick() {
		++tick;
		gpu.tick = tick;
		storage.Tick();
		for (const FakeMesh& part : storage.Meshes()) {
			if (part.standIn != 0u && part.load == FakeMesh::Load::Done) m_partsKnown.insert(part.standInPart); // the service takes the events first
		}
		(system.*Get(PclodServiceWork{}))();
		fakeslabs::Settle(*storage.GetCLodPagePool());
		if (!storage.error.empty()) return storage.error;
		const uint64_t sealed = (system.*Get(PclodNextBatch{})).load();
		if (sealed != m_sealed) {
			m_atSeal[sealed] = { storage.known, storage.branches };
			m_sealed = sealed;
		}
		if (std::string error = CheckSystem(); !error.empty()) return error;
		return Render();
	}

	void Arrive(uint64_t id) {
		const auto sealed = m_atSeal.find(id);
		if (sealed == m_atSeal.end()) return;
		if (id > m_drawnWriter) {
			m_drawnWriter = id;
			gpu.drawn = sealed->second.drawn;
			gpu.branches = sealed->second.branches;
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
			Arrive(lost.first);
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
					Arrive(id);
					// The GPU has the state of its newest batch once no batch up to it, or up to one that took over some of its bytes, is lost.
					m_needed = std::max({ m_needed, id, batch->supersededBy });
					m_applied = std::max(m_applied, id);
					gpu.inTransit = m_applied < m_needed || (!m_lost.empty() && m_lost.begin()->first <= m_needed);
					if (std::string error = gpu.Apply(*batch); !error.empty()) {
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

	std::string Describe(uint32_t group) const {
		const FakeMesh* const mesh = storage.MeshOf(group);
		if (!mesh) return "the stand-in group " + std::to_string(group);
		return "group " + std::to_string(group) + " (local " + std::to_string(group - mesh->base) + ": mesh " + (mesh->active ? "there" : "gone") +
			(storage.known.contains(mesh->base) == mesh->active ? "" : ", not told yet") + ", last changed at tick " + std::to_string(mesh->changedAt) +
			(IsResident(group) ? ", resident" : ", not resident") + (gpu.Resident(group) ? ", resident on the GPU" : ", not on the GPU") +
			(storage.IsLink(group) ? ", a link group)" : ", " + Streamer().Describe(storage.PageOf(group)) + (storage.Reading(storage.PageOf(group)) ? ", read by the disk)" : ")"));
	}

	// After a tick, on the system's own side.
	std::string CheckSystem() {
#if CLOD_WITH_VIRTUAL_SHADOWS
		for (auto it = m_shadowPages.begin(); it != m_shadowPages.end();) {
			// Drawn without a part: again as soon as the system knows that the part is there.
			if (m_shadowsWithoutPart.contains(it->first) ? !m_partsKnown.contains(CLodEntryNamePart(it->first)) : !Streamer().IsPublished(it->first)) {
				++it;
				continue;
			}
			const auto& ready = system.*Get(PclodReadyShadows{});
			const uint32_t page = it->second & 0x3FFFu;
			if (page >= ready.size() || ready[page] == 0u) return "the shadow page drawn without a page to be redrawn once it is in, got no redraw: " + Streamer().Describe(it->first);
			m_shadowsWithoutPart.erase(it->first);
			it = m_shadowPages.erase(it);
		}
#endif
		if (std::string error = Streamer().FindError(); !error.empty()) return "the streamer's own state to agree, got: " + error;
		for (const FakeMesh& mesh : storage.Meshes()) {
			for (uint32_t group = mesh.base; group < mesh.base + mesh.Count(); ++group) {
				const bool resident = IsResident(group);
				if (resident && !storage.known.contains(mesh.base)) return "nothing of a mesh that is gone, got " + Describe(group);
				for (const uint32_t parent : storage.Parents(group, storage.branches)) {
					if (resident && !IsResident(parent)) return "a resident group's parents resident, got " + Describe(group) + " without group " + std::to_string(parent);
				}
			}
		}
		return {};
	}

	// What is still held after every mesh is gone.
	std::string Left() const {
		if (!storage.Idle()) return "reads under way";
		const clod::CLodPageStreamer::Figures figures = Streamer().GetFigures();
		if (const uint32_t n = figures.queued + figures.reading + figures.ready + figures.uploading; n != 0u) return std::to_string(n) + " loads under way";
		if (figures.usablePages != 0u || figures.retiringPages != 0u) return std::to_string(figures.usablePages) + " pages in and " + std::to_string(figures.retiringPages) + " on their way out";
		const auto& pool = *storage.GetCLodPagePool();
		uint32_t taken = 0u, pinned = 0u;
		for (uint32_t c = 0u; c < clod::PagePool::kPageSizeClassCount; ++c) {
			taken += pool.GetClassUse(clod::PagePool::Role::Streaming, c).used;
			pinned += pool.GetClassUse(clod::PagePool::Role::Pinned, c).used;
		}
		if (taken != 0u || pinned != 0u) return std::to_string(taken) + " pages of the pool, and " + std::to_string(pinned) + " pinned ones";
		return {};
	}

	Random m_random;
	const Scene& m_scene;
	bool m_cancelFrames = false, m_calm = false;
	uint32_t m_stall = 0;
	std::map<uint32_t, std::vector<uint32_t>> m_views;
	ModelUse m_use;
	std::deque<std::vector<uint32_t>> m_reports; // on their way back
	std::set<uint32_t> m_shadowsWithoutPart; // of those, by the name of a part that was not loaded
	std::map<uint32_t, uint32_t> m_shadowPages; // by the name of the page that is missing: the page a shadow view drew without it
	uint32_t m_nextShadowPage = 0;
	std::set<uint32_t> m_partsKnown;     // the stand-ins of the parts whose load the system has heard of
	std::set<uint32_t> m_shown;          // the bases of the meshes that are drawn themselves
	std::map<uint32_t, uint32_t> m_uses; // by base: those draws, and the portals of shown meshes
	struct Sealed {
		std::set<uint32_t> drawn;
		uint32_t branches = 3u;
	};
	std::map<uint64_t, Sealed> m_atSeal; // by batch, until it arrives
	std::map<uint64_t, std::shared_ptr<clod::CLodUploadBatch>> m_lost; // given back or failed, and not there yet
	uint64_t m_sealed = 0, m_submitted = 0, m_needed = 0, m_applied = 0, m_drawnWriter = 0;
	std::list<std::pair<uint64_t, uint32_t>> m_fences; // value, tick
};

std::string RunAll(const Scene& scene, uint64_t seed, bool cancelFrames, std::string& text) {
	text = scene.text;
	auto run = std::make_unique<StreamingRun>(scene, seed, cancelFrames);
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
	return RunAll(MakeScene(seed, { .secondParents = seed % 2u == 0u, .roots = true }), seed, seed % 3u == 0u, text);
}
std::string CaseLateParts(uint64_t seed, std::string& text) {
	return RunAll(MakeScene(seed, { .secondParents = seed % 2u == 0u, .roots = true, .named = true }), seed, seed % 3u == 0u, text);
}
// Ordinary meshes whose groups have several parents.
std::string CaseParents(uint64_t seed, std::string& text) { return RunAll(MakeScene(seed, { .secondParents = true }), seed, seed % 3u == 0u, text); }
// The same scenes find pages that wait for one parent of a group only.
int ControlParents() {
	std::string text;
	uint32_t found = 0;
	for (uint64_t seed = 1000u; seed < 1005u; ++seed) found += RunAll(MakeScene(seed, { .secondParents = true, .forgetSecondParents = true }), seed, false, text).empty() ? 0u : 1u;
	std::printf("CONTROL: one parent per group is found wrong in %u of 5 cases\n", found);
	return found >= 3u ? kPass : kBroken;
}
std::string CaseSmallPool(uint64_t seed, std::string& text) {
	const Scene scene = MakeScene(seed, { .secondParents = seed % 2u == 0u, .roots = true });
	auto run = std::make_unique<StreamingRun>(scene, seed, false);
	const std::string error = run->Rest();
	text = scene.text + ", " + run->text;
	return error;
}
std::string CaseResidency(uint64_t seed, std::string& text) { return RunAll(MakeScene(seed, {}), seed, false, text); }
// Contract (ObserveUploadBatchTickets, RemoveSupersededCopies): a batch that was cancelled or failed is submitted again behind later ones,
// so nothing it carried is lost, and it brings back nothing they have written over.
std::string CaseCancelled(uint64_t seed, std::string& text) { return RunAll(MakeScene(seed, {}), seed, true, text); }

// The model GPU notices what it is for.
int ControlResidency() {
	Random random(7u);
	clod::PagePool::Config config;
	config.slabSize = config.pinnedSlabSize = 512u * 1024u;
	config.streamingBytes = 512u * 1024u;
	config.pinnedBytes = 1ull << 20u;
	const fakeslabs::Memories memories = fakeslabs::Install(config);
	std::vector<FakeMesh> meshes(1);
	meshes[0].base = 64u;
	meshes[0].part = 3u;
	// Two groups: the coarse one in the root page or on a page of its own, and the other over it.
	do meshes[0].tree = randompart::Make({ .groups = 3u, .secondParentChance = 0u, .sharedPageChance = 0u, .setChance = 0u, .rootHasClustersChance = 0u },
		[&](uint32_t n) { return random.Below(n); }, [] { return 1000u; });
	while (meshes[0].tree.parents[2].empty());
	FakeStorage storage(meshes, config, 1u);
	clod::PagePool& pool = *storage.GetCLodPagePool();
	const uint32_t sizeClass = pool.SelectPageSizeClassIndex(clod::PagePool::Role::Streaming, 1000u);
	fakeslabs::GiveSlab(pool, clod::PagePool::Role::Streaming, sizeClass);
	const FakeMesh& mesh = storage.Meshes()[0];
	const uint32_t entries = mesh.Pages().EntryCount();
	std::vector<uint32_t> pages, addresses;
	for (uint32_t entry = 0; entry < entries; ++entry) {
		pages.push_back(pool.TakePage(clod::PagePool::Role::Streaming, sizeClass));
		if (pages.back() == clod::PagePool::kNoPage) return kBroken;
		addresses.push_back(pool.GetPageAddress(pages.back()));
	}
	uint64_t batchId = 0;
	struct Batch {
		std::map<uint32_t, uint32_t> contents;  // by entry: whose
		std::vector<uint32_t> words;            // by entry
		uint32_t root = 0;
		uint32_t owner = 3u;                    // of all but the root page: without that one nothing is found
	};
	// Through the real upload stream.
	const auto apply = [&](ModelGpu& gpu, const Batch& batch) {
		clod::CLodUploadStream stream(64u * 1024u);
		pool.SetUploadFunction([&](const void* data, size_t size, org::runtime::UploadTarget target, size_t offset, const uint32_t* part) { stream.UploadPageData(data, size, std::move(target), offset, part); });
		for (const auto& [entry, whose] : batch.contents) pool.UploadPage(pages[entry], mesh.Content(whose), entry == 0u ? mesh.part : batch.owner);
		if (!batch.words.empty()) {
			pool.UploadPageWords(pages[0], kDirectoryOffset, batch.words);
			std::vector<uint32_t> references;
			for (uint32_t place = kReferences; place-- != 0u;) references.append_range(std::array{ mesh.Reference(place).part, mesh.Reference(place).rootSlot });
			pool.UploadPageWords(pages[0], kDirectoryOffset - kReferences * sizeof(clod::CLodPartReference), references);
		}
		stream.UploadData(&batch.root, 4u, org::runtime::UploadTarget::FromShared(storage.roots), size_t{ mesh.part } * 4u);
		const auto sealed = stream.Seal(1u, ++batchId);
		++gpu.tick;
		return sealed ? gpu.Apply(*sealed) : std::string("no batch");
	};
	Batch contents, all;
	for (uint32_t entry = 0; entry < entries; ++entry) contents.contents[entry] = entry;
	all.words = addresses;
	all.words[0] = 0u;
	all.root = addresses[0];
	const uint32_t leaf = mesh.EntryOf(2u), parentEntry = mesh.EntryOf(mesh.tree.parents[2][0]);
	std::string missed;
	const auto check = [&](const char* name, bool wrong, const Batch& first, const Batch& second) {
		ModelGpu gpu(storage, memories);
		gpu.drawn = { 64u };
		std::string found = apply(gpu, first);
		if (found.empty()) found = apply(gpu, second);
		if (found.empty() == wrong) missed += std::string(name) + " '" + found + "' ";
	};
	check("a good load", false, contents, all);
	Batch bad = contents;
	bad.contents[leaf] = parentEntry;
	check("another's contents", true, bad, all);
	bad = contents;
	bad.owner = 4u;
	check("another owner", true, bad, all);
	bad = all;
	bad.words[parentEntry] = 0u;
	check("a group without its parent", true, contents, bad);
	bad = all;
	bad.words[leaf] = addresses[parentEntry];
	check("a directory with another place", true, contents, bad);
	bad = contents;
	bad.contents = { { leaf, leaf } };
	{
		ModelGpu gpu(storage, memories);
		gpu.drawn = { 64u };
		(void)apply(gpu, contents);
		(void)apply(gpu, all);
		if (apply(gpu, bad).empty()) missed += "a write over a page in use ";
		Batch gone = contents;
		gone.contents.clear();
		ModelGpu later(storage, memories);
		later.drawn = { 64u };
		(void)apply(later, contents);
		(void)apply(later, all);
		if (std::string error = apply(later, gone); !error.empty()) missed += "a good eviction '" + error + "' ";
		if (apply(later, contents).empty()) missed += "a write a frame after an eviction ";
	}
	pool.SetUploadFunction({});
	if (!missed.empty()) {
		std::printf("CONTROL FAILED: the model GPU: %s\n", missed.c_str());
		return kBroken;
	}
	return kPass;
}

// ---- tickcost

// Contract (docs/clod-unified-parts-plan.md, stage 6): a service pass costs what changes, not what is resident. The same scene with ten
// times the pages, all resident and in use, and nothing changing.
// A part of many levels, with two parents for each group, is loaded by a request for each of its pages in one pass: a pass visits what a page waits
// for once, not once for each way to it, of which there are more than can be counted.
std::string CaseTickCost(uint64_t seed, std::string& text) {
	double worst = 0.0;
	const auto measure = [&](uint32_t meshes, uint32_t& residentPages, std::string& error) {
		Random random(seed);
		clod::PagePool::Config config;
		config.slabSize = config.pinnedSlabSize = 16u << 20u; // a pass looks at every slab, of which there are few
		config.streamingBytes = 256ull << 20u;
		config.pinnedBytes = 64ull << 20u;
		fakeslabs::Install(config);
		std::vector<FakeMesh> all;
		uint32_t base = 64u;
		for (uint32_t m = 0; m < meshes; ++m) {
			FakeMesh mesh;
			mesh.base = base;
			mesh.part = m;
			mesh.tree = randompart::Make({ .groups = m == 0u ? 240u : 60u, .secondParentChance = m == 0u ? 100u : 25u, .nearParents = m == 0u ? 6u : 0u, .sharedPageChance = 0u }, [&](uint32_t n) { return random.Below(n); }, [&] { return random.Range(1000u, 8000u); });
			base += mesh.Count();
			all.push_back(std::move(mesh));
		}
		FakeStorage storage(std::move(all), config, seed);
		storage.faults = false;
		storage.timed = true;
		storage.admission = 4096u;
		storage.maxReadTicks = 0u;
		clod::CLodStreamingSystem system;
		system.SetGeometryStorage(&storage);
		system.*Get(PclodUploadStream{}) = std::make_unique<clod::CLodUploadStream>(4u << 20u);
		system.*Get(PclodRequestBudget{}) = [] { return int64_t{ 4096 }; };
		const clod::CLodPageStreamer& streamer = system.*Get(PclodStreamer{});
		ModelUse use;
		std::set<uint32_t> used;
		uint64_t submitted = 0;
		double best = 1e9;
		for (uint32_t t = 0; t < 700u; ++t) {
			if (t == 0u) for (FakeMesh& mesh : storage.Meshes()) storage.SetActive(mesh, true);
			if (t == 1u) {
				for (const FakeMesh& mesh : storage.Meshes()) {
					for (uint32_t entry = 0; entry < mesh.Pages().EntryCount(); ++entry) (system.*Get(PclodRequests{})).push_back({ .page = CLodPackEntryName(entry, mesh.part), .priority = 1u });
				}
			}
			if (t == 60u) {
				for (const FakeMesh& mesh : storage.Meshes()) {
					for (uint32_t entry = 0; entry < mesh.Pages().EntryCount(); ++entry) {
						const auto slot = streamer.Find(CLodPackEntryName(entry, mesh.part));
						if (slot == clod::CLodPageStreamer::kNone || !streamer.Residency().IsUsable(slot)) error = "every page in, got " + streamer.Describe(CLodPackEntryName(entry, mesh.part));
					}
				}
				residentPages = streamer.GetFigures().usablePages;
				used = streamer.PublishedAddresses();
			}
			(system.*Get(PclodUseBatch{})).push_back(use.Frame((system.*Get(PclodUseReports{})).RestartNumber(), used, 32768u));
			storage.Tick();
			const auto begin = std::chrono::steady_clock::now();
			(system.*Get(PclodServiceWork{}))();
			const double took = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
			if (t >= 200u) best = std::min(best, took);
			else worst = std::max(worst, took);
			fakeslabs::Settle(*storage.GetCLodPagePool());
			std::shared_ptr<clod::CLodUploadBatch> batch;
			while ((system.*Get(PclodBatches{})).TryPop(batch)) {
				batch->ticket->failed = std::make_shared<std::atomic<bool>>(false);
				batch->ticket->completionValue.store(++submitted);
				batch->ticket->state.store(clod::CLodUploadTicketState::Submitted);
			}
			if (submitted != 0u) (system.*Get(PclodUploadFence{})).HostSignal(submitted);
		}
		if (error.empty() && streamer.GetFigures().usedPages != used.size()) error = "every page in use, got " + std::to_string(streamer.GetFigures().usedPages) + " of " + std::to_string(used.size());
		return best;
	};
	std::string error;
	uint32_t fewPages = 0, manyPages = 0;
	const double few = measure(40u, fewPages, error), many = measure(400u, manyPages, error);
	char figures[200];
	std::snprintf(figures, sizeof(figures), "%.1f us with %u pages, %.1f us with %u; at most %.1f ms while they load", few, fewPages, many, manyPages, worst / 1000.0);
	text = figures;
	std::printf("tickcost: %s\n", figures);
	if (!error.empty()) return error;
	if (manyPages < 9u * fewPages) return "ten times the pages, got " + text;
	if (worst > 250000.0) return "no pass that takes long while pages load, got " + text;
	// The least of 500 passes each. A walk over the pages would take ten times as long, less what does not depend on them.
	return many <= 2.0 * few + 3.0 ? std::string() : "a pass that costs the same with ten times the pages, got " + text;
}

// ---- idle

// Contract (CLodPageStreamer::Tick): a page that nothing needed for idleMs goes though the pool could grow, at the pace of idleBytesPerSecond and
// whatever the time between ticks is, those idle longest first. What is in use, and what that waits for, stays. Slabs left without a page give
// back their memory. What a view asks for again comes back, and with nothing going idle nothing is read or evicted.
// Pages: all of 60 parts. A view uses one part throughout; the others stop being used in two halves, 20 s apart.
std::string CaseIdle(uint64_t seed, std::string& text) {
	Random random(seed);
	const double tickSeconds = random.Chance(50) ? 0.004 : 0.05;
	const uint64_t idleMs = random.Chance(50) ? 60000u : 10000u + random.Below(30000u);
	clod::PagePool::Config config;
	config.slabSize = 1u << 20u;
	config.pinnedSlabSize = 1u << 20u;
	config.streamingBytes = 1ull << 30u;
	config.pinnedBytes = 64ull << 20u;
	config.settleTicks = 100u;
	fakeslabs::Install(config);
	std::vector<FakeMesh> all;
	uint32_t base = 64u;
	for (uint32_t m = 0; m < 60u; ++m) {
		FakeMesh mesh;
		mesh.base = base;
		mesh.part = m;
		mesh.tree = randompart::Make({ .groups = 60u, .secondParentChance = 25u, .sharedPageChance = 0u }, [&](uint32_t n) { return random.Below(n); }, [&] { return random.Range(1000u, 60000u); });
		base += mesh.Count();
		all.push_back(std::move(mesh));
	}
	FakeStorage storage(std::move(all), config, seed);
	storage.faults = false;
	storage.admission = 4096u;
	storage.maxReadTicks = 0u;
	clod::CLodStreamingSystem system;
	double seconds = 5.0;
	system.SetGeometryStorage(&storage);
	system.*Get(PclodUploadStream{}) = std::make_unique<clod::CLodUploadStream>(4u << 20u);
	system.*Get(PclodRequestBudget{}) = [] { return int64_t{ 4096 }; };
	system.*Get(PclodSeconds{}) = [&seconds] { return seconds; };
	system.*Get(PclodIdleMs{}) = idleMs;
	const clod::CLodPageStreamer& streamer = system.*Get(PclodStreamer{});
	const clod::PagePool& pool = *storage.GetCLodPagePool();
	ModelUse use;
	std::set<uint32_t> used;
	uint64_t submitted = 0;
	const auto usable = [&](uint32_t m, uint32_t entry) {
		const auto slot = streamer.Find(CLodPackEntryName(entry, m));
		return slot != clod::CLodPageStreamer::kNone && streamer.Residency().IsUsable(slot);
	};
	const auto tick = [&] {
		seconds += tickSeconds;
		(system.*Get(PclodUseBatch{})).push_back(use.Frame((system.*Get(PclodUseReports{})).RestartNumber(), used, 32768u));
		storage.Tick();
		(system.*Get(PclodServiceWork{}))();
		fakeslabs::Settle(*storage.GetCLodPagePool());
		std::shared_ptr<clod::CLodUploadBatch> batch;
		while ((system.*Get(PclodBatches{})).TryPop(batch)) {
			batch->ticket->failed = std::make_shared<std::atomic<bool>>(false);
			batch->ticket->completionValue.store(++submitted);
			batch->ticket->state.store(clod::CLodUploadTicketState::Submitted);
		}
		if (submitted != 0u) (system.*Get(PclodUploadFence{})).HostSignal(submitted);
	};
	const auto askFor = [&](uint32_t first, uint32_t last) {
		for (uint32_t m = first; m < last; ++m) {
			for (uint32_t entry = 0; entry < storage.Meshes()[m].Pages().EntryCount(); ++entry) (system.*Get(PclodRequests{})).push_back({ .page = CLodPackEntryName(entry, m), .priority = 1u });
		}
	};
	const auto countUsable = [&](uint32_t first, uint32_t last) {
		uint32_t count = 0;
		for (uint32_t m = first; m < last; ++m) {
			for (uint32_t entry = 0; entry < storage.Meshes()[m].Pages().EntryCount(); ++entry) count += usable(m, entry) ? 1u : 0u;
		}
		return count;
	};
	const auto addressesOf = [&](uint32_t first, uint32_t last) {
		std::set<uint32_t> addresses;
		for (const uint32_t address : streamer.PublishedAddresses()) {
			const uint32_t part = streamer.PartAt(address);
			if (part >= first && part < last) addresses.insert(address);
		}
		return addresses;
	};
	tick();
	for (FakeMesh& mesh : storage.Meshes()) storage.SetActive(mesh, true);
	tick();
	askFor(0u, 60u);
	for (uint32_t t = 0; t < 60u; ++t) tick();
	const uint32_t everything = countUsable(0u, 60u);
	uint32_t entries = 0;
	for (const FakeMesh& mesh : storage.Meshes()) entries += mesh.Pages().EntryCount();
	if (!pool.CanGrow(0u)) return "a pool that can grow";
	if (everything != entries) return "every page in, got " + std::to_string(everything) + " of " + std::to_string(entries);
	const uint64_t slabBytes = pool.GetGeneralSlabBytes(), pageBytes = pool.GetGeneralPageBytes();
	const uint32_t always = countUsable(0u, 1u), firstHalf = countUsable(1u, 30u), secondHalf = countUsable(30u, 60u);

	// All in use; then the first half goes idle, 20 s later the second.
	used = streamer.PublishedAddresses();
	for (uint32_t t = 0; t < 70u; ++t) tick();
	std::set<uint32_t> rest = addressesOf(0u, 1u);
	rest.merge(addressesOf(30u, 60u));
	used = rest;
	const double firstIdle = seconds;
	if (pool.GetMemoryUse().cold != 0u) return "nothing cold while all is in use";
	const auto wait = [&](double until) { while (seconds < until) tick(); };
	const uint64_t before = pool.GetTraffic().evictedBytes.load();
	const double secondIdle = std::min(20.0, static_cast<double>(idleMs) / 1000.0 - 3.0);
	wait(firstIdle + secondIdle);
	used = addressesOf(0u, 1u);
	wait(firstIdle + static_cast<double>(idleMs) / 1000.0 - 0.5);
	if (pool.GetTraffic().evictedBytes.load() != before) return "no page gone before it was idle for the limit, got some";

	// What only parts in the pinned storage hold stays by itself; count what is left when all that can go went.
	const double pace = 128.0 * 1024.0 * 1024.0;
	const double late = firstIdle + static_cast<double>(idleMs) / 1000.0 + 1.0;
	uint64_t gone = before;
	while (seconds < late + static_cast<double>(pageBytes) / pace) {
		tick();
		const uint64_t now = pool.GetTraffic().evictedBytes.load();
		// One eviction can take a whole part with it.
		if (static_cast<double>(now - gone) > pace * std::max(tickSeconds, 0.1) + 60.0 * 65536.0) return "pages going at the pace given, got " + std::to_string(now - gone) + " bytes in a tick";
		gone = now;
		if (countUsable(0u, 1u) != always) return "the part in use to stay whole";
	}
	const uint32_t leftFirst = countUsable(1u, 30u);
	if (secondIdle > 5.0 && countUsable(30u, 60u) != secondHalf) return "the second half still there, got " + std::to_string(countUsable(30u, 60u)) + " of " + std::to_string(secondHalf);
	wait(firstIdle + secondIdle + static_cast<double>(idleMs) / 1000.0 + 2.0 + static_cast<double>(pageBytes) / pace);
	for (uint32_t t = 0; t < 300u; ++t) tick(); // slabs settle
	const uint32_t leftSecond = countUsable(30u, 60u);
	if (leftFirst + leftSecond >= (firstHalf + secondHalf) / 4u) return "idle pages gone, got " + std::to_string(leftFirst + leftSecond) + " left of " + std::to_string(firstHalf + secondHalf);
	uint32_t idle = 0;
	for (uint32_t c = 0; c < clod::PagePool::kPageSizeClassCount; ++c) idle += streamer.Residency().IdleCount(c);
	if (idle != 0u) return "no idle page left, got " + std::to_string(idle);
	if (const auto& figures = pool.GetMemoryUse(); figures.cold != 0u || figures.held < pool.GetGeneralSlabBytes() || figures.leaving > figures.held) return "figures of its memory that agree";
	if (const std::string error = streamer.FindError(); !error.empty()) return "a streamer that agrees with itself, got " + error;
	// What stays is what the one part uses, in at most a slab of each class more than it fills.
	const uint64_t leftSlabs = pool.GetGeneralSlabBytes(), leftPages = pool.GetGeneralPageBytes();
	if (leftSlabs * 2u > slabBytes) return "slabs given back, got " + std::to_string(leftSlabs >> 20u) + " MiB of " + std::to_string(slabBytes >> 20u) + " left for " + std::to_string(leftPages >> 20u) + " MiB of pages";

	// At rest nothing moves.
	const uint64_t reads = pool.GetTraffic().readBytes.load(), evicted = pool.GetTraffic().evictedBytes.load();
	wait(seconds + 2.0 * static_cast<double>(idleMs) / 1000.0);
	if (pool.GetTraffic().readBytes.load() != reads || pool.GetTraffic().evictedBytes.load() != evicted) return "no reads and evictions at rest";
	askFor(0u, 60u);
	for (uint32_t t = 0; t < 200u; ++t) tick();
	if (countUsable(0u, 60u) != entries) return "every page back when asked for, got " + std::to_string(countUsable(0u, 60u)) + " of " + std::to_string(entries);
	char figures[240];
	std::snprintf(figures, sizeof(figures), "ticks of %.0f ms, limit %.1f s: slabs %llu MiB with all pages, %llu for %.1f MiB of pages after", tickSeconds * 1000.0, static_cast<double>(idleMs) / 1000.0,
		static_cast<unsigned long long>(slabBytes >> 20u), static_cast<unsigned long long>(leftSlabs >> 20u), static_cast<double>(leftPages) / 1048576.0);
	text = figures;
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

// Contract (CLodPagePool.h): a page taken is a place of its class's size that nobody else has, in memory, and stays there until it is given
// back; its address is never 0 and names its buffer and offset. A slab goes only when nothing is taken in it and the uploads into it have
// arrived. The limits hold. A slab that changes class leaves its memory to the class that asked.
std::string CasePagePool(uint64_t seed, std::string& text) {
	Random random(seed);
	using Role = clod::PagePool::Role;
	clod::PagePool::Config config;
	config.slabSize = 512u * 1024u << random.Below(2u);
	config.smallSlabSize = config.slabSize >> random.Below(3u);
	config.pinnedSlabSize = 512u * 1024u;
	config.streamingBytes = uint64_t{ config.slabSize } * random.Range(1u, 8u) + uint64_t{ config.smallSlabSize } * random.Below(4u);
	config.pinnedBytes = uint64_t{ config.pinnedSlabSize } * random.Range(1u, 6u);
	config.bufferBytes = 4ull << 20u;
	config.settleTicks = random.Below(8u);
	config.quietTicks = random.Below(4u);
	config.debugName = "PclodPagePool";
	const auto memories = fakeslabs::Install(config);
	clod::PagePool pool(config);
	pool.SetUploadFunction([](const void*, size_t, org::runtime::UploadTarget, size_t, const uint32_t*) {});
	struct Place {
		uint32_t buffer = 0;
		uint64_t offset = 0;
		uint32_t size = 0;
		bool pinned = false;
		bool cold = false;
	};
	std::map<uint32_t, Place> taken;
	std::map<std::pair<uint32_t, uint64_t>, uint64_t> uploads; // where, and the batch that brings it
	uint64_t batch = 1u, arrived = 0u;
	pool.SetUploadBatch(batch);
	const std::vector<std::byte> bytes(128u);
	uint32_t left = 0u, moves = 0u;
	std::set<uint32_t> had; // the addresses that had pages, until their slab is said to be gone
	const auto update = [&](const clod::PagePool::Tick& tick) {
		for (const auto& [first, last] : pool.Update(tick).gone) had.erase(had.lower_bound(first), had.upper_bound(last));
	};
	const uint32_t steps = random.Range(50u, 400u);
	for (uint32_t step = 0; step < steps; ++step) {
		text = std::to_string(taken.size()) + " pages taken, step " + std::to_string(step);
		// Fills, then breathes, then empties.
		const uint32_t giving = step < steps / 3u ? 20u : step < steps * 2u / 3u ? 50u : 85u;
		for (uint32_t i = random.Below(40u); i > 0u; --i) {
			if (random.Chance(giving)) {
				if (taken.empty()) continue;
				auto it = taken.lower_bound(random.Below(pool.GetTotalPageCount()));
				if (it == taken.end()) it = taken.begin();
				if (it->second.cold) pool.SetPageCold(it->first, false);
				pool.GivePage(it->first);
				taken.erase(it);
				continue;
			}
			const Role role = random.Chance(60) ? Role::Streaming : Role::Pinned;
			const uint32_t c = random.Below(clod::PagePool::kPageSizeClassCount);
			const uint32_t page = pool.TakePage(role, c);
			if (page == clod::PagePool::kNoPage) {
				pool.Want(role, c, pool.GetClassPageSize(c));
				if (role == Role::Streaming && !pool.CanGrow(c) && pool.MoveSlabTo(c)) ++moves;
				continue;
			}
			const uint32_t address = pool.GetPageAddress(page);
			Place place{ address >> clod::PagePool::kPageAddressOffsetBits, pool.GetPageByteOffset(page), pool.GetPageSize(page), role == Role::Pinned };
			if (address == 0u || address >> clod::PagePool::kPageAddressBits != 0u || place.buffer >= pool.GetBufferCount() || pool.GetBuffer(place.buffer) != pool.GetPageBuffer(page) ||
				uint64_t{ address & ((1u << clod::PagePool::kPageAddressOffsetBits) - 1u) } << clod::PagePool::kPageAddressStepShift != place.offset)
				return "an address that names the place of page " + std::to_string(page) + ", got " + std::to_string(address);
			if (place.size != pool.GetClassPageSize(c) || pool.IsPinned(page) != place.pinned) return "a page of the class and kind asked for, got another";
			had.insert(address);
			if (!taken.try_emplace(page, place).second) return "a page nobody has, got page " + std::to_string(page) + " again";
			if (random.Chance(70)) {
				pool.UploadPage(page, bytes, 1u);
				uploads[{ place.buffer, place.offset }] = batch;
			}
			if (role == Role::Streaming && random.Chance(40)) {
				pool.SetPageCold(page, true);
				taken[page].cold = true;
			}
		}
		if (random.Chance(5) && pool.VacateNext()) ++moves;
		if (pool.Leaving().pageCount != 0u) {
			++left;
			for (auto it = taken.lower_bound(pool.Leaving().firstPage); it != taken.end() && pool.IsPageLeaving(it->first);) {
				if (it->second.cold) pool.SetPageCold(it->first, false);
				pool.GivePage(it->first);
				it = taken.erase(it);
			}
		}
		if (random.Chance(60)) pool.SetUploadBatch(++batch);
		if (random.Chance(50)) arrived = std::min(batch - 1u, arrived + random.Below(4u));
		std::erase_if(uploads, [&](const auto& upload) { return upload.second <= arrived; });
		clod::PagePool::Tick tick{ .seconds = step * 0.016, .arrivedUploads = arrived };
		tick.ahead.fill(random.Chance(80));
		update(tick);
		if (random.Chance(70)) fakeslabs::Settle(pool); // or it comes later
		std::map<std::pair<uint32_t, uint64_t>, uint32_t> places;
		uint64_t streaming = 0u, pinned = 0u;
		for (const auto& [page, place] : taken) {
			if (pool.GetPageAddress(page) >> clod::PagePool::kPageAddressOffsetBits != place.buffer || pool.GetPageByteOffset(page) != place.offset || pool.GetPageSize(page) != place.size)
				return "page " + std::to_string(page) + " where it was, got it elsewhere";
			if (!memories->at(place.buffer)->Has(place.offset)) return "page " + std::to_string(page) + " in memory, got none";
			places.emplace(std::pair{ place.buffer, place.offset }, place.size);
			(place.pinned ? pinned : streaming) += place.size;
		}
		if (places.size() != taken.size()) return "pages at places of their own, got two at one";
		for (auto it = places.begin(); it != places.end(); ++it) {
			const auto next = std::next(it);
			if (next != places.end() && next->first.first == it->first.first && it->first.second + it->second > next->first.second) return "pages apart, got one reaching into the next";
		}
		for (const auto& [where, uploadBatch] : uploads)
			if (!memories->at(where.first)->Has(where.second)) return "memory under an upload that has not arrived, got none";
		if (pool.GetGeneralSlabBytes() > config.streamingBytes || pool.GetPinnedSlabBytes() > config.pinnedBytes) return "no more memory than the limits, got more";
		if (pool.GetGeneralPageBytes() != streaming || pool.GetPinnedPageBytes() != pinned) return "the pool's count of taken bytes to be right, got another";
	}
	for (const auto& [page, place] : taken) {
		if (place.cold) pool.SetPageCold(page, false);
		pool.GivePage(page);
	}
	for (uint32_t i = 0; i < 40u; ++i) {
		update({ .seconds = steps * 0.016 + 1.0 + i, .arrivedUploads = batch });
		fakeslabs::Settle(pool);
	}
	if (pool.GetGeneralSlabBytes() + pool.GetPinnedSlabBytes() != 0u) return "an empty pool without memory, got " + std::to_string(pool.GetGeneralSlabBytes() + pool.GetPinnedSlabBytes()) + " bytes";
	if (!had.empty()) return "every place named that went, got " + std::to_string(had.size()) + " left out, the first " + std::to_string(*had.begin());
	return {};
}

// ---- fullpool

// Contract (PagePool::MoveSlabTo): at the limit, with every class wanting more than there is and nothing cold, every class gets a slab's pages and
// then nothing moves any more. What some class no longer needs goes to those that do.
std::string CaseFullPool(uint64_t seed, std::string& text) {
	Random random(seed);
	using Role = clod::PagePool::Role;
	constexpr uint32_t kClasses = clod::PagePool::kPageSizeClassCount;
	clod::PagePool::Config config;
	config.slabSize = 512u * 1024u;
	config.pinnedSlabSize = 512u * 1024u;
	config.smallSlabSize = config.slabSize / 4u;
	const uint32_t slabs = random.Range(kClasses, 2u * kClasses);
	config.streamingBytes = uint64_t{ config.slabSize } * slabs;
	config.pinnedBytes = config.pinnedSlabSize;
	config.settleTicks = random.Below(8u);
	config.quietTicks = random.Below(4u);
	config.debugName = "PclodFullPool";
	fakeslabs::Install(config, false);
	clod::PagePool pool(config);
	std::array<std::set<uint32_t>, kClasses> taken;
	std::array<uint64_t, kClasses> want{};
	// The first ones come in any order and fill the pool before the others ask.
	std::array<uint32_t, kClasses> from{};
	for (uint32_t& tick : from) tick = random.Chance(50) ? 0u : random.Below(200u);
	want.fill(UINT64_MAX);
	std::array<bool, kClasses> greedy{}; // misses more in a tick than a slab has
	for (bool& each : greedy) each = random.Chance(50);
	uint32_t moves = 0u, lastMove = 0u, tick = 0u;
	double seconds = 0.0;
	const auto run = [&](uint32_t ticks) {
		for (const uint32_t end = tick + ticks; tick < end; ++tick) {
			for (uint32_t c = 0u, first = random.Below(kClasses); c < kClasses; ++c) {
				const uint32_t each = (first + c) % kClasses;
				if (tick < from[each]) continue;
				while (taken[each].size() < want[each]) {
					const uint32_t page = pool.TakePage(Role::Streaming, each);
					if (page == clod::PagePool::kNoPage) {
						pool.Want(Role::Streaming, each, greedy[each] ? 4u * config.slabSize : pool.GetClassPageSize(each));
						if (!pool.CanGrow(each) && pool.MoveSlabTo(each)) ++moves, lastMove = tick;
						break;
					}
					taken[each].insert(page);
				}
			}
			if (pool.Leaving().pageCount != 0u) {
				for (auto& pages : taken) {
					for (auto it = pages.lower_bound(pool.Leaving().firstPage); it != pages.end() && pool.IsPageLeaving(*it); it = pages.erase(it)) pool.GivePage(*it);
				}
			}
			pool.Update({ .seconds = seconds += 0.016 });
			fakeslabs::Settle(pool);
		}
	};
	const auto check = [&](const char* when) -> std::string {
		text = std::to_string(slabs) + " slabs, " + std::to_string(moves) + " moves, the last in tick " + std::to_string(lastMove) + " of " + std::to_string(tick);
		for (uint32_t c = 0u; c < kClasses; ++c)
			if (want[c] != 0u && taken[c].empty()) return std::string("pages for every class ") + when + ", got none of " + std::to_string(pool.GetClassPageSize(c) / 1024u) + " KiB";
		if (lastMove + 200u > tick) return std::string("slabs at rest ") + when + ", got a move " + std::to_string(tick - lastMove) + " ticks ago";
		if (pool.GetGeneralSlabBytes() > config.streamingBytes) return "no more than the limit";
		return {};
	};
	run(1000u);
	if (std::string error = check("once all want them"); !error.empty()) return error;
	// Some want nothing any more. Their slabs go to the others.
	for (uint32_t c = 0u; c < kClasses; ++c) {
		if (c == kClasses - 1u || random.Chance(50)) continue;
		want[c] = 0u;
		for (const uint32_t page : std::exchange(taken[c], {})) pool.GivePage(page);
	}
	run(1000u);
	if (std::string error = check("after some went"); !error.empty()) return error;
	uint64_t free = config.streamingBytes - pool.GetGeneralSlabBytes();
	for (uint32_t c = 0u; c < kClasses; ++c) {
		const auto use = pool.GetClassUse(Role::Streaming, c);
		free += uint64_t{ use.pages - use.used } * pool.GetClassPageSize(c);
	}
	if (free > config.slabSize) return "the whole pool in use again, got " + std::to_string(free) + " bytes free";
	return {};
}

// ---- pack

// The pages of a whole Skyrim cache (2026-12-30, docs/clod-stage-9-study.md) by their size in 4 KiB steps: all that classes can tell apart.
constexpr std::array<uint32_t, 64> kPackBase{
		15282, 5088, 2150, 1474, 1194, 968, 1030, 947, 886, 614, 603, 519, 471, 459, 416, 373, 428, 374, 330, 293, 277, 246,
		254, 250, 208, 251, 183, 195, 181, 160, 182, 147, 150, 126, 98, 95, 92, 81, 75, 72, 49, 59, 47, 41,
		54, 38, 30, 31, 43, 32, 33, 34, 35, 40, 19, 18, 27, 25, 29, 19, 19, 20, 89, 318 };
constexpr std::array<uint32_t, 64> kPackOther{
		268, 12721, 7239, 4978, 3801, 3199, 2424, 1939, 1813, 1379, 1477, 1344, 1349, 1395, 1367, 1728, 849, 631, 664, 696, 579, 558,
		588, 560, 701, 702, 543, 491, 552, 595, 714, 618, 338, 294, 258, 292, 257, 277, 264, 272, 270, 331, 373, 414,
		439, 435, 514, 583, 451, 555, 502, 506, 589, 752, 910, 1078, 1122, 1424, 1586, 1764, 1940, 1831, 2093, 2585 };

// Contract: a page gets the smallest class of its role that holds it, and the pool holds what the study counted, with at most a slab per class that
// is part-filled and no slab without a page.
std::string CasePack(uint64_t, std::string& text) {
	using Role = clod::PagePool::Role;
	constexpr uint32_t kClasses = clod::PagePool::kPageSizeClassCount;
	const auto measure = [&](Role role, const std::array<uint32_t, 64>& pack, uint32_t oneOf, uint32_t classes, bool smallSlabs, uint64_t& pageBytes, uint64_t& slabBytes) -> std::string {
		clod::PagePool::Config config;
		config.streamingBytes = 2ull << 30u;
		config.pinnedBytes = 2ull << 30u;
		config.classes.fill(classes);
		if (!smallSlabs) config.smallSlabSize = config.slabSize;
		config.settleTicks = 4u; // room that was asked for ahead goes again
		config.debugName = "PclodPackPool";
		fakeslabs::Install(config, false);
		clod::PagePool pool(config);
		pageBytes = 0u;
		std::array<uint64_t, kClasses> wanted{};
		std::array<uint32_t, kClasses> pages{};
		for (uint32_t steps = 1u; steps <= pack.size(); ++steps) {
			for (const uint32_t bytes : { steps * 4096u - 4095u, steps * 4096u }) {
				const uint32_t c = pool.SelectPageSizeClassIndex(role, bytes);
				uint32_t least = kClasses - 1u;
				for (uint32_t each = 0u; each < kClasses; ++each)
					if ((classes >> each & 1u) != 0u && clod::kPageClassBytes[each] >= bytes) least = std::min(least, each);
				if (c != least) return "the smallest class that holds " + std::to_string(bytes) + " bytes, got " + std::to_string(pool.GetClassPageSize(c));
				if (bytes % 4096u != 0u) continue;
				const uint32_t count = (pack[steps - 1u] + oneOf - 1u) / oneOf;
				pages[c] += count;
				wanted[c] += uint64_t{ count } * pool.GetClassPageSize(c);
			}
		}
		for (uint32_t tick = 0u; tick < 60u; ++tick) {
			for (uint32_t c = 0u; c < kClasses; ++c) {
				for (; pages[c] != 0u && pool.TakePage(role, c) != clod::PagePool::kNoPage; --pages[c]) {}
				if (pages[c] != 0u) pool.Want(role, c, uint64_t{ pages[c] } * pool.GetClassPageSize(c));
			}
			pool.Update({ .seconds = tick * 0.1 });
			fakeslabs::Settle(pool);
		}
		uint64_t most = 0u; // the memory whole slabs of each class need, and the room each keeps
		for (uint32_t c = 0u; c < kClasses; ++c) {
			const auto use = pool.GetClassUse(role, c);
			if (pages[c] != 0u) return "every page in, got some of " + std::to_string(pool.GetClassPageSize(c)) + " bytes left";
			const uint64_t size = pool.GetClassPageSize(c), slab = role == Role::Pinned ? config.pinnedSlabSize : size <= config.largestSmallPage ? config.smallSlabSize : config.slabSize;
			if (wanted[c] != 0u) most += ((wanted[c] / size + 1u + slab / size - 1u) / (slab / size) + 1u) * slab;
			if (use.used * size != wanted[c]) return "as many pages as were taken";
			pageBytes += use.used * size;
		}
		slabBytes = role == Role::Pinned ? pool.GetPinnedSlabBytes() : pool.GetGeneralSlabBytes();
		if (slabBytes < pageBytes || slabBytes > most) return "at most a slab more than each class fills, got " + std::to_string(slabBytes >> 20u) + " MiB for " + std::to_string(pageBytes >> 20u);
		return {};
	};
	constexpr uint32_t kOld = clod::PagePool::PowersOfTwo(clod::kPageClassBytes), kNew = clod::PagePool::kAllClasses;
	struct Side {
		uint64_t pages = 0u, slabs = 0u;
	} base[2], other[2];
	for (uint32_t side = 0u; side < 2u; ++side) {
		const uint32_t classes = side == 0u ? kOld : kNew;
		if (std::string error = measure(Role::Pinned, kPackBase, 1u, classes, side != 0u, base[side].pages, base[side].slabs); !error.empty()) return "base: " + error;
		if (std::string error = measure(Role::Streaming, kPackOther, 16u, classes, side != 0u, other[side].pages, other[side].slabs); !error.empty()) return "streaming: " + error;
	}
	const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
	char figures[260];
	std::snprintf(figures, sizeof(figures), "base %.1f MiB in slabs of %.0f, with half steps %.1f in %.0f; a sixteenth of the others %.1f in %.0f, with half steps and small slabs %.1f in %.0f",
		mib(base[0].pages), mib(base[0].slabs), mib(base[1].pages), mib(base[1].slabs), mib(other[0].pages), mib(other[0].slabs), mib(other[1].pages), mib(other[1].slabs));
	text = figures;
	std::printf("pack: %s\n", figures);
	if (std::fabs(mib(base[0].pages) - 1536.1) > 0.06 || std::fabs(mib(base[1].pages) - 1322.1) > 0.06) return "the study's 1536.1 and 1322.1 MiB, got " + text;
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
	{ "residency", &CaseResidency, 60u, {} },
	{ "cancelled", &CaseCancelled, 40u, {} },
	{ "parents", &CaseParents, 60u, {} },
	{ "portals", &CasePortals, 60u, {} },
	{ "lateparts", &CaseLateParts, 100u, {} },
	{ "smallpool", &CaseSmallPool, 20u, {} },
	{ "model", &CasePageResidency<Random>, 400u, {} },
	{ "tickcost", &CaseTickCost, 1u, {} },
	{ "idle", &CaseIdle, 8u, {} },
	{ "budget", &CaseBudget, 200000u, {} },
	{ "pagepool", &CasePagePool, 100u, {} },
	{ "fullpool", &CaseFullPool, 60u, {} },
	{ "pack", &CasePack, 1u, {} },
};

int RunProperty(int argc, char** argv, org::Runtime& runtime) {
	const std::string_view name = argc > 1 ? argv[1] : "";
	const auto property = std::find_if(std::begin(kProperties), std::end(kProperties), [&](const Property& p) { return name == p.name; });
	if (property == std::end(kProperties)) {
		std::puts("usage: pclod_streaming_random residency|cancelled|parents|portals|lateparts|smallpool|model|tickcost|idle|budget|pagepool|fullpool|pack [seed] [count]");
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
