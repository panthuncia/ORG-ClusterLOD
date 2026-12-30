// A root's parts by name (CLodGeometryStore.h, "Parts by name"): the store loads them itself, when something asks for the group that stands
// for one.
//
//   clod_parts_by_name order [seed] [count]   roots, requests, background tasks, instances and a host's own registrations of the parts, in
//                                             a random order. In between a portal is open to its part or not, never half; at the end the
//                                             tables are those of a store whose host registered every part first
//   clod_parts_by_name missing|content|damaged   a part whose entry is gone, is another than the portals were built against, or is cut
//                                             off: its portals stay shut, its link groups need its stand-in, and all others open
//
// The device is WARP and gets no command list: it only backs the store's buffers, whose contents are read from their CPU copies.
// Exit code: 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <directx/d3d12.h>
#include <dxgi1_6.h>
#include <process.h>
#include <wrl/client.h>

#include <DirectXMath.h>

#include <OpenRenderGraph/Runtime.h>
#include <Render/Runtime/ITaskService.h>
#include <Render/Runtime/IUploadPolicyService.h>
#include <Render/Runtime/ScopedActiveGraphServices.h>
#include <Render/Runtime/UploadPolicyServiceAccess.h>

#include <ORGModuleServices/Buffers/DynamicBuffer.h>
#include <ORGModuleServices/Modules/DefaultModuleHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodCacheStore.h>
#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>
#include <ORGClusterLOD/ClusterLODMergedMesh.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>

namespace {

namespace clod = org::clod;
namespace fs = std::filesystem;
namespace modules = org::modules;
using namespace org::clod;
using DirectX::XMFLOAT3;

constexpr int kPass = 0, kBug = 1, kBroken = 2;
constexpr uint32_t kParts = 7u, kRoots = 4u, kSpoiledPart = 2u;

// ---- The host.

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

class NoPublishedState final : public clod::ICLodPublishedState {
public:
	std::shared_ptr<clod::ICLodNonResidentBitsBinding> BindNonResidentBits(std::shared_ptr<org::Buffer>) const override { return nullptr; }
	void DeclareCullingInputs(org::RenderPassBuilder&, const clod::CLodPhase&, bool) const override {}
};

// Holds what it is given until the test runs it, in any order.
class HeldTasks final : public clod::ICLodTaskRunner {
	struct Context final : clod::CLodTaskContext {
		bool StopRequested() const noexcept override { return false; }
	};
	struct Scope final : clod::ICLodTaskScope {
		explicit Scope(HeldTasks& owner) : tasks(owner) {}
		void Cancel() noexcept override { tasks.m_held.clear(); }
		void Wait() override {}
		void CancelAndWait() override { Cancel(); }
		HeldTasks& tasks;
	};

public:
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(*this); }
	bool Submit(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskLane, clod::CLodTaskKind, std::string_view, clod::CLodTask task) override {
		m_held.push_back(std::move(task));
		return true;
	}
	bool SubmitBlockingIo(const std::shared_ptr<clod::ICLodTaskScope>&, clod::CLodTaskKind, std::string_view, clod::CLodTask operation, clod::CLodTaskLane,
		clod::CLodTask continuation) override {
		m_held.push_back([operation = std::move(operation), continuation = std::move(continuation)](const clod::CLodTaskContext& context) {
			operation(context);
			continuation(context);
		});
		return true;
	}
	void ParallelFor(std::string_view, size_t count, const std::function<void(size_t)>& func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	uint32_t BlockingThreadCount() const noexcept override { return 1; }

	bool RunOne(std::mt19937_64& random) {
		if (m_held.empty()) return false;
		const size_t index = random() % m_held.size();
		const clod::CLodTask task = std::move(m_held[index]);
		m_held.erase(m_held.begin() + static_cast<std::ptrdiff_t>(index));
		task(Context{});
		return true;
	}

private:
	std::vector<clod::CLodTask> m_held;
};

std::shared_ptr<HeldTasks> g_tasks = std::make_shared<HeldTasks>();

void InstallHost(rhi::Device device) {
	static NoPipelines pipelines;
	static modules::DefaultModuleHost host;
	host.Provide<modules::IModulePipelineService>(&pipelines);
	clod::CLodHostServices services;
	services.moduleHost = &host;
	services.frameSource = std::make_shared<NoFrames>();
	services.taskRunner = g_tasks;
	services.device = [device] { return device; };
	services.publishedState = std::make_shared<NoPublishedState>();
	services.rasterBucketTraits = [](uint32_t) { return 0u; };
	clod::InstallCLodHostServices(std::move(services));
}

// ---- The cache: parts, and roots over some of them.

CLodCacheLoader::MeshCacheIdentity PartIdentity(uint32_t part) {
	CLodCacheLoader::MeshCacheIdentity identity;
	identity.sourceIdentifier = "parts_by_name.part";
	identity.primPath = "/part" + std::to_string(part);
	return identity;
}
std::string RootKey(uint32_t root) { return "parts_by_name.root" + std::to_string(root); }

ClusterLODPrebuildArtifacts BuildPart(uint32_t shape) {
	constexpr uint32_t kQuads = 24u;
	const uint32_t stride = VertexLayout::VertexSize(kVertexNormals);
	std::vector<std::byte> vertices((kQuads + 1u) * (kQuads + 1u) * size_t{ stride });
	std::vector<uint32_t> indices;
	for (uint32_t i = 0; i < (kQuads + 1u) * (kQuads + 1u); ++i) {
		const float u = static_cast<float>(i % (kQuads + 1u)) / kQuads, v = static_cast<float>(i / (kQuads + 1u)) / kQuads;
		const float s = static_cast<float>(shape);
		const XMFLOAT3 p{ u * (1.0f + 0.1f * s), v, 0.1f * std::sin(u * (11.0f + s)) * std::cos(v * (9.0f + 2.0f * s)) + 0.02f * std::sin(u * 51.0f + v * 43.0f + s) };
		const XMFLOAT3 n{ 0.0f, 0.0f, 1.0f };
		std::memcpy(vertices.data() + i * size_t{ stride } + VertexLayout::PositionOffset, &p, sizeof(p));
		std::memcpy(vertices.data() + i * size_t{ stride } + VertexLayout::NormalOffset, &n, sizeof(n));
	}
	for (uint32_t row = 0; row < kQuads; ++row) {
		for (uint32_t column = 0; column < kQuads; ++column) {
			const uint32_t a = row * (kQuads + 1u) + column, b = a + 1u, c = a + kQuads + 1u, d = c + 1u;
			indices.insert(indices.end(), { a, b, d, a, d, c });
		}
	}
	return BuildClusterLODArtifactsFromGeometry(vertices, stride, nullptr, 0u, indices, {}, kVertexNormals, GetDefaultBuilderSettings());
}

bool SavePart(uint32_t part, uint32_t shape) {
	const auto built = BuildPart(shape);
	return CLodCacheLoader::SavePrebuiltLocked(PartIdentity(part), built.prebuiltData, built.cacheBuildData.AsPayload());
}

std::set<fs::path> CacheFiles(const fs::path& cache) {
	std::set<fs::path> files;
	for (const auto& entry : fs::recursive_directory_iterator(cache)) if (entry.is_regular_file()) files.insert(entry.path());
	return files;
}

// Also lists the files of kSpoiledPart in spoil.txt.
bool BuildCache(const fs::path& cache) {
	ClusterLODMergeSettings settings;
	settings.fanout = 3u;
	settings.nodeTriangleBudget = 512u;
	settings.entryErrorRadiusFraction = 0.02f;
	std::vector<ClusterLODMergeGeometry> partGeometries;
	std::vector<ClusterLODMergePartInfo> infos;
	std::vector<ClusterLODExternalPart> names;
	for (uint32_t part = 0; part < kParts; ++part) {
		const auto before = CacheFiles(cache);
		if (!SavePart(part, part)) {
			std::printf("part %u was not saved\n", part);
			return false;
		}
		if (part == kSpoiledPart) {
			std::vector<fs::path> files;
			std::ranges::set_difference(CacheFiles(cache), before, std::back_inserter(files));
			std::ofstream list(cache / "spoil.txt");
			for (const auto& file : files) list << file.string() << '\n';
		}
		const CLodMeshAsset asset(CLodCacheLoader::TryLoadPrebuilt(PartIdentity(part)));
		infos.push_back(DescribeClusterLODMergePart(asset, false));
		if (!infos.back().valid) {
			std::printf("part %u cannot be read back for the merge\n", part);
			return false;
		}
		DirectX::XMFLOAT4X4 identity;
		DirectX::XMStoreFloat4x4(&identity, DirectX::XMMatrixIdentity());
		auto cut = ExtractClusterLODMergeCut(asset, CLOD_BRANCH_TRIANGLE, ClusterLODMergeEntryError(settings, infos.back().radius, identity), {});
		if (!cut.valid) {
			std::printf("part %u has no cut\n", part);
			return false;
		}
		partGeometries.push_back(std::move(cut.geometry));
		names.push_back(DescribeClusterLODExternalPart(asset));
	}
	std::mt19937_64 random(5u);
	for (uint32_t root = 0; root < kRoots; ++root) {
		ClusterLODMergeSettings merge = settings;
		std::vector<ClusterLODMergeGeometry> geometries;
		std::vector<ClusterLODMergeItem> items;
		std::map<uint32_t, uint32_t> ordinals;
		for (uint32_t place = 0; place < 9u; ++place) {
			// The last root has all the parts.
			const uint32_t part = root + 1u == kRoots ? place % kParts : static_cast<uint32_t>(random() % kParts);
			const auto [ordinal, added] = ordinals.try_emplace(part, static_cast<uint32_t>(geometries.size()));
			if (added) {
				geometries.push_back(partGeometries[part]);
				merge.externalParts.push_back(names[part]);
			}
			ClusterLODMergeItem item;
			DirectX::XMStoreFloat4x4(&item.partToHierarchy, DirectX::XMMatrixTranslation(static_cast<float>(place % 3u) * 2.0f, static_cast<float>(place / 3u) * 1.5f, 0.2f * root));
			item.geometry = item.part = ordinal->second;
			item.partNode = infos[part].topNode;
			item.partTraversalDepth = infos[part].traversalDepth;
			item.partLodSphere = infos[part].lodSphere;
			items.push_back(item);
		}
		merge.paletteParts = { 0u };
		const auto merged = BuildClusterLODMergeHierarchy(geometries, items, merge);
		if (!CLodCache::SaveMergedMesh(RootKey(root), merged.prebuiltData, merged.cacheBuildData.AsPayload())) {
			std::printf("root %u was not saved\n", static_cast<uint32_t>(root));
			return false;
		}
	}
	return true;
}

// ---- A store, and its tables as text that two stores share.

struct Portal {
	ClusterLODAssemblyInstance row;
	std::string target; // the node it opens; empty while its part is not there
};

class StoreRun {
public:
	clod::CLodGeometryStore store;
	std::map<uint32_t, std::shared_ptr<CLodMeshAsset>> parts, roots; // those the host registered
	std::map<uint32_t, uint32_t> templates;                          // by root: its active template's row
	std::set<uint32_t> standIns, loaded, failed;                     // by the group that stands for a part
	std::map<uint32_t, uint32_t> partNumbers;                        // of those groups: what a request names
	void Request(uint32_t standIn, uint32_t priority) { store.RequestCLodPart(partNumbers.at(standIn), priority); }
	std::set<uint32_t> active;                                       // the bases of the active ranges
	uint32_t observed = 0;                                           // calls of the parts observer
	std::string error;

	StoreRun() {
		// As the renderer has them: the tables then take whole rows only.
		for (const auto& [_, resource] : store.Resources()) {
			if (const auto buffer = std::dynamic_pointer_cast<org::DynamicBuffer>(resource)) buffer->EnableVersionedGraphJournal();
		}
		store.SetPartsObserver([this](std::span<const CLodAttachedPart>) { ++observed; });
	}

	bool Register(const std::shared_ptr<CLodMeshAsset>& asset, std::vector<const CLodMeshAsset*> portalParts = {}) {
		std::lock_guard lock(store.AuthoringMutex());
		CLodMeshRegistration registration;
		registration.asset = asset;
		registration.meshIdentity = ++m_identity;
		registration.vertexFlags = asset->VertexFlags();
		registration.vertexByteSize = asset->VertexByteSize();
		registration.portalParts = std::move(portalParts);
		return store.RegisterMesh(registration);
	}
	bool RegisterPart(uint32_t part) {
		return Register(parts[part] = std::make_shared<CLodMeshAsset>(CLodCacheLoader::TryLoadPrebuilt(PartIdentity(part))));
	}
	bool RegisterRoot(uint32_t root, bool withParts) {
		auto cached = CLodCache::TryLoadMergedMesh(RootKey(root));
		if (!cached) return false;
		std::vector<const CLodMeshAsset*> given;
		if (withParts) {
			for (const auto& name : cached->prebuiltData.externalParts) given.push_back(parts.at(static_cast<uint32_t>(std::stoul(name.primPath.substr(5u)))).get());
		}
		roots[root] = std::make_shared<CLodMeshAsset>(std::optional(std::move(cached->prebuiltData)));
		return Register(roots[root], std::move(given));
	}
	void Toggle(uint32_t root) {
		if (const auto shown = templates.find(root); shown != templates.end()) {
			store.UntrackInstance(shown->second);
			templates.erase(shown);
			return;
		}
		CLodStaticTemplateDesc desc;
		desc.asset = roots.at(root).get();
		const auto created = store.CreateStaticTemplates({ &desc, 1u });
		if (created.size() == 1u && created[0].valid) templates[root] = created[0].meshTemplateIndex;
	}
	void TakeEvents() {
		std::vector<CLodStreamingDomainEvent> events;
		uint64_t generation = 0;
		store.DrainCLodStreamingDomainEvents(events, generation);
		for (const auto& event : events) {
			const uint32_t group = event.groupsBase;
			switch (event.kind) {
			case CLodStreamingDomainEventKind::PartNamed:
				Expect(standIns.insert(group).second && std::ranges::none_of(partNumbers, [&](const auto& named) { return named.second == event.standInPart; }),
					"a part named once, by a number of its own");
				partNumbers[group] = event.standInPart;
				break;
			case CLodStreamingDomainEventKind::PartLoaded:
				Expect(standIns.contains(group) && !failed.contains(group) && loaded.insert(group).second && event.standInPart == partNumbers[group] && event.priority != 0u &&
						Rows<CLodGpuGroup>(res::Groups).at(Rows<CLodMeshMetadata>(res::MeshMetadata).at(event.standInPart).groupsBase).partIndex == event.standInPart,
					"a named part loaded once, under the number it was named by, with groups of its own and a priority");
				break;
			case CLodStreamingDomainEventKind::PartFailed:
				Expect(standIns.contains(group) && !loaded.contains(group) && failed.insert(group).second && event.standInPart == partNumbers[group], "a named part to fail once");
				break;
			case CLodStreamingDomainEventKind::ActiveRangeAdded:
				Expect(active.insert(group).second, "a range added while it was not active");
				if (event.streamed.references != nullptr) m_references[event.streamed.part] = event.streamed.references;
				break;
			case CLodStreamingDomainEventKind::ActiveRangeRemoved: Expect(active.erase(group) == 1u, "a range removed while it was active"); break;
			default: break;
			}
		}
	}

	// What roots were given for their parts when they were registered holds however and whenever the part is loaded.
	void CheckReferences() {
		const auto metadata = Rows<CLodMeshMetadata>(res::MeshMetadata);
		for (const auto& [root, references] : m_references) {
			for (const CLodPartReference& reference : *references) {
				if (reference.rootSlot == 0u) continue;
				const CLodMeshMetadata& part = metadata.at(reference.part);
				const bool loaded = part.meshIdentityLo != 0u || part.meshIdentityHi != 0u;
				Expect(loaded ? part.rootPageSlot == reference.rootSlot : part.rootPageSlot == 0u, "a root's reference to name the part and its root page");
				Expect(std::ranges::none_of(partNumbers, [&](const auto& named) { return named.second == reference.part && this->loaded.contains(named.first) && !loaded; }), "a loaded part under the number it was named by");
			}
		}
	}

	// The portals and link groups of a root. Also checks what holds at any time.
	std::vector<std::string> Describe(uint32_t root) {
		CheckReferences();
		const auto metadata = Rows<CLodMeshMetadata>(res::MeshMetadata);
		const auto groups = Rows<CLodGpuGroup>(res::Groups);
		const auto nodes = Rows<ClusterLODNode>(res::Nodes);
		const auto instances = Rows<ClusterLODAssemblyInstance>(res::AssemblyInstances);
		const auto targets = Rows<uint32_t>(res::LinkTargets);
		const auto row = std::ranges::find_if(metadata, [&](const CLodMeshMetadata& mesh) { return mesh.meshIdentityLo == m_rootIdentity.at(root) && mesh.meshIdentityHi == 0u; });
		if (row == metadata.end()) {
			Expect(false, "a metadata row of the root");
			return {};
		}
		std::vector<std::string> out;
		const auto view = CLodPartView(m_rootData.at(root));
		const auto groupPortals = view.GroupPortals();
		std::map<uint32_t, bool> waits; // by link group: whether one of its own portals is shut
		std::vector<bool> shut(row->assemblyInstanceCount);
		for (uint32_t i = 0; i < row->assemblyInstanceCount; ++i) {
			const ClusterLODAssemblyInstance& portal = instances[row->assemblyInstanceBase + i];
			if ((portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) == 0u) continue;
			shut[i] = portal.stackDepth == CLOD_PORTAL_PART_NOT_LOADED;
			out.push_back(std::format("portal {} transform {} flags {:x} {}", i, portal.transformIndex - row->assemblyTransformBase, portal.flags,
				shut[i] ? std::string("shut") : std::format("depth {} {}", portal.stackDepth, Name(nodes[portal.targetNode]))));
		}
		for (const auto& [group, portal] : groupPortals) waits[group] = waits[group] || shut[portal];
		for (const auto& [group, waiting] : waits) {
			std::vector<std::string> names;
			bool standIn = false;
			for (uint32_t at = groups[row->groupsBase + group].firstSegment;; ++at) {
				const uint32_t target = targets.at(at) & CLodLinkTargetGroupMask;
				standIn = standIn || standIns.contains(target);
				names.push_back(standIns.contains(target) ? std::string("a stand-in") : std::format("{} branches {}", Name(groups[target]), targets[at] >> CLodLinkTargetBranchShift & CLOD_BRANCH_ALL));
				if ((targets[at] & CLodLinkTargetLastBit) != 0u) break;
			}
			std::ranges::sort(names);
			// Nested portals of the root's own parts can wait too, so a stand-in may be there without a shut portal of the group itself.
			Expect(standIn || !waiting, "a link group with a shut portal to need the stand-in of its part");
			std::string text = std::format("link group {} needs", group);
			for (const std::string& name : names) text += " [" + name + "]";
			out.push_back(std::move(text));
		}
		return out;
	}
	bool AnyShut(uint32_t root) {
		return std::ranges::any_of(Describe(root), [](const std::string& line) { return line.ends_with("shut"); });
	}
	bool RegisterRootNoted(uint32_t root, bool withParts) {
		auto cached = CLodCache::TryLoadMergedMesh(RootKey(root));
		if (!cached) return false;
		m_rootData[root] = std::move(cached->prebuiltData);
		m_rootIdentity[root] = m_identity + 1u;
		return RegisterRoot(root, withParts);
	}
	// Each group's name is its bounds: that they differ is a control.
	size_t DistinctGroups(size_t& count) {
		std::set<std::string> names;
		count = 0;
		for (const auto& mesh : Rows<CLodMeshMetadata>(res::MeshMetadata)) {
			if (mesh.meshIdentityLo == 0u) continue;
			++count;
			names.insert(Name(Rows<CLodGpuGroup>(res::Groups)[mesh.groupsBase]));
		}
		return names.size();
	}
	void Expect(bool holds, std::string_view what) {
		if (!holds && error.empty()) error = what;
	}

private:
	std::map<uint32_t, std::shared_ptr<const std::vector<CLodPartReference>>> m_references; // by root
	template <class T>
	std::vector<T> Rows(std::string_view name) const {
		const auto buffer = std::dynamic_pointer_cast<org::DynamicBuffer>(store.Resources().at(name));
		const std::vector<std::byte> bytes = buffer->CaptureCpuShadowBytes();
		std::vector<T> rows(bytes.size() / sizeof(T));
		if (!rows.empty()) std::memcpy(static_cast<void*>(rows.data()), bytes.data(), rows.size() * sizeof(T));
		return rows;
	}
	static std::string Name(const CLodGpuGroup& group) {
		return std::format("group {} {} {} r{} e{} depth {}", group.bounds.center[0], group.bounds.center[1], group.bounds.center[2], group.bounds.radius, group.bounds.error, group.depth);
	}
	static std::string Name(const ClusterLODNode& node) {
		const auto& metric = node.traversalMetric;
		return std::format("node {} {} {} r{} e{}", metric.cullingSphere.x, metric.cullingSphere.y, metric.cullingSphere.z, metric.cullingSphere.w, metric.maxQuadricError);
	}
	uint32_t m_identity = 0;
	std::map<uint32_t, uint32_t> m_rootIdentity;
	std::map<uint32_t, ClusterLODPrebuiltData> m_rootData;
};

// All that can be done, until nothing is left to do.
void Finish(StoreRun& run, std::mt19937_64& random) {
	for (uint32_t round = 0; round < 500u; ++round) {
		run.TakeEvents();
		for (const uint32_t standIn : run.standIns) run.Request(standIn, 1u + static_cast<uint32_t>(random() % 100u));
		run.store.ServiceCLodParts();
		while (g_tasks->RunOne(random)) {}
		run.TakeEvents();
		if (run.loaded.size() + run.failed.size() == run.standIns.size() && run.store.GetCLodPartLoadStats().waiting == 0u) return;
	}
	run.Expect(false, "every part that was asked for to be loaded or refused within 500 service passes");
}

std::map<uint32_t, std::vector<std::string>> Reference(std::string& error) {
	StoreRun run;
	std::map<uint32_t, std::vector<std::string>> described;
	for (uint32_t part = 0; part < kParts; ++part) run.Expect(run.RegisterPart(part), "each part registered");
	for (uint32_t root = 0; root < kRoots; ++root) {
		run.Expect(run.RegisterRootNoted(root, true), "each root registered over its parts");
		if (!run.error.empty()) break;
		described[root] = run.Describe(root);
		run.Expect(std::ranges::any_of(described[root], [](const std::string& line) { return line.starts_with("portal"); }), "portals in each root");
	}
	size_t meshes = 0;
	const size_t names = run.DistinctGroups(meshes);
	run.Expect(meshes == kParts + kRoots && names == meshes, "a name for each group of its own");
	error = run.error;
	return described;
}

// What each root says now against the reference, which is final for one whose parts are all there.
std::string CompareRoots(StoreRun& run, const std::map<uint32_t, std::vector<std::string>>& reference, bool all) {
	for (const auto& [root, _] : run.roots) {
		const auto now = run.Describe(root);
		if (!run.error.empty()) return run.error;
		const bool waits = std::ranges::any_of(now, [](const std::string& line) { return line.ends_with("shut") || line.contains("a stand-in"); });
		if (waits && !all) continue;
		const auto& expected = reference.at(root);
		if (now == expected) continue;
		const auto [a, b] = std::ranges::mismatch(now, expected);
		return std::format("root {} as with its parts registered first, got '{}' for '{}'", root, a != now.end() ? *a : "nothing", b != expected.end() ? *b : "nothing");
	}
	return {};
}

std::string OrderCase(uint64_t seed, const std::map<uint32_t, std::vector<std::string>>& reference, std::string& text) {
	std::mt19937_64 random(seed);
	const auto below = [&](uint32_t n) { return static_cast<uint32_t>(random() % n); };
	StoreRun run;
	std::vector<uint32_t> rootsLeft{ 0u, 1u, 2u, 3u }, partsLeft;
	for (uint32_t part = 0; part < kParts; ++part) if (below(3u) == 0u) partsLeft.push_back(part); // the host's own
	std::ranges::shuffle(rootsLeft, random);
	std::ranges::shuffle(partsLeft, random);
	const size_t hostParts = partsLeft.size();
	uint32_t early = 0;
	for (uint32_t step = 0; step < 120u && run.error.empty(); ++step) {
		switch (below(8u)) {
		case 0:
			if (rootsLeft.empty()) break;
			run.Expect(run.RegisterRootNoted(rootsLeft.back(), false), "a root registered without its parts");
			rootsLeft.pop_back();
			break;
		case 1:
			if (partsLeft.empty() || below(3u) != 0u) break;
			run.Expect(run.RegisterPart(partsLeft.back()), "a part registered by the host at any time");
			partsLeft.pop_back();
			break;
		case 2:
			if (!run.roots.empty()) run.Toggle(std::next(run.roots.begin(), below(static_cast<uint32_t>(run.roots.size())))->first);
			break;
		case 3:
		case 4:
			run.TakeEvents();
			if (!run.standIns.empty()) run.Request(*std::next(run.standIns.begin(), below(static_cast<uint32_t>(run.standIns.size()))), below(65536u));
			break;
		case 5: run.store.ServiceCLodParts(); break;
		default: g_tasks->RunOne(random); break;
		}
		run.TakeEvents();
		if (step % 8u == 7u) {
			if (std::string wrong = CompareRoots(run, reference, false); !wrong.empty()) return wrong;
			early += static_cast<uint32_t>(run.loaded.size());
		}
	}
	for (const uint32_t root : rootsLeft) run.Expect(run.RegisterRootNoted(root, false), "a root registered without its parts");
	for (const uint32_t part : partsLeft) run.Expect(run.RegisterPart(part), "a part registered by the host at any time");
	Finish(run, random);
	const auto stats = run.store.GetCLodPartLoadStats();
	text = std::format("{} parts by the host, {} named, {} loaded, {} observed", hostParts, stats.named, stats.loaded, run.observed);
	if (!run.error.empty()) return run.error;
	if (stats.failed != 0u || stats.loaded != stats.named) return std::format("every named part loaded, got {} of {}, and {} failed", stats.loaded, stats.named, stats.failed);
	if (std::string wrong = CompareRoots(run, reference, true); !wrong.empty()) return wrong;
	// The groups of a part stream while a root that opens it is shown, whichever came first.
	CLodStreamingDomainSnapshot snapshot;
	run.store.GetCLodStreamingDomainSnapshot(snapshot);
	std::set<uint32_t> listed;
	for (const auto& range : snapshot.activeRanges) listed.insert(range.groupsBase);
	if (listed != run.active || listed.size() != snapshot.activeRanges.size()) return std::format("the snapshot's active ranges to be those of the events, got {} and {}", listed.size(), run.active.size());
	std::set<std::string> opened;
	for (const auto& [root, _] : run.templates) {
		for (const auto& name : run.roots.at(root)->ExternalParts()) opened.insert(name.primPath);
	}
	if (listed.size() != opened.size() + run.templates.size()) return std::format("{} parts and {} roots active, got {} ranges", opened.size(), run.templates.size(), listed.size());
	for (const auto& [root, _] : std::map(run.templates)) run.Toggle(root);
	run.TakeEvents();
	if (!run.active.empty()) return std::format("nothing active once no root is shown, got {} ranges", run.active.size());
	return run.error;
}

int RunOrder(uint64_t first, uint32_t count) {
	std::string error;
	const auto reference = Reference(error);
	if (!error.empty()) {
		std::printf("CONTROL FAILED: expected %s\n", error.c_str());
		return kBroken;
	}
	std::puts("CONTROL ok");
	int failures = 0;
	for (uint64_t seed = first; seed < first + count && failures < 3; ++seed) {
		std::string text;
		error = OrderCase(seed, reference, text);
		if (count <= 10u) std::printf("case %llu: %s\n", static_cast<unsigned long long>(seed), text.c_str());
		if (error.empty()) continue;
		++failures;
		std::printf("BUG parts-by-name: expected %s [seed %llu; %s]\n", error.c_str(), static_cast<unsigned long long>(seed), text.c_str());
	}
	std::printf("order: %u cases, %d failures\n", count, failures);
	return failures == 0 ? kPass : kBug;
}

int RunBadPart() {
	constexpr uint32_t kLast = kRoots - 1u; // it opens every part
	std::mt19937_64 random(3u);
	StoreRun run;
	run.Expect(run.RegisterRootNoted(kLast, false), "the root registered");
	if (run.error.empty()) run.Toggle(kLast);
	Finish(run, random);
	const auto lines = run.error.empty() ? run.Describe(kLast) : std::vector<std::string>{};
	if (!run.error.empty()) {
		std::printf("BUG parts-by-name: expected %s\n", run.error.c_str());
		return kBug;
	}
	const auto stats = run.store.GetCLodPartLoadStats();
	const auto shut = std::ranges::count_if(lines, [](const std::string& line) { return line.ends_with("shut"); });
	const auto open = std::ranges::count_if(lines, [](const std::string& line) { return line.contains(" depth 1 node"); });
	std::printf("%u loaded, %u failed, %lld portals shut, %lld open\n", stats.loaded, stats.failed, static_cast<long long>(shut), static_cast<long long>(open));
	if (stats.failed != 1u || stats.loaded != kParts - 1u || shut == 0 || open == 0 || run.active.size() != kParts) {
		std::printf("BUG parts-by-name: expected one part refused, its portals shut and the %u others active with the root, got %zu active\n", kParts - 1u, run.active.size());
		return kBug;
	}
	return kPass;
}

bool Spoil(const std::string& how, const fs::path& cache) {
	std::ifstream list(cache / "spoil.txt");
	std::vector<fs::path> files;
	for (std::string line; std::getline(list, line);) files.emplace_back(line);
	if (files.empty()) return false;
	for (const auto& path : files) {
		if (how == "damaged") fs::resize_file(path, fs::file_size(path) / 2u);
		else fs::remove(path);
	}
	return how != "content" || SavePart(kSpoiledPart, kSpoiledPart + 40u);
}

int Run(int argc, char** argv) {
	const std::string mode = argc > 1 ? argv[1] : "";
	if (mode == "build") return BuildCache(argv[2]) ? kPass : kBroken;
	if (mode == "spoil") return Spoil(argv[3], argv[2]) ? kPass : kBroken;
	if (mode != "order" && mode != "missing" && mode != "content" && mode != "damaged") {
		std::puts("usage: clod_parts_by_name order|missing|content|damaged [seed] [count]");
		return kBroken;
	}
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
	struct Reset { ~Reset() { org::runtime::SetActiveUploadPolicyService(nullptr); } } reset;
	if (mode != "order") return RunBadPart();
	return RunOrder(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1u, argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 30u);
}

} // namespace

int main(int argc, char** argv) {
	// Other processes build the cache and then spoil it, so that nothing of it is in memory or open here, nor while it is spoiled.
	const bool builds = argc > 2 && (std::string_view(argv[1]) == "build" || std::string_view(argv[1]) == "spoil");
	const std::string mode = argc > 1 ? argv[1] : "order";
	// The process id: tests that start side by side can read the same tick.
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const fs::path root = builds ? fs::path(argv[2]) : fs::temp_directory_path() / std::format("clod_parts_by_name_{}_{}", _getpid(), stamp);
	std::error_code ec;
	fs::create_directories(root, ec);
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	const auto prepare = [&](const char* step) {
		const intptr_t code = _spawnl(_P_WAIT, argv[0], "clod_parts_by_name", step, ("\"" + root.string() + "\"").c_str(), mode.c_str(), nullptr);
		if (code != 0) std::printf("the %s process ended with 0x%llx (errno %d)\n", step, static_cast<unsigned long long>(code), errno);
		return code == 0;
	};
	int result = kBroken;
	try {
		if (!SetCacheRootPath(root)) {
			std::puts("the cache root was already chosen");
		} else if (!builds && (!prepare("build") || (mode != "order" && !prepare("spoil")))) {
			std::puts("CONTROL FAILED: the cache could not be built");
		} else {
			result = Run(argc, argv);
		}
	} catch (const std::exception& e) {
		std::printf("unexpected exception: %s\n", e.what());
	}
	std::fflush(stdout);
	if (!builds) fs::remove_all(root, ec);
	return result;
}
