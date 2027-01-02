// A root's parts by name (CLodGeometryStore.h, "Parts by name"): the store loads them itself, when something asks for the root page of one by
// the number that stands for it.
//
//   clod_parts_by_name order [seed] [count]   roots, requests, background tasks, instances and a host's own registrations of the parts, in
//                                             a random order. A root's references name the same parts whichever came first, and never
//                                             change; at the end they are those of a store whose host registered every part first
//   clod_parts_by_name missing|content|damaged   a part whose entry is gone, is another than the portals were built against, or is cut
//                                             off: the references to it keep a number without pages, and all others lead to their part
//   clod_parts_by_name life|lifemissing [seed] [count]   with the page streamer: roots and parts are registered, drawn, let go of, forgotten and
//                                             brought back in a random order, while reads, uploads, frames and requests of frames that are
//                                             over are under way, and streaming starts anew now and then. What a frame can find by a number
//                                             is the part it means by it, and once all are forgotten nothing of them is left. missing: with
//                                             a part that cannot be loaded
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
#include <deque>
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

#include <ORGModuleServices/Buffers/BufferView.h>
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
#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>

#include "Managers/Singletons/DeletionManager.h"
#include "VirtualGeometry/Streaming/CLodPageStreamer.h"

namespace {

namespace clod = org::clod;
namespace fs = std::filesystem;
namespace modules = org::modules;
using namespace org::clod;
using DirectX::XMFLOAT3;

constexpr int kPass = 0, kBug = 1, kBroken = 2;
constexpr uint32_t kParts = 7u, kRoots = 5u, kSpoiledPart = 2u, kSkinnedPart = kParts - 1u;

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
	void DeclareCullingInputs(org::RenderPassBuilder&, const clod::CLodPhase&, bool) const override {}
};

// Holds what it is given until the test runs it, in any order.
class HeldTasks final : public clod::ICLodTaskRunner {
	struct Context final : clod::CLodTaskContext {
		bool StopRequested() const noexcept override { return false; }
	};
	struct Scope final : clod::ICLodTaskScope {
		explicit Scope(HeldTasks& owner) : tasks(owner) {}
		void Cancel() noexcept override {
			cancelled = true;
			std::erase_if(tasks.m_held, [](const Held& held) { return held.scope != nullptr && held.scope->cancelled; });
		}
		void Wait() override {}
		void CancelAndWait() override { Cancel(); }
		HeldTasks& tasks;
		bool cancelled = false;
	};
	struct Held {
		std::shared_ptr<Scope> scope;
		clod::CLodTask task;
	};

public:
	std::shared_ptr<clod::ICLodTaskScope> CreateScope(std::string_view) override { return std::make_shared<Scope>(*this); }
	bool Submit(const std::shared_ptr<clod::ICLodTaskScope>& scope, clod::CLodTaskLane, clod::CLodTaskKind, std::string_view, clod::CLodTask task) override {
		m_held.push_back({ std::static_pointer_cast<Scope>(scope), std::move(task) });
		return true;
	}
	bool SubmitBlockingIo(const std::shared_ptr<clod::ICLodTaskScope>& scope, clod::CLodTaskKind, std::string_view, clod::CLodTask operation, clod::CLodTaskLane,
		clod::CLodTask continuation) override {
		m_held.push_back({ std::static_pointer_cast<Scope>(scope), [operation = std::move(operation), continuation = std::move(continuation)](const clod::CLodTaskContext& context) {
							  operation(context);
							  continuation(context);
						  } });
		return true;
	}
	void ParallelFor(std::string_view, size_t count, const std::function<void(size_t)>& func) override {
		for (size_t i = 0; i < count; ++i) func(i);
	}
	uint32_t BlockingThreadCount() const noexcept override { return 1; }

	bool RunOne(std::mt19937_64& random) {
		if (m_held.empty()) return false;
		const size_t index = random() % m_held.size();
		const clod::CLodTask task = std::move(m_held[index].task);
		m_held.erase(m_held.begin() + static_cast<std::ptrdiff_t>(index));
		task(Context{});
		return true;
	}
	bool Empty() const { return m_held.empty(); }

private:
	std::vector<Held> m_held;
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
	services.frameProgress = [] { return clod::CLodFrameProgress{}; };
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

// kSkinnedPart follows two bones.
ClusterLODPrebuildArtifacts BuildPart(uint32_t shape, bool skinned) {
	constexpr uint32_t kQuads = 24u;
	const uint32_t stride = VertexLayout::VertexSize(kVertexNormals);
	std::vector<std::byte> vertices((kQuads + 1u) * (kQuads + 1u) * size_t{ stride });
	constexpr uint32_t kSkinStride = 88u; // position, normal, joints (2 x uint4), weights (2 x float4)
	std::vector<std::byte> skinning(skinned ? (kQuads + 1u) * (kQuads + 1u) * size_t{ kSkinStride } : 0u);
	std::vector<uint32_t> indices;
	for (uint32_t i = 0; i < (kQuads + 1u) * (kQuads + 1u); ++i) {
		const float u = static_cast<float>(i % (kQuads + 1u)) / kQuads, v = static_cast<float>(i / (kQuads + 1u)) / kQuads;
		const float s = static_cast<float>(shape);
		const XMFLOAT3 p{ u * (1.0f + 0.1f * s), v, 0.1f * std::sin(u * (11.0f + s)) * std::cos(v * (9.0f + 2.0f * s)) + 0.02f * std::sin(u * 51.0f + v * 43.0f + s) };
		const XMFLOAT3 n{ 0.0f, 0.0f, 1.0f };
		std::memcpy(vertices.data() + i * size_t{ stride } + VertexLayout::PositionOffset, &p, sizeof(p));
		std::memcpy(vertices.data() + i * size_t{ stride } + VertexLayout::NormalOffset, &n, sizeof(n));
		if (skinned) {
			const uint32_t joints[8]{ 0u, 1u };
			const float weights[8]{ 1.0f - u, u };
			std::byte* const at = skinning.data() + i * size_t{ kSkinStride };
			std::memcpy(at, &p, sizeof(p));
			std::memcpy(at + 12u, &n, sizeof(n));
			std::memcpy(at + 24u, joints, sizeof(joints));
			std::memcpy(at + 56u, weights, sizeof(weights));
		}
	}
	for (uint32_t row = 0; row < kQuads; ++row) {
		for (uint32_t column = 0; column < kQuads; ++column) {
			const uint32_t a = row * (kQuads + 1u) + column, b = a + 1u, c = a + kQuads + 1u, d = c + 1u;
			indices.insert(indices.end(), { a, b, d, a, d, c });
		}
	}
	return BuildClusterLODArtifactsFromGeometry(vertices, stride, skinned ? &skinning : nullptr, skinned ? kSkinStride : 0u, indices, {},
		kVertexNormals | (skinned ? kVertexSkinned : 0u), GetDefaultBuilderSettings());
}

bool SavePart(uint32_t part, uint32_t shape) {
	const auto built = BuildPart(shape, part == kSkinnedPart);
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
		names.push_back(DescribeClusterLODExternalPart(asset));
		if (part == kSkinnedPart) continue; // it cannot merge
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
	}
	std::mt19937_64 random(5u);
	for (uint32_t root = 0; root < kRoots; ++root) {
		if (root + 2u >= kRoots) {
			// The last root has all the parts: an assembly, whose placements of the skinned part have bones of their own. The one before it has
			// that part only, so nothing of it merges and it has no page of clusters.
			const bool all = root + 1u == kRoots;
			std::vector<ClusterLODAssemblyInstanceSpec> placements(9u);
			for (uint32_t place = 0; place < placements.size(); ++place) {
				placements[place].partIndex = all ? place % kParts : 0u;
				placements[place].transform = { { 1, 0, 0, static_cast<float>(place % 3u) * 2.0f }, { 0, 1, 0, static_cast<float>(place / 3u) * 1.5f }, { 0, 0, 1, 0 } };
				if (!all || placements[place].partIndex == kSkinnedPart) placements[place].boneRemapIndices = { 2u * place, 2u * place + 1u };
			}
			const auto assembly = BuildClusterLODAssembly(std::span(std::as_const(names)).subspan(all ? 0u : kSkinnedPart), placements);
			if (CLodCache::SaveMergedMesh(RootKey(root), assembly.prebuiltData, assembly.cacheBuildData.AsPayload())) continue;
			std::printf("the assembly was not saved\n");
			return false;
		}
		ClusterLODMergeSettings merge = settings;
		std::vector<ClusterLODMergeGeometry> geometries;
		std::vector<ClusterLODMergeItem> items;
		std::map<uint32_t, uint32_t> ordinals;
		for (uint32_t place = 0; place < 9u; ++place) {
			const uint32_t part = static_cast<uint32_t>(random() % kSkinnedPart);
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

class StoreRun {
public:
	clod::CLodGeometryStore store;
	std::map<uint32_t, std::shared_ptr<CLodMeshAsset>> parts, roots; // those the host registered
	std::map<uint32_t, uint32_t> templates;                          // by root: its active template's row
	std::set<uint32_t> standIns, loaded, failed;                     // by the number that stands for a part
	void Request(uint32_t standIn, uint32_t priority) { store.RequestCLodPart(standIn, priority); }
	std::set<uint32_t> active;                                       // the numbers of the active parts
	uint32_t observed = 0;                                           // calls of the parts observer
	std::string error;

	StoreRun() {
		// As the renderer has them: the tables then take whole rows only.
		for (const auto& [_, resource] : store.Resources()) {
			if (const auto buffer = std::dynamic_pointer_cast<org::DynamicBuffer>(resource)) buffer->EnableVersionedGraphJournal();
		}
		store.SetPartsObserver([this](std::span<const CLodAttachedPart>) { ++observed; });
		// The template table starts with room for one row, and CreateStaticTemplates only asks for more. Adding rows grows it.
		std::lock_guard lock(store.AuthoringMutex());
		std::vector<std::unique_ptr<org::BufferView>> rows;
		for (uint32_t i = 0; i < 4u * kRoots; ++i) rows.push_back(store.AddTemplateRow({}));
		for (const auto& row : rows) store.ReleaseTemplateRow(row.get());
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
			const uint32_t part = event.standInPart;
			switch (event.kind) {
			case CLodStreamingDomainEventKind::PartNamed: Expect(standIns.insert(part).second, "a part named once, by a number of its own"); break;
			case CLodStreamingDomainEventKind::PartLoaded:
				Expect(standIns.contains(part) && !failed.contains(part) && loaded.insert(part).second && event.priority != 0u && Loaded(Rows<CLodMeshMetadata>(res::MeshMetadata).at(part)),
					"a named part loaded once, under the number it was named by, with a priority");
				break;
			case CLodStreamingDomainEventKind::PartFailed: Expect(standIns.contains(part) && !loaded.contains(part) && failed.insert(part).second, "a named part to fail once"); break;
			case CLodStreamingDomainEventKind::PartActivated: {
				Expect(active.insert(event.streamed.part).second, "a part activated while it was not active");
				if (event.streamed.references == nullptr) break;
				const auto [known, first] = m_references.try_emplace(event.streamed.part, event.streamed.references);
				Expect(first || known->second == event.streamed.references, "a root's references never to change");
				break;
			}
			case CLodStreamingDomainEventKind::PartDeactivated: Expect(active.erase(event.streamed.part) == 1u, "a part deactivated while it was active"); break;
			default: break;
			}
		}
	}

	// Whether a root was shown yet: its references are known from then on.
	bool Shown(uint32_t root) const { return m_references.contains(m_rootParts.at(root)); }
	// The parts that a root's pages name, in their order. Also checks what holds at any time.
	std::vector<std::string> Describe(uint32_t root) {
		const auto metadata = Rows<CLodMeshMetadata>(res::MeshMetadata);
		Expect(metadata.at(m_rootParts.at(root)).meshIdentityLo == m_rootIdentity.at(root), "a metadata row of the root");
		std::vector<std::string> out;
		for (const CLodPartReference& reference : *m_references.at(m_rootParts.at(root))) {
			const CLodMeshMetadata& part = metadata.at(reference.part);
			Expect(reference.rootSlot != 0u && (Loaded(part) ? part.rootPageSlot == reference.rootSlot : part.rootPageSlot == 0u), "a root's reference to name the part and its root page");
			Expect(Loaded(part) || (standIns.contains(reference.part) && !loaded.contains(reference.part)), "a loaded part under the number it was named by");
			out.push_back(std::format("reference {} {}", out.size(), Loaded(part) ? Name(part) : std::string("waits")));
		}
		return out;
	}
	bool RegisterRootNoted(uint32_t root, bool withParts) {
		auto cached = CLodCache::TryLoadMergedMesh(RootKey(root));
		if (!cached) return false;
		m_rootIdentity[root] = m_identity + 1u;
		if (!RegisterRoot(root, withParts)) return false;
		const auto metadata = Rows<CLodMeshMetadata>(res::MeshMetadata);
		const auto row = std::ranges::find_if(metadata, [&](const CLodMeshMetadata& mesh) { return mesh.meshIdentityLo == m_rootIdentity[root] && mesh.meshIdentityHi == 0u; });
		if (row != metadata.end()) m_rootParts[root] = static_cast<uint32_t>(row - metadata.begin());
		return row != metadata.end();
	}
	// A part's name is its bounds and how many groups it has: that they differ is a control.
	size_t DistinctParts(size_t& count) {
		std::set<std::string> names;
		count = 0;
		for (const auto& mesh : Rows<CLodMeshMetadata>(res::MeshMetadata)) {
			if (!Loaded(mesh)) continue;
			++count;
			names.insert(Name(mesh));
		}
		return names.size();
	}
	void Expect(bool holds, std::string_view what) {
		if (!holds && error.empty()) error = what;
	}

	template <class T>
	std::vector<T> Rows(std::string_view name) const {
		const auto buffer = std::dynamic_pointer_cast<org::DynamicBuffer>(store.Resources().at(name));
		const std::vector<std::byte> bytes = buffer->CaptureCpuShadowBytes();
		std::vector<T> rows(bytes.size() / sizeof(T));
		if (!rows.empty()) std::memcpy(static_cast<void*>(rows.data()), bytes.data(), rows.size() * sizeof(T));
		return rows;
	}
	static bool Loaded(const CLodMeshMetadata& mesh) { return mesh.meshIdentityLo != 0u || mesh.meshIdentityHi != 0u; }
	static std::string Name(const CLodMeshMetadata& mesh) {
		const auto& sphere = mesh.cutSphere;
		return std::format("part {} {} {} r{} g{}", sphere[0], sphere[1], sphere[2], sphere[3], mesh.cutGroupCount);
	}
	// Each part's groups are its own, within its sphere and sorted by error. Says how many parts have some.
	size_t CheckCutGroups() {
		const auto groups = Rows<CLodCutGroup>(res::CutGroups);
		std::map<uint32_t, uint32_t> taken; // first row, count
		for (const auto& mesh : Rows<CLodMeshMetadata>(res::MeshMetadata)) {
			const uint32_t count = mesh.cutGroupCount & ~CLOD_CUT_GROUPS_PARTIAL;
			if (!Loaded(mesh) || count == 0u) continue;
			Expect(size_t{ mesh.firstCutGroup } + count <= groups.size(), "a part's cut groups within their table");
			if (!error.empty()) return 0u;
			Expect(taken.emplace(mesh.firstCutGroup, count).second, "no two parts with the same cut groups");
			for (uint32_t i = 0; i < count; ++i) {
				const CLodCutGroup& group = groups[mesh.firstCutGroup + i];
				const float x = group.sphere[0] - mesh.cutSphere[0], y = group.sphere[1] - mesh.cutSphere[1], z = group.sphere[2] - mesh.cutSphere[2];
				Expect(std::sqrt(x * x + y * y + z * z) + group.sphere[3] <= mesh.cutSphere[3] * 1.0001f, "a cut group within its part's sphere");
				Expect(i == 0u || groups[mesh.firstCutGroup + i - 1u].error <= group.error, "a part's cut groups sorted by error");
			}
		}
		uint32_t end = 0;
		for (const auto& [first, count] : taken) {
			Expect(first >= end, "no two parts with the same cut groups");
			end = first + count;
		}
		return taken.size();
	}

private:
	std::map<uint32_t, std::shared_ptr<const std::vector<CLodPartReference>>> m_references; // by the root's number
	uint32_t m_identity = 0;
	std::map<uint32_t, uint32_t> m_rootIdentity;
	std::map<uint32_t, uint32_t> m_rootParts; // their numbers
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
		run.Toggle(root);
		run.TakeEvents();
		if (!run.Shown(root)) {
			run.Expect(false, "references of each root once it is shown");
			break;
		}
		described[root] = run.Describe(root);
		run.Expect(!described[root].empty(), "references in each root");
	}
	size_t meshes = 0;
	const size_t names = run.DistinctParts(meshes);
	run.Expect(meshes == kParts + kRoots && names == meshes, "a name for each part of its own");
	run.Expect(run.CheckCutGroups() >= kParts, "cut groups of each part");
	error = run.error;
	return described;
}

// What each root says now against the reference, which is final for one whose parts are all there.
std::string CompareRoots(StoreRun& run, const std::map<uint32_t, std::vector<std::string>>& reference, bool all) {
	for (const auto& [root, _] : run.roots) {
		if (!run.Shown(root)) {
			if (all) return std::format("root {} shown at the end", root);
			continue;
		}
		const auto now = run.Describe(root);
		if (!run.error.empty()) return run.error;
		const bool waits = std::ranges::any_of(now, [](const std::string& line) { return line.ends_with("waits"); });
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
	std::vector<uint32_t> rootsLeft{ 0u, 1u, 2u, 3u, 4u }, partsLeft;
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
	for (uint32_t root = 0; root < kRoots; ++root) if (run.error.empty() && !run.Shown(root) && !run.templates.contains(root)) run.Toggle(root);
	Finish(run, random);
	const auto stats = run.store.GetCLodPartLoadStats();
	text = std::format("{} parts by the host, {} named, {} loaded, {} observed", hostParts, stats.named, stats.loaded, run.observed);
	if (!run.error.empty()) return run.error;
	if (stats.failed != 0u || stats.loaded != stats.named) return std::format("every named part loaded, got {} of {}, and {} failed", stats.loaded, stats.named, stats.failed);
	if (std::string wrong = CompareRoots(run, reference, true); !wrong.empty()) return wrong;
	// The pages of a part stream while a root that opens it is shown, whichever came first.
	CLodStreamingDomainSnapshot snapshot;
	run.store.GetCLodStreamingDomainSnapshot(snapshot);
	std::set<uint32_t> listed;
	for (const auto& part : snapshot.streamedParts) listed.insert(part.part);
	if (listed != run.active || listed.size() != snapshot.streamedParts.size()) return std::format("the snapshot's parts to be those of the events, got {} and {}", listed.size(), run.active.size());
	std::set<std::string> opened;
	for (const auto& [root, _] : run.templates) {
		for (const auto& name : run.roots.at(root)->ExternalParts()) opened.insert(name.primPath);
	}
	if (listed.size() != opened.size() + run.templates.size()) return std::format("{} parts and {} roots active, got {}", opened.size(), run.templates.size(), listed.size());
	for (const auto& [root, _] : std::map(run.templates)) run.Toggle(root);
	run.TakeEvents();
	if (!run.active.empty()) return std::format("nothing active once no root is shown, got {} parts", run.active.size());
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

// ---- Meshes that come and go.

// What the host adapter does (MeshManagerCLodGeometryStorage).
class StoreStorage final : public clod::ICLodGeometryStorage {
public:
	explicit StoreStorage(clod::CLodGeometryStore& store) : m_store(store) {}
	void GetCLodStreamingDomainSnapshot(CLodStreamingDomainSnapshot& value) const override { m_store.GetCLodStreamingDomainSnapshot(value); }
	void DrainCLodStreamingDomainEvents(std::vector<CLodStreamingDomainEvent>& value, uint64_t& generation) override { m_store.DrainCLodStreamingDomainEvents(value, generation); }
	void SetCLodActiveBranches(uint32_t branches) override { m_store.SetCLodActiveBranches(branches); }
	CLodStreamingDebugStats GetCLodStreamingDebugStats() const override { return m_store.GetCLodStreamingDebugStats(); }
	void ProcessCLodDiskStreamingIO() override { m_store.ProcessCLodDiskStreamingIO(); }
	void QueueCLodPageReads(std::vector<CLodPageReadRequest> requests, std::vector<bool>& accepted) override { m_store.QueueCLodPageReads(std::move(requests), accepted); }
	void DrainCompletedCLodPageReads(std::vector<CLodPageReadCompletion>& value) override { m_store.DrainCompletedCLodPageReads(value); }
	void SetCLodRootPageAddress(uint32_t part, uint32_t address) override { m_store.SetCLodRootPageAddress(part, address); }
	void SetCLodPageAddresses(uint32_t part, uint32_t entry, std::span<const uint32_t> addresses) override { m_store.SetCLodPageAddresses(part, entry, addresses); }
	bool IsCLodGpuDirectReadEnabled() const override { return false; }
	std::pair<std::size_t, std::size_t> GetPendingCLodGpuReadCounts() const override { return {}; }
	bool LaunchPendingCLodGpuReads(modules::FileReadFencePoint) override { return false; }
	void InvalidateCLodDiskStreamingPipeline() override { m_store.InvalidateCLodDiskStreamingPipeline(); }
	clod::PagePool* GetCLodPagePool() const override { return m_store.GetCLodPagePool(); }
	void SetCLodStreamingUploadFunction(clod::PagePool::UploadFn fn) override { m_store.SetCLodStreamingUploadFunction(std::move(fn)); }
	void SetCLodStreamingWakeFunction(std::function<void()> fn) override { m_store.SetCLodStreamingWakeFunction(std::move(fn)); }
	void RequestCLodPart(uint32_t standInPart, uint32_t priority) override { m_store.RequestCLodPart(standInPart, priority); }
	void ServiceCLodParts() override { m_store.ServiceCLodParts(); }
	void SetCLodPartGone(uint32_t part) override {
		if (onGone) onGone(part);
		m_store.SetCLodPartGone(part);
	}
	void SetCLodPartBaseIn(uint32_t part, uint32_t activation, bool in) override { m_store.SetCLodPartBaseIn(part, activation, in); }
	std::function<void(uint32_t)> onGone;

private:
	clod::CLodGeometryStore& m_store;
};

// The first page of every mesh by its name, learned as they come and the same in every case.
std::map<std::string, uint64_t> g_rootPages;

class LifeRun {
public:
	LifeRun(uint64_t seed, const std::map<uint32_t, std::vector<std::string>>& reference, bool faulty)
		: m_random(seed), m_reference(reference), m_faulty(faulty), m_storage(m_run.store), m_idleMs(Below(3u) == 0u ? 200u : 4000u) {
		{
			std::lock_guard lock(g_clodMeshSources.mutex);
			g_clodMeshSources.meshes.clear(); // of a case that did not end
		}
		m_rootTable = m_run.store.Resources().at(res::RootPages);
		m_words.assign(kMaxCLodParts, 0u);
		m_storage.onGone = [this](uint32_t part) { PartGone(part); };
		StartStreaming();
	}
	uint32_t returns = 0, reused = 0, resets = 0, checks = 0, released = 0, waited = 0, held = 0;

	std::string Play(uint32_t steps, bool toTheEnd) {
		for (uint32_t step = 0; step < steps && m_run.error.empty(); ++step) {
			if (step % 64u == 0u) m_pace = static_cast<Pace>(Below(4u));
			switch (Below(12u)) {
			case 0: Register(); break;
			case 1:
			case 2: Show(); break;
			case 3: Hide(); break;
			case 4:
				if (m_pace != Pace::NoFrames) Submit();
				break;
			case 5:
				if (m_pace != Pace::NoFrames && (m_pace != Pace::LongFrames || Below(8u) == 0u)) EndFrame();
				break;
			case 6:
			case 7: g_tasks->RunOne(m_random); break;
			case 8:
				if (Below(25u) == 0u) Reset();
				break;
			case 9:
				if (Below(30u) == 0u) Settle();
				break;
			default:
				for (uint32_t ticks = m_pace == Pace::Even ? 1u : 1u + Below(16u); ticks != 0u; --ticks) Tick();
				break;
			}
		}
		if (!toTheEnd || !m_run.error.empty()) return m_run.error; // and all goes as it is
		Settle();
		while (std::ranges::any_of(m_meshes, [](const Mesh& mesh) { return !mesh.templates.empty(); })) Hide();
		while (!m_frames.empty()) EndFrame();
		// What was registered and never drawn, or not since, has no template to be released with.
		for (Mesh& mesh : m_meshes) {
			if (mesh.registered) Expect(Forget(mesh), "a mesh without templates forgotten");
		}
		Quiet();
		Nothing();
		return m_run.error;
	}

	// A part that a template draws and a portal opens, when the template goes: the view still sees it through the portal.
	std::string PlayPortalKeepsBase() {
		m_idleMs = 1000000u; // no one reports what is used
		const auto take = [&](bool isRoot, uint32_t index) -> size_t {
			Mesh mesh{ .isRoot = isRoot, .index = index };
			if (!isRoot) mesh.asset = std::make_shared<CLodMeshAsset>(CLodCacheLoader::TryLoadPrebuilt(PartIdentity(index)));
			else if (auto cached = CLodCache::TryLoadMergedMesh(RootKey(index))) mesh.asset = std::make_shared<CLodMeshAsset>(std::optional(std::move(cached->prebuiltData)));
			Expect(mesh.asset != nullptr && m_run.Register(mesh.asset, {}), "a mesh registered");
			if (!m_run.error.empty()) return 0u;
			mesh.registered = true;
			mesh.part = *m_run.store.PartOf(mesh.asset.get());
			CLodStaticTemplateDesc desc;
			desc.asset = mesh.asset.get();
			mesh.templates.push_back(m_run.store.CreateStaticTemplates({ &desc, 1u })[0].meshTemplateIndex);
			m_meshes.push_back(std::move(mesh));
			return m_meshes.size() - 1u;
		};
		const size_t part = take(false, 0u);
		take(true, kRoots - 1u); // it opens every part
		Quiet();
		if (!m_run.error.empty()) return m_run.error;
		const uint32_t number = m_meshes[part].part;
		Expect(Usable(number), "the base of a part that is drawn in");
		m_run.store.ReleaseStaticTemplates(m_meshes[part].templates);
		m_meshes[part].templates.clear();
		Expect(Forget(m_meshes[part]), "a mesh forgotten that a portal still opens");
		for (uint32_t tick = 0; tick < 40u; ++tick) {
			Tick();
			Expect(Usable(number), "the base of a part in while a portal opens it, also when its own template has gone");
		}
		// The host's mesh can have the number of a part whose load by name failed before.
		m_streamer.PartFailed(m_meshes.back().part);
		Expect(!m_streamer.IsUnloadable(CLodPackEntryName(1u, m_meshes.back().part)), "the pages of a mesh asked for, although a load by name under its number failed");
		return m_run.error;
	}

private:
	// Ticks and frames have nothing to do with each other: the first come with every wake of the service, the others as the GPU is done.
	enum class Pace : uint32_t { Even, ManyTicks, LongFrames, NoFrames };
	struct Mesh {
		bool isRoot = false;
		uint32_t index = 0;
		std::shared_ptr<CLodMeshAsset> asset;
		bool registered = false;
		uint32_t part = 0;
		uint32_t identity = 0;
		std::vector<uint32_t> templates; // that frames draw once they are ready
		bool ready = false;              // the last of them: from then on its base is in
		uint32_t leaving = 0;            // templates that wait for frames
	};
	struct Drawn {
		std::string name;
		uint32_t part = 0, identity = 0;
		uint32_t root = ~0u;
		std::shared_ptr<const std::vector<CLodPartReference>> references;
		bool ready = false;
	};
	struct Leaving {
		size_t mesh = 0;
		uint32_t row = 0;
	};
	// What a frame read from the directory, and may use until it is over.
	struct Held {
		std::string name;
		uint32_t address = 0;
		std::pair<const void*, uint64_t> place;
		uint64_t content = 0;
	};
	struct Frame {
		std::vector<Drawn> drawn;
		std::vector<Held> held;
		std::vector<CLodMeshMetadata> rows; // as published when it was submitted
		std::vector<Leaving> releases;      // once it is over
	};
	struct Upload {
		bool rootWord = false;
		uint32_t part = 0, value = 0;
		std::pair<const void*, uint64_t> place;
		uint64_t content = 0;
	};
	struct Content {
		uint32_t part = 0;
		uint64_t content = 0;
	};

	uint32_t Below(uint32_t n) { return static_cast<uint32_t>(m_random() % n); }
	void Expect(bool holds, std::string_view what) { m_run.Expect(holds, what); }
	static std::string NameOf(const Mesh& mesh) { return std::format("{} {}", mesh.isRoot ? "root" : "/part", mesh.index); }

	// ---- The host

	void Register() {
		Mesh wanted{ .isRoot = Below(3u) != 0u };
		wanted.index = Below(wanted.isRoot ? kRoots : kParts);
		auto known = std::ranges::find_if(m_meshes, [&](const Mesh& mesh) { return mesh.isRoot == wanted.isRoot && mesh.index == wanted.index; });
		if (known == m_meshes.end()) {
			m_meshes.push_back(wanted);
			known = m_meshes.end() - 1;
		}
		Mesh& mesh = *known;
		if (mesh.registered || (m_faulty && !mesh.isRoot && mesh.index == kSpoiledPart)) return;
		if (mesh.asset != nullptr) ++returns;
		if (mesh.asset != nullptr && Below(2u) == 0u) mesh.asset->EnsureApplied();
		else if (!mesh.isRoot) mesh.asset = std::make_shared<CLodMeshAsset>(CLodCacheLoader::TryLoadPrebuilt(PartIdentity(mesh.index)));
		else if (auto cached = CLodCache::TryLoadMergedMesh(RootKey(mesh.index))) mesh.asset = std::make_shared<CLodMeshAsset>(std::optional(std::move(cached->prebuiltData)));
		std::vector<const CLodMeshAsset*> given;
		if (mesh.isRoot && Below(3u) == 0u) {
			// From a host that has all of them registered.
			for (const auto& name : mesh.asset->ExternalParts()) {
				const auto part = std::ranges::find_if(m_meshes, [&](const Mesh& each) { return !each.isRoot && each.registered && std::format("/part{}", each.index) == name.primPath; });
				if (part != m_meshes.end()) given.push_back(part->asset.get());
			}
			if (given.size() != mesh.asset->ExternalParts().size()) given.clear();
		}
		{
			std::lock_guard lock(m_run.store.AuthoringMutex());
			Expect(m_run.store.CheckMesh(*mesh.asset, false, false, 1u) == CLodMeshCheck::Ok, "a mesh that can be registered, for the first time or again");
		}
		Expect(m_run.Register(mesh.asset, given), "a mesh registered");
		if (!m_run.error.empty()) return;
		mesh.registered = true;
		mesh.identity = ++m_registrations;
		mesh.part = *m_run.store.PartOf(mesh.asset.get());
		if (m_goneParts.contains(mesh.part)) ++reused;
	}
	void Show() {
		if (m_meshes.empty()) return;
		Mesh& mesh = m_meshes[Below(static_cast<uint32_t>(m_meshes.size()))];
		if (!mesh.registered || mesh.templates.size() >= 2u) return;
		CLodStaticTemplateDesc desc;
		desc.asset = mesh.asset.get();
		const auto created = m_run.store.CreateStaticTemplates({ &desc, 1u });
		if (created[0].pendingResources) return;
		Expect(created[0].valid && created[0].clodMeshMetadataIndex == mesh.part, "a template of a registered mesh, with its number");
		mesh.templates.push_back(created[0].meshTemplateIndex);
		mesh.ready = false;
	}
	// As the host asks before it draws a template for the first time.
	bool Ready(Mesh& mesh) {
		if (mesh.ready) return true;
		std::lock_guard lock(m_run.store.AuthoringMutex());
		mesh.ready = m_run.store.IsTemplateReady(mesh.templates.back());
		if (!mesh.ready) ++waited;
		return mesh.ready;
	}
	// Its rows go once the frames up to now are over.
	void Hide() {
		std::vector<size_t> shown;
		for (size_t i = 0; i < m_meshes.size(); ++i) if (!m_meshes[i].templates.empty()) shown.push_back(i);
		if (shown.empty()) return;
		const size_t index = shown[Below(static_cast<uint32_t>(shown.size()))];
		const Leaving leaving{ index, m_meshes[index].templates.back() };
		m_meshes[index].templates.pop_back();
		++m_meshes[index].leaving;
		if (m_frames.empty()) Release(leaving);
		else m_frames.back().releases.push_back(leaving);
	}
	void Release(const Leaving& leaving) {
		Mesh& mesh = m_meshes[leaving.mesh];
		--mesh.leaving;
		++released;
		m_run.store.ReleaseStaticTemplates({ &leaving.row, 1u });
		const bool unused = mesh.templates.empty() && mesh.leaving == 0u;
		Expect(Forget(mesh) == unused, "a mesh forgotten with its last template and not before");
	}
	bool Forget(Mesh& mesh) {
		std::lock_guard lock(m_run.store.AuthoringMutex());
		if (!m_run.store.ForgetMesh(mesh.asset->Id())) return false;
		mesh.registered = false;
		Expect(!m_run.store.PartOf(mesh.asset.get()), "no number for a mesh that was forgotten");
		return true;
	}

	// ---- Frames

	// The last frame is recorded until the next one begins, or its end is waited for. The host counts it as submitted only then.
	void CloseFrame() {
		if (std::exchange(m_recording, false)) ++m_framesSubmitted;
	}
	uint64_t LastFrameBegun() const { return m_framesSubmitted + (m_recording ? 1u : 0u); }
	void Submit() {
		if (m_frames.size() >= 3u) return;
		CloseFrame();
		m_recording = true;
		Frame frame;
		frame.rows = m_run.Rows<CLodMeshMetadata>(res::MeshMetadata);
		CLodStreamingDomainSnapshot snapshot;
		m_run.store.GetCLodStreamingDomainSnapshot(snapshot);
		for (Mesh& mesh : m_meshes) {
			// Some hosts do not wait.
			if (mesh.templates.empty() || (!Ready(mesh) && Below(4u) != 0u)) continue;
			const auto streamed = std::ranges::find(snapshot.streamedParts, mesh.part, &CLodStreamedPart::part);
			Expect(streamed != snapshot.streamedParts.end() && streamed->keepBase, "a mesh with a template streamed, with its base");
			if (!m_run.error.empty()) return;
			frame.drawn.push_back({ NameOf(mesh), mesh.part, mesh.isRoot ? mesh.index : ~0u, mesh.isRoot ? mesh.index : ~0u, streamed->references, mesh.ready });
		}
		m_frames.push_back(std::move(frame));
		Hold(m_frames.back());
	}
	void Hold(Frame& frame) {
		const auto hold = [&](uint32_t part, const std::string& name) {
			const uint32_t word = m_words[part];
			if (word == 0u || word == CLOD_DIRECTORY_UNLOADABLE || std::ranges::any_of(frame.held, [&](const Held& each) { return each.address == word; })) return;
			const auto place = Places().find(word);
			const auto content = place != Places().end() ? m_contents.find(place->second) : m_contents.end();
			if (content == m_contents.end()) Expect(false, "a page where a root page's word leads");
			else frame.held.push_back({ name, word, place->second, content->second.content });
		};
		for (const Drawn& drawn : frame.drawn) {
			hold(drawn.part, drawn.name);
			if (drawn.references == nullptr) continue;
			for (const CLodPartReference& reference : *drawn.references) hold(reference.part, std::format("part {}", reference.part));
		}
	}
	// The GPU reads at any time until the frame is over.
	void Look(const Frame& frame) {
		for (const Held& each : frame.held) {
			++held;
			const auto place = Places().find(each.address);
			Expect(place != Places().end() && place->second == each.place, std::format("the memory of a page of '{}' there while a frame may read it", each.name));
			const auto content = m_contents.find(each.place);
			Expect(content != m_contents.end() && content->second.content == each.content, std::format("a page of '{}' as it was while a frame may read it", each.name));
		}
		for (const Drawn& drawn : frame.drawn) {
			++checks;
			Expect(StoreRun::Loaded(frame.rows.at(drawn.part)), "a row for a mesh that is drawn");
			Page(drawn.name, drawn.part);
			if (drawn.ready) Expect(Usable(drawn.part), std::format("the base of '{}' in from the time on that it was said to be: {}", drawn.name, m_streamer.Describe(CLodPackEntryName(0u, drawn.part))));
			if (drawn.references == nullptr || drawn.root == ~0u) continue;
			const auto names = m_reference.find(drawn.root); // none with a spoiled part
			for (size_t i = 0; i < drawn.references->size(); ++i) {
				const CLodPartReference& reference = drawn.references->at(i);
				const CLodMeshMetadata& row = frame.rows.at(reference.part);
				if (StoreRun::Loaded(row) && names != m_reference.end()) Expect(std::format("reference {} {}", i, StoreRun::Name(row)) == names->second.at(i), "a root's reference to name the part it was built with");
				const std::string& path = PartOfReference(drawn.root, i);
				Page(std::format("/part {}", path.substr(5u)), reference.part);
				if (Below(4u) == 0u) m_late.emplace_back(m_tick + Below(12u), CLodPackEntryName(Below(3u) == 0u ? Below(6u) : 0u, reference.part));
			}
			if (Below(3u) == 0u) m_late.emplace_back(m_tick + Below(12u), CLodPackEntryName(Below(8u), drawn.part));
		}
	}
	// If the GPU finds a page for the part, it is the first one of the mesh with this name.
	void Page(const std::string& name, uint32_t part) {
		const uint32_t word = m_words[part];
		if (word == 0u || word == CLOD_DIRECTORY_UNLOADABLE) return;
		const auto place = Places().find(word);
		const auto content = place != Places().end() ? m_contents.find(place->second) : m_contents.end();
		if (content == m_contents.end()) {
			Expect(false, "a page where a root page's word leads");
			return;
		}
		Expect(content->second.part == part, "a page of the part where its root page's word leads");
		const auto [known, first] = g_rootPages.try_emplace(name, content->second.content);
		Expect(first || known->second == content->second.content, std::format("the first page of '{}' where a frame looks for it", name));
	}
	const std::string& PartOfReference(uint32_t root, size_t index) {
		auto& names = m_partNames[root];
		if (names.empty()) {
			for (const auto& name : CLodCache::TryLoadMergedMesh(RootKey(root))->prebuiltData.externalParts) names.push_back(name.primPath);
		}
		return names.at(index);
	}
	void EndFrame() {
		if (m_frames.empty()) return;
		if (m_frames.size() == 1u) CloseFrame();
		Look(m_frames.front());
		const Frame frame = std::move(m_frames.front());
		m_frames.pop_front();
		++m_framesFinished;
		for (const Leaving& leaving : frame.releases) Release(leaving);
	}

	// ---- Streaming, as CLodStreamingSystem does it

	void StartStreaming() {
		m_storage.SetCLodStreamingUploadFunction([this](const void* data, size_t, org::runtime::UploadTarget target, size_t offset) {
			if (target.pinned != m_rootTable) return;
			Upload upload{ .rootWord = true, .part = static_cast<uint32_t>(offset / sizeof(uint32_t)) };
			std::memcpy(&upload.value, data, sizeof(upload.value));
			m_batch.push_back(upload);
		});
		m_storage.GetCLodPagePool()->SetUploadFunction([this](const void* data, size_t bytes, org::runtime::UploadTarget target, size_t offset, const uint32_t* part) {
			if (part == nullptr) {
				m_batch.push_back({}); // words of a directory
				return;
			}
			uint64_t hash = 1469598103934665603ull;
			for (size_t i = 0; i < bytes; ++i) hash = (hash ^ static_cast<uint8_t>(static_cast<const std::byte*>(data)[i])) * 1099511628211ull;
			const std::pair<const void*, uint64_t> place{ target.pinned.get(), offset };
			for (const Frame& frame : m_frames) {
				for (const Held& each : frame.held) Expect(each.place != place, std::format("no page given out again that a frame may read: it was one of '{}', and is one of part {} now", each.name, *part));
			}
			m_batch.push_back({ .part = *part, .place = place, .content = hash });
		});
		m_streamer.Attach(&m_storage);
		m_fullReset = true;
	}
	// A graph is built anew: what was submitted has run, what was not is lost.
	void Reset() {
		while (!m_frames.empty()) EndFrame();
		++resets;
		m_storage.SetCLodStreamingUploadFunction({});
		m_storage.InvalidateCLodDiskStreamingPipeline();
		while (!m_batches.empty()) Arrive();
		m_batch.clear();
		m_stopping = true;
		m_streamer.Clear();
		m_stopping = false;
		m_words = m_run.Rows<uint32_t>(res::RootPages);
		m_words.resize(kMaxCLodParts, 0u);
		Expect(std::ranges::all_of(m_words, [](uint32_t word) { return word == 0u || word == CLOD_DIRECTORY_UNLOADABLE; }), "no page to be found once streaming has stopped");
		m_contents.clear();
		m_wordTaken.clear();
		m_late.clear();
		for (Mesh& mesh : m_meshes) {
			mesh.ready = false;
			if (!mesh.templates.empty()) Expect(!Ready(mesh), "no template ready while no page is in");
		}
		StartStreaming();
	}
	void Arrive() {
		for (const Upload& upload : m_batches.front()) {
			if (upload.rootWord) {
				if (upload.value == 0u && m_words.at(upload.part) != 0u) m_wordTaken[upload.part] = LastFrameBegun();
				m_words.at(upload.part) = upload.value;
			} else if (upload.place.first != nullptr) m_contents[upload.place] = { upload.part, upload.content };
		}
		m_batches.pop_front();
		++m_arrived;
	}
	void TakeEvents() {
		if (std::exchange(m_fullReset, false)) {
			CLodStreamingDomainSnapshot snapshot;
			m_storage.GetCLodStreamingDomainSnapshot(snapshot);
			m_streamer.SetParts(snapshot.streamedParts, snapshot.parts);
		}
		std::vector<CLodStreamingDomainEvent> events;
		uint64_t generation = 0;
		m_storage.DrainCLodStreamingDomainEvents(events, generation);
		for (const auto& event : events) {
			switch (event.kind) {
			case CLodStreamingDomainEventKind::PartActivated: m_streamer.AddPart(event.streamed); break;
			case CLodStreamingDomainEventKind::PartDeactivated: m_streamer.RemovePart(event.streamed.part); break;
			case CLodStreamingDomainEventKind::PartNamed: m_streamer.NamePart(event.standInPart); break;
			case CLodStreamingDomainEventKind::PartLoaded: m_streamer.PartLoaded(event.standInPart, event.priority); break;
			case CLodStreamingDomainEventKind::PartFailed: m_streamer.PartFailed(event.standInPart); break;
			case CLodStreamingDomainEventKind::PartWanted: m_streamer.WantBase(event.streamed.part); break;
			case CLodStreamingDomainEventKind::PartForgotten:
				Expect(m_forgotten.insert(event.streamed.part).second, "a number forgotten once until it is gone");
				m_streamer.ForgetPart(event.streamed.part);
				continue;
			default: continue;
			}
			const bool ofStandIn = event.kind == CLodStreamingDomainEventKind::PartNamed || event.kind == CLodStreamingDomainEventKind::PartLoaded || event.kind == CLodStreamingDomainEventKind::PartFailed;
			Expect(!m_forgotten.contains(ofStandIn ? event.standInPart : event.streamed.part), "no event with a number that was forgotten and is not gone");
		}
		m_streamer.RequestEarlyPages();
	}
	void PartGone(uint32_t part) {
		// The one forgotten may be so new that its event is not taken yet, when streaming stops.
		Expect(m_forgotten.erase(part) == 1u, "a number gone after it was forgotten");
		m_goneParts.insert(part);
		Expect(m_words.at(part) == 0u || m_stopping, "no page under a number that is gone");
		if (const auto taken = m_wordTaken.find(part); taken != m_wordTaken.end()) {
			Expect(m_stopping || taken->second <= m_framesFinished, "no number gone before the frames are over that may have found a page under it");
			m_wordTaken.erase(taken);
		}
		for (const Frame& frame : m_frames) {
			for (const Drawn& drawn : frame.drawn) {
				Expect(drawn.part != part && (drawn.references == nullptr || !std::ranges::contains(*drawn.references, part, &CLodPartReference::part)), "no number gone that a frame can name");
			}
		}
	}
	void Tick(double seconds = 0.016) {
		m_places.reset();
		while (!m_batches.empty() && Below(3u) != 0u) Arrive();
		for (Frame& frame : m_frames) {
			if (Below(4u) == 0u) Hold(frame);
		}
		m_places.reset();
		m_seconds += seconds;
		m_streamer.BeginTick({ .number = ++m_tick, .uploadBatch = m_sealed + 1u, .arrivedBatch = m_arrived, .framesSubmitted = m_framesSubmitted, .framesFinished = m_framesFinished,
			.requestFrames = 4u, .idleMs = m_idleMs, .seconds = m_seconds });
		TakeEvents();
		std::erase_if(m_late, [&](const auto& request) {
			if (request.first > m_tick) return false;
			if (!m_streamer.IsUnloadable(request.second)) m_streamer.Request(request.second, 1u + Below(1000u));
			return true;
		});
		for (const uint32_t part : m_wanted) m_streamer.Request(CLodPackEntryName(0u, part), 5u);
		m_storage.ServiceCLodParts();
		m_streamer.MoveSlabs();
		m_storage.ProcessCLodDiskStreamingIO();
		m_streamer.TakeReads();
		m_streamer.StartReads(1u + Below(16u));
		m_streamer.LetIdleGo();
		m_storage.ProcessCLodDiskStreamingIO();
		m_streamer.Publish();
		if (!m_batch.empty()) {
			m_batches.push_back(std::exchange(m_batch, {}));
			++m_sealed;
		}
		if (m_tick % 8u == 0u) {
			if (const std::string wrong = m_streamer.FindError(); !wrong.empty()) Expect(false, "the streamer to agree with itself: " + wrong);
		}
	}
	// Until nothing is under way.
	void Quiet() {
		for (uint32_t round = 0; round < 2000u && m_run.error.empty(); ++round) {
			if (round > 100u) std::this_thread::sleep_for(std::chrono::milliseconds(1)); // the pool gets its memory from another thread
			while (g_tasks->RunOne(m_random)) {}
			if (m_frames.empty()) { // one that draws nothing
				++m_framesSubmitted;
				++m_framesFinished;
			}
			// The host asks again in every frame until a template is ready. A base that nobody asks for any more does not wait for room.
			for (Mesh& mesh : m_meshes) {
				if (!mesh.templates.empty()) (void)Ready(mesh);
			}
			Tick();
			const auto figures = m_streamer.GetFigures();
			if (round > 30u && m_late.empty() && m_batches.empty() && m_forgotten.empty() && figures.queued + figures.reading + figures.ready + figures.uploading + figures.retiringPages == 0u &&
				m_run.store.GetCLodPartLoadStats().waiting == 0u) return;
		}
		const auto figures = m_streamer.GetFigures();
		Expect(false, std::format("streaming to come to rest, got {} queued, {} being read, {} ready, {} uploading, {} retiring, {} forgotten, {} parts waiting, {} batches, {} late requests",
			figures.queued, figures.reading, figures.ready, figures.uploading, figures.retiringPages, m_forgotten.size(), m_run.store.GetCLodPartLoadStats().waiting, m_batches.size(), m_late.size()));
	}
	// Whatever is drawn is there in the end, and the parts it opens once they were asked for.
	void Settle() {
		while (!m_frames.empty()) EndFrame();
		const uint64_t idleMs = std::exchange(m_idleMs, 1000000u); // no one reports what is used
		SettleRounds();
		m_wanted.clear();
		m_idleMs = idleMs;
	}
	void SettleRounds() {
		for (uint32_t round = 0; round < 3u; ++round) {
			Quiet();
			Submit();
			if (m_frames.empty() || !m_run.error.empty()) return;
			for (const Mesh& mesh : m_meshes) {
				if (round == 2u && !mesh.templates.empty()) Expect(mesh.ready, std::format("'{}' ready after some time; {}", NameOf(mesh), DescribeBases(mesh)));
			}
			for (const Drawn& drawn : m_frames.front().drawn) {
				if (round == 2u) Expect(Usable(drawn.part), std::format("the base of '{}' in while it is drawn", drawn.name));
				if (drawn.references == nullptr) continue;
				for (size_t i = 0; i < drawn.references->size(); ++i) {
					const uint32_t part = drawn.references->at(i).part;
					const bool spoiled = m_faulty && PartOfReference(drawn.root, i) == std::format("/part{}", kSpoiledPart);
					if (round < 2u) m_wanted.insert(part);
					else if (spoiled) Expect(m_words.at(part) == CLOD_DIRECTORY_UNLOADABLE, "a part that cannot be loaded known as such");
					else Expect(Usable(part), std::format("reference {} of '{}' in after it was asked for; {}, its word {:#x}", i, drawn.name, m_streamer.Describe(CLodPackEntryName(0u, part)), m_words.at(part)));
				}
			}
			EndFrame();
		}
	}
	// What a template may wait for: the root's own base, and those of the parts it opens.
	std::string DescribeBases(const Mesh& mesh) {
		CLodStreamingDomainSnapshot snapshot;
		m_run.store.GetCLodStreamingDomainSnapshot(snapshot);
		std::string out = std::format("its own: {}, word {:#x}", m_streamer.Describe(CLodPackEntryName(0u, mesh.part)), m_words[mesh.part]);
		const auto streamed = std::ranges::find(snapshot.streamedParts, mesh.part, &CLodStreamedPart::part);
		if (streamed == snapshot.streamedParts.end() || streamed->references == nullptr) return out;
		for (const CLodPartReference& reference : *streamed->references) {
			out += std::format("; part {}: {}, word {:#x}", reference.part, m_streamer.Describe(CLodPackEntryName(0u, reference.part)), m_words[reference.part]);
		}
		return out;
	}
	bool Usable(uint32_t part) const { return m_words.at(part) != 0u && m_words.at(part) != CLOD_DIRECTORY_UNLOADABLE; }
	// All of it went.
	void Nothing() {
		const auto counts = m_run.store.GetCounts();
		Expect(counts.registered == 0u && counts.named == 0u, std::format("no mesh and no name left, got {} and {}", counts.registered, counts.named));
		Expect(counts.numbersInUse == 0u, std::format("every number free, got {} of {} in use", counts.numbersInUse, counts.numbers));
		const auto stats = m_run.store.GetCLodPartLoadStats();
		Expect(stats.named + stats.loaded + stats.failed + stats.waiting == 0u && stats.tableBytes == 0u, "no part counted");
		Expect(m_streamer.HasNothing(), "nothing left in the streamer");
		const clod::PagePool& pool = *m_storage.GetCLodPagePool();
		Expect(pool.GetGeneralPageBytes() + pool.GetPinnedPageBytes() == 0u, "no page of the pool taken");
		Expect(std::ranges::all_of(m_words, [](uint32_t word) { return word == 0u; }), "no root page's word left");
		Expect(m_run.store.GetActiveMeshletCount() == 0u && m_run.store.GetCLodMaxTraversalDepth() == 0u, "nothing to traverse");
		std::lock_guard lock(g_clodMeshSources.mutex);
		Expect(g_clodMeshSources.meshes.empty(), "no source of a mesh remembered");
	}
	const std::map<uint32_t, std::pair<const void*, uint64_t>>& Places() {
		if (!m_places) {
			m_places.emplace();
			const clod::PagePool& pool = *m_storage.GetCLodPagePool();
			for (uint32_t page = 0; page < pool.GetTotalPageCount(); ++page) {
				const uint32_t address = pool.GetPageAddress(page);
				if (address != 0u) (*m_places)[address] = { pool.GetPageBuffer(page).get(), pool.GetPageByteOffset(page) };
			}
		}
		return *m_places;
	}

	std::mt19937_64 m_random;
	const std::map<uint32_t, std::vector<std::string>>& m_reference;
	const bool m_faulty;
	StoreRun m_run;
	StoreStorage m_storage;
	clod::CLodPageStreamer m_streamer;
	uint64_t m_idleMs;
	std::vector<Mesh> m_meshes;
	std::deque<Frame> m_frames;
	uint32_t m_registrations = 0;
	std::vector<std::pair<uint64_t, uint32_t>> m_late; // requests, and the tick they arrive in
	std::map<uint32_t, std::vector<std::string>> m_partNames;
	std::set<uint32_t> m_forgotten, m_goneParts;
	std::set<uint32_t> m_wanted; // parts that every frame asks for

	std::shared_ptr<org::Resource> m_rootTable;
	std::vector<uint32_t> m_words; // the GPU's CLod::RootPages
	std::map<std::pair<const void*, uint64_t>, Content> m_contents;
	std::optional<std::map<uint32_t, std::pair<const void*, uint64_t>>> m_places; // by address, in this tick
	std::vector<Upload> m_batch;
	std::deque<std::vector<Upload>> m_batches;
	std::map<uint32_t, uint64_t> m_wordTaken; // by number: the last frame begun when its root page's word was cleared
	Pace m_pace = Pace::Even;
	bool m_recording = false; // the last of m_frames
	uint64_t m_framesSubmitted = 0, m_framesFinished = 0;
	uint64_t m_sealed = 0, m_arrived = 0, m_tick = 0;
	double m_seconds = 1.0;
	bool m_fullReset = true, m_stopping = false;
};

int RunLife(uint64_t first, uint32_t count, bool faulty) {
	std::map<uint32_t, std::vector<std::string>> reference;
	if (std::string error; !faulty) {
		reference = Reference(error);
		if (!error.empty()) {
			std::printf("CONTROL FAILED: expected %s\n", error.c_str());
			return kBroken;
		}
	}
	int failures = 0;
	if (!faulty) {
		LifeRun run(first, reference, false);
		if (const std::string error = run.PlayPortalKeepsBase(); !error.empty()) {
			++failures;
			std::printf("BUG clod-life: expected %s [portal keeps base]\n", error.c_str());
		}
	}
	uint64_t returns = 0, reused = 0, resets = 0, checks = 0, released = 0, waited = 0, held = 0;
	const auto begin = std::chrono::steady_clock::now();
	uint32_t cases = 0;
	for (uint64_t seed = first; seed < first + count && failures < 3; ++seed, ++cases) {
		if (std::chrono::steady_clock::now() - begin > std::chrono::seconds(40)) break;
		org::DeletionManager::GetInstance().DrainAll(); // what the case before left: no queue runs
		if (!g_tasks->Empty()) {
			std::printf("BUG clod-life: expected no task of a store that has gone [before seed %llu]\n", static_cast<unsigned long long>(seed));
			return kBug;
		}
		LifeRun run(seed, reference, faulty);
		const std::string error = run.Play(200u + static_cast<uint32_t>(seed * 7919u % 2500u), seed % 4u != 0u);
		returns += run.returns, reused += run.reused, resets += run.resets, checks += run.checks, released += run.released, waited += run.waited, held += run.held;
		if (error.empty()) continue;
		++failures;
		std::printf("BUG clod-life: expected %s [seed %llu]\n", error.c_str(), static_cast<unsigned long long>(seed));
	}
	std::printf("life: %u cases, %d failures; %llu templates released, %llu meshes came back, %llu under a number that was another's, %llu resets, %llu looks, %llu pages held by frames, %llu times not ready\n", cases, failures,
		static_cast<unsigned long long>(released), static_cast<unsigned long long>(returns), static_cast<unsigned long long>(reused), static_cast<unsigned long long>(resets),
		static_cast<unsigned long long>(checks), static_cast<unsigned long long>(held), static_cast<unsigned long long>(waited));
	if (failures == 0 && cases >= 20u && (returns == 0u || reused == 0u || resets == 0u)) {
		std::puts("CONTROL FAILED: expected returns, numbers used again, and resets");
		return kBroken;
	}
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
	const auto shut = std::ranges::count_if(lines, [](const std::string& line) { return line.ends_with("waits"); });
	const auto open = std::ranges::count_if(lines, [](const std::string& line) { return !line.ends_with("waits"); });
	std::printf("%u loaded, %u failed, %lld references wait, %lld lead to a part\n", stats.loaded, stats.failed, static_cast<long long>(shut), static_cast<long long>(open));
	if (stats.failed != 1u || stats.loaded != kParts - 1u || shut == 0 || open == 0 || run.active.size() != kParts) {
		std::printf("BUG parts-by-name: expected one part refused, the references to it left waiting, and the %u others active with the root, got %zu active\n", kParts - 1u, run.active.size());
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
	const bool life = mode == "life" || mode == "lifemissing";
	if (mode != "order" && mode != "missing" && mode != "content" && mode != "damaged" && !life) {
		std::puts("usage: clod_parts_by_name order|missing|content|damaged|life|lifemissing [seed] [count]");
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
	if (life) return RunLife(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1u, argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 60u, mode == "lifemissing");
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
		} else if (!builds && (!prepare("build") || (mode != "order" && mode != "life" && !prepare("spoil")))) {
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
