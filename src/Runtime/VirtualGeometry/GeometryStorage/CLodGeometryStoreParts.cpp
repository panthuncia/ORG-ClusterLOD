// The geometry store's parts by name: the numbers that stand for them, and the loads in the background
// (CLodGeometryStore.h, "Parts by name").

#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <format>
#include <map>
#include <ranges>
#include <thread>
#include <unordered_set>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGModuleServices/Buffers/BufferView.h>
#include <ORGModuleServices/Buffers/DynamicBuffer.h>

#include "VirtualGeometry/GeometryStorage/CLodGeometryStoreInternals.h"

namespace org::clod {

namespace {

constexpr uint32_t kMaxPartReads = 64u;
// One service pass registers for this long at most, and holds the authoring mutex for less at a time.
constexpr std::chrono::microseconds kPartWorkPerPass{ 4000 };
constexpr std::chrono::microseconds kPartWorkPerLock{ 1000 };
// The identity of a mesh that no host object stands for (CLodMeshRegistration::meshIdentity).
constexpr uint64_t kStoreMeshIdentity = uint64_t{ 1u } << 63u;

std::string EntryKey(const std::string& sourceIdentifier, const std::string& primPath, const std::string& subsetName, uint64_t buildConfigHash, uint64_t content) {
	std::string key;
	key.reserve(sourceIdentifier.size() + primPath.size() + subsetName.size() + 2u + 2u * sizeof(uint64_t));
	key.append(sourceIdentifier).push_back('\0');
	key.append(primPath).push_back('\0');
	key.append(subsetName);
	key.append(reinterpret_cast<const char*>(&buildConfigHash), sizeof(buildConfigHash));
	key.append(reinterpret_cast<const char*>(&content), sizeof(content));
	return key;
}

ClusterLODCacheSource SourceOf(const ClusterLODExternalPart& name) {
	ClusterLODCacheSource source;
	source.sourceIdentifier = name.sourceIdentifier;
	source.primPath = name.primPath;
	source.subsetName = name.subsetName;
	source.buildConfigHash = name.buildConfigHash;
	return source;
}

// The pages that the portals into meshes embedded in this one need to open. enters: the first node that a portal enters and the CLOD_BRANCH_* of
// its group, with the smallest error at which one enters.
std::vector<CLodStreamedPart::EarlyPage> EarlyPagesOf(const CLodPartView& view, const CLodPartPages& pages, std::span<const ClusterLODGroup> groups,
	const ClusterLODRuntimeSummary& summary, const std::map<std::pair<uint32_t, uint32_t>, float>& enters) {
	std::map<uint32_t, uint32_t> branchesOf; // by entry
	const auto nodes = view.Nodes();
	const bool forked = !summary.voxelParents.Empty();
	for (const auto& [enter, entryError] : enters) {
		const auto [topNode, enteredBranches] = enter;
		std::vector<uint32_t> behind;
		std::vector<uint32_t> stack{ topNode };
		while (!stack.empty()) {
			const uint32_t nodeIndex = stack.back();
			stack.pop_back();
			if (nodeIndex >= nodes.size()) continue;
			const ClusterLODNode node = nodes[nodeIndex];
			if (node.range.kind == CLOD_NODE_INTERNAL) {
				for (uint32_t child = 0u; child <= node.range.countMinusOne; ++child) stack.push_back(node.range.indexOrOffset + child);
			} else if (node.range.ownerGroupId < groups.size()) {
				behind.push_back(node.range.ownerGroupId);
			}
		}
		std::ranges::sort(behind);
		behind.erase(std::ranges::unique(behind).begin(), behind.end());

		for (const uint32_t branch : { CLOD_BRANCH_TRIANGLE, CLOD_BRANCH_VOXEL }) {
			const bool voxel = branch == CLOD_BRANCH_VOXEL;
			if (voxel && !forked) continue;
			const uint32_t branches = enteredBranches & (forked ? branch : CLOD_BRANCH_ALL);
			if (branches == 0u) continue;
			const ClusterLODGroupRelation& parents = voxel ? summary.voxelParents : summary.parents;
			std::vector<uint32_t> needed;
			for (const uint32_t local : behind) {
				if ((ClusterLODGroupBranches(groups[local].flags) & branch) == 0u) continue;
				if ((groups[local].flags & CLOD_GROUP_FLAG_HAS_PORTALS) != 0u) continue; // its portals are in enters
				const uint32_t first = ClusterLODFirstUsedWith(groups, local);
				float error = groups[first].bounds.error;
				if (voxel && groups[first].branchGroupId >= 0 && static_cast<size_t>(groups[first].branchGroupId) < groups.size()) {
					error = groups[static_cast<size_t>(groups[first].branchGroupId)].bounds.error;
				}
				if (error > entryError || parents.Of(first).empty()) needed.push_back(local);
			}
			// Of those, the ones that no other implies: a page waits for the pages that its groups refine from. A group whose two branches
			// have different parents implies neither, because only the parents of the active branches are kept.
			std::unordered_set<uint32_t> implied;
			for (const uint32_t local : needed) {
				if (!forked || std::ranges::equal(summary.parents.Of(local), summary.voxelParents.Of(local))) implied.insert_range(parents.Of(local));
			}
			for (const uint32_t local : needed) {
				const uint32_t entry = local < pages.entryOfGroup.size() ? pages.entryOfGroup[local] : CLodPartPages::kNoEntry;
				if (entry != CLodPartPages::kNoEntry && !implied.contains(local)) branchesOf[entry] |= branches;
			}
		}
	}
	std::vector<CLodStreamedPart::EarlyPage> out;
	for (const auto& [entry, branches] : branchesOf) out.push_back({ entry, branches });
	return out;
}

}

std::string CLodEntryKey(const ClusterLODCacheSource& source) {
	if (source.contentHash == 0u) return {};
	return EntryKey(source.sourceIdentifier, source.primPath, source.subsetName, source.buildConfigHash, source.contentHash);
}

void ForgetPartSource(const CLodMeshMetadata& row) {
	const uint64_t identity = uint64_t{ row.meshIdentityHi } << 32u | row.meshIdentityLo;
	if ((identity & kStoreMeshIdentity) != 0u) ForgetCLodMeshSource(identity);
}

struct CLodGeometryStore::ReadPart {
	std::shared_ptr<PortalPart> part;
	std::shared_ptr<CLodMeshAsset> asset;
	std::string error; // why there is no asset
};

std::shared_ptr<CLodGeometryStore::PortalPart> CLodGeometryStore::FindOrNamePart(const ClusterLODExternalPart& name) {
	const std::string key = EntryKey(name.sourceIdentifier, name.primPath, name.subsetName, name.buildConfigHash, name.content);
	if (const auto known = m_portalParts.find(key); known != m_portalParts.end()) return known->second;
	const auto part = std::make_shared<PortalPart>();
	part->key = key;
	part->name = name;
	if (const auto registered = m_statesByEntry.find(key); name.content != 0u && registered != m_statesByEntry.end()) {
		part->mesh = part->state = registered->second;
		++part->mesh->namedParts;
		m_portalParts.emplace(key, part);
		return part;
	}
	const std::optional<uint32_t> number = TakePartNumber();
	if (!number) return nullptr;
	WritePartRow(*number, {});
	part->standInPart = *number;
	m_portalParts.emplace(key, part);
	{
		std::lock_guard lock(m_partLoadsMutex);
		m_partsByStandIn.emplace(part->standInPart, part);
	}
	CLodStreamingDomainEvent event;
	event.kind = CLodStreamingDomainEventKind::PartNamed;
	event.standInPart = part->standInPart;
	PublishCLodStreamingDomainEvent(std::move(event));
	return part;
}

void CLodGeometryStore::DropNamedPart(const std::shared_ptr<PortalPart>& part) {
	m_portalParts.erase(part->key);
	{
		std::lock_guard lock(m_partLoadsMutex);
		if (part->standInPart != UINT32_MAX) m_partsByStandIn.erase(part->standInPart);
		if (part->stage == PortalPart::Stage::Requested || part->stage == PortalPart::Stage::Reading) --m_partsWaiting;
		part->stage = PortalPart::Stage::Done;
	}
	if (part->failed) --m_failedParts;
	if (part->loaded) --m_loadedParts;
	m_loadedPartTableBytes -= part->tableBytes;
	if (part->mesh == nullptr) {
		ReleasePartNumber(part->standInPart, nullptr);
		return;
	}
	--part->mesh->namedParts;
	UnregisterUnused(part->mesh);
}

void CLodGeometryStore::UnlinkPortalParts(const std::shared_ptr<CLodSharedStreamingState>& root) {
	root->withoutStandIn.clear();
	for (const auto& part : std::exchange(root->namedByPortals, {})) {
		std::erase_if(part->waitingRoots, [&](const auto& waiting) { return waiting.lock() == root; });
		if (--part->roots == 0u) DropNamedPart(part);
	}
	for (const auto& mesh : std::exchange(root->portalParts, {})) {
		--mesh->openingRoots;
		UnregisterUnused(mesh);
	}
}

bool CLodGeometryStore::LinkPortalParts(const CLodMeshRegistration& registration, const std::shared_ptr<CLodSharedStreamingState>& root) {
	CLodSharedStreamingState& state = *root;
	const CLodPartView view = registration.asset->Part();
	const auto groupPortals = view.GroupPortals();
	const auto& portals = registration.asset->AssemblyInstances();
	const auto isPartPortal = [](const ClusterLODAssemblyInstance& portal) { return (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u; };
	if (groupPortals.empty() && registration.portalParts.empty() && std::ranges::none_of(portals, isPartPortal)) {
		return true;
	}
	ZoneScopedN("CLodGeometryStore::LinkPortalParts");
	std::vector<std::shared_ptr<PortalPart>> parts; // by place in the root's list; null for one that no portal opens

	const auto refuse = [&](uint32_t part, std::string_view reason) {
		spdlog::error("CLodGeometryStore::RegisterMesh: the portals of root globalID={} open part {}, {}", registration.meshIdentity, part, reason);
		return false;
	};
	if (!registration.portalParts.empty()) {
		for (uint32_t i = 0; i < registration.portalParts.size(); ++i) {
			std::shared_ptr<PortalPart> part;
			if (const CLodMeshAsset* asset = registration.portalParts[i]) {
				const auto registered = FindSharedState(asset);
				if (registered == nullptr) return refuse(i, "which is not registered");
				// A portal replaces the traversal's assembly transform instead of composing with it, so a part's own portals would draw in the
				// wrong place: merging embeds merged meshes instead (ClusterLODMergeHierarchy.h).
				if (registered->opensParts) return refuse(i, "which has portals of its own");
				part = std::make_shared<PortalPart>();
				part->state = registered;
			}
			parts.push_back(std::move(part));
		}
	} else {
		const auto& names = registration.asset->ExternalParts();
		parts.resize(names.size());
		for (const ClusterLODAssemblyInstance& portal : portals) {
			if (!isPartPortal(portal) || portal.stackDepth >= names.size() || parts[portal.stackDepth] != nullptr) continue;
			const auto& name = names[portal.stackDepth];
			if ((name.flags & CLOD_EXTERNAL_PART_FLAG_NESTED) != 0u) return refuse(portal.stackDepth, "which has portals of its own");
			auto part = FindOrNamePart(name);
			if (part == nullptr) return refuse(portal.stackDepth, "but no part number is left for it");
			// Two variants of an asset are two parts of the root, and one entry.
			if (!std::ranges::contains(state.namedByPortals, part)) {
				++part->roots;
				state.namedByPortals.push_back(part);
			}
			parts[portal.stackDepth] = std::move(part);
		}
	}
	for (const ClusterLODAssemblyInstance& portal : portals) {
		if (isPartPortal(portal) && (portal.stackDepth >= parts.size() || parts[portal.stackDepth] == nullptr)) {
			return refuse(portal.stackDepth, "which it does not name");
		}
	}
	for (const auto& part : parts) {
		if (part == nullptr) continue;
		if (part->state != nullptr && !std::ranges::contains(state.portalParts, part->state)) {
			++part->state->openingRoots;
			state.portalParts.push_back(part->state);
		}
	}
	for (const auto& part : state.namedByPortals) {
		if (part->state == nullptr && !part->failed) part->waitingRoots.push_back(root);
	}

	if (!registration.asset->ExternalParts().empty()) {
		// As many as the root page has room for.
		auto references = std::make_shared<std::vector<CLodPartReference>>(registration.asset->ExternalParts().size());
		for (size_t i = 0; i < std::min(references->size(), parts.size()); ++i) {
			const auto& part = parts[i];
			if (part == nullptr) continue;
			(*references)[i] = part->state != nullptr
				? CLodPartReference{ part->state->clodMeshMetadataIndex, part->state->metadata.rootPageSlot }
				: CLodPartReference{ part->standInPart, RootPageSlot(part->standInPart) };
		}
		state.references = std::move(references);
	}

	const ClusterLODRuntimeSummary& summary = registration.asset->RuntimeSummary();
	const auto entryErrors = view.PortalEntryErrors();
	std::map<std::pair<uint32_t, uint32_t>, float> enters;
	for (const auto& [group, portalIndex] : groupPortals) {
		const ClusterLODAssemblyInstance& portal = portals[portalIndex];
		if (isPartPortal(portal)) {
			// Nothing stands in for a portal of a coarsest group, or of one marked so. Its part is loaded before a view needs it.
			const auto& part = parts[portal.stackDepth];
			const bool standIn = (state.groups[group].flags & CLOD_GROUP_FLAG_NO_STAND_IN) == 0u && !summary.parents.Of(group).empty();
			if (!standIn && part->state == nullptr && !part->failed) RequestCLodPart(part->standInPart, UINT32_MAX);
			if (!standIn && !std::ranges::contains(state.withoutStandIn, part)) state.withoutStandIn.push_back(part);
			continue;
		}
		const float entryError = portalIndex < entryErrors.size() ? entryErrors[portalIndex] : FLT_MAX;
		const auto [smallest, added] = enters.try_emplace({ portal.targetNode, ClusterLODGroupBranches(state.groups[group].flags) }, entryError);
		if (!added) smallest->second = std::min(smallest->second, entryError);
	}
	if (!enters.empty() && state.partPages != nullptr) state.earlyPages = EarlyPagesOf(view, *state.partPages, state.groups, summary, enters);
	return true;
}

void CLodGeometryStore::PartRegistered(PortalPart& part) {
	const auto& state = part.state;
	const bool wasActive = state->IsActive();
	for (const auto& waiting : part.waitingRoots) {
		const auto root = waiting.lock();
		if (root == nullptr) continue;
		root->portalParts.push_back(state);
		++state->openingRoots;
		state->portalUses += root->templates;
	}
	PublishUses(state, wasActive, state->keepsBase);
}

bool CLodGeometryStore::AdoptLoadedPart(const CLodMeshRegistration& registration) {
	const std::string key = CLodEntryKey(registration.asset->CacheSource());
	if (key.empty() || !registration.portalParts.empty()) return false;
	const auto found = m_statesByEntry.find(key);
	// A second mesh of the entry has materials of its own to be found by, so it gets a registration of its own, as without the part.
	if (found == m_statesByEntry.end() || found->second->hasHostMesh) return false;
	CLodSharedStreamingState& state = *found->second;
	const auto samePage = [](const ClusterLODGroupDiskLocator& a, const ClusterLODGroupDiskLocator& b) {
		return a.blobOffset == b.blobOffset && a.blobSizeBytes == b.blobSizeBytes;
	};
	if (state.skinned != registration.skinned || state.vertexFlags != registration.vertexFlags || state.vertexByteSize != registration.vertexByteSize ||
		!std::ranges::equal(state.pageDiskLocators, registration.asset->PageDiskLocators(), samePage)) {
		return false;
	}
	CLodMeshMetadata& row = state.metadata;
	ForgetPartSource(row);
	row.meshIdentityLo = static_cast<uint32_t>(registration.meshIdentity);
	row.meshIdentityHi = static_cast<uint32_t>(registration.meshIdentity >> 32u);
	row.numVertices = registration.numVertices;
	WritePartRow(state.clodMeshMetadataIndex, row);
	state.hasHostMesh = true;
	m_registeredMeshes[registration.asset->Id()] = found->second;
	registration.asset->ReleaseChunkUploadData();
	registration.asset->ReleaseHierarchyCpuData();
	registration.asset->ReleaseGroupChunkMetadataCpuData();
	return true;
}

void CLodGeometryStore::FinishPart(PortalPart& part, CLodStreamingDomainEvent event) {
	part.waitingRoots.clear();
	event.standInPart = part.standInPart;
	{
		std::lock_guard lock(m_partLoadsMutex);
		event.priority = part.priority;
		part.stage = PortalPart::Stage::Done;
		if (m_partsWaiting != 0u) --m_partsWaiting;
	}
	PublishCLodStreamingDomainEvent(std::move(event));
}

void CLodGeometryStore::FinishLoadedPart(PortalPart& part) {
	CLodStreamingDomainEvent event;
	event.kind = CLodStreamingDomainEventKind::PartLoaded;
	FinishPart(part, std::move(event));
}

void CLodGeometryStore::FailPart(PortalPart& part, std::string_view reason) {
	const bool hole = std::ranges::any_of(part.waitingRoots, [&](const auto& waiting) {
		const auto root = waiting.lock();
		return root != nullptr && std::ranges::any_of(root->withoutStandIn, [&](const auto& open) { return open.get() == &part; });
	});
	spdlog::log(hole ? spdlog::level::err : spdlog::level::warn, "CLod part '{}' {} '{}' is not used: {}. {}", part.name.sourceIdentifier, part.name.primPath,
		part.name.subsetName, reason, hole ? "Nothing stands in for it: its placements do not draw until the mesh that names it is built again"
										   : "The geometry above its portals stands in for it");
	part.failed = true;
	++m_failedParts;
	CLodStreamingDomainEvent event;
	event.kind = CLodStreamingDomainEventKind::PartFailed;
	FinishPart(part, std::move(event));
}

void CLodGeometryStore::RequestCLodPart(uint32_t standInPart, uint32_t priority) {
	std::lock_guard lock(m_partLoadsMutex);
	const auto found = m_partsByStandIn.find(standInPart);
	if (found == m_partsByStandIn.end() || found->second->stage == PortalPart::Stage::Done) return;
	PortalPart& part = *found->second;
	const bool rose = std::max(priority, 1u) > part.priority;
	if (rose) part.priority = std::max(priority, 1u);
	if (part.stage == PortalPart::Stage::Named) {
		part.stage = PortalPart::Stage::Requested;
		++m_partsWaiting;
	} else if (!rose) {
		return;
	}
	if (part.stage == PortalPart::Stage::Requested) m_partRequests.emplace(part.priority, standInPart);
}

void CLodGeometryStore::ServiceCLodParts() {
	std::vector<std::shared_ptr<PortalPart>> reads;
	std::shared_ptr<ICLodTaskScope> scope;
	bool registerParts = false;
	{
		std::lock_guard lock(m_partLoadsMutex);
		if (m_partLoadsStopped || (m_partRequests.empty() && m_readParts.empty())) return;
		if (m_partScope == nullptr) m_partScope = CLodTaskRunner().CreateScope("CLodParts");
		if (m_partScope == nullptr) return;
		scope = m_partScope;
		// What was read and not registered counts, so that reads never run ahead of the registrations.
		while (!m_partRequests.empty() && m_partReadsInFlight + m_readParts.size() < kMaxPartReads) {
			const auto found = m_partsByStandIn.find(m_partRequests.top().second);
			m_partRequests.pop();
			// No root names it any more, or it was asked for again with a higher priority.
			if (found == m_partsByStandIn.end() || found->second->stage != PortalPart::Stage::Requested) continue;
			const auto& part = found->second;
			part->stage = PortalPart::Stage::Reading;
			++m_partReadsInFlight;
			reads.push_back(part);
		}
		registerParts = !m_partsRegistering && !m_readParts.empty();
		if (registerParts) m_partsRegistering = true;
	}
	for (auto& part : reads) StartPartRead(scope, std::move(part));
	if (registerParts && !CLodTaskRunner().Submit(scope, CLodTaskLane::Streaming, CLodTaskKind::GeometryStreaming, "CLodGeometryStore::RegisterReadParts",
							 [this](const CLodTaskContext& context) { RegisterReadParts(context); })) {
		std::lock_guard lock(m_partLoadsMutex);
		m_partsRegistering = false;
	}
}

void CLodGeometryStore::StartPartRead(const std::shared_ptr<ICLodTaskScope>& scope, std::shared_ptr<PortalPart> part) {
	auto read = std::make_shared<ReadPart>();
	read->part = std::move(part);
	const auto load = [this, read](const CLodTaskContext&) {
		ZoneScopedN("CLodGeometryStore::ReadPart");
		const ClusterLODExternalPart& name = read->part->name;
		try {
			auto data = CLodCache::TryLoadReferenced(SourceOf(name));
			if (!data) {
				read->error = "its cache entry is missing, damaged or of another build";
			} else if (name.content != 0u && data->cacheSource.contentHash != name.content) {
				read->error = std::format("its cache entry has other content ({:016x}) than its portals were built against ({:016x})", data->cacheSource.contentHash, name.content);
			} else if (data->nodes.size() != name.nodeCount) {
				read->error = std::format("it has {} nodes, and its portals were built against {}", data->nodes.size(), name.nodeCount);
			} else if (!data->externalParts.empty()) {
				read->error = "it has portals of its own";
			} else {
				read->asset = std::make_shared<CLodMeshAsset>(std::move(data));
				PrepareContainers({ &read->asset, 1u });
			}
		} catch (const std::exception& e) {
			read->asset.reset();
			read->error = e.what();
		}
	};
	const auto queue = [this, read](const CLodTaskContext&) {
		std::function<void()> wake;
		{
			std::lock_guard lock(m_partLoadsMutex);
			--m_partReadsInFlight;
			m_readParts.push_back(read);
			wake = m_partWake;
		}
		if (wake) wake();
	};
	if (!CLodTaskRunner().SubmitBlockingIo(scope, CLodTaskKind::GeometryStreaming, "CLodGeometryStore::ReadPart", load, CLodTaskLane::Streaming, queue)) {
		std::lock_guard lock(m_partLoadsMutex);
		--m_partReadsInFlight;
		if (read->part->stage == PortalPart::Stage::Done) return; // no root names it any more
		read->part->stage = PortalPart::Stage::Requested;
		m_partRequests.emplace(read->part->priority, read->part->standInPart);
	}
}

bool CLodGeometryStore::RegisterReadPart(ReadPart& read, std::vector<CLodAttachedPart>& outAttached) {
	PortalPart& part = *read.part;
	if (part.roots == 0u) return true;
	if (part.mesh != nullptr) {
		part.state = part.mesh; // by the host, since the part was named
	} else if (read.asset == nullptr) {
		FailPart(part, read.error);
		return true;
	} else {
		// The entry can be registered already, when the root did not say what content it was built against: then it is again, for the root.
		CLodMeshAsset& asset = *read.asset;
		CLodMeshRegistration registration;
		registration.asset = read.asset;
		registration.meshIdentity = kStoreMeshIdentity | asset.Id();
		registration.vertexFlags = asset.VertexFlags();
		registration.vertexByteSize = asset.VertexByteSize();
		registration.skinned = (registration.vertexFlags & kVertexSkinned) != 0u;
		if (CheckMesh(asset, registration.skinned, false, registration.meshIdentity) != CLodMeshCheck::Ok) {
			FailPart(part, "its tables are empty or not consistent");
			return true;
		}
		CLodMeshTableBytes bytes;
		bytes.AddMesh(asset.Groups().size());
		if (!CanAllocate(bytes)) {
			RequestReserve(bytes);
			return false;
		}
		part.state = RegisterMeshAs(registration, &part);
		if (part.state == nullptr) {
			FailPart(part, "the geometry store refused it");
			return true;
		}
		RecordCLodMeshSource(registration.meshIdentity, part.name.sourceIdentifier, "part", 0u, part.name.sourceIdentifier, part.name.primPath, part.name.subsetName);
		part.tableBytes = bytes.Total();
		m_loadedPartTableBytes += part.tableBytes;
	}
	part.loaded = true;
	outAttached.push_back({ part.name, part.state->hasVoxels });
	++m_loadedParts;
	PartRegistered(part);
	FinishLoadedPart(part);
	return true;
}

void CLodGeometryStore::RegisterReadParts(const CLodTaskContext& context) {
	ZoneScopedN("CLodGeometryStore::RegisterReadParts");
	using Clock = std::chrono::steady_clock;
	const auto begin = Clock::now();
	std::vector<CLodAttachedPart> attached;
	bool more = true;     // there may be work left
	bool blocked = false; // until a table has grown
	while (more && !blocked && !context.StopRequested() && Clock::now() - begin < kPartWorkPerPass) {
		{
			std::lock_guard authoring(m_authoringMutex);
			const auto locked = Clock::now();
			do {
				std::shared_ptr<ReadPart> read;
				{
					std::lock_guard lock(m_partLoadsMutex);
					if (!m_readParts.empty()) {
						read = std::move(m_readParts.back());
						m_readParts.pop_back();
					}
				}
				if (read == nullptr) {
					more = false;
					break;
				}
				if (!RegisterReadPart(*read, attached)) {
					blocked = true;
					std::lock_guard lock(m_partLoadsMutex);
					m_readParts.push_back(std::move(read));
				}
			} while (!blocked && Clock::now() - locked < kPartWorkPerLock);
		}
		std::this_thread::yield();
	}
	if (!attached.empty() && m_partsObserver) m_partsObserver(attached);
	std::function<void()> wake;
	{
		std::lock_guard lock(m_partLoadsMutex);
		m_partsRegistering = false;
		if (!blocked && (!m_readParts.empty() || !m_partRequests.empty())) wake = m_partWake;
	}
	if (wake) wake();
}

void CLodGeometryStore::SetPartsObserver(std::function<void(std::span<const CLodAttachedPart>)> observer) {
	m_partsObserver = std::move(observer);
}

void CLodGeometryStore::StopPartLoads() {
	std::shared_ptr<ICLodTaskScope> scope;
	{
		std::lock_guard lock(m_partLoadsMutex);
		m_partLoadsStopped = true;
		scope = std::move(m_partScope);
	}
	if (scope) scope->CancelAndWait();
}

std::optional<bool> CLodGeometryStore::PartHasVoxels(const ClusterLODExternalPart& name) const {
	const auto found = m_portalParts.find(EntryKey(name.sourceIdentifier, name.primPath, name.subsetName, name.buildConfigHash, name.content));
	if (found == m_portalParts.end() || found->second->state == nullptr) return std::nullopt;
	return found->second->state->hasVoxels;
}

CLodPartLoadStats CLodGeometryStore::GetCLodPartLoadStats() const {
	CLodPartLoadStats stats;
	{
		std::lock_guard authoring(m_authoringMutex);
		stats.loaded = m_loadedParts;
		stats.failed = m_failedParts;
		stats.tableBytes = m_loadedPartTableBytes;
	}
	std::lock_guard lock(m_partLoadsMutex);
	stats.named = static_cast<uint32_t>(m_partsByStandIn.size());
	stats.waiting = m_partsWaiting;
	return stats;
}

} // namespace org::clod
