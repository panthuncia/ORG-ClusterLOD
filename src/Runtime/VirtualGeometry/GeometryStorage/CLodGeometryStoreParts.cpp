// The geometry store's parts by name: what a root's portals wait for, the loads in the background, and filling the portals in
// (CLodGeometryStore.h, "Parts by name").

#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <format>
#include <numeric>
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

// Many roots open the same parts, and each arrival of some of its parts rewrites a root's rows. With reads in larger bursts a root gets
// more of its parts at once.
constexpr uint32_t kMaxPartReads = 64u;
// One service pass registers and attaches for this long at most, and holds the authoring mutex for less at a time.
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

// By where a portal leads: another mesh by its place in the root's part list, a part of the root by its node.
constexpr uint64_t kOtherMesh = uint64_t{ 1u } << 32u;

uint64_t PortalTargetKey(const ClusterLODAssemblyInstance& portal) {
	return (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u ? kOtherMesh | portal.stackDepth : uint64_t{ portal.targetNode };
}

}

std::string CLodEntryKey(const ClusterLODCacheSource& source) {
	if (source.contentHash == 0u) return {};
	return EntryKey(source.sourceIdentifier, source.primPath, source.subsetName, source.buildConfigHash, source.contentHash);
}

struct CLodGeometryStore::ReadPart {
	std::shared_ptr<PortalPart> part;
	std::shared_ptr<CLodMeshAsset> asset;
	std::string error; // why there is no asset
};

std::shared_ptr<CLodGeometryStore::PortalPart> CLodGeometryStore::FindOrNamePart(const ClusterLODExternalPart& name) {
	const std::string key = EntryKey(name.sourceIdentifier, name.primPath, name.subsetName, name.buildConfigHash, name.content);
	auto& part = m_portalParts[key];
	if (part == nullptr) {
		part = std::make_shared<PortalPart>();
		part->name = name;
	}
	if (part->state != nullptr || part->standInGroup != UINT32_MAX) return part;
	if (const auto registered = m_statesByEntry.find(key); name.content != 0u && registered != m_statesByEntry.end()) {
		part->state = registered->second;
		return part;
	}
	// The group is of a part of its own, which has nothing: requests name parts, and the loaded part's number is not known yet.
	const CLodMeshMetadata standInRow{};
	auto rowView = m_clodMeshMetadata->AddData(&standInRow, sizeof(standInRow), sizeof(standInRow));
	if (rowView == nullptr) return nullptr;
	CLodGpuGroup standIn{};
	const uint64_t number = rowView->GetOffset() / sizeof(CLodMeshMetadata);
	standIn.partIndex = static_cast<uint32_t>(number);
	constexpr uint32_t kNotIn = 0u;
	auto rootPageView = m_clodRootPages->AddData(&kNotIn, sizeof(kNotIn), sizeof(kNotIn));
	auto view = number < kMaxCLodParts && rootPageView != nullptr ? m_clusterLODGroups->AddData(&standIn, sizeof(standIn), sizeof(standIn)) : nullptr;
	const uint64_t group = view != nullptr ? view->GetOffset() / sizeof(CLodGpuGroup) : CLodMaxGlobalGroups;
	if (group >= CLodMaxGlobalGroups) {
		if (view != nullptr) m_clusterLODGroups->Deallocate(view.get());
		if (rootPageView != nullptr) m_clodRootPages->Deallocate(rootPageView.get());
		m_clodMeshMetadata->Deallocate(rowView.get());
		return nullptr;
	}
	part->standInGroup = static_cast<uint32_t>(group);
	part->standInGroupView = std::move(view);
	part->standInPart = standIn.partIndex;
	part->standInPartView = std::move(rowView);
	part->rootPageSlot = static_cast<uint32_t>(rootPageView->GetOffset() / sizeof(uint32_t)) + 1u;
	part->standInRootPageView = std::move(rootPageView);
	{
		std::lock_guard lock(m_partLoadsMutex);
		m_partsByStandIn.emplace(part->standInPart, part);
	}
	CLodStreamingDomainEvent event;
	event.kind = CLodStreamingDomainEventKind::PartNamed;
	event.groupsBase = part->standInGroup;
	event.groupCount = 1u;
	event.standInPart = part->standInPart;
	PublishCLodStreamingDomainEvent(std::move(event));
	return part;
}

CLodGeometryStore::LinkEntries CLodGeometryStore::MakeLinkEntries(const CLodSharedStreamingState& entered, std::span<const uint32_t> groups) {
	LinkEntries entries;
	entries.forked = !entered.voxelParents.Empty();
	const auto append = [&](std::vector<LinkEntries::Entry>& out, uint32_t branch, const ClusterLODGroupRelation& parents) {
		for (const uint32_t local : groups) {
			if ((ClusterLODGroupBranches(entered.groups[local].flags) & branch) == 0u) continue;
			const uint32_t first = ClusterLODFirstUsedWith(entered.groups, local);
			const ClusterLODGroup& group = entered.groups[first];
			float error = group.bounds.error;
			if (branch == CLOD_BRANCH_VOXEL && group.branchGroupId >= 0 && static_cast<size_t>(group.branchGroupId) < entered.groups.size()) {
				error = entered.groups[static_cast<size_t>(group.branchGroupId)].bounds.error;
			}
			if (parents.Of(first).empty()) error = FLT_MAX;
			out.push_back({ local, error });
		}
		std::ranges::stable_sort(out, std::ranges::greater{}, &LinkEntries::Entry::error);
	};
	append(entries.triangle, CLOD_BRANCH_TRIANGLE, entered.parents);
	if (entries.forked) append(entries.voxel, CLOD_BRANCH_VOXEL, entered.voxelParents);
	return entries;
}

bool CLodGeometryStore::MakePortalLinks(const CLodMeshRegistration& registration, CLodSharedStreamingState& state) {
	const CLodPartView view = registration.asset->Part();
	const auto groupPortals = view.GroupPortals();
	const auto& portals = registration.asset->AssemblyInstances();
	const auto isPartPortal = [](const ClusterLODAssemblyInstance& portal) { return (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u; };
	if (groupPortals.empty() && registration.portalParts.empty() && std::ranges::none_of(portals, isPartPortal)) {
		return true;
	}
	ZoneScopedN("CLodGeometryStore::MakePortalLinks");
	auto links = std::make_unique<PortalLinks>();

	const auto refuse = [&](uint32_t part, std::string_view reason) {
		spdlog::error("CLodGeometryStore::RegisterMesh: the portals of root globalID={} open part {}, {}", registration.meshIdentity, part, reason);
		return false;
	};
	if (!registration.portalParts.empty()) {
		for (uint32_t i = 0; i < registration.portalParts.size(); ++i) {
			std::shared_ptr<PortalPart> part;
			if (const CLodMeshAsset* asset = registration.portalParts[i]) {
				const RegisteredMesh* registered = FindRegisteredMesh(asset);
				if (registered == nullptr || registered->streaming == nullptr) return refuse(i, "which is not registered");
				// A portal replaces the traversal's assembly transform instead of composing with it, so a part's own portals would draw in the
				// wrong place: merging embeds merged meshes instead (ClusterLODMergeHierarchy.h).
				if (registered->hasPortalParts) return refuse(i, "which has portals of its own");
				part = std::make_shared<PortalPart>();
				part->state = registered->streaming;
			}
			links->parts.push_back(std::move(part));
		}
	} else {
		const auto& names = registration.asset->ExternalParts();
		links->parts.resize(names.size());
		for (const ClusterLODAssemblyInstance& portal : portals) {
			if (!isPartPortal(portal) || portal.stackDepth >= names.size() || links->parts[portal.stackDepth] != nullptr) continue;
			const auto& name = names[portal.stackDepth];
			if ((name.flags & CLOD_EXTERNAL_PART_FLAG_NESTED) != 0u) return refuse(portal.stackDepth, "which has portals of its own");
			auto part = FindOrNamePart(name);
			if (part == nullptr) return refuse(portal.stackDepth, "but no group is left to stand for it");
			if (part->state == nullptr) ++links->missing;
			links->parts[portal.stackDepth] = std::move(part);
		}
	}
	for (const ClusterLODAssemblyInstance& portal : portals) {
		if (isPartPortal(portal) && (portal.stackDepth >= links->parts.size() || links->parts[portal.stackDepth] == nullptr)) {
			return refuse(portal.stackDepth, "which it does not name");
		}
	}

	if (!registration.asset->ExternalParts().empty()) {
		// As many as the root page has room for.
		auto references = std::make_shared<std::vector<CLodPartReference>>(registration.asset->ExternalParts().size());
		for (size_t i = 0; i < std::min(references->size(), links->parts.size()); ++i) {
			const auto& part = links->parts[i];
			if (part == nullptr) continue;
			(*references)[i] = part->state != nullptr
				? CLodPartReference{ part->state->clodMeshMetadataIndex, part->state->metadata.rootPageSlot }
				: CLodPartReference{ part->standInPart, part->rootPageSlot };
		}
		state.references = std::move(references);
	}

	const auto entryErrors = view.PortalEntryErrors();
	const auto nodes = view.Nodes();
	for (const auto& [group, portalIndex] : groupPortals) {
		const ClusterLODAssemblyInstance& portal = portals[portalIndex];
		const uint64_t key = PortalTargetKey(portal);
		const float entryError = portalIndex < entryErrors.size() ? entryErrors[portalIndex] : FLT_MAX;
		const auto [smallest, added] = links->entered[group].try_emplace(key, entryError);
		if (!added) smallest->second = std::min(smallest->second, entryError);
		if (isPartPortal(portal)) {
			// Nothing stands in for a portal of a coarsest group, or of one marked so. Its part is loaded before a view needs it.
			const auto& part = links->parts[portal.stackDepth];
			const bool standIn = (state.groups[group].flags & CLOD_GROUP_FLAG_NO_STAND_IN) == 0u && !state.parents.Of(group).empty();
			if (!standIn && part->state == nullptr && !part->failed) RequestCLodPart(part->standInPart, UINT32_MAX);
			continue;
		}
		if (links->inside.contains(key)) continue;

		// Behind a further portal is that portal's group's to ask for.
		std::vector<uint32_t> locals;
		std::vector<uint32_t> stack{ portal.targetNode };
		while (!stack.empty()) {
			const uint32_t nodeIndex = stack.back();
			stack.pop_back();
			if (nodeIndex >= nodes.size()) continue;
			const ClusterLODNode node = nodes[nodeIndex];
			if (node.range.kind == CLOD_NODE_INTERNAL) {
				for (uint32_t child = 0u; child <= node.range.countMinusOne; ++child) stack.push_back(node.range.indexOrOffset + child);
			} else if (node.range.ownerGroupId < state.groups.size()) {
				locals.push_back(node.range.ownerGroupId);
			}
		}
		std::sort(locals.begin(), locals.end());
		locals.erase(std::unique(locals.begin(), locals.end()), locals.end());
		links->inside.emplace(key, MakeLinkEntries(state, locals));
	}

	if (links->missing != 0u) {
		// The parts that each link group needs, with those of the link groups behind its portals.
		std::unordered_map<uint32_t, std::vector<uint32_t>> needs;
		const auto collect = [&](uint32_t group, const auto& self) -> const std::vector<uint32_t>& {
			const auto [found, added] = needs.try_emplace(group);
			if (!added) return found->second;
			std::vector<uint32_t> parts;
			if (const auto targets = links->entered.find(group); targets != links->entered.end()) {
				for (const auto& [key, _] : targets->second) {
					if ((key & kOtherMesh) != 0u) {
						parts.push_back(static_cast<uint32_t>(key));
						continue;
					}
					const LinkEntries& entries = links->inside.at(key);
					for (const auto* branch : { &entries.triangle, &entries.voxel }) {
						for (const auto& entry : *branch) {
							if ((state.groups[entry.group].flags & CLOD_GROUP_FLAG_HAS_PORTALS) == 0u) continue;
							const auto& nested = self(entry.group, self);
							parts.insert(parts.end(), nested.begin(), nested.end());
						}
					}
				}
			}
			std::sort(parts.begin(), parts.end());
			parts.erase(std::unique(parts.begin(), parts.end()), parts.end());
			return needs[group] = std::move(parts);
		};
		links->groupsByPart.resize(links->parts.size());
		for (const auto& [group, _] : links->entered) {
			for (const uint32_t part : collect(group, collect)) links->groupsByPart[part].push_back(group);
		}
	}
	state.portalLinks = std::move(links);
	return true;
}

void CLodGeometryStore::ResolveLinkTargets(CLodSharedStreamingState& state, std::span<const uint32_t> groups) {
	ZoneScopedN("CLodGeometryStore::ResolveLinkTargets");
	const PortalLinks& links = *state.portalLinks;
	// Of the groups a portal needs, only those no other one implies: a resident group's coarser groups are resident. A group whose
	// two branches have different parents implies neither, because streaming keeps the parents of the active branches only.
	std::vector<std::pair<uint32_t, uint32_t>> found; // group (global), branches
	std::unordered_set<uint32_t> resolved;
	const auto append = [&](const CLodSharedStreamingState& entered, const LinkEntries& target, std::span<const LinkEntries::Entry> entries, uint32_t branches,
							const auto& resolve) {
		const bool voxel = target.forked && branches == CLOD_BRANCH_VOXEL;
		const auto& parents = voxel ? entered.voxelParents : entered.parents;
		std::unordered_set<uint32_t> needed;
		std::unordered_set<uint32_t> implied;
		for (const auto& candidate : entries) {
			if ((entered.groups[candidate.group].flags & CLOD_GROUP_FLAG_HAS_PORTALS) == 0u) {
				needed.insert(candidate.group);
				continue;
			}
			// A link group behind the portal needs its own targets in.
			if (&entered == &state) resolve(candidate.group, resolve);
			const auto nested = entered.linkTargetsByLocal.find(candidate.group);
			if (nested == entered.linkTargetsByLocal.end()) continue;
			for (const auto& link : nested->second) {
				if ((link.branches & branches) != 0u) found.emplace_back(link.group, link.branches & branches);
			}
		}
		for (const uint32_t local : needed) {
			if (target.forked && !std::ranges::equal(entered.parents.Of(local), entered.voxelParents.Of(local))) continue;
			implied.insert_range(parents.Of(local));
		}
		for (const uint32_t local : needed) {
			if (!implied.contains(local)) found.emplace_back(entered.groupsBase + local, branches);
		}
	};
	// The entries are by falling error: a portal reaches the first ones.
	const auto enter = [&](const CLodSharedStreamingState& entered, const LinkEntries& target, const std::vector<LinkEntries::Entry>& entries, float entryError,
						   uint32_t branches, PortalPart* part, const auto& resolve) {
		if (branches == 0u) return;
		const auto end = std::ranges::partition_point(entries, [&](const auto& entry) { return entry.error > entryError || entry.error == FLT_MAX; });
		const std::span reached(entries.begin(), end);
		if (part == nullptr || part->state->portalLinks != nullptr) return append(entered, target, reached, branches, resolve);
		const auto [known, added] = part->needed.try_emplace(uint64_t{ reached.size() } << 32u | branches);
		if (added) {
			std::vector<std::pair<uint32_t, uint32_t>> outer;
			outer.swap(found);
			append(entered, target, reached, branches, resolve);
			known->second = std::move(found);
			found = std::move(outer);
		}
		found.insert(found.end(), known->second.begin(), known->second.end());
	};
	const auto resolve = [&](uint32_t group, const auto& self) -> void {
		if (!resolved.insert(group).second) return;
		const auto groupTargets = links.entered.find(group);
		if (groupTargets == links.entered.end()) return;
		std::vector<std::pair<uint32_t, uint32_t>> outer;
		outer.swap(found);
		const uint32_t groupBranches = ClusterLODGroupBranches(state.groups[group].flags);
		for (const auto& [key, entryError] : groupTargets->second) {
			const CLodSharedStreamingState* entered = &state;
			const LinkEntries* target = nullptr;
			PortalPart* opened = nullptr;
			if ((key & kOtherMesh) != 0u) {
				opened = links.parts[static_cast<uint32_t>(key)].get();
				PortalPart& part = *opened;
				if (part.state == nullptr) {
					found.emplace_back(part.standInGroup, groupBranches);
					continue;
				}
				entered = part.state.get();
				if (!part.entries) {
					std::vector<uint32_t> all(entered->groups.size());
					std::iota(all.begin(), all.end(), 0u);
					part.entries = MakeLinkEntries(*entered, all);
				}
				target = &*part.entries;
			} else {
				target = &links.inside.at(key);
			}
			const uint32_t triangleBranches = groupBranches & (target->forked ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_ALL);
			enter(*entered, *target, target->triangle, entryError, triangleBranches, opened, self);
			if (target->forked) enter(*entered, *target, target->voxel, entryError, groupBranches & CLOD_BRANCH_VOXEL, opened, self);
		}
		std::sort(found.begin(), found.end());
		auto& targets = state.linkTargetsByLocal[group];
		targets.clear();
		for (const auto& [targetGroup, branches] : found) {
			if (!targets.empty() && targets.back().group == targetGroup) targets.back().branches |= branches;
			else targets.push_back({ targetGroup, branches });
		}
		found.swap(outer);
	};
	for (const uint32_t group : groups) resolve(group, resolve);
}

void CLodGeometryStore::AppendEarlyPages(std::vector<CLodStreamedPart::EarlyPage>& out, const CLodSharedStreamingState& state) const {
	if (state.portalLinks == nullptr || state.portalLinks->inside.empty()) return;
	for (const auto& [group, targets] : state.portalLinks->entered) {
		if (std::ranges::all_of(targets, [](const auto& target) { return (target.first & kOtherMesh) != 0u; })) continue;
		const auto needed = state.linkTargetsByLocal.find(group);
		if (needed == state.linkTargetsByLocal.end()) continue;
		for (const LinkTarget& target : needed->second) {
			uint32_t local = 0u;
			const auto of = target.group - state.groupsBase < state.groupCount ? nullptr : m_clodGroupRangeIndex.Find(target.group, local);
			const CLodSharedStreamingState& owner = of != nullptr ? *of : state; // which may not be in the index yet
			if (of == nullptr) local = target.group - state.groupsBase;
			if (owner.partPages == nullptr || local >= owner.partPages->entryOfGroup.size()) continue; // or a part that is not loaded
			const uint32_t entry = owner.partPages->entryOfGroup[local];
			if (entry != CLodPartPages::kNoEntry) out.push_back({ CLodPackEntryName(entry, owner.clodMeshMetadataIndex), target.branches });
		}
	}
}

bool CLodGeometryStore::WriteLinkTargets(CLodSharedStreamingState& state, std::span<const uint32_t> groups, std::vector<std::pair<uint32_t, uint32_t>>& outFirstWords) {
	std::vector<uint32_t> words;
	for (const uint32_t group : groups) {
		const auto& targets = state.linkTargetsByLocal[group];
		outFirstWords.emplace_back(group, static_cast<uint32_t>(words.size()));
		for (const auto& target : targets) words.push_back(target.group | (target.branches << CLodLinkTargetBranchShift));
		// Nothing behind the portals: one target that no view needs.
		if (targets.empty()) words.push_back(0u);
		words.back() |= CLodLinkTargetLastBit;
	}
	if (words.empty()) return true;
	auto view = m_clodLinkTargets->AddData(words.data(), words.size() * sizeof(uint32_t), sizeof(uint32_t));
	if (view == nullptr) return false;
	const uint32_t base = static_cast<uint32_t>(view->GetOffset() / sizeof(uint32_t));
	for (auto& [_, first] : outFirstWords) first += base;
	state.ownedLinkTargetsViews.push_back(std::move(view));
	return true;
}

bool CLodGeometryStore::AttachParts(std::span<const std::shared_ptr<PortalPart>> parts, CLodSharedStreamingState& root) {
	PortalLinks* links = root.portalLinks.get();
	if (links == nullptr) return true;
	ZoneScopedN("CLodGeometryStore::AttachParts");
	std::vector<uint32_t> groups;
	std::vector<uint32_t> places; // two variants of an asset are two parts of the root, and one entry
	std::vector<bool> attached(links->parts.size());
	for (uint32_t i = 0; i < links->parts.size(); ++i) {
		if (links->parts[i] == nullptr || !std::ranges::contains(parts, links->parts[i])) continue;
		attached[i] = true;
		places.push_back(i);
		groups.insert(groups.end(), links->groupsByPart[i].begin(), links->groupsByPart[i].end());
	}
	std::sort(groups.begin(), groups.end());
	groups.erase(std::unique(groups.begin(), groups.end()), groups.end());

	ResolveLinkTargets(root, groups);
	size_t words = 0;
	for (const uint32_t group : groups) words += std::max<size_t>(root.linkTargetsByLocal[group].size(), 1u);
	if (!m_clodLinkTargets->CanAllocateBytes(words * sizeof(uint32_t))) {
		m_clodLinkTargets->RequestAsyncReserveBytes(words * 4u * sizeof(uint32_t) + 128u * 1024u);
		return false;
	}
	std::vector<std::pair<uint32_t, uint32_t>> firstWords;
	if (!WriteLinkTargets(root, groups, firstWords)) return false;
	// The words that a group had are left as they are: frames of an earlier cut may read them, and they are few.
	for (const auto& [group, first] : firstWords) {
		CLodGpuGroup& row = links->rows.at(group);
		row.firstSegment = first;
		m_clusterLODGroups->StageWriteRange(&row, sizeof(row), size_t{ root.groupsBase + group } * sizeof(row));
	}
	std::vector<ClusterLODAssemblyInstance> run;
	uint32_t runBegin = 0;
	const auto writeRun = [&] {
		if (!run.empty()) m_clusterLODAssemblyInstances->StageWriteRange(run.data(), run.size() * sizeof(run[0]), size_t{ runBegin } * sizeof(run[0]));
		run.clear();
	};
	std::erase_if(links->portals, [&](const PortalLinks::Portal& portal) {
		if (!attached[portal.part]) return false;
		if (portal.row != runBegin + run.size()) {
			writeRun();
			runBegin = portal.row;
		}
		auto& instance = run.emplace_back(portal.instance);
		instance.targetNode += links->parts[portal.part]->state->nodesBase;
		instance.stackDepth = 1u;
		return true;
	});
	writeRun();

	for (const uint32_t place : places) {
		const auto& state = links->parts[place]->state;
		root.portalParts.push_back(state);
		const bool wasInactive = state->activeInstanceCount == 0u;
		state->activeInstanceCount += root.portalActivations;
		if (wasInactive && state->activeInstanceCount != 0u && state->groupCount != 0u) {
			PublishCLodStreamingDomainEventForSharedState(CLodStreamingDomainEventKind::ActiveRangeAdded, state);
		}
	}
	links->missing -= std::min(links->missing, static_cast<uint32_t>(places.size()));
	if (links->missing == 0u) root.portalLinks.reset();
	return true;
}

bool CLodGeometryStore::AdoptLoadedPart(const CLodMeshRegistration& registration) {
	const std::string key = CLodEntryKey(registration.asset->CacheSource());
	if (key.empty() || !registration.portalParts.empty()) return false;
	const auto found = m_portalParts.find(key);
	if (found == m_portalParts.end()) return false;
	PortalPart& part = *found->second;
	// A second mesh of the entry has materials of its own to be found by, so it gets a registration of its own, as without the part.
	if (!part.loadedByStore || part.adopted || part.state == nullptr) return false;
	CLodSharedStreamingState& state = *part.state;
	const auto samePage = [](const ClusterLODGroupDiskLocator& a, const ClusterLODGroupDiskLocator& b) {
		return a.blobOffset == b.blobOffset && a.blobSizeBytes == b.blobSizeBytes;
	};
	if (state.skinned != registration.skinned || state.vertexFlags != registration.vertexFlags || state.vertexByteSize != registration.vertexByteSize ||
		!std::ranges::equal(state.pageDiskLocators, registration.asset->PageDiskLocators(), samePage)) {
		return false;
	}
	part.adopted = true;
	CLodMeshMetadata& row = state.metadata;
	row.meshIdentityLo = static_cast<uint32_t>(registration.meshIdentity);
	row.meshIdentityHi = static_cast<uint32_t>(registration.meshIdentity >> 32u);
	row.numVertices = registration.numVertices;
	m_clodMeshMetadata->StageWriteRange(&row, sizeof(row), size_t{ state.clodMeshMetadataIndex } * sizeof(row));
	RegisteredMesh& registered = m_registeredMeshes[registration.asset->Id()];
	registered.streaming = part.state;
	registered.adopted = true;
	registration.asset->ReleaseChunkUploadData();
	registration.asset->ReleaseHierarchyCpuData();
	registration.asset->ReleaseGroupChunkMetadataCpuData();
	return true;
}

void CLodGeometryStore::FinishPart(PortalPart& part, CLodStreamingDomainEvent event) {
	part.waitingRoots.clear();
	event.groupsBase = part.standInGroup;
	event.groupCount = 1u;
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
	spdlog::warn("CLod part '{}' {} '{}' is not used: {}. The geometry above its portals stands in for it", part.name.sourceIdentifier, part.name.primPath,
		part.name.subsetName, reason);
	part.failed = true;
	++m_failedParts;
	if (part.standInRootPageView != nullptr) {
		constexpr uint32_t kNeverIn = CLOD_DIRECTORY_UNLOADABLE;
		UploadInPlace(m_clodRootPages, &kNeverIn, sizeof(kNeverIn), part.standInRootPageView->GetOffset());
	}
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
		if (m_partLoadsStopped || (m_partRequests.empty() && m_readParts.empty() && !m_partsUnattached)) return;
		if (m_partScope == nullptr) m_partScope = CLodTaskRunner().CreateScope("CLodParts");
		if (m_partScope == nullptr) return;
		scope = m_partScope;
		// What was read and not registered counts, so that reads never run ahead of the registrations.
		while (!m_partRequests.empty() && m_partReadsInFlight + m_readParts.size() < kMaxPartReads) {
			const auto& part = m_partsByStandIn.at(m_partRequests.top().second);
			m_partRequests.pop();
			if (part->stage != PortalPart::Stage::Requested) continue; // asked for again with a higher priority
			part->stage = PortalPart::Stage::Reading;
			++m_partReadsInFlight;
			reads.push_back(part);
		}
		registerParts = !m_partsRegistering && (!m_readParts.empty() || m_partsUnattached);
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
		read->part->stage = PortalPart::Stage::Requested;
		m_partRequests.emplace(read->part->priority, read->part->standInPart);
	}
}

bool CLodGeometryStore::RegisterReadPart(ReadPart& read, std::vector<CLodAttachedPart>& outAttached) {
	PortalPart& part = *read.part;
	if (read.asset == nullptr) {
		FailPart(part, read.error);
		return true;
	}
	CLodMeshAsset& asset = *read.asset;
	const std::string key = CLodEntryKey(asset.CacheSource());
	const auto registered = m_statesByEntry.find(key);
	// The number differs when the root did not say what content it was built against: then the entry is registered again, for the root.
	if (!key.empty() && registered != m_statesByEntry.end() && registered->second->clodMeshMetadataIndex == part.standInPart) {
		part.state = registered->second; // by the host, since the part was named
	} else {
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
		bytes.Add(asset, registration.skinned);
		if (!CanAllocate(bytes)) {
			RequestReserve(bytes);
			return false;
		}
		RecordCLodMeshSource(registration.meshIdentity, part.name.sourceIdentifier, "part", 0u, part.name.sourceIdentifier, part.name.primPath, part.name.subsetName);
		if (!RegisterMeshAs(registration, &part)) {
			FailPart(part, "the geometry store refused it");
			return true;
		}
		part.state = FindSharedState(&asset);
		part.loadedByStore = true;
		m_loadedPartTableBytes += bytes.Total();
	}
	outAttached.push_back({ part.name, part.state->hasVoxels });
	++m_loadedParts;
	for (const auto& waiting : part.waitingRoots) {
		const auto root = waiting.lock();
		if (root == nullptr || root->portalLinks == nullptr) continue;
		auto& queued = root->portalLinks->toAttach;
		if (queued == nullptr) {
			queued = std::make_shared<RootParts>(RootParts{ root, {} });
			m_rootsToAttach.push_back(queued);
		}
		queued->parts.push_back(read.part);
		++part.rootsToAttach;
	}
	if (part.rootsToAttach == 0u) FinishLoadedPart(part);
	return true;
}

void CLodGeometryStore::RegisterReadParts(const CLodTaskContext& context) {
	ZoneScopedN("CLodGeometryStore::RegisterReadParts");
	using Clock = std::chrono::steady_clock;
	const auto begin = Clock::now();
	std::vector<CLodAttachedPart> attached;
	bool changed = false;
	bool more = true;     // there may be work left
	bool blocked = false; // until a table has grown
	while (more && !blocked && !context.StopRequested() && Clock::now() - begin < kPartWorkPerPass) {
		{
			std::lock_guard authoring(m_authoringMutex);
			const auto locked = Clock::now();
			do {
				// What was read is registered before anything is attached, so that roots take all of a burst at once. It is little: reads stop
				// until it is.
				std::shared_ptr<ReadPart> read;
				{
					std::lock_guard lock(m_partLoadsMutex);
					if (!m_readParts.empty()) {
						read = std::move(m_readParts.back());
						m_readParts.pop_back();
					}
				}
				if (read == nullptr) {
					if (m_rootsToAttach.empty()) {
						more = false;
						break;
					}
					const auto queued = m_rootsToAttach.front();
					const auto root = queued->root.lock();
					if (root != nullptr && !AttachParts(queued->parts, *root)) {
						blocked = true;
						continue;
					}
					if (root != nullptr && root->portalLinks != nullptr) root->portalLinks->toAttach.reset();
					m_rootsToAttach.pop_front();
					changed = true;
					for (const auto& part : queued->parts) {
						if (--part->rootsToAttach == 0u) FinishLoadedPart(*part);
					}
					continue;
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
	if ((changed || !attached.empty()) && m_partsObserver) m_partsObserver(attached);
	std::function<void()> wake;
	bool unattached;
	{
		std::lock_guard authoring(m_authoringMutex);
		unattached = !m_rootsToAttach.empty();
	}
	{
		std::lock_guard lock(m_partLoadsMutex);
		m_partsUnattached = unattached;
		m_partsRegistering = false;
		if (!blocked && (unattached || !m_readParts.empty() || !m_partRequests.empty())) wake = m_partWake;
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
