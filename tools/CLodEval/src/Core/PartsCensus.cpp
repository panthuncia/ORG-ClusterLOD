#include "Core/PartsCensus.h"

#include <algorithm>
#include <map>
#include <set>

#include <ORGClusterLOD/CLodPageDecoder.h>

namespace org::clod::eval {

PartsCounts CountParts(const ClusterLODPrebuiltData& mesh)
{
	PartsCounts counts;
	const uint32_t groupCount = static_cast<uint32_t>(mesh.groups.size());

	std::map<uint32_t, std::set<uint32_t>> pageGroups;  // page -> groups with clusters in it
	std::vector<std::set<uint32_t>> groupPages(groupCount);
	std::vector<std::set<uint32_t>> parentPages(groupCount);  // pages with clusters that refine into the group
	std::vector<uint8_t> refinedInto(groupCount, 0u);
	const auto visitRuns = [&](uint32_t index, const auto& visit) {
		const ClusterLODGroup& group = mesh.groups[index];
		for (uint32_t s = 0; s < group.segmentCount; ++s) {
			const ClusterLODGroupSegment& segment = mesh.segments[group.firstSegment + s];
			if (segment.meshletCount != 0u) visit(segment);
		}
	};
	for (uint32_t index = 0; index < groupCount; ++index) {
		visitRuns(index, [&](const ClusterLODGroupSegment& segment) {
			if (segment.refinedGroup >= 0) refinedInto[static_cast<uint32_t>(segment.refinedGroup)] = 1u;
			uint32_t page = 0;
			if (!CLodCache::ResolveSegmentMeshPage(mesh, index, segment, page)) {
				++counts.problems;
				return;
			}
			pageGroups[page].insert(index);
			groupPages[index].insert(page);
			if (segment.refinedGroup >= 0) parentPages[static_cast<uint32_t>(segment.refinedGroup)].insert(page);
		});
	}

	std::map<int64_t, std::pair<uint32_t, std::set<uint32_t>>> portalGroups;  // parent node (or ~proxy) -> portals, parts
	std::set<uint32_t> parts, coarsestPages;
	for (uint32_t index = 0; index < groupCount; ++index) {
		const ClusterLODGroup& group = mesh.groups[index];
		if ((group.flags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u) continue;
		const bool mergeChild = (group.flags & CLOD_GROUP_FLAG_MERGE_CHILD) != 0u && group.parentGroupId >= 0;
		if ((group.flags & CLOD_GROUP_FLAG_IS_ASSEMBLY_PROXY) != 0u) {
			if (group.firstMeshlet >= mesh.assemblyInstances.size()) {
				++counts.problems;
				continue;
			}
			const ClusterLODAssemblyInstance& instance = mesh.assemblyInstances[group.firstMeshlet];
			// A portal names another mesh's part by its ordinal; an instance within the mesh, by the node it enters.
			const uint32_t part = (instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u ? instance.stackDepth : instance.targetRootNode;
			++counts.portals;
			counts.topPortals += mergeChild || refinedInto[index] != 0u ? 0u : 1u;
			parts.insert(part);
			auto& owner = portalGroups[mergeChild ? int64_t(group.parentGroupId) : -1 - int64_t(index)];
			++owner.first;
			owner.second.insert(part);
			continue;
		}
		if (mergeChild) {
			// No run refines into it: its parent's runs refine into the page-less group it belongs to.
			parentPages[index].insert(groupPages[static_cast<uint32_t>(group.parentGroupId)].begin(), groupPages[static_cast<uint32_t>(group.parentGroupId)].end());
		}
		else if (refinedInto[index] == 0u && !groupPages[index].empty()) {
			++counts.coarsestGroups;
			visitRuns(index, [&](const ClusterLODGroupSegment& segment) { counts.coarsestClusters += segment.meshletCount; });
			coarsestPages.insert(groupPages[index].begin(), groupPages[index].end());
		}
	}
	counts.parts = static_cast<uint32_t>(parts.size());
	counts.coarsestPages = static_cast<uint32_t>(coarsestPages.size());
	for (const auto& [owner, entry] : portalGroups) {
		counts.portalsPerGroup.push_back(entry.first);
		counts.partsPerGroup.push_back(static_cast<uint32_t>(entry.second.size()));
	}
	for (const auto& [page, groups] : pageGroups) {
		std::set<uint32_t> dependencies;
		std::set<int32_t> parents;
		for (const uint32_t group : groups) {
			dependencies.insert(parentPages[group].begin(), parentPages[group].end());
			parents.insert(mesh.groups[group].parentGroupId);
		}
		dependencies.erase(page);
		counts.dependenciesPerPage.push_back(static_cast<uint32_t>(dependencies.size()));
		counts.sharedPages += groups.size() > 1u ? 1u : 0u;
		counts.mixedParentPages += parents.size() > 1u ? 1u : 0u;
	}
	return counts;
}

}
