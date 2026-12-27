#include "Core/PartsCensus.h"

#include <algorithm>
#include <map>
#include <set>

#include <ORGClusterLOD/CLodPageDecoder.h>

namespace org::clod::eval {

PartsCounts CountParts(const CLodPartView& part)
{
	PartsCounts counts;
	const uint32_t groupCount = static_cast<uint32_t>(part.Groups().size());

	std::map<uint32_t, std::set<uint32_t>> pageGroups;  // page -> groups with clusters in it
	std::vector<std::set<uint32_t>> groupPages(groupCount);
	std::vector<std::set<uint32_t>> parentPages(groupCount);  // pages with clusters that refine into the group
	std::vector<uint8_t> refinedInto(groupCount, 0u);
	std::vector<std::set<uint32_t>> parentGroups(groupCount);
	const auto visitRuns = [&](uint32_t index, const auto& visit) {
		const ClusterLODGroup& group = part.Groups()[index];
		for (uint32_t s = 0; s < group.segmentCount; ++s) {
			const ClusterLODGroupSegment& segment = part.Segments()[group.firstSegment + s];
			if (segment.meshletCount != 0u) visit(segment);
		}
	};
	for (uint32_t index = 0; index < groupCount; ++index) {
		visitRuns(index, [&](const ClusterLODGroupSegment& segment) {
			if (segment.refinedGroup >= 0) {
				refinedInto[static_cast<uint32_t>(segment.refinedGroup)] = 1u;
				parentGroups[static_cast<uint32_t>(segment.refinedGroup)].insert(index);
			}
			uint32_t page = 0;
			if (!CLodCache::ResolveSegmentMeshPage(part, index, segment, page)) {
				++counts.problems;
				return;
			}
			pageGroups[page].insert(index);
			groupPages[index].insert(page);
			if (segment.refinedGroup >= 0) parentPages[static_cast<uint32_t>(segment.refinedGroup)].insert(page);
		});
	}

	for (const std::set<uint32_t>& parents : parentGroups) {
		counts.refinedGroups += parents.empty() ? 0u : 1u;
		counts.severalParentGroups += parents.size() > 1u ? 1u : 0u;
	}

	std::map<uint32_t, std::pair<uint32_t, std::set<uint32_t>>> portalGroups;  // group -> portals, parts
	std::set<uint32_t> parts, coarsestPages;
	for (const auto& [group, portal] : part.GroupPortals()) {
		const ClusterLODAssemblyInstance& instance = part.Portals()[portal];
		// A portal names another mesh's part by its ordinal; an instance within the part, by the node it enters.
		const uint32_t opened = (instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u ? instance.stackDepth : instance.targetNode;
		++counts.portals;
		counts.topPortals += refinedInto[group] != 0u ? 0u : 1u;
		parts.insert(opened);
		auto& owner = portalGroups[group];
		++owner.first;
		owner.second.insert(opened);
	}
	for (uint32_t index = 0; index < groupCount; ++index) {
		const ClusterLODGroup& group = part.Groups()[index];
		if ((group.flags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u || refinedInto[index] != 0u) continue;
		if (group.parentGroupId >= 0) {
			// No run refines into it: it names the group that must be in before it.
			parentPages[index].insert(groupPages[static_cast<uint32_t>(group.parentGroupId)].begin(), groupPages[static_cast<uint32_t>(group.parentGroupId)].end());
		}
		else if (!groupPages[index].empty()) {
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
			parents.insert(part.Groups()[group].parentGroupId);
		}
		dependencies.erase(page);
		counts.dependenciesPerPage.push_back(static_cast<uint32_t>(dependencies.size()));
		counts.sharedPages += groups.size() > 1u ? 1u : 0u;
		counts.mixedParentPages += parents.size() > 1u ? 1u : 0u;
	}
	return counts;
}

}
