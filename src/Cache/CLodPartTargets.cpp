#include "Cache/CLodPartTargets.h"

#include <algorithm>
#include <cfloat>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace org::clod::CLodCache {

void CheckPartTables(const ClusterLODPrebuiltData& tables, size_t pageCount)
{
	const auto Fail = [](const char* message) { throw std::runtime_error(message); };
	const uint32_t top = tables.rootPartIndex < tables.partRecords.size() ? tables.partRecords[tables.rootPartIndex].topNode : 0u;
	const size_t groups = tables.groups.size(), nodes = tables.nodes.size();
	if (uint64_t{ tables.voxelPageBase } + tables.voxelPageCount != pageCount) Fail("the pages are not as many as the triangle and voxel pages");
	if (groups == 0u || nodes == 0u || top >= nodes) Fail("a part needs groups and a hierarchy");
	for (const ClusterLODGroup& group : tables.groups) {
		if (uint64_t{ group.firstSegment } + group.segmentCount > tables.segments.size()) Fail("a group's segments are out of range");
		if (&group == &tables.groups.back() && (group.flags & CLOD_GROUP_FLAG_USED_WITH_NEXT) != 0u) Fail("a set of groups has no last one");
		if (group.parentGroupId >= static_cast<int64_t>(groups) || group.branchGroupId >= static_cast<int64_t>(groups)) Fail("a group names a group out of range");
	}
	for (const ClusterLODGroupSegment& segment : tables.segments) {
		if (segment.refinedGroup >= static_cast<int64_t>(groups)) Fail("a segment refines into a group out of range");
	}
	if (tables.groupPageReferenceOffsets.size() != groups + 1u) Fail("the groups have no page references");
	for (size_t g = 0; g < groups; ++g) {
		if (tables.groupPageReferenceOffsets[g] > tables.groupPageReferenceOffsets[g + 1u]) Fail("the page references are out of order");
	}
	if (tables.groupPageReferenceOffsets.back() > tables.groupPageReferences.size()) Fail("the page references are out of range");
	for (const uint32_t page : tables.groupPageReferences) if (page >= pageCount) Fail("a group names a page out of range");
	if (!tables.portalEntryErrors.empty() && tables.portalEntryErrors.size() != tables.assemblyInstances.size()) Fail("the portals' entry errors do not match them");
	if (tables.portalEntryErrors.empty() && !tables.assemblyInstances.empty()) Fail("the portals have no entry errors");
	if (!tables.nodeSkinningInfos.empty() && tables.nodeSkinningInfos.size() != nodes) Fail("the nodes' skinning does not match them");
	for (const ClusterLODNode& node : tables.nodes) {
		if (node.range.kind == CLOD_NODE_INTERNAL) {
			if (uint64_t{ node.range.indexOrOffset } + node.range.countMinusOne >= nodes) Fail("a node's children are out of range");
			continue;
		}
		if (node.range.kind > CLOD_NODE_PORTAL || node.range.ownerGroupId >= groups) Fail("a node is of no known kind or names a group out of range");
		if (node.range.kind == CLOD_NODE_PORTAL && node.range.indexOrOffset >= tables.assemblyInstances.size()) Fail("a node's portal is out of range");
	}
	for (const ClusterLODAssemblyInstance& portal : tables.assemblyInstances) {
		if (portal.transformIndex >= tables.assemblyTransforms.size()) Fail("a portal has no transform");
		const bool other = (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
		if (other ? portal.stackDepth >= tables.externalParts.size() : portal.targetNode >= nodes) Fail("a portal's target is out of range");
	}
}

std::vector<uint32_t> GroupsUsedTogether(std::span<const ClusterLODGroup> groups, uint32_t group)
{
	const auto withNext = [&](uint32_t g) { return (groups[g].flags & CLOD_GROUP_FLAG_USED_WITH_NEXT) != 0u; };
	uint32_t first = group;
	while (first > 0u && groups[first].parentGroupId == static_cast<int64_t>(first) - 1 && withNext(first - 1u)) --first;
	std::vector<uint32_t> set{ first };
	while (withNext(set.back())) set.push_back(set.back() + 1u);
	return set;
}

bool GroupIsTraced(const ClusterLODPrebuiltData& tables, uint32_t group)
{
	const ClusterLODGroup& of = tables.groups[group];
	uint64_t clusters = 0;
	for (uint32_t s = of.firstSegment; s < of.firstSegment + of.segmentCount; ++s) clusters += tables.segments[s].meshletCount;
	return (of.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u && clusters != 0u && clusters <= CLOD_MAX_CLUSTERS_PER_GROUP;
}

int32_t CoarserGroup(std::span<const ClusterLODGroup> groups, uint32_t group, uint32_t branch)
{
	const ClusterLODGroup& first = groups[GroupsUsedTogether(groups, group).front()];
	return branch == CLOD_BRANCH_VOXEL && first.branchGroupId >= 0 ? groups[static_cast<size_t>(first.branchGroupId)].parentGroupId : first.parentGroupId;
}

PartTargets::PartTargets(const ClusterLODPrebuiltData& tables, const PartIndex& index, std::vector<uint32_t> entries)
	: m_tables(&tables), m_index(&index), m_entries(std::move(entries)), m_parents(CollectClusterLODGroupParents(tables.groups, tables.segments))
{
	const uint32_t top = tables.rootPartIndex < tables.partRecords.size() ? tables.partRecords[tables.rootPartIndex].topNode : 0u;
	m_base = ClusterLODBaseBranches(tables.groups, m_parents, tables.nodes, top);
	m_entries.resize(tables.groups.size(), kNoEntry);
}

std::vector<uint32_t> PartTargets::EntriesOf(const ClusterLODPrebuiltData& tables, const PartIndex& index)
{
	std::vector<uint32_t> entryOfPage(tables.pageDiskLocators.size(), kNoEntry);
	for (uint32_t entry = 0; entry < index.pageNumbers.size(); ++entry) {
		if (index.pageNumbers[entry] < entryOfPage.size()) entryOfPage[index.pageNumbers[entry]] = entry;
	}
	std::vector<uint32_t> out(tables.groups.size(), kNoEntry);
	for (size_t g = 0; g < out.size() && g + 1u < tables.groupPageReferenceOffsets.size(); ++g) {
		const uint32_t first = tables.groupPageReferenceOffsets[g];
		if (first < tables.groupPageReferenceOffsets[g + 1u] && first < tables.groupPageReferences.size() && tables.groupPageReferences[first] < entryOfPage.size()) {
			out[g] = entryOfPage[tables.groupPageReferences[first]];
		}
	}
	return out;
}

std::vector<uint32_t> PartTargets::Drawn(uint32_t topNode, float entryError, uint32_t branch, Entered& out) const
{
	const std::vector<ClusterLODGroup>& groups = m_tables->groups;
	std::vector<uint32_t> candidates;
	if (topNode == kWholePart) {
		candidates.resize(groups.size());
		std::iota(candidates.begin(), candidates.end(), 0u);
	} else {
		std::vector<uint32_t> stack{ topNode };
		while (!stack.empty()) {
			const ClusterLODNodeRange& range = m_tables->nodes[stack.back()].range;
			stack.pop_back();
			if (range.kind == CLOD_NODE_INTERNAL) for (uint32_t c = 0; c <= range.countMinusOne; ++c) stack.push_back(range.indexOrOffset + c);
			else candidates.push_back(range.ownerGroupId);
		}
		std::ranges::sort(candidates);
		candidates.erase(std::ranges::unique(candidates).begin(), candidates.end());
	}

	// Those whose replacement's error is larger.
	const ClusterLODGroupRelation& parents = m_parents.forked && branch == CLOD_BRANCH_VOXEL ? m_parents.voxel : m_parents.triangle;
	std::vector<uint32_t> needed;
	out.allTriangles = true;
	for (const uint32_t group : candidates) {
		const uint32_t branches = ClusterLODGroupBranches(groups[group].flags);
		if (branches == 0u || (m_parents.forked && (branches & branch) == 0u)) continue;
		const uint32_t first = ClusterLODFirstUsedWith(groups, group);
		float error = groups[first].bounds.error;
		if (branch == CLOD_BRANCH_VOXEL && groups[first].branchGroupId >= 0) error = groups[static_cast<size_t>(groups[first].branchGroupId)].bounds.error;
		if (!(error > entryError) && !parents.Of(first).empty()) continue;
		if ((groups[group].flags & CLOD_GROUP_FLAG_HAS_PORTALS) != 0u) {
			out.linkGroups.push_back(group);
			continue;
		}
		if (m_entries[group] == kNoEntry) continue;
		out.allTriangles &= GroupIsTraced(*m_tables, group);
		needed.push_back(group);
	}
	return needed;
}

std::vector<uint32_t> PartTargets::WithDependencies(std::span<const uint32_t> entries, uint32_t branch) const
{
	std::vector<uint32_t> out(entries.begin(), entries.end());
	std::unordered_set<uint32_t> seen(entries.begin(), entries.end());
	for (size_t at = 0; at < out.size(); ++at) {
		const PartIndexPage& page = m_index->pages[out[at]];
		for (uint32_t d = page.firstDependency; d < page.firstDependency + page.dependencyCount; ++d) {
			const uint32_t dependency = m_index->dependencies[d];
			if ((PartDependencyBranches(dependency) & branch) != 0u && seen.insert(PartDependencyEntry(dependency)).second) out.push_back(PartDependencyEntry(dependency));
		}
	}
	return out;
}

bool PartTargets::Covers(std::span<const uint32_t> entries, uint32_t topNode, float entryError, uint32_t branch) const
{
	if (m_tables == nullptr) return true;
	Entered entered;
	const std::vector<uint32_t> in = WithDependencies(entries, branch);
	return std::ranges::all_of(Drawn(topNode, entryError, branch, entered), [&](uint32_t group) { return (m_base[group] & branch) != 0u || std::ranges::contains(in, m_entries[group]); });
}

PartTargets::Entered PartTargets::Enter(uint32_t topNode, float entryError, uint32_t branch) const
{
	Entered out;
	if (m_tables == nullptr) {
		out.entries.push_back(0u);
		return out;
	}
	const ClusterLODGroupRelation& parents = m_parents.forked && branch == CLOD_BRANCH_VOXEL ? m_parents.voxel : m_parents.triangle;
	const std::vector<uint32_t> needed = Drawn(topNode, entryError, branch, out);
	std::unordered_set<uint32_t> implied;
	for (const uint32_t group : needed) implied.insert_range(parents.Of(group));
	for (const uint32_t group : needed) if (!implied.contains(group) && (m_base[group] & branch) == 0u) out.entries.push_back(m_entries[group]);
	std::ranges::sort(out.entries);
	out.entries.erase(std::ranges::unique(out.entries).begin(), out.entries.end());

	// A page that another of them waits for need not be named.
	std::unordered_set<uint32_t> waited;
	for (const uint32_t entry : out.entries) {
		if (waited.contains(entry)) continue;
		const std::vector<uint32_t> with = WithDependencies(std::span(&entry, 1u), branch);
		waited.insert(with.begin() + 1, with.end());
	}
	std::erase_if(out.entries, [&](uint32_t entry) { return waited.contains(entry); });
	if (out.entries.empty() && !needed.empty()) out.entries.push_back(0u);
	return out;
}

}
