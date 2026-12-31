#pragma once

// Which groups share a page. The rules (docs/clod-unified-parts-plan.md, section 4.4):
// - A page holds groups of one kind (triangles or voxels) and one level, which is the longest way down from a coarsest group. So no page
//   holds a group and one it refines from (but for the next rule), and pages that wait for the pages of their groups' parents never wait in a circle.
// - Groups that are only used together (CLOD_GROUP_FLAG_USED_WITH_NEXT) share a page where they fit, as many in a row as do, and
//   have the first one's level: what refines into them then waits for few pages, of which a link can name CLOD_LINK_MAX_TARGETS.
// - The base, which must be in memory before the part can draw, has pages of its own.
// - A page has at most kMaxGroupsPerPage groups, each in one piece. A group that needs several pages shares none of them.
// Within these, groups keep the builder's order, which has neighbours together: sorting them by their parents instead made the lists of
// what a page waits for no shorter. Pages are cut where they take the least of the pool (docs/clod-unified-parts-plan.md, stage 3a).

#include <cstdint>
#include <span>
#include <vector>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod::clod_detail {
	inline constexpr uint32_t kMaxGroupsPerPage = 8u;

	// The clusters of one leaf, which stay together: a segment, or several joined ones.
	struct PageUnit
	{
		uint32_t group = 0;
		uint32_t firstSegment = 0; // into the part's segments
		uint32_t segmentCount = 1;
		bool voxel = false;
		CLodTrianglePageCounts triangles; // of a triangle unit; its bitsPerSet is unused, attributeBitsPerSet has the bits
		std::vector<uint64_t> attributeBitsPerSet;
		CLodVoxelPageCounts voxels; // of a voxel unit
		uint32_t extraBytes = 0;    // of its clusters' appearance blocks
		uint32_t partBytes = 0;     // of the runs and links it adds, at most
	};

	struct PlannedPage
	{
		std::vector<uint32_t> units; // into the units given, in page order
		bool voxel = false;
		bool base = false;
	};

	// For each group its level: 0 for a group without parents, else one more than its deepest parent. parents: by group, of every branch.
	// Throws when groups are each other's parents.
	std::vector<uint32_t> ComputeGroupLevels(std::span<const std::vector<uint32_t>> parents);

	// The parents of every group, in either branch, ascending: the groups whose clusters refine into it, and the one it names.
	std::vector<std::vector<uint32_t>> CollectGroupParents(std::span<const ClusterLODGroup> groups, std::span<const ClusterLODGroupSegment> segments);

	// How many of the sizes, in a row, go into one page: the same rule for pages that are planned and for a builder's estimate of them.
	template <typename Fits>
	size_t GroupsInOnePage(size_t first, size_t end, Fits&& fits)
	{
		size_t last = first + 1u;
		while (last < end && last - first < kMaxGroupsPerPage && fits(first, last + 1u)) ++last;
		return last - first;
	}

	// joined: by group, whether it is only used with the next one. Triangle pages first, then voxel pages; in each, the base first and then coarse to fine. base: by group, CLOD_BRANCH_ALL for one that
	// is of the base in every branch it is in, else the branches in which it is: such groups have pages of their own, since these stay in
	// for one branch and wait for others in the other. units: ordered by group,
	// each group's in the order of its segments. Throws when a unit does not fit a page.
	std::vector<PlannedPage> PlanPages(std::span<const PageUnit> units, std::span<const std::vector<uint32_t>> parents, std::span<const uint8_t> base,
		std::span<const uint8_t> joined, uint32_t pageLimit = CLOD_PAGE_SIZE);
}
