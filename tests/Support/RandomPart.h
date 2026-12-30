#pragma once

// A random part for the streaming tests: groups that refine into each other, some of them forked, on pages by the rules of the part encoder
// (CLodPartEncoder.cpp): what a page waits for is worked out here anew, from the groups.

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/Runtime/CLodPartPages.h>

namespace randompart {

using namespace org::clod;

struct Shape {
	uint32_t groups = 20;
	uint32_t hierarchyPages = 0;    // beside the root page
	bool forked = false;
	uint32_t secondParentChance = 25;
	uint32_t nearParents = 0;       // parents are among so many groups before: a deep part, with many ways to each page. 0: anywhere before
	uint32_t sharedPageChance = 50; // that a group goes on the page of others
	uint32_t setChance = 10;        // that a group has several pages
	uint32_t rootHasClustersChance = 50;
	uint32_t links = 0;             // the last groups, without pages: other parts are drawn in their place
	uint32_t topLinkChance = 15;    // that nothing coarser stands in for one
	bool forgetSecondParents = false; // the fault that a control looks for: the pages do not say that they wait for these
};

struct Part {
	std::vector<ClusterLODGroup> groups;
	std::vector<std::vector<uint32_t>> parents;      // by group: whose clusters refine into it, in the triangle branch or in a part without a fork
	std::vector<std::vector<uint32_t>> voxelParents; // the same in the voxel branch
	std::vector<uint32_t> referenceOffsets{ 0u }, references; // table pages by group
	org::clod::CLodCache::PartIndex index;
	std::shared_ptr<const org::clod::CLodPartPages> pages;

	// By the rule of the old tables: what a group's bit waited for.
	const std::vector<uint32_t>& ParentsOf(uint32_t group, uint32_t activeBranches) const {
		return pages->forked && (activeBranches & CLOD_BRANCH_VOXEL) != 0u ? voxelParents[group] : parents[group];
	}
	bool IsBase(uint32_t group, uint32_t branch) const {
		if ((ClusterLODGroupBranches(groups[group].flags) & branch) == 0u) return false;
		return pages->forked && branch == CLOD_BRANCH_VOXEL ? voxelParents[group].empty() : parents[group].empty();
	}
};

// below(n): a random number under n. bytes(): of a page.
template <class Below, class Bytes>
Part Make(const Shape& shape, Below&& below, Bytes&& bytes) {
	using namespace org::clod;
	using namespace org::clod::CLodCache;
	Part part;
	const auto chance = [&](uint32_t percent) { return below(100u) < percent; };
	const uint32_t count = std::max(shape.groups, 1u);
	const uint32_t firstLink = count - std::min(shape.links, count - 1u);
	part.groups.resize(count);
	part.parents.resize(count);
	part.voxelParents.resize(count);

	// Coarse to fine: a forked part's first groups are of one branch each, the rest of both.
	const uint32_t ownBranch = shape.forked ? 2u + below(std::min(count, 8u)) : 0u;
	const auto branchesOf = [&](uint32_t group) -> uint32_t { return group >= ownBranch ? CLOD_BRANCH_ALL : (group & 1u) == 0u ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_VOXEL; };
	for (uint32_t g = 0; g < count; ++g) {
		const uint32_t branches = branchesOf(g);
		if (shape.forked && branches == CLOD_BRANCH_TRIANGLE) part.groups[g].flags |= CLOD_GROUP_FLAG_BRANCH_TRIANGLE;
		if (shape.forked && branches == CLOD_BRANCH_VOXEL) part.groups[g].flags |= CLOD_GROUP_FLAG_BRANCH_VOXEL;
		const bool link = g >= firstLink, topLink = link && chance(shape.topLinkChance);
		const auto pick = [&](uint32_t branch, std::vector<uint32_t>& out) {
			if (topLink || (branches & branch) == 0u || (g < 2u && !link) || (!link && chance(4u))) return; // coarsest in this branch
			for (uint32_t n = !link && chance(shape.secondParentChance) ? 2u : 1u; n-- > 0u;) {
				const uint32_t before = std::min(g, firstLink), among = shape.nearParents == 0u ? before : std::min(before, shape.nearParents);
				const uint32_t parent = before - among + below(among);
				if ((branchesOf(parent) & branch) != 0u && !std::ranges::contains(out, parent)) out.push_back(parent);
			}
		};
		pick(CLOD_BRANCH_TRIANGLE, part.parents[g]);
		if (shape.forked) {
			// Groups that both branches have, and whose parents are of both, have the same in both.
			if (g >= ownBranch && !part.parents[g].empty() && std::ranges::all_of(part.parents[g], [&](uint32_t p) { return p >= ownBranch; })) part.voxelParents[g] = part.parents[g];
			else pick(CLOD_BRANCH_VOXEL, part.voxelParents[g]);
		}
	}
	const auto base = [&](uint32_t g) {
		uint32_t branches = 0u;
		if ((branchesOf(g) & CLOD_BRANCH_TRIANGLE) != 0u && part.parents[g].empty()) branches |= CLOD_BRANCH_TRIANGLE;
		if ((branchesOf(g) & CLOD_BRANCH_VOXEL) != 0u && (shape.forked ? part.voxelParents[g] : part.parents[g]).empty()) branches |= CLOD_BRANCH_VOXEL;
		return branches;
	};

	// Pages of clusters. A page shares groups of one kind only: with the same base branches and branches, and none with its parent.
	struct ClusterPage {
		std::vector<uint32_t> groups;
		uint32_t setPlace = 0, setCount = 1;
	};
	std::vector<ClusterPage> clusterPages;
	for (uint32_t g = 0; g < count; ++g) {
		if (g >= firstLink) {
			part.referenceOffsets.push_back(static_cast<uint32_t>(part.references.size()));
			continue;
		}
		uint32_t page = static_cast<uint32_t>(clusterPages.size());
		uint32_t pages = chance(shape.setChance) ? 2u + below(2u) : 1u;
		if (pages == 1u && !clusterPages.empty() && chance(shape.sharedPageChance)) {
			// The last page only, so that no two pages wait for each other through different groups.
			ClusterPage& last = clusterPages.back();
			const bool fits = last.setCount == 1u && std::ranges::all_of(last.groups, [&](uint32_t other) {
				return base(other) == base(g) && branchesOf(other) == branchesOf(g) && !std::ranges::contains(part.parents[g], other) &&
					!std::ranges::contains(part.voxelParents[g], other);
			});
			if (fits) page -= 1u;
		}
		if (page == clusterPages.size()) {
			for (uint32_t p = 0; p < pages; ++p) clusterPages.push_back({ .groups = { g }, .setPlace = p, .setCount = pages });
		} else {
			clusterPages[page].groups.push_back(g);
			pages = 1u;
		}
		for (uint32_t p = 0; p < pages; ++p) part.references.push_back(page + p);
		part.referenceOffsets.push_back(static_cast<uint32_t>(part.references.size()));
		part.groups[g].pageCount = pages;
		part.groups[g].pageMapBase = part.referenceOffsets[g];
	}

	// Entries: the root page, which can be the first page of a group in the base of both branches (that group's other pages follow it), the hierarchy pages, the other pages of clusters.
	const bool rootHasClusters = base(clusterPages[0].groups[0]) == CLOD_BRANCH_ALL && chance(shape.rootHasClustersChance);
	const uint32_t inRoot = rootHasClusters ? clusterPages[0].setCount : 0u, firstHierarchy = std::max(inRoot, 1u);
	const uint32_t firstCluster = firstHierarchy + shape.hierarchyPages;
	const auto entryOf = [&](uint32_t page) { return page < inRoot ? page : firstCluster + page - inRoot; };
	const uint32_t entries = firstCluster + static_cast<uint32_t>(clusterPages.size()) - inRoot;
	PartIndex& index = part.index;
	index.pages.resize(entries);
	index.pageNumbers.assign(entries, PartIndex::kNoPage);
	uint64_t offset = 4096u;
	for (PartIndexPage& page : index.pages) {
		page.bytes = bytes();
		page.offset = offset;
		page.kind = CLOD_HIERARCHY_PAGE_MAGIC;
		offset += page.bytes;
	}
	const auto baseFlags = [](uint32_t branches) {
		return static_cast<uint16_t>(((branches & CLOD_BRANCH_TRIANGLE) != 0u ? CLOD_PAGE_FLAG_BASE_TRIANGLE : 0u) |
			((branches & CLOD_BRANCH_VOXEL) != 0u ? CLOD_PAGE_FLAG_BASE_VOXEL : 0u));
	};
	for (uint32_t p = 0; p < clusterPages.size(); ++p) {
		PartIndexPage& page = index.pages[entryOf(p)];
		index.pageNumbers[entryOf(p)] = p;
		page.kind = CLOD_TRIANGLE_PAGE_MAGIC;
		page.setPlace = static_cast<uint16_t>(clusterPages[p].setPlace);
		page.setCount = static_cast<uint16_t>(clusterPages[p].setCount);
		page.flags = baseFlags(base(clusterPages[p].groups[0]));
	}
	index.pages[0].flags = static_cast<uint16_t>(CLOD_PAGE_FLAG_ROOT | baseFlags(CLOD_BRANCH_ALL));
	// A hierarchy page is under an earlier one, and part of the base when one of the base's groups is under it.
	std::vector<uint32_t> above(firstCluster, 0u), hierarchyOf(count, 0u), way(firstCluster, 0u);
	const auto hierarchyEntry = [&](uint32_t number) { return number == 0u ? 0u : firstHierarchy + number - 1u; };
	for (uint32_t h = 0; h < shape.hierarchyPages; ++h) above[firstHierarchy + h] = hierarchyEntry(below(h + 1u));
	for (uint32_t g = 0; g < count; ++g) {
		hierarchyOf[g] = hierarchyEntry(below(shape.hierarchyPages + 1u));
		way[hierarchyOf[g]] |= base(g);
	}
	for (uint32_t h = firstCluster; h-- > firstHierarchy;) {
		way[above[h]] |= way[h];
		index.pages[h].flags = baseFlags(way[h]);
	}

	std::vector<std::map<uint32_t, uint32_t>> waits(entries);
	const auto wait = [&](uint32_t entry, uint32_t on, uint32_t branches) {
		branches &= ~(PartPageBaseBranches(index.pages[on]) | PartPageBaseBranches(index.pages[entry]));
		entry -= index.pages[entry].setPlace;
		on -= index.pages[on].setPlace;
		if (entry != on && branches != 0u) waits[entry][on] |= branches;
	};
	const auto firstEntry = [&](uint32_t g) { return entryOf(part.references[part.referenceOffsets[g]]); };
	for (uint32_t g = 0; g < firstLink; ++g) {
		for (const uint32_t parent : part.parents[g]) {
			if (shape.forgetSecondParents && parent != part.parents[g].front()) continue;
			wait(firstEntry(g), firstEntry(parent), shape.forked ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_ALL);
		}
		if (shape.forked) for (const uint32_t parent : part.voxelParents[g]) wait(firstEntry(g), firstEntry(parent), CLOD_BRANCH_VOXEL);
		wait(firstEntry(g), hierarchyOf[g], branchesOf(g));
	}
	for (uint32_t h = firstHierarchy; h < firstCluster; ++h) wait(h, above[h], CLOD_BRANCH_ALL);
	for (uint32_t entry = 0; entry < entries; ++entry) {
		index.pages[entry].firstDependency = static_cast<uint32_t>(index.dependencies.size());
		index.pages[entry].dependencyCount = static_cast<uint16_t>(waits[entry].size());
		for (const auto& [on, branches] : waits[entry]) index.dependencies.push_back(PackPartDependency(on, branches));
	}
	part.pages = MakeCLodPartPages(index, part.groups, part.referenceOffsets, part.references, shape.forked);
	return part;
}

} // namespace randompart
