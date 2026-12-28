#pragma once

// A part's index: what the CPU needs to load the part's pages (BasicRenderer docs/clod-unified-parts-plan.md, section 4.6). The pages are
// format/clod_page.format.jsonc's; no reader of the index has to look into them.

#include <cstdint>
#include <vector>

#include <ORGClusterLOD/Generated/CLodPageLayout.h>

namespace org::clod::CLodCache {

// One page of a part, by its entry. Entry 0 is the root page.
struct PartIndexPage
{
	uint64_t offset = 0; // in the container
	uint32_t bytes = 0;
	uint32_t checksum = 0;        // PageChecksum
	uint32_t firstDependency = 0; // in PartIndex::dependencies
	uint16_t dependencyCount = 0;
	uint16_t flags = 0;  // CLOD_PAGE_FLAG_*, as in the page
	uint16_t setPlace = 0; // pages of one group follow each other and are of use only together: this one's place among them,
	uint16_t setCount = 1; // and how many they are. Links and dependencies name the first, which has the dependencies of all
	uint32_t kind = 0;     // the page's magic: triangles, voxels or hierarchy only
};
static_assert(sizeof(PartIndexPage) == 32);

// The branches (CLOD_BRANCH_*) whose base the page is of.
constexpr uint32_t PartPageBaseBranches(const PartIndexPage& page)
{
	return ((page.flags & CLOD_PAGE_FLAG_BASE_TRIANGLE) != 0u ? 1u : 0u) | ((page.flags & CLOD_PAGE_FLAG_BASE_VOXEL) != 0u ? 2u : 0u);
}

// An entry a page waits for, and the branches (CLOD_BRANCH_*) that need it. The base (CLOD_PAGE_FLAG_BASE_*) is in as long as anything of the
// part is, so its pages are listed nowhere for the branches they are the base of, and wait for nothing in these.
constexpr uint32_t PackPartDependency(uint32_t entry, uint32_t branches) { return entry | (branches << 15u); }
constexpr uint32_t PartDependencyEntry(uint32_t dependency) { return dependency & CLOD_PART_MAX_ENTRIES; }
constexpr uint32_t PartDependencyBranches(uint32_t dependency) { return dependency >> 15u; }

struct PartIndex
{
	std::vector<PartIndexPage> pages;
	std::vector<uint32_t> dependencies;
	uint64_t contentHash = 0; // of all pages; what a part reference expects
	// By part reference (ClusterLODPrebuiltData::externalParts): the content its links and portals were made for. 0: it was not there to
	// ask, and links into it name its root page.
	std::vector<uint64_t> referenceContent;

	// From the pages to today's tables (ClusterLODPrebuiltData), until traversal reads the pages (stage 7).
	static constexpr uint32_t kNoPage = 0xFFFFFFFFu;
	std::vector<uint32_t> pageNumbers; // by entry: its page in the tables, or kNoPage for a page without clusters
	// The tables' numbers of the pages' nodes and portals, in the order of the entries. Empty when both count alike.
	std::vector<uint32_t> nodeNumbers;
	std::vector<uint32_t> portalNumbers;
};

}
