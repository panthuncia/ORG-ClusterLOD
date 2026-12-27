#pragma once

#include <cstdint>
#include <vector>

#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>

// What the plan for paged parts (BasicRenderer's docs/clod-unified-parts-plan.md) sizes its tables and streaming by, counted on a
// mesh's metadata alone: the parts its portals open, its coarsest groups, and which pages must be in before a page is of use.
namespace org::clod::eval {

struct PartsCounts {
	uint32_t portals = 0;
	uint32_t topPortals = 0;  // portals with no parent: open at every distance
	uint32_t parts = 0;       // distinct parts the portals open
	// Per group that stands for portals: how many it has, and how many distinct parts they open. A merged node's portals count
	// for the page-less children group they share; in the voxel branch a node has its own.
	std::vector<uint32_t> portalsPerGroup;
	std::vector<uint32_t> partsPerGroup;
	// Groups with pages that no cluster refines into and no merged node owns: what is pinned today.
	uint32_t coarsestGroups = 0;
	uint32_t coarsestClusters = 0;
	uint32_t coarsestPages = 0;
	// Per page with clusters: the other pages holding clusters that refine into one of its groups. A page whose groups
	// have parents in several pages waits for all of them once residency is a page's.
	std::vector<uint32_t> dependenciesPerPage;
	uint32_t sharedPages = 0;       // pages with clusters of several groups
	uint32_t mixedParentPages = 0;  // of those, the ones whose groups have different parents
	uint32_t problems = 0;          // runs whose page the metadata does not name
};

PartsCounts CountParts(const CLodPartView& part);

}
