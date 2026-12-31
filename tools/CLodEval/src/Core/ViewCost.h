#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <DirectXMath.h>

#include "Core/CachedMesh.h"

namespace org::clod::eval {

// What a part draws from a point, with everything in memory and nothing culled: every cluster whose level is good enough there and
// whose coarser level is not, through its portals into the parts they open.
struct ViewCost {
	uint64_t triangles = 0;
	uint64_t clusters = 0;
	uint64_t mergedTriangles = 0;  // of them, the part's own; the rest are its parts'
	uint64_t mergedClusters = 0;
	uint64_t mergedInnerNodes = 0;
	uint32_t openedPortals = 0;
	uint64_t groups = 0;           // wanted, so in memory
	uint64_t pages = 0;            // of the wanted groups
	uint64_t pageBytes = 0;
	uint64_t cubes = 0;            // of the drawn voxel clusters
	uint64_t voxels = 0;
	// What culling visits for it, by the walk's rules (computeCulling.hlsl): the hierarchy's levels and links, without frustum or occlusion.
	uint64_t innerNodes = 0;
	uint32_t nodeLevels = 0;       // that they are visited in, one dispatch after the other; at most, for the parts of a merged one
	uint64_t emptyNodes = 0;       // of them, those with nothing to list below them
	uint64_t replacedNodes = 0;    // of them, those that listed nothing but leaves that are hidden
	uint64_t leaves = 0;           // listed
	uint64_t hiddenLeaves = 0;     // of them, those whose clusters all give way to finer ones
	uint64_t looked = 0;           // children an inner node read
	// With checkEdges: edges only one drawn triangle has although terrain-like surface lies on both sides of them, in the ground
	// plane (x, z). A closed surface has none; cracks between levels, and overlapping pieces, show here.
	uint64_t openEdges = 0;
	double openEdgeLength = 0.0;
	std::vector<DirectX::XMFLOAT3> openEdgeSamples; // a few midpoints
};

// The world size a pixel covers at distance d is d * pixelWorld; a level is good enough when its error is within `threshold` pixels.
// A merged part's parts are opened from the cache tree it is in.
class ViewCostMeasurer {
public:
	ViewCostMeasurer(const CachedMesh& root);

	ViewCost Measure(const DirectX::XMFLOAT3& eye, float pixelWorld, float threshold, bool checkEdges, uint32_t branch = CLOD_BRANCH_ALL) const;
	const std::vector<std::string>& Problems() const { return m_problems; }

private:
	struct Opened {
		std::unique_ptr<CachedMesh> owned;
		const CachedMesh* mesh = nullptr;
		std::vector<uint32_t> segmentTriangles, segmentCubes, segmentVoxels;
		std::vector<ClusterLODNode> nodes;
		std::vector<uint8_t> nodeBranches; // of all that is below a node
	};
	static void CountContents(Opened& part);
	static void ReadNodes(Opened& part);

	std::vector<Opened> m_parts; // the root first, then its external parts
	std::vector<std::string> m_problems;
};

}
