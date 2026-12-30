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
	uint32_t openedPortals = 0;
	uint64_t groups = 0;           // wanted, so in memory
	uint64_t pages = 0;            // of the wanted groups
	uint64_t pageBytes = 0;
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

	ViewCost Measure(const DirectX::XMFLOAT3& eye, float pixelWorld, float threshold, bool checkEdges, uint32_t skippedGroupFlags = 0u) const;
	const std::vector<std::string>& Problems() const { return m_problems; }

private:
	struct Opened {
		std::unique_ptr<CachedMesh> owned;
		const CachedMesh* mesh = nullptr;
		std::vector<uint32_t> segmentTriangles;
	};
	static void CountTriangles(Opened& part);

	std::vector<Opened> m_parts; // the root first, then its external parts
	std::vector<std::string> m_problems;
};

}
