#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <DirectXMath.h>

#include "Core/CachedMesh.h"

namespace org::clod::eval {

struct RayCutsPlace {
	float x = 0.0f, y = 0.0f, z = 0.0f, turn = 0.0f; // degrees about y
};

struct RayCutsCamera {
	DirectX::XMFLOAT3 eye{};
	float yaw = 0.0f, pitch = 0.0f; // degrees; yaw 0 looks along -z
	float width = 2560.0f, height = 1600.0f, fieldOfView = 60.0f, threshold = 1.0f, zNear = 0.1f;
};

// What the ray tracing view lists for copies of a mesh, with everything in memory: every cluster of every placement's cut, and with
// placements sharing a cut as culling does it (computeCulling.hlsl CLodRtTakeCutWithoutTraversal).
struct RayCuts {
	uint64_t rows = 0;             // placements and draws with clusters: TLAS rows
	uint64_t walkedClusters = 0;   // the list without sharing
	uint64_t sharedClusters = 0;   // the list with it
	uint64_t ownClusters = 0;      // of them, the draws' own
	uint64_t distinctClusters = 0; // of cuts that differ: what the BLASes hold
	uint64_t distinctCuts = 0;
	uint64_t providers = 0;        // placements walked for all of their cut
	uint64_t takers = 0;           // not walked
	uint64_t straddlingError = 0;  // walked: an error lies within the part's distances
	uint64_t straddlingView = 0;   // walked: partly within the view
	uint64_t straddlingClusters = 0;
	uint64_t standInPortals = 0;   // opened although no error says so, as voxels stand for the part
	// With the groups whose errors lie within a placement's distances asked one by one: the key says which of them are wanted.
	uint64_t askedClusters = 0;    // the list
	uint64_t askedWalked = 0;      // placements walked although another has their cut, or may have: their groups do not fit in a key
	uint64_t askedGroups = 0;      // groups asked, of all placements
	uint64_t askedMost = 0;        // of one
	uint64_t askedDiffering = 0;   // has to be 0
	uint64_t spans[5]{};           // placements whose key spans 0, up to 8, 16, 32 and more groups
	uint64_t differing = 0;        // takers whose cut is not the provider's: has to be 0
	uint64_t storedRows = 0;       // what the store writes for all parts (CLodCutGroups.h)
	uint64_t storedWrong = 0;      // parts whose rows are not their groups: has to be 0
	uint64_t unreached = 0;        // wanted groups behind a node that the walk leaves closed
};

class RayCutsMeasurer {
public:
	// Of a mesh and the parts it opens. The mesh has to outlive this.
	explicit RayCutsMeasurer(const CachedMesh& root);
	~RayCutsMeasurer();
	RayCuts Measure(const std::vector<RayCutsPlace>& places, const RayCutsCamera& camera) const;
	const std::vector<std::string>& Problems() const { return m_problems; }

private:
	struct Part;
	std::vector<std::unique_ptr<Part>> m_parts; // the mesh first
	std::vector<std::string> m_problems;
};

}
