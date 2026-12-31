#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "Core/CachedMesh.h"

// What parts have in common, for SARP's scripts/clod_sharing.py: a cluster by what it draws, whatever part, page or level it is in.
namespace org::clod::eval {

// One cluster, as sharing-census writes it.
struct SharedClusterRow {
	uint64_t content = 0; // positions, attributes and triangles, or voxels. Not what it refines into, its material slot or its bounds
	uint64_t shape = 0;   // positions and triangles only
	uint32_t part = 0;    // the part's row
	uint32_t bytes = 0;   // its share of its page's bytes, headers and sections included
	float error = 0.0f;   // its group's, in the part's space
	uint32_t flags = 0;   // kShared*, and above kSharedFilePartShift the part of the file it is in, plus one
};
static_assert(sizeof(SharedClusterRow) == 32);

inline constexpr uint32_t kSharedVoxel = 1u;
inline constexpr uint32_t kSharedBase = 2u;     // in a page of the part's base
inline constexpr uint32_t kSharedTerminal = 4u; // refines into nothing
inline constexpr uint32_t kSharedFilePartShift = 8u;

struct SharingRow {
	std::string name;                // the cache source and the build
	uint64_t contentHash = 0;        // of all pages
	uint64_t pageBytes = 0, poolBytes = 0, basePoolBytes = 0; // pool: in page sizes of powers of two
	uint32_t pages = 0, groups = 0;
	uint32_t portals = 0;            // into other parts
	uint32_t portalsAlone = 0;       // of all portals: no clusters stand for what they open
	uint32_t filePortals = 0;        // into parts of the file
	uint32_t copies = 0;             // instances of embedded merged meshes
	uint32_t transforms = 0;
	uint32_t fileParts = 0;
	uint32_t traversalDepth = 0;
	bool skinned = false;
	std::vector<std::string> references;     // the names of the parts its portals open
	std::vector<uint32_t> referencePortals;  // and how many portals each has
	std::vector<SharedClusterRow> clusters;
	std::vector<uint32_t> pageSizes;         // bytes; the top bit is set for a page of the base
};

std::optional<SharingRow> CountSharing(const CachedMesh& mesh, uint32_t part, std::string& outError);

}
