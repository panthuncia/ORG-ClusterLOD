#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "Core/CachedMesh.h"

// What a part's cache entry holds, whatever pages it is packed into: two entries with equal digests draw the same clusters at the
// same errors. Page numbers and offsets, node numbers and build hashes are not part of it.
namespace org::clod::eval {

struct GroupDigest {
	uint64_t record = 0;   // bounds, errors, kind, slot, parents
	uint64_t clusters = 0; // what its clusters hold as decoded, and which group each refines into; in any order
	uint32_t clusterCount = 0;
	uint64_t primitives = 0; // triangles, or voxel cubes
};

struct PartDigest {
	std::string key; // source, prim and subset
	std::vector<GroupDigest> groups;
	uint32_t nodes = 0;
	uint32_t portals = 0;
	uint64_t part = 0;      // bounds, material slots, vertex format and the parts it names
	uint64_t leaves = 0;    // the leaves of each group taken together, which a group's division among pages does not change
	uint64_t fields = 0;    // part, without the bounds: those are made from the hierarchy's
	DirectX::XMFLOAT4 bounds{};
	uint64_t hierarchy = 0; // spheres, errors, bones and leaves from every top node down
	std::string depths;                  // of groups and of traversal
	std::vector<std::string> references; // the keys of the parts it names
	uint64_t portalHash = 0; // what each portal opens, its transform, errors, material base and bone remap

	uint64_t Groups() const;
	uint64_t Clusters() const;
};

// None, with the reason, when a run or page cannot be read.
std::optional<PartDigest> DigestPart(const CachedMesh& mesh, std::string& outError);

}
