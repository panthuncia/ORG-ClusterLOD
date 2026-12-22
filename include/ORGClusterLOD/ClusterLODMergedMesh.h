#pragma once

// Merged meshes: CLod meshes whose part portals open parts that other meshes hold (merge hierarchies,
// ClusterLODMergeHierarchy.h builds them).
//
// A merged mesh is an ordinary CLod mesh. Its cache names what its portals open (ClusterLODPrebuiltData::externalParts) and
// which part's material each palette slot takes (paletteParts). This file reads what a mesh contributes to a merge, checks
// the parts a host resolved against a merged mesh's table, and loads a merged mesh to embed in another. It works on CLod's
// mesh assets; the host keeps the meshes, their materials and the addresses in the table.

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include <directxmath.h>

#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>

namespace org::clod {

// What a part mesh contributes to a merge: its coarsest triangles (its top triangle groups), in part space.
struct ClusterLODMergePartGeometry
{
	bool valid = false;
	std::string reason;
	ClusterLODMergeGeometry geometry;
	// A forked part (CLOD_GROUP_FLAG_BRANCH_*): what its voxels were made from, the shared triangles at the fork, with the
	// error at which the part switches to voxels (voxelSource.error). Empty when the part has no voxel branch.
	ClusterLODMergeGeometry voxelSource;
	bool hasVoxelBranch = false;
	uint32_t rootNode = 0;
	uint32_t traversalDepth = 0;
	DirectX::XMFLOAT4 lodSphere{ 0, 0, 0, 0 };
	// The part's full-detail triangles, estimated: its finest (depth 0) triangle meshlets times the triangles per meshlet
	// of the coarse groups read above, so that only the coarse pages are read. Exact when the finest groups are the top.
	uint64_t finestTriangles = 0;
};

// The geometry of the part a merged mesh's portal opens, by portal (ClusterLODAssemblyInstance::stackDepth). Null, or an
// invalid geometry with its reason, when the part is missing.
using ClusterLODPortalPartGeometry = std::function<std::shared_ptr<const ClusterLODMergePartGeometry>(uint32_t portal)>;

// Reads the mesh's coarse pages from its CLod cache (or the cache pack). Not valid for skinned meshes (skinned: the host's
// mesh has a skeleton) and part-library assemblies. A merged mesh (one that names external parts) is valid too, as an item
// to embed: its coarsest is its top groups and, at its top, what its portals open at their coarsest (from portalPart) and
// what embedded meshes draw at theirs.
[[nodiscard]] ClusterLODMergePartGeometry ExtractClusterLODMergePartGeometry(
	const org::clod::CLodMeshAsset& mesh, bool skinned, const ClusterLODPortalPartGeometry& portalPart);

// The cache identity and node count of a part as a merged mesh's table records it. The host address (asset key, variant,
// part and mesh) is the caller's to fill in.
[[nodiscard]] ClusterLODExternalPart DescribeClusterLODExternalPart(const org::clod::CLodMeshAsset& part);

// Empty when the mesh is the part the table names; otherwise why not (it was rebuilt, or is another mesh).
[[nodiscard]] std::string ClusterLODExternalPartMismatch(const ClusterLODExternalPart& expected, const org::clod::CLodMeshAsset& part);

// Empty when the parts (in externalParts order) are the ones a merged mesh's cache names and its palette can take their
// materials (partHasMaterial: whether the host's part i has one); otherwise why not. A host then builds the mesh from
// prebuiltData, with palette slot s drawing with part paletteParts[s]'s material.
[[nodiscard]] std::string ValidateClusterLODMergedMeshParts(const ClusterLODPrebuiltData& prebuiltData,
	std::span<const org::clod::CLodMeshAsset* const> parts, const std::function<bool(std::size_t part)>& partHasMaterial);

// A merged mesh's cache data with all of its pages read (from the cache or the pack), for a merge that embeds it.
[[nodiscard]] bool LoadClusterLODMergeEmbeddedMesh(ClusterLODPrebuiltData data, ClusterLODMergeEmbeddedMesh& out, std::string* outReason = nullptr);

} // namespace org::clod
