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

// What a merge needs to know of a part mesh before it takes geometry from it.
struct ClusterLODMergePartInfo
{
	bool valid = false;
	std::string reason;
	uint32_t topNode = 0;
	uint32_t traversalDepth = 0;
	DirectX::XMFLOAT4 lodSphere{ 0, 0, 0, 0 };
	float radius = 0.0f;             // the mesh's own size (its object bounds), for ClusterLODMergeEntryError
	bool hasVoxelBranch = false;     // a forked part (CLOD_GROUP_FLAG_BRANCH_*)
	uint64_t finestTriangles = 0;    // the part's full detail, in its own pages
	uint64_t contentHash = 0;        // of the pages of a part read from the cache: a merged mesh's links name them
	// Every error at which a cut of the mesh changes, ascending, in part space. A merged mesh's cuts also change with those of
	// the parts it opens, which are not here.
	std::vector<float> cutErrors;

	// The largest entry of cutErrors within maxError, 0 below them all. Cuts at both errors are the same, so callers share a cut
	// between items by this value.
	[[nodiscard]] float CutErrorWithin(float maxError) const;
};

// Not valid for skinned meshes (skinned: the host's mesh has a skeleton) and assemblies. A merged mesh (one that
// names external parts and takes its materials from them) is valid too, as an item to embed.
[[nodiscard]] ClusterLODMergePartInfo DescribeClusterLODMergePart(const org::clod::CLodMeshAsset& mesh, bool skinned);
[[nodiscard]] ClusterLODMergePartInfo DescribeClusterLODMergePart(const ClusterLODPrebuiltData& mesh, bool skinned);

// A cut of a part, as the geometry of a merge item, in part space.
struct ClusterLODMergeCut
{
	bool valid = false;
	std::string reason;
	// Its error is the cut's: the largest of the levels in it. In the voxel branch of a forked part (CLOD_BRANCH_VOXEL) the
	// triangles are those the cut's voxels were made from, where the cut has voxels.
	ClusterLODMergeGeometry geometry;
};

// A cut of the part a merged mesh's portal opens, by portal (ClusterLODAssemblyInstance::stackDepth), branch and largest error
// in that part's space. Null, or an invalid cut with its reason, when the part is missing.
using ClusterLODPortalPartCut = std::function<std::shared_ptr<const ClusterLODMergeCut>(uint32_t portal, uint32_t branch, float maxError)>;

// The coarsest cut of the mesh's CLOD_BRANCH_* branch whose error is at most maxError, as a renderer asking for that error
// everywhere would draw it: every cluster whose error is within it and whose group's replacement is not. A finer group has several
// parents, so nothing smaller than such a cut is a valid stand-in. An infinite maxError gives the coarsest clusters. Reads their pages
// from the mesh's CLod cache (or the cache pack). A merged mesh's portals and embedded meshes that are open at the cut draw
// theirs (from portalPart, and from its own pages).
[[nodiscard]] ClusterLODMergeCut ExtractClusterLODMergeCut(
	const org::clod::CLodMeshAsset& mesh, uint32_t branch, float maxError, const ClusterLODPortalPartCut& portalPart);
// The same of a mesh that was just built, from its pages in memory.
[[nodiscard]] ClusterLODMergeCut ExtractClusterLODMergeCut(const ClusterLODPrebuildArtifacts& mesh, uint32_t branch, float maxError);

// A placement of a part in an assembly.
struct ClusterLODAssemblyInstanceSpec
{
	uint32_t partIndex = 0;
	uint32_t rootNode = 0; // of the part, where it is entered
	ClusterLODAssemblyTransform transform{};
	uint32_t flags = 0;
	uint32_t materialBase = 0; // the palette index of the part's material slot 0
	std::vector<uint32_t> boneRemapIndices; // a skinned part's bones as joints of the assembly's skeleton in slot skinBase; empty: it stays open
	uint32_t skinBase = 0;
	bool keepOpen = false;                  // at every distance: no merged node stands for it
};

// For an assembly's build. It is one mesh and not thousands of regions, so its voxels are traced with as many rays as its parts', those of its
// coarse nodes with up to eight times as many.
[[nodiscard]] inline ClusterLODMergeSettings ClusterLODAssemblySettings()
{
	ClusterLODMergeSettings settings;
	settings.voxelRaysPerCell = 64u;
	settings.voxelMergeBytes = 48.0f; // an asset can be placed any number of times, and its placements share the bytes
	settings.nodeVoxelSourceTriangles = 3'000'000; // foliage thinned to less than a third or so covers more than it did
	settings.nodeBoneLimit = CLOD_NODE_BONE_LIMIT_HARD_MAX; // a node over many placements has the bones of all
	return settings;
}

// One mesh of placed parts (a USD assembly) with a palette of ClusterLODMergeSettings::materialSlotCount materials, which its host gives: the
// parts' entries know no material. It is a merge hierarchy (ClusterLODMergeSettings::assembly) whose parts are entries of the CLod cache that it names. Several assemblies can name one part, which
// cannot be an assembly itself. nodeCount and content of the names are filled in from the entries. Throws when an entry cannot be read.
// Placements whose part cannot merge stay open at every distance: assemblies, meshes without normals, and, unless the settings give the
// skeletons (ClusterLODMergeSettings::skeletons), skinned ones. So do all when the file would have too many groups
// for its merged clusters to name.
[[nodiscard]] ClusterLODPrebuildArtifacts BuildClusterLODAssembly(std::span<const ClusterLODExternalPart> parts,
	std::span<const ClusterLODAssemblyInstanceSpec> instances, ClusterLODMergeSettings settings = ClusterLODAssemblySettings(), ClusterLODMergeStats* stats = nullptr);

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

// A merged mesh with all of its pages, read from its cache entry, for a merge that embeds it.
[[nodiscard]] bool LoadClusterLODMergeEmbeddedMesh(const ClusterLODCacheSource& source, ClusterLODMergeEmbeddedMesh& out, std::string* outReason = nullptr);

} // namespace org::clod
