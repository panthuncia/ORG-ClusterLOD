#pragma once

// Header containing CLod-related types originally defined in
// BasicRenderer/Extensions/ShaderBuffers.h.  These types only depend on DirectXMath and the
// clusterlod.h header, so they can be consumed by headless code.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <DirectXMath.h>
#include "ThirdParty/meshoptimizer/clusterlod.h"
#include <ORGClusterLOD/Generated/CLodPageLayout.h> // the page records and constants (format/clod_page.format.jsonc)

namespace org::clod {

struct BoundingSphere {
	DirectX::XMFLOAT4 sphere;
};

// The page-relative byte offset of a cluster's host word in a triangle page whose attributeMask has CLOD_PAGE_ATTRIBUTE_HOST_WORDS,
// from the header fields every reader loads.
inline constexpr uint32_t CLodPageHostWordOffset(uint32_t descriptorOffset, uint32_t meshletCount, uint32_t meshletIndex)
{
	return descriptorOffset + meshletCount * static_cast<uint32_t>(sizeof(CLodMeshletDescriptor)) + meshletIndex * 4u;
}

// Runtime-filled entry mapping a group-local page index to where the page is in the pool.
struct GroupPageMapEntry
{
	uint32_t pageAddress = 0; // PagePool::GetPageAddress; 0: not mapped
	uint32_t state = 0;       // CLOD_PAGE_MAP_UNLOADABLE, else 0
	// Diagnostic ownership survives physical-page reuse and detects a draw
	// resolving another mesh's otherwise-valid page-map entry.
	uint32_t ownerMeshMetadataIndex = 0xFFFFFFFFu;
	uint32_t ownerPageMapBase = 0xFFFFFFFFu;
};
// GroupPageMapEntry::state of the first, unmapped entry of a group that streaming gave up loading (clodStructs.hlsli has the same value).
static constexpr uint32_t CLOD_PAGE_MAP_UNLOADABLE = 0xFFFFFFFFu;
// A word of a part's directory (in its root page, one for each entry): the address of a page that can be read, this for one that cannot be
// loaded, or 0 (clodStructs.hlsli has the same value). Entry 0 has none: the part record says where the root page is.
static constexpr uint32_t CLOD_DIRECTORY_UNLOADABLE = 0x80000000u;

// Retained for CPU-side streaming state tracking.
struct ClusterLODGroupChunk
{
	uint32_t groupVertexCount = 0;
	uint32_t meshletCount = 0;
	uint32_t meshletTrianglesByteCount = 0;
	uint32_t compressedPositionQuantExp = CLOD_POSITION_FORMAT_FLOAT3;
	uint32_t compressedFlags = 0;
};

// Cluster LOD data
// One entry per (group -> refinedGroup) edge.
// refinedGroup == -1 means "terminal meshlets" (original geometry)
// A segment references a contiguous run of meshlets within a single page.
struct ClusterLODGroupSegment
{
	int32_t  refinedGroup;              // group id to refine into, or -1
	uint32_t firstMeshletInPage;         // page-local start meshlet index
	uint32_t meshletCount;               // number of meshlets in this segment
	uint32_t pageIndex = 0;              // mesh-local page-map index
};

struct ClusterLODGroup
{
	clodBounds bounds; // 5 floats
	uint32_t firstMeshlet = 0;
	uint32_t meshletCount = 0;
	int32_t depth = 0;

	uint32_t firstGroupVertex = 0;
	uint32_t groupVertexCount = 0;
	uint32_t firstSegment = 0;    // offset into m_clodSegments
	uint32_t segmentCount = 0;    // number of ClusterLODGroupSegment entries for this group

	uint32_t terminalSegmentCount = 0;
	uint32_t flags = 0;         // Bit 0: IS_VOXEL_GROUP
	uint32_t pageMapBase = 0;   // first mesh-local page-map slot owned by this group
	uint32_t pageCount = 0;     // number of group-owned page-map slots / streamable pages
	int32_t  parentGroupId = -1; // mesh-local group index of the parent group (-1 for root)
	float maxParentError = 0.0f; // max error of any parent group that refines into this group
	float representationError = 0.0f; // voxel payload quality/diagnostic error; builder uses it to derive cut boundaries
	// A shared group of a forked DAG whose boundary differs in the voxel branch: the mesh-local index of the
	// CLOD_GROUP_FLAG_BRANCH_SHADOW record holding its voxel-branch bounds, parentGroupId and maxParentError. -1 otherwise.
	int32_t branchGroupId = -1;
};
static_assert(sizeof(ClusterLODGroup) == 80, "ClusterLODGroup is stored in caches");

static constexpr uint32_t CLOD_GROUP_FLAG_IS_VOXEL = 1u << 0;
// A link group: portals open from it, and it has no clusters and no pages. Clusters that refine into it stand for what its portals
// enter. It has no residency of its own: the clusters hide, and the portals open, when it is wanted and what the portals enter is in
// (ClusterLODPrebuiltData::portalEntryErrors); the portals only while the clusters' own group, its parent, is in too.
static constexpr uint32_t CLOD_GROUP_FLAG_HAS_PORTALS = 1u << 1;
// Drawn only while the next group is resident too, whose parent it is: the groups in a row up to the first without this flag replace
// the same clusters, which refine into that last one.
static constexpr uint32_t CLOD_GROUP_FLAG_USED_WITH_NEXT = 1u << 3;
// Forked DAGs (docs/merge_hierarchies.md, "Voxel forks"): a part whose coarse levels voxelize keeps both representations
// above the fork, sharing the levels below it. A view takes one branch: raster views with voxel output take the voxel
// branch, every other view the triangle branch. Untagged groups are in both.
static constexpr uint32_t CLOD_GROUP_FLAG_BRANCH_TRIANGLE = 1u << 4; // only in the triangle branch
static constexpr uint32_t CLOD_GROUP_FLAG_BRANCH_VOXEL = 1u << 5;    // only in the voxel branch
// Not a group: the voxel-branch boundary of the shared group whose branchGroupId names it. No segments, no pages, not in
// the traversal hierarchy.
static constexpr uint32_t CLOD_GROUP_FLAG_BRANCH_SHADOW = 1u << 6;
static constexpr uint32_t CLOD_GROUP_BRANCH_FLAGS = CLOD_GROUP_FLAG_BRANCH_TRIANGLE | CLOD_GROUP_FLAG_BRANCH_VOXEL | CLOD_GROUP_FLAG_BRANCH_SHADOW;
// Build diagnostics, read by no shader: which meshoptimizer path simplified this group into the clusters of the segments
// that refine into it (clodSimplifyMethod in clusterlod.h: 0 none, 1 regular, 2 permissive fallback, 3 sloppy fallback).
// Set only by the clusterlod builder; merge hierarchies and voxel builds leave it 0. Read it with ClusterLODGroupSimplifyMethod.
static constexpr uint32_t CLOD_GROUP_SIMPLIFY_METHOD_SHIFT = 7u;
static constexpr uint32_t CLOD_GROUP_SIMPLIFY_METHOD_MASK = 3u << CLOD_GROUP_SIMPLIFY_METHOD_SHIFT;
inline constexpr uint32_t ClusterLODGroupSimplifyMethod(uint32_t groupFlags)
{
	return (groupFlags & CLOD_GROUP_SIMPLIFY_METHOD_MASK) >> CLOD_GROUP_SIMPLIFY_METHOD_SHIFT;
}
// Build diagnostics, read by no shader: what simplification validation decided for this group (clodSimplifyValidation in
// clusterlod.h: 0 not validated, 1 first candidate accepted, 2 accepted after a rejection, 3 every candidate rejected, so the
// group is terminal). 0 unless ClusterLODBuilderSettings::simplifyValidation is on. Read it with ClusterLODGroupSimplifyValidation.
static constexpr uint32_t CLOD_GROUP_SIMPLIFY_VALIDATION_SHIFT = 9u;
static constexpr uint32_t CLOD_GROUP_SIMPLIFY_VALIDATION_MASK = 3u << CLOD_GROUP_SIMPLIFY_VALIDATION_SHIFT;
inline constexpr uint32_t ClusterLODGroupSimplifyValidation(uint32_t groupFlags)
{
	return (groupFlags & CLOD_GROUP_SIMPLIFY_VALIDATION_MASK) >> CLOD_GROUP_SIMPLIFY_VALIDATION_SHIFT;
}
// Build diagnostics, read by no shader: the clusters of the segments that refine into this group came from an update candidate
// with replacement vertices (clodGroup::simplify_replaced). 0 unless ClusterLODBuilderSettings::simplifyUpdate is on.
static constexpr uint32_t CLOD_GROUP_FLAG_SIMPLIFY_REPLACED = 1u << 11;
// It has a parent, but no cluster refines into it: until it is in, nothing is drawn for it.
static constexpr uint32_t CLOD_GROUP_FLAG_NO_STAND_IN = 1u << 12;
// A voxel group is one material: its part-local material slot (palette index before the portal's material base) is in
// the flags' top 16 bits. Triangle clusters name theirs in their descriptors.
static constexpr uint32_t CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT = 16u;
// Which branches a group belongs to, as CLOD_BRANCH_* bits.
static constexpr uint32_t CLOD_BRANCH_TRIANGLE = 1u;
static constexpr uint32_t CLOD_BRANCH_VOXEL = 2u;
static constexpr uint32_t CLOD_BRANCH_ALL = CLOD_BRANCH_TRIANGLE | CLOD_BRANCH_VOXEL;
inline constexpr uint32_t ClusterLODGroupBranches(uint32_t groupFlags)
{
	if ((groupFlags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u) return 0u;
	if ((groupFlags & CLOD_GROUP_FLAG_BRANCH_TRIANGLE) != 0u) return CLOD_BRANCH_TRIANGLE;
	if ((groupFlags & CLOD_GROUP_FLAG_BRANCH_VOXEL) != 0u) return CLOD_BRANCH_VOXEL;
	return CLOD_BRANCH_ALL;
}

static constexpr uint32_t CLOD_NODE_INTERNAL = 0u;
static constexpr uint32_t CLOD_NODE_VOXEL_LEAF = 1u;
static constexpr uint32_t CLOD_NODE_SEGMENT_LEAF = 2u;
static constexpr uint32_t CLOD_NODE_PORTAL = 3u;
static constexpr uint32_t CLOD_ASSEMBLY_TRANSFORM_SENTINEL = 0xFFFFFFFFu;
static constexpr uint32_t CLOD_ASSEMBLY_BONE_REMAP_SENTINEL = 0xFFFFFFFFu;
static constexpr uint32_t CLOD_ASSEMBLY_MAX_STACK_DEPTH = 8u;
// The stack depth of a portal whose part is not loaded: beyond the maximum, so that no traversal follows the portal.
static constexpr uint32_t CLOD_PORTAL_PART_NOT_LOADED = 0xFFFFFFFFu;
// A part portal (docs/merge_hierarchies.md): the instance opens a node of another registered mesh, the part, instead
// of a part library copied into this one. Before upload, targetNode is the node within the part and stackDepth
// the part's place in the root's external parts; the geometry store writes the part's global node and depth 1 once
// the part is registered, and CLOD_PORTAL_PART_NOT_LOADED until then.
static constexpr uint32_t CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL = 1u << 31;

struct ClusterLODAssemblyTransform
{
	DirectX::XMFLOAT4 row0 = { 1.0f, 0.0f, 0.0f, 0.0f };
	DirectX::XMFLOAT4 row1 = { 0.0f, 1.0f, 0.0f, 0.0f };
	DirectX::XMFLOAT4 row2 = { 0.0f, 0.0f, 1.0f, 0.0f };
};

// Whether the transform's 3x3 part, of this determinant, has no usable inverse. Relative to the rows' lengths, as
// CLodInvertAssemblyTransform (clodAssemblyTransforms.hlsli): a small scale is not a singular matrix.
inline bool AssemblyTransformIsSingular(const ClusterLODAssemblyTransform& transform, float determinant)
{
	const auto length = [](const DirectX::XMFLOAT4& row) { return std::sqrt(row.x * row.x + row.y * row.y + row.z * row.z); };
	return std::abs(determinant) <= 1.0e-6f * length(transform.row0) * length(transform.row1) * length(transform.row2);
}

// How much a linear map lengthens a vector at most, from the images of the three axes: the longest of them when they are orthogonal
// (a rotation of any scale), and never less than the true factor when they are not (shear). Bounds every radius and error it scales.
inline float LinearMapMaxScale(const DirectX::XMFLOAT3& x, const DirectX::XMFLOAT3& y, const DirectX::XMFLOAT3& z)
{
	const auto dot = [](const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) { return std::abs(a.x * b.x + a.y * b.y + a.z * b.z); };
	const float xy = dot(x, y), xz = dot(x, z), yz = dot(y, z);
	return std::sqrt((std::max)({ dot(x, x) + xy + xz, dot(y, y) + xy + yz, dot(z, z) + xz + yz }));
}

// The rows act on column vectors (p' = M p), so the axes' images are the columns.
inline float AssemblyTransformMaxScale(const ClusterLODAssemblyTransform& t)
{
	return LinearMapMaxScale({ t.row0.x, t.row1.x, t.row2.x }, { t.row0.y, t.row1.y, t.row2.y }, { t.row0.z, t.row1.z, t.row2.z });
}
static_assert(sizeof(ClusterLODAssemblyTransform) == 48, "ClusterLODAssemblyTransform must be 48 bytes");

struct ClusterLODAssemblyInstance
{
	uint32_t targetNode = 0;
	uint32_t transformIndex = CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
	uint32_t flags = 0;
	uint32_t stackDepth = 0;
};
static_assert(sizeof(ClusterLODAssemblyInstance) == 16, "ClusterLODAssemblyInstance must be 16 bytes");

struct ClusterLODAssemblyBoneRemap
{
	uint32_t remapIndexBase = CLOD_ASSEMBLY_BONE_REMAP_SENTINEL;
	uint32_t remapIndexCount = 0;
	uint32_t flags = 0;
	uint32_t reserved = 0;
};
static_assert(sizeof(ClusterLODAssemblyBoneRemap) == 16, "ClusterLODAssemblyBoneRemap must be 16 bytes");

} // namespace org::clod
