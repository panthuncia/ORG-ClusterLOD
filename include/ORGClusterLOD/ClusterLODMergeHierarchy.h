#pragma once

// Merge hierarchies (docs/merge_hierarchies.md): many placed parts become one hierarchy root.
//
// Nearby items merge into nodes whose geometry is their children's, simplified together. An item starts from a cut of its part
// that is accurate for the item's size (ClusterLODMergeEntryError), not from the part's coarsest level, which may be crushed;
// nodes merge again, up to the root. A node's clusters refine into the child they come from, each child by itself. A leaf is a part
// portal: when the cut passes it, traversal opens the part (a registered mesh, never copied) through the item's
// transform, and the part's own hierarchy takes over. The builder knows nothing about where items come from or how
// they were grouped into a region.
//
// Voxel forks: an item whose part forks (CLOD_GROUP_FLAG_BRANCH_*) has a second representation for raster views with
// voxel output. The hierarchy is then built twice, into one root: a triangle branch from every item's triangles, and a
// voxel branch in which such items are voxels. A voxel-branch node voxelizes its voxel children together, beside the
// triangles of the others, so a stand of foliage becomes one voxel group at distance. Those children refine together.
//
// Assemblies (ClusterLODMergeSettings::assembly; BuildClusterLODAssembly in ClusterLODMergedMesh.h): one mesh of placed parts, whether they
// merge or not. Its items can rename their part's bones. They merge when the settings have their skeleton (ClusterLODMergeSettings::skeletons): a
// node's vertices and voxel cubes then name the bones of the items they come from. Items of different skeletons do not merge with each other.
//
// Nesting: an item may be a merged mesh (one this builder made). A portal cannot open it, because a portal replaces the
// traversal's assembly transform instead of composing with it, so the root embeds it instead (flattens it): its groups,
// nodes and pages are copied into the root and reached through a non-portal instance under the item's transform, its
// portals' transforms are composed with that transform, its palette is appended to the root's, and the parts it opens
// join the root's external parts. Every portal still opens a leaf part, one level deep, and the forked branches of the
// embedded mesh are copied as they are.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <vector>

#include <directxmath.h>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod {

// The bones that move a vertex, by index in its geometry's skeleton. The weights sum to 1, or are all 0 for a vertex that no bone moves.
struct ClusterLODMergeInfluences
{
	std::array<uint32_t, 8> joints{};
	std::array<float, 8> weights{};
};

// A joint of the merged mesh's skeleton, for items with bones that merge.
struct ClusterLODMergeJoint
{
	uint32_t parent = UINT32_MAX;
	DirectX::XMFLOAT3 pivot{ 0, 0, 0 }; // its place in the bind pose, in hierarchy space
};

// What a portal into a part draws where only a coarser error is asked of it.
struct ClusterLODMergePartCut
{
	float error = 0.0f;               // in part space
	uint32_t clusters = 0;
	uint32_t primitives = 0;          // triangles and voxel cubes
	std::vector<uint32_t> entryPages; // as ClusterLODMergeGeometry::entryPages
};

// An item's geometry: a cut of its part (ExtractClusterLODMergeCut), in part space.
struct ClusterLODMergeGeometry
{
	std::vector<DirectX::XMFLOAT3> positions;
	std::vector<DirectX::XMFLOAT3> normals;
	std::vector<DirectX::XMFLOAT2> uvs;    // UV set 0; empty means zeros
	uint32_t moreUvSets = 0;
	std::vector<DirectX::XMFLOAT2> moreUvs; // the further sets, by vertex, then set
	std::vector<DirectX::XMFLOAT3> colors; // empty means white
	std::vector<uint32_t> indices;
	std::vector<uint16_t> triangleSlots;   // part-local material slot per triangle; empty means slot 0
	std::vector<ClusterLODMergeInfluences> influences; // empty: no bone moves it
	float error = 0.0f;                    // these triangles' error against the part's finest, in part space
	std::vector<uint32_t> entryPages;      // what a portal that enters the part at this error waits for: pages by their place in the part's index. Empty: one, say
	// This cut and the part's coarser ones, by rising error, each a fair step coarser than the one before. Empty: only this one is known.
	std::vector<ClusterLODMergePartCut> cuts;
};

struct ClusterLODMergeItem
{
	uint32_t geometry = 0;           // into the geometries span
	uint32_t part = 0;               // into the root's external parts
	uint32_t partNode = 0;           // the part-local node the portal opens: its root, or an inner part root
	uint32_t partTraversalDepth = 0; // traversal levels below partNode
	DirectX::XMFLOAT4X4 partToHierarchy = {}; // row-vector: p_hierarchy = p_part * M
	DirectX::XMFLOAT4 partLodSphere = {};      // part-space LOD sphere of what the portal opens
	uint32_t materialBase = 0;       // root palette index of the part's slot 0
	uint32_t flags = 0;              // added to the portal's ClusterLODAssemblyInstance::flags
	// A forked part's voxel branch: its cut (into the geometries span, ClusterLODMergeVoxelEntryError). The triangles are those the cut's voxels were made from, and
	// the error is the cut's. UINT32_MAX: the part has no voxel branch.
	uint32_t voxelGeometry = UINT32_MAX;
	// Into ClusterLODMergeSettings::embeddedMeshes: the item is that merged mesh, embedded rather than opened. Its
	// geometry is a cut of the merged mesh; `part` is unused, and the builder
	// assigns materialBase (where the merged mesh's palette lands in the root's).
	uint32_t embeddedMesh = UINT32_MAX;
	// The item never merges: its portal is open at every distance, and it needs no geometry. For what the nodes cannot stand for.
	uint32_t keepOpen = 0;
	uint32_t boneRemap = UINT32_MAX; // into ClusterLODMergeSettings::boneRemaps; UINT32_MAX: the part's bones are the mesh's
	uint32_t skinBase = 0; // which of ClusterLODMergeSettings::skeletons moves it; 0 for a rigid part
};

// A merged mesh items embed: its cache data, with its external parts and palette, and every one of its pages.
struct ClusterLODMergeEmbeddedMesh
{
	ClusterLODPrebuiltData data;
	std::vector<std::vector<std::byte>> meshPageBlobs; // in mesh page order
};

// What a node draws, for a study of its error (ClusterLODMergeSettings::onNode). The spans live during the call.
struct ClusterLODMergeNodeView
{
	struct Triangles
	{
		std::vector<DirectX::XMFLOAT3> positions;
		std::vector<ClusterLODMergeInfluences> influences; // by position, or empty
		std::vector<uint32_t> indices;
	};
	uint32_t level = 0;
	float error = 0.0f;
	bool voxelBranch = false;
	Triangles node;
	Triangles items; // what the items below it start from: its own geometry before any merge
	struct Voxels
	{
		const VoxelGroupPayload* payload = nullptr;
		uint32_t cubes = 0;
	};
	std::vector<Voxels> voxels;
};

// The most clusters a group of a merge hierarchy may hold, all nodes of a member set together: what a cluster acceleration structure
// group can (CLOD_RT_CACHE_MAX_GROUP_CLUSTERS). A grouping with more is split.
inline constexpr uint32_t kMergeGroupMaxClusters = 512;

// One width of the voxel branch's nodes.
struct ClusterLODMergeVoxelLevel
{
	float width = 0.0f;
	uint32_t entities = 0;  // items and nodes that could merge at it
	uint32_t regions = 0;   // that they make
	uint32_t traced = 0;    // of those, the ones that could have paid
	uint32_t nodes = 0;     // of those, the ones that did
	uint32_t sets = 0;      // of the nodes: what refines apart
	uint32_t clusters = 0;
	uint32_t clustersAtBoneLimit = 0; // ended by nodeBoneLimit
	uint64_t cubes = 0;
	uint64_t bytes = 0;
	double seconds = 0.0; // to make it
};

struct ClusterLODMergeSettings
{
	uint32_t fanout = 8;              // children per node
	uint32_t nodeTriangleBudget = 1024;
	uint32_t rootMaxGroups = 1;       // the root may hold this many nodes' worth of triangles
	uint32_t maxLevels = 16;
	float errorGrowth = 2.0f;         // a level merges what is within this factor of its smallest error
	float weldRelativeTolerance = 0.25f; // weld positions within this fraction of a node's target error
	uint32_t materialSlotCount = 1;   // the root palette's size
	// What the merged mesh references, copied into its metadata (ClusterLODPrebuiltData::externalParts, paletteParts):
	// the part each item ordinal names, and the part whose material each palette slot takes. When given, every item's
	// part must be in range and the palette must have materialSlotCount slots, or none in an assembly: its host gives the material. Embedded
	// meshes append to both, so the root's tables (and its materialSlotCount) can be larger than these; with only embedded items, both may be
	// empty.
	std::vector<ClusterLODExternalPart> externalParts;
	std::vector<uint32_t> paletteParts;
	// By palette slot, a number for its material; empty when all differ. A palette can name a material many times (an assembly's has a
	// range of slots for each list of materials its parts have). Merged nodes draw all of a material with the first slot that has it: every
	// slot of a node is voxel groups, clusters and leaves of its own. Not copied.
	std::span<const uint32_t> slotMaterials;
	// What each palette slot's material lets through: a node's voxels are made from the rest. Slots past the end, and those of embedded
	// meshes, let nothing through. Not copied.
	std::span<const VoxelCoverageMaterial> slotCoverage;
	// The merged meshes items embed (ClusterLODMergeItem::embeddedMesh). Not copied: they must outlive the build.
	std::span<const ClusterLODMergeEmbeddedMesh> embeddedMeshes;
	// One mesh of all items: built also when nothing merges, and of a single item.
	bool assembly = false;
	std::span<const std::span<const uint32_t>> boneRemaps; // by ClusterLODMergeItem::boneRemap: the part's bones as joints of the item's skeleton
	uint32_t nodeBoneLimit = CLOD_NODE_BONE_LIMIT_DEFAULT;
	uint32_t traversalNodeWidth = 8;
	// The entry level: an item starts from the coarsest cut of its part whose error is within this share of the item's own radius
	// (ClusterLODMergeEntryError, which callers ask for each item). Infinity starts from the coarsest clusters.
	float entryErrorRadiusFraction = 0.3f;
	// No node is built with an error over this: the coarsest cut a renderer will ask of the hierarchy. What cannot merge
	// under it stays at the top: nodes that draw from afar, and portals that are open at every distance. Infinity
	// merges up to one root, at rootMaxGroups times the budget.
	float maxNodeError = std::numeric_limits<float>::infinity();
	// A node the budget would take over maxNodeError may spend up to this many budgets of triangles to stay under it.
	uint32_t capBudgetFactor = 4;
	// A node draws while E(N) <= cut < E(parent). A child node whose parent's error is less than this factor above its
	// own would hardly ever draw, so it is dissolved: its children move up to the parent and it is not built.
	float minNodeDrawWindow = 1.2f;
	// A level takes at least a full fanout of the smallest entities, but never ones over errorGrowth^this times the
	// smallest: siblings switch together, so the finest is opened early by that factor.
	float maxSiblingSpreadLevels = 3.0f;
	// Voxel branch: whether nodes voxelize their voxel children (false: voxel items stay portals there).
	bool voxelNodes = true;
	// The items are pieces of one surface that meet at shared vertices: bit-equal positions, in hierarchy space, in every cut of
	// both (ClusterLODBuilderSettings::lockExteriorEdges). A node keeps those it shares with an item outside it, so neighbours
	// meet exactly at any pair of levels, and simplifies across those only its own items share. Its budget grows by one triangle
	// for each vertex kept. Nothing is welded, so such vertices stay where they are. Triangles only.
	bool sharedItemBorders = false;
	// A node of voxels covers a sphere of at most this many voxels in radius. At a pixel a voxel (1080 lines, 60 degrees) it is drawn from 935
	// voxels on, so its far side is then at most 1.4 times as far as its near one, a step from one width to the next: one width does for all.
	float voxelRegionRadius = 200.0f;
	// Whether it replaces its children (VoxelMergePays), by what they and it cost to draw, in cubes: one a cube or triangle, and these a cluster
	// and a leaf of the traversal. It must cost less by the factor, and take no more bytes than the last for each cube saved, on top of half of
	// what its children take: all placements of a part share the part's pages, but no two share a merged node's, so the first merge of
	// a place has to earn them. A coarser one over it adds little. The bytes are there once, and every placement of the mesh saves the cubes: how
	// often it is placed is not known here, so who builds it says what a saved cube is worth. The default is for a mesh that is placed once.
	float voxelClusterCost = 64.0f;
	float voxelLeafCost = 64.0f;
	float voxelMergeGain = 1.25f;
	float voxelMergeBytes = 16.0f;
	// The voxels of a cube follow one bone, its heaviest, if the skeleton's stand-in poses (MergeSkeleton) put them within this many voxels of
	// where their own bone does. The others make another cube of that place. The skeletons do not say how far their joints turn, so the poses
	// are an assumption: they decide how closely a cube follows its branches, and never a bound. 0: a cube for each bone. They turn a joint by
	// 0.25 rad, much more than wind does: a pine's voxels that all follow the heaviest bone of their cube stray by less than one in a strong wind.
	float voxelBoneStray = 2.0f;
	// A cube of fewer voxels than this is not drawn, unless one closes a surface; the next ones along the curve take over what it covers.
	uint32_t voxelCellsPerCube = 4;
	uint32_t voxelRaysPerCell = 8;
	// The most source triangles a node's voxels are made from; more are thinned out. That is about a hundred for each cell of a usual node
	// of voxels. All the triangles of a tree would take tens of gigabytes.
	uint32_t nodeVoxelSourceTriangles = 1'000'000;
	// Child nodes with few clusters refine together, as one member set, up to this many clusters: every set is a group to visit,
	// request and load.
	uint32_t memberSetClusters = 64;
	// The mesh's skeletons, which boneRemaps name. Items with bones merge only when they are given.
	std::span<const std::span<const ClusterLODMergeJoint>> skeletons;
	std::function<void(const ClusterLODMergeNodeView&)> onNode; // called for every node that is built
	std::vector<ClusterLODMergeVoxelLevel>* voxelLevels = nullptr; // the levels of voxels are added here, by width, over all skeletons
};

struct ClusterLODMergeStats
{
	uint32_t items = 0;
	uint32_t nodes = 0;
	uint32_t levels = 0;
	uint64_t inputTriangles = 0;  // the items' cuts
	uint64_t nodeTriangles = 0;   // all nodes' geometry
	uint32_t rootTriangles = 0;
	float rootError = 0.0f;
	uint32_t sloppyNodes = 0;     // nodes that needed the sloppy fallback to reach their budget
	uint32_t topNodes = 0;        // nodes with no parent: drawn from afar
	uint32_t topPortals = 0;      // portals with no parent: open at every distance
	uint32_t skinnedNodes = 0;    // nodes that bones move
	uint32_t skeletons = 0;       // that move items: each has a hierarchy of its own nodes
	uint32_t boneOverflowNodes = 0; // traversal nodes with more bones than nodeBoneLimit: culled by coarse bounds
	uint32_t linkSplitNodes = 0;    // groupings that would have waited for more pages than a link can name (CLOD_LINK_MAX_TARGETS)
	uint32_t foldedNodes = 0;     // nodes that keep their children's exact triangles, with no portals under them
	uint32_t foldedItems = 0;     // items inside folded nodes: no portal
	uint32_t rejectedNodes = 0;   // groupings whose node would have been over maxNodeError
	uint32_t dissolvedNodes = 0;  // nodes whose parent switched too close to them (minNodeDrawWindow)
	uint64_t nodeClusters = 0;    // of nodeTriangles
	uint32_t memberSets = 0;      // of all nodes: what refines apart from the rest
	uint32_t setsWithoutStandIn = 0; // both branches: member sets none of whose triangles are left in their node
	uint32_t passThroughNodes = 0;   // both branches: nodes over items alone, beside other nodes of a member set
	// Voxel forks. The counts above are the triangle branch's; these are the voxel branch's.
	uint32_t voxelItems = 0;            // items with a voxel branch
	uint32_t voxelBranchNodes = 0;      // nodes of the voxel branch
	uint32_t voxelNodes = 0;            // voxel-branch nodes with voxel groups
	uint32_t thinnedVoxelNodes = 0;     // of those, the ones over nodeVoxelSourceTriangles
	uint64_t voxelCubes = 0;
	uint64_t voxelBranchNodeTriangles = 0;
	uint32_t voxelBranchTopPortals = 0;
	uint32_t voxelBranchTops = 0;       // nodes and portals of the voxel branch with no parent
	// Nesting: items that embed a merged mesh (and still draw through it: an embedded item inside a folded node is not
	// copied), and the groups those copies added.
	uint32_t embeddedItems = 0;
	uint32_t embeddedGroups = 0;
	uint64_t keptBorderVertices = 0; // sharedItemBorders: over all nodes
};

// The largest error, in part space, of the cut an item should start from: entryErrorRadiusFraction of the placement's own radius,
// and at most half of maxNodeError, so that a node over it (errorGrowth above) can still stay under the cap. partRadius is the part's
// (ClusterLODMergePartInfo::radius).
[[nodiscard]] float ClusterLODMergeEntryError(const ClusterLODMergeSettings& settings, float partRadius, const DirectX::XMFLOAT4X4& partToHierarchy);
// The same for ClusterLODMergeItem::voxelGeometry: also under the width of the first node that can hold the item (voxelRegionRadius).
[[nodiscard]] float ClusterLODMergeVoxelEntryError(const ClusterLODMergeSettings& settings, float partRadius, const DirectX::XMFLOAT4X4& partToHierarchy);

// An item whose cut is exact (error 0) needs no portal when it merges
// with other such items while their union fits the budget: the node keeps their exact triangles (a folded node).
//
// Throws on invalid input. Needs at least two items. Returns empty artifacts, with stats.nodes 0, when no two items can
// merge under maxNodeError: the caller should keep them as they are.
// The meshes side by side as one: mesh i has material slot i, and its clusters, errors and pages' contents stay what they are, so that
// the joined mesh draws the same. For the materials of one object, which is then one part to place and to cull. A mesh has no
// material slots, placements or parts of its own. Throws where a mesh cannot be joined, or their groups are too many for one mesh.
ClusterLODPrebuildArtifacts JoinClusterLODMeshes(std::span<const ClusterLODPrebuildArtifacts* const> meshes);

ClusterLODPrebuildArtifacts BuildClusterLODMergeHierarchy(
	std::span<const ClusterLODMergeGeometry> geometries,
	std::span<const ClusterLODMergeItem> items,
	const ClusterLODMergeSettings& settings,
	ClusterLODMergeStats* stats = nullptr);

} // namespace org::clod
