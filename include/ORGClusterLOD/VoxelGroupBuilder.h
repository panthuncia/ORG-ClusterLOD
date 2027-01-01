#pragma once

#include <cstdint>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <vector>
#include <directxmath.h>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod {

// Cells per axis that cube coordinates can address: 10 bits of 4-cell cubes. Packing a cell past them throws.
inline constexpr uint32_t CLOD_VOXEL_MAX_GRID_RESOLUTION = 4096u;

uint32_t ComputeVoxelClusterCullMetadata(
	std::span<const CLodVoxelCubeRecord> cubeRecords,
	uint32_t firstCube,
	uint32_t cubeCount);

// The rays that ask cells what they cover go along the axes, in a raster of this many by as many on a cell's face: even, so that half a face has its
// own, and at most 64.
constexpr uint32_t VoxelRaysAcross(uint32_t raysPerCell)
{
	uint32_t across = 2u;
	while (across < 8u && 3u * (across + 2u) * (across + 2u) <= raysPerCell) across += 2u;
	return across;
}

struct VoxelSourceTriangleSample
{
	DirectX::XMFLOAT3 positions[3]{};
	DirectX::XMFLOAT3 normals[3]{};
	DirectX::XMFLOAT2 uvs[3]{};
	const std::byte* vertices[3]{}; // the corners as the source was given them
};

struct VoxelRayHit
{
	float t = 0.0f, u = 0.0f, v = 0.0f;
	uint64_t triangle = 0;
};

class VoxelSourceTriangleBVH;

// A mesh that is there many times is traced as that, in its own space.
struct VoxelSourcePlacement
{
	const VoxelSourceTriangleBVH* mesh = nullptr; // no placements itself
	ClusterLODAssemblyTransform toSource{};
	int32_t group = 0;                          // the refined group of its triangles
	std::function<uint32_t(uint32_t)> boneOf; // a bone of the mesh, as cells name it; empty: as the mesh does
};

// The triangles that voxel levels are traced against: of one mesh, or of placements of meshes. Reads what it is given in place.
class VoxelSourceTriangleBVH
{
public:
	VoxelSourceTriangleBVH();
	~VoxelSourceTriangleBVH();

	void Build(
		const std::vector<std::byte>* vertices,
		size_t vertexStrideBytes,
		const std::vector<uint32_t>* triangleIndices,
		const std::vector<std::byte>* skinningVertices = nullptr,
		size_t skinningVertexStrideBytes = 0,
		const std::vector<int32_t>* triangleRefinedGroupIds = nullptr);
	void Build(std::vector<VoxelSourcePlacement> placements);
	void SetRefinedGroupDomainMap(std::vector<std::vector<int32_t>> refinedGroupDomainMap);

	bool IsValid() const;
	// Adds every triangle a ray meets up to tMax, in any order.
	void AlongRay(const DirectX::XMFLOAT3& origin, const DirectX::XMFLOAT3& direction, float tMax, std::vector<VoxelRayHit>& hits) const;
	void Bounds(DirectX::XMFLOAT3& low, DirectX::XMFLOAT3& high) const;
	VoxelSourceTriangleSample TriangleSample(uint64_t triangle) const;
	int32_t GroupOf(uint64_t triangle) const;
	uint64_t UvChart(uint64_t triangle) const;
	uint32_t DominantBone(uint64_t triangle) const;
	std::vector<int32_t> Groups() const; // that triangles have, ascending
	// The groups of the triangles that a level draws for a refined group.
	std::vector<int32_t> DomainOf(int32_t refinedGroup) const;
	DirectX::XMFLOAT2 UvDensity() const { return m_uvDensity; }

private:
	struct EmbreeScene;
	void ComputeUvDensity();
	uint32_t DominantBone(uint32_t triangle, const std::function<uint32_t(uint32_t)>& boneOf) const;

	const std::vector<std::byte>* m_vertices = nullptr;
	size_t m_vertexStrideBytes = 0;
	const std::vector<std::byte>* m_skinningVertices = nullptr;
	size_t m_skinningVertexStrideBytes = 0;
	const std::vector<uint32_t>* m_triangleIndices = nullptr;
	const std::vector<int32_t>* m_triangleRefinedGroupIds = nullptr;
	DirectX::XMFLOAT2 m_uvDensity = { 0.0f, 0.0f };
	float m_area = 0.0f;
	std::vector<std::vector<int32_t>> m_refinedGroupDomainMap;
	std::vector<VoxelSourcePlacement> m_placements;
	std::unique_ptr<EmbreeScene> m_embreeScene;
};

// A refined group that gets cells, and whose domain they show (VoxelSourceTriangleBVH::DomainOf).
struct VoxelRefinedGroup
{
	int32_t refinedGroup = -1;
	int32_t domain = -1;
};

struct VoxelizeTrianglesInput
{
	const VoxelSourceTriangleBVH* source = nullptr;
	const VoxelCoverageMaterialSampler* coverageMaterialSampler = nullptr;
	std::vector<VoxelRefinedGroup> groups; // empty: every group of the source
	bool thin = true; // renderPayload: ThinByCubes, for cubes of one bone each, whatever their cells have; false: every cell

	// The grid: its corner, and cells per axis.
	DirectX::XMFLOAT3 aabbMin{};
	float voxelWidth = 0.0f;
	uint32_t resolution = 32;

	// How many rays ask a cell what it covers, those of its three faces together: VoxelRaysAcross makes a raster of them.
	uint32_t raysPerCell = 48;

	// Output selection. Both default to true for compatibility with existing callers.
	bool emitRenderPayload = true;
	bool emitSourcePayload = true;
};

// What the coverage of cells asks for, were surfaces not closed: as many as it adds up to in each refined group, and the cubes they lie in when
// taken evenly along the curve. Cells before thinning.
struct VoxelsDue
{
	uint32_t cells = 0;
	uint32_t cubes = 0;
};

struct VoxelizeTrianglesResult
{
	// Cells used for rendering this group after coverage pruning.
	VoxelGroupPayload renderPayload;
	// Pre-prune candidate cells retained so coarser parents can reintroduce
	// cells trimmed from this group's render payload.
	VoxelGroupPayload sourcePayload;
	float totalCoverage = 0.0f;
	uint32_t prunedCellCount = 0;
	VoxelsDue due; // of renderPayload, before thinning
};

// The cells of a grid that rays along its rows meet triangles in, and what the rays say of each. All cells of a row are asked by the same rays, each
// traced once from end to end.
VoxelGroupPayload VoxelizeTriangles(const VoxelizeTrianglesInput& input);
VoxelizeTrianglesResult VoxelizeTrianglesDetailed(const VoxelizeTrianglesInput& input);

// The thinning of every voxel level, so that it blocks as much as its source does. Cells stay that close a surface: where the source blocks all rays
// of a row, its level does too. Where they cover less than all cells do together, others follow, each refined group's within a cube of where they are
// missing, and one at least. raysAcross: of the rays that the cells' bits are of (VoxelRaysAcross); 0: they have none, and nothing is closed.
// cubePerBone: as PackVoxelGroupInput's. Returns how many cells it removed. The result does not depend on the number of threads.
uint32_t ThinByCubes(std::vector<VoxelCell>& cells, uint32_t raysAcross, bool cubePerBone);

VoxelsDue CountVoxelsDue(const std::vector<VoxelCell>& cells);
// Whether thinned cells are within a limit. Those that only close a surface do not count, as long as the level takes no more cubes than are due
// and no more than half the limit on top, whatever is surface.
bool VoxelsFit(const std::vector<VoxelCell>& thinned, const VoxelsDue& due, float mostCells);

struct PackVoxelGroupInput
{
	const VoxelGroupPayload* payload = nullptr;
	float voxelError = 0.0f;
	float opacityThreshold = 0.0f;
	// Fallback for static content or cells with no usable skinning data.
	uint32_t dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
	// A cube for each bone among the cells of a place, so that every cell follows its own. Otherwise they all follow the one with the most.
	bool cubePerBone = false;
	// Cubes along the Morton curve rather than in rows, so that clusters cut from them are compact.
	bool cubesAlongCurve = false;
	uint32_t firstCube = 0;
	uint32_t firstAttribute = 0;
};

struct PackedVoxelGroupBuildResult
{
	VoxelGroupPackedMetadata metadata{};
	std::vector<CLodVoxelClusterRecord> clusterRecords;
	std::vector<CLodVoxelCubeRecord> cubeRecords;
	std::vector<CLodVoxelAttributeSample> attributeSamples;
};

PackedVoxelGroupBuildResult PackVoxelGroupToCubes(const PackVoxelGroupInput& input);
// maxBonesPerCluster: a cluster ends before the cube that would give it more bones.
void BuildVoxelClustersFromCubes(PackedVoxelGroupBuildResult& packed, uint32_t maxCubesPerCluster, uint32_t maxBonesPerCluster = std::numeric_limits<uint32_t>::max());

// Morton sorting: returns a permutation of [0, count) that places positions
// in 3D Morton (Z-order) order within the given AABB.
std::vector<uint32_t> MortonSort(
	const DirectX::XMFLOAT3* positions,
	uint32_t count,
	const DirectX::XMFLOAT3& aabbMin,
	const DirectX::XMFLOAT3& aabbMax);

// Spatial merging: given a Morton-sorted list of group indices and their AABBs,
// greedily merge consecutive groups into batches of <= maxFanout.
// Returns: vector of batches, each batch is a vector of original group indices.
std::vector<std::vector<uint32_t>> MergeGroupsSpatial(
	const std::vector<uint32_t>& sortedGroupIndices,
	uint32_t maxFanout);

} // namespace org::clod
