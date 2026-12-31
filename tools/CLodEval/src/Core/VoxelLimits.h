#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <DirectXMath.h>

#include "Core/CachedMesh.h"

namespace org::clod::eval {

// What a drawn voxel cluster is of, and what would be drawn in its place one level up. World units.
struct DrawnVoxelCluster {
	std::array<DirectX::XMFLOAT3, 3> toWorld{}; // rows of the linear part of its placement
	std::array<DirectX::XMFLOAT3, 3> toLocal{};
	float halfWidth = 0.0f;       // of a voxel, in the part's space
	float width = 0.0f;
	float parentWidth = 0.0f;     // of the voxels that replace it; 0: none do
	float error = 0.0f;           // of being replaced: it is drawn where this is over the threshold
	DirectX::XMFLOAT4 sphere{};   // that the distance is taken to for it
	DirectX::XMFLOAT3 moved{};    // the rest of its placement
	uint32_t cubes = 0;
	uint32_t part = 0;            // 0: the root's own
	uint32_t placement = 0;       // of the part; 0: the root's own
	uint32_t node = 0;            // of its part: the first of the groups made together, one for each material
	uint32_t refined = 0;         // the node it refines into, or UINT32_MAX
	uint32_t palette = 0;         // the root's material slot
	uint32_t slot = 0;
	uint32_t depth = 0;
	bool top = false;             // of the part's coarsest level: the part draws nothing coarser while it is open
};

// A cube's occupied box, in the space of its cluster.
struct DrawnVoxelCube {
	DirectX::XMFLOAT3 low{}, high{};
	uint32_t cluster = 0, firstVoxel = 0;
};

struct DrawnVoxels {
	std::vector<DrawnVoxelCluster> clusters;
	std::vector<DrawnVoxelCube> cubes; // their voxels are in a row
	std::vector<uint32_t> bones;       // of each voxel, a joint of the root's skeleton
	std::vector<DirectX::XMFLOAT3> centers;
	std::vector<uint32_t> clusterOf; // of each voxel
	uint32_t openedPortals = 0;
	uint64_t triangles = 0;          // drawn beside the voxels
};

// The voxels of a mesh and its parts, for the cuts of a view.
class VoxelCuts {
public:
	enum class Rule {
		Error, // the renderer's: replaced once its error is within the threshold
		Width, // replaced once what replaces it has voxels within the threshold; by error where no voxels do
	};
	explicit VoxelCuts(const CachedMesh& root);

	DrawnVoxels Draw(const DirectX::XMFLOAT3& eye, float pixelWorld, float threshold, Rule rule) const;
	// By level: contents, and how many cells the voxels of the level below would fill in this level's grid.
	std::string FormatLevels() const;
	const std::vector<std::string>& Problems() const { return m_problems; }
	std::string PartName(uint32_t part) const;
	DirectX::XMFLOAT4 Sphere() const;
	// The finest triangles of every placed part, as corners in a row.
	void VisitTriangles(const std::function<void(std::span<const DirectX::XMFLOAT3>)>& visit) const; // from many threads

private:
	struct Cluster {
		uint32_t firstVoxel = 0, voxels = 0, cubes = 0;
		float width = 0.0f;
	};
	struct Opened {
		std::unique_ptr<CachedMesh> owned;
		const CachedMesh* mesh = nullptr;
		std::vector<Cluster> clusters;
		std::vector<DirectX::XMFLOAT3> centers;
		std::vector<DrawnVoxelCube> cubes; // cluster: of the part
		std::vector<uint32_t> firstCube;   // by cluster
		std::vector<uint32_t> bones;       // by voxel, the part's own
		std::vector<uint32_t> nodeOf;      // by group
		std::vector<std::array<uint32_t, 2>> segmentClusters; // first, count
		std::vector<float> parentWidth;                       // by group
		std::vector<uint32_t> segmentTriangles;
		uint32_t placements = 0;
	};
	static void Read(Opened& part);

	std::vector<Opened> m_parts; // the root first, then its external parts
	std::vector<std::string> m_problems;
};

struct VoxelView {
	DirectX::XMFLOAT3 eye{};     // orthographic: a point of the middle of the picture
	DirectX::XMFLOAT3 forward{};
	float pixel = 0.0f;          // orthographic: a pixel's width; else its width at distance 1
	bool orthographic = false;
	int64_t halfWidth = 0, halfHeight = 0; // of the screen, in pixels; 0: endless. CountCubePixels alone keeps to it
};

struct VoxelCoverage {
	uint64_t pixels = 0;   // whose centre a voxel covers
	uint64_t samples = 0;  // pixel centres covered, over all voxels
	uint64_t visible = 0;  // voxels that are the nearest at some pixel
};

// Draws the voxels as the boxes they are, a sample at each pixel's centre. Sets `seen` for those that are the nearest somewhere, and leaves
// the others as they are.
VoxelCoverage DrawVoxels(const DrawnVoxels& voxels, const VoxelView& view, std::vector<uint8_t>& seen);
// `count` directions spread evenly over the sphere, each an orthographic picture around the voxels' middle.
std::vector<uint8_t> SeenFromAround(const DrawnVoxels& voxels, float pixel, uint32_t count);
// The cells of a grid of that width along the axes that the voxels' boxes reach, as voxels of one cluster. voxelsOf, clustersOf: how many
// voxels, and different clusters, have their centre in each cell.
DrawnVoxels CellsOf(const DrawnVoxels& voxels, float width, std::vector<uint32_t>* voxelsOf = nullptr, std::vector<uint32_t>* clustersOf = nullptr);
// What keeps voxels apart in the cache. A node is in one placement and one level, and a refined node is of one node.
enum VoxelSplit : uint32_t { kSplitRefined = 1u, kSplitNode = 2u, kSplitLevel = 4u, kSplitPlacement = 8u, kSplitBone = 16u, kSplitMaterial = 32u, kSplitAll = 63u };
struct SplitCounts {
	uint64_t voxels = 0, cubes = 0, clusters = 0; // clusters: full ones of each side of the splits. Bones only keep cubes apart
};
// The voxels on one grid along the axes, apart by `splits` only. width 0: a grid for each voxel width, to a quarter of an octave.
// materials: by palette slot, a number for its material; empty when all differ.
SplitCounts CountSplit(const DrawnVoxels& voxels, float width, uint32_t splits, std::span<const uint32_t> materials);

struct CubePixels {
	uint64_t rectangle = 0; // in the cubes' rectangles, as clodVoxelRasterCube.hlsli has them
	uint64_t covered = 0;   // of those, where a voxel of the cube is
	uint64_t cubes = 0, clusters = 0, voxels = 0; // on the screen
};
CubePixels CountCubePixels(const DrawnVoxels& voxels, const VoxelView& view, bool traced = true); // covered only if traced

// Which samples around a sphere something covers.
struct Silhouette {
	int64_t half = 0; // samples from the middle to each side
	std::vector<uint8_t> covered;
};
Silhouette SilhouetteOf(const DrawnVoxels& voxels, const VoxelView& view, int64_t half);
Silhouette SilhouetteOf(const VoxelCuts& cuts, const VoxelView& view, int64_t half);

// How many blocks of `side` cells a side hold the chosen cells of a grid (CellsOf).
uint64_t BlocksOf(const DrawnVoxels& cells, float width, uint32_t side, const std::vector<uint8_t>& chosen);

}
