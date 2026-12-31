#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <DirectXMath.h>

#include "Core/VoxelLimits.h"

namespace org::clod::eval {

// Trials of voxel levels of a whole mesh: one grid of the mesh for a voxel width, which the builder does not make yet.
struct LevelCell {
	uint32_t x = 0, y = 0, z = 0;
	uint32_t bone = 0;
	float opacity = 0.0f; // the share of its rays that something stops
	uint32_t slot = 0;    // of its material
};
struct TreeLevel {
	float width = 0.0f;
	DirectX::XMFLOAT3 origin{};
	std::vector<LevelCell> byMaterial; // each material voxelized alone: a cell can be there once for each
	std::vector<LevelCell> together;   // all materials voxelized as one; no slots
};

// A file of records, little endian: { uint32 kind (0: one material, 1: together), slot; float width, origin x, y, z; uint32 count }, then `count`
// cells of { uint32 x, y, z, bone; float opacity }. Levels by width; materials of a width share their grid. Throws for what cannot be read.
std::map<float, TreeLevel> ReadTreeLevels(const std::string& path);

// Cells as cubes of 4 a side, apart by bone and material as asked, in a cluster for each material (FullClusters: as many as their cubes fill).
// A cell that several materials or bones have is one voxel of each side of the splits.
DrawnVoxels CubesOf(std::vector<LevelCell> cells, const TreeLevel& level, bool byBone, bool byMaterial);
uint64_t FullClusters(const DrawnVoxels& voxels);

enum class Thinning { WholeCubes, WholeCubesEvenly, LowCells };
// What stays of byMaterial when `share` of the cubes (or cells) does: those that stop the most. Evenly: as many in every block of 4 cubes a side.
std::vector<LevelCell> Thinned(const TreeLevel& level, Thinning how, double share);
// Cubes along the Morton curve, each opened when at least q cells are due, for that many of its best covered cells; the rest is due in the next.
// Due are the cells' opacities, times scale.
std::vector<LevelCell> ThinnedByCubes(const std::vector<LevelCell>& cells, uint32_t q, double scale);

}
