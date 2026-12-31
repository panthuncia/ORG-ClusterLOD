#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "Core/CachedMesh.h"

namespace org::clod::eval {

// The voxel groups of one level of a part.
struct VoxelLevelFill {
	uint32_t depth = 0;
	uint64_t groups = 0;
	uint64_t runs = 0;           // clusters of one group that refine into the same: a leaf of the hierarchy
	uint64_t clusters = 0;
	uint64_t fewest = 0;         // clusters there would be if only the limit of cubes a cluster parted them, within a group
	uint64_t cubes = 0;
	uint64_t places = 0;         // different places of cubes, each group by itself
	uint64_t placesByBone = 0;   // the same with a cube for each bone
	uint64_t voxels = 0;
	uint64_t cells = 0;          // different places of voxels
	uint64_t refinedGroups = 0;  // different groups that the level refines into
	uint64_t parentPairs = 0;    // pairs of a group and one it refines into
	uint64_t covered = 0;        // places of the level's widest voxels that its runs cover, each run by itself
	uint64_t coveredOnce = 0;    // the same over the whole level: less where runs of different groups or children overlap
	double width = 0.0;          // mean voxel width of the groups
	double error = 0.0;          // mean error of the groups
};

std::vector<VoxelLevelFill> MeasureVoxelFill(const CachedMesh& mesh, uint32_t threadCount);
std::string FormatVoxelFill(const CachedMesh& mesh, const std::vector<VoxelLevelFill>& levels);

}
