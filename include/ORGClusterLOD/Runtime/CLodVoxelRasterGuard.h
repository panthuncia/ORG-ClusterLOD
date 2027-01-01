#pragma once

#include <cstdint>
#include <span>

#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>

namespace org::clod {

// What the voxel raster did with cubes that cover much of the screen, summed over the frames the streaming readback brought.
struct CLodVoxelRasterGuardCounts {
    // Cubes whose place is not a number or is infinite, or that have no volume. Not drawn. Their data is bad: a bone matrix, an
    // instance's transform or a page.
    uint64_t rejected = 0;
    // Cubes that lost pixels: the list of tiles (CLOD_VOXEL_RASTER_TILE_CAPACITY) was full.
    uint64_t cut = 0;
    // Cubes drawn in tiles, which is normal for a cube near the camera. Those that were cut are among them.
    uint64_t split = 0;
};

// The CLOD_VOXEL_GUARD_WORDS words of a frame, from the streaming service's thread. Warns of rejected and cut cubes: at once the first
// time, then at most every 10 seconds.
void CLodObserveVoxelRasterGuard(std::span<const uint32_t> words);

// Since the start of the process. Any thread.
CLodVoxelRasterGuardCounts CLodVoxelRasterGuardTotals();

} // namespace org::clod
