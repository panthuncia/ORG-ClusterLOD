#ifndef CLOD_VOXEL_RASTER_METRICS_H
#define CLOD_VOXEL_RASTER_METRICS_H

// What the voxel raster's work was good for (voxelSoftwareRaster.hlsl with CLOD_VOXEL_RASTER_METRICS, CLodVoxelRasterMetrics.h,
// docs/voxel-raster-metrics.md in BasicRenderer). Words in CLod::StreamingLoadCounter behind CLOD_STREAMING_COUNTER_WORDS, only in a process
// that asks for them: a block for the camera's first and second phase, then two for the shadow views.
//
// A block has the counters below for each bin of a cell's size on the screen, then the same for each bin of a cell's size in the world, so
// both halves have the same sums. Then how many cells the traced rays visited, then the words of the whole picture.

// Counted while the cubes are drawn.
#define CLOD_VM_CUBES 0u             // cubes of the drawn clusters
#define CLOD_VM_CELLS 1u             // their occupied cells
#define CLOD_VM_CUBES_DIRECT 2u      // cubes drawn cell by cell
#define CLOD_VM_CUBES_BEHIND 3u      // of those, cubes found behind the picture as a whole before their cells were drawn
#define CLOD_VM_CUBE_TEST_READS 4u   // pixels read by that test for cubes it let through
#define CLOD_VM_PIXEL_TESTS 5u       // pixels tested against the depth, those of cubes found behind as a whole included
#define CLOD_VM_TESTS_BEHIND 6u      // of those, the ones not nearer than what is there
#define CLOD_VM_RAYS 7u              // rays: through a cube, or against one cell
#define CLOD_VM_RAYS_TRACED 8u       // of those, the ones through a cube
#define CLOD_VM_RAYS_MISSED 9u       // rays that hit no cell
#define CLOD_VM_CELL_STEPS 10u       // cells the rays visited, one for a ray against one cell
#define CLOD_VM_WRITES 11u           // pixels written
#define CLOD_VM_NEAREST 12u          // of those, the ones nearest at that time. Not the final picture
// Counted from the picture after the phase, by going through the same cubes again.
#define CLOD_VM_BOX_PIXELS 13u       // pixels of the cubes' boxes on the screen
#define CLOD_VM_COVERED_PIXELS 14u   // of those, the ones over an occupied cell
#define CLOD_VM_FINAL_PIXELS 15u     // of those, the ones the picture has from the cube
#define CLOD_VM_CUBE_FATES 16u       // cubes by CLOD_VM_FATE_*
#define CLOD_VM_CLUSTER_FATES 26u    // clusters by the first CLOD_VM_FATE_* that one of their cubes has
#define CLOD_VM_COUNTERS 36u

// What became of a cube. Each has one, the first that holds.
#define CLOD_VM_FATE_VISIBLE 0u      // the picture has a pixel of it
#define CLOD_VM_FATE_BEHIND_SAME 1u  // covered, and voxels of the same phase are in front of some of it
#define CLOD_VM_FATE_BEHIND_BEFORE 2u // covered, and what was drawn before is in front of all of it. All hidden cubes of a shadow, which has no owners
#define CLOD_VM_FATE_MISSED 3u       // its box has pixels, and every ray passes between the cells
#define CLOD_VM_FATE_BETWEEN 4u      // its box lies between the pixels' centers
#define CLOD_VM_FATE_NO_PAGE 5u      // a shadow: no page under it takes it
#define CLOD_VM_FATE_OFF_SCREEN 6u
#define CLOD_VM_FATE_EMPTY 7u        // no occupied cell
#define CLOD_VM_FATE_LARGE 8u        // drawn in tiles, or rejected for bad data: not looked at
#define CLOD_VM_FATES 9u

#define CLOD_VM_WIDTH_BINS 6u // a cell's longest edge in pixels: below 0.5, 1, 2, 4, 8, and the rest
#define CLOD_VM_SIZE_BINS 8u  // and in the world: below 1/64, 1/32, ... 1, and the rest
#define CLOD_VM_BINS (CLOD_VM_WIDTH_BINS + CLOD_VM_SIZE_BINS)
#define CLOD_VM_STEPS (CLOD_VM_BINS * CLOD_VM_COUNTERS) // rays that visited 0 to 10 cells: 0 for those that pass the occupied box
#define CLOD_VM_STEP_BINS 11u
#define CLOD_VM_PICTURE (CLOD_VM_STEPS + CLOD_VM_STEP_BINS) // pixels of voxels in the picture after the phase, whoever drew them
#define CLOD_VM_FIRST_CLUSTER (CLOD_VM_PICTURE + 1u) // the complement of the phase's first voxel cluster in the visible list
// A group draws 32 cubes at a time, a lane each, and all wait for the lane with the most pixels: the pixels done, and 32 times the most.
#define CLOD_VM_LANE_PIXELS (CLOD_VM_PICTURE + 2u)
#define CLOD_VM_LANE_PLACES (CLOD_VM_PICTURE + 3u)
#define CLOD_VM_BLOCK_WORDS (CLOD_VM_PICTURE + 4u)
#define CLOD_VM_BLOCKS 4u
#define CLOD_VM_WORDS (CLOD_VM_BLOCKS * CLOD_VM_BLOCK_WORDS)

#endif // CLOD_VOXEL_RASTER_METRICS_H
