#ifndef CLOD_VOXEL_RASTER_METRICS_HLSLI
#define CLOD_VOXEL_RASTER_METRICS_HLSLI

// The counters of clodVoxelRasterMetrics.h, for voxelSoftwareRaster.hlsl. CLOD_VOXEL_RASTER_METRICS is 1 in the raster itself, 2 in the kernel
// that goes through the same cubes again and looks for them in the picture (clodVoxelRasterExamine.hlsli), and 0 in the normal shaders, which
// have none of this.
#include "CLodShaders/CLod/RootConstants/clodPureComputeCullingRootConstants.h"
#include "CLodShaders/CLod/RootConstants/clodVoxelRasterMetrics.h"
#include "CLodShaders/include/clodVoxelRasterCube.hlsli"

#ifndef CLOD_VOXEL_RASTER_METRICS_PHASE
#define CLOD_VOXEL_RASTER_METRICS_PHASE 0u
#endif

static const uint VOXEL_METRIC_BLOCK = CLOD_STREAMING_COUNTER_WORDS +
    (CLOD_VOXEL_RASTER_METRICS_PHASE + (CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW ? 2u : 0u)) * CLOD_VM_BLOCK_WORDS;

// The bins of the cube at hand: by its cells' size on the screen, and in the world.
static uint2 g_voxelMetricBins = uint2(0u, CLOD_VM_WIDTH_BINS);

RWStructuredBuffer<uint> VoxelMetricWords()
{
    return ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadCounter)];
}

void VoxelMetricAdd(uint counter, uint value)
{
    if (value != 0u)
    {
        RWStructuredBuffer<uint> words = VoxelMetricWords();
        InterlockedAdd(words[VOXEL_METRIC_BLOCK + g_voxelMetricBins.x * CLOD_VM_COUNTERS + counter], value);
        InterlockedAdd(words[VOXEL_METRIC_BLOCK + g_voxelMetricBins.y * CLOD_VM_COUNTERS + counter], value);
    }
}

static uint g_voxelMetricLanePixels = 0u;

// After a group's 32 cubes, before those that the whole wave traces.
void VoxelMetricRound()
{
    const uint pixels = WaveActiveSum(g_voxelMetricLanePixels);
    const uint most = WaveActiveMax(g_voxelMetricLanePixels);
    g_voxelMetricLanePixels = 0u;
    if (WaveIsFirstLane() && most != 0u)
    {
        RWStructuredBuffer<uint> words = VoxelMetricWords();
        InterlockedAdd(words[VOXEL_METRIC_BLOCK + CLOD_VM_LANE_PIXELS], pixels);
        InterlockedAdd(words[VOXEL_METRIC_BLOCK + CLOD_VM_LANE_PLACES], most * 32u);
    }
}

void VoxelMetricTracedRay(uint steps)
{
    VoxelMetricAdd(CLOD_VM_RAYS_TRACED, 1u);
    VoxelMetricAdd(CLOD_VM_CELL_STEPS, steps);
    RWStructuredBuffer<uint> words = VoxelMetricWords();
    InterlockedAdd(words[VOXEL_METRIC_BLOCK + CLOD_VM_STEPS + min(steps, CLOD_VM_STEP_BINS - 1u)], 1u);
}

void VoxelMetricFirstCluster(uint visibleClusterIndex)
{
    RWStructuredBuffer<uint> words = VoxelMetricWords();
    InterlockedMax(words[VOXEL_METRIC_BLOCK + CLOD_VM_FIRST_CLUSTER], ~visibleClusterIndex);
}

uint2 VoxelMetricBinsOf(in const VoxelRasterScreen screen, in const VoxelRasterCube cube)
{
    const float size = sqrt(max(dot(cube.edgeX, cube.edgeX), max(dot(cube.edgeY, cube.edgeY), dot(cube.edgeZ, cube.edgeZ))));
    const float depth = cube.corner.z + 2.0f * (cube.edgeX.z + cube.edgeY.z + cube.edgeZ.z);
    const float pixels = size * abs(screen.invPerPixel.x) / (screen.parallel != 0.0f ? 1.0f : max(depth, 1.0e-6f));
    uint2 bins = uint2(0u, CLOD_VM_WIDTH_BINS);
    [unroll]
    for (uint i = 0u; i + 1u < CLOD_VM_WIDTH_BINS; ++i)
    {
        bins.x += pixels >= 0.5f * float(1u << i) ? 1u : 0u;
    }
    [unroll]
    for (uint j = 0u; j + 1u < CLOD_VM_SIZE_BINS; ++j)
    {
        bins.y += size >= float(1u << j) / 64.0f ? 1u : 0u;
    }
    return bins;
}

#endif // CLOD_VOXEL_RASTER_METRICS_HLSLI
