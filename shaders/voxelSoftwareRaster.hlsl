// Rasterizes voxel clusters: cubes of 4x4x4 cells, each traced in the pixels its occupied cells can cover. In a view's visibility buffer, a cube
// whose cells are small is drawn cell by cell instead, which gives a pixel the same depth. Under
// CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW into the pages of the virtual shadow maps, else into a view's visibility buffer.
// docs/voxel-raster-optimization-experiments.md in BasicRenderer has what was measured for it.
#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "ORGModuleServices/Modules/orgDispatch.hlsli"
#include "VsmShaders/vsmClipmap.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "VsmShaders/vsmDepth.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodSkinning.hlsli"
#include "CLodShaders/include/visibilityPacking.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"
#include "CLodShaders/CLod/RootConstants/clodPureComputeCullingRootConstants.h" // CLOD_VOXEL_GUARD_*
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodVoxelRasterCube.hlsli"

_Static_assert(sizeof(CLodVoxelRasterWork) == CLOD_VOXEL_RASTER_WORK_STRIDE, "the program and this shader disagree on the voxel queue's entry");

#ifndef CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
#define CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW 0
#endif

#ifndef PSO_SKINNED
#define PSO_SKINNED 0
#endif

#ifndef CLOD_VOXEL_RASTER_TELEMETRY
#define CLOD_VOXEL_RASTER_TELEMETRY 0
#endif

// A cube of more pixels than this is traced by the whole wave, a smaller one by the lane that holds it.
#ifndef CLOD_VOXEL_RASTER_LARGE_CUBE_PIXELS
#define CLOD_VOXEL_RASTER_LARGE_CUBE_PIXELS 32u
#endif

// A cube is drawn cell by cell when the rectangle around one cell is smaller than this, in pixels; 0 traces every cube. Shadows always trace:
// cell by cell was no faster there, and writes a texel once for each cell over it.
#ifndef CLOD_VOXEL_RASTER_DIRECT_CELL_PIXELS
#define CLOD_VOXEL_RASTER_DIRECT_CELL_PIXELS 4.0f
#endif

// A cube of more pixels than this is not traced by its cluster's group. A cube around the camera covers the whole view, and a cluster has up
// to 128 cubes: such a group would hold the GPU for a long time. The cube is cut into tiles, and the dispatch after this one has a group for
// each (CLOD_VOXEL_RASTER_TILES).
#ifndef CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS
#define CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS 16384u
#endif

// 1: a group draws one tile of a large cube instead of a cluster.
#ifndef CLOD_VOXEL_RASTER_TILES
#define CLOD_VOXEL_RASTER_TILES 0
#endif

// A tile's side, in pixels. A shadow view's tile is 8 x 8 pages, and most of its pages take nothing: see VoxelRasterDrawPages.
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
#define CLOD_VOXEL_RASTER_TILE_SIZE 1024u
#else
#define CLOD_VOXEL_RASTER_TILE_SIZE 256u
#endif

#if CLOD_VOXEL_RASTER_METRICS
#include "CLodShaders/include/clodVoxelRasterMetrics.hlsli"
#endif

static const uint WG_COUNTER_VOXEL_RASTER_WORK_GROUPS = 105u;
static const uint WG_COUNTER_VOXEL_RASTER_SCISSOR_REJECTED = 111u;
static const uint WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED = 112u;
static const uint WG_COUNTER_VOXEL_RASTER_DDA_MISSES = 113u;
static const uint WG_COUNTER_VOXEL_RASTER_VISIBILITY_WRITES = 114u;
static const uint WG_COUNTER_VOXEL_RASTER_PROJECTED_PIXELS = 115u;
static const uint WG_COUNTER_VOXEL_RASTER_QUEUED_PIXELS = 116u;
static const uint WG_COUNTER_VOXEL_RASTER_VISIBILITY_WINS = 119u;
static const uint WG_COUNTER_VOXEL_RASTER_VISIBILITY_LOSSES = 120u;
static const uint WG_COUNTER_VOXEL_RASTER_RIGID_WORK_GROUPS = 159u;
static const uint WG_COUNTER_VOXEL_RASTER_SKINNED_WORK_GROUPS = 160u;
static const uint WG_COUNTER_VOXEL_RASTER_PREPARED_CUBE_CANDIDATES = 161u;
static const uint WG_COUNTER_VOXEL_RASTER_DISTRIBUTION_BASE = 163u;
static const uint VOXEL_RASTER_DISTRIBUTION_FOOTPRINT_BIN_COUNT = 6u;

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
#define VOXEL_RASTER_OUTPUT_TARGET_PARAMS , VsmClipmapInfo clipmapInfo, RWTexture2DArray<uint> pageTable, RWTexture2D<uint> physicalPages
#define VOXEL_RASTER_OUTPUT_TARGET_ARGS , clipmapInfo, pageTable, physicalPages
#else
#define VOXEL_RASTER_OUTPUT_TARGET_PARAMS , RWTexture2D<uint64_t> visibilityBuffer
#define VOXEL_RASTER_OUTPUT_TARGET_ARGS , visibilityBuffer
#endif

void VoxelRasterTelemetryAdd(uint counterIndex, uint value)
{
#if CLOD_VOXEL_RASTER_METRICS == 1
    // The counters that both have.
    switch (counterIndex)
    {
    case WG_COUNTER_VOXEL_RASTER_PREPARED_CUBE_CANDIDATES: VoxelMetricAdd(CLOD_VM_CUBES, value); break;
    case WG_COUNTER_VOXEL_RASTER_PROJECTED_PIXELS: VoxelMetricAdd(CLOD_VM_PIXEL_TESTS, value); break;
    case WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED: VoxelMetricAdd(CLOD_VM_TESTS_BEHIND, value); break;
    case WG_COUNTER_VOXEL_RASTER_QUEUED_PIXELS: VoxelMetricAdd(CLOD_VM_RAYS, value); break;
    case WG_COUNTER_VOXEL_RASTER_DDA_MISSES: VoxelMetricAdd(CLOD_VM_RAYS_MISSED, value); break;
    case WG_COUNTER_VOXEL_RASTER_VISIBILITY_WRITES: VoxelMetricAdd(CLOD_VM_WRITES, value); break;
    case WG_COUNTER_VOXEL_RASTER_VISIBILITY_WINS: VoxelMetricAdd(CLOD_VM_NEAREST, value); break;
    default: break;
    }
#endif
#if CLOD_VOXEL_RASTER_TELEMETRY
    if (CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX == 0xFFFFFFFFu)
    {
        return;
    }

    RWStructuredBuffer<uint> telemetryCounters = ResourceDescriptorHeap[CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX];
    InterlockedAdd(telemetryCounters[counterIndex], value);
#endif
}

void VoxelRasterTelemetryRecordDistribution(float viewDepth, float projectedPixelsPerVoxel, uint occupiedVoxelCount)
{
#if CLOD_VOXEL_RASTER_TELEMETRY
    uint depthBin = 0u;
    depthBin += viewDepth >= 4096.0f;
    depthBin += viewDepth >= 8192.0f;
    depthBin += viewDepth >= 16384.0f;
    depthBin += viewDepth >= 32768.0f;
    depthBin += viewDepth >= 65536.0f;
    depthBin += viewDepth >= 131072.0f;
    depthBin += viewDepth >= 262144.0f;

    uint footprintBin = 0u;
    footprintBin += projectedPixelsPerVoxel >= 0.5f;
    footprintBin += projectedPixelsPerVoxel >= 1.0f;
    footprintBin += projectedPixelsPerVoxel >= 2.0f;
    footprintBin += projectedPixelsPerVoxel >= 4.0f;
    footprintBin += projectedPixelsPerVoxel >= 8.0f;

    const uint binKey = depthBin * VOXEL_RASTER_DISTRIBUTION_FOOTPRINT_BIN_COUNT + footprintBin;
    VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DISTRIBUTION_BASE + binKey, occupiedVoxelCount);
#endif
}

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// Where the mip being rasterized starts on its slice's canvas, in virtual texels: a local light face's mips 1-7 share one
// slice (VsmLocalMipPageOrigin). Zero for the sun's clips and mip 0.
static uint2 g_voxelRasterVirtualShadowPixelOffset = uint2(0u, 0u);
// The layer the cluster draws into. Skinned cubes always take the dynamic one, a rigid cluster the one its visible cluster names.
static bool g_voxelRasterDynamicShadowLayer = PSO_SKINNED != 0;

bool VoxelRasterWriteVirtualShadow(
    uint2 pixel,
    float linearDepth,
    VsmClipmapInfo clipmapInfo,
    RWTexture2DArray<uint> pageTable,
    RWTexture2D<uint> physicalPages)
{
    pixel += g_voxelRasterVirtualShadowPixelOffset;
    const float2 shadowUv = saturate((float2(pixel) + 0.5f) / max((float)kVsmFixedVirtualResolution, 1.0f));
    const uint2 virtualPageCoords = VsmVirtualPageCoordsFromUv(shadowUv, clipmapInfo);
    const uint2 wrappedPageCoords = VsmWrappedPageCoords(virtualPageCoords, clipmapInfo);

    const uint3 pageCoords = uint3(wrappedPageCoords, clipmapInfo.pageTableLayer);
    const uint pageEntry = pageTable[pageCoords];
    if (!VsmPageEntryCanRasterLayer(
            pageEntry, g_voxelRasterDynamicShadowLayer))
    {
        return false;
    }

    const uint physicalPageIndex = pageEntry & kVsmPhysicalPageIndexMask;
    const uint2 virtualTexelCoords = VsmVirtualTexelCoordsFromUv(shadowUv, clipmapInfo);
    const uint2 atlasPixel = VsmPhysicalAtlasPixel(physicalPageIndex, virtualTexelCoords, physicalPages);

    const float pageSpaceLinearDepth = g_voxelRasterDynamicShadowLayer
        ? VsmDepthToCachedPageSpace(
            linearDepth,
            physicalPageIndex)
        : linearDepth;
    InterlockedMin(
        physicalPages[atlasPixel],
        VsmEncodeDepth(
            pageSpaceLinearDepth,
            clipmapInfo));
    uint ignored = 0u;
    InterlockedOr(
        pageTable[pageCoords],
        g_voxelRasterDynamicShadowLayer
            ? kVsmDynamicContentMask
            : kVsmContentValidMask |
                kVsmRerenderedThisFrameMask,
        ignored);
    return true;
}

void VoxelRasterWriteHit(
    uint2 pixel,
    float linearDepth,
    VsmClipmapInfo clipmapInfo,
    RWTexture2DArray<uint> pageTable,
    RWTexture2D<uint> physicalPages)
{
    VoxelRasterWriteVirtualShadow(pixel, linearDepth, clipmapInfo, pageTable, physicalPages);
#if CLOD_VOXEL_RASTER_METRICS == 1
    VoxelMetricAdd(CLOD_VM_WRITES, 1u);
#endif
}

// Whether the page under a pixel takes this cluster's layer.
bool VoxelRasterPageTakesPixel(uint2 pixel, VsmClipmapInfo clipmapInfo, RWTexture2DArray<uint> pageTable)
{
    const float2 shadowUv = (float2(pixel + g_voxelRasterVirtualShadowPixelOffset) + 0.5f) / float(kVsmFixedVirtualResolution);
    const uint2 page = VsmWrappedPageCoords(VsmVirtualPageCoordsFromUv(shadowUv, clipmapInfo), clipmapInfo);
    return VsmPageEntryCanRasterLayer(pageTable[uint3(page, clipmapInfo.pageTableLayer)], g_voxelRasterDynamicShadowLayer);
}
#else
bool VoxelRasterPassesDepthPretestBits(uint2 pixel, uint cubeMinDepthBits, RWTexture2D<uint64_t> visibilityBuffer)
{
    const uint currentDepthBits = (uint)(visibilityBuffer[pixel] >> META_BITS);
    return currentDepthBits > cubeMinDepthBits;
}

void VoxelRasterWriteHit(
    uint2 pixel,
    float linearDepth,
    uint visibleClusterIndex,
    uint cubeOffset,
    RWTexture2D<uint64_t> visibilityBuffer)
{
    const uint64_t visKey = PackVisKey(linearDepth, visibleClusterIndex, cubeOffset);
    uint64_t previousVisKey = 0u;
    InterlockedMin(visibilityBuffer[pixel], visKey, previousVisKey);
    VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_VISIBILITY_WRITES, 1u);
    VoxelRasterTelemetryAdd(
        previousVisKey > visKey
            ? WG_COUNTER_VOXEL_RASTER_VISIBILITY_WINS
            : WG_COUNTER_VOXEL_RASTER_VISIBILITY_LOSSES,
        1u);
}
#endif

// The records in the queue: culling counts the ones it had no room for too.
uint VoxelRasterWorkCount()
{
    StructuredBuffer<uint> counter = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_WORK_COUNTER_DESCRIPTOR_INDEX];
    return min(counter[0], CLOD_RASTER_VOXEL_WORK_CAPACITY);
}

// The record a group rasterizes, or false past the end of the queue, where the split's last row can reach.
bool VoxelRasterGroupWork(uint2 groupId, out uint workIndex)
{
    workIndex = OrgDispatchLinearGroup(groupId);
    return workIndex < VoxelRasterWorkCount();
}

// The tiles of this dispatch's large cubes. Element 0 is the counts: x tiles asked for, y cubes rejected, z cubes cut into tiles, w those of
// them that did not get all their tiles. Then the tiles: x the record in the queue, y the cube in its cluster and from bit 8 the mip of a
// local light's face, z and w the first and the last pixel, 16 bits for each axis.
RWStructuredBuffer<uint4> VoxelRasterTiles()
{
    return ResourceDescriptorHeap[CLOD_RASTER_VOXEL_TILES_DESCRIPTOR_INDEX];
}

// One group per record, split over X and Y: the queue holds more records than a dimension takes groups.
[numthreads(1, 1, 1)]
void VoxelRasterBuildDispatchArgsCS()
{
    RWStructuredBuffer<uint4> tiles = VoxelRasterTiles();
    tiles[0] = 0u;
    RWStructuredBuffer<CLodVoxelRasterDispatchCommand> args = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_INDIRECT_ARGS_DESCRIPTOR_INDEX];
    const uint3 groups = OrgDispatchGroups(VoxelRasterWorkCount());
    args[0].dispatchX = groups.x;
    args[0].dispatchY = groups.y;
    args[0].dispatchZ = groups.z;
}

// One group per tile. Also hands the counts to the host.
[numthreads(1, 1, 1)]
void VoxelRasterBuildTileArgsCS()
{
    RWStructuredBuffer<uint4> tiles = VoxelRasterTiles();
    const uint4 counts = tiles[0];
    RWStructuredBuffer<CLodVoxelRasterDispatchCommand> args = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_INDIRECT_ARGS_DESCRIPTOR_INDEX];
    args[0].dispatchX = min(counts.x, CLOD_VOXEL_RASTER_TILE_CAPACITY);
    args[0].dispatchY = 1u;
    args[0].dispatchZ = 1u;
    if (any(counts.yz != 0u))
    {
        RWStructuredBuffer<uint> guard = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadCounter)];
        InterlockedAdd(guard[CLOD_VOXEL_GUARD_FIRST + CLOD_VOXEL_GUARD_REJECTED], counts.y);
        InterlockedAdd(guard[CLOD_VOXEL_GUARD_FIRST + CLOD_VOXEL_GUARD_SPLIT], counts.z);
        InterlockedAdd(guard[CLOD_VOXEL_GUARD_FIRST + CLOD_VOXEL_GUARD_CUT], counts.w);
    }
}

// Cuts a cube's rectangle into tiles, by the whole wave.
void VoxelRasterQueueTiles(uint lane, uint workIndex, uint cube, int2 rectMin, int2 rectMax)
{
    RWStructuredBuffer<uint4> tiles = VoxelRasterTiles();
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    const uint2 start = uint2(rectMin) & ~(kVsmPhysicalPageSize - 1u);
#else
    const uint2 start = uint2(rectMin);
#endif
    const uint2 grid = (uint2(rectMax) - start) / CLOD_VOXEL_RASTER_TILE_SIZE + 1u;
    const uint count = grid.x * grid.y;
    uint first = CLOD_VOXEL_RASTER_TILE_CAPACITY;
    if (lane == 0u)
    {
        // A full list takes no more: the count of a frame full of such cubes would not fit 32 bits.
        if (tiles[0].x < CLOD_VOXEL_RASTER_TILE_CAPACITY)
        {
            InterlockedAdd(tiles[0].x, count, first);
        }
        InterlockedAdd(tiles[0].z, 1u);
        if (first + count > CLOD_VOXEL_RASTER_TILE_CAPACITY)
        {
            InterlockedAdd(tiles[0].w, 1u);
        }
    }
    first = WaveReadLaneAt(first, 0u);
    [loop]
    for (uint i = lane; i < count && first + i < CLOD_VOXEL_RASTER_TILE_CAPACITY; i += 32u)
    {
        const uint2 corner = start + uint2(i % grid.x, i / grid.x) * CLOD_VOXEL_RASTER_TILE_SIZE;
        const uint2 low = max(corner, uint2(rectMin));
        const uint2 high = min(corner + CLOD_VOXEL_RASTER_TILE_SIZE - 1u, uint2(rectMax));
        tiles[1u + first + i] = uint4(workIndex, cube, low.x | (low.y << 16u), high.x | (high.y << 16u));
    }
}

// A pixel of a cube: the test before the trace, the trace, the write. testPage: the cube crosses pages, and not all of them may take it.
void VoxelRasterDrawPixel(uint2 pixel, bool testPage, uint nearDepthBits, in const VoxelRasterScreen screen, in const VoxelRasterCubeRays rays, uint2 cells, uint bounds,
    uint visibleClusterIndex, uint cubeOffset VOXEL_RASTER_OUTPUT_TARGET_PARAMS)
{
#if CLOD_VOXEL_RASTER_METRICS
    ++g_voxelMetricLanePixels;
#endif
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if (testPage && !VoxelRasterPageTakesPixel(pixel, clipmapInfo, pageTable))
    {
        VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED, 1u);
        return;
    }
#else
    if (!VoxelRasterPassesDepthPretestBits(pixel, nearDepthBits, visibilityBuffer))
    {
        VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED, 1u);
        return;
    }
#endif
    VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_QUEUED_PIXELS, 1u);
    float3 origin;
    float3 direction;
    VoxelRasterPixelRay(screen, rays, pixel, origin, direction);
    uint cellIndex;
    const float depth = VoxelRasterFirstCell(origin, direction, cells, bounds, cellIndex);
#if CLOD_VOXEL_RASTER_METRICS
    VoxelMetricTracedRay(g_voxelRasterCellSteps);
#endif
    if (depth <= 0.0f)
    {
        VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DDA_MISSES, 1u);
        return;
    }
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    VoxelRasterWriteHit(pixel, depth, clipmapInfo, pageTable, physicalPages);
#else
    VoxelRasterWriteHit(pixel, depth, visibleClusterIndex, cubeOffset, visibilityBuffer);
#endif
}

#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// Whether anything of a cube can be seen. Reads its rectangle up to the first pixel that is not nearer than the cube, 32 pixels at most.
bool VoxelRasterCubeSeen(int2 rectMin, int2 rectMax, uint pixelCount, uint nearDepthBits, RWTexture2D<uint64_t> visibilityBuffer)
{
    bool seen = pixelCount > 32u;
    int2 pixel = rectMin;
    [loop]
    for (uint i = 0u; i < min(pixelCount, 32u) && !seen; ++i)
    {
        seen = VoxelRasterPassesDepthPretestBits(uint2(pixel), nearDepthBits, visibilityBuffer);
        ++pixel.x;
        if (pixel.x > rectMax.x)
        {
            pixel.x = rectMin.x;
            ++pixel.y;
        }
    }
#if CLOD_VOXEL_RASTER_METRICS
    VoxelMetricAdd(CLOD_VM_CUBE_TEST_READS, seen ? uint((pixel.y - rectMin.y) * (rectMax.x - rectMin.x + 1) + pixel.x - rectMin.x) : 0u);
#endif
    return seen;
}

// Which bit is the n-th set one, n from 0. Any number when there are fewer.
uint VoxelRasterNthSetBit(uint bits, uint n)
{
    uint at = 0u;
    [unroll]
    for (uint half = 16u; half != 0u; half >>= 1u)
    {
        const uint below = countbits((bits >> at) & ((1u << half) - 1u));
        const bool upper = n >= below;
        n -= upper ? below : 0u;
        at += upper ? half : 0u;
    }
    return at;
}

// Cubes cell by cell: each occupied cell in the pixels around its place, by the ray the trace has there. Where cells cover a pixel together,
// the nearest one's depth stays, which is the trace's.
// Every lane comes with its cube, and with cellCount = 0 when the cube is not to be drawn this way. The cells of all 32 cubes are one row, and
// lane i takes cells i, i + 32, ... of it, so that no lane waits for the cube with the most cells. A lane reads what it needs of a cell's cube
// from the lane that placed it. Nothing is stored, so there is no limit to the cells. The fewer words are read, and the fewer are alive
// together, the faster: the rectangle is packed, and the rays come after the cell's pixels.
void VoxelRasterDrawCells(uint lane, uint cellCount, in const VoxelRasterCellPlaces places, int2 rectMin, int2 rectMax, uint nearDepthBits,
    in const VoxelRasterScreen screen, in const VoxelRasterCubeRays rays, uint2 cells, uint visibleClusterIndex, uint cubeOffset,
    RWTexture2D<uint64_t> visibilityBuffer)
{
    const uint total = WaveActiveSum(cellCount);
    const uint firstCell = WavePrefixSum(cellCount);
    // Past every cell for a cube without cells. By select, and no && in a wave operation's argument: both become branches, and DXC then moves the
    // operation into them, where a lane sees only the lanes that went the same way (Regression_voxel_raster_cells looks for it).
    const uint start = select(cellCount != 0u, firstCell, 0xFFFFFFFFu);
    const uint drawn = WaveActiveBallot(cellCount != 0u).x;
    const uint nthDrawn = VoxelRasterNthSetBit(drawn, lane) & 31u;
#if CLOD_VOXEL_RASTER_METRICS
    const uint2 laneBins = g_voxelMetricBins;
#endif
    [loop]
    for (uint base = 0u; base < total; base += 32u)
    {
        // The cube of cell base + lane is the last one that starts at or before it.
        const uint startedBefore = WaveActiveBallot(start < base).x;
        const uint starts = WaveActiveBitOr(select(start - base < 32u, 1u << ((start - base) & 31u), 0u));
        const uint started = countbits(startedBefore) + countbits(starts & (0xFFFFFFFFu >> (31u - lane)));
        const uint owner = WaveReadLaneAt(nthDrawn, (started - 1u) & 31u);
        const uint2 ownerCells = WaveReadLaneAt(cells, owner);
        const uint n = base + lane - WaveReadLaneAt(firstCell, owner);
        const uint lowerCells = countbits(ownerCells.x);
        const uint cell = n < lowerCells ? VoxelRasterNthSetBit(ownerCells.x, n) : 32u + VoxelRasterNthSetBit(ownerCells.y, n - lowerCells);
        const float3 at = float3(cell & 3u, (cell >> 2u) & 3u, (cell >> 4u) & 3u);

        VoxelRasterCellPlaces ownerPlaces;
        ownerPlaces.first = WaveReadLaneAt(places.first, owner);
        ownerPlaces.perX = WaveReadLaneAt(places.perX, owner);
        ownerPlaces.perY = WaveReadLaneAt(places.perY, owner);
        ownerPlaces.perZ = WaveReadLaneAt(places.perZ, owner);
        ownerPlaces.reach = WaveReadLaneAt(places.reach, owner);
        const uint2 ownerRect = WaveReadLaneAt(uint2(rectMin) | (uint2(rectMax) << 16u), owner);
        int2 low;
        int2 high;
        VoxelRasterCellPixels(ownerPlaces, at, int2(ownerRect & 0xFFFFu), int2(ownerRect >> 16u), low, high);
        // Past the last cell.
        high.y = base + lane < total ? high.y : low.y - 1;

        const uint ownerDepthBits = WaveReadLaneAt(nearDepthBits, owner);
        VoxelRasterCubeRays ownerRays;
        ownerRays.origin = WaveReadLaneAt(rays.origin, owner);
        ownerRays.perX = WaveReadLaneAt(rays.perX, owner);
        ownerRays.perY = WaveReadLaneAt(rays.perY, owner);
        ownerRays.perDepth = WaveReadLaneAt(rays.perDepth, owner);
#if CLOD_VOXEL_RASTER_METRICS
        g_voxelMetricBins = WaveReadLaneAt(laneBins, owner);
#endif
        [loop]
        for (int y = low.y; y <= high.y; ++y)
        {
            [loop]
            for (int x = low.x; x <= high.x; ++x)
            {
                const uint2 pixel = uint2(x, y);
#if CLOD_VOXEL_RASTER_METRICS
                ++g_voxelMetricLanePixels;
#endif
                VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_PROJECTED_PIXELS, 1u);
                if (!VoxelRasterPassesDepthPretestBits(pixel, ownerDepthBits, visibilityBuffer))
                {
                    VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED, 1u);
                    continue;
                }
                VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_QUEUED_PIXELS, 1u);
                float3 origin;
                float3 direction;
                VoxelRasterPixelRay(screen, ownerRays, pixel, origin, direction);
                const float depth = VoxelRasterEnterCell(origin, direction, at + 0.5f);
#if CLOD_VOXEL_RASTER_METRICS
                VoxelMetricAdd(CLOD_VM_CELL_STEPS, 1u);
#endif
                if (depth <= 0.0f)
                {
                    VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DDA_MISSES, 1u);
                    continue;
                }
                VoxelRasterWriteHit(pixel, depth, visibleClusterIndex, cubeOffset - lane + owner, visibilityBuffer);
            }
        }
#if CLOD_VOXEL_RASTER_METRICS
        VoxelMetricRound();
#endif
    }
#if CLOD_VOXEL_RASTER_METRICS
    g_voxelMetricBins = laneBins;
#endif
}
#endif

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// A cube over many pages, by the whole wave: finds the pages that take its layer, 32 at a time, and traces only those.
void VoxelRasterDrawPages(uint lane, int2 rectMin, int2 rectMax, uint nearDepthBits, in const VoxelRasterScreen screen, in const VoxelRasterCubeRays rays,
    uint2 cells, uint bounds, uint visibleClusterIndex, uint cubeOffset VOXEL_RASTER_OUTPUT_TARGET_PARAMS)
{
    const uint2 firstPage = uint2(rectMin) / kVsmPhysicalPageSize;
    const uint2 pages = uint2(rectMax) / kVsmPhysicalPageSize - firstPage + 1u;
    const uint pageCount = min(pages.x * pages.y, kVsmFixedVirtualPageCountPerAxis * kVsmFixedVirtualPageCountPerAxis);
    [loop]
    for (uint base = 0u; base < pageCount; base += 32u)
    {
        const uint index = base + lane;
        const uint2 page = firstPage + uint2(index % pages.x, index / pages.x);
        uint taking = WaveActiveBallot(index < pageCount && VoxelRasterPageTakesPixel(page * kVsmPhysicalPageSize, clipmapInfo, pageTable)).x;
        [loop]
        while (taking != 0u)
        {
            const uint2 corner = WaveReadLaneAt(page, firstbitlow(taking)) * kVsmPhysicalPageSize;
            taking &= taking - 1u;
            [loop]
            for (uint texel = lane; texel < kVsmPhysicalPageSize * kVsmPhysicalPageSize; texel += 32u)
            {
                const uint2 pixel = corner + uint2(texel % kVsmPhysicalPageSize, texel / kVsmPhysicalPageSize);
                if (all(int2(pixel) >= rectMin) && all(int2(pixel) <= rectMax))
                {
                    VoxelRasterDrawPixel(pixel, false, nearDepthBits, screen, rays, cells, bounds, visibleClusterIndex, cubeOffset VOXEL_RASTER_OUTPUT_TARGET_ARGS);
                }
            }
        }
    }
}
#endif

#if CLOD_VOXEL_RASTER_METRICS == 2
#include "CLodShaders/include/clodVoxelRasterExamine.hlsli"
#endif

#if !CLOD_VOXEL_RASTER_TILES
// What a rejected cube was read from, for the warning (CLodVoxelRasterGuard.cpp). Loads all of it again: the raster itself keeps nothing for this.
void VoxelRasterRecordRejected(uint visibleClusterIndex, uint cubeOffset)
{
    RWStructuredBuffer<uint> guard = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadCounter)];
    uint slot;
    InterlockedAdd(guard[CLOD_VOXEL_GUARD_FIRST + CLOD_VOXEL_GUARD_RECORDED], 1u, slot);
    if (slot >= CLOD_VOXEL_GUARD_RECORDS)
    {
        return;
    }
    ByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
    StructuredBuffer<uint2> transformIndices = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
    const uint4 packedCluster = CLodLoadVisibleClusterPacked(visibleClusters, visibleClusterIndex);
    const uint drawRecordIndex = CLodVisibleClusterInstanceID(packedCluster);
    const uint assemblyTransformIndex = transformIndices[visibleClusterIndex].x;
    const CLodPagePlace page = CLodPagePlaceOf(CLodVisibleClusterPage(packedCluster));
    const CLodVoxelPageHeader pageHeader = CLodLoadVoxelPageHeader(page.slabDescriptorIndex, page.slabByteOffset);
    const CLodVoxelClusterRecord cluster = CLodLoadVoxelClusterFromPage(
        page.slabDescriptorIndex, page.slabByteOffset, pageHeader.descriptorOffset, CLodVisibleClusterLocalMeshletIndex(packedCluster));
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(page.slabDescriptorIndex)];
    const uint4 record = slab.Load4(
        page.slabByteOffset + pageHeader.cubeRecordsOffset + (cluster.firstCube + cubeOffset) * CLOD_VOXEL_CUBE_RECORD_STRIDE);
    const row_major float4x4 model = ClodHostLoadInstanceTransform(ClodHostLoadDrawRecord(drawRecordIndex).instanceTransformIndex).model;

    uint words[CLOD_VOXEL_GUARD_RECORD_WORDS] = (uint[CLOD_VOXEL_GUARD_RECORD_WORDS])0;
    words[0] = visibleClusterIndex;
    words[1] = cubeOffset | (CLodVisibleClusterViewID(packedCluster) << 8u);
    words[2] = drawRecordIndex;
    words[3] = assemblyTransformIndex;
    words[4] = page.slabDescriptorIndex;
    words[5] = page.slabByteOffset;
    words[6] = CLodVisibleClusterLocalMeshletIndex(packedCluster) | (min(cluster.cubeCount, 0xFFFFu) << 16u);
    words[7] = asuint(cluster.aabbMinAndVoxelWidth.w);
    words[8] = asuint(model[0].x);
    words[9] = asuint(model[3].x);
    words[10] = record.y;
    words[11] = 0xFFFFFFFFu;
#if PSO_SKINNED
    const uint skinningSlot = CLodClusterSkinningRow(drawRecordIndex, ClodLoadMeshTemplateForDraw(drawRecordIndex).skinningInstanceSlot,
        assemblyTransformIndex, CLodVoxelClusterSkeletonSlot(cluster));
    words[11] = skinningSlot;
    if (ClodHostIsValidSkinningSlot(skinningSlot) && record.y != CLOD_VOXEL_STATIC_BONE_INDEX)
    {
        const ClodSkinningInfo info = ClodHostLoadSkinningInfo(skinningSlot);
        const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
        const uint joint = record.y < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + record.y) : CLodJointOfName(record.y);
        const row_major float4x4 skin = ClodHostLoadSkinMatrix(info, joint);
        words[12] = joint;
        words[13] = ClodHostSkinBoneIndex(info, joint);
        words[14] = ClodHostSkinBoneCount(info);
        words[15] = ClodHostSkinMatrixOffset(info);
        words[16] = ClodHostSkinPrevMatrixOffset(info);
        words[17] = asuint(skin[0].x);
        words[18] = asuint(skin[1].y);
        words[19] = asuint(skin[3].x);
    }
#endif
    const uint first = CLOD_VOXEL_GUARD_FIRST + CLOD_VOXEL_GUARD_RECORDED + 1u + slot * CLOD_VOXEL_GUARD_RECORD_WORDS;
    for (uint word = 0u; word < CLOD_VOXEL_GUARD_RECORD_WORDS; ++word)
    {
        guard[first + word] = words[word];
    }
}
#endif

// One group rasterizes one cluster. Every lane loads what the cluster's cubes share, then takes every 32nd cube. A group of a tile does the
// same for the tile's one cube, in every lane, and the lanes share the tile's pixels.
[WaveSize(32)]
[numthreads(32, 1, 1)]
void VoxelRasterCS(uint3 groupId : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID)
{
#if CLOD_VOXEL_RASTER_TILES
    RWStructuredBuffer<uint4> tiles = VoxelRasterTiles();
    const uint4 tile = tiles[1u + groupId.x];
    const uint workIndex = tile.x;
#else
    uint workIndex;
    if (!VoxelRasterGroupWork(groupId.xy, workIndex))
    {
        return;
    }
#endif
    // The queue names clusters of the visible list. The rest is read from there, as the resolve reads it.
    StructuredBuffer<CLodVoxelRasterWork> workRecords = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_WORK_RECORDS_DESCRIPTOR_INDEX];
    const uint visibleClusterIndex = workRecords[workIndex].visibleClusterIndex;
    ByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
    StructuredBuffer<uint2> transformIndices = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
    const uint4 packedCluster = CLodLoadVisibleClusterPacked(visibleClusters, visibleClusterIndex);
    const uint viewId = CLodVisibleClusterViewID(packedCluster);
    const uint lane = WaveGetLaneIndex();
#if CLOD_VOXEL_RASTER_METRICS == 1
    if (lane == 0u)
    {
        VoxelMetricFirstCluster(visibleClusterIndex);
    }
#elif CLOD_VOXEL_RASTER_METRICS == 2
    RWStructuredBuffer<uint> metricWords = VoxelMetricWords();
    const uint firstCluster = ~metricWords[VOXEL_METRIC_BLOCK + CLOD_VM_FIRST_CLUSTER];
#endif
    if (lane == 0u && !CLOD_VOXEL_RASTER_TILES)
    {
        VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_WORK_GROUPS, 1u);
        VoxelRasterTelemetryAdd(PSO_SKINNED ? WG_COUNTER_VOXEL_RASTER_SKINNED_WORK_GROUPS : WG_COUNTER_VOXEL_RASTER_RIGID_WORK_GROUPS, 1u);
    }

    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
    const ClodViewRasterInfo rasterInfo = viewRasterInfoBuffer[viewId];
    int2 pixelMin = int2(rasterInfo.scissorMinX, rasterInfo.scissorMinY);
    int2 pixelMax = int2(rasterInfo.scissorMaxX, rasterInfo.scissorMaxY) - 1;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    uint2 targetDims = uint2(rasterInfo.scissorMaxX, rasterInfo.scissorMaxY);
    StructuredBuffer<VsmClipmapInfo> clipmapInfos = VsmSlicesBuffer();
    VsmClipmapInfo clipmapInfo = (VsmClipmapInfo)0;
    StructuredBuffer<uint> viewSlices = VsmViewSlicesBuffer();
    if (!VsmTryGetClipmapInfoForView(viewId, viewSlices, clipmapInfos, clipmapInfo))
    {
        return;
    }
    RWTexture2DArray<uint> pageTable = ResourceDescriptorHeap[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX];
#if !PSO_SKINNED
    g_voxelRasterDynamicShadowLayer = CLodVisibleClusterUsesDynamicShadowLayer(packedCluster);
#endif
    RWTexture2D<uint> physicalPages = ResourceDescriptorHeap[
        g_voxelRasterDynamicShadowLayer ? CLOD_RASTER_VIRTUAL_SHADOW_DYNAMIC_PAGES_DESCRIPTOR_INDEX : CLOD_RASTER_VIRTUAL_SHADOW_PHYSICAL_PAGES_DESCRIPTOR_INDEX];
#else
    if (rasterInfo.visibilityUAVDescriptorIndex == 0xFFFFFFFFu)
    {
        return;
    }
    RWTexture2D<uint64_t> visibilityBuffer = ResourceDescriptorHeap[NonUniformResourceIndex(rasterInfo.visibilityUAVDescriptorIndex)];
    uint2 targetDims;
    visibilityBuffer.GetDimensions(targetDims.x, targetDims.y);
#endif

    // The cluster's cells: in the assembly's space for skinned cubes, whose bones pose there, in the view's for others.
    const uint drawRecordIndex = CLodVisibleClusterInstanceID(packedCluster);
    const uint assemblyTransformIndex = transformIndices[visibleClusterIndex].x;
    const CLodPagePlace page = CLodPagePlaceOf(CLodVisibleClusterPage(packedCluster));
    const CLodVoxelPageHeader pageHeader = CLodLoadVoxelPageHeader(page.slabDescriptorIndex, page.slabByteOffset);
    const CLodVoxelClusterRecord cluster = CLodLoadVoxelClusterFromPage(
        page.slabDescriptorIndex, page.slabByteOffset, pageHeader.descriptorOffset, CLodVisibleClusterLocalMeshletIndex(packedCluster));
    const ClodCullingCamera camera = ClodLoadCullingCamera(viewId);
    const row_major float4x4 model = ClodHostLoadInstanceTransform(ClodHostLoadDrawRecord(drawRecordIndex).instanceTransformIndex).model;
    const float3 modelFromCamera = model[3].xyz - camera.positionWorldSpace.xyz;
    const float3x3 worldToView = VoxelRasterWorldToView(camera.viewInverse);
    const float3x3 toView = mul((float3x3)model, worldToView);
    const float3 toViewOrigin = mul(modelFromCamera, worldToView);
    VoxelRasterCells clusterCells = VoxelRasterClusterCells(LoadAssemblyTransformOrIdentity(assemblyTransformIndex), cluster.aabbMinAndVoxelWidth);
#if PSO_SKINNED
    const uint skinningSlot = CLodClusterSkinningRow(drawRecordIndex, ClodLoadMeshTemplateForDraw(drawRecordIndex).skinningInstanceSlot,
        assemblyTransformIndex, CLodVoxelClusterSkeletonSlot(cluster));
    const bool posed = ClodHostIsValidSkinningSlot(skinningSlot);
    const ClodSkinningInfo skinningInfo = ClodHostLoadSkinningInfo(posed ? skinningSlot : 0u);
    const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
#else
    clusterCells = VoxelRasterTransformCells(clusterCells, toView, toViewOrigin);
#endif

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // A local light face renders into each of its mips, at the mip's resolution, where the mip sits on its slice's canvas. The sun's clips
    // are one pass.
    const bool localFace = VsmClipmapIsLocal(clipmapInfo);
    const uint firstSlice = clipmapInfo.pageTableLayer;
#if CLOD_VOXEL_RASTER_TILES
    const uint firstMip = tile.y >> 8u;
    const uint mipCount = firstMip + 1u;
#else
    const uint firstMip = 0u;
    const uint mipCount = localFace ? kVsmLocalMipCount : 1u;
#endif
    [loop]
    for (uint mip = firstMip; mip < mipCount; ++mip)
    {
    if (localFace)
    {
        clipmapInfo = clipmapInfos[firstSlice + VsmLocalMipSliceOffset(mip)];
        targetDims = (kVsmFixedVirtualResolution >> mip).xx;
        pixelMin = int2(0, 0);
        pixelMax = int2(targetDims) - 1;
        g_voxelRasterVirtualShadowPixelOffset = VsmLocalMipPageOrigin(mip) * kVsmPhysicalPageSize;
    }
#endif
    const VoxelRasterScreen screen = VoxelRasterBuildScreen(camera.projectionInverse, camera.isOrtho != 0u, targetDims, pixelMin, pixelMax);
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(page.slabDescriptorIndex)];
    const uint firstCubeAddress = page.slabByteOffset + pageHeader.cubeRecordsOffset + cluster.firstCube * CLOD_VOXEL_CUBE_RECORD_STRIDE;

    const uint cubeCount = min(cluster.cubeCount, CLOD_VOXEL_MAX_CUBES_PER_CLUSTER);
#if CLOD_VOXEL_RASTER_METRICS == 2
    uint clusterFates = 0u;
    uint2 clusterBins = g_voxelMetricBins;
#endif
#if CLOD_VOXEL_RASTER_TILES
    const uint cubeOffset = tile.y & 0xFFu;
#else
    [loop]
    for (uint cubeOffset = lane; cubeOffset < ((cubeCount + 31u) & ~31u); cubeOffset += 32u)
#endif
    {
        int2 rectMin = 0;
        int2 rectMax = 0;
        float nearDepth = 0.0f;
        bool testPage = false;
        uint pixelCount = 0u;
        uint2 cells = 0u;
        uint bounds = 0u;
        VoxelRasterCubeRays rays = (VoxelRasterCubeRays)0;
        bool direct = false;
#if CLOD_VOXEL_RASTER_METRICS == 2
        uint fate = CLOD_VM_FATE_NO_PAGE; // of a cube without pixels to look at
#endif
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        VoxelRasterCellPlaces places = (VoxelRasterCellPlaces)0;
#endif
        if (cubeOffset < cubeCount)
        {
            const uint address = firstCubeAddress + cubeOffset * CLOD_VOXEL_CUBE_RECORD_STRIDE;
            const uint4 record = slab.Load4(address);
            bounds = slab.Load(address + CLOD_VOXEL_CUBE_RECORD_ACTIVE_BOUNDS_BYTE_OFFSET);
            cells = record.zw;
            VoxelRasterCells cubeCells = VoxelRasterCubeCells(clusterCells, CLodVoxelDecodeCubeCoord(record.x));
#if PSO_SKINNED
            if (posed && record.y != CLOD_VOXEL_STATIC_BONE_INDEX)
            {
                const uint joint = record.y < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + record.y) : CLodJointOfName(record.y);
                const row_major float4x4 skin = ClodHostLoadSkinMatrix(skinningInfo, joint);
                cubeCells = VoxelRasterTransformCells(cubeCells, (float3x3)skin, skin[3].xyz);
            }
            cubeCells = VoxelRasterTransformCells(cubeCells, toView, toViewOrigin);
#endif
            const VoxelRasterCube cube = VoxelRasterViewCube(cubeCells);
#if CLOD_VOXEL_RASTER_METRICS
            g_voxelMetricBins = VoxelMetricBinsOf(screen, cube);
#endif
#if !CLOD_VOXEL_RASTER_TILES
            VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_PREPARED_CUBE_CANDIDATES, 1u);
#if CLOD_VOXEL_RASTER_METRICS == 1
            VoxelMetricAdd(CLOD_VM_CELLS, countbits(cells.x) + countbits(cells.y));
#endif
#endif
            const uint3 cellMin = VoxelRasterBoundsMin(bounds);
            const uint3 cellEnd = VoxelRasterBoundsEnd(bounds);
            if (any(cells != 0u) && VoxelRasterCubePixels(screen, cube, float3(cellMin), float3(cellEnd), rectMin, rectMax, nearDepth))
            {
                const int2 size = rectMax - rectMin + 1;
                pixelCount = uint(size.x) * uint(size.y);
                rays = VoxelRasterBuildCubeRays(cube);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                // Most cubes lie in one page, and one test decides for all of the cube.
                testPage = any(uint2(rectMin) / kVsmPhysicalPageSize != uint2(rectMax) / kVsmPhysicalPageSize);
                if (!testPage && !VoxelRasterPageTakesPixel(uint2(rectMin), clipmapInfo, pageTable))
                {
                    pixelCount = 0u;
                }
#endif
#if !CLOD_VOXEL_RASTER_TILES
                const uint3 span = cellEnd - cellMin;
                VoxelRasterTelemetryRecordDistribution(
                    nearDepth, float(max(size.x, size.y)) / float(max(span.x, max(span.y, span.z))), countbits(cells.x) + countbits(cells.y));
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW && CLOD_VOXEL_RASTER_METRICS != 2
                if (VoxelRasterPlaceCells(screen, cube, places))
                {
                    const float2 width = places.reach * 2.0f;
                    direct = width.x * width.y < CLOD_VOXEL_RASTER_DIRECT_CELL_PIXELS;
                }
#endif
                VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_PROJECTED_PIXELS, direct ? 0u : pixelCount);
#endif
            }
            else
            {
                VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_SCISSOR_REJECTED, 1u);
#if CLOD_VOXEL_RASTER_METRICS == 2
                fate = VoxelRasterUnplacedFate(screen, cube, float3(cellMin), float3(cellEnd), cells);
#endif
            }
        }

        const uint nearDepthBits = asuint(nearDepth) >> 1u;
#if CLOD_VOXEL_RASTER_METRICS == 2
        VoxelRasterFound found = (VoxelRasterFound)0;
        const bool large = pixelCount > CLOD_VOXEL_RASTER_LARGE_CUBE_PIXELS;
        for (uint i = 0u; i < (large ? 0u : pixelCount); ++i)
        {
            const uint width = uint(rectMax.x - rectMin.x + 1);
            VoxelRasterExaminePixel(uint2(rectMin) + uint2(i % width, i / width), screen, rays, cells, bounds, visibleClusterIndex, cubeOffset,
                firstCluster, found VOXEL_RASTER_OUTPUT_TARGET_ARGS);
        }
        VoxelRasterCountFound(found);
        fate = pixelCount != 0u ? VoxelRasterFate(found.flags) : fate;
        uint largeLanes = WaveActiveBallot(large).x;
        while (largeLanes != 0u)
        {
            const uint owner = firstbitlow(largeLanes);
            largeLanes &= largeLanes - 1u;
            const int2 ownerMin = WaveReadLaneAt(rectMin, owner);
            const uint width = uint(WaveReadLaneAt(rectMax.x, owner) - ownerMin.x + 1);
            const uint count = WaveReadLaneAt(pixelCount, owner);
            const uint2 ownerCells = WaveReadLaneAt(cells, owner);
            const uint ownerBounds = WaveReadLaneAt(bounds, owner);
            VoxelRasterCubeRays ownerRays;
            ownerRays.origin = WaveReadLaneAt(rays.origin, owner);
            ownerRays.perX = WaveReadLaneAt(rays.perX, owner);
            ownerRays.perY = WaveReadLaneAt(rays.perY, owner);
            ownerRays.perDepth = WaveReadLaneAt(rays.perDepth, owner);
            const uint2 ownerBins = WaveReadLaneAt(g_voxelMetricBins, owner);
            if (!VoxelRasterRaysUsable(ownerRays) || count > CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS)
            {
                fate = lane == owner ? CLOD_VM_FATE_LARGE : fate;
                continue;
            }
            found = (VoxelRasterFound)0;
            for (uint i = lane; i < count; i += 32u)
            {
                VoxelRasterExaminePixel(uint2(ownerMin) + uint2(i % width, i / width), screen, ownerRays, ownerCells, ownerBounds, visibleClusterIndex,
                    cubeOffset - lane + owner, firstCluster, found VOXEL_RASTER_OUTPUT_TARGET_ARGS);
            }
            const uint2 laneBins = g_voxelMetricBins;
            g_voxelMetricBins = ownerBins;
            VoxelRasterCountFound(found);
            g_voxelMetricBins = laneBins;
            uint flags = 0u;
            for (uint flag = VOXEL_FOUND_VISIBLE; flag <= VOXEL_FOUND_NO_PAGE; flag <<= 1u)
            {
                const uint lanes = WaveActiveBallot((found.flags & flag) != 0u).x;
                flags |= lanes != 0u ? flag : 0u;
            }
            fate = lane == owner ? VoxelRasterFate(flags) : fate;
        }
        if (cubeOffset < cubeCount)
        {
            VoxelMetricAdd(CLOD_VM_CUBE_FATES + fate, 1u);
            clusterFates |= 1u << fate;
            clusterBins = cubeOffset == 0u ? g_voxelMetricBins : clusterBins;
        }
#elif CLOD_VOXEL_RASTER_TILES
        if (pixelCount != 0u)
        {
            rectMin = int2(tile.z & 0xFFFFu, tile.z >> 16u);
            rectMax = int2(tile.w & 0xFFFFu, tile.w >> 16u);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            VoxelRasterDrawPages(lane, rectMin, rectMax, nearDepthBits, screen, rays, cells, bounds, visibleClusterIndex, cubeOffset VOXEL_RASTER_OUTPUT_TARGET_ARGS);
#else
            const uint2 size = uint2(rectMax - rectMin) + 1u;
            [loop]
            for (uint i = lane; i < size.x * size.y; i += 32u)
            {
                VoxelRasterDrawPixel(uint2(rectMin) + uint2(i % size.x, i / size.x), false, nearDepthBits, screen, rays, cells, bounds, visibleClusterIndex,
                    cubeOffset VOXEL_RASTER_OUTPUT_TARGET_ARGS);
            }
#endif
        }
#else
        const bool large = !direct && pixelCount > CLOD_VOXEL_RASTER_LARGE_CUBE_PIXELS;
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        uint cellCount = 0u;
        if (direct)
        {
#if CLOD_VOXEL_RASTER_METRICS
            VoxelMetricAdd(CLOD_VM_CUBES_DIRECT, 1u);
#endif
            if (!VoxelRasterCubeSeen(rectMin, rectMax, pixelCount, nearDepthBits, visibilityBuffer))
            {
                VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_PROJECTED_PIXELS, pixelCount);
                VoxelRasterTelemetryAdd(WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED, pixelCount);
#if CLOD_VOXEL_RASTER_METRICS
                VoxelMetricAdd(CLOD_VM_CUBES_BEHIND, 1u);
#endif
            }
            else
            {
                cellCount = countbits(cells.x) + countbits(cells.y);
            }
        }
        VoxelRasterDrawCells(lane, cellCount, places, rectMin, rectMax, nearDepthBits, screen, rays, cells, visibleClusterIndex, cubeOffset, visibilityBuffer);
#endif
        // A small cube is its lane's.
        if (!direct && !large)
        {
            int2 pixel = rectMin;
            [loop]
            for (uint i = 0u; i < pixelCount; ++i)
            {
                VoxelRasterDrawPixel(uint2(pixel), testPage, nearDepthBits, screen, rays, cells, bounds, visibleClusterIndex, cubeOffset VOXEL_RASTER_OUTPUT_TARGET_ARGS);
                ++pixel.x;
                if (pixel.x > rectMax.x)
                {
                    pixel.x = rectMin.x;
                    ++pixel.y;
                }
            }
        }
#if CLOD_VOXEL_RASTER_METRICS
        VoxelMetricRound();
#endif
        // All lanes take the pixels of a large one together.
        uint largeLanes = WaveActiveBallot(large).x;
        [loop]
        while (largeLanes != 0u)
        {
            const uint owner = firstbitlow(largeLanes);
            largeLanes &= largeLanes - 1u;
            const int2 ownerMin = WaveReadLaneAt(rectMin, owner);
            const uint width = uint(WaveReadLaneAt(rectMax.x, owner) - ownerMin.x + 1);
            const uint count = WaveReadLaneAt(pixelCount, owner);
            const uint ownerDepthBits = WaveReadLaneAt(nearDepthBits, owner);
            const bool ownerTestPage = WaveReadLaneAt(testPage, owner);
            const uint2 ownerCells = WaveReadLaneAt(cells, owner);
            const uint ownerBounds = WaveReadLaneAt(bounds, owner);
            VoxelRasterCubeRays ownerRays;
            ownerRays.origin = WaveReadLaneAt(rays.origin, owner);
            ownerRays.perX = WaveReadLaneAt(rays.perX, owner);
            ownerRays.perY = WaveReadLaneAt(rays.perY, owner);
            ownerRays.perDepth = WaveReadLaneAt(rays.perDepth, owner);
            const uint ownerCube = cubeOffset - lane + owner;
#if CLOD_VOXEL_RASTER_METRICS
            const uint2 laneBins = g_voxelMetricBins;
            const uint2 ownerBins = WaveReadLaneAt(g_voxelMetricBins, owner);
#endif
            // Of bad data (a bone matrix that is not a number, or was overwritten) every cube covers the whole view.
            if (!VoxelRasterRaysUsable(ownerRays))
            {
                if (lane == 0u)
                {
                    RWStructuredBuffer<uint4> tiles = VoxelRasterTiles();
                    InterlockedAdd(tiles[0].y, 1u);
                    VoxelRasterRecordRejected(visibleClusterIndex, ownerCube);
                }
                continue;
            }
            if (count > CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS)
            {
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                const uint tileMip = mip;
#else
                const uint tileMip = 0u;
#endif
                VoxelRasterQueueTiles(lane, workIndex, ownerCube | (tileMip << 8u), ownerMin, WaveReadLaneAt(rectMax, owner));
                continue;
            }
#if CLOD_VOXEL_RASTER_METRICS
            g_voxelMetricBins = ownerBins;
#endif
            [loop]
            for (uint i = lane; i < count; i += 32u)
            {
                VoxelRasterDrawPixel(uint2(ownerMin) + uint2(i % width, i / width), ownerTestPage, ownerDepthBits, screen, ownerRays, ownerCells, ownerBounds,
                    visibleClusterIndex, ownerCube VOXEL_RASTER_OUTPUT_TARGET_ARGS);
            }
#if CLOD_VOXEL_RASTER_METRICS
            g_voxelMetricBins = laneBins;
            g_voxelMetricLanePixels = 0u;
#endif
        }
#endif
    }
#if CLOD_VOXEL_RASTER_METRICS == 2
    uint clusterFate = cubeCount != 0u ? CLOD_VM_FATES : CLOD_VM_FATE_EMPTY;
    for (uint other = CLOD_VM_FATES; other-- > 0u;)
    {
        const uint lanes = WaveActiveBallot(((clusterFates >> other) & 1u) != 0u).x;
        clusterFate = lanes != 0u ? other : clusterFate;
    }
    if (lane == 0u)
    {
        g_voxelMetricBins = clusterBins;
        VoxelMetricAdd(CLOD_VM_CLUSTER_FATES + clusterFate, 1u);
    }
#endif
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    }
#endif
}
