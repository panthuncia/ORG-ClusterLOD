#ifndef CLOD_VOXEL_RASTER_EXAMINE_HLSLI
#define CLOD_VOXEL_RASTER_EXAMINE_HLSLI

// What became of the cubes a phase drew: voxelSoftwareRaster.hlsl with CLOD_VOXEL_RASTER_METRICS 2 includes this behind its page and depth
// functions. Each cube's box is gone through without a depth test, and the picture, finished for the phase, says whose each pixel is.

static const uint VOXEL_FOUND_VISIBLE = 1u;
static const uint VOXEL_FOUND_BEHIND_SAME = 2u;
static const uint VOXEL_FOUND_BEHIND_BEFORE = 4u;
static const uint VOXEL_FOUND_NO_PAGE = 8u;

struct VoxelRasterFound
{
    uint box;
    uint covered;
    uint final;
    uint flags; // VOXEL_FOUND_*
};

// Why a cube has no pixel to look at.
uint VoxelRasterUnplacedFate(in const VoxelRasterScreen screen, in const VoxelRasterCube cube, float3 cellMin, float3 cellEnd, uint2 cells)
{
    if (all(cells == 0u))
    {
        return CLOD_VM_FATE_EMPTY;
    }
    // The same box without the screen's sides: none then, either it is behind the camera or no pixel's center is in it.
    VoxelRasterScreen endless = screen;
    endless.pixelMin = -(1 << 24);
    endless.pixelMax = 1 << 24;
    int2 rectMin;
    int2 rectMax;
    float nearDepth;
    const bool somewhere = VoxelRasterCubePixels(endless, cube, cellMin, cellEnd, rectMin, rectMax, nearDepth);
    const float3 middle = (cellMin + cellEnd) * 0.5f;
    const float depth = cube.corner.z + middle.x * cube.edgeX.z + middle.y * cube.edgeY.z + middle.z * cube.edgeZ.z;
    const float2 place = (rectMin + rectMax) * 0.5f;
    const bool inside = depth > 0.0f && all(place >= float2(screen.pixelMin) - 0.5f) && all(place <= float2(screen.pixelMax) + 0.5f);
    return !somewhere && inside ? CLOD_VM_FATE_BETWEEN : CLOD_VM_FATE_OFF_SCREEN;
}

uint VoxelRasterFate(uint flags)
{
    return (flags & VOXEL_FOUND_VISIBLE) != 0u ? CLOD_VM_FATE_VISIBLE
        : (flags & VOXEL_FOUND_BEHIND_SAME) != 0u ? CLOD_VM_FATE_BEHIND_SAME
        : (flags & VOXEL_FOUND_BEHIND_BEFORE) != 0u ? CLOD_VM_FATE_BEHIND_BEFORE
        : (flags & VOXEL_FOUND_NO_PAGE) != 0u ? CLOD_VM_FATE_NO_PAGE
        : CLOD_VM_FATE_MISSED;
}

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// Whether the page under a pixel has just this depth there: VoxelRasterWriteVirtualShadow's way to the texel.
bool VoxelRasterShadowHolds(uint2 pixel, float linearDepth, VsmClipmapInfo clipmapInfo, RWTexture2DArray<uint> pageTable, RWTexture2D<uint> physicalPages)
{
    const float2 shadowUv = (float2(pixel + g_voxelRasterVirtualShadowPixelOffset) + 0.5f) / float(kVsmFixedVirtualResolution);
    const uint3 pageCoords = uint3(VsmWrappedPageCoords(VsmVirtualPageCoordsFromUv(shadowUv, clipmapInfo), clipmapInfo), clipmapInfo.pageTableLayer);
    const uint physicalPageIndex = pageTable[pageCoords] & kVsmPhysicalPageIndexMask;
    const uint2 virtualTexelCoords = VsmVirtualTexelCoordsFromUv(shadowUv, clipmapInfo);
    const uint2 atlasPixel = VsmPhysicalAtlasPixel(physicalPageIndex, virtualTexelCoords, physicalPages);
    const float depth = g_voxelRasterDynamicShadowLayer ? VsmDepthToCachedPageSpace(linearDepth, physicalPageIndex) : linearDepth;
    return physicalPages[atlasPixel] == VsmEncodeDepth(depth, clipmapInfo);
}
#endif

void VoxelRasterExaminePixel(uint2 pixel, in const VoxelRasterScreen screen, in const VoxelRasterCubeRays rays, uint2 cells, uint bounds,
    uint visibleClusterIndex, uint cubeOffset, uint firstCluster, inout VoxelRasterFound found VOXEL_RASTER_OUTPUT_TARGET_PARAMS)
{
    ++found.box;
    float3 origin;
    float3 direction;
    VoxelRasterPixelRay(screen, rays, pixel, origin, direction);
    uint cellIndex;
    const float depth = VoxelRasterFirstCell(origin, direction, cells, bounds, cellIndex);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if (depth <= 0.0f)
    {
        return;
    }
    ++found.covered;
    if (!VoxelRasterPageTakesPixel(pixel, clipmapInfo, pageTable))
    {
        found.flags |= VOXEL_FOUND_NO_PAGE;
        return;
    }
    const bool mine = VoxelRasterShadowHolds(pixel, depth, clipmapInfo, pageTable, physicalPages);
    const bool same = false;
#else
    float unused;
    uint owner;
    uint part;
    UnpackVisKey(visibilityBuffer[pixel], unused, owner, part);
    const bool mine = owner == visibleClusterIndex && part == cubeOffset;
    // A cube drawn cell by cell can have a pixel at its edge that the trace passes by.
    if (depth <= 0.0f && !mine)
    {
        return;
    }
    ++found.covered;
    bool same = false;
    if (!mine && !ClodVisKeyIsExternal(owner) && owner >= firstCluster)
    {
        ByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
        same = CLodVisibleClusterIsVoxel(CLodLoadVisibleClusterPacked(visibleClusters, owner));
    }
#endif
    found.final += mine ? 1u : 0u;
    found.flags |= mine ? VOXEL_FOUND_VISIBLE : same ? VOXEL_FOUND_BEHIND_SAME : VOXEL_FOUND_BEHIND_BEFORE;
}

void VoxelRasterCountFound(in const VoxelRasterFound found)
{
    VoxelMetricAdd(CLOD_VM_BOX_PIXELS, found.box);
    VoxelMetricAdd(CLOD_VM_COVERED_PIXELS, found.covered);
    VoxelMetricAdd(CLOD_VM_FINAL_PIXELS, found.final);
}

#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// The camera's visibility buffer: the first view's that has one.
bool VoxelRasterPicture(out uint descriptor, out uint2 size)
{
    StructuredBuffer<ClodViewRasterInfo> views = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
    uint count;
    uint stride;
    views.GetDimensions(count, stride);
    descriptor = 0xFFFFFFFFu;
    size = 0u;
    for (uint view = 0u; view < min(count, 64u) && descriptor == 0xFFFFFFFFu; ++view)
    {
        descriptor = views[view].visibilityUAVDescriptorIndex;
    }
    if (descriptor != 0xFFFFFFFFu)
    {
        RWTexture2D<uint64_t> visibilityBuffer = ResourceDescriptorHeap[NonUniformResourceIndex(descriptor)];
        visibilityBuffer.GetDimensions(size.x, size.y);
    }
    return descriptor != 0xFFFFFFFFu;
}

[numthreads(1, 1, 1)]
void VoxelRasterPictureArgsCS()
{
    uint descriptor;
    uint2 size;
    VoxelRasterPicture(descriptor, size);
    RWStructuredBuffer<CLodVoxelRasterDispatchCommand> args = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_INDIRECT_ARGS_DESCRIPTOR_INDEX];
    args[0].dispatchX = (size.x + 7u) / 8u;
    args[0].dispatchY = (size.y + 7u) / 8u;
    args[0].dispatchZ = 1u;
}

// The pixels voxels have in the picture, whoever drew them: what CLOD_VM_FINAL_PIXELS must add up to.
groupshared uint g_voxelPicturePixels;

[numthreads(8, 8, 1)]
void VoxelRasterPictureCS(uint3 pixel : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    if (index == 0u)
    {
        g_voxelPicturePixels = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint descriptor;
    uint2 size;
    if (VoxelRasterPicture(descriptor, size) && all(pixel.xy < size))
    {
        RWTexture2D<uint64_t> visibilityBuffer = ResourceDescriptorHeap[NonUniformResourceIndex(descriptor)];
        float depth;
        uint owner;
        uint part;
        UnpackVisKey(visibilityBuffer[pixel.xy], depth, owner, part);
        ByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_RASTER_VOXEL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
        if (!ClodVisKeyIsExternal(owner) && CLodVisibleClusterIsVoxel(CLodLoadVisibleClusterPacked(visibleClusters, owner)))
        {
            InterlockedAdd(g_voxelPicturePixels, 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (index == 0u && g_voxelPicturePixels != 0u)
    {
        RWStructuredBuffer<uint> words = VoxelMetricWords();
        InterlockedAdd(words[VOXEL_METRIC_BLOCK + CLOD_VM_PICTURE], g_voxelPicturePixels);
    }
}
#endif

#endif // CLOD_VOXEL_RASTER_EXAMINE_HLSLI
