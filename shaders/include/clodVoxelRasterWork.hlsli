#ifndef CLOD_VOXEL_RASTER_WORK_HLSLI
#define CLOD_VOXEL_RASTER_WORK_HLSLI

// Raster work for the voxel clusters of a leaf that draws.

#include "CLodShaders/include/clodTraversal.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodPageWalk.hlsli"

// Whether CLodAppendVoxelRasterClusterWork computes the live bounds of skinned clusters; without them the clusters pass its
// tests. A shadow traversal kernel with both this bone loop and CLodResolveAnimatedNodeCullSphere's hangs NVIDIA GPUs (driver
// 621.14), even when no thread gets here (Materials_Cutover.md W308). Pure compute has a kernel for it (computeCulling.hlsl);
// work graph shadows go without: the leaf's live bounds passed the same tests.
#ifndef CLOD_VOXEL_CLUSTER_LIVE_BOUNDS
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
#define CLOD_VOXEL_CLUSTER_LIVE_BOUNDS 0
#else
#define CLOD_VOXEL_CLUSTER_LIVE_BOUNDS 1
#endif
#endif

// Whether, and with how many texels, CLodAppendVoxelRasterClusterWork tests each cluster of a camera's view for occlusion
// (computeCulling.hlsl). Work graphs go without: their phase 2 takes the replayed clusters for triangles'.
#ifndef CLOD_VOXEL_CLUSTER_OCCLUSION
#define CLOD_VOXEL_CLUSTER_OCCLUSION 0
#endif

#if CLOD_WG_ENABLE_VOXEL_OUTPUT
_Static_assert(sizeof(CLodVoxelRasterWork) == CLOD_VOXEL_RASTER_WORK_STRIDE, "the program and this shader disagree on the voxel queue's entry");

#if CLOD_VOXEL_CLUSTER_OCCLUSION && !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// Whether a voxel cluster's sphere is behind the depth: in phase 1 that of the last frame, seen with its matrices, in phase 2 what phase 1
// of this frame drew. The sphere is where the cluster is now, in both: phase 1 may be wrong either way, and phase 2 looks again at what it
// put off. The last pose is not computed, as a kernel with two bone loops can hang the GPU (W308).
bool CLodVoxelClusterOccluded(uint viewId, float3 worldCenter, float worldRadius)
{
    if (!CLodWorkGraphOcclusionEnabled())
    {
        return false;
    }
    StructuredBuffer<CLodViewDepthSRVIndex> depths = ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
    const uint depth = depths[viewId].linearDepthSRVIndex;
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera camera = cameras[viewId];
    if (depth == 0u || camera.isOrtho)
    {
        return false;
    }
    row_major matrix depthView = camera.prevView;
    row_major matrix depthProjection = camera.prevUnjitteredProjection;
    if (CLodWorkGraphIsPhase2())
    {
        depthView = camera.view;
        depthProjection = camera.projection;
    }
    return CLodSphereOccludedBySpan(camera, mul(float4(worldCenter, 1.0f), depthView).xyz, worldRadius, depth, depthProjection,
        float(CLOD_VOXEL_CLUSTER_OCCLUSION), CLOD_VOXEL_CLUSTER_OCCLUSION + 2u);
}
#endif

void CLodAppendVoxelRasterClusterWork(
    CLodMeshMetadata clodMeshMetadata,
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint viewId,
    uint voxelPageAddress,
    CLodVoxelPageHeader voxelPageHeader,
    uint firstCluster, // these are in the page
    uint clusterCount,
    uint materialSlot,
    float4x4 objectModelMatrix,
    float lodUniformScale,
    ClodCamera cullCamera,
    bool clusterDirtyPageCullingEnabled)
{
    const ClodMeshTemplate voxelTemplate = ClodLoadMeshTemplateForDraw(drawRecordIndex);
    const uint voxelPaletteIndex = CLodTemplateHasPalette(voxelTemplate)
        ? CLodAssemblyMaterialBase(assemblyTransformIndex) + materialSlot
        : 0u;
    if (clusterCount == 0u)
    {
        return;
    }
#if CLOD_ROUTES
    const uint voxelRoutes = CLodClusterRoutes(voxelTemplate, CLodTemplateRoutes(voxelTemplate), voxelPaletteIndex);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if ((voxelRoutes & CLOD_ROUTE_NO_SHADOW_MAP) != 0u)
#else
    // No pass draws the voxels of a surface that does not write depth.
    if ((voxelRoutes & CLOD_ROUTE_LATE_MASK) != 0u)
#endif
    {
        return;
    }
#endif
#if CLOD_SKIP_RT_COVERED
    // Rays draw this part of the root; only its displaced materials, and what clips move, are raster's.
    const bool raysDrawStill = CLodDrawIsRayTracingCovered(voxelTemplate, clodMeshMetadata) &&
        !ClodHostHasMeaningfulDisplacement(CLodClusterRasterMaterial(voxelTemplate, voxelPaletteIndex));
    if (raysDrawStill && !CLodMeshPosedByClips(clodMeshMetadata.vertexFlags))
    {
        return;
    }
#endif

    const CLodPagePlace voxelPage = CLodPagePlaceOf(voxelPageAddress);

    const ClodMeshTemplate voxelInstanceData = ClodLoadMeshTemplateForDraw(drawRecordIndex);
    bool voxelUsesDynamicSkinnedRaster = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    const bool instanceInvalidatedThisFrame = CLodVirtualShadowInstanceInvalidatedThisFrame(drawRecordIndex);
    voxelUsesDynamicSkinnedRaster =
        CLodVirtualShadowViewDeformsMesh(viewId, clodMeshMetadata.vertexFlags) ||
        instanceInvalidatedThisFrame;
#endif
    const uint voxelSkinningInstanceSlot = voxelUsesDynamicSkinnedRaster
        ? CLodClusterSkinningRow(
            drawRecordIndex, voxelInstanceData.skinningInstanceSlot, assemblyTransformIndex, 0u)
        : 0xFFFFFFFFu;

    StructuredBuffer<CLodVoxelRasterQueueDescriptors> queueDescriptorBuffer =
        ResourceDescriptorHeap[ResourceDescriptorIndex(CLOD_WG_VOXEL_RASTER_QUEUE_DESCRIPTOR_BUFFER_ID)];
    const CLodVoxelRasterQueueDescriptors queueDescriptors = queueDescriptorBuffer[0];
    if (queueDescriptors.rigidWorkRecordsUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.rigidWorkRecordCounterUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.skinnedWorkRecordsUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.skinnedWorkRecordCounterUAVDescriptorIndex == 0xFFFFFFFFu)
    {
        WGTelemetryAdd(WG_COUNTER_VOXEL_RASTER_QUEUE_OVERFLOW, 1);
        return;
    }

    RWStructuredBuffer<CLodVoxelRasterWork> rigidWorkRecords =
        ResourceDescriptorHeap[queueDescriptors.rigidWorkRecordsUAVDescriptorIndex];
    RWStructuredBuffer<uint> rigidWorkRecordCounter =
        ResourceDescriptorHeap[queueDescriptors.rigidWorkRecordCounterUAVDescriptorIndex];
    RWStructuredBuffer<CLodVoxelRasterWork> skinnedWorkRecords =
        ResourceDescriptorHeap[queueDescriptors.skinnedWorkRecordsUAVDescriptorIndex];
    RWStructuredBuffer<uint> skinnedWorkRecordCounter =
        ResourceDescriptorHeap[queueDescriptors.skinnedWorkRecordCounterUAVDescriptorIndex];
    globallycoherent RWByteAddressBuffer visibleClusters =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint2> visibleClusterTransformIndices =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> visibleClusterCounter =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState =
        ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> phase1HWBaseCounter = ResourceDescriptorHeap[CLOD_WG_HW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX];
    const uint phase1HWBase = CLodWorkGraphIsPhase2() ? phase1HWBaseCounter.Load(0) : 0u;

    uint appendedCount = 0u;
    uint droppedCount = 0u;
    // visibleClusterCombinedCount runs over both phases, so its limit is the whole buffer (ClusterCullBody).
    const uint visibleClusterWriteCapacity = CLOD_WG_VISIBLE_CLUSTERS_CAPACITY;

    for (uint clusterIndex = 0u; clusterIndex < clusterCount; ++clusterIndex)
    {
        const uint pageLocalClusterIndex = firstCluster + clusterIndex;
        const CLodVoxelClusterRecord voxelCluster = CLodLoadVoxelClusterFromPage(
            voxelPage.slabDescriptorIndex,
            voxelPage.slabByteOffset,
            voxelPageHeader.descriptorOffset,
            pageLocalClusterIndex);
        const CLodClusterCullHeader clusterCullHeader = CLodVoxelCullHeader(voxelCluster);
        const uint clusterPrimitiveCount = clusterCullHeader.primitiveCountAndRefinedGroup & 0xFFFFu;
        if (clusterPrimitiveCount == 0u || clusterPrimitiveCount > CLOD_VOXEL_MAX_CUBES_PER_CLUSTER)
        {
            continue;
        }

        const uint clusterCullFlags = CLodClusterCullFlags(clusterCullHeader);
        const uint clusterBoneCount = CLodClusterCullBoneCount(clusterCullHeader);
        const bool clusterHasSkinnedCubes =
            (clusterCullFlags & CLOD_CLUSTER_CULL_FLAG_ANIMATED) != 0u;
#if CLOD_SKIP_RT_COVERED
        if (raysDrawStill && !clusterHasSkinnedCubes)
        {
            continue;
        }
#endif
        const bool clusterUsesSkinnedCubes =
            clusterHasSkinnedCubes && voxelUsesDynamicSkinnedRaster;
        const bool clusterBoneOverflow =
            (clusterCullFlags & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u;
        bool hasConservativeClusterBounds = !clusterUsesSkinnedCubes;
        ClodBoundingSphere evaluatedClusterBounds = { clusterCullHeader.bounds };
        const uint clusterSkinningRow = clusterUsesSkinnedCubes
            ? CLodClusterSkinningRowInBatch(
                voxelSkinningInstanceSlot, drawRecordIndex, voxelInstanceData.skinningInstanceSlot, assemblyTransformIndex,
                CLodVoxelClusterSkeletonSlot(voxelCluster))
            : voxelSkinningInstanceSlot;
#if CLOD_SKIP_RT_COVERED
        if (raysDrawStill && !CLodClusterPosedByClips(clodMeshMetadata.vertexFlags, clusterSkinningRow))
        {
            continue;
        }
#endif
#if CLOD_VOXEL_CLUSTER_LIVE_BOUNDS
        if (clusterUsesSkinnedCubes && !clusterBoneOverflow && clusterBoneCount != 0u &&
            ClodHostIsValidSkinningSlot(clusterSkinningRow))
        {
            CLodMeshletDescriptor boundsDescriptor = (CLodMeshletDescriptor)0;
            boundsDescriptor.bounds = clusterCullHeader.bounds;
            boundsDescriptor.bonesAndSkeletonSlot = clusterCullHeader.bonesAndSkeletonSlot;
            boundsDescriptor.kindFlagsAndBoneCount = clusterCullHeader.kindFlagsAndBoneCount;
            CLodPageHeader boundsPageHeader = (CLodPageHeader)0;
            boundsPageHeader.boneIndexStreamOffset = voxelPageHeader.boneIndexStreamOffset;
            const ClodBoundingSphere liveBounds = CLodComputeSkinnedMeshletBounds(
                boundsDescriptor,
                boundsPageHeader,
                voxelPage.slabDescriptorIndex,
                voxelPage.slabByteOffset,
                clusterSkinningRow,
                assemblyTransformIndex);
            if (!all(liveBounds.sphere == clusterCullHeader.bounds))
            {
                evaluatedClusterBounds = liveBounds;
                hasConservativeClusterBounds = true;
            }
        }
#endif
        float3 clusterWorldCenter = 0.0f.xxx;
        float clusterWorldRadius = 0.0f;
        bool clusterOutside = false;
        if (hasConservativeClusterBounds || clusterDirtyPageCullingEnabled)
        {
            clusterWorldCenter = mul(float4(evaluatedClusterBounds.sphere.xyz, 1.0f), objectModelMatrix).xyz;
            clusterWorldRadius = evaluatedClusterBounds.sphere.w * lodUniformScale;
        }
        if (hasConservativeClusterBounds && CLodWorkGraphFrustumCullingEnabled())
        {
            const float3 clusterViewCenter = mul(float4(clusterWorldCenter, 1.0f), cullCamera.view).xyz;
            clusterOutside = SphereOutsideFrustumViewSpace(clusterViewCenter, clusterWorldRadius, cullCamera);
        }
        if (clusterOutside)
        {
            WGTelemetryAdd(WG_COUNTER_VOXEL_RASTER_PROJECTION_REJECTED, 1);
            continue;
        }
#if CLOD_VOXEL_CLUSTER_OCCLUSION && !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        // Only with bounds that hold the cluster as it is posed. What phase 1 finds hidden goes to phase 2, and is drawn when there is no
        // room to look at it again.
        if (hasConservativeClusterBounds &&
            CLodVoxelClusterOccluded(viewId, clusterWorldCenter, clusterWorldRadius + voxelInstanceData.displacementBound * lodUniformScale))
        {
            if (CLodWorkGraphIsPhase2() ||
                ReplayTryAppendVoxelCluster(
                    drawRecordIndex, viewId, materialSlot, pageLocalClusterIndex, voxelPageAddress, assemblyTransformIndex))
            {
                WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_OCCLUSION, 1);
                continue;
            }
        }
#endif

        bool clusterUsesDynamicShadowLayer = voxelUsesDynamicSkinnedRaster;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        // Skinned cubes and those of a moving instance draw into the dynamic layer, the others into the static one.
        clusterUsesDynamicShadowLayer = clusterUsesSkinnedCubes || instanceInvalidatedThisFrame;
        if (clusterDirtyPageCullingEnabled && hasConservativeClusterBounds &&
            !CLodVirtualShadowBoundsTouchActivePages(
                clusterWorldCenter, clusterWorldRadius, viewId, clusterUsesDynamicShadowLayer))
        {
            continue;
        }
#else
        (void)clusterDirtyPageCullingEnabled;
#endif

        uint combinedSlot = 0u;
        InterlockedAdd(replayState[0].visibleClusterCombinedCount, 1u, combinedSlot);
        WGTelemetryAdd(WG_COUNTER_VISIBLE_CLUSTERS_WANTED, 1u);
        if (combinedSlot >= visibleClusterWriteCapacity)
        {
            InterlockedMin(replayState[0].visibleClusterCombinedCount, visibleClusterWriteCapacity);
            ++droppedCount;
            continue;
        }

        // Each queue has a place for each place in the visible list, so whoever got one there gets one here.
        uint baseSlot = 0u;
        if (clusterUsesSkinnedCubes)
        {
            InterlockedAdd(skinnedWorkRecordCounter[0], 1u, baseSlot);
        }
        else
        {
            InterlockedAdd(rigidWorkRecordCounter[0], 1u, baseSlot);
        }

        uint visibleBase = 0u;
        InterlockedAdd(visibleClusterCounter[0], 1u, visibleBase);
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        CLodCountListedCluster(CLOD_LISTED_VOXEL_CLUSTERS, true, clusterCullHeader.bounds, objectModelMatrix[3].xyz);
#endif
        const uint visibleClusterIndex = phase1HWBase + visibleBase;
        uint voxelVsmPayload = CLodVisibleClusterMarkVoxelPayload(
            CLodBuildVisibleClusterVsmPayloadFromClipmapIndex(
                CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX));
        if (clusterUsesDynamicShadowLayer)
        {
            voxelVsmPayload = CLodVisibleClusterMarkDynamicShadowPayload(voxelVsmPayload);
        }
        CLodStoreVisibleClusterWithVsmPayloadGloballyCoherent(
            visibleClusters,
            visibleClusterIndex,
            viewId,
            drawRecordIndex,
            pageLocalClusterIndex & 0x3FFFu,
            voxelPageAddress,
            voxelVsmPayload);
        // A voxel group is one material: its slot, through the portal's material base, in the root's palette.
        visibleClusterTransformIndices[visibleClusterIndex] = uint2(assemblyTransformIndex, voxelPaletteIndex);

        if (clusterUsesSkinnedCubes)
        {
            skinnedWorkRecords[baseSlot].visibleClusterIndex = visibleClusterIndex;
        }
        else
        {
            rigidWorkRecords[baseSlot].visibleClusterIndex = visibleClusterIndex;
        }
        ++appendedCount;
    }

    if (appendedCount != 0u)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_RASTER_WORK_RECORDS, appendedCount);
    }
    if (droppedCount != 0u)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_RASTER_WORK_DROPPED, droppedCount);
        CLodNoteVirtualShadowWorkDropped(droppedCount);
    }
}

// The clusters of a voxel leaf, page by page: they go on in the next entries of the part's directory, which are in when the first is.
struct CLodVoxelLeafWalk
{
    uint directory; // the leaf's part's
    uint entry;
    uint first; // these clusters are in the next page
    uint remaining;
    uint materialSlot; // from the first page on
    uint run; // of the first page
    bool begun;
};

struct CLodVoxelLeafPage
{
    uint address;
    CLodVoxelPageHeader header;
    uint first;
    uint count;
};

CLodVoxelLeafWalk CLodBeginVoxelLeaf(CLodPageNode node, uint directory)
{
    const CLodRunAddress address = { node.target };
    CLodVoxelLeafWalk walk;
    walk.directory = directory;
    walk.entry = CLodRunAddressEntry(address);
    walk.first = CLodPageNodeFirstCluster(node);
    walk.remaining = CLodPageNodeClusterCount(node);
    walk.materialSlot = 0u;
    walk.begun = false;
    walk.run = CLodRunAddressRun(address);
    return walk;
}

// False at the leaf's end, and at a page that is not what it should be: then walk.remaining clusters are missing. Ends for any page, for
// each one takes a cluster.
bool CLodNextVoxelLeafPage(inout CLodVoxelLeafWalk walk, out CLodVoxelLeafPage page)
{
    page = (CLodVoxelLeafPage)0;
    if (walk.remaining == 0u)
    {
        return false;
    }
    page.address = CLodPageInPart(walk.directory, walk.entry);
    if (page.address == CLOD_PAGE_NONE)
    {
        return false;
    }
    const uint slab = CLodPageDescriptorIndex(page.address);
    const uint pageBytes = CLodPageByteOffset(page.address);
    page.header = CLodLoadVoxelPageHeader(slab, pageBytes);
    if (page.header.formatAndKind != CLOD_VOXEL_PAGE_MAGIC || walk.first >= page.header.clusterCount)
    {
        return false;
    }
    if (!walk.begun)
    {
        const CLodPartPageHeader part = CLodLoadPartPageHeader(slab, pageBytes);
        walk.materialSlot = CLodRunMaterialSlot(CLodLoadPageRun(slab, pageBytes, part.runsOffset, walk.run));
        walk.begun = true;
    }
    page.first = walk.first;
    page.count = min(walk.remaining, page.header.clusterCount - walk.first);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_HITS, 1);
    walk.remaining -= page.count;
    walk.first = 0u;
    ++walk.entry;
    return true;
}

// After the walk: says so when clusters are missing.
void CLodEndVoxelLeaf(CLodVoxelLeafWalk walk)
{
    if (walk.remaining != 0u)
    {
        WGTelemetryAdd(WG_COUNTER_VOXEL_RASTER_SEGMENT_PAGE_MISSES, 1);
        CLodNoteVirtualShadowWorkDropped(1u);
    }
}

// All clusters of a leaf, one after the other. Pure compute hands the clusters of leaves that deform to a thread each
// (ExpandPureComputeVoxelLeavesCS): with their bones, the longest leaf decided how long the pass took.
void CLodAppendVoxelRasterWorkForLeaf(
    CLodMeshMetadata clodMeshMetadata,
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint viewId,
    CLodPageNode node,
    uint directory,
    row_major matrix objectModelMatrix,
    float lodUniformScale,
    ClodCamera cullCamera,
    bool dirtyPageCullingEnabled)
{
    CLodVoxelLeafWalk walk = CLodBeginVoxelLeaf(node, directory);
    CLodVoxelLeafPage page;
    [loop]
    while (CLodNextVoxelLeafPage(walk, page))
    {
        CLodAppendVoxelRasterClusterWork(
            clodMeshMetadata,
            drawRecordIndex,
            assemblyTransformIndex,
            viewId,
            page.address,
            page.header,
            page.first,
            page.count,
            walk.materialSlot,
            objectModelMatrix,
            lodUniformScale,
            cullCamera,
            dirtyPageCullingEnabled);
    }
    CLodEndVoxelLeaf(walk);
}
#endif

#endif // CLOD_VOXEL_RASTER_WORK_HLSLI
