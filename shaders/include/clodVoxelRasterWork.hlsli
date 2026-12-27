#ifndef CLOD_VOXEL_RASTER_WORK_HLSLI
#define CLOD_VOXEL_RASTER_WORK_HLSLI

// Raster work for the voxel clusters of a leaf that draws.

#include "CLodShaders/include/clodTraversal.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"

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

#if CLOD_WG_ENABLE_VOXEL_OUTPUT
void CLodAppendVoxelRasterClusterWork(
    CLodMeshMetadata clodMeshMetadata,
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint viewId,
    uint localGroupId,
    CLodGpuGroup voxelGroup,
    ClusterLODGroupSegment voxelSegment,
    float4x4 objectModelMatrix,
    float lodUniformScale,
    ClodCamera cullCamera,
    bool clusterDirtyPageCullingEnabled)
{
    const ClodMeshTemplate voxelTemplate = ClodLoadMeshTemplateForDraw(drawRecordIndex);
    const uint voxelPaletteIndex = CLodTemplateHasPalette(voxelTemplate)
        ? CLodAssemblyMaterialBase(assemblyTransformIndex) + (voxelGroup.flags >> CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT)
        : 0u;
    if (voxelSegment.meshletCount == 0u)
    {
        return;
    }
#if CLOD_SKIP_RT_COVERED
    // Rays draw this part of the root; only its displaced materials are raster's.
    if (CLodDrawIsRayTracingCovered(voxelTemplate, clodMeshMetadata) &&
        !ClodHostHasMeaningfulDisplacement(CLodClusterRasterMaterial(voxelTemplate, voxelPaletteIndex)))
    {
        return;
    }
#endif

    GroupPageMapEntry voxelPageEntry;
    CLodVoxelPageHeader voxelPageHeader;
    if (!CLodTryLoadVoxelPageForSegment(voxelGroup, voxelSegment, voxelPageEntry, voxelPageHeader))
    {
        WGTelemetryAdd(WG_COUNTER_VOXEL_RASTER_SEGMENT_PAGE_MISSES, 1);
        CLodNoteVirtualShadowWorkDropped(1u);
        return;
    }

    const ClodMeshTemplate voxelInstanceData = ClodLoadMeshTemplateForDraw(drawRecordIndex);
    bool voxelUsesDynamicSkinnedRaster = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    const bool instanceInvalidatedThisFrame = CLodVirtualShadowInstanceInvalidatedThisFrame(drawRecordIndex);
    voxelUsesDynamicSkinnedRaster =
        CLodVirtualShadowViewUsesDynamicSkinnedCasters(viewId) ||
        instanceInvalidatedThisFrame;
#endif
    const uint voxelSkinningInstanceSlot = voxelUsesDynamicSkinnedRaster
        ? ClodHostResolveAssemblySkinningSlot(
            drawRecordIndex, voxelInstanceData.skinningInstanceSlot, assemblyTransformIndex)
        : 0xFFFFFFFFu;

    StructuredBuffer<CLodVoxelRasterQueueDescriptors> queueDescriptorBuffer =
        ResourceDescriptorHeap[ResourceDescriptorIndex(CLOD_WG_VOXEL_RASTER_QUEUE_DESCRIPTOR_BUFFER_ID)];
    const CLodVoxelRasterQueueDescriptors queueDescriptors = queueDescriptorBuffer[0];
    if (queueDescriptors.rigidWorkRecordsUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.rigidWorkRecordCounterUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.skinnedWorkRecordsUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.skinnedWorkRecordCounterUAVDescriptorIndex == 0xFFFFFFFFu ||
        queueDescriptors.workRecordCapacity == 0u)
    {
        WGTelemetryAdd(WG_COUNTER_VOXEL_RASTER_QUEUE_OVERFLOW, 1);
        return;
    }

    RWStructuredBuffer<CLodVoxelRasterWorkRecord> rigidWorkRecords =
        ResourceDescriptorHeap[queueDescriptors.rigidWorkRecordsUAVDescriptorIndex];
    RWStructuredBuffer<uint> rigidWorkRecordCounter =
        ResourceDescriptorHeap[queueDescriptors.rigidWorkRecordCounterUAVDescriptorIndex];
    RWStructuredBuffer<CLodVoxelRasterWorkRecord> skinnedWorkRecords =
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

    for (uint clusterIndex = 0u; clusterIndex < voxelSegment.meshletCount; ++clusterIndex)
    {
        const uint pageLocalClusterIndex = voxelSegment.firstMeshletInPage + clusterIndex;
        const CLodVoxelClusterRecord voxelCluster = CLodLoadVoxelClusterFromPage(
            voxelPageEntry.slabDescriptorIndex,
            voxelPageEntry.slabByteOffset,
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
        const bool clusterUsesSkinnedCubes =
            clusterHasSkinnedCubes && voxelUsesDynamicSkinnedRaster;
        const bool clusterBoneOverflow =
            (clusterCullFlags & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u;
        bool hasConservativeClusterBounds = !clusterUsesSkinnedCubes;
        ClodBoundingSphere evaluatedClusterBounds = { clusterCullHeader.bounds };
#if CLOD_VOXEL_CLUSTER_LIVE_BOUNDS
        if (clusterUsesSkinnedCubes && !clusterBoneOverflow && clusterBoneCount != 0u &&
            ClodHostIsValidSkinningSlot(voxelSkinningInstanceSlot))
        {
            CLodMeshletDescriptor boundsDescriptor = (CLodMeshletDescriptor)0;
            boundsDescriptor.bounds = clusterCullHeader.bounds;
            boundsDescriptor.boneListOffset = clusterCullHeader.boneListOffset;
            boundsDescriptor.kindFlagsAndBoneCount = clusterCullHeader.kindFlagsAndBoneCount;
            CLodPageHeader boundsPageHeader = (CLodPageHeader)0;
            boundsPageHeader.boneIndexStreamOffset = voxelPageHeader.boneIndexStreamOffset;
            const ClodBoundingSphere liveBounds = CLodComputeSkinnedMeshletBounds(
                boundsDescriptor,
                boundsPageHeader,
                voxelPageEntry.slabDescriptorIndex,
                voxelPageEntry.slabByteOffset,
                voxelSkinningInstanceSlot,
                clodMeshMetadata,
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
        if (combinedSlot >= visibleClusterWriteCapacity)
        {
            InterlockedMin(replayState[0].visibleClusterCombinedCount, visibleClusterWriteCapacity);
            ++droppedCount;
            continue;
        }

        uint baseSlot = 0u;
        if (clusterUsesSkinnedCubes)
        {
            InterlockedAdd(skinnedWorkRecordCounter[0], 1u, baseSlot);
        }
        else
        {
            InterlockedAdd(rigidWorkRecordCounter[0], 1u, baseSlot);
        }
        if (baseSlot >= queueDescriptors.workRecordCapacity)
        {
            if (clusterUsesSkinnedCubes)
            {
                InterlockedMin(skinnedWorkRecordCounter[0], queueDescriptors.workRecordCapacity);
            }
            else
            {
                InterlockedMin(rigidWorkRecordCounter[0], queueDescriptors.workRecordCapacity);
            }
            ++droppedCount;
            continue;
        }

        uint visibleBase = 0u;
        InterlockedAdd(visibleClusterCounter[0], 1u, visibleBase);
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
            localGroupId,
            voxelSegment.pageIndex,
            0u,
            voxelVsmPayload);
        // A voxel group is one material: its slot, through the portal's material base, in the root's palette.
        visibleClusterTransformIndices[visibleClusterIndex] = uint2(assemblyTransformIndex, voxelPaletteIndex);

        CLodVoxelRasterWorkRecord record;
        record.visibleClusterIndex = visibleClusterIndex;
        record.drawRecordIndex = drawRecordIndex;
        record.viewId = viewId;
        record.assemblyTransformIndex = assemblyTransformIndex;
        record.skinningInstanceSlot = voxelSkinningInstanceSlot;
        record.slabDescriptorIndex = voxelPageEntry.slabDescriptorIndex;
        record.slabByteOffset = voxelPageEntry.slabByteOffset;
        record.cubeRecordsOffset = voxelPageHeader.cubeRecordsOffset;
        record.firstCube = voxelCluster.firstCube;
        record.cubeCount = voxelCluster.cubeCount;
        record.assemblyTransformBase = clodMeshMetadata.assemblyTransformBase;
        record.assemblyBoneRemapBase = clodMeshMetadata.assemblyBoneRemapBase;
        record.assemblyBoneRemapCount = clodMeshMetadata.assemblyBoneRemapCount;
        record.aabbMinAndVoxelWidth = voxelCluster.aabbMinAndVoxelWidth;
        if (clusterUsesSkinnedCubes)
        {
            skinnedWorkRecords[baseSlot] = record;
        }
        else
        {
            rigidWorkRecords[baseSlot] = record;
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
#endif

#if CLOD_WG_ENABLE_VOXEL_OUTPUT
void CLodAppendVoxelRasterWorkForLeaf(
    CLodMeshMetadata clodMeshMetadata,
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint viewId,
    ClusterLODNode node,
    CLodGpuGroup voxelGroup,
    row_major matrix objectModelMatrix,
    float lodUniformScale,
    ClodCamera cullCamera,
    bool dirtyPageCullingEnabled)
{

    if ((voxelGroup.flags & CLOD_GROUP_FLAG_IS_ASSEMBLY_VOXEL) != 0u)
    {
        WGTelemetryAdd(WG_COUNTER_ASSEMBLY_VOXEL_RASTER_WORK_RECORDS, 1);
    }

    if (node.range.kind == CLOD_NODE_VOXEL_LEAF)
    {
		const uint firstLocalSegment = node.range.indexOrOffset;
		const int sectionRefinedGroup = int(node.range.countMinusOne) - 1;

        [loop]
        for (uint localSegment = firstLocalSegment; localSegment < voxelGroup.segmentCount; ++localSegment)
        {
            const uint segGlobalIndex = voxelGroup.firstSegment + localSegment;
            const ClusterLODGroupSegment seg = CLodLoadGroupSegment(voxelGroup, localSegment);
            if (seg.refinedGroup != sectionRefinedGroup)
            {
                break;
            }

            WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_HITS, 1);
            CLodAppendVoxelRasterClusterWork(
                clodMeshMetadata,
                drawRecordIndex,
                assemblyTransformIndex,
                viewId,
                node.range.ownerGroupId,
                voxelGroup,
                seg,
                objectModelMatrix,
                lodUniformScale,
                cullCamera,
                dirtyPageCullingEnabled);
        }
        return;
    }

    const uint segGlobalIndex = node.range.indexOrOffset;
    const ClusterLODGroupSegment seg = CLodLoadNodeSegment(node);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_HITS, 1);
    CLodAppendVoxelRasterClusterWork(
        clodMeshMetadata,
        drawRecordIndex,
        assemblyTransformIndex,
        viewId,
        node.range.ownerGroupId,
        voxelGroup,
        seg,
        objectModelMatrix,
        lodUniformScale,
        cullCamera,
        dirtyPageCullingEnabled);
}
#endif

#endif // CLOD_VOXEL_RASTER_WORK_HLSLI
