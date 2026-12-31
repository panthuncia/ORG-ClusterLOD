#ifndef CLOD_CLUSTER_CULL_HLSLI
#define CLOD_CLUSTER_CULL_HLSLI

// Cluster culling, shared by the culling backends: one run of clusters per lane, tested and written to the visible cluster list.

#include "CLodShaders/include/clodTraversal.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"

#include "CLodShaders/include/clodPageWalk.hlsli"

bool CLodRunIsReplayed(CLodClusterRunRecord run)
{
    return CLodWorkGraphIsPhase2();
}

#define CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP 32

// SW raster batch accumulator (groupshared, per ClusterCull variant)
// Worst case: every meshlet across all 32 threads goes SW.
// CL64 = 32 threads * 64 meshlets = 2048 entries = 8 KB groupshared (within 32 KB limit).
// Output is deferred to a single group-uniform GetGroupNodeOutputRecords call
// after the meshlet loop, satisfying the Work Graphs spec requirement that
// Get*NodeOutputRecords / OutputComplete are not inside varying flow control.
#define SW_BATCH_ACCUM_CAPACITY (CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 64)
#define SW_RASTER_GROUPS_PER_CLUSTER 1

#if CLOD_WG_ENABLE_SW_NODE_OUTPUT
groupshared uint gs_swBatchIndices[SW_BATCH_ACCUM_CAPACITY];
#endif

#define REYES_SEED_BATCH_MAX_CLUSTERS SW_BATCH_MAX_CLUSTERS
#define REYES_SEED_BATCH_ACCUM_CAPACITY SW_BATCH_ACCUM_CAPACITY
#if CLOD_WG_ENABLE_REYES_VISIBILITY
groupshared uint gs_reyesSeedBatchIndices[REYES_SEED_BATCH_ACCUM_CAPACITY];
#endif

struct ReyesSeedBatchRecord
{
    uint3 dispatchGrid : SV_DispatchGrid;
    uint numClusters;
    uint clusterIndices[REYES_SEED_BATCH_MAX_CLUSTERS];
};

struct ReyesRasterBatchRecord
{
    uint3 dispatchGrid : SV_DispatchGrid;
    CLodReyesDiceQueueEntry diceEntry;
    uint diceQueueIndex;
    uint microTriangleOffset;
    uint microTriangleCount;
    uint pad0;
};

// Shared cluster-cull implementation called by each bucket-size variant.
// FIXED_LOOP_COUNT is the bucket size (1, 2, 4, 8, 16, 32, or 64) - all active lanes
// in a variant wave process the same number of iterations, minimizing WaveActiveMax divergence.
#if CLOD_UNIFIED_RT
// The ray tracing view's list, as its own culling would have written it: a packed visible cluster and its side band.
void CLodUnifiedAppendRayTracingCluster(bool emit, CLodClusterRunRecord b, uint localMeshletIndex, uint paletteIndex)
{
    const uint4 mask = WaveActiveBallot(emit);
    const uint count = countbits(mask.x) + countbits(mask.y) + countbits(mask.z) + countbits(mask.w);
    if (count == 0u) {
        return;
    }
    RWStructuredBuffer<uint> counter = ResourceDescriptorHeap[CLOD_WG_RT_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX];
    const uint leader = WaveFirstLaneFromMask(mask);
    uint base = 0u;
    if (WaveGetLaneIndex() == leader) {
        InterlockedAdd(counter[0], count, base);
    }
    base = WaveReadLaneAt(base, leader);
    const uint index = base + WavePrefixCountBits(emit);
    if (!emit || index >= CLOD_WG_RT_VISIBLE_CLUSTERS_CAPACITY) {
        return;
    }
    globallycoherent RWByteAddressBuffer clusters = ResourceDescriptorHeap[CLOD_WG_RT_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint2> sideBand = ResourceDescriptorHeap[CLOD_WG_RT_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
    CLodStoreVisibleClusterForShadowLayer(clusters, index, b.viewId, b.drawRecordIndex, localMeshletIndex,
        b.pageAddress, CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX, false);
    sideBand[index] = uint2(b.assemblyTransformIndex, paletteIndex);
}
#endif

#if CLOD_LATE_LIST
// The list of clusters that do not write depth: a packed visible cluster and its side band, from both phases. The counter counts the
// clusters that did not fit too, so its readers clamp it. LateClusterCullPass tests the list against the finished depth.
void CLodAppendLateCluster(bool emit, CLodClusterRunRecord b, uint localMeshletIndex, uint paletteIndex)
{
    const uint4 mask = WaveActiveBallot(emit);
    const uint count = countbits(mask.x) + countbits(mask.y) + countbits(mask.z) + countbits(mask.w);
    if (count == 0u) {
        return;
    }
    globallycoherent RWByteAddressBuffer clusters = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::LateClusters)];
    RWStructuredBuffer<uint2> sideBand = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::LateClusterSideBand)];
    RWStructuredBuffer<uint> counter = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::LateClustersCounter)];
    uint capacity = 0u;
    uint stride = 0u;
    sideBand.GetDimensions(capacity, stride);
    const uint leader = WaveFirstLaneFromMask(mask);
    uint base = 0u;
    if (WaveGetLaneIndex() == leader) {
        InterlockedAdd(counter[0], count, base);
        WGTelemetryAdd(WG_COUNTER_LATE_CLUSTERS_WANTED, count);
        if (base + count > capacity) {
            WGTelemetryAdd(WG_COUNTER_LATE_CLUSTERS_DROPPED, base + count - max(base, capacity));
        }
    }
    base = WaveReadLaneAt(base, leader);
    const uint index = base + WavePrefixCountBits(emit);
    if (!emit || index >= capacity) {
        return;
    }
    CLodStoreVisibleClusterForShadowLayer(clusters, index, b.viewId, b.drawRecordIndex, localMeshletIndex,
        b.pageAddress, CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX, false);
    sideBand[index] = uint2(b.assemblyTransformIndex, paletteIndex);
}
#endif

void ClusterCullBody(
    CLodClusterRunRecord b,
    bool hasBucket,
    bool countReplayBucketRecord,
    uint GI,
    uint inputCount,
    uint FIXED_LOOP_COUNT,
    out uint swPendingOut,
    out uint reyesPendingOut)
{
    bool commonPageValid = false;
    CLodClusterPagePrefix commonPagePrefix = (CLodClusterPagePrefix)0;
    if (hasBucket && b.pageAddress != CLOD_PAGE_NONE)
    {
        commonPagePrefix =
            CLodLoadClusterPagePrefix(
                CLodPageDescriptorIndex(b.pageAddress),
                CLodPageByteOffset(b.pageAddress));
        const uint firstCluster = UnpackClusterFirstIndex(b.clusterIndexAndCount);
        const uint runClusterCount = UnpackClusterCount(b.clusterIndexAndCount);
        commonPageValid =
            commonPagePrefix.formatAndKind == CLOD_TRIANGLE_PAGE_MAGIC &&
            commonPagePrefix.descriptorOffset != 0u &&
            runClusterCount != 0u &&
            firstCluster < commonPagePrefix.clusterCount &&
            runClusterCount <= commonPagePrefix.clusterCount - firstCluster;
    }

    hasBucket = hasBucket && commonPageValid;

    // Telemetry (coalesced launch level)
    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_THREADS, 1);
    if (hasBucket) {
        const uint bucketMeshletCount = UnpackClusterCount(b.clusterIndexAndCount);
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_IN_RANGE_THREADS, bucketMeshletCount);
        if (countReplayBucketRecord) {
            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_BUCKET_RECORDS_DISPATCHED, 1);
        }
        if (countReplayBucketRecord && CLodRunIsReplayed(b)) {
            WGTelemetryAdd(WG_COUNTER_PHASE2_REPLAY_CLUSTER_BUCKET_RECORDS_CONSUMED, 1);
        }
    }

    const uint4 allLaneMask = WaveActiveBallot(true);
    const uint allLeaderLane = WaveFirstLaneFromMask(allLaneMask);
    const bool isWaveLeader = (WaveGetLaneIndex() == allLeaderLane);
    if (isWaveLeader) {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_WAVES, 1);
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_ACTIVE_LANES, inputCount);
    }

    // Pre-load per-bucket data (loaded once, reused across meshlets).
    // Only the camera fields needed for the hot frustum-culling loop are loaded here
    // (view matrix + 6 clip planes).  Occlusion-specific camera matrices (projection,
    // prevView, prevUnjitteredProjection) and prevModelMatrix are deferred to the
    // occlusion branch to reduce register pressure.
    bool pageValid = false;
    bool replaySource = false;
    row_major matrix objectModelMatrix = (float4x4)0;
    uint pageSlabDesc = 0;
    uint pageSlabOff = 0;
    uint pageMeshletCount = 0;
    uint pageDescriptorOffset = 0;
    CLodPageHeader pageHeader = (CLodPageHeader)0;
    uint depthMapDescriptorIndex = 0;
    uint2 depthRes = uint2(0, 0);
    uint numDepthMips = 0;
    float2 hzbUVScale = float2(0, 0);
    float viewHeightPixels = 0.0f;
    float cullUniformScale = 0.0f;
    float lodUniformScale = 0.0f;
    ClodCullingCamera cullCam = (ClodCullingCamera)0;
    ClodCullingCamera lodCam = (ClodCullingCamera)0;
    bool cullCameraIsOrtho = false;
    bool lodCameraIsOrtho = false;
    CLodWalkPage walkPage = (CLodWalkPage)0;
    CLodWalkView walkView = (CLodWalkView)0;
    uint meshVertexFlags = 0u;
    bool templateHasPalette = false;
    bool partHasMaterialSlots = false;
    float ownGroupErrorOverDistance = 0.0f;
    CLodMeshMetadata clodMeshMetadata = (CLodMeshMetadata)0;
    bool reyesDisplacementCandidate = false;
    float displacementBound = 0.0f; // the draw's (ClodMeshTemplate), object units
#if CLOD_SKIP_RT_COVERED
    bool raysDrawOthers = false; // a draw rays take but for the clusters raster keeps
#endif
#if CLOD_ROUTES
    uint templateRoutes = 0u; // the union of the draw's materials
#endif
    bool forceLodDecision = false;
    uint sourceSkinningInstanceSlot = 0xFFFFFFFFu;
    uint skinningInstanceSlot = 0xFFFFFFFFu; // for clusters whose bones are of skeleton slot 0
    const bool dynamicWindBoundsCacheActive =
        CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_COUNT != 0u &&
        CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_DESCRIPTOR_INDEX != 0u &&
        CLOD_WG_DYNAMIC_WIND_VISIBLE_MEMBERSHIP_DESCRIPTOR_INDEX != 0u;
    bool dynamicWindBoundsCacheEligible = false;
	bool shadowClipmapAllowsSkinnedDeformation = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    bool objectInvalidatedThisFrame = false;
    float shadowDisplacementReach = 0.0f;
    // The run's view is one clip: found once for its meshlets' page tests and visible-cluster records.
    const uint bucketShadowClipmapIndex =
        hasBucket ? CLodVirtualShadowClipmapIndexForView(b.viewId) : kVsmInvalidSlice;
#endif

    if (hasBucket && b.pageAddress != CLOD_PAGE_NONE) {
        pageValid = true;
        replaySource = CLodRunIsReplayed(b);
        pageSlabDesc = CLodPageDescriptorIndex(b.pageAddress);
        pageSlabOff = CLodPageByteOffset(b.pageAddress);

        const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(b.drawRecordIndex);
        const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
        // Only the model here. The previous model is composed at the phase 1 occlusion test, its one use: composed here
        // with the model, it was held across the meshlet's bounds and cost a register step (152 -> 128, cluster culling
        // 10% faster; docs/culling-optimization-experiments.md).
        objectModelMatrix = ClodComposeAssemblyModel(drawRecord.instanceTransformIndex, b.assemblyTransformIndex);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        objectInvalidatedThisFrame = CLodVirtualShadowInstanceInvalidatedThisFrame(b.drawRecordIndex);
#endif

        // The view matrix and frustum planes are loaded at the frustum test, and the occlusion matrices in the
        // occlusion branch: loaded here, they stayed in registers across the meshlet's skinned bounds.
        StructuredBuffer<ClodCamera> cameras =
            ClodHostCameras();
        const uint lodViewId = CLodResolveLodViewId(b.viewId);
        cullCameraIsOrtho = cameras[b.viewId].isOrtho;
        lodCameraIsOrtho = cameras[lodViewId].isOrtho;

        StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer =
            ResourceDescriptorHeap[CLOD_WG_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
        const ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[b.viewId];
        viewHeightPixels = float(viewRasterInfo.scissorMaxY - viewRasterInfo.scissorMinY);

        // Culling only needs the common 16-byte page prefix. Skinning-bound
        // evaluation consumes boneIndexStreamOffset but none of the remaining
        // 48 bytes in CLodPageHeader, so avoid fetching them for every lane.
        pageHeader.formatAndKind = commonPagePrefix.formatAndKind;
        pageHeader.meshletCount = commonPagePrefix.clusterCount;
        pageHeader.descriptorOffset = commonPagePrefix.descriptorOffset;
        pageHeader.boneIndexStreamOffset = commonPagePrefix.boneIndexStreamOffset;
        pageMeshletCount = commonPagePrefix.clusterCount;
        pageDescriptorOffset = commonPagePrefix.descriptorOffset;

#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        if (!cullCameraIsOrtho || CLOD_VSM_OCCLUSION_CULLING) {
            StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
                ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
            depthMapDescriptorIndex = viewDepthSRVIndices[b.viewId].linearDepthSRVIndex;
            depthRes = uint2(cameras[b.viewId].depthResX, cameras[b.viewId].depthResY);
            numDepthMips = cameras[b.viewId].numDepthMips;
            hzbUVScale = cameras[b.viewId].UVScaleToNextPowerOf2;
        }
#endif

        // Per-meshlet condition 2 + streaming fallback state
        const float objectUniformScale = MaxAxisScale_RowVector(objectModelMatrix);
        cullUniformScale = objectUniformScale;
        lodUniformScale = objectUniformScale;
        const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
        clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
        meshVertexFlags = clodMeshMetadata.vertexFlags;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        shadowClipmapAllowsSkinnedDeformation =
            CLodVirtualShadowClipDeformsMesh(bucketShadowClipmapIndex, meshVertexFlags);
#endif
        templateHasPalette = CLodTemplateHasPalette(instanceData);
#if !CLOD_WG_RIGID_ONLY
        if ((meshVertexFlags & VERTEX_SKINNED) != 0u &&
			shadowClipmapAllowsSkinnedDeformation)
        {
            sourceSkinningInstanceSlot = instanceData.skinningInstanceSlot;
            skinningInstanceSlot = CLodClusterSkinningRow(
                b.drawRecordIndex, sourceSkinningInstanceSlot, b.assemblyTransformIndex, 0u);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            if (dynamicWindBoundsCacheActive)
            {
                dynamicWindBoundsCacheEligible = CLodDynamicWindRowIsVisible(
                    skinningInstanceSlot, CLOD_WG_DYNAMIC_WIND_VISIBLE_MEMBERSHIP_DESCRIPTOR_INDEX);
            }
#endif
        }
#endif
        reyesDisplacementCandidate = ClodHostHasMeaningfulDisplacement(CLodTemplateDisplacementMaterial(instanceData));
        displacementBound = instanceData.displacementBound;
#if CLOD_SKIP_RT_COVERED
        raysDrawOthers = CLodDrawIsRayTracingCovered(instanceData, clodMeshMetadata);
#endif
#if CLOD_ROUTES
        templateRoutes = CLodTemplateRoutes(instanceData);
#endif
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        shadowDisplacementReach = CLodVirtualShadowDisplacementReach(instanceData, b.viewId, cullUniformScale);
#endif
        cullCam = ClodLoadCullingCamera(b.viewId);
        lodCam = ClodLoadCullingCamera(lodViewId);

        forceLodDecision = CLodForcedLevelEnabled(clodMeshMetadata);

        const CLodPartPageHeader partHeader = CLodLoadPartPageHeader(pageSlabDesc, pageSlabOff);
        partHasMaterialSlots = partHeader.materialSlotCount > 1u;
        walkPage = CLodWalkPageOf(b.pageAddress, partHeader, b.directory);
        walkView.model = objectModelMatrix;
        walkView.scale = lodUniformScale;
        walkView.lodCam = lodCam;
        walkView.drawRecordIndex = b.drawRecordIndex;
        walkView.viewId = b.viewId;
    }

    // Meshlet loop - fixed iteration count eliminates WaveActiveMax divergence.
    // Lanes with fewer meshlets (e.g. replay count=1) simply skip inactive iterations.
    const uint meshletCount = hasBucket ? UnpackClusterCount(b.clusterIndexAndCount) : 0;

    globallycoherent RWByteAddressBuffer visibleClusters =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint2> visibleClusterTransformIndices =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
#if CLOD_WG_ENABLE_REYES_VISIBILITY
    // The Reyes nodes read these back in the same work graph.
    globallycoherent RWStructuredBuffer<uint2> reyesClusterTransformIndices =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
#endif
    RWStructuredBuffer<uint> visibleClusterCounter =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState =
        ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    ConstantBuffer<ClodFrameConstants> perFrame =
        ClodFrame();
    const uint visibleClusterCapacity = CLOD_WG_VISIBLE_CLUSTERS_CAPACITY;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    RWTexture2DArray<uint> shadowPageTable = ResourceDescriptorHeap[CLOD_WG_VIRTUAL_SHADOW_PAGE_TABLE_UAV_DESCRIPTOR_INDEX];
#endif

    // Phase 2: read Phase 1's final HW count to offset writes and avoid overwriting Phase 1 entries.
    // Always bind the resource to avoid DXC ICE with conditional ResourceDescriptorHeap casts.
    StructuredBuffer<uint> phase1HWBaseCounter = ResourceDescriptorHeap[CLOD_WG_HW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX];
    const uint phase1HWBase = CLodWorkGraphIsPhase2() ? phase1HWBaseCounter.Load(0) : 0u;

#if CLOD_WG_ENABLE_SW_CLASSIFICATION
    // SW raster classification setup.
    const bool swRasterEnabled = CLodWorkGraphSWRasterEnabled();
    const float swDiameterThreshold = CLodSWRasterDiameterThreshold();
    RWStructuredBuffer<uint> swVisibleClusterCounter =
        ResourceDescriptorHeap[CLOD_WG_SW_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> swWriteBaseCounter = ResourceDescriptorHeap[CLOD_WG_SW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX];
    const uint swWriteBase = CLodWorkGraphIsPhase2() ? swWriteBaseCounter.Load(0) : 0u;
#endif

    // Hardware clusters fill the buffer from the bottom, software and Reyes ones from the top. They cannot meet while
    // visibleClusterCombinedCount stays within the buffer: it counts both ends, and phase 2 goes on from phase 1's count.
    const uint hwVisibleClusterWriteCapacity = visibleClusterCapacity;
#if CLOD_WG_ENABLE_SW_CLASSIFICATION
    const uint swVisibleClusterWriteCapacity = visibleClusterCapacity;
#endif

    uint totalSurvivors = 0;
    uint swPending = 0; // SW batch accumulator count (wave-uniform)
    uint reyesPending = 0; // WG Reyes seed batch accumulator count (wave-uniform)

    for (uint m = 0; m < FIXED_LOOP_COUNT; m++) {
        const bool active = (m < meshletCount) && pageValid;
        uint localMeshletIndex = 0;
        uint clusterPaletteIndex = 0u;
        bool survives = false;
        float3 meshletCenterViewSpace = float3(0, 0, -1); // default: behind camera
        float3 meshletCenterWorld = 0.0f.xxx;
        float meshletRadiusWorld = 0.0f;
        bool meshletNeedsReyesDisplacement = reyesDisplacementCandidate;
        bool unifiedRtEmit = false; // CLOD_UNIFIED_RT: this cluster goes to the ray tracing view's list.
#if CLOD_LATE_LIST
        bool lateEmit = false;
#endif
        // A local light face's finest mip with active pages under the meshlet; 0 (mip 0's size, the conservative
        // choice for routing) when the query is skipped or this is a sun clip.
        uint meshletFinestLocalMip = 0u;
#if CLOD_WG_RIGID_ONLY
        const bool skinnedMesh = false;
#else
        const bool skinnedMesh =
            (meshVertexFlags & VERTEX_SKINNED) != 0u;
#endif
		const bool deformedSkinnedMesh =
			skinnedMesh && shadowClipmapAllowsSkinnedDeformation;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        const bool dynamicShadowLayer = deformedSkinnedMesh || objectInvalidatedThisFrame;
#else
        const bool dynamicShadowLayer = skinnedMesh;
#endif

        if (active) {
            const uint localMeshlet = UnpackClusterFirstIndex(b.clusterIndexAndCount) + m;

            if (localMeshlet < pageMeshletCount) {
                localMeshletIndex = localMeshlet;
                if (templateHasPalette) {
                    clusterPaletteIndex = CLodAssemblyMaterialBase(b.assemblyTransformIndex) + (partHasMaterialSlots
                        ? CLodLoadMeshletMaterialSlot(pageSlabDesc, pageSlabOff, pageDescriptorOffset, localMeshlet)
                        : 0u);
                    // Some of the root's materials displace: whether this cluster's does.
                    if (reyesDisplacementCandidate) {
                        meshletNeedsReyesDisplacement = ClodHostHasMeaningfulDisplacement(
                            CLodClusterRasterMaterial(ClodLoadMeshTemplateForDraw(b.drawRecordIndex), clusterPaletteIndex));
                    }
                }
#if CLOD_UNIFIED_RT || CLOD_SKIP_RT_COVERED || (CLOD_RT_VIEW && !CLOD_RT_VIEW_PATH_TRACED)
                // Before the displacement's fade: the cluster is raster's at any distance, as a displaced draw is.
                const bool clusterDisplaces = meshletNeedsReyesDisplacement;
#endif
#if CLOD_ROUTES
                uint clusterRoutes = templateRoutes;
                if (templateRoutes != 0u && templateHasPalette) {
                    clusterRoutes = CLodClusterRoutes(
                        ClodLoadMeshTemplateForDraw(b.drawRecordIndex), templateRoutes, clusterPaletteIndex);
                }
                const bool lateCluster = (clusterRoutes & CLOD_ROUTE_LATE_MASK) != 0u;
#endif

                CLodClusterCullHeader clusterCullHeader;
                CLodMeshletDescriptor desc = (CLodMeshletDescriptor)0;
                if (deformedSkinnedMesh)
                {
                    desc = LoadMeshletDescriptor(
                        pageSlabDesc,
                        pageSlabOff,
                        pageDescriptorOffset,
                        localMeshlet);
                    clusterCullHeader = CLodMeshletCullHeader(desc);
                }
                else
                {
                    clusterCullHeader =
                        LoadMeshletCullHeader(pageSlabDesc, pageSlabOff, pageDescriptorOffset, localMeshlet);
                }
                uint meshletBoundsClassification = CLOD_MESHLET_BOUNDS_STATIC;
                ClodBoundingSphere meshletBounds;
                const uint clusterCullFlags = CLodClusterCullFlags(clusterCullHeader);
                const bool animatedCluster =
                    deformedSkinnedMesh &&
                    (clusterCullFlags & CLOD_CLUSTER_CULL_FLAG_ANIMATED) != 0u;
#if !CLOD_WG_RIGID_ONLY
                const uint clusterSkinningRow = animatedCluster
                    ? CLodClusterSkinningRowInBatch(
                        skinningInstanceSlot, b.drawRecordIndex, sourceSkinningInstanceSlot, b.assemblyTransformIndex,
                        CLodClusterCullSkeletonSlot(clusterCullHeader))
                    : skinningInstanceSlot;
#else
                const uint clusterSkinningRow = skinningInstanceSlot;
#endif
#if CLOD_UNIFIED_RT || CLOD_SKIP_RT_COVERED || (CLOD_RT_VIEW && !CLOD_RT_VIEW_PATH_TRACED)
                const bool rasterKeeps = clusterDisplaces || (animatedCluster && CLodClusterPosedByClips(meshVertexFlags, clusterSkinningRow));
#endif
                if (animatedCluster)
                {
                    if ((clusterCullFlags & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u ||
                        !ClodHostIsValidSkinningSlot(clusterSkinningRow))
                    {
                        meshletBounds.sphere = clusterCullHeader.bounds;
                        meshletBoundsClassification = CLOD_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACK;
                        WGTelemetryAdd(WG_COUNTER_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACKS, 1u);
                    }
                    else
                    {
                        bool usedBoundsCache = false;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                        const bool clusterBoundsCacheEligible = clusterSkinningRow == skinningInstanceSlot
                            ? dynamicWindBoundsCacheEligible
                            : dynamicWindBoundsCacheActive && CLodDynamicWindRowIsVisible(
                                clusterSkinningRow, CLOD_WG_DYNAMIC_WIND_VISIBLE_MEMBERSHIP_DESCRIPTOR_INDEX);
                        if (clusterBoundsCacheEligible)
                        {
                            usedBoundsCache = CLodTryLoadDynamicWindMeshletBounds(
                                b.drawRecordIndex,
                                b.assemblyTransformIndex,
                                pageSlabDesc,
                                pageSlabOff,
                                localMeshletIndex,
                                clusterSkinningRow,
                                meshletBounds);
                            WGTelemetryAdd(
                                usedBoundsCache
                                    ? WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_HITS
                                    : WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_MISSES,
                                1u);
                        }
                        else if (dynamicWindBoundsCacheActive)
                        {
                            WGTelemetryAdd(WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_INELIGIBLE, 1u);
                        }
#endif
                        if (!usedBoundsCache)
                        {
                            meshletBounds = CLodComputeSkinnedMeshletBounds(
                                desc,
                                pageHeader,
                                pageSlabDesc,
                                pageSlabOff,
                                clusterSkinningRow,
                                b.assemblyTransformIndex);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                            if (clusterBoundsCacheEligible)
                            {
                                const bool inserted = CLodTryInsertDynamicWindMeshletBounds(
                                    b.drawRecordIndex,
                                    b.assemblyTransformIndex,
                                    pageSlabDesc,
                                    pageSlabOff,
                                    localMeshletIndex,
                                    clusterSkinningRow,
                                    meshletBounds);
                                WGTelemetryAdd(
                                    inserted
                                        ? WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_INSERTIONS
                                        : WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_PROBE_FAILURES,
                                    1u);
                            }
#endif
                        }
                        // The helper returns the descriptor sphere only when no remapped
                        // palette entry can be evaluated. Exact float4 equality is valid
                        // here because that fallback copies desc.bounds verbatim.
                        const bool usedBindFallback = all(meshletBounds.sphere == clusterCullHeader.bounds);
                        meshletBoundsClassification = usedBindFallback
                            ? CLOD_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACK
                            : CLOD_MESHLET_BOUNDS_SKINNED_LIVE;
                        if (usedBindFallback)
                            WGTelemetryAdd(WG_COUNTER_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACKS, 1u);
                        else if (!usedBoundsCache)
                            WGTelemetryAdd(WG_COUNTER_MESHLET_BOUNDS_SKINNED_LIVE_EVALUATIONS, 1u);
                    }
                }
                else
                {
                    meshletBounds.sphere = clusterCullHeader.bounds;
                }
                StructuredBuffer<ClodCamera> frustumCameras =
                    ClodHostCameras();
                meshletCenterViewSpace = ToViewSpace(meshletBounds.sphere.xyz, objectModelMatrix, frustumCameras[b.viewId].view);
                meshletCenterWorld = mul(float4(meshletBounds.sphere.xyz, 1.0f), objectModelMatrix).xyz;
                meshletRadiusWorld = meshletBounds.sphere.w * cullUniformScale;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                if (!CLodMeshletBoundsHoldPose(meshletBoundsClassification))
                {
                    // The page tests and the page rectangle a record draws into need a sphere: the instance's, which holds
                    // every pose.
                    const ClodDrawRecord posedDrawRecord = ClodHostLoadDrawRecord(b.drawRecordIndex);
                    const row_major matrix instanceModelMatrix =
                        ClodLoadAssemblyInstanceTransform(posedDrawRecord, CLOD_ASSEMBLY_TRANSFORM_SENTINEL).model;
                    float instanceBoundsScale = 1.0f;
                    const ClodBoundingSphere instanceBounds = ClodHostLoadCoarseCullBounds(
                        b.drawRecordIndex, ClodLoadMeshTemplate(posedDrawRecord), instanceBoundsScale);
                    meshletCenterViewSpace =
                        ToViewSpace(instanceBounds.sphere.xyz, instanceModelMatrix, frustumCameras[b.viewId].view);
                    meshletCenterWorld = mul(float4(instanceBounds.sphere.xyz, 1.0f), instanceModelMatrix).xyz;
                    meshletRadiusWorld =
                        instanceBounds.sphere.w * instanceBoundsScale * MaxAxisScale_RowVector(instanceModelMatrix);
                }
#endif
                if (meshletNeedsReyesDisplacement &&
                    CLodReyesSphereFullyBeyondCutoff(
                        ClodHostDisplacementFadeStart(),
                        ClodHostDisplacementFadeEnd(),
                        cullCam,
                        meshletCenterWorld,
                        meshletRadiusWorld))
                {
                    meshletNeedsReyesDisplacement = false;
                }
                // How far the drawn surface can leave the cluster's sphere, object units.
                const float meshletDisplacement = meshletNeedsReyesDisplacement ? displacementBound : 0.0f;
                // Raster's; rays have a view without a frustum.
                survives = g_clodRasterDone ||
                    !CLodWorkGraphFrustumCullingEnabled() ||
                    replaySource ||
                    meshletBoundsClassification == CLOD_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACK ||
                    meshletBoundsClassification == CLOD_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACK ||
                    !SphereOutsideFrustumViewSpace(
                        meshletCenterViewSpace, meshletRadiusWorld + meshletDisplacement * cullUniformScale, frustumCameras[b.viewId]);
                
                if (!survives) {
                    if (meshletBoundsClassification == CLOD_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACK ||
                        meshletBoundsClassification == CLOD_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACK)
                    {
                        WGTelemetryAdd(WG_COUNTER_MESHLET_BOUNDS_SKINNED_FALLBACK_FRUSTUM_REJECTED, 1u);
                    }
                    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_FRUSTUM, 1);
                }

#if CLOD_SKIP_RT_COVERED && CLOD_ROUTES
                survives = survives && (rasterKeeps || lateCluster || !raysDrawOthers);
#elif CLOD_SKIP_RT_COVERED
                survives = survives && (rasterKeeps || !raysDrawOthers);
#elif CLOD_RT_VIEW && !CLOD_RT_VIEW_PATH_TRACED
                survives = survives && !rasterKeeps;
#if CLOD_ROUTES
                // Rays replace raster's primary visibility: blended surfaces are drawn over what they find.
                survives = survives && !lateCluster;
#endif
#endif
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW && CLOD_ROUTES
                survives = survives && (clusterRoutes & CLOD_ROUTE_NO_SHADOW_MAP) == 0u;
#endif

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
#ifndef CLOD_VSM_DYNAMIC_MESHLET_HIERARCHY_CULL
#define CLOD_VSM_DYNAMIC_MESHLET_HIERARCHY_CULL 1
#endif
                if (survives &&
                    (!deformedSkinnedMesh || CLOD_VSM_DYNAMIC_MESHLET_HIERARCHY_CULL != 0) &&
                    (deformedSkinnedMesh || !objectInvalidatedThisFrame))
                {
                    bool touchesActivePages = true;
                    if (CLodWorkGraphShadowDirtyPageCullingEnabled())
                    {
                        touchesActivePages = CLodVirtualShadowBoundsTouchActivePagesInClip(
                            meshletCenterWorld,
                            meshletRadiusWorld + shadowDisplacementReach,
                            bucketShadowClipmapIndex,
                            dynamicShadowLayer,
                            meshletFinestLocalMip);
                        meshletFinestLocalMip = min(meshletFinestLocalMip, kVsmLocalMipCount - 1u);
                    }

                    if (!touchesActivePages)
                    {
                        survives = false;
                        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
                    }
                }
#endif

#if CLOD_RT_VIEW
                CLodWalkFor asked = CLodWalkForOf(false, survives);
#elif CLOD_UNIFIED_RT
                CLodWalkFor asked = CLodWalkForOf(survives && !g_clodRasterDone, !g_clodRaysDone && !rasterKeeps);
#else
                CLodWalkFor asked = CLodWalkForOf(survives, false);
#endif
                // Per-meshlet LOD condition 2: terminal meshlets pass
                // automatically; non-terminal meshlets are suppressed when
                // the refined child boundary is still above the threshold and
                // the refined child is resident.
                if (!forceLodDecision && CLodWalkForAny(asked)) {
                    const CLodWalkFor hides = CLodWalkLinkHides(
                        walkPage, CLodClusterCullLink(clusterCullHeader), walkView, meshletCenterWorld, meshletRadiusWorld, asked);
                    if (CLodWalkForAny(hides)) {
                        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CONDITION2, 1);
                    }
                    asked = CLodWalkForOf(asked.raster && !hides.raster, asked.rays && !hides.rays);
                }
#if CLOD_RT_VIEW
                survives = asked.rays;
#else
                survives = asked.raster;
#endif
#if CLOD_UNIFIED_RT
                unifiedRtEmit = asked.rays;
#endif

#if CLOD_ROUTES && !CLOD_RT_VIEW && !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                // Out of raster's lists, and not tested for occlusion here: the depth is not finished.
                if (lateCluster) {
#if CLOD_LATE_LIST
                    lateEmit = survives;
#endif
                    survives = false;
                }
#endif

 #if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                if (survives && CLodWorkGraphOcclusionEnabled() && depthMapDescriptorIndex != 0 &&
                    CLodMeshletBoundsHoldPose(meshletBoundsClassification)) {
                    bool occlusionCulled = false;
                    // Load only the occlusion-specific camera matrices when needed,
                    // keeping them out of registers during the main frustum/LOD loop.
                    StructuredBuffer<ClodCamera> occCameras =
                        ClodHostCameras();
                    if (replaySource) {
                        // Phase 2 replay: HZB is from this frame's Phase 1 depth,
                        // so test current-frame bounding spheres.
                        OcclusionCullingPerspectiveTexture2D(
                            occlusionCulled,
                            depthRes, numDepthMips, hzbUVScale,
                            occCameras[b.viewId].projection,
                            meshletCenterViewSpace,
                            -meshletCenterViewSpace.z,
                            meshletRadiusWorld + meshletDisplacement * cullUniformScale,
                            depthMapDescriptorIndex);
                    } else {
                        // Phase 1: HZB is from previous frame's depth,
                        // so use both the previous object transform and previous bone pose.
                        ClodBoundingSphere previousMeshletBounds;
                        if (skinnedMesh)
                        {
                            previousMeshletBounds = CLodComputePreviousMeshletBounds(
                                desc,
                                pageHeader,
                                pageSlabDesc,
                                pageSlabOff,
                                clusterSkinningRow,
                                b.assemblyTransformIndex);
                        }
                        else
                        {
                            previousMeshletBounds.sphere = clusterCullHeader.bounds;
                        }
                        const row_major matrix prevModelMatrix = ClodComposeAssemblyPrevModel(
                            ClodHostLoadDrawRecord(b.drawRecordIndex).instanceTransformIndex, b.assemblyTransformIndex);
                        const float prevMeshletScale = MaxAxisScale_RowVector(prevModelMatrix);
                        const float3 prevMeshletCenterViewSpace = ToViewSpace(previousMeshletBounds.sphere.xyz, prevModelMatrix, occCameras[b.viewId].prevView);
                        const float prevMeshletRadiusWorld =
                            (previousMeshletBounds.sphere.w + meshletDisplacement) * prevMeshletScale;
                        OcclusionCullingPerspectiveTexture2D(
                            occlusionCulled,
                            depthRes, numDepthMips, hzbUVScale,
                            occCameras[b.viewId].prevUnjitteredProjection,
                            prevMeshletCenterViewSpace,
                            -prevMeshletCenterViewSpace.z,
                            prevMeshletRadiusWorld,
                            depthMapDescriptorIndex);
                    }
                    if (occlusionCulled) {
                        if (!replaySource) {
                            occlusionCulled = ReplayTryAppendMeshlet(
                                b.drawRecordIndex,
                                b.viewId,
                                b.directory,
                                localMeshlet,
                                b.pageAddress,
                                b.assemblyTransformIndex);
                        }
                        survives = !occlusionCulled; // drawn when there was no room to look at it again
                        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_OCCLUSION, 1);
                    }
                }
 #endif
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
#if CLOD_RT_VIEW
                CLodCountListedCluster(CLOD_LISTED_RAY_CLUSTERS, survives, clusterCullHeader.bounds, objectModelMatrix[3].xyz);
#else
                CLodCountListedCluster(CLOD_LISTED_RASTER_CLUSTERS, survives, clusterCullHeader.bounds, objectModelMatrix[3].xyz);
                CLodCountListedCluster(CLOD_LISTED_RAY_CLUSTERS, unifiedRtEmit, clusterCullHeader.bounds, objectModelMatrix[3].xyz);
#endif
#endif
            } else {
                WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_PAGE_BOUNDS, 1);
            }
        } else {
            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_OUT_OF_RANGE, 1);
        }

        const bool contributes = active && survives;
#if CLOD_UNIFIED_RT
        CLodUnifiedAppendRayTracingCluster(active && unifiedRtEmit, b, localMeshletIndex, clusterPaletteIndex);
#endif
#if CLOD_LATE_LIST
        CLodAppendLateCluster(active && lateEmit, b, localMeshletIndex, clusterPaletteIndex);
#endif
        uint shadowClipmapIndex = CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX;
        VsmClipmapInfo shadowClipmapInfo = (VsmClipmapInfo)0;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        if (contributes && CLodVirtualShadowLoadClipmap(bucketShadowClipmapIndex, shadowClipmapInfo))
        {
            shadowClipmapIndex = bucketShadowClipmapIndex;
        }
#endif

#if !CLOD_WG_ENABLE_SW_CLASSIFICATION
        uint hwLaneWriteCount = contributes ? 1u : 0u;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        uint2 hwMinPageCoord = uint2(0u, 0u);
        uint2 hwMaxPageCoord = uint2(0u, 0u);
        uint2 hwMinBlockCoord = uint2(0u, 0u);
        uint2 hwBlockCount = uint2(0u, 0u);
        const bool hwUsesVsmBlocks =
            contributes &&
            shadowClipmapIndex != CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX &&
            CLodVirtualShadowComputeMeshletBlockCoverage(
                meshletCenterWorld,
                meshletRadiusWorld + shadowDisplacementReach,
                shadowClipmapIndex,
                shadowClipmapInfo,
                hwMinPageCoord,
                hwMaxPageCoord,
                hwMinBlockCoord,
                hwBlockCount);
        if (hwUsesVsmBlocks)
        {
            hwLaneWriteCount = CLodVirtualShadowCountVisibleClusterBlocksForMeshlet(
                shadowClipmapIndex,
                hwMinPageCoord,
                hwMaxPageCoord,
                hwMinBlockCoord,
                hwBlockCount,
                dynamicShadowLayer);
        }
#endif
        const uint4 hwMask = WaveActiveBallot(hwLaneWriteCount != 0u);
        const uint hwWriteCount = WaveActiveSum(hwLaneWriteCount);
        totalSurvivors += hwWriteCount;

        if (hwWriteCount > 0u) {
            const uint hwLeader = WaveFirstLaneFromMask(hwMask);
            const uint hwPrefix = WavePrefixSum(hwLaneWriteCount);

            uint hwBase = 0u;
            uint hwCombinedBase = 0u;
            if (WaveGetLaneIndex() == hwLeader) {
                InterlockedAdd(replayState[0].visibleClusterCombinedCount, hwWriteCount, hwCombinedBase);
                WGTelemetryAdd(WG_COUNTER_VISIBLE_CLUSTERS_WANTED, hwWriteCount);
            }
            hwCombinedBase = WaveReadLaneAt(hwCombinedBase, hwLeader);

            const uint hwAvail =
                (hwCombinedBase < hwVisibleClusterWriteCapacity)
                    ? min(hwWriteCount, hwVisibleClusterWriteCapacity - hwCombinedBase)
                    : 0u;

            if (WaveGetLaneIndex() == hwLeader) {
                InterlockedAdd(visibleClusterCounter[0], hwAvail, hwBase);
            }
            hwBase = WaveReadLaneAt(hwBase, hwLeader);

            const uint hwGlobalBase = phase1HWBase + hwBase;
            const uint hwLaneAvail =
                (hwPrefix < hwAvail)
                    ? min(hwLaneWriteCount, hwAvail - hwPrefix)
                    : 0u;

            if (WaveGetLaneIndex() == hwLeader && (hwCombinedBase + hwWriteCount > hwVisibleClusterWriteCapacity)) {
                CLodNoteVirtualShadowWorkDropped(hwCombinedBase + hwWriteCount - max(hwCombinedBase, hwVisibleClusterWriteCapacity));
                InterlockedMin(replayState[0].visibleClusterCombinedCount, hwVisibleClusterWriteCapacity);
            }

            if (WaveGetLaneIndex() == hwLeader) {
                WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_VISIBLE_CLUSTER_WRITES, hwAvail);
            }

            if (hwLaneAvail != 0u) {
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                if (hwUsesVsmBlocks)
                {
                    CLodVirtualShadowEmitVisibleClusterBlocksForMeshlet(
                        visibleClusters,
                        visibleClusterTransformIndices,
                        hwGlobalBase + hwPrefix,
                        hwLaneAvail,
                        uint2(b.assemblyTransformIndex, clusterPaletteIndex),
                        b.viewId,
                        b.drawRecordIndex,
                        localMeshletIndex,
                        b.pageAddress,
                        shadowClipmapIndex,
                        hwMinPageCoord,
                        hwMaxPageCoord,
                        hwMinBlockCoord,
                        hwBlockCount,
                        dynamicShadowLayer);
                }
                else
#endif
                {
                    CLodStoreVisibleClusterForShadowLayer(
                        visibleClusters,
                        hwGlobalBase + hwPrefix,
                        b.viewId,
                        b.drawRecordIndex,
                        localMeshletIndex,
                        b.pageAddress,
                        shadowClipmapIndex,
                        dynamicShadowLayer);
                    visibleClusterTransformIndices[hwGlobalBase + hwPrefix] = uint2(b.assemblyTransformIndex, clusterPaletteIndex);
                }
            }
        }
#else
        // Benchmark mode: bypass all SW/HW classification and SW batch generation.
        // Survivors go straight through the HW path so the work-graph cost excludes
        // the software-raster routing logic itself.
        if (!swRasterEnabled) {
            uint hwLaneWriteCount = contributes ? 1u : 0u;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            uint2 hwMinPageCoord = uint2(0u, 0u);
            uint2 hwMaxPageCoord = uint2(0u, 0u);
            uint2 hwMinBlockCoord = uint2(0u, 0u);
            uint2 hwBlockCount = uint2(0u, 0u);
            const bool hwUsesVsmBlocks =
                contributes &&
                shadowClipmapIndex != CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX &&
                CLodVirtualShadowComputeMeshletBlockCoverage(
                    meshletCenterWorld,
                    meshletRadiusWorld + shadowDisplacementReach,
                    shadowClipmapIndex,
                    shadowClipmapInfo,
                    hwMinPageCoord,
                    hwMaxPageCoord,
                    hwMinBlockCoord,
                    hwBlockCount);
            if (hwUsesVsmBlocks)
            {
                hwLaneWriteCount = CLodVirtualShadowCountVisibleClusterBlocksForMeshlet(
                    shadowClipmapIndex,
                    hwMinPageCoord,
                    hwMaxPageCoord,
                    hwMinBlockCoord,
                    hwBlockCount,
                    dynamicShadowLayer);
            }
#endif
            const uint4 hwMask = WaveActiveBallot(hwLaneWriteCount != 0u);
            const uint hwWriteCount = WaveActiveSum(hwLaneWriteCount);
            totalSurvivors += hwWriteCount;

            if (hwWriteCount > 0u) {
                const uint hwLeader = WaveFirstLaneFromMask(hwMask);
                const uint hwPrefix = WavePrefixSum(hwLaneWriteCount);

                uint hwBase = 0u;
                uint hwCombinedBase = 0u;
                if (WaveGetLaneIndex() == hwLeader) {
                    InterlockedAdd(replayState[0].visibleClusterCombinedCount, hwWriteCount, hwCombinedBase);
                    WGTelemetryAdd(WG_COUNTER_VISIBLE_CLUSTERS_WANTED, hwWriteCount);
                }
                hwCombinedBase = WaveReadLaneAt(hwCombinedBase, hwLeader);

                const uint hwAvail =
                    (hwCombinedBase < hwVisibleClusterWriteCapacity)
                        ? min(hwWriteCount, hwVisibleClusterWriteCapacity - hwCombinedBase)
                        : 0u;

                if (WaveGetLaneIndex() == hwLeader) {
                    InterlockedAdd(visibleClusterCounter[0], hwAvail, hwBase);
                }
                hwBase = WaveReadLaneAt(hwBase, hwLeader);

                const uint hwGlobalBase = phase1HWBase + hwBase;
                const uint hwLaneAvail =
                    (hwPrefix < hwAvail)
                        ? min(hwLaneWriteCount, hwAvail - hwPrefix)
                        : 0u;

                if (WaveGetLaneIndex() == hwLeader && (hwCombinedBase + hwWriteCount > hwVisibleClusterWriteCapacity)) {
                    CLodNoteVirtualShadowWorkDropped(hwCombinedBase + hwWriteCount - max(hwCombinedBase, hwVisibleClusterWriteCapacity));
                    InterlockedMin(replayState[0].visibleClusterCombinedCount, hwVisibleClusterWriteCapacity);
                }

                if (WaveGetLaneIndex() == hwLeader) {
                    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_VISIBLE_CLUSTER_WRITES, hwAvail);
                }

                if (hwLaneAvail != 0u) {
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                    if (hwUsesVsmBlocks)
                    {
                        CLodVirtualShadowEmitVisibleClusterBlocksForMeshlet(
                            visibleClusters,
                            visibleClusterTransformIndices,
                            hwGlobalBase + hwPrefix,
                            hwLaneAvail,
                            uint2(b.assemblyTransformIndex, clusterPaletteIndex),
                            b.viewId,
                            b.drawRecordIndex,
                            localMeshletIndex,
                            b.pageAddress,
                            shadowClipmapIndex,
                            hwMinPageCoord,
                            hwMaxPageCoord,
                            hwMinBlockCoord,
                            hwBlockCount,
                            dynamicShadowLayer);
                    }
                    else
#endif
                    {
                        CLodStoreVisibleClusterForShadowLayer(
                            visibleClusters,
                            hwGlobalBase + hwPrefix,
                            b.viewId,
                            b.drawRecordIndex,
                            localMeshletIndex,
                            b.pageAddress,
                            shadowClipmapIndex,
                            dynamicShadowLayer);
                        visibleClusterTransformIndices[hwGlobalBase + hwPrefix] = uint2(b.assemblyTransformIndex, clusterPaletteIndex);
                    }
                }
            }

            continue;
        }

        // SW/HW classification.
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        // A local light face. Reyes does not render them yet. The software raster does, but only meshlets wholly in
        // front of the near plane: it projects without clipping.
        const bool vsmLocalFace =
            bucketShadowClipmapIndex >= kVsmFirstLocalSlice &&
            bucketShadowClipmapIndex < kVsmMaxSliceCount;
        const bool vsmLocalFaceSoftwareRasterable =
            -meshletCenterViewSpace.z - meshletRadiusWorld > cullCam.zNear;
#else
        const bool vsmLocalFace = false;
        const bool vsmLocalFaceSoftwareRasterable = false;
#endif
        bool isSW = false;
        if (contributes) {
            WGTelemetryAdd(WG_COUNTER_CLASSIFY_CONTRIBUTING, 1);
        }
        const bool outputReyes =
#if CLOD_WG_ENABLE_REYES_VISIBILITY
            contributes && meshletNeedsReyesDisplacement && !vsmLocalFace;
#else
            false;
#endif

        if (contributes && !meshletNeedsReyesDisplacement) {
            if (swRasterEnabled) {
                const float projectedDiameter = CLodProjectedDiameterPixels(
                    meshletRadiusWorld,
                    cullCam.projY,
                    viewHeightPixels,
                    meshletCenterViewSpace.z,
                    cullCam.zNear,
                    cullCameraIsOrtho);
                // A local face's projection is mip 0's; a meshlet with no active pages that fine rasterizes into
                // coarser mips only, where it is 2^mip times smaller. Route it by the size it is drawn at.
                const float routedDiameter = vsmLocalFace
                    ? projectedDiameter * exp2(-(float)meshletFinestLocalMip)
                    : projectedDiameter;
                isSW = routedDiameter < swDiameterThreshold && (!vsmLocalFace || vsmLocalFaceSoftwareRasterable);
            } else {
                WGTelemetryAdd(WG_COUNTER_CLASSIFY_SW_DISABLED, 1);
            }
        }

        const bool isHW = contributes && !isSW && !outputReyes;
        bool outputSW = contributes && isSW;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        if (outputSW)
        {
            uint2 swMinPageCoord = uint2(0u, 0u);
            uint2 swMaxPageCoord = uint2(0u, 0u);
            uint2 swMinBlockCoord = uint2(0u, 0u);
            uint2 swBlockCount = uint2(0u, 0u);
            outputSW =
                shadowClipmapIndex != CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX &&
                CLodVirtualShadowComputeMeshletBlockCoverage(
                    meshletCenterWorld,
                    meshletRadiusWorld,
                    shadowClipmapIndex,
                    shadowClipmapInfo,
                    swMinPageCoord,
                    swMaxPageCoord,
                    swMinBlockCoord,
                    swBlockCount) &&
                (vsmLocalFace
                    // One record for the whole face, as for voxels: the software raster finds the face from the
                    // view's row and walks every mip (SWRasterTriangles).
                    ? CLodVirtualShadowCountLocalFaceBlocksForMeshlet(
                          shadowClipmapIndex, swMinPageCoord, swMaxPageCoord, swBlockCount, dynamicShadowLayer) != 0u
                    : CLodVirtualShadowMeshletTouchesActiveBlock(
                          shadowClipmapIndex,
                          swMinBlockCoord,
                          swBlockCount,
                          dynamicShadowLayer,
                          !dynamicShadowLayer &&
                              CLodWorkGraphShadowDirtyPageCullingEnabled()));
        }
#endif

        if (isHW)       WGTelemetryAdd(WG_COUNTER_CLASSIFY_ROUTED_HW, 1);
        if (outputSW)   WGTelemetryAdd(WG_COUNTER_CLASSIFY_ROUTED_SW, 1);

        // HW path: wave-cooperative bottom-up write
        {
            uint hwLaneWriteCount = isHW ? 1u : 0u;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            uint2 hwMinPageCoord = uint2(0u, 0u);
            uint2 hwMaxPageCoord = uint2(0u, 0u);
            uint2 hwMinBlockCoord = uint2(0u, 0u);
            uint2 hwBlockCount = uint2(0u, 0u);
            const bool hwUsesVsmBlocks =
                isHW &&
                shadowClipmapIndex != CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX &&
                CLodVirtualShadowComputeMeshletBlockCoverage(
                    meshletCenterWorld,
                    meshletRadiusWorld + shadowDisplacementReach,
                    shadowClipmapIndex,
                    shadowClipmapInfo,
                    hwMinPageCoord,
                    hwMaxPageCoord,
                    hwMinBlockCoord,
                    hwBlockCount);
            if (hwUsesVsmBlocks)
            {
                hwLaneWriteCount = CLodVirtualShadowCountVisibleClusterBlocksForMeshlet(
                    shadowClipmapIndex,
                    hwMinPageCoord,
                    hwMaxPageCoord,
                    hwMinBlockCoord,
                    hwBlockCount,
                    dynamicShadowLayer);
            }
#endif
            const uint4 hwMask = WaveActiveBallot(hwLaneWriteCount != 0u);
            const uint hwWriteCount = WaveActiveSum(hwLaneWriteCount);
            totalSurvivors += hwWriteCount;

            if (hwWriteCount > 0u) {
                const uint hwLeader = WaveFirstLaneFromMask(hwMask);
                const uint hwPrefix = WavePrefixSum(hwLaneWriteCount);

                uint hwBase = 0u;
                uint hwCombinedBase = 0u;
                if (WaveGetLaneIndex() == hwLeader) {
                    InterlockedAdd(replayState[0].visibleClusterCombinedCount, hwWriteCount, hwCombinedBase);
                    WGTelemetryAdd(WG_COUNTER_VISIBLE_CLUSTERS_WANTED, hwWriteCount);
                }
                hwCombinedBase = WaveReadLaneAt(hwCombinedBase, hwLeader);

                const uint hwAvail =
                    (hwCombinedBase < hwVisibleClusterWriteCapacity)
                        ? min(hwWriteCount, hwVisibleClusterWriteCapacity - hwCombinedBase)
                        : 0u;

                if (WaveGetLaneIndex() == hwLeader) {
                    InterlockedAdd(visibleClusterCounter[0], hwAvail, hwBase);
                }
                hwBase = WaveReadLaneAt(hwBase, hwLeader);

                const uint hwGlobalBase = phase1HWBase + hwBase;
                const uint hwLaneAvail =
                    (hwPrefix < hwAvail)
                        ? min(hwLaneWriteCount, hwAvail - hwPrefix)
                        : 0u;

                if (WaveGetLaneIndex() == hwLeader && (hwCombinedBase + hwWriteCount > hwVisibleClusterWriteCapacity)) {
                    CLodNoteVirtualShadowWorkDropped(hwCombinedBase + hwWriteCount - max(hwCombinedBase, hwVisibleClusterWriteCapacity));
                    InterlockedMin(replayState[0].visibleClusterCombinedCount, hwVisibleClusterWriteCapacity);
                }

                if (WaveGetLaneIndex() == hwLeader) {
                    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_VISIBLE_CLUSTER_WRITES, hwAvail);
                }

                if (hwLaneAvail != 0u) {
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                    if (hwUsesVsmBlocks)
                    {
                        CLodVirtualShadowEmitVisibleClusterBlocksForMeshlet(
                            visibleClusters,
                            visibleClusterTransformIndices,
                            hwGlobalBase + hwPrefix,
                            hwLaneAvail,
                            uint2(b.assemblyTransformIndex, clusterPaletteIndex),
                            b.viewId,
                            b.drawRecordIndex,
                            localMeshletIndex,
                            b.pageAddress,
                            shadowClipmapIndex,
                            hwMinPageCoord,
                            hwMaxPageCoord,
                            hwMinBlockCoord,
                            hwBlockCount,
                            dynamicShadowLayer);
                    }
                    else
#endif
                    {
                        CLodStoreVisibleClusterForShadowLayer(
                            visibleClusters,
                            hwGlobalBase + hwPrefix,
                            b.viewId,
                            b.drawRecordIndex,
                            localMeshletIndex,
                            b.pageAddress,
                            shadowClipmapIndex,
                            dynamicShadowLayer);
                        visibleClusterTransformIndices[hwGlobalBase + hwPrefix] = uint2(b.assemblyTransformIndex, clusterPaletteIndex);
                    }
                }
            }
        }

#if CLOD_WG_ENABLE_REYES_VISIBILITY
        // WG Reyes path: write visible clusters into the top-down SW-owned region so the
        // later HW raster compaction never sees them as regular hardware clusters.
        {
            const uint4 reyesMask = WaveActiveBallot(outputReyes);
            const uint reyesIterCount = CountBits128(reyesMask);
            totalSurvivors += reyesIterCount;
            uint reyesAvail = 0u;

            if (reyesIterCount > 0u) {
                const uint reyesLeader = WaveFirstLaneFromMask(reyesMask);
                const uint reyesRank = GetLaneRankInGroup(reyesMask, WaveGetLaneIndex());

                uint reyesBase = 0u;
                uint reyesCombinedBase = 0u;
                if (WaveGetLaneIndex() == reyesLeader) {
                    InterlockedAdd(replayState[0].visibleClusterCombinedCount, reyesIterCount, reyesCombinedBase);
                    WGTelemetryAdd(WG_COUNTER_VISIBLE_CLUSTERS_WANTED, reyesIterCount);
                }
                reyesCombinedBase = WaveReadLaneAt(reyesCombinedBase, reyesLeader);

                reyesAvail =
                    (reyesCombinedBase < swVisibleClusterWriteCapacity)
                        ? min(reyesIterCount, swVisibleClusterWriteCapacity - reyesCombinedBase)
                        : 0u;

                if (WaveGetLaneIndex() == reyesLeader) {
                    InterlockedAdd(swVisibleClusterCounter[0], reyesAvail, reyesBase);
                }
                reyesBase = WaveReadLaneAt(reyesBase, reyesLeader);

                if (WaveGetLaneIndex() == reyesLeader && (reyesCombinedBase + reyesIterCount > swVisibleClusterWriteCapacity)) {
                    CLodNoteVirtualShadowWorkDropped(reyesCombinedBase + reyesIterCount - max(reyesCombinedBase, swVisibleClusterWriteCapacity));
                    InterlockedMin(replayState[0].visibleClusterCombinedCount, swVisibleClusterWriteCapacity);
                }

                if (outputReyes && (reyesRank < reyesAvail)) {
                    const uint reyesIndex = visibleClusterCapacity - 1u - (swWriteBase + reyesBase + reyesRank);
                    CLodStoreVisibleClusterForShadowLayer(
                        visibleClusters,
                        reyesIndex,
                        b.viewId,
                        b.drawRecordIndex,
                        localMeshletIndex,
                        b.pageAddress,
                        shadowClipmapIndex,
                        dynamicShadowLayer);
                    reyesClusterTransformIndices[reyesIndex] = uint2(b.assemblyTransformIndex, clusterPaletteIndex);
                    gs_reyesSeedBatchIndices[reyesPending + reyesRank] = reyesIndex;
                }
            }

            reyesPending += reyesAvail;
        }
#endif

        // SW path: wave-cooperative top-down write + batch accumulate
        {
            const uint4 swMask = WaveActiveBallot(outputSW);
            const uint swIterCount = CountBits128(swMask);
            totalSurvivors += swIterCount;
            uint swAvail = 0;

            if (swIterCount > 0) {
                const uint swLeader = WaveFirstLaneFromMask(swMask);
                const uint swRank = GetLaneRankInGroup(swMask, WaveGetLaneIndex());

                uint swBase = 0;
                uint swCombinedBase = 0;
                if (WaveGetLaneIndex() == swLeader) {
                    InterlockedAdd(replayState[0].visibleClusterCombinedCount, swIterCount, swCombinedBase);
                    WGTelemetryAdd(WG_COUNTER_VISIBLE_CLUSTERS_WANTED, swIterCount);
                }
                swCombinedBase = WaveReadLaneAt(swCombinedBase, swLeader);

                swAvail =
                    (swCombinedBase < swVisibleClusterWriteCapacity)
                        ? min(swIterCount, swVisibleClusterWriteCapacity - swCombinedBase)
                        : 0u;

                if (WaveGetLaneIndex() == swLeader) {
                    InterlockedAdd(swVisibleClusterCounter[0], swAvail, swBase);
                }
                swBase = WaveReadLaneAt(swBase, swLeader);

                if (WaveGetLaneIndex() == swLeader && (swCombinedBase + swIterCount > swVisibleClusterWriteCapacity)) {
                    CLodNoteVirtualShadowWorkDropped(swCombinedBase + swIterCount - max(swCombinedBase, swVisibleClusterWriteCapacity));
                    InterlockedMin(replayState[0].visibleClusterCombinedCount, swVisibleClusterWriteCapacity);
                }

                if (outputSW && (swRank < swAvail)) {
                    // Write visible cluster top-down from the end of the buffer.
                    const uint swIndex = visibleClusterCapacity - 1 - (swWriteBase + swBase + swRank);
                    CLodStoreVisibleClusterForShadowLayer(
                        visibleClusters,
                        swIndex,
                        b.viewId,
                        b.drawRecordIndex,
                        localMeshletIndex,
                        b.pageAddress,
                        shadowClipmapIndex,
                        dynamicShadowLayer);
                    visibleClusterTransformIndices[swIndex] = uint2(b.assemblyTransformIndex, clusterPaletteIndex);

                    // Accumulate index into batch buffer.
#if CLOD_WG_ENABLE_SW_NODE_OUTPUT
                    gs_swBatchIndices[swPending + swRank] = swIndex;
#endif
                }
            }
#if CLOD_WG_ENABLE_SW_NODE_OUTPUT
            swPending += swAvail; // uniform, swAvail derived from wave-uniform values
#endif
        }
#endif

    }

#if CLOD_WG_ENABLE_REYES_VISIBILITY
    Barrier(reyesClusterTransformIndices, DEVICE_SCOPE);
#endif
#if CLOD_WG_ENABLE_SW_NODE_OUTPUT || CLOD_WG_ENABLE_REYES_VISIBILITY
    // SWRaster re-reads visibleClusters through UAV indirection in the same work graph.
    // The Work Graphs spec requires globallycoherent accesses plus a device-scope
    // barrier before the node invocation request for this producer-consumer pattern.
    Barrier(visibleClusters, DEVICE_SCOPE | GROUP_SYNC);
#endif

    swPendingOut = swPending;
    reyesPendingOut = reyesPending;

    if (isWaveLeader) {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_SURVIVING_LANES, totalSurvivors);
        if (totalSurvivors == 0) {
            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_ZERO_SURVIVOR_WAVES, 1);
        }
    }
}

#endif // CLOD_CLUSTER_CULL_HLSLI
