// The work graph culling backend: its nodes over the shared culling headers. Compile with DXC target: lib_6_8 (Shader Model 6.8)
#include "CLodShaders/include/clodClusterCull.hlsli"
#include "CLodShaders/include/clodVoxelRasterWork.hlsli"

void CLodHandleRenderableLeaf(
    TraverseNodeRecord rec,
    bool parentAllowsRefine,
    CLodMeshMetadata clodMeshMetadata,
    ClusterLODNode node,
    row_major matrix objectModelMatrix,
    float lodUniformScale,
    ClodCullingCamera lodCam,
    bool lodCameraIsOrtho,
    ClodCamera cullCamera,
    bool forceLodDecision,
    ClodMeshTemplate instanceData,
    bool nodeTouchesDirtyPages,
    bool dirtyPageCullingEnabled,
    out CLodClusterRunRecord bucketRecord,
    out uint n64,
    out uint n32,
    out uint n16,
    out uint n8,
    out uint n4,
    out uint n2,
    out uint n1,
    out bool emitBucket)
{
    bucketRecord = (CLodClusterRunRecord)0;
    n64 = 0;
    n32 = 0;
    n16 = 0;
    n8 = 0;
    n4 = 0;
    n2 = 0;
    n1 = 0;
    emitBucket = false;

    CLodRenderableLeaf leaf;
    if (!CLodPrepareRenderableLeaf(
        clodMeshMetadata,
        node,
        parentAllowsRefine,
        objectModelMatrix,
        lodUniformScale,
        lodCam,
        lodCameraIsOrtho,
        nodeTouchesDirtyPages,
        forceLodDecision,
        rec.drawRecordIndex,
        rec.viewId,
        leaf))
    {
        return;
    }
    const bool assemblyPartTraversal = rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
    const bool assemblyPartVoxelLeaf =
        assemblyPartTraversal &&
        leaf.isVoxel &&
        ((leaf.group.flags & CLOD_GROUP_FLAG_IS_ASSEMBLY_VOXEL) == 0u);
    if (assemblyPartVoxelLeaf)
    {
        WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_VOXEL_LEAF_RECORDS, 1);
    }

    if (!forceLodDecision && CLodRefinedChildSuppressesParent(
        0u,
        node.range.countMinusOne - 1u,
        node.range.countMinusOne != 0u,
        objectModelMatrix,
        lodUniformScale,
        lodCam,
        lodCameraIsOrtho,
        rec.drawRecordIndex,
        rec.viewId,
        leaf.errorOverDistance,
        0.0f.xxx,
        -1.0f,
        true,
        false))
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CONDITION2, 1);
        if ((leaf.group.flags & CLOD_GROUP_FLAG_IS_ASSEMBLY_VOXEL) != 0u)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_VOXEL_SUPPRESSED_BY_CHILD_RECORDS, 1);
        }
    }
    else if (!leaf.canRender)
    {
        // The group was requested above; keep traversal/request side effects
        // but do not emit render work until the page data is resident.
        if ((leaf.group.flags & CLOD_GROUP_FLAG_IS_ASSEMBLY_VOXEL) != 0u)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_VOXEL_NONRESIDENT_RECORDS, 1);
        }
    }
    else if (leaf.isVoxel)
    {
#if CLOD_WG_ENABLE_VOXEL_OUTPUT
        if (assemblyPartVoxelLeaf)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_VOXEL_RASTER_WORK_RECORDS, 1);
        }
        CLodAppendVoxelRasterWorkForLeaf(
            clodMeshMetadata,
            rec.drawRecordIndex,
            rec.assemblyTransformIndex,
            rec.viewId,
            node,
            leaf.group,
            objectModelMatrix,
            lodUniformScale,
            cullCamera,
            dirtyPageCullingEnabled);
#endif
    }
    else
    {
        // Final emit for triangle meshlet payloads.
        const uint segGlobalIndex = node.range.indexOrOffset;
        const ClusterLODGroupSegment seg = CLodLoadNodeSegment(node);

        emitBucket = (seg.meshletCount != 0);

        if (emitBucket) {
            WGTelemetryAdd(WG_COUNTER_SEGMENT_EVALUATE_EMIT_BUCKET_THREADS, 1);
            if (assemblyPartTraversal)
            {
                WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_TRIANGLE_BUCKET_RECORDS, 1);
            }
            const GroupPageMapEntry pageEntry = CLodLoadPageMapEntry(seg.pageIndex);
            if (pageEntry.slabDescriptorIndex == 0u)
            {
                WGTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_ZERO_PAGE_SLAB, 1);
                CLodNoteVirtualShadowWorkDropped(1u);
                emitBucket = false;
                return;
            }

            bucketRecord.drawRecordIndex = rec.drawRecordIndex;
            bucketRecord.viewId = rec.viewId;
            bucketRecord.groupIdPacked = PackGroupId(node.range.ownerGroupId, UnpackSourceTag(rec.nodeIdPacked));
            bucketRecord.clusterIndexAndCount = PackClusterIndexAndCount(seg.firstMeshletInPage, 0); // count set per-record below
            bucketRecord.pageSlabDescriptorIndex = pageEntry.slabDescriptorIndex;
            bucketRecord.pageSlabByteOffset = pageEntry.slabByteOffset;
            bucketRecord.assemblyTransformIndex = rec.assemblyTransformIndex;
            // Decompose meshlet count into bucket-sized records (max 8 records)
            uint tail = seg.meshletCount;
            uint budget = MAX_RECORDS_PER_SEGMENT;

            n64 = min(tail / 64, budget);
            tail -= n64 * 64;
            budget -= n64;

            if (tail >= 32 && budget >= 2) { n32 = 1; tail -= 32; budget--; }
            if (tail >= 16 && budget >= 2) { n16 = 1; tail -= 16; budget--; }
            if (tail >= 8  && budget >= 2) { n8  = 1; tail -= 8;  budget--; }
            if (tail >= 4  && budget >= 2) { n4  = 1; tail -= 4;  budget--; }
            if (tail >= 2  && budget >= 2) { n2  = 1; tail -= 2;  budget--; }

            if      (tail > 32) { n64++; }
            else if (tail > 16) { n32++; }
            else if (tail > 8)  { n16++; }
            else if (tail > 4)  { n8++;  }
            else if (tail > 2)  { n4++;  }
            else if (tail > 1)  { n2++;  }
            else if (tail > 0)  { n1 = 1; }
        }
    }
}

// Node: ObjectCull (entry)
#ifndef CLOD_COMPUTE_INCLUDE_ONLY
[Shader("node")]
[NodeID("ObjectCull")]
[NodeLaunch("broadcasting")]
[NumThreads(64, 1, 1)]
[NodeMaxDispatchGrid(10000, 1, 1)]
[NodeIsProgramEntry]
void WG_ObjectCull(
    DispatchNodeInputRecord< ObjectCullRecord> inRec,
    const uint3 vGroupThreadID : SV_GroupThreadID,
    const uint3 vDispatchThreadID : SV_DispatchThreadID,
    [MaxRecords(64)] NodeOutput<TraverseNodeRecord> TraverseNodes) {
    const ObjectCullRecord hdr = inRec.Get();
    const bool inRange = (vDispatchThreadID.x < hdr.activeDrawCount);
    bool entryVisible = inRange;
    uint drawRecordIndex = 0u;

    WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_THREADS, 1);
    if (inRange) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_IN_RANGE_THREADS, 1);
    }

    uint outCount = 0;
    TraverseNodeRecord outRecord = (TraverseNodeRecord) 0;

    if (entryVisible) {
        StructuredBuffer<uint2> activeDrawSetIndicesBuffer =
                    ResourceDescriptorHeap[hdr.activeDrawSetIndicesSRVIndex];
        StructuredBuffer<uint> drawRecordVisibilityGenerations =
                    ResourceDescriptorHeap[hdr.drawRecordVisibilityGenerationSRVIndex];

        const uint2 activeEntry = activeDrawSetIndicesBuffer[vDispatchThreadID.x];
        drawRecordIndex = activeEntry.x;
        const uint activeGeneration = activeEntry.y;
        // Active lists may name records newer than this generation version; rows
        // past its count belong to another version and must not be compared.
        if (activeGeneration == 0u || drawRecordIndex >= hdr.drawRecordVisibilityGenerationCount ||
            drawRecordVisibilityGenerations[drawRecordIndex] != activeGeneration) {
            WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_STALE_GENERATION, 1);
            entryVisible = false;
        }
    }

    if (entryVisible) {
        const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(drawRecordIndex);
        const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
        const ClodInstanceTransform instanceTransform =
            ClodLoadAssemblyInstanceTransform(drawRecord, CLOD_ASSEMBLY_TRANSFORM_SENTINEL);
        const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
        const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
        const uint topNodeId = CLodResolveTopNode(clodMeshMetadata);
        const bool voxelTopNodeCandidate = CLodPartHasVoxelBase(clodMeshMetadata);
        if (voxelTopNodeCandidate)
        {
            WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_CANDIDATES, 1);
        }

        const bool objectIsSkinned =
            (clodMeshMetadata.vertexFlags & VERTEX_SKINNED) != 0u;
        const row_major matrix objectModelMatrix = instanceTransform.model;

        StructuredBuffer<ClodCamera> cameras =
                    ClodHostCameras();
        const ClodCamera camera = cameras[hdr.viewDataIndex];

        float coarseBoundsScale = 1.0f;
        const ClodBoundingSphere coarseBounds =
            ClodHostLoadCoarseCullBounds(drawRecordIndex, instanceData, coarseBoundsScale);
        const float3 objectSpaceCenter = coarseBounds.sphere.xyz;
        const float3 viewSpaceCenter = ToViewSpace(objectSpaceCenter, objectModelMatrix, camera.view);
        // Assembly material/subset draws share one fitted conservative sphere.
        // Final clusters are culled with their live palette-deformed spheres.
        const float worldRadius = coarseBounds.sphere.w * coarseBoundsScale *
            MaxAxisScale_RowVector(objectModelMatrix);

        bool culled = false;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        culled = (instanceTransform.flags & CLOD_INSTANCE_FLAG_NO_SHADOW) != 0u;
#endif
        if (any(isnan(viewSpaceCenter)) || any(isinf(viewSpaceCenter)) || isnan(worldRadius) || isinf(worldRadius)) {
            WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_INVALID_BOUNDS, 1);
            culled = true;
        }
        else if (CLodWorkGraphFrustumCullingEnabled() &&
            CLodDrawSphereOutsideFrustum(
                instanceData, camera, viewSpaceCenter, worldRadius, MaxAxisScale_RowVector(objectModelMatrix))) {
            WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_FRUSTUM, 1);
            if (voxelTopNodeCandidate)
            {
                WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_FRUSTUM_REJECTED, 1);
            }
            culled = true;
        }
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        // Reject the instance before opening its CLOD hierarchy when its
        // conservative object bounds cannot touch any admitted dirty page.
        // Previously this test first happened at the root node, which made
        // every visible instance launch traversal work even for a tiny page
        // budget (and even when there were no rasterable pages).
        if (!culled && !objectIsSkinned &&
            !CLodVirtualShadowInstanceInvalidatedThisFrame(drawRecordIndex) &&
            CLodWorkGraphShadowDirtyPageCullingEnabled())
        {
            const float3 worldCenter = mul(float4(objectSpaceCenter, 1.0f), objectModelMatrix).xyz;
            const float pageRadius = worldRadius + CLodVirtualShadowDisplacementReach(
                instanceData, hdr.viewDataIndex, MaxAxisScale_RowVector(objectModelMatrix));
            if (!CLodVirtualShadowBoundsTouchDirtyPages(
                    worldCenter,
                    pageRadius,
                    hdr.viewDataIndex))
            {
                WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1u);
                culled = true;
            }
        }
#endif
        if (!culled) {
            bool occlusionCulled = false;
            if (CLodWorkGraphOcclusionEnabled() && !camera.isOrtho) {
                StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
                    ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
                const uint depthMapDescriptorIndex =
                    viewDepthSRVIndices[hdr.viewDataIndex].linearDepthSRVIndex;
                if (depthMapDescriptorIndex != 0u) {
                    const row_major matrix prevModelMatrix = instanceTransform.prevModel;
                    const float3 prevViewSpaceCenter =
                        ToViewSpace(objectSpaceCenter, prevModelMatrix, camera.prevView);
                    const float prevUniformScale = MaxAxisScale_RowVector(prevModelMatrix);
                    occlusionCulled = CLodDrawSphereOccluded(
                        instanceData,
                        camera,
                        prevViewSpaceCenter,
                        coarseBounds.sphere.w * coarseBoundsScale * prevUniformScale,
                        prevUniformScale,
                        depthMapDescriptorIndex,
                        camera.prevUnjitteredProjection);
                }
            }
            if (occlusionCulled) {
                WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_OCCLUSION, 1u);
                ReplayTryAppendNode(
                    drawRecordIndex,
                    hdr.viewDataIndex,
                    topNodeId,
                    CLOD_ASSEMBLY_TRANSFORM_SENTINEL);
                entryVisible = false;
            }
        }
        if (!culled && entryVisible) {
            outRecord.viewId = hdr.viewDataIndex;
            outRecord.drawRecordIndex = drawRecordIndex;
            outRecord.nodeIdPacked = PackTraverseNodeId(topNodeId, CLOD_RECORD_SOURCE_PASS1, 1u, 0u);
            outRecord.assemblyTransformIndex = CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
            outCount = 1;

            WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_VISIBLE_THREADS, 1);
            WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_TRAVERSE_RECORDS, 1);
            if (voxelTopNodeCandidate)
            {
                WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_VISIBLE, 1);
                WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_TRAVERSE_RECORDS, 1);
            }
        }
    }

    // Uniform call; per-thread count may be 0/1.
    ThreadNodeOutputRecords<TraverseNodeRecord> outRecs =
        TraverseNodes.GetThreadNodeOutputRecords(outCount);

    if (outCount == 1) {
        outRecs.Get() = outRecord;
    }

    // Must be uniform even when some threads requested 0 records.
    outRecs.OutputComplete();
}

// Node: TraverseNodes (recursive, BVH-only)
[Shader("node")]
[NodeID("TraverseNodes")]
[NodeLaunch("coalescing")]
[NodeIsProgramEntry]
[NumThreads(TRAVERSE_THREADS_PER_GROUP, 1, 1)]
[NodeMaxRecursionDepth(19)] // Could be higher when Reyes is in pure-compute mode
void WG_TraverseNodes(
    [MaxRecords(TRAVERSE_RECORDS_PER_GROUP)] GroupNodeInputRecords<TraverseNodeRecord> inRecs,
    uint GI : SV_GroupIndex,
    [MaxRecords(TRAVERSE_RECORDS_PER_GROUP * BVH_MAX_CHILDREN)] NodeOutput<TraverseNodeRecord> TraverseNodes,
#if CLOD_WG_SPLIT_LEAF_NODE
    [NodeID("LeafNodes")] [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<TraverseNodeRecord> LeafNodes)
#else
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull1,
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull2,
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull4,
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull8,
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull16,
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull32,
    [MaxRecordsSharedWith(TraverseNodes)] NodeOutput<CLodClusterRunRecord> ClusterCull64)
#endif
{
    const uint slot = GI;
    const uint inputCount = inRecs.Count();
    const bool slotActive = slot < inputCount;

    WGTelemetryAdd(WG_COUNTER_TRAVERSE_THREADS, 1);
    CLodTelemetryTraverseWaveLaunch(slotActive);
    if (slot == 0) {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_COALESCED_LAUNCHES, 1);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_COALESCED_INPUT_RECORDS, inputCount);
        if (inputCount > 0 && inputCount <= COALESCED_INPUT_COUNT_HISTOGRAM_BUCKETS) {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_1 + (inputCount - 1), 1);
        }
    }

    uint emitTraverseCount = 0;
    TraverseNodeRecord childRecords[BVH_MAX_CHILDREN];
#if CLOD_WG_SPLIT_LEAF_NODE
    uint emitLeafCount = 0;
    TraverseNodeRecord leafRecords[BVH_MAX_CHILDREN];
#endif
    CLodClusterRunRecord bucketRecord = (CLodClusterRunRecord)0;
    uint n64 = 0, n32 = 0, n16 = 0, n8 = 0, n4 = 0, n2 = 0, n1 = 0;
    bool emitBucket = false;

    if (slotActive) {
        const TraverseNodeRecord rec = inRecs[slot];
        const bool parentAllowsRefine = (UnpackAllowRefine(rec.nodeIdPacked) != 0u);
        if (UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY) {
            WGTelemetryAdd(WG_COUNTER_PHASE2_REPLAY_TRAVERSE_RECORDS_CONSUMED, 1);
        }
        const bool replaySource = (UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY);

        const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(rec.drawRecordIndex);
        const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
        const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
        const bool forceLodDecision = CLodForcedLevelEnabled(clodMeshMetadata);
        const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
        const ClodInstanceTransform instanceTransform =
            ClodLoadAssemblyInstanceTransform(drawRecord, rec.assemblyTransformIndex);
        // Mesh upload creates one node-skinning sidecar entry per CLOD node for
        // skinned meshes and none for rigid meshes. Keep the original source for
        // telemetry so live PSO replacement retains the same resource interface.
#if CLOD_WG_RIGID_ONLY
        bool isSkinned = false;
#else
        // VERTEX_SKINNED is the authoritative layer classification. The node
        // skinning sidecar is absent for procedural-wind meshes and can also be
        // empty for imported meshes whose live deformation is resolved later.
        // Tying this load to telemetry made those meshes switch between dynamic
        // and dirty-cached traversal depending on instrumentation state.
        bool isSkinned = (clodMeshMetadata.vertexFlags & VERTEX_SKINNED) != 0u;
#endif
        const row_major matrix objectModelMatrix = instanceTransform.model;
        StructuredBuffer<ClodCamera> cameras =
            ClodHostCameras();
        const uint cullViewId = rec.viewId;
        const uint lodViewId = CLodResolveLodViewId(cullViewId);
        const ClodCamera cullCamera = cameras[cullViewId];
        const bool replayRootOcclusionCulled = CLodReplayTopNodeOccluded(
            rec,
            clodMeshMetadata,
            drawRecord,
            instanceData,
            instanceTransform,
            cullCamera);
        const ClodCullingCamera lodCam = ClodLoadCullingCamera(lodViewId);
        const bool lodCameraIsOrtho = lodCam.isOrtho != 0u;

        const uint nodeLocalId = UnpackNodeId(rec.nodeIdPacked);
        const ClusterLODNode node = CLodLoadNode(nodeLocalId);
        CLodTelemetryTraverseWaveClassification(
            node.range.kind == CLOD_NODE_INTERNAL,
            isSkinned);
        const bool skinnedAssemblyPortal =
            node.range.kind == CLOD_NODE_PORTAL &&
            isSkinned &&
            clodMeshMetadata.assemblyInstanceCount != 0u;
        const bool assemblyPortalTraversal = rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
        if (assemblyPortalTraversal)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_TRAVERSAL_RECORDS, 1);
        }
        const bool voxelTopNodeCandidate = CLodPartHasVoxelBase(clodMeshMetadata);
        if (voxelTopNodeCandidate && nodeLocalId == CLodResolveTopNode(clodMeshMetadata))
        {
            WGTelemetryAdd(
                node.range.kind == CLOD_NODE_INTERNAL
                    ? WG_COUNTER_VOXEL_ROOT_INTERNAL_RECORDS
                    : WG_COUNTER_VOXEL_ROOT_LEAF_RECORDS,
                1);
        }

        if (node.range.kind == CLOD_NODE_INTERNAL) {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_INTERNAL_NODE_RECORDS, 1);
        }
#if !CLOD_WG_SPLIT_LEAF_NODE
        else {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_LEAF_NODE_RECORDS, 1);
        }
#endif

        const float objectUniformScale = MaxAxisScale_RowVector(objectModelMatrix);
        const float cullUniformScale = objectUniformScale;
        const float lodUniformScale = objectUniformScale;
        ClodBoundingSphere nodeCullBounds = { node.metric.cullCenterAndRadius };
        const uint nodeCullClassification = isSkinned
            ? CLodResolveAnimatedNodeCullSphere(
                nodeLocalId, node.metric.cullCenterAndRadius, clodMeshMetadata,
                rec.drawRecordIndex, instanceData.skinningInstanceSlot,
                rec.assemblyTransformIndex, nodeCullBounds)
            : CLOD_NODE_CULL_STATIC_BIND_POSE;
        CLodTelemetryNodeCullClassification(nodeCullClassification);
        const float3 nodeCullCenterObjectSpace = nodeCullBounds.sphere.xyz;
        const float nodeCullRadiusObjectSpace = nodeCullBounds.sphere.w;
        const float3 nodeLodCenterObjectSpace = node.metric.lodCenterAndRadius.xyz;
        const float nodeLodRadiusObjectSpace = node.metric.lodCenterAndRadius.w;
        const float3 nodeCenterViewSpace = ToViewSpace(nodeCullCenterObjectSpace, objectModelMatrix, cullCamera.view);
        const float nodeRadiusWorld = nodeCullRadiusObjectSpace * cullUniformScale;
        const bool nodeCulled =
            replayRootOcclusionCulled ||
            (CLodWorkGraphFrustumCullingEnabled() &&
             !replaySource &&
             UnpackBoundsTested(rec.nodeIdPacked) == 0u &&
             CLodNodeBoundsOutsideFrustum(
                 nodeCullClassification,
                 node.metric.cullCenterAndRadius,
                 nodeCullBounds,
                 objectModelMatrix,
                 cullUniformScale,
                 instanceData.displacementBound,
                 cullCamera));
    #if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        const bool objectInvalidatedThisFrame = CLodVirtualShadowInstanceInvalidatedThisFrame(rec.drawRecordIndex);
        const bool dirtyPageCullingEnabled =
            !isSkinned && CLodWorkGraphShadowDirtyPageCullingEnabled() && !objectInvalidatedThisFrame;
        const float shadowDisplacementReach = dirtyPageCullingEnabled
            ? CLodVirtualShadowDisplacementReach(instanceData, rec.viewId, cullUniformScale)
            : 0.0f;
    #else
        const bool dirtyPageCullingEnabled = false;
    #endif

        if (nodeCulled) {
            if (nodeCullClassification == CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS)
                WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_EXPLICIT_FRUSTUM_REJECTED, 1u);
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_CULLED_NODE_RECORDS, 1);
        }
        else {
            // LOD pre-filter: for segment-leaves, check if the own group's
            // error-over-distance exceeds threshold (condition 1 of the
            // meshoptimizer rendering rule).  Uses the actual group sphere
            // for accuracy; the BVH node sphere is only for frustum culling.
            // For internal nodes, the BVH node sphere and propagated max
            // error provide a conservative bound.

            if (node.range.kind == CLOD_NODE_PORTAL) {
                WGTelemetryAdd(WG_COUNTER_PORTAL_RECORDS, 1);
                if (rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
                {
                    WGTelemetryAdd(WG_COUNTER_PART_PORTAL_RECORDS, 1);
                }
                // Bind-pose portal proxy bounds are not valid LOD gates for an
                // animated part: it is always wanted, and meshlet bounds cull it.
                // Its node records carry no g_clodRequestOnly, so a part behind a missing group is asked for once that group is in.
                bool portalUsable;
                const bool portalWanted = CLodPortalWanted(
                    node,
                    parentAllowsRefine,
                    objectModelMatrix,
                    lodUniformScale,
                    lodCam,
                    lodCameraIsOrtho,
                    skinnedAssemblyPortal || forceLodDecision,
                    rec.drawRecordIndex,
                    rec.viewId,
                    portalUsable);
                if (!portalWanted || !portalUsable)
                {
                    WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
                }
                else
                {
                    ClusterLODAssemblyInstance portal;
                    if (CLodTryLoadPortal(clodMeshMetadata, node, portal)) {
                        if (portal.stackDepth <= CLOD_ASSEMBLY_MAX_STACK_DEPTH) {
                            TraverseNodeRecord instanceChildRecord = (TraverseNodeRecord)0;
                            instanceChildRecord.drawRecordIndex = rec.drawRecordIndex;
                            instanceChildRecord.viewId = rec.viewId;
                            instanceChildRecord.nodeIdPacked = PackTraverseNodeId(
                                portal.targetNode,
                                UnpackSourceTag(rec.nodeIdPacked),
                                1u,
                                0u);
                            instanceChildRecord.assemblyTransformIndex =
                                portal.transformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL
                                    ? rec.assemblyTransformIndex
                                    : portal.transformIndex;
                            childRecords[emitTraverseCount] = instanceChildRecord;
                            emitTraverseCount++;
                        }
                    }
                }
            }
            else if (node.range.kind != CLOD_NODE_INTERNAL) {
#if CLOD_WG_SPLIT_LEAF_NODE
                leafRecords[emitLeafCount] = rec;
                emitLeafCount++;
#else
                bool leafOcclusionCulled = false;
                if (CLodWorkGraphOcclusionEnabled() &&
                    (!cullCamera.isOrtho || CLOD_VSM_OCCLUSION_CULLING) &&
                    CLodNodeBoundsSupportOcclusion(nodeCullClassification))
                {
                    StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
                        ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
                    const uint depthMapDescriptorIndex =
                        viewDepthSRVIndices[cullViewId].linearDepthSRVIndex;
                    if (depthMapDescriptorIndex != 0u)
                    {
                        ClodBoundingSphere leafOcclusionBounds = nodeCullBounds;
                        row_major matrix leafOcclusionModel = objectModelMatrix;
                        row_major matrix leafOcclusionView = cullCamera.view;
                        row_major matrix leafOcclusionProjection = cullCamera.projection;
                        uint leafOcclusionClassification = nodeCullClassification;

                        if (!replaySource)
                        {
                            leafOcclusionModel = instanceTransform.prevModel;
                            leafOcclusionView = cullCamera.prevView;
                            leafOcclusionProjection = cullCamera.prevUnjitteredProjection;
                            if (isSkinned)
                            {
                                leafOcclusionClassification =
                                    CLodResolveAnimatedNodeCullSphereForPose(
                                        nodeLocalId,
                                        node.metric.cullCenterAndRadius,
                                        clodMeshMetadata,
                                        rec.drawRecordIndex,
                                        instanceData.skinningInstanceSlot,
                                        rec.assemblyTransformIndex,
                                        true,
                                        leafOcclusionBounds);
                            }
                        }

                        if (CLodNodeBoundsSupportOcclusion(leafOcclusionClassification))
                        {
                            leafOcclusionBounds = CLodNodeOcclusionSphere(
                                node.metric.cullCenterAndRadius,
                                leafOcclusionBounds,
                                leafOcclusionClassification);
                            const float leafOcclusionScale =
                                MaxAxisScale_RowVector(leafOcclusionModel);
                            const float3 leafOcclusionCenterView = ToViewSpace(
                                leafOcclusionBounds.sphere.xyz,
                                leafOcclusionModel,
                                leafOcclusionView);
                            leafOcclusionCulled = CLodDrawSphereOccluded(
                                instanceData,
                                cullCamera,
                                leafOcclusionCenterView,
                                leafOcclusionBounds.sphere.w * leafOcclusionScale,
                                leafOcclusionScale,
                                depthMapDescriptorIndex,
                                leafOcclusionProjection);
                        }
                    }
                }

                if (leafOcclusionCulled)
                {
                    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_OCCLUSION, 1u);
                    if (!replaySource)
                    {
                        ReplayTryAppendNode(
                            rec.drawRecordIndex,
                            rec.viewId,
                            nodeLocalId,
                            rec.assemblyTransformIndex);
                    }
                }
                else
                {
                bool nodeTouchesDirtyPages = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                if (dirtyPageCullingEnabled)
                {
                    const float3 nodeCullCenterWorld = mul(float4(nodeCullCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
                    nodeTouchesDirtyPages = CLodVirtualShadowBoundsTouchDirtyPages(
                        nodeCullCenterWorld, nodeRadiusWorld + shadowDisplacementReach, rec.viewId);
                }
#endif

                CLodHandleRenderableLeaf(
                    rec,
                    parentAllowsRefine,
                    clodMeshMetadata,
                    node,
                    objectModelMatrix,
                    lodUniformScale,
                    lodCam,
                    lodCameraIsOrtho,
                    cullCamera,
                    forceLodDecision,
                    instanceData,
                    nodeTouchesDirtyPages,
                    dirtyPageCullingEnabled,
                    bucketRecord,
                    n64,
                    n32,
                    n16,
                    n8,
                    n4,
                    n2,
                    n1,
                    emitBucket);
                }
#endif
            }
            else {
                // Internal node: LOD check + occlusion + child emission.
                const float3 lodCheckWorldCenter = mul(float4(nodeLodCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
                const float lodCheckWorldRadius = nodeLodRadiusObjectSpace * lodUniformScale;
                const float nodeErrorOverDistance = ProjectedGeometricError(
                    lodCheckWorldCenter,
                    lodCheckWorldRadius,
                    CLodNodeSelectionError(node.metric, lodCam),
                    lodUniformScale,
                    lodCam.viewZ,
                    lodCam.zNear,
                    lodCameraIsOrtho);
                const bool nodeWantsTraversal =
                    forceLodDecision ||
                    (parentAllowsRefine && (nodeErrorOverDistance > lodCam.errorOverDistanceThreshold));

                if (!nodeWantsTraversal) {
                    WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
                }
                else {
                    bool nodeTouchesDirtyPages = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                    if (dirtyPageCullingEnabled)
                    {
                        const float3 nodeCullCenterWorld = mul(float4(nodeCullCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
                        nodeTouchesDirtyPages = CLodVirtualShadowBoundsTouchDirtyPages(
                            nodeCullCenterWorld, nodeRadiusWorld + shadowDisplacementReach, rec.viewId);
                    }
#endif

                    if (!nodeTouchesDirtyPages)
                    {
                        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
                    }
                    else {
                        bool occlusionCulled = false;
                        if (!isSkinned && CLodWorkGraphOcclusionEnabled() && (!cullCamera.isOrtho || CLOD_VSM_OCCLUSION_CULLING)) {
                            StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
                                ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
                            const uint depthMapDescriptorIndex = viewDepthSRVIndices[cullViewId].linearDepthSRVIndex;
                            if (depthMapDescriptorIndex != 0) {
                                if (replaySource) {
                                    // Phase 2 replay: HZB is from this frame's Phase 1 depth,
                                    // so test current-frame bounding spheres.
                                    occlusionCulled = CLodDrawSphereOccluded(
                                        instanceData,
                                        cullCamera,
                                        nodeCenterViewSpace,
                                        nodeRadiusWorld,
                                        cullUniformScale,
                                        depthMapDescriptorIndex,
                                        cullCamera.projection);
                                } else {
                                    // Phase 1: HZB is from previous frame's depth,
                                    // so reproject bounding sphere into previous frame's camera space.
                                    const row_major matrix prevModelMatrix = instanceTransform.prevModel;
                                    const float prevNodeCullScale = MaxAxisScale_RowVector(prevModelMatrix);
                                    const float3 prevNodeCenterViewSpace = ToViewSpace(nodeCullCenterObjectSpace, prevModelMatrix, cullCamera.prevView);
                                    const float prevNodeRadiusWorld = nodeCullRadiusObjectSpace * prevNodeCullScale;
                                    occlusionCulled = CLodDrawSphereOccluded(
                                        instanceData,
                                        cullCamera,
                                        prevNodeCenterViewSpace,
                                        prevNodeRadiusWorld,
                                        prevNodeCullScale,
                                        depthMapDescriptorIndex,
                                        cullCamera.prevUnjitteredProjection);
                                }
                            }
                        }

                        if (occlusionCulled) {
                            if (!replaySource) {
                                ReplayTryAppendNode(
                                    rec.drawRecordIndex,
                                    rec.viewId,
                                    UnpackNodeId(rec.nodeIdPacked),
                                    rec.assemblyTransformIndex);
                            }
                        }
                        else {
                            const uint childCount = min(node.range.countMinusOne + 1u, BVH_MAX_CHILDREN);
                            const uint sourceTag = UnpackSourceTag(rec.nodeIdPacked);
                            WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_LOOP_NODES, 1u);
                            WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_LOOP_SLOTS, childCount);

                            // Pre-filter children: load each child, frustum cull + LOD check,
                            // and only emit records for survivors.
                            [loop]
                            for (uint childIndex = 0; childIndex < childCount; ++childIndex) {
                                const uint childNodeId = CLodNodeChild(node, childIndex);
                                const ClusterLODNode child = CLodLoadNode(childNodeId);

                                // LOD pre-filter for internal children only.
                                // Leaf children use the group sphere for LOD (different from node sphere),
                                // so we skip the LOD check here and let the leaf thread handle it.
                                if (!forceLodDecision && child.range.kind == CLOD_NODE_INTERNAL) {
                                    const float3 childWorldCenter = mul(float4(child.metric.lodCenterAndRadius.xyz, 1.0f), objectModelMatrix).xyz;
                                    const float childLodRadiusWorld = child.metric.lodCenterAndRadius.w * lodUniformScale;
                                    const float childEOD = ProjectedGeometricError(
                                        childWorldCenter, childLodRadiusWorld,
                                        CLodNodeSelectionError(child.metric, lodCam), lodUniformScale,
                                        lodCam.viewZ, lodCam.zNear,
                                        lodCameraIsOrtho);
                                    if (childEOD <= lodCam.errorOverDistanceThreshold) {
                                        WGTelemetryAdd(WG_COUNTER_CHILD_PREFILTER_LOD_REJECTED, 1);
                                        continue;
                                    }
                                }

                                // Skinned children resolve this same live sphere
                                // when their emitted record is consumed. Defer
                                // their frustum test instead of evaluating every
                                // animated child twice. Static bind bounds remain
                                // cheap enough to prefilter here.
                                if (!isSkinned) {
                                    ClodBoundingSphere childCullBounds = { child.metric.cullCenterAndRadius };
                                    const uint childCullClassification = CLOD_NODE_CULL_STATIC_BIND_POSE;
                                    CLodTelemetryNodeCullClassification(childCullClassification);
                                    const float3 childCullCenterOS = childCullBounds.sphere.xyz;
                                    const float childCullRadiusOS = childCullBounds.sphere.w;
                                    const float childRadiusWorld = childCullRadiusOS * cullUniformScale;
                                    if (CLodWorkGraphFrustumCullingEnabled() &&
                                        !replaySource &&
                                        CLodNodeBoundsOutsideFrustum(
                                            childCullClassification,
                                            child.metric.cullCenterAndRadius,
                                            childCullBounds,
                                            objectModelMatrix,
                                            cullUniformScale,
                                            instanceData.displacementBound,
                                            cullCamera)) {
                                        WGTelemetryAdd(WG_COUNTER_CHILD_PREFILTER_FRUSTUM_CULLED, 1);
                                        continue;
                                    }

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
                                    if (dirtyPageCullingEnabled) {
                                        const float3 childCullCenterWorld = mul(float4(childCullCenterOS, 1.0f), objectModelMatrix).xyz;
                                        if (!CLodVirtualShadowBoundsTouchDirtyPages(
                                                childCullCenterWorld, childRadiusWorld + shadowDisplacementReach, rec.viewId)) {
                                            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
                                            continue;
                                        }
                                    }
#endif
                                }

                                TraverseNodeRecord childRecord = (TraverseNodeRecord)0;
                                childRecord.drawRecordIndex = rec.drawRecordIndex;
                                childRecord.viewId = rec.viewId;
                                childRecord.nodeIdPacked = PackTraverseNodeId(
                                    childNodeId,
                                    sourceTag,
                                    1u,
                                    isSkinned ? 0u : 1u);
                                childRecord.assemblyTransformIndex = rec.assemblyTransformIndex;
#if CLOD_WG_SPLIT_LEAF_NODE
                                if (child.range.kind != CLOD_NODE_INTERNAL && child.range.kind != CLOD_NODE_PORTAL) {
                                    leafRecords[emitLeafCount] = childRecord;
                                    emitLeafCount++;
                                }
                                else
#endif
                                {
                                    childRecords[emitTraverseCount] = childRecord;
                                    emitTraverseCount++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Allocate output records- all calls must be uniform across threads.
    ThreadNodeOutputRecords<TraverseNodeRecord>  outNodes = TraverseNodes.GetThreadNodeOutputRecords(emitTraverseCount);
#if CLOD_WG_SPLIT_LEAF_NODE
    ThreadNodeOutputRecords<TraverseNodeRecord> outLeafNodes = LeafNodes.GetThreadNodeOutputRecords(emitLeafCount);
#else
    ThreadNodeOutputRecords<CLodClusterRunRecord> out64 = ClusterCull64.GetThreadNodeOutputRecords(n64);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out32 = ClusterCull32.GetThreadNodeOutputRecords(n32);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out16 = ClusterCull16.GetThreadNodeOutputRecords(n16);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out8  = ClusterCull8.GetThreadNodeOutputRecords(n8);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out4  = ClusterCull4.GetThreadNodeOutputRecords(n4);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out2  = ClusterCull2.GetThreadNodeOutputRecords(n2);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out1  = ClusterCull1.GetThreadNodeOutputRecords(n1);
#endif

    if (emitTraverseCount > 0) {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_ACTIVE_CHILD_THREADS, emitTraverseCount);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_RECORDS_EMITTED, emitTraverseCount);
        [unroll]
        for (uint childIndex = 0; childIndex < BVH_MAX_CHILDREN; ++childIndex) {
            if (childIndex >= emitTraverseCount) {
                break;
            }

            outNodes[childIndex] = childRecords[childIndex];
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS, 1);
        }
    }

#if CLOD_WG_SPLIT_LEAF_NODE
    if (emitLeafCount > 0) {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_ACTIVE_CHILD_THREADS, emitLeafCount);
        [unroll]
        for (uint leafIndex = 0; leafIndex < BVH_MAX_CHILDREN; ++leafIndex) {
            if (leafIndex >= emitLeafCount) {
                break;
            }

            outLeafNodes[leafIndex] = leafRecords[leafIndex];
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS, 1);
        }
    }
#else
    if (emitBucket) {
        uint offset = UnpackClusterFirstIndex(bucketRecord.clusterIndexAndCount);

        for (uint i = 0; i < n64; i++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 64);
            out64[i] = r;
            offset += 64;
        }
        for (uint i32 = 0; i32 < n32; i32++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 32);
            out32[i32] = r;
            offset += 32;
        }
        for (uint i16 = 0; i16 < n16; i16++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 16);
            out16[i16] = r;
            offset += 16;
        }
        for (uint i8 = 0; i8 < n8; i8++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 8);
            out8[i8] = r;
            offset += 8;
        }
        for (uint i4 = 0; i4 < n4; i4++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 4);
            out4[i4] = r;
            offset += 4;
        }
        for (uint i2 = 0; i2 < n2; i2++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 2);
            out2[i2] = r;
            offset += 2;
        }
        for (uint i1 = 0; i1 < n1; i1++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 1);
            out1[i1] = r;
            offset += 1;
        }
    }
#endif

    outNodes.OutputComplete();
#if CLOD_WG_SPLIT_LEAF_NODE
    outLeafNodes.OutputComplete();
#else
    out64.OutputComplete();
    out32.OutputComplete();
    out16.OutputComplete();
    out8.OutputComplete();
    out4.OutputComplete();
    out2.OutputComplete();
    out1.OutputComplete();
#endif
}

#if CLOD_WG_SPLIT_LEAF_NODE
[Shader("node")]
[NodeID("LeafNodes")]
[NodeLaunch("coalescing")]
[NumThreads(TRAVERSE_THREADS_PER_GROUP, 1, 1)]
void WG_LeafNodes(
    [MaxRecords(TRAVERSE_RECORDS_PER_GROUP)] GroupNodeInputRecords<TraverseNodeRecord> inRecs,
    uint GI : SV_GroupIndex,
    [MaxRecords(TRAVERSE_RECORDS_PER_GROUP * MAX_RECORDS_PER_SEGMENT)] NodeOutput<CLodClusterRunRecord> ClusterCull1,
    [MaxRecordsSharedWith(ClusterCull1)] NodeOutput<CLodClusterRunRecord> ClusterCull2,
    [MaxRecordsSharedWith(ClusterCull1)] NodeOutput<CLodClusterRunRecord> ClusterCull4,
    [MaxRecordsSharedWith(ClusterCull1)] NodeOutput<CLodClusterRunRecord> ClusterCull8,
    [MaxRecordsSharedWith(ClusterCull1)] NodeOutput<CLodClusterRunRecord> ClusterCull16,
    [MaxRecordsSharedWith(ClusterCull1)] NodeOutput<CLodClusterRunRecord> ClusterCull32,
    [MaxRecordsSharedWith(ClusterCull1)] NodeOutput<CLodClusterRunRecord> ClusterCull64)
{
    const uint slot = GI;
    const uint inputCount = inRecs.Count();
    const bool slotActive = slot < inputCount;

    CLodClusterRunRecord bucketRecord = (CLodClusterRunRecord)0;
    uint n64 = 0, n32 = 0, n16 = 0, n8 = 0, n4 = 0, n2 = 0, n1 = 0;
    bool emitBucket = false;

    if (slotActive) {
        const TraverseNodeRecord rec = inRecs[slot];
        const bool parentAllowsRefine = (UnpackAllowRefine(rec.nodeIdPacked) != 0u);
        if (UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY) {
            WGTelemetryAdd(WG_COUNTER_PHASE2_REPLAY_TRAVERSE_RECORDS_CONSUMED, 1);
        }
        const bool replaySource = (UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY);

        const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(rec.drawRecordIndex);
        const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
        const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
        const bool forceLodDecision = CLodForcedLevelEnabled(clodMeshMetadata);
        const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
        const ClodInstanceTransform instanceTransform =
            ClodLoadAssemblyInstanceTransform(drawRecord, rec.assemblyTransformIndex);
        // Mesh upload creates one node-skinning sidecar entry per CLOD node for
        // skinned meshes and none for rigid meshes. Keep the original source for
        // telemetry so live PSO replacement retains the same resource interface.
#if CLOD_WG_RIGID_ONLY
        bool isSkinned = false;
#else
        bool isSkinned = (clodMeshMetadata.vertexFlags & VERTEX_SKINNED) != 0u;
#endif
        const row_major matrix objectModelMatrix = instanceTransform.model;
        StructuredBuffer<ClodCamera> cameras =
            ClodHostCameras();
        const uint cullViewId = rec.viewId;
        const uint lodViewId = CLodResolveLodViewId(cullViewId);
        const ClodCamera cullCamera = cameras[cullViewId];
        const ClodCullingCamera lodCam = ClodLoadCullingCamera(lodViewId);
        const bool lodCameraIsOrtho = lodCam.isOrtho != 0u;

		const uint nodeLocalId = UnpackNodeId(rec.nodeIdPacked);
		const ClusterLODNode node = CLodLoadNode(nodeLocalId);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_LEAF_NODE_RECORDS, 1);

        const float objectUniformScale = MaxAxisScale_RowVector(objectModelMatrix);
        const float cullUniformScale = objectUniformScale;
        const float lodUniformScale = objectUniformScale;
        ClodBoundingSphere nodeCullBounds = { node.metric.cullCenterAndRadius };
        const uint nodeCullClassification = isSkinned
            ? CLodResolveAnimatedNodeCullSphere(
                nodeLocalId, node.metric.cullCenterAndRadius, clodMeshMetadata,
                rec.drawRecordIndex, instanceData.skinningInstanceSlot,
                rec.assemblyTransformIndex, nodeCullBounds)
            : CLOD_NODE_CULL_STATIC_BIND_POSE;
        CLodTelemetryNodeCullClassification(nodeCullClassification);
        const float3 nodeCullCenterObjectSpace = nodeCullBounds.sphere.xyz;
        const float nodeCullRadiusObjectSpace = nodeCullBounds.sphere.w;
        const float3 nodeCenterViewSpace = ToViewSpace(nodeCullCenterObjectSpace, objectModelMatrix, cullCamera.view);
        const float nodeRadiusWorld = nodeCullRadiusObjectSpace * cullUniformScale;
        const bool nodeCulled =
            CLodWorkGraphFrustumCullingEnabled() &&
            !replaySource &&
            UnpackBoundsTested(rec.nodeIdPacked) == 0u &&
            CLodNodeBoundsOutsideFrustum(
                nodeCullClassification,
                node.metric.cullCenterAndRadius,
                nodeCullBounds,
                objectModelMatrix,
                cullUniformScale,
                instanceData.displacementBound,
                cullCamera);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        const bool objectInvalidatedThisFrame = CLodVirtualShadowInstanceInvalidatedThisFrame(rec.drawRecordIndex);
        const bool dirtyPageCullingEnabled =
            !isSkinned && CLodWorkGraphShadowDirtyPageCullingEnabled() && !objectInvalidatedThisFrame;
        const float shadowDisplacementReach = dirtyPageCullingEnabled
            ? CLodVirtualShadowDisplacementReach(instanceData, rec.viewId, cullUniformScale)
            : 0.0f;
#else
        const bool dirtyPageCullingEnabled = false;
#endif

        if (nodeCulled) {
            if (nodeCullClassification == CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS)
                WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_EXPLICIT_FRUSTUM_REJECTED, 1u);
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_CULLED_NODE_RECORDS, 1);
        }
        else {
            bool nodeTouchesDirtyPages = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            if (dirtyPageCullingEnabled)
            {
                const float3 nodeCullCenterWorld = mul(float4(nodeCullCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
                nodeTouchesDirtyPages = CLodVirtualShadowBoundsTouchDirtyPages(
                    nodeCullCenterWorld, nodeRadiusWorld + shadowDisplacementReach, rec.viewId);
            }
#endif

            CLodHandleRenderableLeaf(
                rec,
                parentAllowsRefine,
                clodMeshMetadata,
                node,
                objectModelMatrix,
                lodUniformScale,
                lodCam,
                lodCameraIsOrtho,
                cullCamera,
                forceLodDecision,
                instanceData,
                nodeTouchesDirtyPages,
                dirtyPageCullingEnabled,
                bucketRecord,
                n64,
                n32,
                n16,
                n8,
                n4,
                n2,
                n1,
                emitBucket);
        }
    }

    ThreadNodeOutputRecords<CLodClusterRunRecord> out64 = ClusterCull64.GetThreadNodeOutputRecords(n64);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out32 = ClusterCull32.GetThreadNodeOutputRecords(n32);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out16 = ClusterCull16.GetThreadNodeOutputRecords(n16);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out8  = ClusterCull8.GetThreadNodeOutputRecords(n8);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out4  = ClusterCull4.GetThreadNodeOutputRecords(n4);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out2  = ClusterCull2.GetThreadNodeOutputRecords(n2);
    ThreadNodeOutputRecords<CLodClusterRunRecord> out1  = ClusterCull1.GetThreadNodeOutputRecords(n1);

    if (emitBucket) {
        uint offset = UnpackClusterFirstIndex(bucketRecord.clusterIndexAndCount);

        for (uint i = 0; i < n64; i++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 64);
            out64[i] = r;
            offset += 64;
        }
        for (uint i32 = 0; i32 < n32; i32++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 32);
            out32[i32] = r;
            offset += 32;
        }
        for (uint i16 = 0; i16 < n16; i16++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 16);
            out16[i16] = r;
            offset += 16;
        }
        for (uint i8 = 0; i8 < n8; i8++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 8);
            out8[i8] = r;
            offset += 8;
        }
        for (uint i4 = 0; i4 < n4; i4++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 4);
            out4[i4] = r;
            offset += 4;
        }
        for (uint i2 = 0; i2 < n2; i2++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 2);
            out2[i2] = r;
            offset += 2;
        }
        for (uint i1 = 0; i1 < n1; i1++) {
            CLodClusterRunRecord r = bucketRecord;
            r.clusterIndexAndCount = PackClusterIndexAndCount(offset, 1);
            out1[i1] = r;
            offset += 1;
        }
    }

    out64.OutputComplete();
    out32.OutputComplete();
    out16.OutputComplete();
    out8.OutputComplete();
    out4.OutputComplete();
    out2.OutputComplete();
    out1.OutputComplete();
}
#endif
#endif

#if CLOD_WG_ENABLE_SW_NODE_OUTPUT
// SWRaster and ReyesSeed share the limit, and each rounds its clusters up to whole batches: together one record more than the
// group's clusters fill.
#define CLOD_CLUSTER_CULL_SW_PARAM(MAX_RECORDS) \
    [NodeID("SWRaster")] [MaxRecords((MAX_RECORDS) + 1)] NodeOutput<SWRasterBatchRecord> swRasterOutput,

#define CLOD_CLUSTER_CULL_SW_EPILOGUE() \
    GroupMemoryBarrierWithGroupSync(); \
    const uint numBatches = CLodWorkGraphUseComputeSWRaster() ? 0u : ((swPending + SW_BATCH_MAX_CLUSTERS - 1) / SW_BATCH_MAX_CLUSTERS); \
    GroupNodeOutputRecords<SWRasterBatchRecord> swBatchOut = \
        swRasterOutput.GetGroupNodeOutputRecords(numBatches); \
    for (uint batch = GI; batch < numBatches; batch += CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP) { \
        const uint batchStart = batch * SW_BATCH_MAX_CLUSTERS; \
        const uint batchSize = min(SW_BATCH_MAX_CLUSTERS, swPending - batchStart); \
        swBatchOut[batch].dispatchGrid = uint3(SW_RASTER_GROUPS_PER_CLUSTER * batchSize, 1, 1); \
        swBatchOut[batch].numClusters = batchSize; \
        for (uint i = 0; i < batchSize; i++) \
            swBatchOut[batch].clusterIndices[i] = gs_swBatchIndices[batchStart + i]; \
    } \
    swBatchOut.OutputComplete()
#else
#define CLOD_CLUSTER_CULL_SW_PARAM(MAX_RECORDS)
#define CLOD_CLUSTER_CULL_SW_EPILOGUE()
#endif

#if CLOD_WG_ENABLE_REYES_VISIBILITY
#define CLOD_CLUSTER_CULL_REYES_PARAM(MAX_RECORDS) \
    [NodeID("ReyesSeed")] [MaxRecordsSharedWith(swRasterOutput)] NodeOutput<ReyesSeedBatchRecord> reyesSeedOutput,

#define CLOD_CLUSTER_CULL_REYES_EPILOGUE() \
    GroupMemoryBarrierWithGroupSync(); \
    const uint reyesNumBatches = (reyesPending + REYES_SEED_BATCH_MAX_CLUSTERS - 1) / REYES_SEED_BATCH_MAX_CLUSTERS; \
    GroupNodeOutputRecords<ReyesSeedBatchRecord> reyesBatchOut = \
        reyesSeedOutput.GetGroupNodeOutputRecords(reyesNumBatches); \
    if (GI == 0) { \
        for (uint reyesBatch = 0; reyesBatch < reyesNumBatches; reyesBatch++) { \
            const uint reyesBatchStart = reyesBatch * REYES_SEED_BATCH_MAX_CLUSTERS; \
            const uint reyesBatchSize = min(REYES_SEED_BATCH_MAX_CLUSTERS, reyesPending - reyesBatchStart); \
            reyesBatchOut[reyesBatch].dispatchGrid = uint3(reyesBatchSize, 1, 1); \
            reyesBatchOut[reyesBatch].numClusters = reyesBatchSize; \
            for (uint ri = 0; ri < reyesBatchSize; ri++) \
                reyesBatchOut[reyesBatch].clusterIndices[ri] = gs_reyesSeedBatchIndices[reyesBatchStart + ri]; \
        } \
    } \
    reyesBatchOut.OutputComplete()
#else
#define CLOD_CLUSTER_CULL_REYES_PARAM(MAX_RECORDS)
#define CLOD_CLUSTER_CULL_REYES_EPILOGUE()
#endif

// ClusterCull variant entry points - one per bucket size.
// Each variant processes a fixed number of meshlets per lane, eliminating wave divergence.

#ifndef CLOD_COMPUTE_INCLUDE_ONLY
[Shader("node")]
[NodeID("ClusterCull1")]
[NodeLaunch("coalescing")]
[NodeIsProgramEntry]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull1(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 1 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 1 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 1, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

[Shader("node")]
[NodeID("ClusterCull2")]
[NodeLaunch("coalescing")]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull2(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 2 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 2 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 2, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

[Shader("node")]
[NodeID("ClusterCull4")]
[NodeLaunch("coalescing")]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull4(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 4 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 4 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 4, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

[Shader("node")]
[NodeID("ClusterCull8")]
[NodeLaunch("coalescing")]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull8(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 8 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 8 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 8, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

[Shader("node")]
[NodeID("ClusterCull16")]
[NodeLaunch("coalescing")]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull16(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 16 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 16 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 16, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

[Shader("node")]
[NodeID("ClusterCull32")]
[NodeLaunch("coalescing")]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull32(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 32 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 32 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 32, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

[Shader("node")]
[NodeID("ClusterCull64")]
[NodeLaunch("coalescing")]
[NumThreads(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP, 1, 1)]
void WG_ClusterCull64(
    [MaxRecords(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP)] GroupNodeInputRecords<CLodClusterRunRecord> inRecs,
    CLOD_CLUSTER_CULL_SW_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 64 / SW_BATCH_MAX_CLUSTERS)
    CLOD_CLUSTER_CULL_REYES_PARAM(CLUSTER_CULL_BUCKETS_THREADS_PER_GROUP * 64 / REYES_SEED_BATCH_MAX_CLUSTERS)
    uint GI : SV_GroupIndex)
{
    const uint inputCount = inRecs.Count();
    const bool hasBucket = GI < inputCount;
    CLodClusterRunRecord b = (CLodClusterRunRecord)0;
    if (hasBucket) b = inRecs[GI];
    uint swPending = 0;
    uint reyesPending = 0;
    ClusterCullBody(b, hasBucket, true, GI, inputCount, 64, swPending, reyesPending);
    CLOD_CLUSTER_CULL_SW_EPILOGUE();
    CLOD_CLUSTER_CULL_REYES_EPILOGUE();
}

#if CLOD_WG_ENABLE_REYES_VISIBILITY
#define CLOD_REYES_PATCH_RASTER_HELPERS_ONLY 1
#include "CLodShaders/reyesPatchRaster.hlsl"
#undef CLOD_REYES_PATCH_RASTER_HELPERS_ONLY

static const uint REYES_WG_SEED_THREADS = 64u;
static const uint REYES_WG_SPLIT_THREADS = 64u;
static const uint REYES_WG_DICE_THREADS = 8u;
static const uint REYES_WG_RASTER_THREADS = 16u;
static const uint REYES_WG_MAX_SOURCE_TRIANGLES_PER_CLUSTER = 128u;
static const uint REYES_WG_MAX_RASTER_WORK_ITEMS_PER_PATCH =
    (CLodReyesMaxVisibilityMicroTrianglesPerPatch + CLodReyesRasterBatchMicroTriangleCount - 1u) / CLodReyesRasterBatchMicroTriangleCount;

float3 WGReyesInterpolateTriangle(float3 p0, float3 p1, float3 p2, float3 barycentrics)
{
    precise float3 result = p0 * barycentrics.x + p1 * barycentrics.y + p2 * barycentrics.z;
    return result;
}

uint3 WGReyesComputeSplitFactors(float3 edgeFactors)
{
    return clamp(
        uint3(ceil(edgeFactors / float(REYES_TESS_TABLE_MAX_SEGMENTS))),
        uint3(1u, 1u, 1u),
        uint3(REYES_TESS_TABLE_MAX_SEGMENTS, REYES_TESS_TABLE_MAX_SEGMENTS, REYES_TESS_TABLE_MAX_SEGMENTS));
}

CLodReyesDiceQueueEntry WGReyesMakeDiceEntry(CLodReyesSplitQueueEntry splitEntry, uint nextSplitLevel, uint quantizedTessFactor, uint tessTableConfigIndex)
{
    CLodReyesDiceQueueEntry diceEntry;
    diceEntry.visibleClusterIndex = splitEntry.visibleClusterIndex;
    diceEntry.instanceID = splitEntry.instanceID;
    diceEntry.localMeshletIndex = splitEntry.localMeshletIndex;
    diceEntry.materialIndex = splitEntry.materialIndex;
    diceEntry.viewID = splitEntry.viewID;
    diceEntry.splitLevel = nextSplitLevel;
    diceEntry.quantizedTessFactor = quantizedTessFactor;
    diceEntry.flags = splitEntry.flags;
    diceEntry.sourcePrimitiveAndSplitConfig = (splitEntry.sourcePrimitiveAndSplitConfig & 0xFFFFu) | ((tessTableConfigIndex & 0xFFFFu) << 16u);
    diceEntry.domainVertex0UV = splitEntry.domainVertex0UV;
    diceEntry.domainVertex1UV = splitEntry.domainVertex1UV;
    diceEntry.domainVertex2UV = splitEntry.domainVertex2UV;
    diceEntry.tessTableConfigIndex = tessTableConfigIndex;
    diceEntry.reserved = 0u;
    return diceEntry;
}

bool WGReyesPatchHZBOccluded(
    float3 objectPosition0,
    float3 objectPosition1,
    float3 objectPosition2,
    float displacementMagnitude,
    ClodInstanceTransform objectData,
    ClodCamera camera,
    uint viewID,
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer,
    bool diceStage)
{
    if (!CLodWorkGraphOcclusionEnabled() || camera.isOrtho) {
        return false;
    }

    StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
        ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
    const uint depthMapDescriptorIndex = viewDepthSRVIndices[viewID].linearDepthSRVIndex;
    if (depthMapDescriptorIndex == 0u) {
        return false;
    }

    const float3 objectCenter = (objectPosition0 + objectPosition1 + objectPosition2) * (1.0f / 3.0f);
    float objectRadius = max(
        length(objectPosition0 - objectCenter),
        max(length(objectPosition1 - objectCenter), length(objectPosition2 - objectCenter)));
    objectRadius += abs(displacementMagnitude);
    if (!all(isfinite(objectCenter)) || !isfinite(objectRadius) || objectRadius <= 0.0f) {
        return false;
    }

    const bool phase2 = CLodWorkGraphIsPhase2();
    const row_major matrix modelMatrix = phase2 ? objectData.model : objectData.prevModel;
    const row_major matrix viewMatrix = phase2 ? camera.view : camera.prevView;
    const row_major matrix projectionMatrix = phase2 ? camera.projection : camera.prevUnjitteredProjection;
    const float scaledRadius = objectRadius * MaxAxisScale_RowVector(modelMatrix);
    const float3 viewSpaceCenter = mul(mul(float4(objectCenter, 1.0f), modelMatrix), viewMatrix).xyz;
    const float boundingSphereDepth = -viewSpaceCenter.z;
    if (!all(isfinite(viewSpaceCenter)) || !isfinite(scaledRadius) || boundingSphereDepth <= scaledRadius) {
        return false;
    }

    bool occluded = false;
    if (diceStage) {
        InterlockedAdd(telemetryBuffer[0].diceOcclusionTestCount, 1u);
    } else {
        InterlockedAdd(telemetryBuffer[0].splitOcclusionTestCount, 1u);
    }
    OcclusionCullingPerspectiveTexture2D(
        occluded,
        camera,
        viewSpaceCenter,
        boundingSphereDepth,
        scaledRadius,
        depthMapDescriptorIndex,
        projectionMatrix);
    return occluded;
}

// The visible cluster's side band: its assembly transform and palette index.
uint2 WGReyesLoadSideBand(uint visibleClusterIndex)
{
    globallycoherent RWStructuredBuffer<uint2> visibleClusterTransformIndices =
        ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
    return visibleClusterTransformIndices[visibleClusterIndex];
}

uint WGReyesLoadAssemblyTransformIndex(uint visibleClusterIndex)
{
    return WGReyesLoadSideBand(visibleClusterIndex).x;
}

// The source triangle as WG_ReyesRaster draws it.
CLodReyesSourceTriangle WGReyesLoadSourceTriangle(
    uint instanceID,
    uint3 sourceTriangle,
    CLodPageHeader hdr,
    CLodMeshletDescriptor meshletDesc,
    uint pageSlabByteOffset,
    uint pageSlabDescriptorIndex,
    uint assemblyTransformIndex)
{
    const CLodMeshMetadata clodMetadata = CLodLoadDrawMeshMetadataForDraw(instanceID);
    return CLodReyesLoadSourceTriangle(
        sourceTriangle, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex,
        clodMetadata.vertexFlags,
        CLodReyesSkinningSlot(instanceID, clodMetadata.vertexFlags, ClodLoadMeshTemplateForDraw(instanceID).skinningInstanceSlot),
        clodMetadata, assemblyTransformIndex);
}

bool WGReyesDiceHZBOccluded(
    CLodReyesDiceQueueEntry diceEntry,
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer)
{
    globallycoherent RWByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];
    const uint4 packedCluster = CLodLoadVisibleClusterPackedGloballyCoherent(visibleClusters, diceEntry.visibleClusterIndex);
    const uint pageSlabDescriptorIndex = CLodVisibleClusterPageSlabDescriptorIndex(packedCluster);
    const uint pageSlabByteOffset = CLodVisibleClusterPageSlabByteOffset(packedCluster);
    const CLodPageHeader hdr = LoadPageHeader(pageSlabDescriptorIndex, pageSlabByteOffset);
    const CLodMeshletDescriptor meshletDesc = LoadMeshletDescriptor(pageSlabDescriptorIndex, pageSlabByteOffset, hdr.descriptorOffset, diceEntry.localMeshletIndex);
    const uint sourceTriangleIndex = diceEntry.sourcePrimitiveAndSplitConfig & 0xFFFFu;
    if (sourceTriangleIndex >= CLodDescTriangleCount(meshletDesc)) {
        return false;
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pageSlabDescriptorIndex)];
    const uint3 sourceTriangle = DecodeTriangle(slab, pageSlabByteOffset + hdr.triangleStreamOffset, meshletDesc.triangleByteOffset, sourceTriangleIndex);
    const uint assemblyTransformIndex = WGReyesLoadAssemblyTransformIndex(diceEntry.visibleClusterIndex);
    const CLodReyesSourceTriangle source = WGReyesLoadSourceTriangle(
        diceEntry.instanceID, sourceTriangle, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex, assemblyTransformIndex);
    const float3 sourcePosition0OS = source.position0;
    const float3 sourcePosition1OS = source.position1;
    const float3 sourcePosition2OS = source.position2;
    const float3 bary0 = ReyesPatchDomainUVToBarycentrics(diceEntry.domainVertex0UV);
    const float3 bary1 = ReyesPatchDomainUVToBarycentrics(diceEntry.domainVertex1UV);
    const float3 bary2 = ReyesPatchDomainUVToBarycentrics(diceEntry.domainVertex2UV);
    if (!ReyesPatchDomainHasValidSimplex(bary0, bary1, bary2)) {
        return false;
    }

    const float3 patchPosition0OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary0);
    const float3 patchPosition1OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary1);
    const float3 patchPosition2OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary2);
    const float displacementMagnitude = ClodHostDisplacementMagnitude(ClodHostLoadDisplacementMaterial(diceEntry.materialIndex));
    const ClodInstanceTransform objectData = ClodLoadAssemblyInstanceTransformForDraw(diceEntry.instanceID, assemblyTransformIndex);
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera camera = cameras[diceEntry.viewID];
    return WGReyesPatchHZBOccluded(
        patchPosition0OS,
        patchPosition1OS,
        patchPosition2OS,
        displacementMagnitude,
        objectData,
        camera,
        diceEntry.viewID,
        telemetryBuffer,
        true);
}

[Shader("node")]
[NodeID("ReyesSeed")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(REYES_SEED_BATCH_MAX_CLUSTERS, 1, 1)]
[NumThreads(REYES_WG_SEED_THREADS, 1, 1)]
void WG_ReyesSeed(
    DispatchNodeInputRecord<ReyesSeedBatchRecord> inputRecord,
    [NodeID("ReyesSplit1")] [MaxRecords(CLodReyesMaxVisibilityMicroTrianglesPerPatch)] NodeOutput<CLodReyesSplitQueueEntry> splitOutput,
    uint GI : SV_GroupIndex,
    uint3 groupId : SV_GroupID)
{
    ReyesSeedBatchRecord batch = inputRecord.Get();
    const uint clusterSlot = groupId.x;
    uint triangleCount = 0u;
    uint visibleClusterIndex = 0u;
    uint instanceID = 0u;
    uint localMeshletIndex = 0u;
    uint materialIndex = 0u;
    uint viewID = 0u;
    uint flags = CLOD_REYES_ROUTE_VISIBILITY << CLOD_REYES_FLAG_ROUTE_SHIFT;

    if (clusterSlot < batch.numClusters) {
        visibleClusterIndex = batch.clusterIndices[clusterSlot];
        globallycoherent RWByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];
        const uint4 packedCluster = CLodLoadVisibleClusterPackedGloballyCoherent(visibleClusters, visibleClusterIndex);
        instanceID = CLodVisibleClusterInstanceID(packedCluster);
        localMeshletIndex = CLodVisibleClusterLocalMeshletIndex(packedCluster);
        viewID = CLodVisibleClusterViewID(packedCluster);
        const uint pageSlabDescriptorIndex = CLodVisibleClusterPageSlabDescriptorIndex(packedCluster);
        const uint pageSlabByteOffset = CLodVisibleClusterPageSlabByteOffset(packedCluster);
        const CLodPageHeader hdr = LoadPageHeader(pageSlabDescriptorIndex, pageSlabByteOffset);
        const CLodMeshletDescriptor meshletDesc = LoadMeshletDescriptor(pageSlabDescriptorIndex, pageSlabByteOffset, hdr.descriptorOffset, localMeshletIndex);
        triangleCount = min(CLodDescTriangleCount(meshletDesc), REYES_WG_MAX_SOURCE_TRIANGLES_PER_CLUSTER);

        const ClodMeshTemplate meshInstance = ClodLoadMeshTemplateForDraw(instanceID);
        // The cluster's own material, which travels with its patches to split, dice and raster.
        materialIndex = CLodClusterRasterMaterial(
            meshInstance, CLodTemplateHasPalette(meshInstance) ? WGReyesLoadSideBand(visibleClusterIndex).y : 0u);
        if ((CLodLoadDrawMeshMetadataForDraw(instanceID).vertexFlags & VERTEX_SKINNED) != 0u) {
            flags |= CLOD_REYES_FLAG_SKINNED;
        }
        flags |= CLOD_REYES_FLAG_DISPLACEMENT_ENABLED;
    }

    GroupNodeOutputRecords<CLodReyesSplitQueueEntry> splitOut = splitOutput.GetGroupNodeOutputRecords(triangleCount);
    for (uint triangleIndex = GI; triangleIndex < triangleCount; triangleIndex += REYES_WG_SEED_THREADS) {
        CLodReyesSplitQueueEntry splitEntry;
        splitEntry.visibleClusterIndex = visibleClusterIndex;
        splitEntry.instanceID = instanceID;
        splitEntry.localMeshletIndex = localMeshletIndex;
        splitEntry.materialIndex = materialIndex;
        splitEntry.viewID = viewID;
        splitEntry.splitLevel = 0u;
        splitEntry.quantizedTessFactor = 0u;
        splitEntry.flags = flags;
        splitEntry.sourcePrimitiveAndSplitConfig = triangleIndex & 0xFFFFu;
        splitEntry.domainVertex0UV = float2(0.0f, 0.0f);
        splitEntry.domainVertex1UV = float2(1.0f, 0.0f);
        splitEntry.domainVertex2UV = float2(0.0f, 1.0f);
        splitOut[triangleIndex] = splitEntry;
    }
    splitOut.OutputComplete();
}

void WGReyesSplitCommon(
    CLodReyesSplitQueueEntry splitEntry,
    uint stageIndex,
    bool forceDice,
    NodeOutput<CLodReyesSplitQueueEntry> nextSplitOutput,
    NodeOutput<CLodReyesDiceQueueEntry> diceOutput,
    uint GI)
{
    StructuredBuffer<CLodReyesTessTableConfigEntry> tessTableConfigs = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> tessTableVertices = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> tessTableTriangles = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer = ResourceDescriptorHeap[CLOD_WG_REYES_TELEMETRY_DESCRIPTOR_INDEX];
    globallycoherent RWByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];
    const uint4 packedCluster = CLodLoadVisibleClusterPackedGloballyCoherent(visibleClusters, splitEntry.visibleClusterIndex);
    const uint pageSlabDescriptorIndex = CLodVisibleClusterPageSlabDescriptorIndex(packedCluster);
    const uint pageSlabByteOffset = CLodVisibleClusterPageSlabByteOffset(packedCluster);
    const CLodPageHeader hdr = LoadPageHeader(pageSlabDescriptorIndex, pageSlabByteOffset);
    const CLodMeshletDescriptor meshletDesc = LoadMeshletDescriptor(pageSlabDescriptorIndex, pageSlabByteOffset, hdr.descriptorOffset, splitEntry.localMeshletIndex);
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pageSlabDescriptorIndex)];
    const uint sourceTriangleIndex = splitEntry.sourcePrimitiveAndSplitConfig & 0xFFFFu;
    bool valid = sourceTriangleIndex < CLodDescTriangleCount(meshletDesc);

    uint childCount = 0u;
    bool routeToDice = true;
    bool deferredSplitReplay = false;
    CLodReyesDiceQueueEntry diceEntry = (CLodReyesDiceQueueEntry)0;
    float2 childDomain0UV[CLodReyesMaxVisibilityMicroTrianglesPerPatch];
    float2 childDomain1UV[CLodReyesMaxVisibilityMicroTrianglesPerPatch];
    float2 childDomain2UV[CLodReyesMaxVisibilityMicroTrianglesPerPatch];

    if (valid) {
        const uint3 sourceTriangle = DecodeTriangle(slab, pageSlabByteOffset + hdr.triangleStreamOffset, meshletDesc.triangleByteOffset, sourceTriangleIndex);
        const uint assemblyTransformIndex = WGReyesLoadAssemblyTransformIndex(splitEntry.visibleClusterIndex);
        const CLodReyesSourceTriangle source = WGReyesLoadSourceTriangle(
            splitEntry.instanceID, sourceTriangle, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex, assemblyTransformIndex);
        const float3 sourcePosition0OS = source.position0;
        const float3 sourcePosition1OS = source.position1;
        const float3 sourcePosition2OS = source.position2;
        const float3 bary0 = ReyesPatchDomainUVToBarycentrics(splitEntry.domainVertex0UV);
        const float3 bary1 = ReyesPatchDomainUVToBarycentrics(splitEntry.domainVertex1UV);
        const float3 bary2 = ReyesPatchDomainUVToBarycentrics(splitEntry.domainVertex2UV);
        valid = ReyesPatchDomainHasValidSimplex(bary0, bary1, bary2);

        if (valid) {
            const float3 currentPosition0OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary0);
            const float3 currentPosition1OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary1);
            const float3 currentPosition2OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary2);
            const ClodInstanceTransform objectData = ClodLoadAssemblyInstanceTransformForDraw(splitEntry.instanceID, assemblyTransformIndex);
            const float3 currentPosition0WS = mul(float4(currentPosition0OS, 1.0f), objectData.model).xyz;
            const float3 currentPosition1WS = mul(float4(currentPosition1OS, 1.0f), objectData.model).xyz;
            const float3 currentPosition2WS = mul(float4(currentPosition2OS, 1.0f), objectData.model).xyz;
            const ClodCullingCamera cullingCamera = ClodLoadCullingCamera(splitEntry.viewID);
            StructuredBuffer<ClodCamera> sceneCameras = ClodHostCameras();
            const ClodCamera sceneCamera = sceneCameras[splitEntry.viewID];
            const float displacementMagnitude = ClodHostDisplacementMagnitude(ClodHostLoadDisplacementMaterial(splitEntry.materialIndex));
            if (!CLodWorkGraphIsPhase2() &&
                WGReyesPatchHZBOccluded(
                    currentPosition0OS,
                    currentPosition1OS,
                    currentPosition2OS,
                    displacementMagnitude,
                    objectData,
                    sceneCamera,
                    splitEntry.viewID,
                    telemetryBuffer,
                    false))
            {
                deferredSplitReplay = true;
                valid = false;
            }
            if (valid) {
                const float3 edgeFactors = ReyesComputeVisibilityEdgeTessFactors(currentPosition0WS, currentPosition1WS, currentPosition2WS, cullingCamera);
                const float maxEdgeFactor = max(edgeFactors.x, max(edgeFactors.y, edgeFactors.z));
                const uint nextSplitLevel = splitEntry.splitLevel + 1u;
                const uint nextQuantizedTessFactor = (uint)min(65535.0f, ceil(maxEdgeFactor * 256.0f));

                float2 diceDomain0UV = splitEntry.domainVertex0UV;
                float2 diceDomain1UV = splitEntry.domainVertex1UV;
                float2 diceDomain2UV = splitEntry.domainVertex2UV;
                uint diceTessConfigIndex = ReyesEncodeCanonicalTessTableConfig(edgeFactors, diceDomain0UV, diceDomain1UV, diceDomain2UV);
                CLodReyesSplitQueueEntry diceSplitEntry = splitEntry;
                diceSplitEntry.domainVertex0UV = diceDomain0UV;
                diceSplitEntry.domainVertex1UV = diceDomain1UV;
                diceSplitEntry.domainVertex2UV = diceDomain2UV;
                routeToDice = forceDice || maxEdgeFactor <= float(REYES_TESS_TABLE_MAX_SEGMENTS);
                diceEntry = WGReyesMakeDiceEntry(diceSplitEntry, nextSplitLevel, nextQuantizedTessFactor, diceTessConfigIndex);

                if (!routeToDice) {
                    const uint3 splitFactors = WGReyesComputeSplitFactors(edgeFactors);
                    float2 splitDomain0UV = splitEntry.domainVertex0UV;
                    float2 splitDomain1UV = splitEntry.domainVertex1UV;
                    float2 splitDomain2UV = splitEntry.domainVertex2UV;
                    const uint splitConfigIndex = ReyesEncodeCanonicalTessTableConfig(float3(splitFactors), splitDomain0UV, splitDomain1UV, splitDomain2UV);
                    const CLodReyesTessTableConfigEntry splitConfig = ReyesGetTessTableConfigEntry(tessTableConfigs, splitConfigIndex);
                    childCount = min(splitConfig.numTriangles, CLodReyesMaxVisibilityMicroTrianglesPerPatch);
                    const float3 parentDomain0 = ReyesPatchDomainUVToBarycentrics(splitDomain0UV);
                    const float3 parentDomain1 = ReyesPatchDomainUVToBarycentrics(splitDomain1UV);
                    const float3 parentDomain2 = ReyesPatchDomainUVToBarycentrics(splitDomain2UV);
                    for (uint childIndex = 0u; childIndex < childCount; ++childIndex) {
                        const uint3 triIndices = ReyesGetTessTableConfigTriangleVertexIndices(tessTableConfigs, tessTableTriangles, splitConfigIndex, childIndex);
                        const float3 microBary0 = ReyesGetTessTableConfigVertexBarycentrics(tessTableConfigs, tessTableVertices, splitConfigIndex, triIndices.x);
                        const float3 microBary1 = ReyesGetTessTableConfigVertexBarycentrics(tessTableConfigs, tessTableVertices, splitConfigIndex, triIndices.y);
                        const float3 microBary2 = ReyesGetTessTableConfigVertexBarycentrics(tessTableConfigs, tessTableVertices, splitConfigIndex, triIndices.z);
                        precise float3 childDomain0 = parentDomain0 * microBary0.x + parentDomain1 * microBary0.y + parentDomain2 * microBary0.z;
                        precise float3 childDomain1 = parentDomain0 * microBary1.x + parentDomain1 * microBary1.y + parentDomain2 * microBary1.z;
                        precise float3 childDomain2 = parentDomain0 * microBary2.x + parentDomain1 * microBary2.y + parentDomain2 * microBary2.z;
                        childDomain0UV[childIndex] = ReyesPatchBarycentricsToUV(childDomain0);
                        childDomain1UV[childIndex] = ReyesPatchBarycentricsToUV(childDomain1);
                        childDomain2UV[childIndex] = ReyesPatchBarycentricsToUV(childDomain2);
                    }
                    InterlockedAdd(telemetryBuffer[0].splitChildOutputCounts[min(stageIndex, 4u)], childCount);
                }
            }
        }
    }

    const uint diceCount = (valid && routeToDice) ? 1u : 0u;
    const uint splitCount = (valid && !routeToDice) ? childCount : 0u;
    GroupNodeOutputRecords<CLodReyesDiceQueueEntry> diceOut = diceOutput.GetGroupNodeOutputRecords(diceCount);
    GroupNodeOutputRecords<CLodReyesSplitQueueEntry> splitOut = nextSplitOutput.GetGroupNodeOutputRecords(splitCount);
    if (GI == 0u) {
        if (deferredSplitReplay) {
            ReplayTryAppendReyesSplit(splitEntry);
        }
        if (diceCount != 0u) {
            diceOut[0] = diceEntry;
            InterlockedAdd(telemetryBuffer[0].splitDiceOutputCounts[min(stageIndex, 3u)], 1u);
            InterlockedAdd(telemetryBuffer[0].finalDiceQueueEntryCount, 1u);
        }
        for (uint childIndex = 0u; childIndex < splitCount; ++childIndex) {
            CLodReyesSplitQueueEntry childEntry = splitEntry;
            childEntry.splitLevel = splitEntry.splitLevel + 1u;
            childEntry.domainVertex0UV = childDomain0UV[childIndex];
            childEntry.domainVertex1UV = childDomain1UV[childIndex];
            childEntry.domainVertex2UV = childDomain2UV[childIndex];
            splitOut[childIndex] = childEntry;
        }
    }
    diceOut.OutputComplete();
    splitOut.OutputComplete();
}

#define DECLARE_REYES_SPLIT_NODE(FUNC, NODE_ID, NEXT_ID, STAGE, FORCE_DICE) \
[Shader("node")] \
[NodeID(NODE_ID)] \
[NodeLaunch("broadcasting")] \
[NodeDispatchGrid(1, 1, 1)] \
[NumThreads(REYES_WG_SPLIT_THREADS, 1, 1)] \
void FUNC( \
    DispatchNodeInputRecord<CLodReyesSplitQueueEntry> inputRecord, \
    [NodeID(NEXT_ID)] [MaxRecords(CLodReyesMaxVisibilityMicroTrianglesPerPatch)] NodeOutput<CLodReyesSplitQueueEntry> nextSplitOutput, \
    [NodeID("ReyesDice")] [MaxRecordsSharedWith(nextSplitOutput)] NodeOutput<CLodReyesDiceQueueEntry> diceOutput, \
    uint GI : SV_GroupIndex) \
{ \
    WGReyesSplitCommon(inputRecord.Get(), STAGE, FORCE_DICE, nextSplitOutput, diceOutput, GI); \
}

DECLARE_REYES_SPLIT_NODE(WG_ReyesSplit1, "ReyesSplit1", "ReyesSplit2", 0u, false)
DECLARE_REYES_SPLIT_NODE(WG_ReyesSplit2, "ReyesSplit2", "ReyesSplit3", 1u, false)
DECLARE_REYES_SPLIT_NODE(WG_ReyesSplit3, "ReyesSplit3", "ReyesSplit4", 2u, false)
DECLARE_REYES_SPLIT_NODE(WG_ReyesSplit4, "ReyesSplit4", "ReyesSplit5", 3u, false)

[Shader("node")]
[NodeID("ReyesSplit5")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(REYES_WG_SPLIT_THREADS, 1, 1)]
void WG_ReyesSplit5(
    DispatchNodeInputRecord<CLodReyesSplitQueueEntry> inputRecord,
    [NodeID("ReyesDice")] [MaxRecords(1)] NodeOutput<CLodReyesDiceQueueEntry> diceOutput,
    uint GI : SV_GroupIndex)
{
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer = ResourceDescriptorHeap[CLOD_WG_REYES_TELEMETRY_DESCRIPTOR_INDEX];
    globallycoherent RWByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];

    CLodReyesSplitQueueEntry splitEntry = inputRecord.Get();
    const uint4 packedCluster = CLodLoadVisibleClusterPackedGloballyCoherent(visibleClusters, splitEntry.visibleClusterIndex);
    const uint pageSlabDescriptorIndex = CLodVisibleClusterPageSlabDescriptorIndex(packedCluster);
    const uint pageSlabByteOffset = CLodVisibleClusterPageSlabByteOffset(packedCluster);
    const CLodPageHeader hdr = LoadPageHeader(pageSlabDescriptorIndex, pageSlabByteOffset);
    const CLodMeshletDescriptor meshletDesc = LoadMeshletDescriptor(pageSlabDescriptorIndex, pageSlabByteOffset, hdr.descriptorOffset, splitEntry.localMeshletIndex);
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pageSlabDescriptorIndex)];
    const uint sourceTriangleIndex = splitEntry.sourcePrimitiveAndSplitConfig & 0xFFFFu;
    bool valid = sourceTriangleIndex < CLodDescTriangleCount(meshletDesc);
    CLodReyesDiceQueueEntry diceEntry = (CLodReyesDiceQueueEntry)0;

    if (valid) {
        const uint3 sourceTriangle = DecodeTriangle(slab, pageSlabByteOffset + hdr.triangleStreamOffset, meshletDesc.triangleByteOffset, sourceTriangleIndex);
        const uint assemblyTransformIndex = WGReyesLoadAssemblyTransformIndex(splitEntry.visibleClusterIndex);
        const CLodReyesSourceTriangle source = WGReyesLoadSourceTriangle(
            splitEntry.instanceID, sourceTriangle, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex, assemblyTransformIndex);
        const float3 sourcePosition0OS = source.position0;
        const float3 sourcePosition1OS = source.position1;
        const float3 sourcePosition2OS = source.position2;
        const float3 bary0 = ReyesPatchDomainUVToBarycentrics(splitEntry.domainVertex0UV);
        const float3 bary1 = ReyesPatchDomainUVToBarycentrics(splitEntry.domainVertex1UV);
        const float3 bary2 = ReyesPatchDomainUVToBarycentrics(splitEntry.domainVertex2UV);
        valid = ReyesPatchDomainHasValidSimplex(bary0, bary1, bary2);

        if (valid) {
            const float3 currentPosition0OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary0);
            const float3 currentPosition1OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary1);
            const float3 currentPosition2OS = WGReyesInterpolateTriangle(sourcePosition0OS, sourcePosition1OS, sourcePosition2OS, bary2);
            const ClodInstanceTransform objectData = ClodLoadAssemblyInstanceTransformForDraw(splitEntry.instanceID, assemblyTransformIndex);
            const float3 currentPosition0WS = mul(float4(currentPosition0OS, 1.0f), objectData.model).xyz;
            const float3 currentPosition1WS = mul(float4(currentPosition1OS, 1.0f), objectData.model).xyz;
            const float3 currentPosition2WS = mul(float4(currentPosition2OS, 1.0f), objectData.model).xyz;
            const ClodCullingCamera camera = ClodLoadCullingCamera(splitEntry.viewID);
            const float3 edgeFactors = ReyesComputeVisibilityEdgeTessFactors(currentPosition0WS, currentPosition1WS, currentPosition2WS, camera);
            const float maxEdgeFactor = max(edgeFactors.x, max(edgeFactors.y, edgeFactors.z));
            const uint nextSplitLevel = splitEntry.splitLevel + 1u;
            const uint nextQuantizedTessFactor = (uint)min(65535.0f, ceil(maxEdgeFactor * 256.0f));
            float2 diceDomain0UV = splitEntry.domainVertex0UV;
            float2 diceDomain1UV = splitEntry.domainVertex1UV;
            float2 diceDomain2UV = splitEntry.domainVertex2UV;
            const uint diceTessConfigIndex = ReyesEncodeCanonicalTessTableConfig(edgeFactors, diceDomain0UV, diceDomain1UV, diceDomain2UV);
            CLodReyesSplitQueueEntry diceSplitEntry = splitEntry;
            diceSplitEntry.domainVertex0UV = diceDomain0UV;
            diceSplitEntry.domainVertex1UV = diceDomain1UV;
            diceSplitEntry.domainVertex2UV = diceDomain2UV;
            diceEntry = WGReyesMakeDiceEntry(diceSplitEntry, nextSplitLevel, nextQuantizedTessFactor, diceTessConfigIndex);
        }
    }

    GroupNodeOutputRecords<CLodReyesDiceQueueEntry> diceOut = diceOutput.GetGroupNodeOutputRecords(valid ? 1u : 0u);
    if (GI == 0u && valid) {
        diceOut[0] = diceEntry;
        InterlockedAdd(telemetryBuffer[0].splitDiceOutputCounts[3], 1u);
        InterlockedAdd(telemetryBuffer[0].finalDiceQueueEntryCount, 1u);
    }
    diceOut.OutputComplete();
}

[Shader("node")]
[NodeID("ReyesDice")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(REYES_WG_DICE_THREADS, 1, 1)]
void WG_ReyesDice(
    DispatchNodeInputRecord<CLodReyesDiceQueueEntry> inputRecord,
    [NodeID("ReyesRaster")] [MaxRecords(REYES_WG_MAX_RASTER_WORK_ITEMS_PER_PATCH)] NodeOutput<ReyesRasterBatchRecord> rasterOutput,
    uint GI : SV_GroupIndex)
{
    CLodReyesDiceQueueEntry diceEntry = inputRecord.Get();
    StructuredBuffer<CLodReyesTessTableConfigEntry> tessTableConfigs = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReyesDiceQueueEntry> diceQueue = ResourceDescriptorHeap[CLOD_WG_REYES_DICE_QUEUE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> diceQueueCounter = ResourceDescriptorHeap[CLOD_WG_REYES_DICE_QUEUE_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> diceQueueOverflow = ResourceDescriptorHeap[CLOD_WG_REYES_DICE_QUEUE_OVERFLOW_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer = ResourceDescriptorHeap[CLOD_WG_REYES_TELEMETRY_DESCRIPTOR_INDEX];

    const bool deferForReplay =
        !CLodWorkGraphIsPhase2() &&
        WGReyesDiceHZBOccluded(diceEntry, telemetryBuffer);
    if (deferForReplay) {
        GroupNodeOutputRecords<ReyesRasterBatchRecord> rasterOut = rasterOutput.GetGroupNodeOutputRecords(0u);
        if (GI == 0u) {
            ReplayTryAppendReyesDice(diceEntry);
        }
        rasterOut.OutputComplete();
        return;
    }

    const uint microTriangleCount = ReyesGetDicePatchMicroTriangleCount(tessTableConfigs, diceEntry);
    const uint rasterBatchCount = (microTriangleCount + CLodReyesRasterBatchMicroTriangleCount - 1u) / CLodReyesRasterBatchMicroTriangleCount;
    uint diceQueueIndex = 0u;
    if (GI == 0u) {
        InterlockedAdd(diceQueueCounter[0], 1u, diceQueueIndex);
        if (diceQueueIndex < CLOD_WG_REYES_DICE_QUEUE_CAPACITY) {
            diceQueue[diceQueueIndex] = diceEntry;
        } else {
            InterlockedAdd(diceQueueOverflow[0], 1u);
        }
    }
    diceQueueIndex = WaveReadLaneFirst(diceQueueIndex);
    const bool validDice = diceQueueIndex < CLOD_WG_REYES_DICE_QUEUE_CAPACITY && microTriangleCount != 0u;
    if (GI == 0u && validDice) {
    }
    GroupNodeOutputRecords<ReyesRasterBatchRecord> rasterOut =
        rasterOutput.GetGroupNodeOutputRecords(validDice ? rasterBatchCount : 0u);
    for (uint batchIndex = GI; batchIndex < rasterBatchCount && validDice; batchIndex += REYES_WG_DICE_THREADS) {
        ReyesRasterBatchRecord rec;
        rec.dispatchGrid = uint3(1, 1, 1);
        rec.diceEntry = diceEntry;
        rec.diceQueueIndex = diceQueueIndex;
        rec.microTriangleOffset = batchIndex * CLodReyesRasterBatchMicroTriangleCount;
        rec.microTriangleCount = min(CLodReyesRasterBatchMicroTriangleCount, microTriangleCount - rec.microTriangleOffset);
        rec.pad0 = 0u;
        rasterOut[batchIndex] = rec;
    }
    if (GI == 0u && validDice) {
        InterlockedAdd(telemetryBuffer[0].patchRasterizedPatchCount, 1u);
        InterlockedAdd(telemetryBuffer[0].rasterWorkEntryCount, rasterBatchCount);
    }
    rasterOut.OutputComplete();
}

[Shader("node")]
[NodeID("ReyesRaster")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NumThreads(REYES_WG_RASTER_THREADS, 1, 1)]
void WG_ReyesRaster(
    DispatchNodeInputRecord<ReyesRasterBatchRecord> inputRecord,
    uint GI : SV_GroupIndex)
{
    ReyesRasterBatchRecord rec = inputRecord.Get();
    if (GI >= rec.microTriangleCount) {
        return;
    }
    if (GI == 0u) {
    }

    StructuredBuffer<CLodReyesTessTableConfigEntry> tessTableConfigs = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> tessTableVertices = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> tessTableTriangles = ResourceDescriptorHeap[CLOD_WG_REYES_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer = ResourceDescriptorHeap[CLOD_WG_REYES_TELEMETRY_DESCRIPTOR_INDEX];
    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_WG_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
    globallycoherent RWByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX];
    ConstantBuffer<ClodFrameConstants> perFrame = ClodFrame();

    CLodReyesDiceQueueEntry diceEntry = rec.diceEntry;
    uint viewRasterInfoCount = 0u;
    uint viewRasterInfoStride = 0u;
    viewRasterInfoBuffer.GetDimensions(viewRasterInfoCount, viewRasterInfoStride);
    if (diceEntry.viewID >= viewRasterInfoCount) {
        return;
    }
    const ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[diceEntry.viewID];
    if (viewRasterInfo.visibilityUAVDescriptorIndex == 0xFFFFFFFFu) {
        return;
    }

    const uint4 packedCluster = CLodLoadVisibleClusterPackedGloballyCoherent(visibleClusters, diceEntry.visibleClusterIndex);
    const uint pageSlabDescriptorIndex = CLodVisibleClusterPageSlabDescriptorIndex(packedCluster);
    const uint pageSlabByteOffset = CLodVisibleClusterPageSlabByteOffset(packedCluster);
    const CLodPageHeader hdr = LoadPageHeader(pageSlabDescriptorIndex, pageSlabByteOffset);
    const CLodMeshletDescriptor meshletDesc = LoadMeshletDescriptor(pageSlabDescriptorIndex, pageSlabByteOffset, hdr.descriptorOffset, diceEntry.localMeshletIndex);
    const ClodMeshTemplate meshInstance = ClodLoadMeshTemplateForDraw(diceEntry.instanceID);
    const uint meshVertexFlags = CLodLoadDrawMeshMetadataForDraw(diceEntry.instanceID).vertexFlags;
    // The cluster's assembly part and the mesh metadata, as reyesPatchRaster.hlsl reads them: skinning resolves joints per part.
    const uint assemblyTransformIndex = WGReyesLoadAssemblyTransformIndex(diceEntry.visibleClusterIndex);
    const CLodMeshMetadata clodMetadata = CLodLoadMeshMetadata(ClodLoadMeshMetadataIndexForDraw(diceEntry.instanceID));
    const ClodInstanceTransform objectData = ClodLoadAssemblyInstanceTransformForDraw(diceEntry.instanceID, assemblyTransformIndex);
    const ClodCullingCamera camera = ClodLoadCullingCamera(diceEntry.viewID);
    const ClodHostDisplacementMaterial displacementMaterial = ClodHostLoadDisplacementMaterial(diceEntry.materialIndex);
    const uint displacementUvSet = ClodHostDisplacementUvSet(displacementMaterial);
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pageSlabDescriptorIndex)];
    const uint sourceTriangleIndex = diceEntry.sourcePrimitiveAndSplitConfig & 0xFFFFu;
    if (sourceTriangleIndex >= CLodDescTriangleCount(meshletDesc)) {
        return;
    }

    const uint3 sourceTriangle = DecodeTriangle(slab, pageSlabByteOffset + hdr.triangleStreamOffset, meshletDesc.triangleByteOffset, sourceTriangleIndex);
    const uint skinningInstanceSlot =
        CLodReyesSkinningSlot(diceEntry.instanceID, meshVertexFlags, meshInstance.skinningInstanceSlot);
    const CLodReyesSourceTriangle source = CLodReyesLoadSourceTriangle(
        sourceTriangle, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex,
        meshVertexFlags, skinningInstanceSlot, clodMetadata, assemblyTransformIndex);
    const float3 sourcePosition0 = source.position0;
    const float3 sourcePosition1 = source.position1;
    const float3 sourcePosition2 = source.position2;
    const bool displacementEnabled =
        ClodHostDisplacementEnabled(displacementMaterial) &&
        CLodPageHasDisplacementUvSet(displacementUvSet, hdr.attributeSetCount);
    float3 sourceNormal0 = float3(0.0f, 0.0f, 1.0f);
    float3 sourceNormal1 = float3(0.0f, 0.0f, 1.0f);
    float3 sourceNormal2 = float3(0.0f, 0.0f, 1.0f);
    float2 sourceUv0 = float2(0.0f, 0.0f);
    float2 sourceUv1 = float2(0.0f, 0.0f);
    float2 sourceUv2 = float2(0.0f, 0.0f);
    if (displacementEnabled) {
        sourceNormal0 = DecodeSkinnedNormal(sourceTriangle.x, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex, meshVertexFlags, skinningInstanceSlot, clodMetadata, assemblyTransformIndex);
        sourceNormal1 = DecodeSkinnedNormal(sourceTriangle.y, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex, meshVertexFlags, skinningInstanceSlot, clodMetadata, assemblyTransformIndex);
        sourceNormal2 = DecodeSkinnedNormal(sourceTriangle.z, hdr, meshletDesc, pageSlabByteOffset, pageSlabDescriptorIndex, meshVertexFlags, skinningInstanceSlot, clodMetadata, assemblyTransformIndex);
        sourceUv0 = DecodeCompressedUV(sourceTriangle.x, displacementUvSet, hdr, meshletDesc, diceEntry.localMeshletIndex, pageSlabByteOffset, pageSlabDescriptorIndex);
        sourceUv1 = DecodeCompressedUV(sourceTriangle.y, displacementUvSet, hdr, meshletDesc, diceEntry.localMeshletIndex, pageSlabByteOffset, pageSlabDescriptorIndex);
        sourceUv2 = DecodeCompressedUV(sourceTriangle.z, displacementUvSet, hdr, meshletDesc, diceEntry.localMeshletIndex, pageSlabByteOffset, pageSlabDescriptorIndex);
    }

    const float3 domain0 = ReyesPatchDomainUVToBarycentrics(diceEntry.domainVertex0UV);
    const float3 domain1 = ReyesPatchDomainUVToBarycentrics(diceEntry.domainVertex1UV);
    const float3 domain2 = ReyesPatchDomainUVToBarycentrics(diceEntry.domainVertex2UV);
    const uint microTriangleIndex = rec.microTriangleOffset + GI;
    const uint microTriangleCount = ReyesGetDicePatchMicroTriangleCount(tessTableConfigs, diceEntry);
    if (microTriangleIndex >= microTriangleCount) {
        return;
    }

    row_major matrix modelViewProjection = mul(objectData.model, camera.viewProjection);
    float4 modelViewZ = mul(objectData.model, camera.viewZ);
    const float patchDepth = max(
        (-dot(float4(sourcePosition0, 1.0f), modelViewZ)
        + -dot(float4(sourcePosition1, 1.0f), modelViewZ)
        + -dot(float4(sourcePosition2, 1.0f), modelViewZ)) / 3.0f,
        max(camera.zNear, 1.0e-3f));

    float3 patchBary0;
    float3 patchBary1;
    float3 patchBary2;
    ReyesDecodeMicroTrianglePatchDomain(tessTableConfigs, tessTableVertices, tessTableTriangles, microTriangleIndex, diceEntry, patchBary0, patchBary1, patchBary2);

    float3 sourceBary0;
    float3 sourceBary1;
    float3 sourceBary2;
    float3 patchPosition0;
    float3 patchPosition1;
    float3 patchPosition2;
    ClodHostDisplacePatchTriangle(
        displacementMaterial,
        displacementEnabled,
        camera,
        ClodHostDisplacementFadeStart(),
        ClodHostDisplacementFadeEnd(),
        objectData.model,
        patchDepth,
        sourcePosition0,
        sourcePosition1,
        sourcePosition2,
        sourceNormal0,
        sourceNormal1,
        sourceNormal2,
        sourceUv0,
        sourceUv1,
        sourceUv2,
        domain0,
        domain1,
        domain2,
        patchBary0,
        patchBary1,
        patchBary2,
        sourceBary0,
        sourceBary1,
        sourceBary2,
        patchPosition0,
        patchPosition1,
        patchPosition2);

    const float4 clip0 = mul(float4(patchPosition0, 1.0f), modelViewProjection);
    const float4 clip1 = mul(float4(patchPosition1, 1.0f), modelViewProjection);
    const float4 clip2 = mul(float4(patchPosition2, 1.0f), modelViewProjection);
    const float depth0 = -dot(float4(patchPosition0, 1.0f), modelViewZ);
    const float depth1 = -dot(float4(patchPosition1, 1.0f), modelViewZ);
    const float depth2 = -dot(float4(patchPosition2, 1.0f), modelViewZ);
    const uint patchVisibilityIndex = CLOD_WG_VISIBLE_CLUSTERS_CAPACITY + rec.diceQueueIndex;
    RWTexture2D<uint64_t> visBuffer = ResourceDescriptorHeap[NonUniformResourceIndex(viewRasterInfo.visibilityUAVDescriptorIndex)];
    uint2 visDims;
    visBuffer.GetDimensions(visDims.x, visDims.y);
    ReyesRasterizeMicroTriangle(
        visBuffer,
        visDims,
        telemetryBuffer,
        viewRasterInfo,
        clip0,
        clip1,
        clip2,
        depth0,
        depth1,
        depth2,
        camera.zNear,
        patchVisibilityIndex,
        microTriangleIndex);
    InterlockedAdd(telemetryBuffer[0].patchRasterizedMicroTriangleCount, 1u);
}

[Shader("node")]
[NodeID("ReyesSplitReplay")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NodeIsProgramEntry]
[NumThreads(REYES_WG_SPLIT_THREADS, 1, 1)]
void WG_ReyesSplitReplay(
    DispatchNodeInputRecord<CLodReyesSplitQueueEntry> inputRecord,
    [NodeID("ReyesSplit1")] [MaxRecords(1)] NodeOutput<CLodReyesSplitQueueEntry> splitOutput,
    uint GI : SV_GroupIndex)
{
    GroupNodeOutputRecords<CLodReyesSplitQueueEntry> splitOut = splitOutput.GetGroupNodeOutputRecords(1u);
    if (GI == 0u) {
        splitOut[0] = inputRecord.Get();
    }
    splitOut.OutputComplete();
}

[Shader("node")]
[NodeID("ReyesDiceReplay")]
[NodeLaunch("broadcasting")]
[NodeDispatchGrid(1, 1, 1)]
[NodeIsProgramEntry]
[NumThreads(REYES_WG_DICE_THREADS, 1, 1)]
void WG_ReyesDiceReplay(
    DispatchNodeInputRecord<CLodReyesDiceQueueEntry> inputRecord,
    [NodeID("ReyesDice")] [MaxRecords(1)] NodeOutput<CLodReyesDiceQueueEntry> diceOutput,
    uint GI : SV_GroupIndex)
{
    GroupNodeOutputRecords<CLodReyesDiceQueueEntry> diceOut = diceOutput.GetGroupNodeOutputRecords(1u);
    if (GI == 0u) {
        diceOut[0] = inputRecord.Get();
    }
    diceOut.OutputComplete();
}
#endif

#endif

#if CLOD_WG_ENABLE_SW_NODE_OUTPUT
#define CLOD_SW_RASTER_DYNAMIC_ALPHA_TEST 1
#define CLOD_SW_RASTER_EMBEDDED_WORK_GRAPH 1
#include "CLodShaders/softwareRaster.hlsl"
#undef CLOD_SW_RASTER_EMBEDDED_WORK_GRAPH
#undef CLOD_SW_RASTER_DYNAMIC_ALPHA_TEST
#endif
