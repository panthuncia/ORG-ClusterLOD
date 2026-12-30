#define CLOD_COMPUTE_INCLUDE_ONLY 1

// Only the kernel of the deferred voxel leaves computes voxel clusters' live bounds, so no kernel has two bone loops
// (CLOD_VOXEL_CLUSTER_LIVE_BOUNDS, clodVoxelRasterWork.hlsli).
#ifndef CLOD_PC_VOXEL_LEAF_ONLY
#define CLOD_PC_VOXEL_LEAF_ONLY 0
#endif
#define CLOD_VOXEL_CLUSTER_LIVE_BOUNDS CLOD_PC_VOXEL_LEAF_ONLY
#include "CLodShaders/include/clodClusterCull.hlsli"
#include "CLodShaders/include/clodVoxelRasterWork.hlsli"
#if CLOD_PAGE_WALK
#include "CLodShaders/include/clodPageWalk.hlsli"
#endif
#include "ORGModuleServices/Modules/orgDispatch.hlsli"

// Pure-compute frontiers are internal scratch data and do not have the work
// graph ABI/stable-address requirements of replay records. Pack the fields that
// already have renderer-wide bounds: draw indices use 22 bits, view IDs 10 bits,
// page addresses remain exact. This scratch ABI can afford two uints for them.
struct PureComputeTraverseNodeRecord
{
    uint instanceAndView;
    uint nodeIdPacked;
    uint assemblyTransformIndex;
};

struct PureComputeClusterRunRecord
{
    uint instanceAndView;
    uint groupIdPacked;
    uint clusterIndexAndCount;
    uint pageAddress;
    uint assemblyTransformIndex;
};

// Unified culling (CLOD_UNIFIED_RT) marks the records of a ray-tracing-only workload (CLOD_PC_OBJECT_CULL_RAY_TRACING_ONLY):
// a node id's bit 28 and a group id's bit 30, which ids never reach. A record's stage takes the mark into g_clodRtOnly and
// strips it; the records it writes carry it on.
static const uint CLOD_PC_RT_ONLY_NODE_BIT = 1u << 28u;
static const uint CLOD_PC_RT_ONLY_GROUP_BIT = 1u << 30u;
// A node id's bit 27 marks a record that only asks for groups (g_clodRequestOnly), in the same way.
static const uint CLOD_PC_REQUEST_ONLY_NODE_BIT = 1u << 27u;

#if CLOD_PAGE_WALK
// The walk over pages has its marks in the node's and the page's word from the start (CLOD_WALK_*).
void CLodTakeWalkMarks(uint word)
{
    g_clodRtOnly = (word & CLOD_WALK_RASTER_DONE) != 0u;
    g_clodRaysDone = (word & CLOD_WALK_RAYS_DONE) != 0u;
}

uint CLodWalkMarks()
{
    return (g_clodRtOnly ? CLOD_WALK_RASTER_DONE : 0u) | (g_clodRaysDone ? CLOD_WALK_RAYS_DONE : 0u);
}
#endif

PureComputeTraverseNodeRecord PackPureComputeTraverseNodeRecord(TraverseNodeRecord record)
{
    PureComputeTraverseNodeRecord packed;
    packed.instanceAndView = (record.drawRecordIndex & 0x003fffffu) | ((record.viewId & 0x3ffu) << 22u);
    packed.nodeIdPacked = record.nodeIdPacked;
#if !CLOD_PAGE_WALK
#if CLOD_UNIFIED_RT
    if (g_clodRtOnly) {
        packed.nodeIdPacked |= CLOD_PC_RT_ONLY_NODE_BIT;
    }
#endif
    if (g_clodRequestOnly) {
        packed.nodeIdPacked |= CLOD_PC_REQUEST_ONLY_NODE_BIT;
    }
#endif
    packed.assemblyTransformIndex = record.assemblyTransformIndex;
    return packed;
}

TraverseNodeRecord UnpackPureComputeTraverseNodeRecord(PureComputeTraverseNodeRecord packed)
{
    TraverseNodeRecord record = (TraverseNodeRecord)0;
    record.drawRecordIndex = packed.instanceAndView & 0x003fffffu;
    record.viewId = packed.instanceAndView >> 22u;
    record.nodeIdPacked = packed.nodeIdPacked;
    record.assemblyTransformIndex = packed.assemblyTransformIndex;
    return record;
}

PureComputeClusterRunRecord PackPureComputeClusterRunRecord(CLodClusterRunRecord record)
{
    PureComputeClusterRunRecord packed;
    packed.instanceAndView = (record.drawRecordIndex & 0x003fffffu) | ((record.viewId & 0x3ffu) << 22u);
    packed.groupIdPacked = record.groupIdPacked;
#if CLOD_UNIFIED_RT && !CLOD_PAGE_WALK
    if (g_clodRtOnly) {
        packed.groupIdPacked |= CLOD_PC_RT_ONLY_GROUP_BIT;
    }
#endif
    packed.clusterIndexAndCount = record.clusterIndexAndCount;
    packed.pageAddress = record.pageAddress;
    packed.assemblyTransformIndex = record.assemblyTransformIndex;
    return packed;
}

CLodClusterRunRecord UnpackPureComputeClusterRunRecord(PureComputeClusterRunRecord packed)
{
    CLodClusterRunRecord record = (CLodClusterRunRecord)0;
    record.drawRecordIndex = packed.instanceAndView & 0x003fffffu;
    record.viewId = packed.instanceAndView >> 22u;
    record.groupIdPacked = packed.groupIdPacked;
    record.clusterIndexAndCount = packed.clusterIndexAndCount;
    record.pageAddress = packed.pageAddress;
    record.assemblyTransformIndex = packed.assemblyTransformIndex;
    return record;
}

uint PureComputeNormalizePhase2ExpansionFactor(uint value)
{
    value = min(max(value, 1u), 64u);
    uint normalized = 1u;
    [unroll]
    for (uint candidate = 2u; candidate <= 64u; candidate <<= 1u) {
        if (candidate <= value) {
            normalized = candidate;
        }
    }
    return normalized;
}

[numthreads(1, 1, 1)]
void BuildPureComputeDispatchArgsCS()
{
    StructuredBuffer<uint> counterBuffer = ResourceDescriptorHeap[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint3> dispatchArgs = ResourceDescriptorHeap[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX];
    const uint count = min(counterBuffer[0], max(1u, CLOD_PC_DISPATCH_COUNT_LIMIT));
    const uint threadsPerGroup = max(1u, CLOD_PC_DISPATCH_THREADS_PER_GROUP);
    const uint groups = (count == 0u) ? 1u : ((count + threadsPerGroup - 1u) / threadsPerGroup);
    dispatchArgs[0] = OrgDispatchGroups(groups);
}

[numthreads(1, 1, 1)]
void BuildPureComputeDualDispatchArgsCS()
{
    StructuredBuffer<uint> firstCounterBuffer = ResourceDescriptorHeap[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint3> firstDispatchArgs = ResourceDescriptorHeap[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> secondCounterBuffer = ResourceDescriptorHeap[CLOD_PC_SECOND_DISPATCH_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint3> secondDispatchArgs = ResourceDescriptorHeap[CLOD_PC_SECOND_DISPATCH_ARGS_DESCRIPTOR_INDEX];
    const uint countLimit = max(1u, CLOD_PC_DISPATCH_COUNT_LIMIT);
    const uint threadsPerGroup = max(1u, CLOD_PC_DISPATCH_THREADS_PER_GROUP);
    const uint firstCount = min(firstCounterBuffer[0], countLimit);
    const uint secondCount = min(secondCounterBuffer[0], countLimit);
    firstDispatchArgs[0] = OrgDispatchGroups(
        firstCount == 0u ? 1u : ((firstCount + threadsPerGroup - 1u) / threadsPerGroup));
    secondDispatchArgs[0] = OrgDispatchGroups(
        secondCount == 0u ? 1u : ((secondCount + threadsPerGroup - 1u) / threadsPerGroup));
}

[numthreads(1, 1, 1)]
void ClearPureComputeTraversalCountersCS()
{
    RWStructuredBuffer<uint> nodeCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> leafCounter = ResourceDescriptorHeap[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> clusterCounter = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    nodeCounter[0] = 0u;
    leafCounter[0] = 0u;
    clusterCounter[0] = 0u;
}

[numthreads(1, 1, 1)]
void BuildPureComputeReplayDispatchArgsCS()
{
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint3> dispatchArgs = ResourceDescriptorHeap[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX];
    const uint rawCount = (CLOD_PC_REPLAY_SOURCE_INDEX == 0u)
        ? replayState[0].nodeWriteCount
        : replayState[0].meshletWriteCount;
    const uint replayCapacity = (CLOD_PC_REPLAY_SOURCE_INDEX == 0u)
        ? CLOD_NODE_REPLAY_CAPACITY
        : CLOD_MESHLET_REPLAY_CAPACITY;
    const uint count = min(rawCount, min(CLOD_WG_VISIBLE_CLUSTERS_CAPACITY, replayCapacity));
    const uint threadsPerGroup = max(1u, CLOD_PC_DISPATCH_THREADS_PER_GROUP);
    const uint groups = (count == 0u) ? 1u : ((count + threadsPerGroup - 1u) / threadsPerGroup);
    dispatchArgs[0] = OrgDispatchGroups(groups);
}

[numthreads(64, 1, 1)]
void SeedPureComputeReplayNodesCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<PureComputeTraverseNodeRecord> outFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> outCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

    const uint count = min(replayState[0].nodeWriteCount, min(CLOD_WG_VISIBLE_CLUSTERS_CAPACITY, CLOD_NODE_REPLAY_CAPACITY));
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 64u);
    if (index >= count) {
        return;
    }

    const uint byteOffset = index * CLOD_NODE_REPLAY_STRIDE_BYTES;
    const uint4 header = replayBuffer.Load4(byteOffset);

    TraverseNodeRecord record = (TraverseNodeRecord)0;
    record.drawRecordIndex = header.x;
    record.nodeIdPacked = header.y;
    record.viewId = header.z;
    record.assemblyTransformIndex = header.w;

    const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(record.drawRecordIndex);
    const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
    const CLodMeshMetadata clodMeshMetadata =
        CLodLoadMeshMetadata(clodMeshMetadataIndex);
    if (CLodReplayTopNodeOcclusionCandidate(record, clodMeshMetadata))
    {
        const ClodMeshTemplate instanceData =
            ClodLoadMeshTemplate(drawRecord);
        const ClodInstanceTransform instanceTransform =
            ClodLoadAssemblyInstanceTransform(
                drawRecord,
                record.assemblyTransformIndex);
        StructuredBuffer<ClodCamera> cameras =
            ClodHostCameras();
        const ClodCamera cullCamera = cameras[record.viewId];
        if (CLodReplayTopNodeOccluded(
            record,
            clodMeshMetadata,
            drawRecord,
            instanceData,
            instanceTransform,
            cullCamera))
        {
            return;
        }
#if CLOD_PAGE_WALK
        if ((record.nodeIdPacked & CLOD_PAGE_ADDRESS_MASK) == CLOD_PAGE_NONE)
        {
            CLodAskForPart(clodMeshMetadataIndex, clodMeshMetadata, record.drawRecordIndex, record.viewId);
            return;
        }
#endif
    }

    uint outputIndex = 0u;
    InterlockedAdd(outCounter[0], 1u, outputIndex);
    if (outputIndex < CLOD_WG_VISIBLE_CLUSTERS_CAPACITY)
    {
        outFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(record);
    }
    else
    {
        CLodNoteVirtualShadowWorkDropped(1u);
    }
}

[numthreads(32, 1, 1)]
void SeedPureComputeReplayClustersCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<PureComputeClusterRunRecord> outFrontier = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> outCounter = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

    const uint count = min(replayState[0].meshletWriteCount, min(CLOD_WG_VISIBLE_CLUSTERS_CAPACITY, CLOD_MESHLET_REPLAY_CAPACITY));
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 32u);
    if (index == 0u) {
        outCounter[0] = count;
    }
    if (index >= count) {
        return;
    }

    const uint byteOffset = CLOD_REPLAY_MESHLET_REGION_OFFSET + index * CLOD_MESHLET_REPLAY_STRIDE_BYTES;
    const uint4 head = replayBuffer.Load4(byteOffset);
    const uint2 tail = replayBuffer.Load2(byteOffset + 16u);

    CLodClusterRunRecord record = (CLodClusterRunRecord)0;
    record.drawRecordIndex = head.x;
    record.viewId = head.y;
    record.groupIdPacked = head.z;
    record.clusterIndexAndCount = head.w;
    record.pageAddress = tail.x;
    record.assemblyTransformIndex = tail.y;
    outFrontier[index] = PackPureComputeClusterRunRecord(record);
}

#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
// An instance for which even the most detailed group below the coarsest level is within the error threshold, and every
// coarsest group is outside it, selects exactly the coarsest level, wherever it is. The first of a mesh is traversed
// as normal. The rest would produce the same list, so they skip that and use its BLAS.
bool CLodRtTakeCoarseCutWithoutTraversal(CLodMeshMetadata metadata, uint meshIndex, uint drawRecordIndex, row_major matrix model, uint viewId)
{
    if (CLodForcedLevelEnabled(metadata) || meshIndex >= CLOD_RT_COARSE_MESH_ENTRIES) {
        return false;
    }
    const ClodCullingCamera lodCam = ClodLoadCullingCamera(CLodResolveLodViewId(viewId));
    // The per-mesh bounds below are quadric errors; a view selecting with error channels traverses.
    if (lodCam.isOrtho != 0u || CLodSelectsWithErrorChannels(lodCam)) {
        return false;
    }
    const float scale = MaxAxisScale_RowVector(model);
    const float3 center = mul(float4(metadata.coarseCutSphere.xyz, 1.0f), model).xyz;
    const float radius = metadata.coarseCutSphere.w * scale;
    if (metadata.coarseCutRefineError >= 0.0f) {
        const float upper = ProjectedGeometricError(center, radius, metadata.coarseCutRefineError, scale, lodCam.viewZ, lodCam.zNear, false);
        if (upper > lodCam.errorOverDistanceThreshold) {
            return false;
        }
    }
    // The largest denominator any group can have: off screen, at the far side of the sphere.
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    ConstantBuffer<ClodFrameConstants> perFrame = ClodFrame();
    const float farDistance = (length(center - cameras[perFrame.mainCameraIndex].positionWorldSpace.xyz) + radius) * CLOD_RT_OFFSCREEN_LOD_SCALE;
    if (metadata.coarseCutMinError * scale / max(farDistance, lodCam.zNear) <= lodCam.errorOverDistanceThreshold) {
        return false;
    }

    RWByteAddressBuffer coarse = ResourceDescriptorHeap[CLOD_WG_RT_COARSE_CUT_DESCRIPTOR_INDEX];
    uint provider = 0u;
    coarse.InterlockedCompareExchange(CLOD_RT_COARSE_MESH_TABLE_BYTES + meshIndex * 4u, 0u, drawRecordIndex + 1u, provider);
    if (provider == 0u) {
        return false;
    }
    uint consumer = 0u;
    coarse.InterlockedAdd(0u, 1u, consumer);
    if (consumer >= CLOD_RT_COARSE_CONSUMER_CAPACITY) {
        return false;
    }
    coarse.Store2(16u + consumer * 8u, uint2(drawRecordIndex, provider - 1u));
    return true;
}
#endif

[numthreads(64, 1, 1)]
void PureComputeObjectCullCS(const uint3 vDispatchThreadID : SV_DispatchThreadID)
{
    const uint drawIndex = vDispatchThreadID.x;
    const bool inRange = (drawIndex < CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_COUNT);

    WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_THREADS, 1);
    if (inRange) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_IN_RANGE_THREADS, 1);
    }

    if (!inRange) {
        return;
    }

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // Supplemental shadow active sets are homogeneous, so reject empty
    // view/layer pairs before touching per-instance memory. Rigid workloads
    // remain eligible for dynamic pages while any transform invalidation is
    // pending, preserving the static-cache handoff path.
    bool viewHasCasterPages = true;
    if (WaveIsFirstLane())
    {
        if (CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS == 2u)
        {
            viewHasCasterPages = CLodVirtualShadowViewHasActivePages(
                CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX,
                CLodVirtualShadowViewUsesDynamicSkinnedCasters(
                    CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX));
            if (!viewHasCasterPages &&
                CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX != 0u)
            {
                StructuredBuffer<uint> invalidationCount = ResourceDescriptorHeap[
                    CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX];
                viewHasCasterPages = invalidationCount[0] != 0u &&
                    CLodVirtualShadowViewHasActivePages(
                        CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX, true);
            }
        }
        else if (CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS == 1u)
        {
            viewHasCasterPages = CLodVirtualShadowViewHasActivePages(
                CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX, false);
            if (!viewHasCasterPages &&
                CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX != 0u)
            {
                StructuredBuffer<uint> invalidationCount = ResourceDescriptorHeap[
                    CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX];
                viewHasCasterPages = invalidationCount[0] != 0u &&
                    CLodVirtualShadowViewHasActivePages(
                        CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX, true);
            }
        }
    }
    viewHasCasterPages = WaveReadLaneFirst(viewHasCasterPages);
    if (!viewHasCasterPages)
    {
        return;
    }
#endif

    StructuredBuffer<uint2> activeDrawSetIndicesBuffer =
        ResourceDescriptorHeap[CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_SET_SRV_INDEX];
    StructuredBuffer<uint> drawRecordVisibilityGenerations =
        ResourceDescriptorHeap[CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_SRV_INDEX];
    const uint2 activeEntry = activeDrawSetIndicesBuffer[drawIndex];
    const uint drawRecordIndex = activeEntry.x;
    const uint activeGeneration = activeEntry.y;
    // Rows past the published count belong to another generation version.
    if (activeGeneration == 0u || drawRecordIndex >= CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_COUNT ||
        drawRecordVisibilityGenerations[drawRecordIndex] != activeGeneration) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_STALE_GENERATION, 1);
        return;
    }
    const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(drawRecordIndex);
    const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
    const ClodInstanceTransform instanceTransform =
        ClodLoadAssemblyInstanceTransform(drawRecord, CLOD_ASSEMBLY_TRANSFORM_SENTINEL);
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if ((instanceTransform.flags & CLOD_INSTANCE_FLAG_NO_SHADOW) != 0u) {
        return;
    }
#endif
    const row_major matrix objectModelMatrix = instanceTransform.model;
    const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
    const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
    const bool objectIsSkinned =
        (clodMeshMetadata.vertexFlags & VERTEX_SKINNED) != 0u;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
	const bool objectInvalidatedThisFrame =
		CLodVirtualShadowInstanceInvalidatedThisFrame(drawRecordIndex);
	const bool objectUsesDynamicShadowLayer =
		(objectIsSkinned && CLodVirtualShadowViewUsesDynamicSkinnedCasters(
			CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX)) ||
		objectInvalidatedThisFrame;
    // Static and dynamic page activity occupy separate bits in the same
    // hierarchy. Rigid draws target admitted dirty pages; skinned draws target
    // allocated pages visited this frame.
    if (CLodWorkGraphShadowDirtyPageCullingEnabled() &&
        !CLodVirtualShadowViewHasActivePages(
            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX,
            objectUsesDynamicShadowLayer))
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1u);
        return;
    }
#endif
    // After the clean-page rejection: shadow views visit every draw once per clipmap, and this reads its material.
#if CLOD_RT_VIEW && CLOD_RT_VIEW_PATH_TRACED
    if (!CLodDrawIsPathTraced(clodMeshMetadata)) {
        return;
    }
#elif CLOD_RT_VIEW
    if (!CLodDrawIsRayTracingCovered(instanceData, clodMeshMetadata)) {
        return;
    }
#elif CLOD_SKIP_RT_COVERED
    if (CLodDrawIsRayTracingCovered(instanceData, clodMeshMetadata) && !CLodDrawMixesRayTracingCoverage(instanceData)) {
        return;
    }
#endif
#if CLOD_UNIFIED_RT
    const bool unifiedRt = CLodDrawIsRayTracingCovered(instanceData, clodMeshMetadata);
    // A ray-tracing-only workload (the transparent phase's lists): only what the BVH can hold, and its records write no raster
    // work.
    g_clodRtOnly = CLOD_PC_OBJECT_CULL_RAY_TRACING_ONLY != 0u;
    if (g_clodRtOnly && !unifiedRt) {
        return;
    }
#else
    const bool unifiedRt = false;
#endif
    bool unifiedInFrustum = true;
    // Voxel-root classification only feeds debug telemetry. Avoid fetching the
    // first group for every object when telemetry is disabled.
#if CLOD_PAGE_WALK
    const bool voxelTopNodeCandidate = false;
#else
    const bool voxelTopNodeCandidate =
        CLodWorkGraphTelemetryEnabled() && CLodPartHasVoxelBase(clodMeshMetadata);
#endif
    if (voxelTopNodeCandidate)
    {
        WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_CANDIDATES, 1);
    }

    StructuredBuffer<ClodCamera> cameras =
        ClodHostCameras();
    const ClodCamera camera = cameras[CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX];

    float coarseBoundsScale = 1.0f;
    const ClodBoundingSphere coarseBounds =
        ClodHostLoadCoarseCullBounds(drawRecordIndex, instanceData, coarseBoundsScale);
    const float3 objectSpaceCenter = coarseBounds.sphere.xyz;
    const float3 viewSpaceCenter = ToViewSpace(objectSpaceCenter, objectModelMatrix, camera.view);
    // Assembly material/subset draws share one fitted conservative sphere. This
    // is the only hierarchy-level visibility bound; final clusters use live
    // palette-deformed spheres.
    const float worldRadius = coarseBounds.sphere.w * coarseBoundsScale *
        MaxAxisScale_RowVector(objectModelMatrix);

    bool culled = false;
    if (any(isnan(viewSpaceCenter)) || any(isinf(viewSpaceCenter)) || isnan(worldRadius) || isinf(worldRadius)) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_INVALID_BOUNDS, 1);
        culled = true;
    }
#if CLOD_RT_VIEW && !CLOD_RT_VIEW_PATH_TRACED
    // Off screen, only secondary rays see this. Past this distance they rarely reach it, and it costs the same as
    // something close. Shadow maps still cover distant shadows.
    else if (length(viewSpaceCenter) - worldRadius > CLOD_RT_OFFSCREEN_MAX_DISTANCE) {
        for (uint planeIndex = 0u; planeIndex < 6u; ++planeIndex) {
            const float4 plane = camera.clippingPlanes[planeIndex].plane;
            if (dot(plane.xyz, viewSpaceCenter) + plane.w < -worldRadius) {
                culled = true;
            }
        }
    }
#endif
#if CLOD_UNIFIED_RT
    else if (unifiedRt) {
        // Covered: traversed wherever it is, as by the ray tracing view, but for its off-screen distance limit.
        unifiedInFrustum = !CLodDrawSphereOutsideFrustum(
            instanceData, camera, viewSpaceCenter, worldRadius, MaxAxisScale_RowVector(objectModelMatrix));
        culled = !unifiedInFrustum && length(viewSpaceCenter) - worldRadius > CLOD_RT_OFFSCREEN_MAX_DISTANCE;
    }
#endif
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
    
    if (culled) {
        return;
    }

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // Gate traversal at object granularity.  The coarse draw bounds are
    // conservative, so a miss here guarantees that no descendant can touch
    // an admitted dirty page.
    const float3 worldCenter = mul(float4(objectSpaceCenter, 1.0f), objectModelMatrix).xyz;
    if (CLodWorkGraphShadowDirtyPageCullingEnabled() &&
        !CLodVirtualShadowBoundsTouchActivePages(
            worldCenter,
            worldRadius + CLodVirtualShadowDisplacementReach(
                instanceData, CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX, MaxAxisScale_RowVector(objectModelMatrix)),
            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX,
            objectUsesDynamicShadowLayer))
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1u);
        return;
    }
#endif

#if CLOD_PAGE_WALK
    // Page 0 when the part is not in: whether to ask for it is decided by the same tests.
    const uint topNodeId =
        CLodNodeName(CLodEnterPart(clodMeshMetadataIndex, clodMeshMetadata.rootPageSlot), CLOD_PAGE_FIRST_NODE_BLOCK);
    const bool partIsIn = (topNodeId & CLOD_PAGE_ADDRESS_MASK) != CLOD_PAGE_NONE;
    const bool testOcclusion = !unifiedRt || (!partIsIn && unifiedInFrustum);
#else
    const uint topNodeId = CLodResolveTopNode(clodMeshMetadata);
    const bool testOcclusion = !unifiedRt;
#endif
    bool occlusionCulled = false;
    if (testOcclusion && CLodWorkGraphOcclusionEnabled() && !camera.isOrtho) {
        StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
            ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
        const uint depthMapDescriptorIndex =
            viewDepthSRVIndices[CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX].linearDepthSRVIndex;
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
#if CLOD_PAGE_WALK
    if (!partIsIn && (unifiedRt || !occlusionCulled)) {
        if (!occlusionCulled) {
            g_clodMayStream = unifiedInFrustum;
            CLodAskForPart(clodMeshMetadataIndex, clodMeshMetadata, drawRecordIndex, CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX);
        }
        return;
    }
#endif
    if (occlusionCulled) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_OCCLUSION, 1u);
        ReplayTryAppendNode(
            drawRecordIndex,
            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX,
            topNodeId,
            CLOD_ASSEMBLY_TRANSFORM_SENTINEL);
        return;
    }

#if CLOD_RT_VIEW
    if ((CLOD_WG_FLAGS & CLOD_WG_FLAG_NO_COARSE_CUT) == 0u && CLodRtTakeCoarseCutWithoutTraversal(clodMeshMetadata, clodMeshMetadataIndex, drawRecordIndex, objectModelMatrix, CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX)) {
        return;
    }
#elif CLOD_UNIFIED_RT
    // Only off screen, or ray tracing only: raster needs the clusters of what it sees.
    if (unifiedRt && (!unifiedInFrustum || g_clodRtOnly) && (CLOD_WG_FLAGS & CLOD_WG_FLAG_NO_COARSE_CUT) == 0u
        && CLodRtTakeCoarseCutWithoutTraversal(clodMeshMetadata, clodMeshMetadataIndex, drawRecordIndex, objectModelMatrix, CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX)) {
        return;
    }
#endif

    RWStructuredBuffer<PureComputeTraverseNodeRecord> outFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> outCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

#if CLOD_PAGE_WALK && CLOD_UNIFIED_RT
    uint topMarks = CLodWalkMarks();
    // The debug walk that takes rays and raster apart from the top.
    if (unifiedRt && !g_clodRtOnly && (CLOD_WG_FLAGS & CLOD_WG_FLAG_SPLIT_RAYS_AND_RASTER) != 0u) {
        topMarks = CLOD_WALK_RASTER_DONE;
        if (unifiedInFrustum) {
            uint rasterIndex = 0u;
            InterlockedAdd(outCounter[0], 1u, rasterIndex);
            if (rasterIndex < CLOD_WG_VISIBLE_CLUSTERS_CAPACITY) {
                TraverseNodeRecord rasterRecord = (TraverseNodeRecord)0;
                rasterRecord.viewId = CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX;
                rasterRecord.drawRecordIndex = drawRecordIndex;
                rasterRecord.nodeIdPacked = topNodeId | CLOD_WALK_RAYS_DONE;
                rasterRecord.assemblyTransformIndex = CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
                outFrontier[rasterIndex] = PackPureComputeTraverseNodeRecord(rasterRecord);
            }
        }
    }
#elif CLOD_PAGE_WALK
    const uint topMarks = 0u;
#endif
    uint outputIndex = 0u;
    InterlockedAdd(outCounter[0], 1u, outputIndex);
    if (outputIndex >= CLOD_WG_VISIBLE_CLUSTERS_CAPACITY) {
        CLodNoteVirtualShadowWorkDropped(1u);
        return;
    }

    TraverseNodeRecord rootRecord = (TraverseNodeRecord)0;
    rootRecord.viewId = CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX;
    rootRecord.drawRecordIndex = drawRecordIndex;
#if CLOD_PAGE_WALK
    rootRecord.nodeIdPacked = topNodeId | topMarks;
#else
    rootRecord.nodeIdPacked = PackTraverseNodeId(topNodeId, CLOD_RECORD_SOURCE_PASS1, 1u, 0u);
#endif
    rootRecord.assemblyTransformIndex = CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
    outFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(rootRecord);

    WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_VISIBLE_THREADS, 1);
    WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_TRAVERSE_RECORDS, 1);
    if (voxelTopNodeCandidate)
    {
        WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_VISIBLE, 1);
        WGTelemetryAdd(WG_COUNTER_VOXEL_OBJECT_TRAVERSE_RECORDS, 1);
    }
}

#ifndef CLOD_PC_LEAF_ONLY
#define CLOD_PC_LEAF_ONLY 0
#endif

[numthreads(64, 1, 1)]
void PureComputeTraverseFrontierCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeTraverseNodeRecord> inputFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> inputCountBuffer = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
#if !CLOD_PC_LEAF_ONLY
    RWStructuredBuffer<PureComputeTraverseNodeRecord> nextFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> nextCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<PureComputeTraverseNodeRecord> nextLeafFrontier = ResourceDescriptorHeap[CLOD_PC_LEAF_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> nextLeafCounter = ResourceDescriptorHeap[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX];
#endif
    RWStructuredBuffer<PureComputeClusterRunRecord> clusterFrontier = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> clusterCounter = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

    // The counter also counts the records that did not fit, and a dispatch of several rows runs past the frontier's end.
    const uint inputCount = min(inputCountBuffer[0], CLOD_WG_VISIBLE_CLUSTERS_CAPACITY);
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 64u);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_THREADS, 1);
    CLodTelemetryTraverseWaveLaunch(index < inputCount);
    if (index >= inputCount) {
        return;
    }

    PureComputeTraverseNodeRecord packedRec = inputFrontier[index];
#if CLOD_PAGE_WALK
    CLodTakeWalkMarks(packedRec.nodeIdPacked);
    const TraverseNodeRecord rec = UnpackPureComputeTraverseNodeRecord(packedRec);
    const bool replaySource = CLodWorkGraphIsPhase2();
    const bool nodeBoundsTested = (rec.nodeIdPacked & CLOD_WALK_BOUNDS_TESTED) != 0u;
#else
#if CLOD_UNIFIED_RT
    g_clodRtOnly = (packedRec.nodeIdPacked & CLOD_PC_RT_ONLY_NODE_BIT) != 0u;
    packedRec.nodeIdPacked &= ~CLOD_PC_RT_ONLY_NODE_BIT;
#endif
    g_clodRequestOnly = (packedRec.nodeIdPacked & CLOD_PC_REQUEST_ONLY_NODE_BIT) != 0u;
    packedRec.nodeIdPacked &= ~CLOD_PC_REQUEST_ONLY_NODE_BIT;
    const TraverseNodeRecord rec = UnpackPureComputeTraverseNodeRecord(packedRec);
    const bool parentAllowsRefine = (UnpackAllowRefine(rec.nodeIdPacked) != 0u);
    if (UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY) {
        WGTelemetryAdd(WG_COUNTER_PHASE2_REPLAY_TRAVERSE_RECORDS_CONSUMED, 1);
    }
    const bool replaySource = (UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY);
    const bool nodeBoundsTested = UnpackBoundsTested(rec.nodeIdPacked) != 0u;
#endif

    const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(rec.drawRecordIndex);
    const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
    const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
    const bool forceLodDecision = CLodForcedLevelEnabled(clodMeshMetadata);
    const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
    // The previous model is composed where the occlusion tests use it (ClodComposeAssemblyPrevModel): composed here with
    // the model, it was held across the node's traversal (docs/culling-optimization-experiments.md).
    const uint instanceTransformIndex = drawRecord.instanceTransformIndex;
    // Mesh upload creates one node-skinning sidecar entry per CLOD node for
    // skinned meshes and none for rigid meshes. Keep the original source for
    // telemetry so live PSO replacement retains the same resource interface.
    bool isSkinned = clodMeshMetadata.nodeSkinningInfoCount != 0u;
    if (CLodWorkGraphTelemetryEnabled())
    {
        isSkinned = (clodMeshMetadata.vertexFlags & VERTEX_SKINNED) != 0u;
    }
	bool deformForTraversal = isSkinned;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // The record's view is one clip: found once for the node's and its children's page tests.
    const uint shadowClipmapIndex = CLodVirtualShadowClipmapIndexForView(rec.viewId);
	deformForTraversal = isSkinned &&
		CLodVirtualShadowClipUsesDynamicSkinnedCasters(shadowClipmapIndex);
#endif
    const row_major matrix objectModelMatrix = ClodComposeAssemblyModel(instanceTransformIndex, rec.assemblyTransformIndex);
    StructuredBuffer<ClodCamera> cameras =
        ClodHostCameras();
    const uint cullViewId = rec.viewId;
    const uint lodViewId = CLodResolveLodViewId(cullViewId);
    const ClodCamera cullCamera = cameras[cullViewId];
    const ClodCullingCamera lodCam = ClodLoadCullingCamera(lodViewId);
    const bool lodCameraIsOrtho = lodCam.isOrtho != 0u;

#if CLOD_PAGE_WALK
    const uint nodeLocalId = rec.nodeIdPacked & CLOD_WALK_NODE_MASK;
    const CLodPageNode node = CLodLoadPageNode(nodeLocalId);
    const CLodPartPageHeader nodePageHeader =
        CLodLoadPartPageHeader(CLodPageDescriptorIndex(nodeLocalId), CLodPageByteOffset(nodeLocalId));
    const bool nodeIsInternal = CLodPageNodeKind(node) == CLOD_PAGE_NODE_INTERNAL;
    const bool nodeIsPortal = CLodPageNodeKind(node) == CLOD_PAGE_NODE_PORTAL;
    const float4 nodeBindSphere = node.cullingSphere;
    const float4 nodeLodSphere = node.lodSphere;
    g_clodUnifiedRt = !g_clodRaysDone && CLodUnifiedRtCovered(instanceData, clodMeshMetadata);
    CLodWalkView walkView;
    walkView.model = objectModelMatrix;
    walkView.scale = MaxAxisScale_RowVector(objectModelMatrix);
    walkView.lodCam = lodCam;
    walkView.drawRecordIndex = rec.drawRecordIndex;
    walkView.viewId = rec.viewId;
#else
    const uint nodeLocalId = UnpackNodeId(rec.nodeIdPacked);
    const ClusterLODNode node = CLodLoadNode(nodeLocalId);
    const bool nodeIsInternal = node.range.kind == CLOD_NODE_INTERNAL;
    const bool nodeIsPortal = node.range.kind == CLOD_NODE_PORTAL;
    const float4 nodeBindSphere = node.metric.cullCenterAndRadius;
    const float4 nodeLodSphere = node.metric.lodCenterAndRadius;
    g_clodUnifiedRt = CLodUnifiedRtCovered(instanceData, clodMeshMetadata);
#endif
    CLodTelemetryTraverseWaveClassification(nodeIsInternal, isSkinned);
#if !CLOD_PC_LEAF_ONLY
    // A portal of a part with bones: only placed parts have both.
    const bool skinnedAssemblyPortal = nodeIsPortal && deformForTraversal
#if !CLOD_PAGE_WALK
        && clodMeshMetadata.assemblyInstanceCount != 0u
#endif
        ;
#endif
    const bool assemblyPortalTraversal = rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
    if (assemblyPortalTraversal)
    {
        WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_TRAVERSAL_RECORDS, 1);
    }
#if !CLOD_PAGE_WALK
    // Voxel-root classification exists only for debug telemetry. Avoid the
    // group-buffer read on every traversal record in normal rendering.
    if (CLodWorkGraphTelemetryEnabled() &&
        CLodPartHasVoxelBase(clodMeshMetadata) &&
        nodeLocalId == CLodResolveTopNode(clodMeshMetadata))
    {
        WGTelemetryAdd(
            nodeIsInternal
                ? WG_COUNTER_VOXEL_ROOT_INTERNAL_RECORDS
                : WG_COUNTER_VOXEL_ROOT_LEAF_RECORDS,
            1);
    }
#endif

#if CLOD_PC_LEAF_ONLY
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_LEAF_NODE_RECORDS, 1);
#else
    if (nodeIsInternal) {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_INTERNAL_NODE_RECORDS, 1);
    }
    else {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_LEAF_NODE_RECORDS, 1);
    }
#endif

    const float objectUniformScale = MaxAxisScale_RowVector(objectModelMatrix);
    const float cullUniformScale = objectUniformScale;
    const float lodUniformScale = objectUniformScale;
    ClodBoundingSphere nodeCullBounds = { nodeBindSphere };
    const uint nodeCullClassification = deformForTraversal
        ? CLodResolveAnimatedNodeCullSphere(
            nodeLocalId, nodeBindSphere, clodMeshMetadata,
            rec.drawRecordIndex, instanceData.skinningInstanceSlot,
            rec.assemblyTransformIndex, nodeCullBounds)
        : CLOD_NODE_CULL_STATIC_BIND_POSE;
    CLodTelemetryNodeCullClassification(nodeCullClassification);
    const float3 nodeCullCenterObjectSpace = nodeCullBounds.sphere.xyz;
    const float nodeCullRadiusObjectSpace = nodeCullBounds.sphere.w;
    const float3 nodeLodCenterObjectSpace = nodeLodSphere.xyz;
    const float nodeLodRadiusObjectSpace = nodeLodSphere.w;
    const float3 nodeCenterViewSpace = ToViewSpace(nodeCullCenterObjectSpace, objectModelMatrix, cullCamera.view);
    const float nodeRadiusWorld = nodeCullRadiusObjectSpace * cullUniformScale;
    bool nodeCulled =
        CLodWorkGraphFrustumCullingEnabled() &&
        !replaySource &&
        !nodeBoundsTested &&
        CLodNodeBoundsOutsideFrustum(
            nodeCullClassification,
            nodeBindSphere,
            nodeCullBounds,
            objectModelMatrix,
            cullUniformScale,
            instanceData.displacementBound,
            cullCamera);
#if CLOD_UNIFIED_RT
    // A covered draw's node is traversed off screen and behind occluders too, but streams only where raster would have
    // gone: in the frustum and not occluded in last frame's depth (raster's phase 1 test). Elsewhere it uses what is
    // resident, as the ray tracing view always did.
    if (g_clodUnifiedRt) {
        bool streamOccluded = false;
        if (!nodeCulled && !replaySource && !deformForTraversal && CLodWorkGraphOcclusionEnabled() && !cullCamera.isOrtho) {
            StructuredBuffer<CLodViewDepthSRVIndex> streamDepthIndices = ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
            const uint streamDepthMap = streamDepthIndices[cullViewId].linearDepthSRVIndex;
            if (streamDepthMap != 0u) {
                const row_major matrix streamPrevModel = ClodComposeAssemblyPrevModel(instanceTransformIndex, rec.assemblyTransformIndex);
                const float3 streamPrevCenter = ToViewSpace(nodeCullCenterObjectSpace, streamPrevModel, cullCamera.prevView);
                const float streamPrevScale = MaxAxisScale_RowVector(streamPrevModel);
                streamOccluded = CLodDrawSphereOccluded(
                    instanceData, cullCamera, streamPrevCenter, nodeCullRadiusObjectSpace * streamPrevScale, streamPrevScale,
                    streamDepthMap, cullCamera.prevUnjitteredProjection);
            }
        }
        g_clodMayStream = !nodeCulled && !streamOccluded;
        nodeCulled = false;
    }
#endif

    bool dirtyPageCullingEnabled = false;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    const bool objectInvalidatedThisFrame = CLodVirtualShadowInstanceInvalidatedThisFrame(rec.drawRecordIndex);
    dirtyPageCullingEnabled =
        CLodWorkGraphShadowDirtyPageCullingEnabled() &&
        (deformForTraversal || !objectInvalidatedThisFrame);
    const float shadowDisplacementReach = dirtyPageCullingEnabled && !nodeCulled
        ? CLodVirtualShadowDisplacementReach(instanceData, cullViewId, cullUniformScale)
        : 0.0f;
#endif

    if (nodeCulled) {
        if (nodeCullClassification == CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS)
            WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_EXPLICIT_FRUSTUM_REJECTED, 1u);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_CULLED_NODE_RECORDS, 1);
        return;
    }

#if !CLOD_PC_LEAF_ONLY
    if (nodeIsPortal) {
        WGTelemetryAdd(WG_COUNTER_PORTAL_RECORDS, 1);
        if (rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
        {
            WGTelemetryAdd(WG_COUNTER_PART_PORTAL_RECORDS, 1);
        }
        // Animated part portals use bind-pose proxy bounds, so their LOD test can
        // hide currently visible deformed geometry. They are always wanted: defer the
        // precise visibility decision to animated meshlet bounds.
#if CLOD_PAGE_WALK
        const CLodWalkPortal portal = CLodWalkOpenPortal(node, nodeLocalId, nodePageHeader,
            CLodWalkPageOf(nodeLocalId, nodePageHeader, CLodEnterPageOwner(nodeLocalId, nodePageHeader)),
            skinnedAssemblyPortal || forceLodDecision, walkView);
        if (!portal.open) {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
            return;
        }
        uint portalIndex = 0u;
        InterlockedAdd(nextCounter[0], 1u, portalIndex);
        if (portalIndex >= CLOD_WG_VISIBLE_CLUSTERS_CAPACITY) {
            CLodNoteVirtualShadowWorkDropped(1u);
            return;
        }
        TraverseNodeRecord partRecord = (TraverseNodeRecord)0;
        partRecord.drawRecordIndex = rec.drawRecordIndex;
        partRecord.viewId = rec.viewId;
        partRecord.nodeIdPacked = portal.nodeName | CLodWalkMarks();
        partRecord.assemblyTransformIndex = portal.instanceName;
        nextFrontier[portalIndex] = PackPureComputeTraverseNodeRecord(partRecord);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS, 1);
#else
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
        g_clodRequestOnly = g_clodRequestOnly || !portalUsable;
        if (!portalWanted || (g_clodRequestOnly && !CLodMayRequestGroups()))
        {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
        }
        else
        {
            ClusterLODAssemblyInstance portal;
            if (CLodTryLoadPortal(clodMeshMetadata, node, portal)) {
                if (portal.stackDepth <= CLOD_ASSEMBLY_MAX_STACK_DEPTH) {
                    uint outputIndex = 0u;
                    InterlockedAdd(nextCounter[0], 1u, outputIndex);
                    if (outputIndex < CLOD_WG_VISIBLE_CLUSTERS_CAPACITY) {
                        TraverseNodeRecord childRecord = (TraverseNodeRecord)0;
                        childRecord.drawRecordIndex = rec.drawRecordIndex;
                        childRecord.viewId = rec.viewId;
                        childRecord.nodeIdPacked = PackTraverseNodeId(
                            portal.targetNode,
                            UnpackSourceTag(rec.nodeIdPacked),
                            1u,
                            0u);
                        childRecord.assemblyTransformIndex =
                            portal.transformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL
                                ? rec.assemblyTransformIndex
                                : portal.transformIndex;
                        nextFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(childRecord);
                        WGTelemetryAdd(WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS, 1);
                    }
                    else {
                        CLodNoteVirtualShadowWorkDropped(1u);
                    }
                }
            }
        }
#endif
        return;
    }
#endif

#if !CLOD_PC_LEAF_ONLY
    if (!nodeIsInternal) {
#endif
        bool nodeTouchesDirtyPages = true;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
        if (dirtyPageCullingEnabled) {
            const float3 nodeCullCenterWorld = mul(float4(nodeCullCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
            nodeTouchesDirtyPages = CLodVirtualShadowBoundsTouchActivePagesInClip(
                nodeCullCenterWorld, nodeRadiusWorld + shadowDisplacementReach, shadowClipmapIndex, deformForTraversal);
        }
#endif

#if CLOD_PAGE_WALK
        const uint leafDirectory = CLodEnterPageOwner(nodeLocalId, nodePageHeader);
        const CLodWalkLeaf leaf = CLodWalkPrepareLeaf(node, nodeLocalId, nodePageHeader,
            CLodWalkPageOf(nodeLocalId, nodePageHeader, leafDirectory), nodeTouchesDirtyPages, forceLodDecision, walkView);
        if (!leaf.draws)
        {
            return;
        }
#else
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
#endif
        const bool assemblyPartVoxelLeaf =
            assemblyPortalTraversal &&
            leaf.isVoxel;
        if (assemblyPartVoxelLeaf)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_VOXEL_LEAF_RECORDS, 1);
        }

#if !CLOD_PAGE_WALK
        if (!forceLodDecision && CLodRefinedChildSuppressesLeaf(
            node,
            objectModelMatrix,
            lodUniformScale,
            lodCam,
            lodCameraIsOrtho,
            rec.drawRecordIndex,
            rec.viewId,
            leaf.errorOverDistance))
        {
            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CONDITION2, 1);
            return;
        }

        if (g_clodRequestOnly)
        {
            return;
        }
        if (!leaf.canRender)
        {
            return;
        }
#endif

        if (leaf.isVoxel)
        {
#if CLOD_WG_ENABLE_VOXEL_OUTPUT
            // Voxels are raster's only: a ray-tracing-only record writes none.
            if (g_clodRtOnly)
            {
                return;
            }
            if (assemblyPartVoxelLeaf)
            {
                WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_VOXEL_RASTER_WORK_RECORDS, 1);
            }
            // Clusters that may deform are tested by their live bounds, in PureComputeSkinnedVoxelLeavesCS.
            bool voxelsDeform = deformForTraversal;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            voxelsDeform = voxelsDeform || (isSkinned && objectInvalidatedThisFrame);
#endif
            if (voxelsDeform)
            {
                RWStructuredBuffer<uint> voxelLeafCounter =
                    ResourceDescriptorHeap[CLOD_PC_VOXEL_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX];
                uint voxelLeafIndex = 0u;
                InterlockedAdd(voxelLeafCounter[0], 1u, voxelLeafIndex);
                if (voxelLeafIndex < CLOD_PC_VOXEL_LEAF_CAPACITY)
                {
                    RWStructuredBuffer<PureComputeTraverseNodeRecord> voxelLeaves =
                        ResourceDescriptorHeap[CLOD_PC_VOXEL_LEAF_OUTPUT_DESCRIPTOR_INDEX];
                    voxelLeaves[voxelLeafIndex] = PackPureComputeTraverseNodeRecord(rec);
                    return;
                }
            }
            CLodAppendVoxelRasterWorkForLeaf(
                clodMeshMetadata,
                rec.drawRecordIndex,
                rec.assemblyTransformIndex,
                rec.viewId,
                node,
#if CLOD_PAGE_WALK
                leafDirectory,
#else
                leaf.group,
#endif
                objectModelMatrix,
                lodUniformScale,
                cullCamera,
                dirtyPageCullingEnabled);
#endif
            return;
        }

#if CLOD_PAGE_WALK
        const uint leafPage = leaf.page | CLodWalkMarks();
        const uint leafFirstCluster = CLodPageNodeFirstCluster(node);
        const uint leafClusterCount = CLodPageNodeClusterCount(node);
#else
        const ClusterLODGroupSegment seg = CLodLoadNodeSegment(node);
        const uint leafFirstCluster = seg.firstMeshletInPage;
        const uint leafClusterCount = seg.meshletCount;
#endif

        if (leafClusterCount == 0u) {
            return;
        }

        WGTelemetryAdd(WG_COUNTER_SEGMENT_EVALUATE_EMIT_BUCKET_THREADS, 1);
        if (assemblyPortalTraversal)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_TRIANGLE_BUCKET_RECORDS, 1);
        }
#if !CLOD_PAGE_WALK
        const uint leafPage = CLodLoadPageMapEntry(seg.pageIndex).pageAddress;
        if (leafPage == CLOD_PAGE_NONE)
        {
            WGTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_ZERO_PAGE_SLAB, 1);
            CLodNoteVirtualShadowWorkDropped(1u);
            return;
        }
        const uint sourceTag = UnpackSourceTag(rec.nodeIdPacked);
#endif

        const uint phase2ExpansionFactor =
            PureComputeNormalizePhase2ExpansionFactor(CLOD_PC_PHASE2_EXPANSION_FACTOR);
        uint meshletBase = leafFirstCluster;
        uint remainingMeshlets = leafClusterCount;
        const uint outputRecordCount =
            (remainingMeshlets + phase2ExpansionFactor - 1u) / phase2ExpansionFactor;
        const uint waveOutputOffset = WavePrefixSum(outputRecordCount);
        const uint waveOutputCount = WaveActiveSum(outputRecordCount);
        uint outputBase = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(clusterCounter[0], waveOutputCount, outputBase);
        }
        outputBase = WaveReadLaneFirst(outputBase) + waveOutputOffset;
        uint outputOffset = 0u;
        [loop]
        while (remainingMeshlets > 0u) {
            const uint chunkCount = min(phase2ExpansionFactor, remainingMeshlets);
            const uint outputIndex = outputBase + outputOffset;
            if (outputIndex < CLOD_WG_VISIBLE_CLUSTERS_CAPACITY) {
                CLodClusterRunRecord outRecord = (CLodClusterRunRecord)0;
                outRecord.drawRecordIndex = rec.drawRecordIndex;
                outRecord.viewId = rec.viewId;
#if CLOD_PAGE_WALK
                outRecord.groupIdPacked = leafDirectory;
#else
                outRecord.groupIdPacked = PackGroupId(node.range.ownerGroupId, sourceTag);
#endif
                outRecord.clusterIndexAndCount = PackClusterIndexAndCount(meshletBase, chunkCount);
                outRecord.pageAddress = leafPage;
                outRecord.assemblyTransformIndex = rec.assemblyTransformIndex;
                clusterFrontier[outputIndex] = PackPureComputeClusterRunRecord(outRecord);
            }
            else {
                CLodNoteVirtualShadowWorkDropped(1u);
            }
            meshletBase += chunkCount;
            remainingMeshlets -= chunkCount;
            outputOffset++;
        }
        return;
#if !CLOD_PC_LEAF_ONLY
    }

    const float3 lodCheckWorldCenter = mul(float4(nodeLodCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
    const float lodCheckWorldRadius = nodeLodRadiusObjectSpace * lodUniformScale;
    const float nodeErrorOverDistance = ProjectedGeometricError(
        lodCheckWorldCenter,
        lodCheckWorldRadius,
#if CLOD_PAGE_WALK
        CLodSelectionError(node.quadricError, node.measuredError, node.appearanceError, lodCam),
#else
        CLodNodeSelectionError(node.metric, lodCam),
#endif
        lodUniformScale,
        lodCam.viewZ,
        lodCam.zNear,
        lodCameraIsOrtho);
    const bool nodeWantsTraversal =
        forceLodDecision ||
        (
#if !CLOD_PAGE_WALK
            parentAllowsRefine &&
#endif
            nodeErrorOverDistance > lodCam.errorOverDistanceThreshold);

    if (!nodeWantsTraversal) {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
        return;
    }

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if (dirtyPageCullingEnabled) {
        const float3 nodeCullCenterWorld = mul(float4(nodeCullCenterObjectSpace, 1.0f), objectModelMatrix).xyz;
        if (!CLodVirtualShadowBoundsTouchActivePagesInClip(
                nodeCullCenterWorld, nodeRadiusWorld + shadowDisplacementReach, shadowClipmapIndex, deformForTraversal)) {
            WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
            return;
        }
    }
#endif

    bool occlusionCulled = false;
    if (!g_clodUnifiedRt && !deformForTraversal && CLodWorkGraphOcclusionEnabled() && (!cullCamera.isOrtho || CLOD_VSM_OCCLUSION_CULLING)) {
        StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
            ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
        const uint depthMapDescriptorIndex = viewDepthSRVIndices[cullViewId].linearDepthSRVIndex;
        if (depthMapDescriptorIndex != 0) {
            if (replaySource) {
                occlusionCulled = CLodDrawSphereOccluded(
                    instanceData,
                    cullCamera,
                    nodeCenterViewSpace,
                    nodeRadiusWorld,
                    cullUniformScale,
                    depthMapDescriptorIndex,
                    cullCamera.projection);
            } else {
                const row_major matrix prevModelMatrix = ClodComposeAssemblyPrevModel(instanceTransformIndex, rec.assemblyTransformIndex);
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
        if (!replaySource && !g_clodRequestOnly) {
#if CLOD_PAGE_WALK
            ReplayTryAppendNode(rec.drawRecordIndex, rec.viewId, nodeLocalId | CLodWalkMarks(), rec.assemblyTransformIndex);
#else
            ReplayTryAppendNode(rec.drawRecordIndex, rec.viewId, UnpackNodeId(rec.nodeIdPacked), rec.assemblyTransformIndex);
#endif
        }
        return;
    }

#if CLOD_PAGE_WALK
    const uint childCount = min(CLodPageNodeChildCount(node), BVH_MAX_CHILDREN);
    const CLodNodeAddress firstChild = { node.target };
    uint childPage = nodeLocalId & CLOD_PAGE_ADDRESS_MASK;
    if (CLodNodeAddressEntry(firstChild) != nodePageHeader.entry) {
        // Not in: what is behind it is not either, and the clusters that refine into that draw.
        CLodWalkMissing missingHierarchy = (CLodWalkMissing)0;
        const uint directory = CLodEnterPageOwner(nodeLocalId, nodePageHeader);
        if (!CLodEntryUsable(directory, nodePageHeader.owner, CLodNodeAddressEntry(firstChild), walkView, nodeErrorOverDistance, false,
                missingHierarchy)) {
            return;
        }
        childPage = CLodPageInPart(directory, CLodNodeAddressEntry(firstChild));
    }
#else
    const uint childCount = min(node.range.countMinusOne + 1u, BVH_MAX_CHILDREN);
    const uint sourceTag = UnpackSourceTag(rec.nodeIdPacked);
#endif
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_LOOP_NODES, 1u);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_LOOP_SLOTS, childCount);
    uint emittedChildCount = 0u;

    [loop]
    for (uint childIndex = 0; childIndex < childCount; ++childIndex) {
#if CLOD_PAGE_WALK
        const uint childNodeId = CLodNodeName(childPage, CLodNodeAddressBlock(firstChild) + childIndex);
        const CLodPageNode child = CLodLoadPageNode(childNodeId);
        const bool childIsInternal = CLodPageNodeKind(child) == CLOD_PAGE_NODE_INTERNAL;
        const bool childIsPortal = CLodPageNodeKind(child) == CLOD_PAGE_NODE_PORTAL;
        const float4 childBindSphere = child.cullingSphere;
        const float4 childLodSphere = child.lodSphere;
        const float childSelectionError = CLodSelectionError(child.quadricError, child.measuredError, child.appearanceError, lodCam);
#else
        const uint childNodeId = CLodNodeChild(node, childIndex);
        const ClusterLODNode child = CLodLoadNode(childNodeId);
        const bool childIsInternal = child.range.kind == CLOD_NODE_INTERNAL;
        const bool childIsPortal = child.range.kind == CLOD_NODE_PORTAL;
        const float4 childBindSphere = child.metric.cullCenterAndRadius;
        const float4 childLodSphere = child.metric.lodCenterAndRadius;
        const float childSelectionError = CLodNodeSelectionError(child.metric, lodCam);
#endif

        // Reject internal children by their cheap hierarchy LOD bound before
        // doing any visibility-bound work.
        if (!forceLodDecision && childIsInternal) {
            const float3 childWorldCenter = mul(float4(childLodSphere.xyz, 1.0f), objectModelMatrix).xyz;
            const float childLodRadiusWorld = childLodSphere.w * lodUniformScale;
            const float childEOD = ProjectedGeometricError(
                childWorldCenter, childLodRadiusWorld,
                childSelectionError, lodUniformScale,
                lodCam.viewZ, lodCam.zNear,
                lodCameraIsOrtho);
            if (childEOD <= lodCam.errorOverDistanceThreshold) {
                WGTelemetryAdd(WG_COUNTER_CHILD_PREFILTER_LOD_REJECTED, 1);
                continue;
            }
        }

        // A skinned child resolves this same live sphere when it consumes the
        // emitted frontier record. Defer its frustum test to that thread rather
        // than evaluating every animated child twice. Static bind bounds remain
        // cheap enough to prefilter here.
        if (!deformForTraversal) {
            ClodBoundingSphere childCullBounds = { childBindSphere };
            const uint childCullClassification = CLOD_NODE_CULL_STATIC_BIND_POSE;
            CLodTelemetryNodeCullClassification(childCullClassification);
            const float3 childCullCenterOS = childCullBounds.sphere.xyz;
            const float childCullRadiusOS = childCullBounds.sphere.w;
            const float childRadiusWorld = childCullRadiusOS * cullUniformScale;
            if (!g_clodUnifiedRt &&
                CLodWorkGraphFrustumCullingEnabled() &&
                !replaySource &&
                CLodNodeBoundsOutsideFrustum(
                    childCullClassification,
                    childBindSphere,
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
                if (!CLodVirtualShadowBoundsTouchActivePagesInClip(
                        childCullCenterWorld, childRadiusWorld + shadowDisplacementReach, shadowClipmapIndex, deformForTraversal)) {
                    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
                    continue;
                }
            }
#endif
        }

        const bool childIsLeaf = !childIsInternal && !childIsPortal;
        uint outputIndex = 0u;
        if (childIsLeaf) {
            InterlockedAdd(nextLeafCounter[0], 1u, outputIndex);
        }
        else {
            InterlockedAdd(nextCounter[0], 1u, outputIndex);
        }
        if (outputIndex >= CLOD_WG_VISIBLE_CLUSTERS_CAPACITY) {
            CLodNoteVirtualShadowWorkDropped(1u);
            continue;
        }

        TraverseNodeRecord childRecord = (TraverseNodeRecord)0;
        childRecord.drawRecordIndex = rec.drawRecordIndex;
        childRecord.viewId = rec.viewId;
#if CLOD_PAGE_WALK
        childRecord.nodeIdPacked = childNodeId | CLodWalkMarks() | (deformForTraversal ? 0u : CLOD_WALK_BOUNDS_TESTED);
#else
        childRecord.nodeIdPacked =
            PackTraverseNodeId(childNodeId, sourceTag, 1u, deformForTraversal ? 0u : 1u);
#endif
        childRecord.assemblyTransformIndex = rec.assemblyTransformIndex;
        if (childIsLeaf) {
            nextLeafFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(childRecord);
        }
        else {
            nextFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(childRecord);
        }
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS, 1);
        emittedChildCount++;
    }
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_ACTIVE_CHILD_THREADS, emittedChildCount);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_RECORDS_EMITTED, emittedChildCount);
#endif
}

#if CLOD_PC_VOXEL_LEAF_ONLY && CLOD_WG_ENABLE_VOXEL_OUTPUT
// Voxel raster work for the leaves traversal chose and deferred: their clusters are tested by their live bounds here.
[numthreads(64, 1, 1)]
void PureComputeSkinnedVoxelLeavesCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeTraverseNodeRecord> voxelLeaves = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> voxelLeafCount = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 64u);
    if (index >= min(voxelLeafCount[0], CLOD_PC_VOXEL_LEAF_CAPACITY)) {
        return;
    }

    const TraverseNodeRecord rec = UnpackPureComputeTraverseNodeRecord(voxelLeaves[index]);
    const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(rec.drawRecordIndex);
    const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(ClodLoadMeshMetadataIndex(drawRecord));
    const row_major matrix objectModelMatrix =
        ClodComposeAssemblyModel(drawRecord.instanceTransformIndex, rec.assemblyTransformIndex);
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera cullCamera = cameras[rec.viewId];
#if CLOD_PAGE_WALK
    const uint nodeName = rec.nodeIdPacked & CLOD_WALK_NODE_MASK;
    const CLodPageNode node = CLodLoadPageNode(nodeName);
    const uint leafDirectory = CLodEnterPageOwner(nodeName,
        CLodLoadPartPageHeader(CLodPageDescriptorIndex(nodeName), CLodPageByteOffset(nodeName)));
#else
    const ClusterLODNode node = CLodLoadNode(UnpackNodeId(rec.nodeIdPacked));
    const CLodGpuGroup voxelGroup = CLodViewGroup(CLodLoadNodeGroup(node));
#endif

    bool dirtyPageCullingEnabled = false;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // As in traversal: a leaf that is here only because its instance was invalidated draws into every page it covers.
    dirtyPageCullingEnabled =
        CLodWorkGraphShadowDirtyPageCullingEnabled() &&
        CLodVirtualShadowViewUsesDynamicSkinnedCasters(rec.viewId);
#endif
    CLodAppendVoxelRasterWorkForLeaf(
        clodMeshMetadata,
        rec.drawRecordIndex,
        rec.assemblyTransformIndex,
        rec.viewId,
        node,
#if CLOD_PAGE_WALK
        leafDirectory,
#else
        voxelGroup,
#endif
        objectModelMatrix,
        MaxAxisScale_RowVector(objectModelMatrix),
        cullCamera,
        dirtyPageCullingEnabled);
}
#endif

groupshared CLodClusterRunRecord gs_phase2Records[64];
groupshared uint gs_phase2ActiveClusterCount;

[numthreads(64, 1, 1)]
void PureComputeDenseClusterWorkCS(
    const uint3 groupID : SV_GroupID,
    const uint GI : SV_GroupIndex)
{
    StructuredBuffer<PureComputeClusterRunRecord> inputFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> inputCountBuffer = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];

    // As in PureComputeTraverseFrontierCS.
    const uint inputCount = min(inputCountBuffer[0], CLOD_WG_VISIBLE_CLUSTERS_CAPACITY);
    const uint phase2ExpansionFactor =
        PureComputeNormalizePhase2ExpansionFactor(CLOD_PC_PHASE2_EXPANSION_FACTOR);
    const uint recordsPerGroup = 64u / phase2ExpansionFactor;
    const uint groupRecordBase = OrgDispatchLinearGroup(groupID.xy) * recordsPerGroup;
    const uint recordsThisGroup = (groupRecordBase < inputCount)
        ? min(recordsPerGroup, inputCount - groupRecordBase)
        : 0u;

    if (GI < recordsPerGroup) {
        const uint recordIndex = groupRecordBase + GI;
        if (recordIndex < inputCount) {
            gs_phase2Records[GI] = UnpackPureComputeClusterRunRecord(inputFrontier[recordIndex]);
        } else {
            gs_phase2Records[GI] = (CLodClusterRunRecord)0;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const bool telemetryEnabled = CLodWorkGraphTelemetryEnabled();
    if (telemetryEnabled) {
        if (GI == 0u) {
            uint activeClusterCount = 0u;
            [loop]
            for (uint recordIndex = 0u; recordIndex < recordsThisGroup; ++recordIndex) {
                activeClusterCount += UnpackClusterCount(gs_phase2Records[recordIndex].clusterIndexAndCount);
            }
            gs_phase2ActiveClusterCount = activeClusterCount;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint recordSlotInGroup = GI / phase2ExpansionFactor;
    const uint laneInRecord = GI - recordSlotInGroup * phase2ExpansionFactor;
    if (recordSlotInGroup >= recordsThisGroup) {
        return;
    }

    const CLodClusterRunRecord inputBucket = gs_phase2Records[recordSlotInGroup];
    const uint meshletCount = UnpackClusterCount(inputBucket.clusterIndexAndCount);
    if (laneInRecord == 0u && meshletCount > 0u) {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_DENSE_EXPANSION_BUCKETS, 1u);
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_DENSE_CLUSTERS_DISPATCHED, meshletCount);
        if (CLodRunIsReplayed(inputBucket)) {
            WGTelemetryAdd(WG_COUNTER_PHASE2_REPLAY_CLUSTER_BUCKET_RECORDS_CONSUMED, 1u);
        }
    }

    if (laneInRecord >= meshletCount) {
        return;
    }

    CLodClusterRunRecord bucket = inputBucket;
#if CLOD_PAGE_WALK
    CLodTakeWalkMarks(bucket.pageAddress);
    bucket.pageAddress &= CLOD_PAGE_ADDRESS_MASK;
#elif CLOD_UNIFIED_RT
    g_clodRtOnly = (bucket.groupIdPacked & CLOD_PC_RT_ONLY_GROUP_BIT) != 0u;
    bucket.groupIdPacked &= ~CLOD_PC_RT_ONLY_GROUP_BIT;
#endif
    bucket.clusterIndexAndCount =
        PackClusterIndexAndCount(UnpackClusterFirstIndex(inputBucket.clusterIndexAndCount) + laneInRecord, 1u);

    uint swPending = 0u;
    uint reyesPending = 0u;
    const uint telemetryActiveClusterCount = telemetryEnabled ? gs_phase2ActiveClusterCount : 0u;
    ClusterCullBody(bucket, true, false, GI, telemetryActiveClusterCount, 1u, swPending, reyesPending);
}
