#define CLOD_COMPUTE_INCLUDE_ONLY 1

// Only the kernel of the deferred voxel leaves computes voxel clusters' live bounds, so no kernel has two bone loops
// (CLOD_VOXEL_CLUSTER_LIVE_BOUNDS, clodVoxelRasterWork.hlsli).
#ifndef CLOD_PC_VOXEL_LEAF_ONLY
#define CLOD_PC_VOXEL_LEAF_ONLY 0
#endif
#define CLOD_VOXEL_CLUSTER_LIVE_BOUNDS CLOD_PC_VOXEL_LEAF_ONLY
// The occlusion test of each voxel cluster in a camera's culling (CLodVoxelClusterOccluded): how many texels of the depth pyramid its
// rectangle may be wide. More find more clusters and read more texels; the picture is the same. 4 is measured: 16 costs more than it finds. 0: no test.
#ifndef CLOD_VOXEL_CLUSTER_OCCLUSION
#define CLOD_VOXEL_CLUSTER_OCCLUSION 4
#endif
// Phase 2 takes the replayed clusters, of triangles and of voxels, into one list of cluster runs: no more may be put off than fit there.
uint CLodListCapacity(uint list);
#define CLOD_CLUSTER_REPLAY_CAPACITY min(CLOD_MESHLET_REPLAY_CAPACITY, CLodListCapacity(CLOD_LIST_RUNS))
#include "CLodShaders/include/clodClusterCull.hlsli"
#include "CLodShaders/include/clodVoxelRasterWork.hlsli"
#include "CLodShaders/include/clodPageWalk.hlsli"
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
    uint directory;
    uint clusterIndexAndCount;
    uint pageAddress;
    uint assemblyTransformIndex;
};

PureComputeTraverseNodeRecord PackPureComputeTraverseNodeRecord(TraverseNodeRecord record)
{
    PureComputeTraverseNodeRecord packed;
    packed.instanceAndView = (record.drawRecordIndex & 0x003fffffu) | ((record.viewId & 0x3ffu) << 22u);
    packed.nodeIdPacked = record.nodeIdPacked;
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
    packed.directory = record.directory;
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
    record.directory = packed.directory;
    record.clusterIndexAndCount = packed.clusterIndexAndCount;
    record.pageAddress = packed.pageAddress;
    record.assemblyTransformIndex = packed.assemblyTransformIndex;
    return record;
}

// Whether phase 1 may put off voxel clusters to phase 2: the views that test them for occlusion.
#define CLOD_PC_REPLAYS_VOXEL_CLUSTERS (CLOD_WG_ENABLE_VOXEL_OUTPUT && !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW)

uint CLodListCapacity(uint list)
{
    return ((CLOD_PC_LIST_CAPACITIES >> (list * CLOD_LIST_CAPACITY_BITS)) & ((1u << CLOD_LIST_CAPACITY_BITS) - 1u)) * CLOD_LIST_CAPACITY_UNIT;
}

// Tells the host how many entries a list was asked to take. drawnAnyway: what finds no place is not missing on the screen.
void CLodNoteListWanted(uint list, uint wanted, bool drawnAnyway)
{
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    const uint view = CLOD_LIST_VIEW_SHADOW;
#elif CLOD_RT_VIEW
    const uint view = CLOD_LIST_VIEW_RAYS;
#else
    const uint view = CLOD_LIST_VIEW_CAMERA;
#endif
    if (list < CLOD_LIST_KINDS)
    {
        RWStructuredBuffer<uint> demand = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadCounter)];
        const uint first = CLOD_LIST_DEMAND_FIRST + view * CLOD_LIST_DEMAND_STRIDE;
        const uint capacity = CLodListCapacity(list);
        InterlockedMax(demand[first + list], wanted);
        if (!drawnAnyway) {
            InterlockedAdd(demand[first + CLOD_LIST_DROPPED], wanted - min(wanted, capacity));
        }
    }
}

// Records that found no room in a list of the walk, or no level left to walk them: what is below them is missing in this frame.
void CLodNoteTraversalDropped(uint count)
{
    if (count != 0u) {
        RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
        InterlockedAdd(replayState[0].nodeDropped, count);
    }
}

// Indirect arguments for `count` items. None for an empty list: most levels of a walk have few or no records.
uint3 PureComputeDispatchGroups(uint count, uint threadsPerGroup)
{
    return OrgDispatchGroups((count + threadsPerGroup - 1u) / threadsPerGroup);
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
    dispatchArgs[0] = PureComputeDispatchGroups(count, threadsPerGroup);
    CLodNoteListWanted(CLOD_PC_DISPATCH_LIST, counterBuffer[0], CLOD_PC_DISPATCH_LIST == CLOD_LIST_VOXEL_LEAVES);
}

// A level: the arguments for its nodes, and an empty list for those that they lead to.
[numthreads(1, 1, 1)]
void BeginPureComputeLevelCS()
{
    StructuredBuffer<uint> nodeCounter = ResourceDescriptorHeap[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint3> dispatchArgs = ResourceDescriptorHeap[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> nextNodeCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    dispatchArgs[0] = PureComputeDispatchGroups(
        min(nodeCounter[0], max(1u, CLOD_PC_DISPATCH_COUNT_LIMIT)), max(1u, CLOD_PC_DISPATCH_THREADS_PER_GROUP));
    nextNodeCounter[0] = 0u;
    CLodNoteListWanted(CLOD_LIST_NODES, nodeCounter[0], false);
    CLodCountListed(CLOD_LISTED_LEVELS, nodeCounter[0] != 0u ? 1u : 0u);
}

// After the last level: whatever nodes are still listed were cut off.
[numthreads(1, 1, 1)]
void NotePureComputeUnfinishedCS()
{
    StructuredBuffer<uint> nodeCounter = ResourceDescriptorHeap[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX];
    CLodNoteTraversalDropped(nodeCounter[0]);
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
    const uint count = min(rawCount, min(CLodListCapacity(CLOD_PC_REPLAY_SOURCE_INDEX == 0u ? CLOD_LIST_NODES : CLOD_LIST_RUNS), replayCapacity));
    const uint threadsPerGroup = max(1u, CLOD_PC_DISPATCH_THREADS_PER_GROUP);
    dispatchArgs[0] = PureComputeDispatchGroups(count, threadsPerGroup);
    if (CLOD_PC_REPLAY_SOURCE_INDEX != 0u) {
        CLodNoteListWanted(CLOD_LIST_RUNS, min(rawCount, CLOD_MESHLET_REPLAY_CAPACITY), true);
    }
}

[numthreads(64, 1, 1)]
void SeedPureComputeReplayNodesCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<PureComputeTraverseNodeRecord> outFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> outCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

    const uint count = min(replayState[0].nodeWriteCount, min(CLodListCapacity(CLOD_LIST_NODES), CLOD_NODE_REPLAY_CAPACITY));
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
        if ((record.nodeIdPacked & CLOD_PAGE_ADDRESS_MASK) == CLOD_PAGE_NONE)
        {
            CLodAskForPart(clodMeshMetadataIndex, clodMeshMetadata, record.drawRecordIndex, record.viewId);
            return;
        }
    }

    uint outputIndex = 0u;
    InterlockedAdd(outCounter[0], 1u, outputIndex);
    if (outputIndex < CLodListCapacity(CLOD_LIST_NODES))
    {
        outFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(record);
    }
    else
    {
        CLodNoteTraversalDropped(1u);
    }
}

// The replayed clusters, those of triangles from the front of the list of cluster runs and those of voxels from its end
// (PureComputeSkinnedVoxelClustersCS with CLOD_PC_VOXEL_CLUSTERS_FROM_END), a counter each. They cannot meet: together they fit.
// Whatever CLOD_VOXEL_CLUSTER_OCCLUSION is here, so that a reload may change the kernels one after the other.
[numthreads(32, 1, 1)]
void SeedPureComputeReplayClustersCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<PureComputeClusterRunRecord> outFrontier = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> outCounter = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

    const uint count = min(replayState[0].meshletWriteCount, min(CLodListCapacity(CLOD_LIST_RUNS), CLOD_MESHLET_REPLAY_CAPACITY));
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 32u);
#if !CLOD_PC_REPLAYS_VOXEL_CLUSTERS
    if (index == 0u) {
        outCounter[0] = count;
    }
#endif
    if (index >= count) {
        return;
    }

    const uint byteOffset = CLOD_REPLAY_MESHLET_REGION_OFFSET + index * CLOD_MESHLET_REPLAY_STRIDE_BYTES;
    const uint4 head = replayBuffer.Load4(byteOffset);
    const uint2 tail = replayBuffer.Load2(byteOffset + 16u);

    CLodClusterRunRecord record = (CLodClusterRunRecord)0;
    record.drawRecordIndex = head.x;
    record.viewId = head.y;
    record.directory = head.z;
    record.clusterIndexAndCount = head.w;
    record.pageAddress = tail.x;
    record.assemblyTransformIndex = tail.y;
#if CLOD_PC_REPLAYS_VOXEL_CLUSTERS
    RWStructuredBuffer<uint> voxelCounter = ResourceDescriptorHeap[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    const uint ofVoxels = (record.clusterIndexAndCount & CLOD_REPLAYED_VOXEL_CLUSTER) != 0u ? 1u : 0u;
    const uint ofTriangles = 1u - ofVoxels;
    record.clusterIndexAndCount &= ~CLOD_REPLAYED_VOXEL_CLUSTER;
    const uint voxelsBefore = WavePrefixSum(ofVoxels);
    const uint voxelsHere = WaveActiveSum(ofVoxels);
    const uint trianglesBefore = WavePrefixSum(ofTriangles);
    const uint trianglesHere = WaveActiveSum(ofTriangles);
    uint voxelBase = 0u;
    uint triangleBase = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(voxelCounter[0], voxelsHere, voxelBase);
        InterlockedAdd(outCounter[0], trianglesHere, triangleBase);
    }
    voxelBase = WaveReadLaneFirst(voxelBase);
    triangleBase = WaveReadLaneFirst(triangleBase);
    const uint place = ofVoxels != 0u ? CLodListCapacity(CLOD_LIST_RUNS) - 1u - (voxelBase + voxelsBefore) : triangleBase + trianglesBefore;
    outFrontier[place] = PackPureComputeClusterRunRecord(record);
#else
    outFrontier[index] = PackPureComputeClusterRunRecord(record);
#endif
}

#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
// Off screen, only secondary rays see this. Past this distance they rarely reach it, and it costs the same as something close. Shadow
// maps still cover distant shadows.
bool CLodRtOutOfReach(ClodCamera camera, float3 viewSpaceCenter, float worldRadius)
{
    if (length(viewSpaceCenter) - worldRadius <= CLOD_RT_OFFSCREEN_MAX_DISTANCE) {
        return false;
    }
    bool outside = false;
    for (uint planeIndex = 0u; planeIndex < 6u; ++planeIndex) {
        const float4 plane = camera.clippingPlanes[planeIndex].plane;
        outside = outside || dot(plane.xyz, viewSpaceCenter) + plane.w < -worldRadius;
    }
    return outside;
}

// No vector gets longer by the matrix than by this factor. It is the largest scale where the axes stay at right angles.
float CLodRtReach(row_major matrix model)
{
    const float3 x = model[0].xyz;
    const float3 y = model[1].xyz;
    const float3 z = model[2].xyz;
    const float xy = abs(dot(x, y));
    const float xz = abs(dot(x, z));
    const float yz = abs(dot(y, z));
    return sqrt(max(dot(x, x) + xy + xz, max(dot(y, y) + xy + yz, dot(z, z) + xz + yz)));
}

// Whether another instance has the same cut of the part already, and is walked for all of them. first and unwanted name the cut
// (CLodRtTakeCutWithoutTraversal). placement: the instance's transform. False too where there is no room to note it.
bool CLodRtShareCut(uint part, uint first, uint unwanted, uint drawRecordIndex, uint placement)
{
    RWByteAddressBuffer coarse = ResourceDescriptorHeap[CLOD_WG_RT_COARSE_CUT_DESCRIPTOR_INDEX];
    uint record = 0u;
    coarse.InterlockedAdd(0u, 1u, record);
    if (record >= CLOD_RT_COARSE_RECORD_CAPACITY) {
        return false;
    }
    const uint name = CLOD_RT_COARSE_KEY_USED | (first << CLOD_RT_COARSE_KEY_PART_BITS) | part;
    const uint64_t key = (uint64_t(unwanted) << 32u) | uint64_t(name);
    uint slot = name * 0x9E3779B1u ^ unwanted * 0x85EBCA6Bu;
    slot = (slot ^ (slot >> 15u)) * 0xC2B2AE35u;
    slot = (slot ^ (slot >> 16u)) % CLOD_RT_COARSE_TABLE_ENTRIES;
    bool taken = false;
    bool found = false;
    [loop]
    for (uint probe = 0u; probe < CLOD_RT_COARSE_TABLE_PROBES; ++probe) {
        const uint entry = CLOD_RT_COARSE_TABLE_OFFSET + slot * CLOD_RT_COARSE_TABLE_ENTRY_BYTES;
        uint64_t before = 0u;
        coarse.InterlockedCompareExchange64(entry, uint64_t(0u), key, before);
        if (before == uint64_t(0u)) {
            coarse.Store(entry + CLOD_RT_COARSE_TABLE_FIRST_OFFSET, record);
            found = true;
            break;
        }
        if (before == key) {
            found = true;
            taken = true;
            break;
        }
        slot = (slot + 1u) % CLOD_RT_COARSE_TABLE_ENTRIES;
    }
    coarse.Store3(CLOD_RT_COARSE_RECORDS_OFFSET + record * CLOD_RT_COARSE_RECORD_BYTES,
        uint3(drawRecordIndex, placement, found ? slot : CLOD_RT_COARSE_TABLE_ENTRIES));
    return taken;
}

// What rays draw of a part follows from which of its groups have an error above the threshold, and from the pages that are in, which are
// the same for every instance. So instances with the same groups have the same cut: the first is walked as normal, and the others, which
// would only list the same clusters again, take its BLAS. Raster goes on by itself. An instance is a draw, or what a portal of the draw
// places (placement: its transform). The part's groups are sorted by error (CLod::CutGroups). Most are all below or all above what any
// place within the part asks for; those between are asked one by one, as the walk asks them. The cut's name is the first group above the
// threshold and which of the next 32 are not. Where that does not say all, the instance is walked.
bool CLodRtTakeCutWithoutTraversal(
    CLodMeshMetadata metadata, uint meshIndex, uint drawRecordIndex, uint placement, row_major matrix model, uint viewId)
{
    const uint groupCount = metadata.cutGroupCount & ~CLOD_CUT_GROUPS_PARTIAL;
    if (groupCount == 0u || CLOD_CULLING_LIST_COUNTERS == 2 || CLodForcedLevelEnabled(metadata)) {
        return false;
    }
    const ClodCullingCamera lodCam = ClodLoadCullingCamera(CLodResolveLodViewId(viewId));
    // The groups' errors are the quadric ones; a view selecting with error channels traverses.
    if (lodCam.isOrtho != 0u || CLodSelectsWithErrorChannels(lodCam)) {
        return false;
    }
    const float scale = MaxAxisScale_RowVector(model);
    const float reach = CLodRtReach(model);
    // Drawn out askew, a node need not hold what is below it, as the walk moves a sphere's center with the matrix and its radius with the
    // largest scale. It does hold the sphere that is smaller by this, as two centers are at most the part's width apart. So the walk finds
    // each group whose error is above the threshold with the smaller sphere too, and where that is in doubt the instance is walked.
    const float askew = max(reach - scale, 0.0f) * 2.0f * metadata.cutSphere.w;
    const float3 center = mul(float4(metadata.cutSphere.xyz, 1.0f), model).xyz;
    // The walk computes a group's place for itself: it may be off by some steps of the largest number in it.
    ConstantBuffer<ClodFrameConstants> perFrame = ClodFrame();
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const float rounding = CLOD_RT_CUT_ROUNDING * (length(center) + length(cameras[perFrame.mainCameraIndex].positionWorldSpace.xyz)
        + (length(metadata.cutSphere.xyz) + metadata.cutSphere.w) * reach);
    float least = 0.0f;
    float most = 0.0f;
    // A sphere smaller than a point needs CLodRayViewSlack of it to a side: at most 1.5 times the way from the side to a point.
    CLodRayDistances(center, metadata.cutSphere.w * reach + rounding + 1.5f * askew, lodCam.viewZ, lodCam.zNear, least, most);
    const float threshold = lodCam.errorOverDistanceThreshold;
    const float allBelow = threshold * least / scale * (1.0f - CLOD_RT_CUT_ROUNDING);
    const float allAbove = threshold * most / scale * (1.0f + CLOD_RT_CUT_ROUNDING);

    StructuredBuffer<CLodCutGroup> groups = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::CutGroups)];
    uint from = 0u; // the first group that may be above
    uint end = groupCount;
    [loop]
    while (from < end) {
        const uint middle = (from + end) / 2u;
        if (groups[metadata.firstCutGroup + middle].error <= allBelow) {
            from = middle + 1u;
        }
        else {
            end = middle;
        }
    }
    // Groups that are left out have no error above the first one's.
    if (from == 0u && (metadata.cutGroupCount & CLOD_CUT_GROUPS_PARTIAL) != 0u) {
        return false;
    }
    uint first = CLOD_RT_COARSE_NO_GROUP;
    uint unwanted = 0u;
    uint asked = 0u;
    uint at = from;
    [loop]
    for (; at < groupCount; ++at) {
        const CLodCutGroup group = groups[metadata.firstCutGroup + at];
        if (group.error > allAbove) {
            break;
        }
        if (++asked > CLOD_RT_CUT_MOST_ASKED) {
            return false;
        }
        const float3 groupCenter = mul(float4(group.sphere.xyz, 1.0f), model).xyz;
        const float errorOverDistance = CLodRayGeometricError(groupCenter, group.sphere.w * scale, group.error, scale, lodCam.viewZ, lodCam.zNear, false);
        const bool wanted = errorOverDistance > threshold;
        if (wanted && CLodRayGeometricError(groupCenter, group.sphere.w * scale - askew, group.error, scale, lodCam.viewZ, lodCam.zNear, false) <= threshold) {
            return false;
        }
        if (first == CLOD_RT_COARSE_NO_GROUP) {
            first = wanted ? at : first;
        }
        else if (!wanted) {
            if (at - first > 32u) {
                return false;
            }
            unwanted |= 1u << (at - first - 1u);
        }
    }
    if (first == CLOD_RT_COARSE_NO_GROUP) {
        first = at;
    }
    if (first >= groupCount) {
        return false; // nothing to draw
    }
    return CLodRtShareCut(meshIndex, first, unwanted, drawRecordIndex, placement);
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
            viewHasCasterPages = CLodVirtualShadowViewHasSkinnedCasterPages(CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX);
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
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
	const bool objectInvalidatedThisFrame =
		CLodVirtualShadowInstanceInvalidatedThisFrame(drawRecordIndex);
	const bool objectUsesDynamicShadowLayer =
		CLodVirtualShadowViewDeformsMesh(
			CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX, clodMeshMetadata.vertexFlags) ||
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
#if CLOD_ROUTES
    // Raster draws the blended clusters (ClusterCullBody). A mesh with only one material has no others.
    const bool raysLeaveClusters = CLodDrawHasLateRoute(instanceData);
    if (raysLeaveClusters && !CLodTemplateHasPalette(instanceData)) {
        return;
    }
#endif
#elif CLOD_SKIP_RT_COVERED
    if (CLodDrawIsRayTracingCovered(instanceData, clodMeshMetadata) && !CLodDrawMixesRayTracingCoverage(instanceData, clodMeshMetadata)) {
        return;
    }
#endif
#if CLOD_UNIFIED_RT
    g_clodRaysDone = !CLodDrawIsRayTracingCovered(instanceData, clodMeshMetadata);
#endif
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
    else if (CLodRtOutOfReach(camera, viewSpaceCenter, worldRadius)) {
        culled = true;
    }
#endif
    else if (CLodWalkPurposes().raster && CLodWorkGraphFrustumCullingEnabled() &&
        CLodDrawSphereOutsideFrustum(
            instanceData, camera, viewSpaceCenter, worldRadius, MaxAxisScale_RowVector(objectModelMatrix))) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_FRUSTUM, 1);
        g_clodRasterDone = true;
        culled = !CLodWalkPurposes().rays;
    }
#if CLOD_UNIFIED_RT
    if (!culled && !g_clodRaysDone && CLodRtOutOfReach(camera, viewSpaceCenter, worldRadius)) {
        g_clodRaysDone = true;
        culled = g_clodRasterDone;
    }
#endif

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

    // Page 0 when the part is not in: whether to ask for it is decided by the same tests.
    const uint topNodeId =
        CLodNodeName(CLodEnterPart(clodMeshMetadataIndex, clodMeshMetadata.rootPageSlot), CLOD_PAGE_FIRST_NODE_BLOCK);
    const bool partIsIn = (topNodeId & CLOD_PAGE_ADDRESS_MASK) != CLOD_PAGE_NONE;
    bool occlusionCulled = false;
    if (CLodWalkPurposes().raster && CLodWorkGraphOcclusionEnabled() && !camera.isOrtho) {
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
    if (occlusionCulled) {
        WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_REJECTED_OCCLUSION, 1u);
        // Without room to look at it again it is drawn.
        occlusionCulled = ReplayTryAppendNode(
            drawRecordIndex,
            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX,
            topNodeId,
            CLOD_ASSEMBLY_TRANSFORM_SENTINEL);
    }
    if (occlusionCulled) {
        g_clodRasterDone = true;
        if (!CLodWalkPurposes().rays) {
            return;
        }
    }
    if (!partIsIn) {
        if (CLodWalkAsks(CLodWalkPurposes())) {
            CLodAskForPart(clodMeshMetadataIndex, clodMeshMetadata, drawRecordIndex, CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX);
        }
        return;
    }

#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
    if (CLodWalkPurposes().rays &&
#if CLOD_ROUTES && CLOD_RT_VIEW && !CLOD_RT_VIEW_PATH_TRACED
        !raysLeaveClusters && // its cut lacks clusters that another draw of the mesh may have
#endif
        CLodRtTakeCutWithoutTraversal(clodMeshMetadata, clodMeshMetadataIndex, drawRecordIndex, CLOD_ASSEMBLY_TRANSFORM_SENTINEL, objectModelMatrix,
            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX)) {
        g_clodRaysDone = true;
        if (CLOD_RT_VIEW || g_clodRasterDone) {
            return;
        }
    }
#endif

    RWStructuredBuffer<PureComputeTraverseNodeRecord> outFrontier = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> outCounter = ResourceDescriptorHeap[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX];

    uint outputIndex = 0u;
    InterlockedAdd(outCounter[0], 1u, outputIndex);
    if (outputIndex >= CLodListCapacity(CLOD_LIST_NODES)) {
        CLodNoteTraversalDropped(1u);
        return;
    }

    TraverseNodeRecord rootRecord = (TraverseNodeRecord)0;
    rootRecord.viewId = CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX;
    rootRecord.drawRecordIndex = drawRecordIndex;
    rootRecord.nodeIdPacked = topNodeId | CLodWalkMarks(CLodWalkPurposes());
    rootRecord.assemblyTransformIndex = CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
    outFrontier[outputIndex] = PackPureComputeTraverseNodeRecord(rootRecord);

    WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_VISIBLE_THREADS, 1);
    WGTelemetryAdd(WG_COUNTER_OBJECT_CULL_TRAVERSE_RECORDS, 1);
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
    const uint inputCount = min(inputCountBuffer[0], CLodListCapacity(CLOD_PC_LEAF_ONLY ? CLOD_LIST_LEAVES : CLOD_LIST_NODES));
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 64u);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_THREADS, 1);
    CLodTelemetryTraverseWaveLaunch(index < inputCount);
    if (index >= inputCount) {
        return;
    }
    CLodCountListed(CLOD_LISTED_NODES, 1u);

    PureComputeTraverseNodeRecord packedRec = inputFrontier[index];
    CLodTakeWalkMarks(packedRec.nodeIdPacked);
    CLodWalkFor walkedFor = CLodWalkPurposes();
    const TraverseNodeRecord rec = UnpackPureComputeTraverseNodeRecord(packedRec);
    const bool replaySource = CLodWorkGraphIsPhase2();
    const bool nodeBoundsTested = (rec.nodeIdPacked & CLOD_WALK_BOUNDS_TESTED) != 0u;

    const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(rec.drawRecordIndex);
    const uint clodMeshMetadataIndex = ClodLoadMeshMetadataIndex(drawRecord);
    const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(clodMeshMetadataIndex);
    const bool forceLodDecision = CLodForcedLevelEnabled(clodMeshMetadata);
    const ClodMeshTemplate instanceData = ClodLoadMeshTemplate(drawRecord);
    // The previous model is composed where the occlusion tests use it (ClodComposeAssemblyPrevModel): composed here with
    // the model, it was held across the node's traversal (docs/culling-optimization-experiments.md).
    const uint instanceTransformIndex = drawRecord.instanceTransformIndex;
    const bool isSkinned = (clodMeshMetadata.meshFlags & CLOD_MESH_FLAG_NODE_SKINNING) != 0u;
	bool deformForTraversal = isSkinned;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // The record's view is one clip: found once for the node's and its children's page tests.
    const uint shadowClipmapIndex = CLodVirtualShadowClipmapIndexForView(rec.viewId);
	deformForTraversal = isSkinned &&
		CLodVirtualShadowClipDeformsMesh(shadowClipmapIndex, clodMeshMetadata.vertexFlags);
#endif
    const row_major matrix objectModelMatrix = ClodComposeAssemblyModel(instanceTransformIndex, rec.assemblyTransformIndex);
    StructuredBuffer<ClodCamera> cameras =
        ClodHostCameras();
    const uint cullViewId = rec.viewId;
    const uint lodViewId = CLodResolveLodViewId(cullViewId);
    const ClodCamera cullCamera = cameras[cullViewId];
    const ClodCullingCamera lodCam = ClodLoadCullingCamera(lodViewId);
    const bool lodCameraIsOrtho = lodCam.isOrtho != 0u;

    const uint nodeLocalId = rec.nodeIdPacked & CLOD_WALK_NODE_MASK;
    const CLodPageNode node = CLodLoadPageNode(nodeLocalId);
    const CLodPartPageHeader nodePageHeader =
        CLodLoadPartPageHeader(CLodPageDescriptorIndex(nodeLocalId), CLodPageByteOffset(nodeLocalId));
    const bool nodeIsInternal = CLodPageNodeKind(node) == CLOD_PAGE_NODE_INTERNAL;
    const bool nodeIsPortal = CLodPageNodeKind(node) == CLOD_PAGE_NODE_PORTAL;
    const float4 nodeBindSphere = node.cullingSphere;
    const float4 nodeLodSphere = node.lodSphere;
    CLodWalkView walkView;
    walkView.model = objectModelMatrix;
    walkView.scale = MaxAxisScale_RowVector(objectModelMatrix);
    walkView.lodCam = lodCam;
    walkView.drawRecordIndex = rec.drawRecordIndex;
    walkView.viewId = rec.viewId;
    CLodTelemetryTraverseWaveClassification(nodeIsInternal, isSkinned);
#if !CLOD_PC_LEAF_ONLY
    // A portal of a part with bones: only placed parts have both.
    const bool skinnedAssemblyPortal = nodeIsPortal && deformForTraversal;
#endif
    const bool assemblyPortalTraversal = rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL;
    if (assemblyPortalTraversal)
    {
        WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_TRAVERSAL_RECORDS, 1);
    }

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
    const bool nodeCulled =
        walkedFor.raster &&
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
        g_clodRasterDone = true;
        walkedFor.raster = false;
        if (!walkedFor.rays) {
            return;
        }
    }

#if !CLOD_PC_LEAF_ONLY
    if (nodeIsPortal) {
        WGTelemetryAdd(WG_COUNTER_PORTAL_RECORDS, 1);
        if (rec.assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
        {
            WGTelemetryAdd(WG_COUNTER_PART_PORTAL_RECORDS, 1);
        }
        const uint portalDirectory = CLodEnterPageOwner(nodeLocalId, nodePageHeader);
        CLodWalkPortal portal = CLodWalkOpenPortal(node, nodeLocalId, nodePageHeader,
            CLodWalkPageOf(nodeLocalId, nodePageHeader, portalDirectory), skinnedAssemblyPortal, forceLodDecision, walkView);
        if (!portal.open) {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
            return;
        }
#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
        if (portal.openFor.rays && portal.reference != 0u && !forceLodDecision
#if !CLOD_RT_VIEW_PATH_TRACED
            && !CLodDrawMixesRayTracingCoverage(instanceData, clodMeshMetadata) // the placement's own materials and bones say which clusters it has
#endif
        ) {
            const uint part = CLodLoadPartReference(portalDirectory, portal.reference).part;
            const CLodMeshMetadata partMetadata = CLodLoadMeshMetadata(part);
            if (CLodNodeIsPartsTop(portal.nodeName, partMetadata.rootPageSlot) &&
                CLodRtTakeCutWithoutTraversal(partMetadata, part, rec.drawRecordIndex, portal.instanceName,
                    ClodComposeAssemblyModel(instanceTransformIndex, portal.instanceName), rec.viewId)) {
                portal.openFor.rays = false;
                if (!portal.openFor.raster) {
                    return;
                }
            }
        }
#endif
        uint portalIndex = 0u;
        InterlockedAdd(nextCounter[0], 1u, portalIndex);
        if (portalIndex >= CLodListCapacity(CLOD_LIST_NODES)) {
            CLodNoteTraversalDropped(1u);
            return;
        }
        TraverseNodeRecord partRecord = (TraverseNodeRecord)0;
        partRecord.drawRecordIndex = rec.drawRecordIndex;
        partRecord.viewId = rec.viewId;
        partRecord.nodeIdPacked = portal.nodeName | CLodWalkMarks(portal.openFor);
        partRecord.assemblyTransformIndex = portal.instanceName;
        nextFrontier[portalIndex] = PackPureComputeTraverseNodeRecord(partRecord);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS, 1);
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

        const uint leafDirectory = CLodEnterPageOwner(nodeLocalId, nodePageHeader);
        const CLodWalkLeaf leaf = CLodWalkPrepareLeaf(node, nodeLocalId, nodePageHeader,
            CLodWalkPageOf(nodeLocalId, nodePageHeader, leafDirectory), nodeTouchesDirtyPages, forceLodDecision, walkView);
        if (!leaf.draws)
        {
            return;
        }
        const bool assemblyPartVoxelLeaf =
            assemblyPortalTraversal &&
            leaf.isVoxel;
        if (assemblyPartVoxelLeaf)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_VOXEL_LEAF_RECORDS, 1);
        }


        if (leaf.isVoxel)
        {
#if CLOD_WG_ENABLE_VOXEL_OUTPUT
            if (!leaf.drawsFor.raster)
            {
                return;
            }
            if (assemblyPartVoxelLeaf)
            {
                WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_VOXEL_RASTER_WORK_RECORDS, 1);
            }
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
            // Most voxels of a forest are behind others: tested against the last frame's depth, then those that seemed hidden against what
            // the first phase drew. The first test may be wrong either way, so the pose and place of the last frame are not looked up.
            if (CLodWorkGraphOcclusionEnabled() && !cullCamera.isOrtho)
            {
                StructuredBuffer<CLodViewDepthSRVIndex> voxelDepths = ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
                const uint voxelDepth = voxelDepths[cullViewId].linearDepthSRVIndex;
                if (voxelDepth != 0u)
                {
                    // The matrices from the buffer: of cullCamera they would be in registers from the top.
                    const ClodCamera depthCamera = cameras[cullViewId];
                    row_major matrix depthView = depthCamera.prevView;
                    row_major matrix depthProjection = depthCamera.prevUnjitteredProjection;
                    if (replaySource)
                    {
                        depthView = depthCamera.view;
                        depthProjection = depthCamera.projection;
                    }
                    const bool hidden = CLodVoxelLeafOccluded(nodeCullClassification, nodeBindSphere, nodeCullBounds, objectModelMatrix, cullUniformScale,
                        instanceData.displacementBound, depthCamera, voxelDepth, depthView, depthProjection);
                    if (hidden && (replaySource || ReplayTryAppendNode(rec.drawRecordIndex, rec.viewId, nodeLocalId, rec.assemblyTransformIndex)))
                    {
                        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_OCCLUSION, 1);
                        return;
                    }
                }
            }
#endif
            // Clusters that may deform are tested by their live bounds, in PureComputeSkinnedVoxelClustersCS.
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
                if (voxelLeafIndex < CLodListCapacity(CLOD_LIST_VOXEL_LEAVES))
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
                leafDirectory,
                objectModelMatrix,
                lodUniformScale,
                cullCamera,
                dirtyPageCullingEnabled);
#endif
            return;
        }

        const uint leafPage = leaf.page | CLodWalkMarks(leaf.drawsFor);
        const uint leafFirstCluster = CLodPageNodeFirstCluster(node);
        const uint leafClusterCount = CLodPageNodeClusterCount(node);

        if (leafClusterCount == 0u) {
            return;
        }

        WGTelemetryAdd(WG_COUNTER_SEGMENT_EVALUATE_EMIT_BUCKET_THREADS, 1);
        if (assemblyPortalTraversal)
        {
            WGTelemetryAdd(WG_COUNTER_ASSEMBLY_PART_TRIANGLE_BUCKET_RECORDS, 1);
        }

        const uint phase2ExpansionFactor =
            PureComputeNormalizePhase2ExpansionFactor(CLOD_PC_PHASE2_EXPANSION_FACTOR);
        uint meshletBase = leafFirstCluster;
        uint remainingMeshlets = leafClusterCount;
        const uint outputRecordCount =
            (remainingMeshlets + phase2ExpansionFactor - 1u) / phase2ExpansionFactor;
        CLodCountListed(CLOD_LISTED_RUNS, outputRecordCount);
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
            if (outputIndex < CLodListCapacity(CLOD_LIST_RUNS)) {
                CLodClusterRunRecord outRecord = (CLodClusterRunRecord)0;
                outRecord.drawRecordIndex = rec.drawRecordIndex;
                outRecord.viewId = rec.viewId;
                outRecord.directory = leafDirectory;
                outRecord.clusterIndexAndCount = PackClusterIndexAndCount(meshletBase, chunkCount);
                outRecord.pageAddress = leafPage;
                outRecord.assemblyTransformIndex = rec.assemblyTransformIndex;
                clusterFrontier[outputIndex] = PackPureComputeClusterRunRecord(outRecord);
            }
            else {
                CLodNoteTraversalDropped(1u);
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
    const CLodWalkErrors nodeErrors = CLodWalkErrorsOverDistance(
        lodCheckWorldCenter, lodCheckWorldRadius, node.quadricError, node.measuredError, node.appearanceError, walkView, walkedFor);
    if (!forceLodDecision) {
        walkedFor = CLodWalkAbove(nodeErrors, walkView, walkedFor);
    }
    if (!CLodWalkForAny(walkedFor)) {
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
    if (walkedFor.raster && !deformForTraversal && CLodWorkGraphOcclusionEnabled() && (!cullCamera.isOrtho || CLOD_VSM_OCCLUSION_CULLING)) {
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

    if (occlusionCulled && !replaySource) {
        occlusionCulled = ReplayTryAppendNode(rec.drawRecordIndex, rec.viewId, nodeLocalId, rec.assemblyTransformIndex);
    }
    if (occlusionCulled) {
        walkedFor.raster = false;
        if (!walkedFor.rays) {
            return;
        }
    }

    const uint childCount = min(CLodPageNodeChildCount(node), BVH_MAX_CHILDREN);
    const CLodNodeAddress firstChild = { node.target };
    uint childPage = nodeLocalId & CLOD_PAGE_ADDRESS_MASK;
    if (CLodNodeAddressEntry(firstChild) != nodePageHeader.entry) {
        // Not in: what is behind it is not either, and the clusters that refine into that draw. In: used, also when no child is seen.
        CLodWalkMissing missingHierarchy = (CLodWalkMissing)0;
        const uint directory = CLodEnterPageOwner(nodeLocalId, nodePageHeader);
        if (!CLodEntryUsable(directory, nodePageHeader.owner, CLodNodeAddressEntry(firstChild), walkView,
                CLodWalkPriority(nodeErrors), CLodWalkAsks(walkedFor), CLodWalkKeeps(walkedFor), missingHierarchy)) {
            return;
        }
        childPage = CLodPageInPart(directory, CLodNodeAddressEntry(firstChild));
    }
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_LOOP_NODES, 1u);
    WGTelemetryAdd(WG_COUNTER_TRAVERSE_CHILD_LOOP_SLOTS, childCount);
    uint emittedChildCount = 0u;
    const CLodPartPageHeader childPageHeader = CLodLoadPartPageHeader(CLodPageDescriptorIndex(childPage), CLodPageByteOffset(childPage));

    [loop]
    for (uint childIndex = 0; childIndex < childCount; ++childIndex) {
        const uint childNodeId = CLodNodeName(childPage, CLodNodeAddressBlock(firstChild) + childIndex);
        const CLodPageNode child = CLodLoadPageNode(childNodeId);
        const bool childIsInternal = CLodPageNodeKind(child) == CLOD_PAGE_NODE_INTERNAL;
        const bool childIsPortal = CLodPageNodeKind(child) == CLOD_PAGE_NODE_PORTAL;
        const float4 childBindSphere = child.cullingSphere;
        const float4 childLodSphere = child.lodSphere;
        CLodWalkFor childFor = walkedFor;

        // Reject internal children by their cheap hierarchy LOD bound before
        // doing any visibility-bound work.
        if (!forceLodDecision && childIsInternal) {
            const float3 childWorldCenter = mul(float4(childLodSphere.xyz, 1.0f), objectModelMatrix).xyz;
            const float childLodRadiusWorld = childLodSphere.w * lodUniformScale;
            childFor = CLodWalkInBranches(child, childFor);
            const CLodWalkErrors childErrors = CLodWalkErrorsOverDistance(
                childWorldCenter, childLodRadiusWorld, child.quadricError, child.measuredError, child.appearanceError, walkView, childFor);
            childFor = CLodWalkAbove(childErrors, walkView, childFor);
            if (!CLodWalkForAny(childFor)) {
                WGTelemetryAdd(WG_COUNTER_CHILD_PREFILTER_LOD_REJECTED, 1);
                continue;
            }
        }
        // Most leaves and portals of a mesh are of other levels than the view's. Listed, they were nine of ten visits.
        else if (!childIsInternal) {
            childFor = CLodWalkWorthListing(child, childNodeId, childPageHeader, deformForTraversal, forceLodDecision, walkView, childFor);
            if (!CLodWalkForAny(childFor)) {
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
            if (childFor.raster &&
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
                childFor.raster = false;
                if (!childFor.rays) {
                    continue;
                }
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
            CLodCountListed(CLOD_LISTED_LEAVES, 1u);
            InterlockedAdd(nextLeafCounter[0], 1u, outputIndex);
        }
        else {
            InterlockedAdd(nextCounter[0], 1u, outputIndex);
        }
        if (outputIndex >= CLodListCapacity(childIsLeaf ? CLOD_LIST_LEAVES : CLOD_LIST_NODES)) {
            CLodNoteTraversalDropped(1u);
            continue;
        }

        TraverseNodeRecord childRecord = (TraverseNodeRecord)0;
        childRecord.drawRecordIndex = rec.drawRecordIndex;
        childRecord.viewId = rec.viewId;
        childRecord.nodeIdPacked = childNodeId | CLodWalkMarks(childFor) | (deformForTraversal ? 0u : CLOD_WALK_BOUNDS_TESTED);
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
// The clusters of the voxel leaves that traversal deferred, a record each, into the list that the triangles' runs are done with. A leaf's
// clusters are tested by all their bones, up to thousands of them, so that no thread may have a whole leaf.
// Here a record is of one cluster, of the page it names, and `directory` has its material slot. One of no cluster holds the place of a
// cluster whose page is missing.
[numthreads(64, 1, 1)]
void ExpandPureComputeVoxelLeavesCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeTraverseNodeRecord> voxelLeaves = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> voxelLeafCount = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<PureComputeClusterRunRecord> voxelClusters = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> voxelClusterCounter = ResourceDescriptorHeap[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX];
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 64u);
    if (index >= min(voxelLeafCount[0], CLodListCapacity(CLOD_LIST_VOXEL_LEAVES))) {
        return;
    }

    PureComputeTraverseNodeRecord leaf = voxelLeaves[index];
    leaf.nodeIdPacked &= CLOD_WALK_NODE_MASK;
    const CLodPageNode node = CLodLoadPageNode(leaf.nodeIdPacked);
    const uint directory = CLodEnterPageOwner(leaf.nodeIdPacked,
        CLodLoadPartPageHeader(CLodPageDescriptorIndex(leaf.nodeIdPacked), CLodPageByteOffset(leaf.nodeIdPacked)));
    const uint wanted = CLodPageNodeClusterCount(node);

    const uint waveOffset = WavePrefixSum(wanted);
    const uint waveWanted = WaveActiveSum(wanted);
    uint base = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(voxelClusterCounter[0], waveWanted, base);
    }
    base = WaveReadLaneFirst(base) + waveOffset;
    const uint capacity = CLodListCapacity(CLOD_LIST_RUNS);
    const uint written = min(wanted, capacity - min(base, capacity));
    CLodNoteTraversalDropped(wanted - written);

    PureComputeClusterRunRecord record;
    record.instanceAndView = leaf.instanceAndView;
    record.assemblyTransformIndex = leaf.assemblyTransformIndex;
    CLodVoxelLeafWalk walk = CLodBeginVoxelLeaf(node, directory);
    CLodVoxelLeafPage page;
    uint output = 0u;
    [loop]
    while (CLodNextVoxelLeafPage(walk, page)) {
        record.directory = walk.materialSlot;
        record.pageAddress = page.address;
        [loop]
        for (uint i = 0u; i < page.count && output < written; ++i, ++output) {
            record.clusterIndexAndCount = PackClusterIndexAndCount(page.first + i, 1u);
            voxelClusters[base + output] = record;
        }
    }
    CLodEndVoxelLeaf(walk);
    record.directory = 0u;
    record.pageAddress = 0u;
    record.clusterIndexAndCount = 0u;
    [loop]
    for (; output < written; ++output) {
        voxelClusters[base + output] = record;
    }
}

// Voxel raster work for the clusters ExpandPureComputeVoxelLeavesCS listed, each tested by its live bounds. And in phase 2 for those, rigid
// ones too, that phase 1 put off because they seemed hidden: they are at the end of the list (SeedPureComputeReplayClustersCS).
[numthreads(64, 1, 1)]
void PureComputeSkinnedVoxelClustersCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeClusterRunRecord> voxelClusters = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> voxelClusterCount = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
    const uint index = OrgDispatchLinearThread(dispatchThreadID.xy, 64u);
    if (index >= min(voxelClusterCount[0], CLodListCapacity(CLOD_LIST_RUNS))) {
        return;
    }

#if CLOD_PC_REPLAYS_VOXEL_CLUSTERS
    const uint place = CLOD_PC_VOXEL_CLUSTERS_FROM_END != 0u ? CLodListCapacity(CLOD_LIST_RUNS) - 1u - index : index;
    if (CLOD_PC_VOXEL_CLUSTERS_FROM_END != 0u) {
        WGTelemetryAdd(WG_COUNTER_PHASE2_REPLAY_CLUSTER_BUCKET_RECORDS_CONSUMED, 1u);
    }
#else
    const uint place = index;
#endif
    const CLodClusterRunRecord rec = UnpackPureComputeClusterRunRecord(voxelClusters[place]);
    if (UnpackClusterCount(rec.clusterIndexAndCount) == 0u) {
        return;
    }
    const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(rec.drawRecordIndex);
    const CLodMeshMetadata clodMeshMetadata = CLodLoadMeshMetadata(ClodLoadMeshMetadataIndex(drawRecord));
    const row_major matrix objectModelMatrix =
        ClodComposeAssemblyModel(drawRecord.instanceTransformIndex, rec.assemblyTransformIndex);
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera cullCamera = cameras[rec.viewId];

    bool dirtyPageCullingEnabled = false;
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    // As in traversal: a leaf that is here only because its instance was invalidated draws into every page it covers.
    dirtyPageCullingEnabled =
        CLodWorkGraphShadowDirtyPageCullingEnabled() &&
        (CLodVirtualShadowViewDeformsMesh(rec.viewId, clodMeshMetadata.vertexFlags) ||
            !CLodVirtualShadowInstanceInvalidatedThisFrame(rec.drawRecordIndex));
#endif
    CLodAppendVoxelRasterClusterWork(
        clodMeshMetadata,
        rec.drawRecordIndex,
        rec.assemblyTransformIndex,
        rec.viewId,
        rec.pageAddress,
        CLodLoadVoxelPageHeader(CLodPageDescriptorIndex(rec.pageAddress), CLodPageByteOffset(rec.pageAddress)),
        UnpackClusterFirstIndex(rec.clusterIndexAndCount),
        1u,
        rec.directory,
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
    const uint inputCount = min(inputCountBuffer[0], CLodListCapacity(CLOD_LIST_RUNS));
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
    CLodTakeWalkMarks(bucket.pageAddress);
    bucket.pageAddress &= CLOD_PAGE_ADDRESS_MASK;
    bucket.clusterIndexAndCount =
        PackClusterIndexAndCount(UnpackClusterFirstIndex(inputBucket.clusterIndexAndCount) + laneInRecord, 1u);

    uint swPending = 0u;
    uint reyesPending = 0u;
    const uint telemetryActiveClusterCount = telemetryEnabled ? gs_phase2ActiveClusterCount : 0u;
    ClusterCullBody(bucket, true, false, GI, telemetryActiveClusterCount, 1u, swPending, reyesPending);
}
