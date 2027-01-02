#ifndef CLOD_CULLING_RECORDS_HLSLI
#define CLOD_CULLING_RECORDS_HLSLI

// The records culling passes from stage to stage, how they are packed, and the replay buffer that carries them to phase 2.

#include "CLodShaders/include/clodCullingTelemetry.hlsli"

static const uint TRAVERSE_THREADS_PER_GROUP = 32;
static const uint BVH_MAX_CHILDREN = 8;

static const uint TRAVERSE_RECORDS_PER_GROUP = TRAVERSE_THREADS_PER_GROUP;
static const uint SEGMENT_EVALUATE_THREADS_PER_GROUP = 32;
static const uint SEGMENT_EVALUATE_RECORDS_PER_GROUP = SEGMENT_EVALUATE_THREADS_PER_GROUP;
static const uint MAX_RECORDS_PER_SEGMENT = 8;

// Records
struct ObjectCullRecord
{
    uint viewDataIndex; // One record per view, times...
    uint activeDrawSetIndicesSRVIndex; // One record per draw set
    uint activeDrawCount;
    uint drawRecordVisibilityGenerationSRVIndex;
    uint drawRecordVisibilityGenerationCount;
    uint3 dispatchGrid : SV_DispatchGrid; // Drives dispatch size
};

struct TraverseNodeRecord
{
    uint drawRecordIndex;
    uint nodeIdPacked; // the node's name (CLodNodeName) with its marks (CLOD_WALK_*)
    uint viewId;
    uint assemblyTransformIndex;
};

struct CLodClusterRunRecord
{
    uint drawRecordIndex;
    uint viewId;
    uint directory;             // the part's (CLodDirectoryName)
    uint clusterIndexAndCount;  // [31:16]=count, [15:0]=firstLocalMeshletIndex
    uint pageAddress;           // clodPageAddress.hlsli, with the marks of CLOD_WALK_*
    uint assemblyTransformIndex;
};

void ReplayReserveNodeSlotsWave(
    RWStructuredBuffer<CLodReplayBufferState> replayState,
    uint capacity,
    out uint slot,
    out bool valid)
{
    const uint4 activeMask = WaveActiveBallot(true);
    const uint activeCount = CountBits128(activeMask);
    const uint leaderLane = WaveFirstLaneFromMask(activeMask);
    const uint laneRank = GetLaneRankInGroup(activeMask, WaveGetLaneIndex());

    uint baseSlot = 0;
    if (WaveGetLaneIndex() == leaderLane)
    {
        InterlockedAdd(replayState[0].nodeWriteCount, activeCount, baseSlot);
    }

    baseSlot = WaveReadLaneAt(baseSlot, leaderLane);
    slot = baseSlot + laneRank;
    valid = slot < capacity;

    const uint droppedCount = CountBits128(WaveActiveBallot(!valid));
    if (WaveGetLaneIndex() == leaderLane && droppedCount > 0)
    {
        InterlockedAdd(replayState[0].nodeDropped, droppedCount);
    }
}

void ReplayReserveMeshletSlotsWave(
    RWStructuredBuffer<CLodReplayBufferState> replayState,
    uint capacity,
    out uint slot,
    out bool valid)
{
    const uint4 activeMask = WaveActiveBallot(true);
    const uint activeCount = CountBits128(activeMask);
    const uint leaderLane = WaveFirstLaneFromMask(activeMask);
    const uint laneRank = GetLaneRankInGroup(activeMask, WaveGetLaneIndex());

    uint baseSlot = 0;
    if (WaveGetLaneIndex() == leaderLane)
    {
        InterlockedAdd(replayState[0].meshletWriteCount, activeCount, baseSlot);
    }

    baseSlot = WaveReadLaneAt(baseSlot, leaderLane);
    slot = baseSlot + laneRank;
    valid = slot < capacity;

    const uint droppedCount = CountBits128(WaveActiveBallot(!valid));
    if (WaveGetLaneIndex() == leaderLane && droppedCount > 0)
    {
        InterlockedAdd(replayState[0].meshletDropped, droppedCount);
    }
}

uint PackClusterIndexAndCount(uint firstIndex, uint count)
{
    return (count << 16u) | (firstIndex & 0xFFFFu);
}

uint UnpackClusterFirstIndex(uint packed) { return packed & 0xFFFFu; }
uint UnpackClusterCount(uint packed)      { return packed >> 16u; }

// Write a TraverseNodeRecord directly to the node replay region.
bool ReplayTryAppendNode(uint drawRecordIndex, uint viewId, uint nodeIdPacked, uint assemblyTransformIndex)
{
    WGTelemetryAdd(WG_COUNTER_PHASE1_OCCLUSION_NODE_REPLAY_ENQUEUE_ATTEMPTS, 1);

    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];

    uint slot = 0;
    bool valid = false;
    ReplayReserveNodeSlotsWave(replayState, CLOD_NODE_REPLAY_CAPACITY, slot, valid);

    if (!valid) {
        return false;
    }

    // TraverseNodeRecord layout: drawRecordIndex, nodeIdPacked, viewId, assemblyTransformIndex.
    const uint byteOffset = slot * CLOD_NODE_REPLAY_STRIDE_BYTES;
    replayBuffer.Store4(byteOffset, uint4(drawRecordIndex, nodeIdPacked, viewId, assemblyTransformIndex));
    return true;
}

// How many clusters phase 1 may put off. Those that find no place are drawn.
#ifndef CLOD_CLUSTER_REPLAY_CAPACITY
#define CLOD_CLUSTER_REPLAY_CAPACITY CLOD_MESHLET_REPLAY_CAPACITY
#endif

// In clusterIndexAndCount of a replayed cluster: it is of voxels, and `directory` has its material slot. A run has 64 clusters at most, so
// that no count has this bit. Only pure compute replays such clusters, and its seeding takes the bit away.
#define CLOD_REPLAYED_VOXEL_CLUSTER 0x80000000u

// Write a CLodClusterRunRecord directly to the meshlet replay region.
bool ReplayTryAppendMeshlet(uint drawRecordIndex, uint viewId, uint directory, uint localMeshletIndex,
                            uint pageAddress, uint assemblyTransformIndex)
{
    WGTelemetryAdd(WG_COUNTER_PHASE1_OCCLUSION_CLUSTER_REPLAY_ENQUEUE_ATTEMPTS, 1);

    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];

    uint slot = 0;
    bool valid = false;
    ReplayReserveMeshletSlotsWave(replayState, CLOD_CLUSTER_REPLAY_CAPACITY, slot, valid);

    if (!valid) {
        return false;
    }

    // CLodClusterRunRecord layout: drawRecordIndex, viewId, directory,
    // clusterIndexAndCount, pageAddress, assemblyTransformIndex. This is also the work-graph node-record ABI.
    const uint byteOffset = CLOD_REPLAY_MESHLET_REGION_OFFSET + slot * CLOD_MESHLET_REPLAY_STRIDE_BYTES;
    replayBuffer.Store4(byteOffset,       uint4(drawRecordIndex, viewId,
                                                directory,
                                                PackClusterIndexAndCount(localMeshletIndex, 1u)));
    replayBuffer.Store2(byteOffset + 16u, uint2(pageAddress, assemblyTransformIndex));
    return true;
}

// The same for a voxel cluster. Called from loops whose lanes go their own ways, so each takes its place by itself.
bool ReplayTryAppendVoxelCluster(uint drawRecordIndex, uint viewId, uint materialSlot, uint pageLocalClusterIndex,
                                 uint pageAddress, uint assemblyTransformIndex)
{
    WGTelemetryAdd(WG_COUNTER_PHASE1_OCCLUSION_CLUSTER_REPLAY_ENQUEUE_ATTEMPTS, 1);

    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    uint slot = 0u;
    InterlockedAdd(replayState[0].meshletWriteCount, 1u, slot);
    if (slot >= CLOD_CLUSTER_REPLAY_CAPACITY) {
        InterlockedAdd(replayState[0].meshletDropped, 1u);
        return false;
    }
    const uint byteOffset = CLOD_REPLAY_MESHLET_REGION_OFFSET + slot * CLOD_MESHLET_REPLAY_STRIDE_BYTES;
    replayBuffer.Store4(byteOffset, uint4(drawRecordIndex, viewId, materialSlot,
                                          PackClusterIndexAndCount(pageLocalClusterIndex, 1u) | CLOD_REPLAYED_VOXEL_CLUSTER));
    replayBuffer.Store2(byteOffset + 16u, uint2(pageAddress, assemblyTransformIndex));
    return true;
}

#if CLOD_WG_ENABLE_REYES_VISIBILITY
void ReplayStoreReyesSplitEntry(RWByteAddressBuffer replayBuffer, uint byteOffset, CLodReyesSplitQueueEntry entry)
{
    replayBuffer.Store4(byteOffset + 0u, uint4(
        entry.visibleClusterIndex,
        entry.instanceID,
        entry.localMeshletIndex,
        entry.materialIndex));
    replayBuffer.Store4(byteOffset + 16u, uint4(
        entry.viewID,
        entry.splitLevel,
        entry.quantizedTessFactor,
        entry.flags));
    replayBuffer.Store4(byteOffset + 32u, uint4(
        entry.sourcePrimitiveAndSplitConfig,
        asuint(entry.domainVertex0UV.x),
        asuint(entry.domainVertex0UV.y),
        asuint(entry.domainVertex1UV.x)));
    replayBuffer.Store3(byteOffset + 48u, uint3(
        asuint(entry.domainVertex1UV.y),
        asuint(entry.domainVertex2UV.x),
        asuint(entry.domainVertex2UV.y)));
}

void ReplayStoreReyesDiceEntry(RWByteAddressBuffer replayBuffer, uint byteOffset, CLodReyesDiceQueueEntry entry)
{
    replayBuffer.Store4(byteOffset + 0u, uint4(
        entry.visibleClusterIndex,
        entry.instanceID,
        entry.localMeshletIndex,
        entry.materialIndex));
    replayBuffer.Store4(byteOffset + 16u, uint4(
        entry.viewID,
        entry.splitLevel,
        entry.quantizedTessFactor,
        entry.flags));
    replayBuffer.Store4(byteOffset + 32u, uint4(
        entry.sourcePrimitiveAndSplitConfig,
        asuint(entry.domainVertex0UV.x),
        asuint(entry.domainVertex0UV.y),
        asuint(entry.domainVertex1UV.x)));
    replayBuffer.Store4(byteOffset + 48u, uint4(
        asuint(entry.domainVertex1UV.y),
        asuint(entry.domainVertex2UV.x),
        asuint(entry.domainVertex2UV.y),
        entry.tessTableConfigIndex));
    replayBuffer.Store(byteOffset + 64u, entry.reserved);
}

bool ReplayTryAppendReyesSplit(CLodReyesSplitQueueEntry entry)
{
    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer = ResourceDescriptorHeap[CLOD_WG_REYES_TELEMETRY_DESCRIPTOR_INDEX];

    uint slot = 0u;
    InterlockedAdd(replayState[0].reyesSplitWriteCount, 1u, slot);
    if (slot >= CLOD_REYES_SPLIT_REPLAY_CAPACITY) {
        InterlockedAdd(replayState[0].reyesSplitDropped, 1u);
        InterlockedAdd(telemetryBuffer[0].replaySplitQueueOverflowCount, 1u);
        return false;
    }

    const uint byteOffset = CLOD_REPLAY_REYES_SPLIT_REGION_OFFSET + slot * CLOD_REYES_SPLIT_REPLAY_STRIDE_BYTES;
    ReplayStoreReyesSplitEntry(replayBuffer, byteOffset, entry);
    InterlockedAdd(telemetryBuffer[0].splitOcclusionDeferCount, 1u);
    return true;
}

bool ReplayTryAppendReyesDice(CLodReyesDiceQueueEntry entry)
{
    RWByteAddressBuffer replayBuffer = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodReyesTelemetry> telemetryBuffer = ResourceDescriptorHeap[CLOD_WG_REYES_TELEMETRY_DESCRIPTOR_INDEX];

    uint slot = 0u;
    InterlockedAdd(replayState[0].reyesDiceWriteCount, 1u, slot);
    if (slot >= CLOD_REYES_DICE_REPLAY_CAPACITY) {
        InterlockedAdd(replayState[0].reyesDiceDropped, 1u);
        InterlockedAdd(telemetryBuffer[0].replayDiceQueueOverflowCount, 1u);
        return false;
    }

    const uint byteOffset = CLOD_REPLAY_REYES_DICE_REGION_OFFSET + slot * CLOD_REYES_DICE_REPLAY_STRIDE_BYTES;
    ReplayStoreReyesDiceEntry(replayBuffer, byteOffset, entry);
    InterlockedAdd(telemetryBuffer[0].diceOcclusionDeferCount, 1u);
    return true;
}
#endif

#endif // CLOD_CULLING_RECORDS_HLSLI
