#ifndef CLOD_CULLING_TELEMETRY_HLSLI
#define CLOD_CULLING_TELEMETRY_HLSLI

// The culling counters (CLodWorkGraphCounterIndex, CLodTelemetry.h) and the helpers that add to them.

#include "CLodShaders/include/clodCullingConfig.hlsli"

static const uint WG_COUNTER_OBJECT_CULL_THREADS = 0;
static const uint WG_COUNTER_OBJECT_CULL_IN_RANGE_THREADS = 1;
static const uint WG_COUNTER_OBJECT_CULL_VISIBLE_THREADS = 2;
static const uint WG_COUNTER_OBJECT_CULL_TRAVERSE_RECORDS = 3;

static const uint WG_COUNTER_TRAVERSE_THREADS = 4;
static const uint WG_COUNTER_TRAVERSE_INTERNAL_NODE_RECORDS = 5;
static const uint WG_COUNTER_TRAVERSE_LEAF_NODE_RECORDS = 6;
static const uint WG_COUNTER_TRAVERSE_CULLED_NODE_RECORDS = 7;
static const uint WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS = 8;
static const uint WG_COUNTER_TRAVERSE_ACTIVE_CHILD_THREADS = 9;
static const uint WG_COUNTER_TRAVERSE_TRAVERSE_RECORDS = 10;

static const uint WG_COUNTER_CLUSTER_CULL_THREADS = 11;
static const uint WG_COUNTER_CLUSTER_CULL_IN_RANGE_THREADS = 12;
static const uint WG_COUNTER_CLUSTER_CULL_WAVES = 13;
static const uint WG_COUNTER_CLUSTER_CULL_ACTIVE_LANES = 14;
static const uint WG_COUNTER_CLUSTER_CULL_SURVIVING_LANES = 15;
static const uint WG_COUNTER_CLUSTER_CULL_ZERO_SURVIVOR_WAVES = 16;
static const uint WG_COUNTER_CLUSTER_CULL_VISIBLE_CLUSTER_WRITES = 17;
static const uint WG_COUNTER_CLUSTER_CULL_BUCKET_RECORDS_DISPATCHED = 71;
static const uint WG_COUNTER_CLUSTER_CULL_DENSE_EXPANSION_BUCKETS = 72;
static const uint WG_COUNTER_CLUSTER_CULL_DENSE_CLUSTERS_DISPATCHED = 73;
static const uint WG_COUNTER_TRAVERSE_VOXEL_LEAF_RECORDS = 74;
static const uint WG_COUNTER_TRAVERSE_VOXEL_REJECTED_BY_ERROR_RECORDS = 75;
static const uint WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_HITS = 76;
static const uint WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_MISSES = 77;
static const uint WG_COUNTER_TRAVERSE_VOXEL_RASTER_WORK_RECORDS = 78;
static const uint WG_COUNTER_TRAVERSE_VOXEL_RASTER_WORK_DROPPED = 79;
static const uint WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_ZERO_PAGE_SLAB = 93u;
static const uint WG_COUNTER_OBJECT_CULL_REJECTED_STALE_GENERATION = 104u;
static const uint WG_COUNTER_VOXEL_RASTER_WORK_GROUPS = 105u;
static const uint WG_COUNTER_VOXEL_RASTER_INVALID_PACKED_CLUSTER = 106u;
static const uint WG_COUNTER_VOXEL_RASTER_SEGMENT_PAGE_MISSES = 107u;
static const uint WG_COUNTER_VOXEL_RASTER_INVALID_CLUSTER = 108u;
static const uint WG_COUNTER_VOXEL_RASTER_INVALID_VOXEL_WIDTH = 109u;
static const uint WG_COUNTER_VOXEL_RASTER_PROJECTION_REJECTED = 110u;
static const uint WG_COUNTER_VOXEL_RASTER_SCISSOR_REJECTED = 111u;
static const uint WG_COUNTER_VOXEL_RASTER_DEPTH_REJECTED = 112u;
static const uint WG_COUNTER_VOXEL_RASTER_DDA_MISSES = 113u;
static const uint WG_COUNTER_VOXEL_RASTER_VISIBILITY_WRITES = 114u;
static const uint WG_COUNTER_VOXEL_RASTER_PROJECTED_PIXELS = 115u;
static const uint WG_COUNTER_VOXEL_RASTER_QUEUED_PIXELS = 116u;
static const uint WG_COUNTER_VOXEL_RASTER_QUEUE_OVERFLOW = 117u;
static const uint WG_COUNTER_VOXEL_RASTER_NON_POSITIVE_DEPTH = 118u;
static const uint WG_COUNTER_VOXEL_RASTER_VISIBILITY_WINS = 119u;
static const uint WG_COUNTER_VOXEL_RASTER_VISIBILITY_LOSSES = 120u;
static const uint WG_COUNTER_VOXEL_OBJECT_CANDIDATES = 121u;
static const uint WG_COUNTER_VOXEL_OBJECT_FRUSTUM_REJECTED = 122u;
static const uint WG_COUNTER_VOXEL_OBJECT_VISIBLE = 123u;
static const uint WG_COUNTER_VOXEL_OBJECT_TRAVERSE_RECORDS = 124u;
static const uint WG_COUNTER_VOXEL_ROOT_INTERNAL_RECORDS = 125u;
static const uint WG_COUNTER_VOXEL_ROOT_LEAF_RECORDS = 126u;
static const uint WG_COUNTER_PORTAL_RECORDS = 127u;
static const uint WG_COUNTER_PART_PORTAL_RECORDS = 128u;
static const uint WG_COUNTER_ASSEMBLY_PART_TRAVERSAL_RECORDS = 146u;
static const uint WG_COUNTER_ASSEMBLY_PART_VOXEL_LEAF_RECORDS = 147u;
static const uint WG_COUNTER_ASSEMBLY_PART_VOXEL_RASTER_WORK_RECORDS = 148u;
static const uint WG_COUNTER_ASSEMBLY_PART_TRIANGLE_BUCKET_RECORDS = 149u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_EVALUATIONS = 150u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_FRUSTUM_REJECTED = 151u;
static const uint WG_COUNTER_NODE_BOUNDS_OVERFLOW_FALLBACKS = 152u;
static const uint WG_COUNTER_NODE_BOUNDS_ASSEMBLY_FALLBACKS = 153u;
static const uint WG_COUNTER_NODE_BOUNDS_INVALID_FALLBACKS = 154u;
static const uint WG_COUNTER_MESHLET_BOUNDS_SKINNED_LIVE_EVALUATIONS = 155u;
static const uint WG_COUNTER_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACKS = 156u;
static const uint WG_COUNTER_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACKS = 157u;
static const uint WG_COUNTER_MESHLET_BOUNDS_SKINNED_FALLBACK_FRUSTUM_REJECTED = 158u;
static const uint WG_COUNTER_TRAVERSE_WAVES = 211u;
static const uint WG_COUNTER_TRAVERSE_ACTIVE_LANES = 212u;
static const uint WG_COUNTER_TRAVERSE_RIGID_LANES = 213u;
static const uint WG_COUNTER_TRAVERSE_SKINNED_LANES = 214u;
static const uint WG_COUNTER_TRAVERSE_INTERNAL_ONLY_WAVES = 215u;
static const uint WG_COUNTER_TRAVERSE_LEAF_ONLY_WAVES = 216u;
static const uint WG_COUNTER_TRAVERSE_MIXED_NODE_TYPE_WAVES = 217u;
static const uint WG_COUNTER_TRAVERSE_RIGID_ONLY_WAVES = 218u;
static const uint WG_COUNTER_TRAVERSE_SKINNED_ONLY_WAVES = 219u;
static const uint WG_COUNTER_TRAVERSE_MIXED_SKINNING_WAVES = 220u;
static const uint WG_COUNTER_TRAVERSE_CHILD_LOOP_NODES = 221u;
static const uint WG_COUNTER_TRAVERSE_CHILD_LOOP_SLOTS = 222u;
static const uint WG_COUNTER_TRAVERSE_CHILD_RECORDS_EMITTED = 223u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT = 224u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_1 = 225u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_2 = 226u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_3_TO_4 = 227u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_5_TO_8 = 228u;
static const uint WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_9_PLUS = 229u;
static const uint WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_HITS = 230u;
static const uint WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_MISSES = 231u;
static const uint WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_INSERTIONS = 232u;
static const uint WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_RACES = 233u;
static const uint WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_PROBE_FAILURES = 234u;
static const uint WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_INELIGIBLE = 236u;
static const uint WG_COUNTER_RECEIVER_SUBPAGE_MESHLET_TESTS = 246u;
static const uint WG_COUNTER_RECEIVER_SUBPAGE_MESHLET_REJECTS = 247u;
// Clusters that asked for a place in the visible cluster list, with those it had no room for.
static const uint WG_COUNTER_VISIBLE_CLUSTERS_WANTED = 260u;
// What the culling walks list, to compare two of them (CLOD_CULLING_LIST_COUNTERS): per phase the counts below, phase 2's after phase 1's.
static const uint WG_COUNTER_CULLING_LISTS = 261u;
// Clusters that asked for a place in the late list, and those of them that it had no room for.
static const uint WG_COUNTER_LATE_CLUSTERS_WANTED = 283u;
static const uint WG_COUNTER_LATE_CLUSTERS_DROPPED = 284u;
static const uint CLOD_LISTED_RASTER_CLUSTERS = 0u; // Each kind of cluster is followed by the sum of its clusters' hashes.
static const uint CLOD_LISTED_VOXEL_CLUSTERS = 2u;
static const uint CLOD_LISTED_RAY_CLUSTERS = 4u;
static const uint CLOD_LISTED_NODES = 6u;
static const uint CLOD_LISTED_LEVELS = 7u;
static const uint CLOD_LISTED_KEPT_PAGES = 8u; // that nothing had marked as used in the frame
static const uint CLOD_LISTED_LEAVES = 9u; // The entries of a phase's leaf and cluster run lists.
static const uint CLOD_LISTED_RUNS = 10u;
static const uint CLOD_LISTED_COUNTERS_PER_PHASE = 11u;
static const uint WG_COUNTER_TRAVERSE_COALESCED_LAUNCHES = 18;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_RECORDS = 19;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_1 = 20;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_2 = 21;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_3 = 22;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_4 = 23;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_5 = 24;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_6 = 25;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_7 = 26;
static const uint WG_COUNTER_TRAVERSE_COALESCED_INPUT_COUNT_8 = 27;

static const uint WG_COUNTER_PHASE1_OCCLUSION_NODE_REPLAY_ENQUEUE_ATTEMPTS = 28;
static const uint WG_COUNTER_PHASE1_OCCLUSION_CLUSTER_REPLAY_ENQUEUE_ATTEMPTS = 29;

static const uint WG_COUNTER_PHASE2_REPLAY_NODE_LAUNCHES = 30;
static const uint WG_COUNTER_PHASE2_REPLAY_NODE_INPUT_RECORDS = 31;
static const uint WG_COUNTER_PHASE2_REPLAY_NODE_RECORDS_EMITTED = 32;

static const uint WG_COUNTER_PHASE2_REPLAY_MESHLET_LAUNCHES = 33;
static const uint WG_COUNTER_PHASE2_REPLAY_MESHLET_INPUT_RECORDS = 34;
static const uint WG_COUNTER_PHASE2_REPLAY_MESHLET_BUCKET_RECORDS_EMITTED = 35;

static const uint WG_COUNTER_PHASE2_REPLAY_TRAVERSE_RECORDS_CONSUMED = 36;
static const uint WG_COUNTER_PHASE2_REPLAY_CLUSTER_BUCKET_RECORDS_CONSUMED = 37;

static const uint WG_COUNTER_SEGMENT_EVALUATE_THREADS = 38;
static const uint WG_COUNTER_SEGMENT_EVALUATE_SEGMENT_RECORDS = 39;
static const uint WG_COUNTER_SEGMENT_EVALUATE_EMIT_BUCKET_THREADS = 40;
static const uint WG_COUNTER_SEGMENT_EVALUATE_REFINED_TRAVERSAL_THREADS = 41;
static const uint WG_COUNTER_SEGMENT_EVALUATE_NON_RESIDENT_REFINED_CHILD_THREADS = 42;
static const uint WG_COUNTER_SEGMENT_EVALUATE_COALESCED_LAUNCHES = 43;
static const uint WG_COUNTER_SEGMENT_EVALUATE_COALESCED_INPUT_RECORDS = 44;

static const uint WG_COUNTER_CLUSTER_CULL_REJECTED_FRUSTUM = 46;
static const uint WG_COUNTER_CLUSTER_CULL_REJECTED_CONDITION2 = 47;
static const uint WG_COUNTER_CLUSTER_CULL_REJECTED_OCCLUSION = 48;
static const uint WG_COUNTER_CLUSTER_CULL_REJECTED_OUT_OF_RANGE = 49;
static const uint WG_COUNTER_CLUSTER_CULL_REJECTED_PAGE_BOUNDS = 50;
static const uint WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES = 51;

static const uint WG_COUNTER_CHILD_PREFILTER_FRUSTUM_CULLED = 52;
static const uint WG_COUNTER_CHILD_PREFILTER_LOD_REJECTED = 53;
static const uint WG_COUNTER_CLUSTER_CULL_SHADOW_CLIPMAP_MISSES = 54;
static const uint WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_REGION_HITS = 55;
static const uint WG_COUNTER_OBJECT_CULL_REJECTED_FRUSTUM = 56;
static const uint WG_COUNTER_OBJECT_CULL_REJECTED_OCCLUSION = 57;
static const uint WG_COUNTER_OBJECT_REPLAY_REJECTED_OCCLUSION = 58;
static const uint WG_COUNTER_STREAM_REQUEST_ATTEMPTS = 59;
static const uint WG_COUNTER_STREAM_REQUEST_RANGE_REJECTS = 60;
static const uint WG_COUNTER_STREAM_RESIDENT_HITS = 61;
static const uint WG_COUNTER_STREAM_REQUEST_APPENDS = 62;
static const uint WG_COUNTER_OBJECT_CULL_INVALID_BOUNDS = 63;
static const uint WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_QUERIES = 64;
static const uint WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_QUERIES_CLIPPED = 65;
static const uint WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_REGION_COARSE_MIP_CHECKS = 66;

static const uint WG_COUNTER_CLASSIFY_CONTRIBUTING = 67;
static const uint WG_COUNTER_CLASSIFY_ROUTED_HW = 68;
static const uint WG_COUNTER_CLASSIFY_ROUTED_SW = 69;
static const uint WG_COUNTER_CLASSIFY_SW_DISABLED = 70;

static const uint COALESCED_INPUT_COUNT_HISTOGRAM_BUCKETS = 8;

void WGTelemetryAdd(uint counterIndex, uint value)
{
    if (!CLodWorkGraphTelemetryEnabled())
    {
        return;
    }

    RWStructuredBuffer<uint> telemetryCounters = ResourceDescriptorHeap[CLOD_WG_TELEMETRY_DESCRIPTOR_INDEX];
    InterlockedAdd(telemetryCounters[counterIndex], value);
}

// 0: not compiled in. 1: count. 2: count, and no instance takes the rays' shortcut, whose instances list the clusters of only one.
#ifndef CLOD_CULLING_LIST_COUNTERS
#define CLOD_CULLING_LIST_COUNTERS 0
#endif

void CLodCountListed(uint counter, uint value)
{
#if CLOD_CULLING_LIST_COUNTERS
    WGTelemetryAdd(WG_COUNTER_CULLING_LISTS + (CLodWorkGraphIsPhase2() ? CLOD_LISTED_COUNTERS_PER_PHASE : 0u) + counter, value);
#endif
}

// The hash depends on the cluster's bounds and on where its instance or placement is, not on addresses or on the order of the list.
void CLodCountListedCluster(uint kind, bool listed, float4 bounds, float3 place)
{
#if CLOD_CULLING_LIST_COUNTERS
    if (!listed)
    {
        return;
    }
    const uint words[7] = { asuint(bounds.x), asuint(bounds.y), asuint(bounds.z), asuint(bounds.w), asuint(place.x), asuint(place.y), asuint(place.z) };
    uint hash = 2166136261u;
    [unroll]
    for (uint i = 0u; i < 7u; ++i)
    {
        hash = (hash ^ words[i]) * 2246822519u;
        hash ^= hash >> 15u;
    }
    hash *= 3266489917u;
    CLodCountListed(kind, 1u);
    CLodCountListed(kind + 1u, hash ^ (hash >> 16u));
#endif
}

void CLodTelemetryTraverseWaveLaunch(bool slotActive)
{
    if (!CLodWorkGraphTelemetryEnabled())
    {
        return;
    }

    const uint activeLanes = WaveActiveCountBits(slotActive);
    if (WaveIsFirstLane())
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_WAVES, 1u);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_ACTIVE_LANES, activeLanes);
    }
}

void CLodTelemetryTraverseWaveClassification(bool isInternal, bool isSkinned)
{
    if (!CLodWorkGraphTelemetryEnabled())
    {
        return;
    }

    const uint internalLanes = WaveActiveCountBits(isInternal);
    const uint leafLanes = WaveActiveCountBits(!isInternal);
    const uint skinnedLanes = WaveActiveCountBits(isSkinned);
    const uint rigidLanes = WaveActiveCountBits(!isSkinned);
    if (WaveIsFirstLane())
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_RIGID_LANES, rigidLanes);
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_SKINNED_LANES, skinnedLanes);
        WGTelemetryAdd(
            internalLanes != 0u && leafLanes != 0u
                ? WG_COUNTER_TRAVERSE_MIXED_NODE_TYPE_WAVES
                : (internalLanes != 0u
                    ? WG_COUNTER_TRAVERSE_INTERNAL_ONLY_WAVES
                    : WG_COUNTER_TRAVERSE_LEAF_ONLY_WAVES),
            1u);
        WGTelemetryAdd(
            rigidLanes != 0u && skinnedLanes != 0u
                ? WG_COUNTER_TRAVERSE_MIXED_SKINNING_WAVES
                : (skinnedLanes != 0u
                    ? WG_COUNTER_TRAVERSE_SKINNED_ONLY_WAVES
                    : WG_COUNTER_TRAVERSE_RIGID_ONLY_WAVES),
            1u);
    }
}

#endif // CLOD_CULLING_TELEMETRY_HLSLI
