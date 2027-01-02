#pragma once

#define CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX UintRootConstant20
#define CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX UintRootConstant21
#define CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX UintRootConstant22
#define CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX UintRootConstant23
#define CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX UintRootConstant24
#define CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX UintRootConstant25
#define CLOD_PC_LEAF_OUTPUT_DESCRIPTOR_INDEX UintRootConstant28
// Not slot 29: the traversal stages emit voxel clusters, which write through
// CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX in that slot.
#define CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX UintRootConstant42
// The leaves of skinned voxels traversal defers to a kernel of their own (PureComputeSkinnedVoxelClustersCS, behind
// ExpandPureComputeVoxelLeavesCS): CLOD_LIST_VOXEL_LEAVES. A leaf past its end is drawn without its clusters' live bounds tests.
#define CLOD_PC_VOXEL_LEAF_OUTPUT_DESCRIPTOR_INDEX UintRootConstant33
#define CLOD_PC_VOXEL_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX UintRootConstant34
// Of PureComputeSkinnedVoxelClustersCS, in views that replay voxel clusters: 1 when its clusters are at the end of the list of cluster
// runs, the first in the last place.
#define CLOD_PC_VOXEL_CLUSTERS_FROM_END UintRootConstant22
#define CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_COUNT UintRootConstant20
#define CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX UintRootConstant21
#define CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_SET_SRV_INDEX UintRootConstant24
#define CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_SRV_INDEX UintRootConstant25
// Slots 0-32 carry shared CLod traversal state. In particular, slot 26 is
// CLOD_WG_FORCED_LEVEL and must survive object-cull setup.
#define CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS UintRootConstant33
#define CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX UintRootConstant34
// Rows owned by the published visibility-generation version; see
// PublishedIndirectState::visibilityGenerationCount.
#define CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_COUNT UintRootConstant41

#define CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX UintRootConstant20
#define CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX UintRootConstant21
#define CLOD_PC_DISPATCH_THREADS_PER_GROUP UintRootConstant22
#define CLOD_PC_REPLAY_SOURCE_INDEX UintRootConstant23
#define CLOD_PC_DISPATCH_COUNT_LIMIT UintRootConstant26
#define CLOD_PC_PHASE2_EXPANSION_FACTOR UintRootConstant27
// Of the kernel that builds a dispatch's arguments: which list is counted, or CLOD_LIST_KINDS for none.
#define CLOD_PC_DISPATCH_LIST UintRootConstant23

// The lists of the traversal and how many entries each holds: for all of them in one constant, in units (CLodListCapacities::Packed).
#define CLOD_PC_LIST_CAPACITIES UintRootConstant46
#define CLOD_LIST_CAPACITY_UNIT 65536u
#define CLOD_LIST_CAPACITY_BITS 8u
#define CLOD_LIST_NODES 0u // of one level
#define CLOD_LIST_LEAVES 1u
#define CLOD_LIST_RUNS 2u // of clusters
#define CLOD_LIST_VOXEL_LEAVES 3u // that deform
#define CLOD_LIST_KINDS 4u

// What a frame wanted of each, whether or not there was room: words in CLod::StreamingLoadCounter behind the count of requests, which the
// streaming readback brings to the host each frame (CLodListDemand.h).
#define CLOD_LIST_DROPPED CLOD_LIST_KINDS // the entries that found no place and are missing on the screen: not of CLOD_LIST_VOXEL_LEAVES
#define CLOD_LIST_DEMAND_STRIDE (CLOD_LIST_KINDS + 1u)
#define CLOD_LIST_VIEW_CAMERA 0u
#define CLOD_LIST_VIEW_SHADOW 1u
#define CLOD_LIST_VIEW_RAYS 2u
#define CLOD_LIST_VIEWS 3u
#define CLOD_LIST_DEMAND_FIRST 1u
#define CLOD_LIST_DEMAND_WORDS (CLOD_LIST_VIEWS * CLOD_LIST_DEMAND_STRIDE)

// Behind them: what the voxel raster (voxelSoftwareRaster.hlsl) did with cubes that cover much of the screen, over all views of a frame
// (CLodVoxelRasterGuard.h).
#define CLOD_VOXEL_GUARD_FIRST (CLOD_LIST_DEMAND_FIRST + CLOD_LIST_DEMAND_WORDS)
#define CLOD_VOXEL_GUARD_REJECTED 0u // cubes with a place that is not a number, or without a volume: not drawn
#define CLOD_VOXEL_GUARD_CUT 1u // cubes that lost pixels, for want of room in the list of tiles
#define CLOD_VOXEL_GUARD_SPLIT 2u // cubes drawn in tiles
#define CLOD_VOXEL_GUARD_RECORDED 3u // the first rejected cubes of a frame, each CLOD_VOXEL_GUARD_RECORD_WORDS words behind this count
#define CLOD_VOXEL_GUARD_RECORDS 4u
#define CLOD_VOXEL_GUARD_RECORD_WORDS 20u // written by VoxelRasterRecordRejected, named in CLodVoxelRasterGuard.cpp
#define CLOD_VOXEL_GUARD_WORDS (CLOD_VOXEL_GUARD_RECORDED + 1u + CLOD_VOXEL_GUARD_RECORDS * CLOD_VOXEL_GUARD_RECORD_WORDS)
#define CLOD_STREAMING_COUNTER_WORDS (CLOD_VOXEL_GUARD_FIRST + CLOD_VOXEL_GUARD_WORDS) // of CLod::StreamingLoadCounter
