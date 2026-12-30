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
// The leaves of skinned voxels traversal defers to a kernel of their own (PureComputeSkinnedVoxelLeavesCS), and how many the
// buffer holds. A leaf past that is drawn without its clusters' live bounds tests.
#define CLOD_PC_VOXEL_LEAF_OUTPUT_DESCRIPTOR_INDEX UintRootConstant33
#define CLOD_PC_VOXEL_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX UintRootConstant34
#define CLOD_PC_VOXEL_LEAF_CAPACITY 65536u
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
// 1: the workload is ray tracing only (CLodCullingWorkload::rayTracingOnly; read under CLOD_UNIFIED_RT).
#define CLOD_PC_OBJECT_CULL_RAY_TRACING_ONLY UintRootConstant46

#define CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX UintRootConstant20
#define CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX UintRootConstant21
#define CLOD_PC_DISPATCH_THREADS_PER_GROUP UintRootConstant22
#define CLOD_PC_REPLAY_SOURCE_INDEX UintRootConstant23
#define CLOD_PC_DISPATCH_COUNT_LIMIT UintRootConstant26
#define CLOD_PC_PHASE2_EXPANSION_FACTOR UintRootConstant27
