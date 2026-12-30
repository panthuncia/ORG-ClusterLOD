#ifndef CLOD_STRUCTS_HLSLI
#define CLOD_STRUCTS_HLSLI

// The page records, their constants, loaders and bit fields.
#include "CLodShaders/include/generated/clodPageLayout.hlsli"
#include "CLodShaders/include/clodPageAddress.hlsli"

struct CLodMeshMetadata
{
    uint groupsBase;
    uint segmentsBase;
    uint lodNodesBase;
    uint topNode; // global node index to start traversal from
    uint groupChunkTableBase;
    uint groupChunkTableCount;
    uint pageMapBase; // global offset into GroupPageMap buffer for this mesh
    uint lodLevelInfoBase;
    uint lodLevelCount;
    uint maxDepth;
    uint assemblyTransformBase;
    uint assemblyTransformCount;
    uint assemblyInstanceBase;
    uint assemblyInstanceCount;
    uint nodeSkinningInfoBase;
    uint nodeSkinningInfoCount;
    uint nodeBoneIndexBase;
    uint nodeBoneIndexCount;
    uint nodeBoneLimit;
    uint meshIdentityLo;
    uint meshIdentityHi;
    uint materialSlotCount; // >1: descriptors store a material slot (word 15)
    float4 coarseCutSphere; // Object space, enclosing every group.
    float coarseCutRefineError; // Largest error of any group finer than the coarsest level; negative if there are none.
    float coarseCutMinError; // Smallest error of a coarsest level group.
    uint vertexFlags; // the host's vertex layout flags (VERTEX_*), as the mesh's pages and skinning take them
    uint meshFlags; // CLOD_MESH_FLAG_*
    uint vertexByteSize; // the host's vertex stride
    uint numVertices; // the host mesh's vertex count
    uint rootPageSlot; // the part's row of CLod::RootPages + 1; 0: it has no pages
    uint3 pad0;
};

static const uint CLOD_MESH_FLAG_PART_PORTAL_ROOT = 1u << 0;

struct ClusterLODNodeSkinningInfo
{
    uint boneListOffset;
    uint boneCountAndFlags;
};

static const uint CLOD_NODE_SKINNING_FLAG_OVERFLOW = 1u << 0;
static const uint CLOD_NODE_SKINNING_FLAG_COARSE_FALLBACK = 1u << 1;
static const uint CLOD_NODE_SKINNING_FLAG_STATIC_PARTS = 1u << 2; // beside the listed bones, geometry that stays in the bind pose
static const uint CLOD_NODE_BONE_LIMIT_HARD_MAX = 64u;
uint CLodNodeBoneCount(ClusterLODNodeSkinningInfo info) { return info.boneCountAndFlags & 0xFFFFu; }
uint CLodNodeSkinningFlags(ClusterLODNodeSkinningInfo info) { return info.boneCountAndFlags >> 16u; }

struct CLodHierarchyLevelInfo
{
    uint topNode;
    uint nodeRangeOffset;
    uint nodeRangeCount;
    uint pad0;
};

CLodClusterPagePrefix CLodLoadClusterPagePrefix(uint slabDescriptorIndex, uint pageByteOffset)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodClusterPagePrefix_Load(slab, pageByteOffset);
}

CLodClusterCullHeader CLodMeshletCullHeader(CLodMeshletDescriptor desc)
{
    CLodClusterCullHeader header;
    header.bounds = desc.bounds;
    header.payloadBase = desc.positionByteOffset;
    header.primitiveCountAndRefinedGroup = desc.triangleCountAndRefinedGroup;
    header.boneListOffset = desc.boneListOffset;
    header.kindFlagsAndBoneCount = desc.kindFlagsAndBoneCount;
    return header;
}

float3 CLodLoadPagePosition(
    ByteAddressBuffer slab,
    uint positionFormat,
    uint positionStreamBase,
    uint positionByteOffset,
    uint meshletLocalVertex)
{
    if (positionFormat != CLOD_POSITION_FORMAT_FLOAT3)
    {
        return float3(0.0f, 0.0f, 0.0f);
    }

    const uint addr = positionStreamBase + positionByteOffset + meshletLocalVertex * CLOD_POSITION_FORMAT_FLOAT3_STRIDE_BYTES;
    return asfloat(slab.Load3(addr));
}

// Runtime-filled entry: maps group-local page index to where the page is in the pool.
struct GroupPageMapEntry
{
    uint pageAddress; // clodPageAddress.hlsli; CLOD_PAGE_NONE: not mapped
    uint state;       // CLOD_PAGE_MAP_UNLOADABLE, else 0
    uint ownerMeshMetadataIndex;
    uint ownerPageMapBase;
};
// GroupPageMapEntry::state of the first, unmapped entry of a group that streaming gave up loading (ClusterLODShaderTypes.h).
static const uint CLOD_PAGE_MAP_UNLOADABLE = 0xFFFFFFFFu;
// A word of a part's directory (in its root page, one for each entry): the address of a page that can be read, this for one that cannot be
// loaded, or CLOD_PAGE_NONE (ClusterLODShaderTypes.h has the same value). Entry 0 has none: the part record says where the root page is.
static const uint CLOD_DIRECTORY_UNLOADABLE = 0x80000000u;

struct CLodStreamingRequest
{
    uint page; // CLodPageName
    uint drawRecordIndex;
    uint reserved; // zero
    uint viewId; // low 16 bits: viewId, high 16 bits: quantized priority
};

struct CLodStreamingRuntimeState
{
    uint activeGroupScanCount;
    uint useRestart; // CLOD_USE_REPORT_RESTART
    uint activeGroupsBitsetWordCount;
    uint pad2;
};
struct ClodBounds
{
    float4 centerAndRadius; // xyz = center, w = radius
    float error; // simplification error in mesh space
};

struct ClusterLODGroupSegment
{
    int refinedGroup; // -1 => terminal meshlets bucket
    uint firstMeshletInPage; // page-local start meshlet index
    uint meshletCount;
    uint pageIndex; // mesh-local page-map index
};

// Runtime/CLodGpuTypes.h has the same layout. The builder's record (ClusterLODGroup) is another one.
struct CLodGpuGroup
{
    ClodBounds bounds; // center/radius/error

    uint firstMeshlet;
    uint meshletCount;
    uint entryAndDepth; // [0-15] the entry of the group's first page in its part (CLodGroupEntry), 0 too for a group without pages; [16-31] its depth

    uint partIndex; // the CLodMeshMetadata row of the part that owns this group
    // The group's measured geometric error channel, mesh units: bounds.error when the part has no error channels. See CLodGroupSelectionError and docs/clod-simplification-validation.md, "Stage 3".
    float measuredGeometricError;
    uint firstSegment;
    uint segmentCount;

    // The group's appearance error channel, mesh units: 0 when the part has no error channels.
    float appearanceError;
    uint flags;
    uint pageMapBase; // first page map entry owned by this group
    uint pageCount;   // number of group-owned page-map slots / streamable pages
    int parentGroupId; // the parent group (-1 at the top of the part)
    float maxParentError; // max error of any parent group that refines into this group
    float representationError; // voxel payload quality/diagnostic error; builder uses it to derive cut boundaries
    int branchGroupId; // shared group of a forked DAG: its voxel-branch shadow record, or -1
};

struct ClusterLODNodeRange
{
    uint kind; // CLOD_NODE_*
    uint indexOrOffset; // voxel leaf: group-local section index; segment-leaf: mesh-local segment index
                         // internal: childOffset (relative to lodNodesBase)
    uint countMinusOne; // internal: childCountMinusOne; leaf: refinedGroup+1, or 0 for terminal, and further segments (CLodLeafRefinedGroup)
    uint ownerGroupId;  // leaf: global group index (for page resolution + streaming)
};

struct ClusterLODTraversalMetric
{
    float4 cullCenterAndRadius; // xyz center (mesh space), w radius (mesh space)
    float4 lodCenterAndRadius; // xyz center (mesh space), w radius (mesh space)
    float maxQuadricError; // mesh-space conservative error bound for this subtree/leaf
    // Error channels (docs/clod-simplification-validation.md, "Stage 3"): the subtree's largest measured geometric and appearance
    // errors, mesh units. Without channels the upload sets them to maxQuadricError and 0. See CLodNodeSelectionError.
    float maxMeasuredGeometricError;
    float maxAppearanceError;
    uint channelFlags;
};

struct ClusterLODNode
{
    ClusterLODNodeRange range;
    ClusterLODTraversalMetric metric;
};

static const uint CLOD_NODE_INTERNAL = 0u;
static const uint CLOD_NODE_VOXEL_LEAF = 1u;
static const uint CLOD_NODE_SEGMENT_LEAF = 2u;
static const uint CLOD_NODE_PORTAL = 3u;
static const uint CLOD_ASSEMBLY_TRANSFORM_SENTINEL = 0xFFFFFFFFu;
static const uint CLOD_ASSEMBLY_BONE_REMAP_SENTINEL = 0xFFFFFFFFu;
static const uint CLOD_ASSEMBLY_MAX_STACK_DEPTH = 8u;
static const uint CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL = 1u << 31;

struct ClusterLODAssemblyTransform
{
    float4 row0;
    float4 row1;
    float4 row2;
};

struct ClusterLODAssemblyInstance
{
    uint targetNode;
    uint transformIndex;
    uint flags;
    uint stackDepth;
};

// What a placement gives the part an assembly transform places (CLodAssemblyPlacement).
struct CLodAssemblyPlacement
{
    uint materialBase; // first palette row of the part
    uint boneRemapBase; // into CLod::AssemblyBoneRemapIndices
    uint boneRemapCount; // 0: the part's joints are the draw's
    uint reserved;
};

struct CLodRuntimeAssemblyTransform
{
    float4 modelRow0;
    float4 modelRow1;
    float4 modelRow2;
    float4 prevModelRow0;
    float4 prevModelRow1;
    float4 prevModelRow2;
};

static const uint CLOD_GROUP_FLAG_IS_VOXEL = 1u << 0;
static const uint CLOD_GROUP_FLAG_HAS_PORTALS = 1u << 1; // ClusterLODShaderTypes.h
static const uint CLOD_GROUP_FLAG_USED_WITH_NEXT = 1u << 3;
static const uint CLOD_GROUP_FLAG_NO_STAND_IN = 1u << 12;
// Forked DAGs (ClusterLODShaderTypes.h): branch-only groups, and the voxel-branch boundary records of shared groups.
static const uint CLOD_GROUP_FLAG_BRANCH_TRIANGLE = 1u << 4;
static const uint CLOD_GROUP_FLAG_BRANCH_VOXEL = 1u << 5;
static const uint CLOD_GROUP_FLAG_BRANCH_SHADOW = 1u << 6;
// Bits 7-8, 9-10 and 11 hold build diagnostics no shader reads (CLOD_GROUP_SIMPLIFY_METHOD_*, CLOD_GROUP_SIMPLIFY_VALIDATION_*,
// CLOD_GROUP_FLAG_SIMPLIFY_REPLACED, ClusterLODShaderTypes.h).
static const uint CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT = 16u; // a voxel group's material slot (ClusterLODShaderTypes.h)

uint3 CLodVoxelDecodeCubeCoord(uint packedCoord)
{
    return uint3(
        packedCoord & 0x3FFu,
        (packedCoord >> 10u) & 0x3FFu,
        (packedCoord >> 20u) & 0x3FFu);
}

struct CLodVoxelRasterQueueDescriptors
{
    uint rigidWorkRecordsUAVDescriptorIndex;
    uint rigidWorkRecordCounterUAVDescriptorIndex;
    uint skinnedWorkRecordsUAVDescriptorIndex;
    uint skinnedWorkRecordCounterUAVDescriptorIndex;
    uint workRecordCapacity;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct CLodVoxelRasterWorkRecord
{
    uint visibleClusterIndex;
    uint drawRecordIndex;
    uint viewId;
    uint assemblyTransformIndex;
    uint skinningInstanceSlot;
    uint slabDescriptorIndex;
    uint slabByteOffset;
    uint cubeRecordsOffset;
    uint firstCube;
    uint cubeCount;
    float4 aabbMinAndVoxelWidth;
};

struct CLodVoxelRasterDispatchCommand
{
    uint dispatchX;
    uint dispatchY;
    uint dispatchZ;
};

CLodVoxelPageHeader CLodLoadVoxelPageHeader(uint slabDescriptorIndex, uint pageByteOffset)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodVoxelPageHeader_Load(slab, pageByteOffset);
}

CLodVoxelClusterRecord CLodLoadVoxelClusterFromPage(uint slabDescriptorIndex, uint pageByteOffset, uint descriptorOffset, uint pageLocalClusterIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodVoxelClusterRecord_Load(slab, pageByteOffset + descriptorOffset + pageLocalClusterIndex * CLOD_VOXEL_CLUSTER_RECORD_STRIDE);
}

CLodVoxelCubeRecord CLodLoadVoxelCubeFromPage(uint slabDescriptorIndex, uint pageByteOffset, uint cubeRecordsOffset, uint pageLocalCubeIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodVoxelCubeRecord_Load(slab, pageByteOffset + cubeRecordsOffset + pageLocalCubeIndex * CLOD_VOXEL_CUBE_RECORD_STRIDE);
}

bool CLodVoxelClusterHasSkinnedCubes(CLodVoxelClusterRecord cluster)
{
    return (CLodVoxelClusterFlags(cluster) & CLOD_CLUSTER_CULL_FLAG_ANIMATED) != 0u;
}

CLodClusterCullHeader CLodVoxelCullHeader(CLodVoxelClusterRecord cluster)
{
    CLodClusterCullHeader header;
    header.bounds = cluster.bounds;
    header.payloadBase = cluster.firstCube;
    header.primitiveCountAndRefinedGroup =
        (cluster.cubeCount & 0xFFFFu) | ((uint(cluster.refinedGroup + 1) & 0xFFFFu) << 16u);
    header.boneListOffset = cluster.boneListOffset;
    header.kindFlagsAndBoneCount = cluster.kindFlagsAndBoneCount;
    return header;
}

CLodVoxelAttributeSample CLodLoadVoxelAttributeSampleFromPage(CLodPagePlace page, CLodVoxelPageHeader pageHeader, CLodVoxelCubeRecord cube, uint localCellIndex)
{
    CLodVoxelAttributeSample sample;
    sample.sggxAxisAndSigmas = float4(0.0f, 0.0f, 1.0e-4f, 0.5f);
    sample.opacity = 0.0f;
    sample.uv = float2(0.0f, 0.0f);

    if (localCellIndex >= 64u)
    {
        return sample;
    }

    const uint localCellBit = localCellIndex < 32u
        ? (1u << localCellIndex)
        : (1u << (localCellIndex - 32u));
    const bool occupied = localCellIndex < 32u
        ? ((cube.occupancyMask.x & localCellBit) != 0u)
        : ((cube.occupancyMask.y & localCellBit) != 0u);
    if (!occupied)
    {
        return sample;
    }

    uint localAttributeIndex = localCellIndex;
    if (pageHeader.attributeSamplesPerCube == CLOD_VOXEL_ATTRIBUTE_SAMPLES_COMPACT)
    {
        const uint lowerMask = localCellIndex < 32u
            ? (localCellIndex == 0u ? 0u : ((1u << localCellIndex) - 1u))
            : 0xFFFFFFFFu;
        const uint upperMask = localCellIndex < 32u
            ? 0u
            : ((localCellIndex - 32u) == 0u ? 0u : ((1u << (localCellIndex - 32u)) - 1u));
        localAttributeIndex = countbits(cube.occupancyMask.x & lowerMask) +
            countbits(cube.occupancyMask.y & upperMask);
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(page.slabDescriptorIndex)];
    const uint attributeIndex = cube.firstAttribute + localAttributeIndex;
    const uint attributeStride = pageHeader.attributeSampleStride != 0u ? pageHeader.attributeSampleStride : CLOD_VOXEL_ATTRIBUTE_SAMPLE_STRIDE;
    const uint addr = page.slabByteOffset + pageHeader.attributeSamplesOffset + attributeIndex * attributeStride;
    return CLodVoxelAttributeSample_Load(slab, addr);
}

// Replay buffer: one physical buffer split into independently sized regions.
// Node/meshlet replay are always present; Reyes split/dice replay are consumed by the WG Reyes experiment.
static const uint CLOD_REPLAY_NODE_REGION_SIZE_BYTES     = 8u * 1024u * 1024u;
static const uint CLOD_REPLAY_MESHLET_REGION_SIZE_BYTES  = 36u * 1024u * 1024u;
static const uint CLOD_REPLAY_REYES_SPLIT_REGION_SIZE_BYTES = 8u * 1024u * 1024u;
static const uint CLOD_REPLAY_REYES_DICE_REGION_SIZE_BYTES  = 8u * 1024u * 1024u;
static const uint CLOD_REPLAY_MESHLET_REGION_OFFSET      = CLOD_REPLAY_NODE_REGION_SIZE_BYTES;
static const uint CLOD_REPLAY_REYES_SPLIT_REGION_OFFSET  =
    CLOD_REPLAY_MESHLET_REGION_OFFSET + CLOD_REPLAY_MESHLET_REGION_SIZE_BYTES;
static const uint CLOD_REPLAY_REYES_DICE_REGION_OFFSET   =
    CLOD_REPLAY_REYES_SPLIT_REGION_OFFSET + CLOD_REPLAY_REYES_SPLIT_REGION_SIZE_BYTES;
static const uint CLOD_REPLAY_BUFFER_SIZE_BYTES =
    CLOD_REPLAY_REYES_DICE_REGION_OFFSET + CLOD_REPLAY_REYES_DICE_REGION_SIZE_BYTES;

static const uint CLOD_NODE_REPLAY_STRIDE_BYTES    = 16u;  // 4 uints (TraverseNodeRecord)
static const uint CLOD_CLUSTER_RUN_RECORD_STRIDE_BYTES = 28u;
static const uint CLOD_MESHLET_REPLAY_STRIDE_BYTES = CLOD_CLUSTER_RUN_RECORD_STRIDE_BYTES;
static const uint CLOD_REYES_SPLIT_REPLAY_STRIDE_BYTES = 60u; // sizeof(CLodReyesSplitQueueEntry)
static const uint CLOD_REYES_DICE_REPLAY_STRIDE_BYTES  = 68u; // sizeof(CLodReyesDiceQueueEntry)

static const uint CLOD_NODE_REPLAY_CAPACITY    = CLOD_REPLAY_NODE_REGION_SIZE_BYTES / CLOD_NODE_REPLAY_STRIDE_BYTES;
static const uint CLOD_MESHLET_REPLAY_CAPACITY = CLOD_REPLAY_MESHLET_REGION_SIZE_BYTES / CLOD_MESHLET_REPLAY_STRIDE_BYTES;
static const uint CLOD_REYES_SPLIT_REPLAY_CAPACITY = CLOD_REPLAY_REYES_SPLIT_REGION_SIZE_BYTES / CLOD_REYES_SPLIT_REPLAY_STRIDE_BYTES;
static const uint CLOD_REYES_DICE_REPLAY_CAPACITY  = CLOD_REPLAY_REYES_DICE_REGION_SIZE_BYTES / CLOD_REYES_DICE_REPLAY_STRIDE_BYTES;

struct CLodReplayBufferState
{
    uint nodeWriteCount;
    uint meshletWriteCount;
    uint nodeDropped;
    uint meshletDropped;
    uint visibleClusterCombinedCount;
    uint reyesSplitWriteCount;
    uint reyesDiceWriteCount;
    uint reyesSplitDropped;
    uint reyesDiceDropped;
    uint shadowWorkDropped; // CLodNoteVirtualShadowWorkDropped
};

struct CLodViewDepthSRVIndex
{
    uint cameraBufferIndex;
    uint linearDepthSRVIndex;
    uint pad0;
    uint pad1;
};

struct CLodNodeGpuInput
{
    uint entrypointIndex;
    uint numRecords;
    uint64_t recordsAddress;
    uint64_t recordStride;
};

struct CLodMultiNodeGpuInput
{
    uint numNodeInputs;
    uint pad0;
    uint64_t nodeInputsAddress;
    uint64_t nodeInputStride;
};

// Shared software-raster launch constants.
// Both compute and work-graph paths use one 128-thread group per cluster.
#define SW_RASTER_THREADS            128
#define SW_RASTER_GROUPS_PER_CLUSTER 1
#define SW_RASTER_MAX_VERTS          128

// Clusters per group of the compute software raster's indirect dispatch (and of the dynamic wind
// skin cache passes, which share its arguments). Each lane loads one cluster's setup, so the setup's
// chain of dependent loads runs for all of them at once instead of on one lane per cluster.
// At most SW_CLUSTER_RASTER_THREADS (32).
#ifndef SW_RASTER_CLUSTERS_PER_GROUP
#define SW_RASTER_CLUSTERS_PER_GROUP 4
#endif

// Batched work graph record for software rasterization of small clusters.
// Broadcasting node: ClusterCull accumulates up to SW_BATCH_MAX_CLUSTERS
// cluster indices per record. SWRaster reads full VisibleCluster data from
// the visible clusters buffer via indirection.
// The largest cluster cull group has 32 x 64 clusters and may output 256 records (a D3D12 limit), its Reyes batches of the same
// size included: 8 clusters per record would leave no room for the second output's partial batch.
#define SW_BATCH_MAX_CLUSTERS 16

struct SWRasterBatchRecord
{
    uint3 dispatchGrid : SV_DispatchGrid; // (numClusters, 1, 1)
    uint numClusters;                       // 1..SW_BATCH_MAX_CLUSTERS
    uint clusterIndices[SW_BATCH_MAX_CLUSTERS]; // unsorted visible cluster buffer indices
};

// Compute software-raster compaction sidecar. Kept separate from the packed
// cluster payload so raster-only setup data does not disturb its 16-byte stride.
struct CLodSoftwareRasterMapping
{
    uint unsortedClusterIndex;
    uint skinningInstanceSlot;
};

#endif // CLOD_STRUCTS_HLSLI
