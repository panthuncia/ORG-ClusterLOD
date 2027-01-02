#ifndef CLOD_STRUCTS_HLSLI
#define CLOD_STRUCTS_HLSLI

// The page records, their constants, loaders and bit fields.
#include "CLodShaders/include/generated/clodPageLayout.hlsli"
#include "CLodShaders/include/clodPageAddress.hlsli"

struct CLodMeshMetadata
{
    float4 cutSphere; // Object space, enclosing every group of the triangles' branch.
    uint firstCutGroup; // its rows of CLod::CutGroups
    uint cutGroupCount; // and CLOD_CUT_GROUPS_PARTIAL; 0: each instance is walked
    uint lodLevelCount;
    uint maxDepth;
    uint meshIdentityLo;
    uint meshIdentityHi;
    uint materialSlotCount; // >1: descriptors store a material slot (word 15)
    uint rootPageSlot; // the part's row of CLod::RootPages + 1; 0: it has no pages
    uint vertexFlags; // the host's vertex layout flags (VERTEX_*), as the mesh's pages and skinning take them
    uint meshFlags; // CLOD_MESH_FLAG_*
    uint vertexByteSize; // the host's vertex stride
    uint numVertices; // the host mesh's vertex count
};

// A group of a part's triangle branch, sorted by error: what decides which of them rays draw (computeCulling.hlsl).
struct CLodCutGroup
{
    float4 sphere; // Object space: the LOD bounds
    float error;
};
// Groups are left out, all with errors up to that of the first row.
static const uint CLOD_CUT_GROUPS_PARTIAL = 1u << 31u;

static const uint CLOD_MESH_FLAG_PART_PORTAL_ROOT = 1u << 0;
static const uint CLOD_MESH_FLAG_NODE_SKINNING = 1u << 1; // its nodes and clusters have bone lists

static const uint CLOD_NODE_SKINNING_FLAG_OVERFLOW = 1u << 0;
static const uint CLOD_NODE_SKINNING_FLAG_COARSE_FALLBACK = 1u << 1;
static const uint CLOD_NODE_SKINNING_FLAG_STATIC_PARTS = 1u << 2; // beside the listed bones, geometry that stays in the bind pose
static const uint CLOD_NODE_BONE_LIMIT_HARD_MAX = 64u;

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
    header.bonesAndSkeletonSlot = desc.bonesAndSkeletonSlot;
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
    uint useRestart; // CLOD_USE_REPORT_RESTART
    uint3 pad;
};

static const uint CLOD_ASSEMBLY_TRANSFORM_SENTINEL = 0xFFFFFFFFu;

struct ClusterLODAssemblyTransform
{
    float4 row0;
    float4 row1;
    float4 row2;
};

// What a placement gives the part an assembly transform places (CLodAssemblyPlacement).
struct CLodAssemblyPlacement
{
    uint materialBase; // first palette row of the part
    uint boneRemapBase; // for CLodLoadAssemblyBoneRemapIndex
    uint boneRemapCount; // 0: the part's joints are those of the draw's skeleton
    uint skinBase; // the skeleton slot of the draw that the part's slot 0 is
};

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
};

// A cluster of the voxel raster's queue. All else is loaded through the visible list. With the skinning row and the addresses in the page
// here too (16 bytes) the raster is 4% faster (0.15 ms of 3.5) and the queues take 180 MiB more.
struct CLodVoxelRasterWork
{
    uint visibleClusterIndex;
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
    header.bonesAndSkeletonSlot = cluster.bonesAndSkeletonSlot;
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
static const uint CLOD_REPLAY_NODE_REGION_SIZE_BYTES     = 32u * 1024u * 1024u;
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
static const uint CLOD_CLUSTER_RUN_RECORD_STRIDE_BYTES = 24u; // sizeof(CLodClusterRunRecord): 6 uints; CLodClusterRunRecordStrideBytes in C++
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
    uint firstSkinningRow; // the draw's, ClodHostFirstSkinningRow
};

#endif // CLOD_STRUCTS_HLSLI
