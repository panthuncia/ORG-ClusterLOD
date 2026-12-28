#ifndef CLOD_SOURCE_GROUP_VALIDATION_HLSLI
#define CLOD_SOURCE_GROUP_VALIDATION_HLSLI

// Compares what a visible cluster's page says of it with what the group, segment, page map and part tables say, for every
// cluster of every variant and phase (the raster bucket histogram sees them all). Compiled in with
// CLOD_ENABLE_SOURCE_GROUP_VALIDATION, set by ORGCLOD_SOURCE_GROUP_VALIDATION=1. After culling only this names those tables;
// it goes when they do. CLodValidateSourceGroup's caller defines CLOD_SOURCE_GROUP_MISMATCH_COUNTER_INDEX and
// CLOD_SOURCE_GROUP_MISMATCH_DETAILS_INDEX; the ray tracing scene build counts the reasons itself.
//
// Validation builds (CLOD_MESH_IDENTITY_VALIDATION, the CMake option of the same name) also check the mesh identity the host
// gives for the draw (ClodHostDrawMeshIdentity) against the mesh the draw's template reached.

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/vertexFlags.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"

#ifndef CLOD_MESH_IDENTITY_VALIDATION
#define CLOD_MESH_IDENTITY_VALIDATION 0
#endif

static const uint CLOD_SOURCE_GROUP_MISMATCH_DETAIL_CAPACITY = 1024u; // CLodSourceGroupMismatchDetailCapacity

// CLodSourceGroupMismatchDetail::reasons
static const uint CLOD_PAGE_DISAGREES_OWNER = 1u << 0;
static const uint CLOD_PAGE_DISAGREES_GROUP = 1u << 1; // the run's group, or the triangle descriptor's
static const uint CLOD_PAGE_DISAGREES_ADDRESS = 1u << 2; // no segment of the group has the cluster at this address
static const uint CLOD_PAGE_DISAGREES_KIND = 1u << 3; // triangle or voxel
static const uint CLOD_PAGE_DISAGREES_SKINNING = 1u << 4;
static const uint CLOD_PAGE_DISAGREES_MATERIAL_SLOT = 1u << 5;
static const uint CLOD_PAGE_DISAGREES_RANGE = 1u << 6; // the cluster or its run is not one of the page's
static const uint CLOD_PAGE_DISAGREES_IDENTITY = 1u << 7;

struct CLodSourceGroupMismatchDetail
{
    uint reasons;
    uint pageAddress;
    uint pageOwner;
    uint pageStamp;
    uint localMeshlet;
    uint run;
    uint runGroup; // part-local
    uint group; // global: what culling drew the cluster from
    uint groupPart;
    uint groupsBase;
    uint groupFlags;
    uint pageKind;
    uint visibleClusterIndex;
    uint drawRecordIndex;
    uint viewId;
    uint payload;
};

// The visible cluster index is the caller's to fill in.
CLodSourceGroupMismatchDetail CLodSourceGroupMismatchReasons(uint4 packedCluster)
{
    const uint groupIndex = CLodVisibleClusterGroupID(packedCluster);
    const uint localMeshlet = CLodVisibleClusterLocalMeshletIndex(packedCluster);
    const uint pageAddress = CLodVisibleClusterPage(packedCluster);
    const uint slabDescriptorIndex = CLodPageDescriptorIndex(pageAddress);
    const uint pageByteOffset = CLodPageByteOffset(pageAddress);
    const bool isVoxel = CLodVisibleClusterIsVoxel(packedCluster);

    const CLodGpuGroup group = CLodLoadGroup(groupIndex);
    const CLodMeshMetadata part = CLodLoadMeshMetadata(group.partIndex);
    const CLodPartPageHeader partHeader = CLodLoadPartPageHeader(slabDescriptorIndex, pageByteOffset);
    const CLodPageHeader header = LoadPageHeader(slabDescriptorIndex, pageByteOffset);

    uint reasons = 0u;
    if (pageAddress == CLOD_PAGE_NONE || partHeader.owner != group.partIndex)
    {
        reasons |= CLOD_PAGE_DISAGREES_OWNER;
    }
    if (partHeader.materialSlotCount != part.materialSlotCount)
    {
        reasons |= CLOD_PAGE_DISAGREES_MATERIAL_SLOT;
    }
    if (((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) != isVoxel || (header.formatAndKind == CLOD_VOXEL_PAGE_MAGIC) != isVoxel)
    {
        reasons |= CLOD_PAGE_DISAGREES_KIND;
    }

    uint runIndex = 0xFFFFFFFFu;
    uint runGroup = 0xFFFFFFFFu;
    // Both kinds of page have their cluster count and descriptor offset at the same place.
    if (localMeshlet >= header.meshletCount)
    {
        reasons |= CLOD_PAGE_DISAGREES_RANGE;
    }
    else
    {
        uint descriptorGroup = groupIndex - part.groupsBase;
        if (isVoxel)
        {
            runIndex = CLodLoadVoxelClusterFromPage(slabDescriptorIndex, pageByteOffset, header.descriptorOffset, localMeshlet).run;
        }
        else
        {
            const CLodMeshletDescriptor descriptor =
                LoadMeshletDescriptor(slabDescriptorIndex, pageByteOffset, header.descriptorOffset, localMeshlet);
            runIndex = descriptor.run;
            descriptorGroup = descriptor.sourceGroupLocalIndex;
            if (part.materialSlotCount <= 1u && descriptor.materialSlot != 0u)
            {
                reasons |= CLOD_PAGE_DISAGREES_MATERIAL_SLOT;
            }
            if (((header.attributeMask & CLOD_PAGE_ATTRIBUTE_JOINTS) != 0u) != ((part.vertexFlags & VERTEX_SKINNED) != 0u))
            {
                reasons |= CLOD_PAGE_DISAGREES_SKINNING;
            }
        }
        if (runIndex >= partHeader.runCount)
        {
            reasons |= CLOD_PAGE_DISAGREES_RANGE;
        }
        else
        {
            const CLodPageRun run = CLodLoadPageRun(slabDescriptorIndex, pageByteOffset, partHeader.runsOffset, runIndex);
            runGroup = run.group;
            if (localMeshlet - CLodRunFirstCluster(run) >= CLodRunClusterCount(run))
            {
                reasons |= CLOD_PAGE_DISAGREES_RANGE;
            }
            if ((CLodRunKind(run) == CLOD_CLUSTER_KIND_VOXEL) != isVoxel)
            {
                reasons |= CLOD_PAGE_DISAGREES_KIND;
            }
        }
        if (runGroup != groupIndex - part.groupsBase || descriptorGroup != runGroup)
        {
            reasons |= CLOD_PAGE_DISAGREES_GROUP;
        }
    }

    bool placed = false;
    for (uint segmentNumber = 0u; segmentNumber < group.segmentCount && !placed; ++segmentNumber)
    {
        const ClusterLODGroupSegment segment = CLodLoadGroupSegment(group, segmentNumber);
        placed = localMeshlet - segment.firstMeshletInPage < segment.meshletCount &&
            CLodLoadPageMapEntry(segment.pageIndex).pageAddress == pageAddress;
    }
    if (!placed)
    {
        reasons |= CLOD_PAGE_DISAGREES_ADDRESS;
    }

    const uint drawRecordIndex = CLodVisibleClusterInstanceID(packedCluster);
#if CLOD_MESH_IDENTITY_VALIDATION
    // A zero identity is untagged.
    const CLodMeshMetadata drawPart = CLodLoadMeshMetadata(ClodLoadMeshMetadataIndexForDraw(drawRecordIndex));
    const uint2 drawMeshIdentity = ClodHostDrawMeshIdentity(drawRecordIndex);
    if (any(drawMeshIdentity != 0u) && any(drawMeshIdentity != uint2(drawPart.meshIdentityLo, drawPart.meshIdentityHi)))
    {
        reasons |= CLOD_PAGE_DISAGREES_IDENTITY;
    }
#endif

    CLodSourceGroupMismatchDetail detail;
    detail.reasons = reasons;
    detail.pageAddress = pageAddress;
    detail.pageOwner = partHeader.owner;
    detail.pageStamp = partHeader.contentStamp;
    detail.localMeshlet = localMeshlet;
    detail.run = runIndex;
    detail.runGroup = runGroup;
    detail.group = groupIndex;
    detail.groupPart = group.partIndex;
    detail.groupsBase = part.groupsBase;
    detail.groupFlags = group.flags;
    detail.pageKind = header.formatAndKind;
    detail.visibleClusterIndex = 0u;
    detail.drawRecordIndex = drawRecordIndex;
    detail.viewId = CLodVisibleClusterViewID(packedCluster);
    detail.payload = packedCluster.w;
    return detail;
}

#ifdef CLOD_SOURCE_GROUP_MISMATCH_COUNTER_INDEX
void CLodValidateSourceGroup(uint4 packedCluster, uint visibleClusterIndex)
{
    CLodSourceGroupMismatchDetail detail = CLodSourceGroupMismatchReasons(packedCluster);
    RWStructuredBuffer<uint> counter = ResourceDescriptorHeap[CLOD_SOURCE_GROUP_MISMATCH_COUNTER_INDEX]; // [mismatches, checked]
    InterlockedAdd(counter[1], 1u);
    if (detail.reasons == 0u)
    {
        return;
    }
    uint detailIndex = 0u;
    InterlockedAdd(counter[0], 1u, detailIndex);
    if (detailIndex >= CLOD_SOURCE_GROUP_MISMATCH_DETAIL_CAPACITY)
    {
        return;
    }
    detail.visibleClusterIndex = visibleClusterIndex;
    RWStructuredBuffer<CLodSourceGroupMismatchDetail> details = ResourceDescriptorHeap[CLOD_SOURCE_GROUP_MISMATCH_DETAILS_INDEX];
    details[detailIndex] = detail;
}
#endif

#endif // CLOD_SOURCE_GROUP_VALIDATION_HLSLI
