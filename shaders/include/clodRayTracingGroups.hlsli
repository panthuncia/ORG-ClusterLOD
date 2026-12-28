#ifndef CLOD_RAY_TRACING_GROUPS_HLSLI
#define CLOD_RAY_TRACING_GROUPS_HLSLI

// Read-only facts about a CLod group that the ray tracing view and the CLAS cache share. Nothing here depends on the
// cache's state: culling uses CLodRtGroupBuildable to keep groups no CLAS can be built from out of the BVH.

#include "CLodShaders/CLod/RootConstants/clodRayTracingSetupRootConstants.h"
#include "CLodShaders/include/clodPartAccess.hlsli"

// Where a group's pages are now: its first page with clusters, and a signature of which group it is
// and where every one of its pages is. False when it has none.
//
// The cache keeps the page and the signature with an entry, and the entry is current only while both match. A group
// streamed out and back in can get its first page back and the others elsewhere, and a CLAS's info names the page its
// cluster was built from, which hits decode: matching the first page alone kept CLAS whose info named pages that now
// hold other clusters (hits past the decoded triangles, and junk vertex data).
//
// The cache finds entries by the group's index in the geometry table, so the places alone aren't enough: a mesh that takes
// a freed index range can also get the freed pages. The group's bounds and errors stand for its content, since the table
// has no identity of its own. firstSegment and the like are left out: ranges may move while the content stays.
bool CLodRtGroupPages(CLodGpuGroup group, out uint firstPage, out uint signature)
{
    firstPage = CLOD_PAGE_NONE;
    signature = 0x811C9DC5u;
    const uint identity[8] = {
        asuint(group.bounds.centerAndRadius.x), asuint(group.bounds.centerAndRadius.y), asuint(group.bounds.centerAndRadius.z), asuint(group.bounds.centerAndRadius.w),
        asuint(group.bounds.error), asuint(group.maxParentError), group.meshletCount, group.segmentCount
    };
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        signature = (signature ^ identity[i]) * 16777619u;
    }
    bool any = false;
    [loop]
    for (uint s = 0u; s < group.segmentCount; ++s) {
        const ClusterLODGroupSegment segment = CLodLoadGroupSegment(group, s);
        if (segment.meshletCount == 0u) continue;
        const uint page = CLodLoadPageMapEntry(segment.pageIndex).pageAddress;
        if (!any) {
            any = true;
            firstPage = page;
        }
        signature = (signature ^ page) * 16777619u;
    }
    return any && firstPage != CLOD_PAGE_NONE;
}

uint CLodRtGroupClusterCount(CLodGpuGroup group)
{
    uint count = 0u;
    [loop]
    for (uint s = 0u; s < group.segmentCount; ++s) {
        count += CLodLoadGroupSegment(group, s).meshletCount;
    }
    return count;
}

// What can be built at all: not voxels, float positions, at most 512 clusters, with pages. A property of the group, not
// of the cache: the RT view's culling treats any other group as not resident, so its parent is used instead. Gives the
// group's first page and signature as CLodRtGroupPages does.
bool CLodRtGroupBuildable(CLodGpuGroup group, uint clusters, out uint firstPage, out uint signature)
{
    firstPage = CLOD_PAGE_NONE;
    signature = 0u;
    if (clusters == 0u || clusters > CLOD_RT_CACHE_MAX_GROUP_CLUSTERS) return false;
    if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) return false;
    if (!CLodRtGroupPages(group, firstPage, signature)) return false;
    const CLodPageHeader header = LoadPageHeader(CLodPageDescriptorIndex(firstPage), CLodPageByteOffset(firstPage));
    return header.formatAndKind == CLOD_TRIANGLE_PAGE_MAGIC && header.positionFormat == CLOD_POSITION_FORMAT_FLOAT3;
}

#endif // CLOD_RAY_TRACING_GROUPS_HLSLI
