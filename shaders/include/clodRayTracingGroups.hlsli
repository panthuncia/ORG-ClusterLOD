#ifndef CLOD_RAY_TRACING_GROUPS_HLSLI
#define CLOD_RAY_TRACING_GROUPS_HLSLI

// What the ray tracing view's culling asks of a CLod group: whether CLAS can be built from it. The CLAS cache after culling
// goes by pages and runs (clodRayTracingCache.hlsli).

#include "CLodShaders/CLod/RootConstants/clodRayTracingSetupRootConstants.h"
#include "CLodShaders/include/clodPartAccess.hlsli"

uint CLodRtGroupClusterCount(CLodGpuGroup group)
{
    uint count = 0u;
    [loop]
    for (uint s = 0u; s < group.segmentCount; ++s) {
        count += CLodLoadGroupSegment(group, s).meshletCount;
    }
    return count;
}

// What can be built at all: not voxels, float positions, at most 512 clusters, with pages. The RT view's culling treats any other
// group as not resident, so its parent is used instead.
bool CLodRtGroupBuildable(CLodGpuGroup group, uint clusters)
{
    if (clusters == 0u || clusters > CLOD_RT_CACHE_MAX_RUN_CLUSTERS) return false;
    if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) return false;
    uint page = CLOD_PAGE_NONE;
    [loop]
    for (uint s = 0u; s < group.segmentCount && page == CLOD_PAGE_NONE; ++s) {
        const ClusterLODGroupSegment segment = CLodLoadGroupSegment(group, s);
        if (segment.meshletCount != 0u) page = CLodLoadPageMapEntry(segment.pageIndex).pageAddress;
    }
    if (page == CLOD_PAGE_NONE) return false;
    const CLodPageHeader header = LoadPageHeader(CLodPageDescriptorIndex(page), CLodPageByteOffset(page));
    return header.formatAndKind == CLOD_TRIANGLE_PAGE_MAGIC && header.positionFormat == CLOD_POSITION_FORMAT_FLOAT3;
}

#endif // CLOD_RAY_TRACING_GROUPS_HLSLI
