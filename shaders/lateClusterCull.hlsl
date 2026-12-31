// The one test of the clusters that do not write depth. The culling walk gave them its frustum and level tests and put them in the late
// list (CLodAppendLateCluster, clodClusterCull.hlsli). Here the depth is finished, so this frame's bounds are tested against this frame's
// depth, and nothing has to be replayed.

#define CLOD_COMPUTE_INCLUDE_ONLY 1
#include "CLodShaders/include/clodCullingBounds.hlsli"
#include "ORGModuleServices/Modules/orgDispatch.hlsli"
#include "CLodShaders/CLod/RootConstants/clodLateClusterCullRootConstants.h"

static const uint LATE_CLUSTER_GROUP_SIZE = 64u;

uint LateClusterCount()
{
    StructuredBuffer<uint> counter = ResourceDescriptorHeap[CLOD_LATE_CULL_LIST_COUNTER_DESCRIPTOR_INDEX];
    return min(counter[0], CLOD_LATE_CULL_LIST_CAPACITY);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void BuildLateClusterDispatchArgsCS()
{
    RWStructuredBuffer<uint3> dispatchArgs = ResourceDescriptorHeap[CLOD_LATE_CULL_DISPATCH_ARGS_DESCRIPTOR_INDEX];
    dispatchArgs[0] = OrgDispatchGroups((LateClusterCount() + LATE_CLUSTER_GROUP_SIZE - 1u) / LATE_CLUSTER_GROUP_SIZE);
}

// Whether this frame's depth hides the cluster. A cluster whose sphere may not hold it as posed is kept.
bool LateClusterOccluded(uint4 cluster, uint assemblyTransformIndex, ClodDrawRecord drawRecord, ClodMeshTemplate meshTemplate)
{
    if (CLOD_LATE_CULL_TEST_OCCLUSION == 0u)
    {
        return false;
    }
    const uint viewId = CLodVisibleClusterViewID(cluster);
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera camera = cameras[viewId];
    StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
        ResourceDescriptorHeap[CLOD_LATE_CULL_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
    const uint depthMapDescriptorIndex = viewDepthSRVIndices[viewId].linearDepthSRVIndex;
    if (camera.isOrtho || depthMapDescriptorIndex == 0u)
    {
        return false;
    }

    const uint slabDescriptor = CLodVisibleClusterPageSlabDescriptorIndex(cluster);
    const uint slabOffset = CLodVisibleClusterPageSlabByteOffset(cluster);
    const uint meshletIndex = CLodVisibleClusterLocalMeshletIndex(cluster);
    const CLodPageHeader pageHeader = LoadPageHeader(slabDescriptor, slabOffset);
    const CLodMeshletDescriptor desc = LoadMeshletDescriptor(slabDescriptor, slabOffset, pageHeader.descriptorOffset, meshletIndex);
    float4 sphere = CLodMeshletCullHeader(desc).bounds;

    if (CLodPageIsSkinned(pageHeader))
    {
        const uint flags = CLodClusterCullFlags(CLodMeshletCullHeader(desc));
        if ((flags & CLOD_CLUSTER_CULL_FLAG_ANIMATED) != 0u)
        {
            const uint skinningInstanceSlot = CLodClusterSkinningRow(
                CLodVisibleClusterInstanceID(cluster), meshTemplate.skinningInstanceSlot, assemblyTransformIndex, CLodDescSkeletonSlot(desc));
            if ((flags & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u || !ClodHostIsValidSkinningSlot(skinningInstanceSlot))
            {
                return false;
            }
            const float4 posed = CLodComputeSkinnedMeshletBounds(
                desc, pageHeader, slabDescriptor, slabOffset, skinningInstanceSlot, assemblyTransformIndex).sphere;
            // The bind pose's sphere comes back when no bone could be evaluated.
            if (all(posed == sphere))
            {
                return false;
            }
            sphere = posed;
        }
    }

    const row_major matrix model = ClodComposeAssemblyModel(drawRecord.instanceTransformIndex, assemblyTransformIndex);
    const float3 centerViewSpace = ToViewSpace(sphere.xyz, model, camera.view);
    const float radius = (sphere.w + max(meshTemplate.displacementBound, 0.0f)) * MaxAxisScale_RowVector(model);
    bool occluded = false;
    OcclusionCullingPerspectiveTexture2D(
        occluded,
        uint2(camera.depthResX, camera.depthResY),
        camera.numDepthMips,
        camera.UVScaleToNextPowerOf2,
        camera.projection,
        centerViewSpace,
        -centerViewSpace.z,
        radius,
        depthMapDescriptorIndex);
    return occluded;
}

[shader("compute")]
[numthreads(LATE_CLUSTER_GROUP_SIZE, 1, 1)]
void LateClusterCullCS(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint index = OrgDispatchLinearThread(dispatchThreadId.xy, LATE_CLUSTER_GROUP_SIZE);
    bool visible = index < LateClusterCount();
    uint4 cluster = 0u;
    uint2 sideBand = 0u;
    if (visible)
    {
        ByteAddressBuffer list = ResourceDescriptorHeap[CLOD_LATE_CULL_LIST_DESCRIPTOR_INDEX];
        StructuredBuffer<uint2> listSideBand = ResourceDescriptorHeap[CLOD_LATE_CULL_LIST_SIDE_BAND_DESCRIPTOR_INDEX];
        cluster = CLodLoadVisibleClusterPacked(list, index);
        sideBand = listSideBand[index];
        const ClodDrawRecord drawRecord = ClodHostLoadDrawRecord(CLodVisibleClusterInstanceID(cluster));
        const ClodMeshTemplate meshTemplate = ClodLoadMeshTemplate(drawRecord);
        visible = (CLodClusterRoutes(meshTemplate, CLodTemplateRoutes(meshTemplate), sideBand.y) & CLOD_LATE_CULL_ROUTE) != 0u &&
            !LateClusterOccluded(cluster, sideBand.x, drawRecord, meshTemplate);
    }

    const uint count = WaveActiveCountBits(visible);
    if (count == 0u)
    {
        return;
    }
    RWStructuredBuffer<uint> visibleCounter = ResourceDescriptorHeap[CLOD_LATE_CULL_VISIBLE_COUNTER_DESCRIPTOR_INDEX];
    uint base = 0u;
    if (WaveIsFirstLane())
    {
        InterlockedAdd(visibleCounter[0], count, base);
    }
    const uint outputIndex = WaveReadLaneFirst(base) + WavePrefixCountBits(visible);
    if (visible && outputIndex < CLOD_LATE_CULL_VISIBLE_CAPACITY)
    {
        RWByteAddressBuffer visibleClusters = ResourceDescriptorHeap[CLOD_LATE_CULL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
        RWStructuredBuffer<uint2> visibleSideBand = ResourceDescriptorHeap[CLOD_LATE_CULL_VISIBLE_SIDE_BAND_DESCRIPTOR_INDEX];
        visibleClusters.Store4(outputIndex * CLOD_PACKED_VISIBLE_CLUSTER_STRIDE, cluster);
        visibleSideBand[outputIndex] = sideBand;
    }
}
