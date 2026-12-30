#ifndef CLOD_TRAVERSAL_HLSLI
#define CLOD_TRAVERSAL_HLSLI

// Traversal decisions shared by the culling backends: where a part is entered, the LOD error of nodes and groups, residency and
// requests, and which groups, portals and clusters a view draws. Reads parts through clodPartAccess.hlsli.

#include "CLodShaders/include/clodCullingRecords.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodCullingShadows.hlsli"
#include "CLodShaders/include/clodCullingBounds.hlsli"

static const uint CLOD_STREAM_REQUEST_CAPACITY = (1u << 16);
static const uint CLOD_TOUCHED_GROUP_BIT_GROUPS = (1u << 24); // CLodTouchedGroupBitsGroups
static const uint CLOD_STREAM_VIEWID_MASK = 0xFFFFu;
static const uint CLOD_STREAM_PRIORITY_SHIFT = 16u;

bool CLodForcedLevelEnabled(CLodMeshMetadata clodMeshMetadata)
{
    const uint forcedDepth = CLOD_WG_FORCED_LEVEL;
    return
        forcedDepth != CLOD_WG_FORCED_LEVEL_DISABLED &&
        forcedDepth < clodMeshMetadata.lodLevelCount;
}

uint CLodResolveTopNode(CLodMeshMetadata clodMeshMetadata)
{
    if (!CLodForcedLevelEnabled(clodMeshMetadata))
    {
        return clodMeshMetadata.topNode;
    }

    return CLodLoadLevelTopNode(clodMeshMetadata, CLOD_WG_FORCED_LEVEL);
}

bool CLodPartHasVoxelBase(CLodMeshMetadata clodMeshMetadata)
{
    if (clodMeshMetadata.groupChunkTableCount == 0u)
    {
        return false;
    }

    const CLodGpuGroup firstGroup = CLodLoadGroup(clodMeshMetadata.groupsBase);
    return (firstGroup.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
}

uint CLodPackViewPriority(uint viewId, float fallbackErrorOverDistance)
{
    const float clampedPriority = min(max(fallbackErrorOverDistance * 1024.0f, 0.0f), 65535.0f);
    const uint quantizedPriority = (uint)(clampedPriority + 0.5f);
    return ((quantizedPriority & CLOD_STREAM_VIEWID_MASK) << CLOD_STREAM_PRIORITY_SHIFT)
        | (viewId & CLOD_STREAM_VIEWID_MASK);
}

bool CLodReplayTopNodeOcclusionCandidate(
    TraverseNodeRecord rec,
    CLodMeshMetadata clodMeshMetadata)
{
#if CLOD_PAGE_WALK
    return
        rec.assemblyTransformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL &&
        CLodNodeIsPartsTop(rec.nodeIdPacked, clodMeshMetadata.rootPageSlot) &&
        CLodWorkGraphOcclusionEnabled();
#else
    return
        UnpackSourceTag(rec.nodeIdPacked) == CLOD_RECORD_SOURCE_REPLAY &&
        rec.assemblyTransformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL &&
        UnpackNodeId(rec.nodeIdPacked) == CLodResolveTopNode(clodMeshMetadata) &&
        CLodWorkGraphOcclusionEnabled();
#endif
}

bool CLodReplayTopNodeOccluded(
    TraverseNodeRecord rec,
    CLodMeshMetadata clodMeshMetadata,
    ClodDrawRecord drawRecord,
    ClodMeshTemplate instanceData,
    ClodInstanceTransform instanceTransform,
    ClodCamera cullCamera)
{
    if (!CLodReplayTopNodeOcclusionCandidate(rec, clodMeshMetadata) || cullCamera.isOrtho)
    {
        return false;
    }

    StructuredBuffer<CLodViewDepthSRVIndex> viewDepthSRVIndices =
        ResourceDescriptorHeap[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX];
    const uint depthMapDescriptorIndex =
        viewDepthSRVIndices[rec.viewId].linearDepthSRVIndex;
    if (depthMapDescriptorIndex == 0u)
    {
        return false;
    }

    float coarseBoundsScale = 1.0f;
    const ClodBoundingSphere coarseBounds =
        ClodHostLoadCoarseCullBounds(rec.drawRecordIndex, instanceData, coarseBoundsScale);
    const row_major matrix modelMatrix = instanceTransform.model;
    const float3 viewSpaceCenter =
        ToViewSpace(coarseBounds.sphere.xyz, modelMatrix, cullCamera.view);
    const float worldRadius = coarseBounds.sphere.w * coarseBoundsScale *
        MaxAxisScale_RowVector(modelMatrix);
    if (any(isnan(viewSpaceCenter)) || any(isinf(viewSpaceCenter)) ||
        isnan(worldRadius) || isinf(worldRadius))
    {
        return false;
    }

    const bool occlusionCulled = CLodDrawSphereOccluded(
        instanceData,
        cullCamera,
        viewSpaceCenter,
        worldRadius,
        MaxAxisScale_RowVector(modelMatrix),
        depthMapDescriptorIndex,
        cullCamera.projection);
    if (occlusionCulled)
    {
        WGTelemetryAdd(WG_COUNTER_OBJECT_REPLAY_REJECTED_OCCLUSION, 1u);
    }
    return occlusionCulled;
}

// LOD selection error, mesh units (docs/clod-simplification-validation.md, "Stage 3"). The geometric error the view selects
// with (meshoptimizer's quadric error, the measured two-sided deviation from the original, or the larger), or the appearance
// channel times the view's weight, whichever is larger. The appearance channel is sqrt(Q_N), the root of the group's
// integrated squared shading-normal chord against the original, so ProjectedGeometricError turns it into the root of the
// screen-integrated squared shading error (p * sqrt(Q_N) at p pixels per unit, under Lambertian light): refining when it is over
// the threshold refines when that error is over (threshold pixels / weight)^2. Both channels are monotone through the DAG, so
// the result is for any weight, and every test below takes the same value for one group. Channel 0 with weight 0 is the
// quadric error itself. Shadow maps never see shading normals: their views have weight 0, and the shadow raster ignores it.
static const uint CLOD_LOD_GEOMETRIC_CHANNEL_QUADRIC = 0u;
static const uint CLOD_LOD_GEOMETRIC_CHANNEL_MEASURED = 1u;
static const uint CLOD_LOD_GEOMETRIC_CHANNEL_MAX = 2u;

float CLodSelectionError(float quadricError, float measuredError, float appearanceError, ClodCullingCamera lodCam)
{
    float error = quadricError;
    if (lodCam.lodGeometricChannel == CLOD_LOD_GEOMETRIC_CHANNEL_MEASURED) {
        error = measuredError;
    } else if (lodCam.lodGeometricChannel == CLOD_LOD_GEOMETRIC_CHANNEL_MAX) {
        error = max(quadricError, measuredError);
    }
#if !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if (lodCam.lodAppearanceWeight > 0.0f) {
        error = max(error, lodCam.lodAppearanceWeight * appearanceError);
    }
#endif
    return error;
}

float CLodGroupSelectionError(CLodGpuGroup group, ClodCullingCamera lodCam)
{
    return CLodSelectionError(group.bounds.error, group.measuredGeometricError, group.appearanceError, lodCam);
}

float CLodNodeSelectionError(ClusterLODTraversalMetric metric, ClodCullingCamera lodCam)
{
    return CLodSelectionError(metric.maxQuadricError, metric.maxMeasuredGeometricError, metric.maxAppearanceError, lodCam);
}

// Whether the view selects by anything but the quadric error.
bool CLodSelectsWithErrorChannels(ClodCullingCamera lodCam)
{
    return lodCam.lodGeometricChannel != CLOD_LOD_GEOMETRIC_CHANNEL_QUADRIC || lodCam.lodAppearanceWeight > 0.0f;
}

// Perspective views attenuate projected geometric error by view-space depth.
#define CLOD_RT_OFFSCREEN_LOD_SCALE 8.0f
#define CLOD_RT_OFFSCREEN_MAX_DISTANCE 16384.0f // Four exterior cells.

// Orthographic views keep a constant world-to-screen scale, so the projected
// error reduces to the world-space error directly.
float ProjectedGeometricError(
    float3 worldCenter,
    float worldRadius,
    float errorMeshSpace,
    float errorScale,
    float4 worldToViewZ,
    float zNear,
    bool isOrtho)
{
    const float worldSpaceError = errorMeshSpace * errorScale;
    if (isOrtho) {
        return worldSpaceError;
    }

    // Use view-space depth, not radial camera distance. Radial distance
    // underestimates projected error near frustum edges and allows coarse LODs
    // to switch in too early toward screen corners.
    const float centerViewZ = dot(float4(worldCenter, 1.0f), worldToViewZ);
#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
    // The ray tracing view has no frustum culling, so this also sees geometry beside and behind the camera. Inside
    // the frustum it is identical to the raster views, so the two select the same clusters. Outside, secondary rays
    // are all that sees the geometry and view depth says nothing about its size, so it uses distance and far less
    // detail: this is what keeps the BVH and its streaming requests bounded.
    ConstantBuffer<ClodFrameConstants> rtPerFrame = ClodFrame();
    StructuredBuffer<ClodCamera> rtCameras = ClodHostCameras();
    const uint rtCameraIndex = rtPerFrame.mainCameraIndex;
    const float3 rtToCenter = worldCenter - rtCameras[rtCameraIndex].positionWorldSpace.xyz;
    const row_major matrix rtViewInverse = rtCameras[rtCameraIndex].viewInverse;
    const row_major matrix rtProjection = rtCameras[rtCameraIndex].projection;
    const float rtViewX = dot(rtToCenter, rtViewInverse[0].xyz);
    const float rtViewY = dot(rtToCenter, rtViewInverse[1].xyz);
    const float rtDepth = -dot(rtToCenter, rtViewInverse[2].xyz);
    const float rtRadiusSlack = worldRadius * 1.5f;
    const bool rtInFrustum = rtDepth + worldRadius > 0.0f
        && abs(rtViewX) * abs(rtProjection[0][0]) <= rtDepth + rtRadiusSlack * abs(rtProjection[0][0])
        && abs(rtViewY) * abs(rtProjection[1][1]) <= rtDepth + rtRadiusSlack * abs(rtProjection[1][1]);
    const float denom = rtInFrustum
        ? max(-centerViewZ - worldRadius, zNear)
        : max(length(rtToCenter) - worldRadius, zNear) * CLOD_RT_OFFSCREEN_LOD_SCALE;
#else
    const float denom = max(-centerViewZ - worldRadius, zNear);
#endif

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW && !CLOD_RT_VIEW
    return worldSpaceError / denom * CLodVirtualShadowLocalLodErrorScale(worldCenter, worldRadius);
#else
    return worldSpaceError / denom;
#endif
}

bool CLodGroupInViewBranch(CLodGpuGroup group)
{
#if CLOD_VIEW_BRANCH_VOXEL
    return (group.flags & (CLOD_GROUP_FLAG_BRANCH_TRIANGLE | CLOD_GROUP_FLAG_BRANCH_SHADOW)) == 0u;
#else
    return (group.flags & (CLOD_GROUP_FLAG_BRANCH_VOXEL | CLOD_GROUP_FLAG_BRANCH_SHADOW)) == 0u;
#endif
}

// A group as this view's branch sees it: a shared group of a forked DAG keeps its voxel-branch cut boundary and
// streaming parent in a shadow record.
CLodGpuGroup CLodViewGroup(CLodGpuGroup group)
{
#if CLOD_VIEW_BRANCH_VOXEL
    if (group.branchGroupId >= 0)
    {
        const CLodGpuGroup shadow = CLodLoadGroup(uint(group.branchGroupId));
        group.bounds = shadow.bounds;
        group.parentGroupId = shadow.parentGroupId;
        group.maxParentError = shadow.maxParentError;
        group.measuredGeometricError = shadow.measuredGeometricError;
        group.appearanceError = shadow.appearanceError;
    }
#endif
    return group;
}

// Unified main view, per thread: whether the record being culled is of a draw the BVH covers, and whether its work may
// touch and request groups. Off screen, as in the ray tracing view, it uses what raster keeps resident.
static bool g_clodUnifiedRt = false;
static bool g_clodMayStream = true;
// Unified main view, per thread: the record is of a ray-tracing-only workload (pure compute: computeCulling.hlsl's
// CLOD_PC_RT_ONLY_*_BIT), so its clusters go to the ray tracing view's list only.
static bool g_clodRtOnly = false;
// The walk over pages, per thread: rays are done with the record, and it goes on as raster's alone (CLOD_WALK_RAYS_DONE).
static bool g_clodRaysDone = false;

// Set while the record lies behind a portal whose group is wanted but not in yet: what stands in for that group is drawn, and
// the record only asks for the groups it wants. Without it, nested merged geometry would arrive one level per round trip.
static bool g_clodRequestOnly = false;

// Whether this traversal can ask for groups at all.
bool CLodMayRequestGroups()
{
#if !CLOD_RT_VIEW || CLOD_RT_VIEW_STREAMS
    return g_clodMayStream;
#else
    return false;
#endif
}

bool CLodUnifiedRtCovered(ClodMeshTemplate meshTemplate, CLodMeshMetadata metadata)
{
#if CLOD_UNIFIED_RT
    return CLodDrawIsRayTracingCovered(meshTemplate, metadata);
#else
    return false;
#endif
}

void CLodMarkGroupTouched(uint groupGlobalIndex)
{
    // A frame touches a group once per instance and check, millions of times with ray tracing, so a bit for each group and no list.
    // clodUsedPages.hlsl makes pages of them at the frame's end.
    if (groupGlobalIndex < CLOD_TOUCHED_GROUP_BIT_GROUPS)
    {
        RWStructuredBuffer<uint> touchedBits =
            ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingTouchedGroupsBits)];
        const uint word = groupGlobalIndex >> 5u;
        const uint bit = 1u << (groupGlobalIndex & 31u);
        if ((touchedBits[word] & bit) == 0u)
        {
            InterlockedOr(touchedBits[word], bit);
        }
    }
}

// The page whose arrival makes a group usable. A part that is not loaded has one group, which stands for all of it.
uint CLodPageNameOfGroup(uint groupGlobalIndex)
{
    const CLodGpuGroup group = CLodLoadGroup(groupGlobalIndex);
    return CLodPageName(group.partIndex, CLodGroupEntry(group));
}

// page: CLodPageName.
void CLodRequestPageLoad(
    uint page,
    uint drawRecordIndex,
    uint viewId,
    float requestPriorityErrorOverDistance)
{
    RWStructuredBuffer<CLodStreamingRequest> loadRequests =
        ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadRequests)];
    RWStructuredBuffer<uint> loadRequestKeys =
        ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadRequestKeys)];
    RWStructuredBuffer<uint> loadRequestCounter =
        ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadCounter)];
    uint requestIndex = 0u;
    InterlockedAdd(loadRequestCounter[0], 1u, requestIndex);
    if (requestIndex < CLOD_STREAM_REQUEST_CAPACITY)
    {
        WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_APPENDS, 1u);
        CLodStreamingRequest req = (CLodStreamingRequest)0;
        req.page = page;
        req.drawRecordIndex = drawRecordIndex;
        req.viewId = CLodPackViewPriority(viewId, requestPriorityErrorOverDistance);
        loadRequests[requestIndex] = req;

        const uint priority16 = (req.viewId >> 16u) & 0xffffu;
        loadRequestKeys[requestIndex] = 0xffffu - priority16;
    }
}

void CLodRequestGroupLoad(
    uint groupGlobalIndex,
    uint drawRecordIndex,
    uint viewId,
    float requestPriorityErrorOverDistance)
{
    WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_ATTEMPTS, 1u);
    if (groupGlobalIndex >= CLodStreamedGroupCount())
    {
        WGTelemetryAdd(WG_COUNTER_STREAM_REQUEST_RANGE_REJECTS, 1u);
        return;
    }
    CLodRequestPageLoad(CLodPageNameOfGroup(groupGlobalIndex), drawRecordIndex, viewId, requestPriorityErrorOverDistance);
}

#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
#include "CLodShaders/include/clodRayTracingGroups.hlsli"

// Whether this view can draw a resident group: whether a CLAS can be built from its clusters, if it has any. A property of the group, not of the CLAS cache, which this
// view never consults. The cache builds what this view's cluster list ends up naming (rayTracingSceneBuild.hlsl), so a
// group that could never have a CLAS is treated as not resident, and its coarser parent stands in.
bool CLodRtGroupUsable(CLodGpuGroup group)
{
    const uint clusters = CLodRtGroupClusterCount(group);
    if (clusters == 0u)
    {
        return (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u;
    }
    return CLodRtGroupBuildable(group, clusters);
}
#endif

// Whether this view can draw a resident group. A group it can't draw counts as missing, so its coarser parent stands in.
bool CLodViewCanDrawGroup(uint groupGlobalIndex)
{
#if CLOD_RT_VIEW
    return CLodRtGroupUsable(CLodLoadGroup(groupGlobalIndex));
#elif CLOD_UNIFIED_RT
    return !g_clodUnifiedRt || CLodRtGroupUsable(CLodLoadGroup(groupGlobalIndex));
#else
    return true;
#endif
}

// Whether a group is in, asking for it if it isn't, for those who do not draw it. Only what is drawn or entered counts as used
// (CLodTouchAndRequestGroupResident): a group's own leaf nodes, or a link's portal nodes, are visited wherever something refines into it.
bool CLodRequestGroupResident(
    uint groupGlobalIndex,
    uint drawRecordIndex,
    uint viewId,
    float requestPriorityErrorOverDistance)
{
    if (CLodGroupIsResident(groupGlobalIndex))
    {
        WGTelemetryAdd(WG_COUNTER_STREAM_RESIDENT_HITS, 1u);
        return true;
    }

#if !CLOD_RT_VIEW || CLOD_RT_VIEW_STREAMS
    if (g_clodMayStream)
    CLodRequestGroupLoad(
        groupGlobalIndex,
        drawRecordIndex,
        viewId,
        requestPriorityErrorOverDistance);
#endif
    return false;
}

// Whether a group the cut wants is in, asking for it if it isn't, and noting its use.
bool CLodTouchAndRequestGroupResident(
    uint groupGlobalIndex,
    uint drawRecordIndex,
    uint viewId,
    float requestPriorityErrorOverDistance)
{
#if !CLOD_RT_VIEW || CLOD_RT_VIEW_STREAMS
    // Normally the ray tracing view uses what raster keeps resident and has no say in it, and a missing group means
    // its coarser parent is used. When rays replace raster for these draws, nothing else would ask for them.
    if (g_clodMayStream) {
        CLodMarkGroupTouched(groupGlobalIndex);
    }
#endif
    return CLodRequestGroupResident(groupGlobalIndex, drawRecordIndex, viewId, requestPriorityErrorOverDistance);
}

// Whether what a cluster refines into, and wants, can take its place, asking for what isn't in. A cluster hides on this answer, and
// the portals of a link group open on it (CLodPortalWanted), so nothing is drawn twice or missing while groups stream.
// noteUse: for the portals. missingGroup: one that isn't in, for CLodRecordShadowRedrawForGroup.
bool CLodRefinedGroupUsable(
    uint groupGlobalIndex,
    CLodGpuGroup group,
    uint drawRecordIndex,
    uint viewId,
    float requestPriorityErrorOverDistance,
    bool noteUse,
    out uint missingGroup)
{
#if CLOD_VIEW_BRANCH_VOXEL
    const uint viewBranch = 2u;
#else
    const uint viewBranch = 1u;
#endif
    const bool link = (group.flags & CLOD_GROUP_FLAG_HAS_PORTALS) != 0u;
    missingGroup = groupGlobalIndex;
    bool usable = true;
    bool last = false;
    // The bound is for a table without the group's targets (zeros have no last one): endless, it would hang the GPU.
    for (uint target = 0u; !last; ++target)
    {
        if (target >= CLOD_LINK_MAX_TARGETS)
        {
            usable = false;
            missingGroup = groupGlobalIndex;
            break;
        }
        uint needed = groupGlobalIndex;
        bool inView = true;
        last = true;
        if (link)
        {
            const uint linkTarget = CLodLoadLinkTarget(group, target);
            needed = CLodLinkTargetGroup(linkTarget);
            inView = (CLodLinkTargetBranches(linkTarget) & viewBranch) != 0u;
            last = CLodLinkTargetIsLast(linkTarget);
        }
        if (!inView)
        {
            continue;
        }
#if !CLOD_RT_VIEW || CLOD_RT_VIEW_STREAMS
        if (noteUse && g_clodMayStream)
        {
            CLodMarkGroupTouched(needed);
        }
#endif
        if (!CLodRequestGroupResident(needed, drawRecordIndex, viewId, requestPriorityErrorOverDistance))
        {
            usable = false;
            missingGroup = needed;
        }
    }
    // Behind a portal, what a view can't draw is for the part's own groups to replace.
    return usable && (link || CLodViewCanDrawGroup(groupGlobalIndex));
}

// The shadow pages that this view draws around the bounds lack a page (CLodPageName) that is not in yet: they are drawn again when it
// arrives (CLodStreamingSystem::RecordVirtualShadowUpgradeDependencies). False when nothing records that.
bool CLodRecordShadowRedrawForPage(
    uint page,
    float3 groupWorldCenter,
    float groupWorldRadius,
    float groupErrorOverDistance,
    float3 boundsCenterWorld,
    float boundsRadiusWorld,
    ClodCullingCamera lodCam,
    uint drawRecordIndex,
    uint viewId)
{
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if (CLodWorkGraphVirtualShadowPredictiveLodInvalidationEnabled())
    {
        // A local face wants the group at mip m while its error, unscaled by CLodVirtualShadowLocalLodErrorScale, over
        // 2^m is above the threshold. The sun's clips have one resolution each.
        uint coarsestMip = kVsmLocalMipCount - 1u;
        if (g_clodLocalShadowLodSlice != kVsmInvalidSlice)
        {
            const float unscaledEOD =
                groupErrorOverDistance / CLodVirtualShadowLocalLodErrorScale(groupWorldCenter, groupWorldRadius);
            coarsestMip = (uint)clamp(
                floor(log2(unscaledEOD / max(lodCam.errorOverDistanceThreshold, 1.0e-30f))),
                0.0f,
                (float)(kVsmLocalMipCount - 1u));
        }
        CLodAppendVirtualShadowPredictiveInvalidationCandidate(
            boundsCenterWorld,
            boundsRadiusWorld,
            viewId,
            page,
            drawRecordIndex,
            coarsestMip);
        return true;
    }
#endif
    return false;
}

bool CLodRecordShadowRedrawForGroup(
    uint groupGlobalIndex,
    float3 groupWorldCenter,
    float groupWorldRadius,
    float groupErrorOverDistance,
    float3 boundsCenterWorld,
    float boundsRadiusWorld,
    ClodCullingCamera lodCam,
    uint drawRecordIndex,
    uint viewId)
{
    // The missing group in front of this one is recorded, and drawing it again finds this one.
    if (g_clodRequestOnly)
    {
        return true;
    }
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    return CLodRecordShadowRedrawForPage(CLodPageNameOfGroup(groupGlobalIndex), groupWorldCenter, groupWorldRadius,
        groupErrorOverDistance, boundsCenterWorld, boundsRadiusWorld, lodCam, drawRecordIndex, viewId);
#else
    return false;
#endif
}

// Whether a portal is wanted, on the terms a group's clusters are drawn on (CLodPrepareRenderableLeaf). Its part is drawn if
// it is usable too, which is when the clusters it replaces hide: what it enters is in, and so are those clusters, because without
// them something coarser is drawn, which hides for their group alone. If not, the part may still be traversed to ask for what it needs (g_clodRequestOnly). alwaysWanted is
// for portals whose bounds say nothing about where their part is (animated parts).
bool CLodPortalWanted(
    ClusterLODNode node,
    bool parentAllowsRefine,
    float4x4 objectModelMatrix,
    float lodUniformScale,
    ClodCullingCamera lodCam,
    bool lodCameraIsOrtho,
    bool alwaysWanted,
    uint drawRecordIndex,
    uint viewId,
    out bool usable)
{
    usable = false;
    const CLodGpuGroup storedGroup = CLodLoadNodeGroup(node);
    if (!CLodGroupInViewBranch(storedGroup))
    {
        return false;
    }
    const CLodGpuGroup group = CLodViewGroup(storedGroup);

    const float3 groupWorldCenter = mul(float4(group.bounds.centerAndRadius.xyz, 1.0f), objectModelMatrix).xyz;
    const float groupWorldRadius = group.bounds.centerAndRadius.w * lodUniformScale;
    const float errorOverDistance = ProjectedGeometricError(
        groupWorldCenter,
        groupWorldRadius,
        CLodGroupSelectionError(group, lodCam),
        lodUniformScale,
        lodCam.viewZ,
        lodCam.zNear,
        lodCameraIsOrtho);
    bool wanted = alwaysWanted || (parentAllowsRefine && errorOverDistance > lodCam.errorOverDistanceThreshold);
#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
    // Voxels have no triangles to build a CLAS from, so where they would stand in, rays take the parts at any distance.
#if CLOD_UNIFIED_RT && !CLOD_RT_VIEW
    if (g_clodUnifiedRt)
#endif
    {
        wanted = wanted || (parentAllowsRefine && group.parentGroupId >= 0 &&
            (CLodLoadGroup(uint(group.parentGroupId)).flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u);
    }
#endif
    if (!wanted)
    {
        return false;
    }
    uint missingGroup = 0u;
    const bool targetsUsable =
        CLodRefinedGroupUsable(node.range.ownerGroupId, group, drawRecordIndex, viewId, errorOverDistance, true, missingGroup);
    bool sourceUsable = true;
    if (group.parentGroupId >= 0)
    {
        const uint sourceGroup = uint(group.parentGroupId);
        sourceUsable = CLodRequestGroupResident(sourceGroup, drawRecordIndex, viewId, errorOverDistance);
#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
        // Rays draw no voxels, neither these nor anything coarser.
        const bool sourceIsVoxel = (CLodLoadGroup(sourceGroup).flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
#if !CLOD_RT_VIEW
        if (g_clodUnifiedRt)
#endif
        {
            sourceUsable = sourceIsVoxel || (sourceUsable && CLodViewCanDrawGroup(sourceGroup));
        }
#endif
    }
    usable = targetsUsable && sourceUsable;
    // Clusters that stand in record what is missing, and those of a coarser group record the source.
    const bool nothingStandsIn = group.parentGroupId < 0 || (group.flags & CLOD_GROUP_FLAG_NO_STAND_IN) != 0u;
    if (sourceUsable && !targetsUsable && nothingStandsIn && !CLodRecordShadowRedrawForGroup(missingGroup, groupWorldCenter,
        groupWorldRadius, errorOverDistance, groupWorldCenter, groupWorldRadius, lodCam, drawRecordIndex, viewId))
    {
        CLodNoteVirtualShadowWorkDropped(1u);
    }
    return true;
}

bool CLodRefinedChildSuppressesParent(
    uint groupsBase,
    uint childGroupLocalIndex,
    bool hasRefinedChild,
    float4x4 objectModelMatrix,
    float lodUniformScale,
    ClodCullingCamera lodCam,
    bool lodCameraIsOrtho,
    uint drawRecordIndex,
    uint viewId,
    float requestPriorityErrorOverDistance,
    float3 predictiveCenterWorld,
    float predictiveRadiusWorld,
    bool allowVoxelChildSuppression,
    bool emitNonResidentTelemetry)
{
    if (!hasRefinedChild)
    {
        return false;
    }


    const uint childGroupGlobalIndex = CLodRefinedGroupIndex(groupsBase, childGroupLocalIndex);
    const CLodGpuGroup childGroup = CLodViewGroup(CLodLoadRefinedGroup(groupsBase, childGroupLocalIndex));
#if CLOD_RT_VIEW
    // Voxels have no triangles to build a CLAS from, so this view keeps the triangle parent instead.
    allowVoxelChildSuppression = false;
#elif CLOD_UNIFIED_RT
    allowVoxelChildSuppression = allowVoxelChildSuppression && !g_clodUnifiedRt;
#endif
    if (!allowVoxelChildSuppression && ((childGroup.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u))
    {
        return false;
    }

    const float3 childWorldCenter = mul(float4(childGroup.bounds.centerAndRadius.xyz, 1.0f), objectModelMatrix).xyz;
    const float childWorldRadius = childGroup.bounds.centerAndRadius.w * lodUniformScale;
    const float childBoundaryEOD = ProjectedGeometricError(
        childWorldCenter,
        childWorldRadius,
        CLodGroupSelectionError(childGroup, lodCam),
        lodUniformScale,
        lodCam.viewZ,
        lodCam.zNear,
        lodCameraIsOrtho);

    if (childBoundaryEOD <= lodCam.errorOverDistanceThreshold)
    {
        return false;
    }

    uint missingGroup = childGroupGlobalIndex;
    if (CLodRefinedGroupUsable(
        childGroupGlobalIndex,
        childGroup,
        drawRecordIndex,
        viewId,
        requestPriorityErrorOverDistance,
        false,
        missingGroup))
    {
        return true;
    }

    if (emitNonResidentTelemetry)
    {
        WGTelemetryAdd(WG_COUNTER_SEGMENT_EVALUATE_NON_RESIDENT_REFINED_CHILD_THREADS, 1);
    }

    const bool useChildPredictiveBounds = predictiveRadiusWorld < 0.0f;
    CLodRecordShadowRedrawForGroup(
        missingGroup,
        childWorldCenter,
        childWorldRadius,
        childBoundaryEOD,
        useChildPredictiveBounds ? childWorldCenter : predictiveCenterWorld,
        useChildPredictiveBounds ? childWorldRadius : predictiveRadiusWorld,
        lodCam,
        drawRecordIndex,
        viewId);

    return false;
}

// Whether everything a leaf's clusters refine into takes their place. If not, each cluster is decided by itself.
bool CLodRefinedChildSuppressesLeaf(
    ClusterLODNode node,
    float4x4 objectModelMatrix,
    float lodUniformScale,
    ClodCullingCamera lodCam,
    bool lodCameraIsOrtho,
    uint drawRecordIndex,
    uint viewId,
    float errorOverDistance)
{
    const int refinedGroup = CLodLeafRefinedGroup(node);
    bool suppressed = CLodRefinedChildSuppressesParent(
        0u,
        uint(refinedGroup),
        refinedGroup >= 0,
        objectModelMatrix,
        lodUniformScale,
        lodCam,
        lodCameraIsOrtho,
        drawRecordIndex,
        viewId,
        errorOverDistance,
        0.0f.xxx,
        -1.0f,
        true,
        false);
    // The other segments' groups are wanted when the first one's is: the builder joins only those with the same bounds and error.
    const uint more = CLodLeafMoreSegments(node);
    for (uint segment = 1u; segment <= more && suppressed; ++segment)
    {
        const uint next = uint(CLodLoadSegment(node.range.indexOrOffset + segment).refinedGroup);
        uint missingGroup;
        suppressed = CLodRefinedGroupUsable(next, CLodLoadGroup(next), drawRecordIndex, viewId, errorOverDistance, false, missingGroup);
    }
    return suppressed;
}

struct CLodRenderableLeaf
{
    bool valid;
    bool isVoxel;
    bool canRender;
    uint groupGlobalIndex;
    CLodGpuGroup group;
    float errorOverDistance;
};

bool CLodPrepareRenderableLeaf(
    CLodMeshMetadata clodMeshMetadata,
    ClusterLODNode node,
    bool parentAllowsRefine,
    float4x4 objectModelMatrix,
    float lodUniformScale,
    ClodCullingCamera lodCam,
    bool lodCameraIsOrtho,
    bool nodeTouchesDirtyPages,
    bool forceLodDecision,
    uint drawRecordIndex,
    uint viewId,
    out CLodRenderableLeaf leaf)
{
    leaf = (CLodRenderableLeaf)0;
    leaf.groupGlobalIndex = node.range.ownerGroupId;
    leaf.group = CLodLoadNodeGroup(node);
    if (!CLodGroupInViewBranch(leaf.group))
    {
        return false;
    }
    leaf.group = CLodViewGroup(leaf.group);
    leaf.isVoxel = (leaf.group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;

    if (leaf.isVoxel)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_LEAF_RECORDS, 1);
    }

    const float3 groupWorldCenter = mul(float4(leaf.group.bounds.centerAndRadius.xyz, 1.0f), objectModelMatrix).xyz;
    const float groupWorldRadius = leaf.group.bounds.centerAndRadius.w * lodUniformScale;
    // Meshoptimizer's bidirectional cut must evaluate the same live group
    // boundary here and in the refined-group condition below. Node metrics are
    // conservative BVH data and can predate assembly/voxel boundary rewrites.
    leaf.errorOverDistance = ProjectedGeometricError(
        groupWorldCenter,
        groupWorldRadius,
        CLodGroupSelectionError(leaf.group, lodCam),
        lodUniformScale,
        lodCam.viewZ,
        lodCam.zNear,
        lodCameraIsOrtho);
    const bool wantsRender = forceLodDecision || (parentAllowsRefine && (leaf.errorOverDistance > lodCam.errorOverDistanceThreshold));
    if (!wantsRender)
    {
        WGTelemetryAdd(WG_COUNTER_TRAVERSE_REJECTED_BY_ERROR_RECORDS, 1);
        if (leaf.isVoxel)
        {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_REJECTED_BY_ERROR_RECORDS, 1);
        }
        return false;
    }

    if (!nodeTouchesDirtyPages)
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_REJECTED_CLEAN_PAGES, 1);
        return false;
    }

    leaf.canRender = CLodTouchAndRequestGroupResident(
        leaf.groupGlobalIndex,
        drawRecordIndex,
        viewId,
        leaf.errorOverDistance) && CLodViewCanDrawGroup(leaf.groupGlobalIndex);
    // The clusters it replaces hide once the last of its set is in, and that one's parents are the rest of the set.
    uint missingGroup = leaf.groupGlobalIndex;
    if ((leaf.group.flags & CLOD_GROUP_FLAG_USED_WITH_NEXT) != 0u)
    {
        uint lastOfSet = leaf.groupGlobalIndex + 1u;
        // Sets are far smaller. The bound is for a table that is not what it should be: endless, the loop would hang the GPU.
        [loop]
        for (uint i = 0u; i < 1024u && (CLodLoadGroup(lastOfSet).flags & CLOD_GROUP_FLAG_USED_WITH_NEXT) != 0u; ++i)
        {
            ++lastOfSet;
        }
        if (!CLodTouchAndRequestGroupResident(lastOfSet, drawRecordIndex, viewId, leaf.errorOverDistance))
        {
            leaf.canRender = false;
            missingGroup = lastOfSet;
        }
    }
    if (!leaf.canRender)
    {
        if (leaf.isVoxel)
        {
            WGTelemetryAdd(WG_COUNTER_TRAVERSE_VOXEL_SEGMENT_PAGE_MISSES, 1);
        }
        else
        {
            WGTelemetryAdd(WG_COUNTER_SEGMENT_EVALUATE_NON_RESIDENT_REFINED_CHILD_THREADS, 1);
        }
        // A coarser group stands in for any other missing group. For a root nothing does (a small mesh is often one group), and
        // the caster is missing from the pages this frame renders. One that can never load is not waited for: its pages would
        // stay dirty and be rendered every frame.
        if (!g_clodRequestOnly && leaf.group.parentGroupId < 0 && !CLodGroupIsUnloadable(leaf.group))
        {
            CLodNoteVirtualShadowWorkDropped(1u);
        }
        else if ((leaf.group.flags & CLOD_GROUP_FLAG_NO_STAND_IN) != 0u &&
            !CLodRecordShadowRedrawForGroup(missingGroup, groupWorldCenter, groupWorldRadius, leaf.errorOverDistance,
                groupWorldCenter, groupWorldRadius, lodCam, drawRecordIndex, viewId) &&
            !CLodGroupIsUnloadable(leaf.group))
        {
            CLodNoteVirtualShadowWorkDropped(1u);
        }
    }

    leaf.valid = true;
    return true;
}

#endif // CLOD_TRAVERSAL_HLSLI
