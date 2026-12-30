#ifndef CLOD_TRAVERSAL_HLSLI
#define CLOD_TRAVERSAL_HLSLI

// Traversal decisions shared by the culling backends: the LOD error of nodes, links and runs, the replayed top node's occlusion, and
// requests. Which leaves, portals and clusters a view draws: clodPageWalk.hlsli.

#include "CLodShaders/include/clodCullingRecords.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodCullingShadows.hlsli"
#include "CLodShaders/include/clodCullingBounds.hlsli"

static const uint CLOD_STREAM_REQUEST_CAPACITY = (1u << 16);
static const uint CLOD_STREAM_VIEWID_MASK = 0xFFFFu;
static const uint CLOD_STREAM_PRIORITY_SHIFT = 16u;

bool CLodForcedLevelEnabled(CLodMeshMetadata clodMeshMetadata)
{
    const uint forcedDepth = CLOD_WG_FORCED_LEVEL;
    return
        forcedDepth != CLOD_WG_FORCED_LEVEL_DISABLED &&
        forcedDepth < clodMeshMetadata.lodLevelCount;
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
    return
        rec.assemblyTransformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL &&
        CLodNodeIsPartsTop(rec.nodeIdPacked, clodMeshMetadata.rootPageSlot) &&
        CLodWorkGraphOcclusionEnabled();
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

// Unified main view, per thread: whether the record being culled is of a draw the BVH covers, and whether its work may
// note and request pages. Off screen, as in the ray tracing view, it uses what raster keeps resident.
static bool g_clodUnifiedRt = false;
static bool g_clodMayStream = true;
// Unified main view, per thread: the record is of a ray-tracing-only workload (pure compute: CLOD_WALK_RASTER_DONE), so its clusters go to the ray tracing view's list only.
static bool g_clodRtOnly = false;
// Per thread: rays are done with the record, and it goes on as raster's alone (CLOD_WALK_RAYS_DONE).
static bool g_clodRaysDone = false;

// Whether this traversal can ask for pages at all.
bool CLodMayRequestPages()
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

#endif // CLOD_TRAVERSAL_HLSLI
