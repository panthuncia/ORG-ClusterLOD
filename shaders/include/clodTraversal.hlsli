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
    const float denom = max(-centerViewZ - worldRadius, zNear);

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    return worldSpaceError / denom * CLodVirtualShadowLocalLodErrorScale(worldCenter, worldRadius);
#else
    return worldSpaceError / denom;
#endif
}

#if CLOD_RT_VIEW || CLOD_UNIFIED_RT
// How far, in radii, a sphere may be behind a side of the view and still count as within: half as far again as the projection's scale, and in
// wide views, where that is less, as far as a sphere can touch the side.
float CLodRayViewSlack(float projection)
{
    return max(1.5f * projection, sqrt(1.0f + projection * projection));
}

// The same for rays. Their view has no frustum culling, so it also sees geometry beside and behind the camera. Inside the
// frustum it is identical to raster's, so the two select the same clusters. Outside, secondary rays are all that sees the
// geometry and view depth says nothing about its size, so it uses distance and far less detail: this is what keeps the BVH and
// its streaming requests bounded. Never above raster's.
// A sphere that holds another is never outside the frustum where the other is within it (CLodRayViewSlack): what is below a node would be
// lost otherwise, as the node's error would be measured from outside and that of its clusters from inside.
float CLodRayGeometricError(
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
    const float centerViewZ = dot(float4(worldCenter, 1.0f), worldToViewZ);
    ConstantBuffer<ClodFrameConstants> perFrame = ClodFrame();
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const uint cameraIndex = perFrame.mainCameraIndex;
    const float3 toCenter = worldCenter - cameras[cameraIndex].positionWorldSpace.xyz;
    const row_major matrix viewInverse = cameras[cameraIndex].viewInverse;
    const row_major matrix projection = cameras[cameraIndex].projection;
    const float viewX = dot(toCenter, viewInverse[0].xyz);
    const float viewY = dot(toCenter, viewInverse[1].xyz);
    const float depth = -dot(toCenter, viewInverse[2].xyz);
    const bool inFrustum = depth + worldRadius > 0.0f
        && abs(viewX) * abs(projection[0][0]) <= depth + worldRadius * CLodRayViewSlack(abs(projection[0][0]))
        && abs(viewY) * abs(projection[1][1]) <= depth + worldRadius * CLodRayViewSlack(abs(projection[1][1]));
    const float denom = inFrustum
        ? max(-centerViewZ - worldRadius, zNear)
        : max(length(toCenter) - worldRadius, zNear) * CLOD_RT_OFFSCREEN_LOD_SCALE;
    return worldSpaceError / denom;
}

// The least and the largest distance that CLodRayGeometricError divides by, for any sphere within this one.
void CLodRayDistances(float3 worldCenter, float worldRadius, float4 worldToViewZ, float zNear, out float least, out float most)
{
    ConstantBuffer<ClodFrameConstants> perFrame = ClodFrame();
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const uint cameraIndex = perFrame.mainCameraIndex;
    const float3 toCenter = worldCenter - cameras[cameraIndex].positionWorldSpace.xyz;
    const row_major matrix viewInverse = cameras[cameraIndex].viewInverse;
    const row_major matrix projection = cameras[cameraIndex].projection;
    const float scaleX = abs(projection[0][0]);
    const float scaleY = abs(projection[1][1]);
    const float across = abs(dot(toCenter, viewInverse[0].xyz)) * scaleX;
    const float up = abs(dot(toCenter, viewInverse[1].xyz)) * scaleY;
    const float depth = -dot(toCenter, viewInverse[2].xyz);
    // A point of the sphere is at most this far nearer to a side than its center; outside, the largest sphere is the last one to be.
    const bool allInside = across <= depth - worldRadius * sqrt(1.0f + scaleX * scaleX) && up <= depth - worldRadius * sqrt(1.0f + scaleY * scaleY);
    const bool allOutside = depth + worldRadius < 0.0f || across > depth + worldRadius * CLodRayViewSlack(scaleX)
        || up > depth + worldRadius * CLodRayViewSlack(scaleY);
    const float viewDepth = -dot(float4(worldCenter, 1.0f), worldToViewZ);
    const float distance = length(toCenter);
    least = max(distance - worldRadius, zNear) * CLOD_RT_OFFSCREEN_LOD_SCALE;
    most = max(distance + worldRadius, zNear) * CLOD_RT_OFFSCREEN_LOD_SCALE;
    if (!allOutside) {
        least = min(least, max(viewDepth - worldRadius, zNear));
    }
    if (allInside) {
        most = max(viewDepth + worldRadius, zNear);
    }
}
#endif

// Unified main view, per thread: which of the two has no use for the record and what is below it (CLOD_WALK_RASTER_DONE,
// CLOD_WALK_RAYS_DONE). Always false in the other views.
static bool g_clodRasterDone = false;
static bool g_clodRaysDone = false;

// What a decision of the walk is asked for, and its answers.
struct CLodWalkFor
{
    bool raster;
    bool rays;
};

CLodWalkFor CLodWalkForOf(bool raster, bool rays)
{
    CLodWalkFor result;
    result.raster = raster;
    result.rays = rays;
    return result;
}

bool CLodWalkForAny(CLodWalkFor asked)
{
    return asked.raster || asked.rays;
}

// What this thread's record is walked for.
CLodWalkFor CLodWalkPurposes()
{
#if CLOD_RT_VIEW
    return CLodWalkForOf(false, true);
#elif CLOD_UNIFIED_RT
    return CLodWalkForOf(!g_clodRasterDone, !g_clodRaysDone);
#else
    return CLodWalkForOf(true, false);
#endif
}

// Whether what is wanted for these asks for pages that are not in. Raster decides what streams in; rays take what is there, unless they
// replace it.
bool CLodWalkAsks(CLodWalkFor wanted)
{
#if !CLOD_RT_VIEW
    return wanted.raster;
#elif CLOD_RT_VIEW_STREAMS
    return wanted.rays;
#else
    return false;
#endif
}

// Whether pages that are in count as used for these. In a walk for both, rays keep what they use though they ask for nothing. Off screen
// that is coarse (CLOD_RT_OFFSCREEN_LOD_SCALE): what raster drew there still goes. Not while memory is short (CLodStreamingSystem::RaysMayKeepPages).
bool CLodWalkKeeps(CLodWalkFor wanted)
{
#if CLOD_UNIFIED_RT
    return wanted.raster || (wanted.rays && (CLOD_WG_FLAGS & CLOD_WG_FLAG_RAYS_KEEP_PAGES) != 0u);
#else
    return CLodWalkAsks(wanted);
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
