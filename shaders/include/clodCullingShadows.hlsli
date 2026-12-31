#ifndef CLOD_CULLING_SHADOWS_HLSLI
#define CLOD_CULLING_SHADOWS_HLSLI

// Virtual shadow map tests of culling: the slice a view renders, page and receiver tests, blocks, and predictive invalidation.

#include "CLodShaders/include/clodCullingTelemetry.hlsli"
#include "CLodShaders/include/vertexFlags.hlsli"

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
static const uint CLOD_VIRTUAL_SHADOW_PREDICTIVE_CANDIDATE_CAPACITY = (1u << 16);
#endif

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
// The slice viewId renders (Vsm::ViewSlices): kVsmInvalidSlice when it renders none. A caller that
// tests one view many times (a node's children, a run's meshlets) resolves it once and passes it to the *InClip
// helpers, which load the slice's info by index.
uint CLodVirtualShadowClipmapIndexForView(uint viewId)
{
    StructuredBuffer<uint> viewSlices = VsmViewSlicesBuffer();
    return VsmFindClipmapIndexForView(viewId, viewSlices);
}

bool CLodVirtualShadowLoadClipmap(uint clipmapIndex, out VsmClipmapInfo clipmapInfo)
{
    if (clipmapIndex >= kVsmMaxSliceCount)
    {
        clipmapInfo = (VsmClipmapInfo)0;
        return false;
    }
    StructuredBuffer<VsmClipmapInfo> clipmapInfos =
        ResourceDescriptorHeap[ResourceDescriptorIndex(Vsm::ClipmapInfo)];
    clipmapInfo = clipmapInfos[clipmapIndex];
    return true;
}

bool CLodVirtualShadowFindClipmapForView(uint viewId, out uint outClipmapIndex, out VsmClipmapInfo outClipmapInfo)
{
    const uint clipmapIndex = CLodVirtualShadowClipmapIndexForView(viewId);
    outClipmapIndex = clipmapIndex < kVsmMaxSliceCount ? clipmapIndex : 0u;
    return CLodVirtualShadowLoadClipmap(clipmapIndex, outClipmapInfo);
}

// The local light face whose LOD this thread evaluates, set by CLodResolveLodViewId; kVsmInvalidSlice
// for a sun clip. Read by CLodVirtualShadowLocalLodErrorScale.
static uint g_clodLocalShadowLodSlice = kVsmInvalidSlice;

// Every LOD camera load goes through here, so this is also where a thread learns which local face its projected
// errors are for.
uint CLodResolveLodViewId(uint cullViewId)
{
    const uint slice = CLodVirtualShadowClipmapIndexForView(cullViewId);
    g_clodLocalShadowLodSlice = (slice >= kVsmFirstLocalSlice && slice < kVsmMaxSliceCount)
        ? slice
        : kVsmInvalidSlice;
    return cullViewId;
}

bool CLodVirtualShadowComputeSphereAabbUvBounds(
    float3 worldCenter,
    float radiusWorld,
    VsmSliceCamera shadowCamera,
    out float2 uvMin,
    out float2 uvMax,
    out bool queryClipped)
{
    float2 ndcMin = float2(1.0e30f, 1.0e30f);
    float2 ndcMax = float2(-1.0e30f, -1.0e30f);
    bool failOpen = false;

    [unroll]
    for (uint cornerIndex = 0u; cornerIndex < 8u; ++cornerIndex)
    {
        const float3 cornerOffset = float3(
            (cornerIndex & 0x1u) != 0u ? radiusWorld : -radiusWorld,
            (cornerIndex & 0x2u) != 0u ? radiusWorld : -radiusWorld,
            (cornerIndex & 0x4u) != 0u ? radiusWorld : -radiusWorld);
        const float4 clipCorner = mul(float4(worldCenter + cornerOffset, 1.0f), shadowCamera.viewProjection);

        float3 ndcCorner = 0.0f.xxx;
        if (VsmSliceCameraIsOrtho(shadowCamera))
        {
            ndcCorner = clipCorner.xyz;
        }
        else
        {
            const float safeW = abs(clipCorner.w);
            if (safeW <= 1.0e-6f || clipCorner.w <= 0.0f || clipCorner.z < 0.0f || clipCorner.z > clipCorner.w)
            {
                failOpen = true;
                break;
            }

            ndcCorner = clipCorner.xyz / clipCorner.w;
        }

        ndcMin = min(ndcMin, ndcCorner.xy);
        ndcMax = max(ndcMax, ndcCorner.xy);
    }

    if (failOpen)
    {
        uvMin = 0.0f.xx;
        uvMax = 1.0f.xx;
        queryClipped = true;
        return true;
    }

    if (ndcMax.x < -1.0f || ndcMin.x > 1.0f ||
        ndcMax.y < -1.0f || ndcMin.y > 1.0f)
    {
        uvMin = 0.0f.xx;
        uvMax = 0.0f.xx;
        queryClipped = false;
        return false;
    }

    queryClipped =
        ndcMin.x < -1.0f || ndcMax.x > 1.0f ||
        ndcMin.y < -1.0f || ndcMax.y > 1.0f;

    ndcMin = clamp(ndcMin, -1.0f.xx, 1.0f.xx);
    ndcMax = clamp(ndcMax, -1.0f.xx, 1.0f.xx);

    uvMin = float2(ndcMin.x * 0.5f + 0.5f, 1.0f - (ndcMax.y * 0.5f + 0.5f));
    uvMax = float2(ndcMax.x * 0.5f + 0.5f, 1.0f - (ndcMin.y * 0.5f + 0.5f));
    return true;
}

bool CLodVirtualShadowDirtyHierarchyAnyHit(
    Texture2DArray<uint> queryTexture,
    uint arrayLayer,
    uint2 baseResolution,
    float2 uvMin,
    float2 uvMax,
    uint hierarchyMask,
    out uint sampledMipLevel)
{
    const float2 clampedUvMin = saturate(uvMin);
    const float2 clampedUvMax = saturate(uvMax);
    const float2 baseResolutionF = float2(baseResolution);
    const float2 minTexel = clamp(baseResolutionF * clampedUvMin, 0.0f.xx, baseResolutionF - 1.0f.xx);
    const float2 maxTexel = clamp(baseResolutionF * clampedUvMax, 0.0f.xx, baseResolutionF - 1.0f.xx);
    const float pixelWidth = max(maxTexel.x - minTexel.x, maxTexel.y - minTexel.y);
    // Select a mip where the conservative query rectangle occupies at most
    // 2x2 hierarchy texels. This preserves the OR hierarchy's no-false-negative
    // property while reducing worst-case texture loads from nine to four.
    const uint sampleWidth = 1u;
    const uint maxMipLevel = firstbithigh(max(baseResolution.x, baseResolution.y));

    sampledMipLevel = min(
        (uint)clamp(ceil(log2(max(pixelWidth, 1.0f))) - log2((float)sampleWidth), 0.0f, (float)maxMipLevel),
        maxMipLevel);

    const int2 quadCornerTexel = int2(minTexel) >> sampledMipLevel;
    const int2 minCornerTexel = int2(minTexel) >> sampledMipLevel;
    const int2 maxCornerTexel = int2(maxTexel) >> sampledMipLevel;
    const int2 atMipPixelWidth = maxCornerTexel - minCornerTexel + 1;
    const int2 texelBounds = max(int2(0, 0), (int2(baseResolution) >> sampledMipLevel) - 1);

    [loop]
    for (uint x = 0u; x <= sampleWidth; ++x)
    {
        [loop]
        for (uint y = 0u; y <= sampleWidth; ++y)
        {
            if ((int)x >= atMipPixelWidth.x || (int)y >= atMipPixelWidth.y)
            {
                continue;
            }

            const int2 sampleTexel = clamp(quadCornerTexel + int2(x, y), int2(0, 0), texelBounds);
            if ((queryTexture.Load(int4(sampleTexel, arrayLayer, sampledMipLevel)) & hierarchyMask) != 0u)
            {
                return true;
            }
        }
    }

    return false;
}

bool CLodVirtualShadowViewHasActivePages(uint viewId, bool dynamicLayer)
{
    uint clipmapIndex = 0u;
    VsmClipmapInfo clipmapInfo;
    if (!CLodVirtualShadowFindClipmapForView(viewId, clipmapIndex, clipmapInfo))
    {
        return true;
    }
    Texture2DArray<uint> dirtyHierarchy =
        ResourceDescriptorHeap[CLOD_WG_SHADOW_DIRTY_HIERARCHY_DESCRIPTOR_INDEX];
    const uint hierarchyTopMip =
        firstbithigh(max(kVsmMaxPageTableResolution, 1u));
    const uint hierarchyMask = dynamicLayer
        ? kVsmHierarchyDynamicMask
        : kVsmHierarchyStaticMask;
    const bool active = (dirtyHierarchy.Load(
        int4(0, 0, clipmapInfo.pageTableLayer, hierarchyTopMip)) & hierarchyMask) != 0u;
    if (active || clipmapIndex < kVsmFirstLocalSlice)
    {
        return active;
    }
    // A local face: mips 1-7 are in its second slice.
    return (dirtyHierarchy.Load(
        int4(0, 0, clipmapInfo.pageTableLayer + 1u, hierarchyTopMip)) & hierarchyMask) != 0u;
}

// Active pages in any layer that a skinned draw of the view can go to (CLodVirtualShadowClipDeformsMesh).
bool CLodVirtualShadowViewHasSkinnedCasterPages(uint viewId)
{
    uint clipmapIndex = 0u;
    VsmClipmapInfo clipmapInfo;
    if (!CLodVirtualShadowFindClipmapForView(viewId, clipmapIndex, clipmapInfo))
    {
        return true;
    }
    const bool dynamicLayer = VsmClipmapUsesDynamicSkinnedCasters(clipmapInfo);
    return CLodVirtualShadowViewHasActivePages(viewId, dynamicLayer) ||
        (dynamicLayer && VsmClipmapDeformationIsAtRest(clipmapInfo) && CLodVirtualShadowViewHasActivePages(viewId, false));
}

bool CLodVirtualShadowViewHasDirtyPages(uint viewId)
{
    return CLodVirtualShadowViewHasActivePages(viewId, false);
}

// The finest mip of a local light face with active pages under a sphere's bounds, or kVsmLocalMipCount
// for none. Mip 0 fills the face's first slice; mips 1-7 share its second. The hierarchy query is conservative, so a
// sphere containing another never gets a coarser mip.
uint CLodVirtualShadowFinestActiveLocalFaceMip(
    float3 worldCenter,
    float radiusWorld,
    uint firstSlice,
    uint hierarchyMask,
    Texture2DArray<uint> dirtyHierarchy)
{
    const uint hierarchyTopMip = firstbithigh(kVsmMaxPageTableResolution);
    const bool mip0Active =
        (dirtyHierarchy.Load(int4(0, 0, firstSlice, hierarchyTopMip)) & hierarchyMask) != 0u;
    const bool coarseMipsActive =
        (dirtyHierarchy.Load(int4(0, 0, firstSlice + 1u, hierarchyTopMip)) & hierarchyMask) != 0u;
    if (!mip0Active && !coarseMipsActive)
    {
        return kVsmLocalMipCount;
    }

    StructuredBuffer<VsmSliceCamera> shadowCameras =
        ResourceDescriptorHeap[ResourceDescriptorIndex(Vsm::SliceCameras)];
    float2 uvMin = 0.0f.xx;
    float2 uvMax = 0.0f.xx;
    bool queryClipped = false;
    if (!CLodVirtualShadowComputeSphereAabbUvBounds(
            worldCenter, radiusWorld, shadowCameras[firstSlice], uvMin, uvMax, queryClipped))
    {
        return kVsmLocalMipCount;
    }

    const uint2 resolution = uint2(kVsmMaxPageTableResolution, kVsmMaxPageTableResolution);
    uint sampledMipLevel = 0u;
    [loop]
    for (uint mip = 0u; mip < kVsmLocalMipCount; ++mip)
    {
        if (!(mip == 0u ? mip0Active : coarseMipsActive))
        {
            continue;
        }
        if (CLodVirtualShadowDirtyHierarchyAnyHit(
                dirtyHierarchy,
                firstSlice + VsmLocalMipSliceOffset(mip),
                resolution,
                VsmLocalMipCanvasUv(uvMin, mip),
                VsmLocalMipCanvasUv(uvMax, mip),
                hierarchyMask,
                sampledMipLevel))
        {
            return mip;
        }
    }
    return kVsmLocalMipCount;
}

bool CLodVirtualShadowBoundsTouchActiveLocalFacePages(
    float3 worldCenter,
    float radiusWorld,
    uint firstSlice,
    uint hierarchyMask,
    Texture2DArray<uint> dirtyHierarchy)
{
    return CLodVirtualShadowFinestActiveLocalFaceMip(worldCenter, radiusWorld, firstSlice, hierarchyMask, dirtyHierarchy) <
        kVsmLocalMipCount;
}

// A local face's LOD threshold is mip 0's texel. A sphere whose finest active mip is m only needs that mip's texels,
// 2^m times larger, so its projected error is scaled by 2^-m: geometry that only renders into coarse mips (a fallback
// page, an upgrade of one) is drawn at their resolution instead of mip 0's. Spheres with no active pages count as the
// coarsest mip. A parent's sphere contains its children's, so its mip is never coarser and the cut stays consistent.
// Both layers' pages count, which can only pick a finer mip than the instance's own layer needs.
float CLodVirtualShadowLocalLodErrorScale(float3 worldCenter, float worldRadius)
{
    if (g_clodLocalShadowLodSlice == kVsmInvalidSlice || !CLodWorkGraphShadowDirtyPageCullingEnabled())
    {
        return 1.0f;
    }
    Texture2DArray<uint> dirtyHierarchy = ResourceDescriptorHeap[CLOD_WG_SHADOW_DIRTY_HIERARCHY_DESCRIPTOR_INDEX];
    const uint mip = min(
        CLodVirtualShadowFinestActiveLocalFaceMip(
            worldCenter,
            worldRadius,
            g_clodLocalShadowLodSlice,
            kVsmHierarchyStaticMask | kVsmHierarchyDynamicMask,
            dirtyHierarchy),
        kVsmLocalMipCount - 1u);
    return exp2(-(float)mip);
}

// For the clip CLodVirtualShadowClipmapIndexForView resolved. For a local light face, finestLocalMip is the finest mip
// with active pages under the bounds (kVsmLocalMipCount when none); for a sun clip it is 0.
bool CLodVirtualShadowBoundsTouchActivePagesInClip(
    float3 worldCenter,
    float radiusWorld,
    uint clipmapIndex,
    bool dynamicLayer,
    out uint finestLocalMip)
{
    finestLocalMip = 0u;
    WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_QUERIES, 1);

    VsmClipmapInfo clipmapInfo;
    if (!CLodVirtualShadowLoadClipmap(clipmapIndex, clipmapInfo))
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_SHADOW_CLIPMAP_MISSES, 1);
        return true;
    }

    Texture2DArray<uint> dirtyHierarchy = ResourceDescriptorHeap[CLOD_WG_SHADOW_DIRTY_HIERARCHY_DESCRIPTOR_INDEX];
    const uint hierarchyTopMip =
        firstbithigh(max(kVsmMaxPageTableResolution, 1u));
    const uint hierarchyMask = dynamicLayer
        ? kVsmHierarchyDynamicMask
        : kVsmHierarchyStaticMask;
    if (clipmapIndex >= kVsmFirstLocalSlice)
    {
        finestLocalMip = CLodVirtualShadowFinestActiveLocalFaceMip(
            worldCenter, radiusWorld, clipmapIndex, hierarchyMask, dirtyHierarchy);
        return finestLocalMip < kVsmLocalMipCount;
    }
    if ((dirtyHierarchy.Load(int4(0, 0, clipmapInfo.pageTableLayer, hierarchyTopMip)) & hierarchyMask) == 0u)
    {
        return false;
    }

    StructuredBuffer<VsmSliceCamera> shadowCameras =
        ResourceDescriptorHeap[ResourceDescriptorIndex(Vsm::SliceCameras)];
    const VsmSliceCamera shadowCamera = shadowCameras[clipmapIndex];

    uint sampledMipLevel = 0u;
    bool queryClipped = false;

    float2 uvMin = 0.0f.xx;
    float2 uvMax = 0.0f.xx;
    const bool queryValid = CLodVirtualShadowComputeSphereAabbUvBounds(
        worldCenter,
        radiusWorld,
        shadowCamera,
        uvMin,
        uvMax,
        queryClipped);
    const bool touchesDirtyPages = queryValid
        ? CLodVirtualShadowDirtyHierarchyAnyHit(
            dirtyHierarchy,
            clipmapInfo.pageTableLayer,
            uint2(kVsmMaxPageTableResolution, kVsmMaxPageTableResolution),
            uvMin,
            uvMax,
            hierarchyMask,
            sampledMipLevel)
        : false;

    if (queryClipped)
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_QUERIES_CLIPPED, 1);
    }
    if (sampledMipLevel > 0u)
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_REGION_COARSE_MIP_CHECKS, 1);
    }
    if (touchesDirtyPages)
    {
        WGTelemetryAdd(WG_COUNTER_CLUSTER_CULL_SHADOW_DIRTY_REGION_HITS, 1);
    }

    return touchesDirtyPages;
}

bool CLodVirtualShadowBoundsTouchActivePagesInClip(
    float3 worldCenter,
    float radiusWorld,
    uint clipmapIndex,
    bool dynamicLayer)
{
    uint finestLocalMip;
    return CLodVirtualShadowBoundsTouchActivePagesInClip(worldCenter, radiusWorld, clipmapIndex, dynamicLayer, finestLocalMip);
}

bool CLodVirtualShadowBoundsTouchActivePages(
    float3 worldCenter,
    float radiusWorld,
    uint viewId,
    bool dynamicLayer)
{
    return CLodVirtualShadowBoundsTouchActivePagesInClip(
        worldCenter, radiusWorld, CLodVirtualShadowClipmapIndexForView(viewId), dynamicLayer);
}

bool CLodVirtualShadowBoundsTouchDirtyPages(float3 worldCenter, float radiusWorld, uint viewId)
{
    return CLodVirtualShadowBoundsTouchActivePages(worldCenter, radiusWorld, viewId, false);
}

// How far a draw's surface can reach past its bounds in a shadow view, in world units. The bounds are the undisplaced mesh's, but
// the Reyes shadow raster writes displaced patches, and only into the pages the draw's records name. 0 where the view draws no
// displacement: a local light's faces, and the sun clips past the fade.
float CLodVirtualShadowDisplacementReach(ClodMeshTemplate meshTemplate, uint viewId, float uniformScale)
{
    const float magnitude =
        ClodHostDisplacementMagnitude(ClodHostLoadDisplacementMaterial(CLodTemplateDisplacementMaterial(meshTemplate)));
    if (!(magnitude > 0.0f))
    {
        return 0.0f;
    }
    const ClodCullingCamera camera = ClodLoadCullingCamera(viewId);
    if (camera.isOrtho == 0u ||
        CLodReyesSphereFullyBeyondCutoff(ClodHostDisplacementFadeStart(), ClodHostDisplacementFadeEnd(), camera, 0.0f.xxx, 0.0f))
    {
        return 0.0f;
    }
    return magnitude * uniformScale;
}

bool CLodVirtualShadowMeshletTouchesDirtyPages(float3 worldCenter, float radiusWorld, uint viewId)
{
    return CLodVirtualShadowBoundsTouchDirtyPages(worldCenter, radiusWorld, viewId);
}

// Whether the clip draws a mesh posed, into its dynamic layer, every frame. Elsewhere it is drawn at its stored positions and
// cached; so is a mesh that only the wind moves, while there is none. Every test of a draw against a clip's layers goes through this.
bool CLodVirtualShadowClipDeformsMesh(uint clipmapIndex, uint meshVertexFlags)
{
    if ((meshVertexFlags & VERTEX_SKINNED) == 0u)
    {
        return false;
    }
    VsmClipmapInfo clipmapInfo;
    if (!CLodVirtualShadowLoadClipmap(clipmapIndex, clipmapInfo))
    {
        // Missing descriptors must remain conservative.
        return true;
    }
    return VsmClipmapUsesDynamicSkinnedCasters(clipmapInfo) &&
        !((meshVertexFlags & VERTEX_TRACED_AT_REST) != 0u && VsmClipmapDeformationIsAtRest(clipmapInfo));
}

bool CLodVirtualShadowViewDeformsMesh(uint viewId, uint meshVertexFlags)
{
    return CLodVirtualShadowClipDeformsMesh(CLodVirtualShadowClipmapIndexForView(viewId), meshVertexFlags);
}

bool CLodVirtualShadowUvBoundsTouchReceiverOccupancy(
    float2 uvMin,
    float2 uvMax,
    uint shadowClipmapIndex,
    VsmClipmapInfo clipmapInfo)
{
    if ((CLOD_WG_FLAGS & CLOD_WG_FLAG_VSM_RECEIVER_SUBPAGE_MASK) == 0u ||
        CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX == 0u ||
        (CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_MODE != 4u &&
            CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_MODE != 8u))
    {
        return true;
    }

    const uint receiverSubpagesPerAxis = CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_MODE;
    WGTelemetryAdd(WG_COUNTER_RECEIVER_SUBPAGE_MESHLET_TESTS, 1u);
    const uint2 minSubpageCoord =
        VsmReceiverSubpageCoordsFromUv(
            uvMin, kVsmMaxPageTableResolution, receiverSubpagesPerAxis);
    const uint2 maxSubpageCoord =
        VsmReceiverSubpageCoordsFromUv(
            uvMax, kVsmMaxPageTableResolution, receiverSubpagesPerAxis);
    const uint2 minPageCoord =
        minSubpageCoord / receiverSubpagesPerAxis;
    const uint2 maxPageCoord =
        maxSubpageCoord / receiverSubpagesPerAxis;
    const uint2 pageCount = maxPageCoord - minPageCoord + 1u;

    // Receiver occupancy is a fine meshlet filter. Large bounds must continue
    // through the existing hierarchy rather than expanding into unbounded
    // per-page loops, which caused the previous traversal regression.
    static const uint kMaxReceiverPagesPerMeshletQuery = 4u;
    if (pageCount.x * pageCount.y > kMaxReceiverPagesPerMeshletQuery)
    {
        return true;
    }

    [loop]
    for (uint pageY = minPageCoord.y; pageY <= maxPageCoord.y; ++pageY)
    {
        [loop]
        for (uint pageX = minPageCoord.x; pageX <= maxPageCoord.x; ++pageX)
        {
            const uint2 pageCoord = uint2(pageX, pageY);
            const uint maskIndex = VsmReceiverPageLinearIndex(
                pageCoord, shadowClipmapIndex);
            uint2 receiverMask = uint2(0u, 0u);
            if (receiverSubpagesPerAxis == 8u)
            {
                StructuredBuffer<uint2> receiverSubpageMasks =
                    ResourceDescriptorHeap[
                        CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX];
                receiverMask = receiverSubpageMasks[maskIndex];
            }
            else
            {
                StructuredBuffer<uint> receiverSubpageMasks =
                    ResourceDescriptorHeap[
                        CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX];
                receiverMask.x = receiverSubpageMasks[maskIndex];
            }
            if (!any(receiverMask != 0u))
            {
                continue;
            }

            const uint2 meshletMask = VsmReceiverMaskForPageRect(
                minSubpageCoord,
                maxSubpageCoord,
                pageCoord,
                receiverSubpagesPerAxis);
            if (any((receiverMask & meshletMask) != 0u))
            {
                return true;
            }
        }
    }
    WGTelemetryAdd(WG_COUNTER_RECEIVER_SUBPAGE_MESHLET_REJECTS, 1u);
    return false;
}

bool CLodVirtualShadowComputeMeshletBlockCoverage(
    float3 worldCenter,
    float radiusWorld,
    uint shadowClipmapIndex,
    VsmClipmapInfo clipmapInfo,
    out uint2 minPageCoord,
    out uint2 maxPageCoord,
    out uint2 minBlockCoord,
    out uint2 blockCount)
{
    minPageCoord = uint2(0u, 0u);
    maxPageCoord = uint2(0u, 0u);
    minBlockCoord = uint2(0u, 0u);
    blockCount = uint2(0u, 0u);

    if (shadowClipmapIndex >= kVsmMaxSliceCount || !VsmClipmapIsValid(clipmapInfo))
    {
        return false;
    }

    StructuredBuffer<VsmSliceCamera> shadowCameras =
        ResourceDescriptorHeap[ResourceDescriptorIndex(Vsm::SliceCameras)];
    const VsmSliceCamera shadowCamera = shadowCameras[shadowClipmapIndex];

    if (shadowClipmapIndex >= kVsmFirstLocalSlice)
    {
        // A local face: its pages at mip 0, which the block helpers map to each mip. Always the block path (true):
        // a whole-slice record could not say which mip it renders. No blocks when the bounds miss the face.
        float2 faceUvMin = 0.0f.xx;
        float2 faceUvMax = 0.0f.xx;
        bool faceQueryClipped = false;
        if (CLodVirtualShadowComputeSphereAabbUvBounds(
                worldCenter, radiusWorld, shadowCamera, faceUvMin, faceUvMax, faceQueryClipped))
        {
            minPageCoord = VsmVirtualPageCoordsFromUv(faceUvMin, kVsmMaxPageTableResolution);
            maxPageCoord = VsmVirtualPageCoordsFromUv(faceUvMax, kVsmMaxPageTableResolution);
            minBlockCoord = VsmBlockCoordFromPageCoord(minPageCoord);
            blockCount = VsmBlockCoordFromPageCoord(maxPageCoord) - minBlockCoord + 1u;
        }
        return true;
    }

    float2 uvMin = 0.0f.xx;
    float2 uvMax = 0.0f.xx;
    bool queryClipped = false;
    const bool queryValid = CLodVirtualShadowComputeSphereAabbUvBounds(
        worldCenter,
        radiusWorld,
        shadowCamera,
        uvMin,
        uvMax,
        queryClipped);
    if (!queryValid)
    {
        return false;
    }

    minPageCoord = VsmVirtualPageCoordsFromUv(uvMin, clipmapInfo);
    maxPageCoord = VsmVirtualPageCoordsFromUv(uvMax, clipmapInfo);
    minBlockCoord = VsmBlockCoordFromPageCoord(minPageCoord);
    const uint2 maxBlockCoord = VsmBlockCoordFromPageCoord(maxPageCoord);
    blockCount = maxBlockCoord - minBlockCoord + 1u;
    return all(blockCount > uint2(0u, 0u)) &&
        CLodVirtualShadowUvBoundsTouchReceiverOccupancy(
            uvMin, uvMax, shadowClipmapIndex, clipmapInfo);
}

bool CLodVirtualShadowBuildVisibleClusterBlockPayloadWithField(
    uint shadowClipmapIndex,
    uint payloadField,
    uint2 meshletMinPageCoord,
    uint2 meshletMaxPageCoord,
    uint2 blockCoord,
    bool dynamicLayer,
    out uint vsmPayload)
{
    vsmPayload = 0u;
    StructuredBuffer<uint> activeBlockMetadata =
        ResourceDescriptorHeap[
            dynamicLayer
                ? CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX
                : CLOD_WG_VIRTUAL_SHADOW_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX];
    const uint packedActiveRect =
        activeBlockMetadata[VsmBlockLinearIndex(blockCoord, shadowClipmapIndex)];
    if (packedActiveRect == 0xFFFFFFFFu)
    {
        return false;
    }
    const uint2 blockOriginPageCoord = VsmBlockOriginFromBlockCoord(blockCoord);
    if (any(meshletMaxPageCoord < blockOriginPageCoord) ||
        any(meshletMinPageCoord > blockOriginPageCoord + kVsmBlockPagesPerAxis - 1u))
    {
        return false;
    }
    const uint2 meshletMinLocalPageCoord =
        max(meshletMinPageCoord, blockOriginPageCoord) - blockOriginPageCoord;
    const uint2 meshletMaxLocalPageCoord =
        min(meshletMaxPageCoord, blockOriginPageCoord + kVsmBlockPagesPerAxis - 1u) -
        blockOriginPageCoord;
    if (any(meshletMinLocalPageCoord > meshletMaxLocalPageCoord))
    {
        return false;
    }
    // Only the active pages under the meshlet: its rect can meet the block's active rect over inactive pages alone,
    // and a record there draws nothing. The record's rect (and its clip distances) bound just the pages it can write.
    const uint overlappedActivePages =
        VsmBlockPageRectMask(meshletMinLocalPageCoord, meshletMaxLocalPageCoord) &
        VsmBlockActivePageMask(packedActiveRect);
    if (overlappedActivePages == 0u)
    {
        return false;
    }
    uint2 minLocalPageCoord;
    uint2 maxLocalPageCoord;
    VsmBlockPageMaskBounds(overlappedActivePages, minLocalPageCoord, maxLocalPageCoord);

    vsmPayload = CLodPackVisibleClusterVsmPayloadForBlock(
        payloadField,
        blockCoord,
        minLocalPageCoord,
        maxLocalPageCoord,
        false);
    if (dynamicLayer)
    {
        vsmPayload = CLodVisibleClusterMarkDynamicShadowPayload(vsmPayload);
    }
    return true;
}

bool CLodVirtualShadowBuildVisibleClusterBlockPayload(
    uint shadowClipmapIndex,
    uint2 meshletMinPageCoord,
    uint2 meshletMaxPageCoord,
    uint2 blockCoord,
    bool dynamicLayer,
    out uint vsmPayload)
{
    return CLodVirtualShadowBuildVisibleClusterBlockPayloadWithField(
        shadowClipmapIndex, shadowClipmapIndex, meshletMinPageCoord, meshletMaxPageCoord, blockCoord, dynamicLayer, vsmPayload);
}

// A meshlet's page rectangle at a local face's mip, in the canvas of the slice that holds the mip. facePageMin/Max are
// its pages at mip 0.
void CLodVirtualShadowLocalMipPageRect(uint2 facePageMin, uint2 facePageMax, uint mip, out uint2 pageMin, out uint2 pageMax)
{
    const uint2 origin = VsmLocalMipPageOrigin(mip);
    pageMin = origin + (facePageMin >> mip);
    pageMax = origin + (facePageMax >> mip);
}

// Visible-cluster records for a meshlet in a local face: one per active block of every mip, each naming its mip. A
// meshlet renders into every mip whose pages need it; each mip's cache must hold all its casters. Count and emit walk
// the same blocks in the same order.
uint CLodVirtualShadowCountLocalFaceBlocksForMeshlet(
    uint firstSlice,
    uint2 facePageMin,
    uint2 facePageMax,
    uint2 faceBlockCount,
    bool dynamicLayer)
{
    if (any(faceBlockCount == 0u))
    {
        return 0u;
    }
    uint activeBlockCount = 0u;
    [loop]
    for (uint mip = 0u; mip < kVsmLocalMipCount; ++mip)
    {
        uint2 pageMin;
        uint2 pageMax;
        CLodVirtualShadowLocalMipPageRect(facePageMin, facePageMax, mip, pageMin, pageMax);
        const uint slice = firstSlice + VsmLocalMipSliceOffset(mip);
        const uint2 minBlock = VsmBlockCoordFromPageCoord(pageMin);
        const uint2 maxBlock = VsmBlockCoordFromPageCoord(pageMax);
        [loop]
        for (uint blockY = minBlock.y; blockY <= maxBlock.y; ++blockY)
        {
            [loop]
            for (uint blockX = minBlock.x; blockX <= maxBlock.x; ++blockX)
            {
                uint vsmPayload = 0u;
                if (CLodVirtualShadowBuildVisibleClusterBlockPayloadWithField(
                        slice,
                        CLodVisibleClusterVsmFieldForLocalMip(mip),
                        pageMin,
                        pageMax,
                        uint2(blockX, blockY),
                        dynamicLayer,
                        vsmPayload))
                {
                    activeBlockCount++;
                }
            }
        }
    }
    return activeBlockCount;
}

uint CLodVirtualShadowCountVisibleClusterBlocksForMeshlet(
    uint shadowClipmapIndex,
    uint2 meshletMinPageCoord,
    uint2 meshletMaxPageCoord,
    uint2 minBlockCoord,
    uint2 blockCount,
    bool dynamicLayer)
{
    if (shadowClipmapIndex >= kVsmFirstLocalSlice)
    {
        return CLodVirtualShadowCountLocalFaceBlocksForMeshlet(
            shadowClipmapIndex, meshletMinPageCoord, meshletMaxPageCoord, blockCount, dynamicLayer);
    }
    uint activeBlockCount = 0u;
    const uint totalBlockCount = blockCount.x * blockCount.y;
    [loop]
    for (uint blockLinearIndex = 0u; blockLinearIndex < totalBlockCount; ++blockLinearIndex)
    {
        const uint2 blockCoord = uint2(blockLinearIndex % blockCount.x, blockLinearIndex / blockCount.x) + minBlockCoord;
        uint vsmPayload = 0u;
        if (CLodVirtualShadowBuildVisibleClusterBlockPayload(
                shadowClipmapIndex,
                meshletMinPageCoord,
                meshletMaxPageCoord,
                blockCoord,
                dynamicLayer,
                vsmPayload))
        {
            activeBlockCount++;
        }
    }
    return activeBlockCount;
}

bool CLodVirtualShadowMeshletTouchesActiveBlock(
    uint shadowClipmapIndex,
    uint2 minBlockCoord,
    uint2 blockCount,
    bool dynamicLayer,
    bool staticLayerAlreadyTestedByDirtyHierarchy)
{
#ifndef CLOD_VSM_SW_ACTIVE_BLOCK_CULL_MODE
// 0: disabled; 1: scan both active-block layers; 2: reuse the static dirty
// hierarchy result and scan only dynamic/visited blocks when possible.
#define CLOD_VSM_SW_ACTIVE_BLOCK_CULL_MODE 2
#endif

#if CLOD_VSM_SW_ACTIVE_BLOCK_CULL_MODE == 0
    return true;
#elif CLOD_VSM_SW_ACTIVE_BLOCK_CULL_MODE == 2
    if (!dynamicLayer && staticLayerAlreadyTestedByDirtyHierarchy)
    {
        return true;
    }
#endif

    StructuredBuffer<uint> activeBlockMetadata =
        ResourceDescriptorHeap[
            dynamicLayer
                ? CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX
                : CLOD_WG_VIRTUAL_SHADOW_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX];
    const uint totalBlockCount = blockCount.x * blockCount.y;
    [loop]
    for (uint blockLinearIndex = 0u; blockLinearIndex < totalBlockCount; ++blockLinearIndex)
    {
        const uint2 blockCoord =
            uint2(blockLinearIndex % blockCount.x, blockLinearIndex / blockCount.x) + minBlockCoord;
        if (activeBlockMetadata[
                VsmBlockLinearIndex(blockCoord, shadowClipmapIndex)] != 0xFFFFFFFFu)
        {
            return true;
        }
    }
    return false;
}

void CLodVirtualShadowEmitVisibleClusterBlocksForMeshlet(
    globallycoherent RWByteAddressBuffer visibleClusters,
    RWStructuredBuffer<uint2> visibleClusterTransformIndices,
    uint writeBase,
    uint maxWriteCount,
    uint2 clusterSideBand, // (assembly transform, palette index)
    uint viewId,
    uint drawRecordIndex,
    uint localMeshletIndex,
    uint pageAddress,
    uint shadowClipmapIndex,
    uint2 meshletMinPageCoord,
    uint2 meshletMaxPageCoord,
    uint2 minBlockCoord,
    uint2 blockCount,
    bool dynamicLayer)
{
    if (shadowClipmapIndex >= kVsmFirstLocalSlice)
    {
        if (any(blockCount == 0u))
        {
            return;
        }
        uint localEmittedCount = 0u;
        [loop]
        for (uint mip = 0u; mip < kVsmLocalMipCount; ++mip)
        {
            uint2 pageMin;
            uint2 pageMax;
            CLodVirtualShadowLocalMipPageRect(meshletMinPageCoord, meshletMaxPageCoord, mip, pageMin, pageMax);
            const uint slice = shadowClipmapIndex + VsmLocalMipSliceOffset(mip);
            const uint2 minBlock = VsmBlockCoordFromPageCoord(pageMin);
            const uint2 maxBlock = VsmBlockCoordFromPageCoord(pageMax);
            [loop]
            for (uint blockY = minBlock.y; blockY <= maxBlock.y; ++blockY)
            {
                [loop]
                for (uint blockX = minBlock.x; blockX <= maxBlock.x; ++blockX)
                {
                    uint vsmPayload = 0u;
                    if (!CLodVirtualShadowBuildVisibleClusterBlockPayloadWithField(
                            slice,
                            CLodVisibleClusterVsmFieldForLocalMip(mip),
                            pageMin,
                            pageMax,
                            uint2(blockX, blockY),
                            dynamicLayer,
                            vsmPayload))
                    {
                        continue;
                    }
                    if (localEmittedCount < maxWriteCount)
                    {
                        CLodStoreVisibleClusterWithVsmPayloadGloballyCoherent(
                            visibleClusters,
                            writeBase + localEmittedCount,
                            viewId,
                            drawRecordIndex,
                            localMeshletIndex,
                            pageAddress,
                            vsmPayload);
                        visibleClusterTransformIndices[writeBase + localEmittedCount] = clusterSideBand;
                    }
                    localEmittedCount++;
                    if (localEmittedCount == maxWriteCount)
                    {
                        return;
                    }
                }
            }
        }
        return;
    }
    const uint totalBlockCount = blockCount.x * blockCount.y;
    uint emittedCount = 0u;
    [loop]
    for (uint blockLinearIndex = 0u; blockLinearIndex < totalBlockCount; ++blockLinearIndex)
    {
        const uint2 blockCoord = uint2(blockLinearIndex % blockCount.x, blockLinearIndex / blockCount.x) + minBlockCoord;
        uint vsmPayload = 0u;
        if (!CLodVirtualShadowBuildVisibleClusterBlockPayload(
                shadowClipmapIndex,
                meshletMinPageCoord,
                meshletMaxPageCoord,
                blockCoord,
                dynamicLayer,
                vsmPayload))
        {
            continue;
        }

        if (emittedCount < maxWriteCount)
        {
            CLodStoreVisibleClusterWithVsmPayloadGloballyCoherent(
                visibleClusters,
                writeBase + emittedCount,
                viewId,
                drawRecordIndex,
                localMeshletIndex,
                pageAddress,
                vsmPayload);
            visibleClusterTransformIndices[writeBase + emittedCount] = clusterSideBand;
        }
        emittedCount++;
        if (emittedCount == maxWriteCount)
        {
            return;
        }
    }
}

bool CLodVirtualShadowInstanceInvalidatedThisFrame(uint drawRecordIndex)
{
    if (drawRecordIndex >= kVsmMovedInstanceBitCapacity)
    {
        return false;
    }

    StructuredBuffer<uint> invalidatedInstancesBitset =
        ResourceDescriptorHeap[CLOD_WG_SHADOW_INVALIDATED_INSTANCES_DESCRIPTOR_INDEX];
    const uint word = invalidatedInstancesBitset[drawRecordIndex >> 5u];
    return ((word >> (drawRecordIndex & 31u)) & 1u) != 0u;
}
#else
uint CLodResolveLodViewId(uint cullViewId)
{
    return cullViewId;
}

bool CLodVirtualShadowInstanceInvalidatedThisFrame(uint drawRecordIndex)
{
    (void)drawRecordIndex;
    return false;
}
#endif

void CLodStoreVisibleClusterForShadowLayer(
    globallycoherent RWByteAddressBuffer visibleClusters,
    uint clusterIndex,
    uint viewId,
    uint drawRecordIndex,
    uint localMeshletIndex,
    uint pageAddress,
    uint shadowClipmapIndex,
    bool dynamicLayer)
{
    uint payload = CLodBuildVisibleClusterVsmPayloadFromClipmapIndex(shadowClipmapIndex);
    if (dynamicLayer)
    {
        payload = CLodVisibleClusterMarkDynamicShadowPayload(payload);
    }
    CLodStoreVisibleClusterWithVsmPayloadGloballyCoherent(
        visibleClusters,
        clusterIndex,
        viewId,
        drawRecordIndex,
        localMeshletIndex,
        pageAddress,
        payload);
}

#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
struct VsmPredictiveInvalidationCandidate
{
    float4 worldCenterAndRadius;
    uint shadowClipmapIndex;
    uint dependencyKey; // CLod's: the source group
    uint casterKey;     // CLod's: the instance's draw record
    uint observedFrameIndex;
};

void CLodAppendVirtualShadowPredictiveInvalidationCandidate(
    float3 worldCenter,
    float radiusWorld,
    uint shadowViewId,
    uint sourceGroupGlobalIndex,
    uint drawRecordIndex,
    uint coarsestMip)
{
    uint clipmapIndex = 0u;
    VsmClipmapInfo clipmapInfo;
    if (!CLodVirtualShadowFindClipmapForView(shadowViewId, clipmapIndex, clipmapInfo))
    {
        return;
    }

    RWStructuredBuffer<VsmPredictiveInvalidationCandidate> candidateBuffer =
        ResourceDescriptorHeap[CLOD_WG_SHADOW_PREDICTIVE_INVALIDATION_CANDIDATES_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> candidateCount =
        ResourceDescriptorHeap[CLOD_WG_SHADOW_PREDICTIVE_INVALIDATION_CANDIDATE_COUNT_DESCRIPTOR_INDEX];

    uint candidateIndex = 0u;
    InterlockedAdd(candidateCount[0], 1u, candidateIndex);
    if (candidateIndex < CLOD_VIRTUAL_SHADOW_PREDICTIVE_CANDIDATE_CAPACITY)
    {
        ConstantBuffer<ClodFrameConstants> perFrameBuffer =
            ClodFrame();
        VsmPredictiveInvalidationCandidate candidate;
        candidate.worldCenterAndRadius = float4(worldCenter, radiusWorld);
        candidate.shadowClipmapIndex = VsmPackCandidateSlice(clipmapIndex, coarsestMip);
        candidate.dependencyKey = sourceGroupGlobalIndex;
        candidate.casterKey = drawRecordIndex;
        candidate.observedFrameIndex = perFrameBuffer.frameIndex;
        candidateBuffer[candidateIndex] = candidate;
    }
}
#endif

#endif // CLOD_CULLING_SHADOWS_HLSLI
