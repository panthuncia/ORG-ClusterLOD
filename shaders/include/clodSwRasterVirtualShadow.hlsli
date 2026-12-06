#ifndef CLOD_SW_RASTER_VIRTUAL_SHADOW_HLSLI
#define CLOD_SW_RASTER_VIRTUAL_SHADOW_HLSLI

// Virtual shadow output for the software rasterizer. Requires vsmClipmap.hlsli,
// clodVirtualShadowDepth.hlsli and the raster or work-graph root constants.

#if defined(CLOD_SW_RASTER_EMBEDDED_WORK_GRAPH)
#define CLOD_SW_VSM_PAGE_TABLE_DESCRIPTOR_INDEX CLOD_WG_VIRTUAL_SHADOW_PAGE_TABLE_UAV_DESCRIPTOR_INDEX
#define CLOD_SW_VSM_STATIC_PAGES_DESCRIPTOR_INDEX CLOD_WG_VIRTUAL_SHADOW_PHYSICAL_PAGES_UAV_DESCRIPTOR_INDEX
#define CLOD_SW_VSM_DYNAMIC_PAGES_DESCRIPTOR_INDEX CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_PAGES_UAV_DESCRIPTOR_INDEX
#else
#define CLOD_SW_VSM_PAGE_TABLE_DESCRIPTOR_INDEX CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX
#define CLOD_SW_VSM_STATIC_PAGES_DESCRIPTOR_INDEX CLOD_RASTER_VIRTUAL_SHADOW_PHYSICAL_PAGES_DESCRIPTOR_INDEX
#define CLOD_SW_VSM_DYNAMIC_PAGES_DESCRIPTOR_INDEX CLOD_RASTER_VIRTUAL_SHADOW_DYNAMIC_PAGES_DESCRIPTOR_INDEX
#endif

// The slice a view renders: one load of Vsm::ViewSlices.
bool SWFindVirtualShadowClipmapInfo(
    uint viewID,
    StructuredBuffer<uint> viewSlices,
    StructuredBuffer<VsmClipmapInfo> clipmapInfos,
    out VsmClipmapInfo clipmapInfo)
{
    return VsmTryGetClipmapInfoForView(viewID, viewSlices, clipmapInfos, clipmapInfo);
}

// A cluster's slice, resolved once per lane by the caller rather than per texel.
struct SWVirtualShadowTarget
{
    VsmClipmapInfo clipmapInfo;
    // Power-of-two layouts (the fixed 128-page table of 128-texel pages, a power-of-two atlas)
    // address texels with shifts and masks. The general path's float UVs and integer divisions
    // give the same coordinates there, and stay for any other layout.
    bool powerOfTwo;
    uint2 pageWrapOffset;
    uint pageTableMask;
    uint atlasPagesWide;
    uint atlasPagesWideShift;
};

SWVirtualShadowTarget SWBuildVirtualShadowTarget(VsmClipmapInfo clipmapInfo)
{
    SWVirtualShadowTarget target;
    target.clipmapInfo = clipmapInfo;
    const uint pageTableResolution = kVsmMaxPageTableResolution;
    // The static and dynamic atlases have the same layout.
    RWTexture2D<uint> staticPages = ResourceDescriptorHeap[CLOD_SW_VSM_STATIC_PAGES_DESCRIPTOR_INDEX];
    uint atlasWidth, atlasHeight;
    staticPages.GetDimensions(atlasWidth, atlasHeight);
    const uint atlasPagesWide = atlasWidth / kVsmPhysicalPageSize;
    target.powerOfTwo = atlasPagesWide != 0u && (atlasPagesWide & (atlasPagesWide - 1u)) == 0u;
    target.atlasPagesWide = atlasPagesWide;
    target.pageTableMask = pageTableResolution - 1u;
    target.pageWrapOffset = uint2(clipmapInfo.pageOffsetX, clipmapInfo.pageOffsetY);
    target.atlasPagesWideShift = firstbitlow(atlasPagesWide);
    return target;
}

// A triangle's page, when its texel rectangle lies in one page: the per-triangle test has read the
// entry, so its texels need no page table load of their own.
struct SWVirtualShadowTrianglePage
{
    bool single;
    uint3 pageCoords;
    uint pageEntry;
};

uint2 SWVirtualShadowWrappedPageOfTexel(uint2 virtualTexelCoords, SWVirtualShadowTarget target)
{
    return ((virtualTexelCoords / kVsmPhysicalPageSize) - target.pageWrapOffset) & target.pageTableMask;
}

// Whether any page under the texel rectangle can be rastered, and the page if there is only one.
bool SWVirtualShadowResolveTrianglePages(
    uint2 minPixel,
    uint2 maxPixel,
    SWVirtualShadowTarget target,
    bool dynamicLayer,
    RWTexture2DArray<uint> pageTable,
    out SWVirtualShadowTrianglePage trianglePage)
{
    trianglePage = (SWVirtualShadowTrianglePage)0;
    const VsmClipmapInfo clipmapInfo = target.clipmapInfo;
    if (target.powerOfTwo)
    {
        const uint2 minTexel = min(minPixel, kVsmFixedVirtualResolution - 1u);
        const uint2 maxTexel = min(maxPixel, kVsmFixedVirtualResolution - 1u);
        if (all((minTexel / kVsmPhysicalPageSize) == (maxTexel / kVsmPhysicalPageSize)))
        {
            const uint3 pageCoords = uint3(SWVirtualShadowWrappedPageOfTexel(minTexel, target), clipmapInfo.pageTableLayer);
            const uint pageEntry = pageTable[pageCoords];
            trianglePage.single = true;
            trianglePage.pageCoords = pageCoords;
            trianglePage.pageEntry = pageEntry;
            return VsmPageEntryCanRasterLayer(pageEntry, dynamicLayer);
        }
    }
    return VsmAnyRenderablePageInPixelRect(minPixel, maxPixel, clipmapInfo, dynamicLayer, pageTable);
}

// A covered texel's place in the physical atlas.
struct SWVirtualShadowTexel
{
    uint3 pageCoords;
    uint pageEntry;
    uint physicalPageIndex;
    uint2 atlasPixel;
};

// False when the texel's page cannot be rastered this frame.
bool SWResolveVirtualShadowTexel(
    uint2 pixel,
    SWVirtualShadowTarget target,
    SWVirtualShadowTrianglePage trianglePage,
    bool dynamicLayer,
    out SWVirtualShadowTexel texel)
{
    texel = (SWVirtualShadowTexel)0;
    const VsmClipmapInfo clipmapInfo = target.clipmapInfo;
    uint2 virtualTexelCoords;
    if (trianglePage.single)
    {
        // Single-page triangles are only resolved on the power-of-two path.
        virtualTexelCoords = min(pixel, kVsmFixedVirtualResolution - 1u);
        texel.pageCoords = trianglePage.pageCoords;
        texel.pageEntry = trianglePage.pageEntry;
    }
    else
    {
        uint2 wrappedPageCoords;
        if (target.powerOfTwo)
        {
            virtualTexelCoords = min(pixel, kVsmFixedVirtualResolution - 1u);
            wrappedPageCoords = SWVirtualShadowWrappedPageOfTexel(virtualTexelCoords, target);
        }
        else
        {
            const float2 shadowUv = saturate((float2(pixel) + 0.5f) / max((float)kVsmFixedVirtualResolution, 1.0f));
            wrappedPageCoords = VsmWrappedPageCoords(
                VsmVirtualPageCoordsFromUv(shadowUv, clipmapInfo), clipmapInfo);
            virtualTexelCoords = VsmVirtualTexelCoordsFromUv(shadowUv, clipmapInfo);
        }
        RWTexture2DArray<uint> pageTable = ResourceDescriptorHeap[CLOD_SW_VSM_PAGE_TABLE_DESCRIPTOR_INDEX];
        texel.pageCoords = uint3(wrappedPageCoords, clipmapInfo.pageTableLayer);
        texel.pageEntry = pageTable[texel.pageCoords];
    }
    if (!VsmPageEntryCanRasterLayer(texel.pageEntry, dynamicLayer))
    {
        return false;
    }

    texel.physicalPageIndex = texel.pageEntry & kVsmPhysicalPageIndexMask;
    texel.atlasPixel = target.powerOfTwo
        ? uint2(
            (texel.physicalPageIndex & (target.atlasPagesWide - 1u)) * kVsmPhysicalPageSize +
                (virtualTexelCoords.x % kVsmPhysicalPageSize),
            (texel.physicalPageIndex >> target.atlasPagesWideShift) * kVsmPhysicalPageSize +
                (virtualTexelCoords.y % kVsmPhysicalPageSize))
        : VsmPhysicalAtlasPixel(texel.physicalPageIndex, virtualTexelCoords, target.atlasPagesWide);
    return true;
}

RWTexture2D<uint> SWVirtualShadowPhysicalPages(bool dynamicLayer)
{
    return ResourceDescriptorHeap[
        dynamicLayer
            ? CLOD_SW_VSM_DYNAMIC_PAGES_DESCRIPTOR_INDEX
            : CLOD_SW_VSM_STATIC_PAGES_DESCRIPTOR_INDEX];
}

uint SWEncodeVirtualShadowTexelDepth(
    SWVirtualShadowTexel texel,
    SWVirtualShadowTarget target,
    float linearDepth,
    bool dynamicLayer)
{
    const float pageSpaceLinearDepth = dynamicLayer
        ? VsmDepthToCachedPageSpace(
            linearDepth,
            texel.physicalPageIndex)
        : linearDepth;
    return VsmEncodeDepth(pageSpaceLinearDepth, target.clipmapInfo);
}

// Whether a texel already holds depth at or nearer than encodedDepth. Depths only decrease during
// the raster, so a stale read is never nearer than the truth: a true result is always right, and a
// false one only costs the work it would have saved.
bool SWVirtualShadowTexelOccluded(SWVirtualShadowTexel texel, uint encodedDepth, bool dynamicLayer)
{
    return SWVirtualShadowPhysicalPages(dynamicLayer)[texel.atlasPixel] <= encodedDepth;
}

void SWCommitVirtualShadowTexel(SWVirtualShadowTexel texel, uint encodedDepth, bool dynamicLayer)
{
    InterlockedMin(SWVirtualShadowPhysicalPages(dynamicLayer)[texel.atlasPixel], encodedDepth);
    // The bits are only ever set, so an entry that already has them needs no atomic. A stale read
    // costs one redundant OR; without the test every covered texel was an atomic on its page entry.
    const uint contentMask = dynamicLayer
        ? kVsmDynamicContentMask
        : kVsmContentValidMask | kVsmRerenderedThisFrameMask;
    if ((texel.pageEntry & contentMask) != contentMask)
    {
        RWTexture2DArray<uint> pageTable = ResourceDescriptorHeap[CLOD_SW_VSM_PAGE_TABLE_DESCRIPTOR_INDEX];
        uint ignored = 0u;
        InterlockedOr(pageTable[texel.pageCoords], contentMask, ignored);
    }
}

#endif // CLOD_SW_RASTER_VIRTUAL_SHADOW_HLSLI
