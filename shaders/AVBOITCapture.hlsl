#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterSurfaceFetch.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "CLodShaders/include/visibilityPacking.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#define OIT_FRAGMENT_EXPECTED_VERSION 3 // oit.fragment.v3
#include "OitShaders/include/oitFragment.hlsli"
#include "CLodShaders/include/clodTransparentSurface.hlsli"
#include "CLodHost/clod_material_shade.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"

[shader("pixel")]
#if defined(CLOD_AVBOIT_FORWARD_TRANSPARENT)
void AVBOITCapturePSMain(VisBufferPSInput input, bool isFrontFace : SV_IsFrontFace)
#else
void AVBOITCapturePSMain(VisBufferPSInput input, bool isFrontFace : SV_IsFrontFace, uint primID : SV_PrimitiveID)
#endif
{
    ConstantBuffer<ClodFrameConstants> perFrameBuffer = ClodFrame();
    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];

#if defined(CLOD_AVBOIT_FORWARD_TRANSPARENT)
    const ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[input.viewID];
#else
    const ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[input.viewID];
#endif
    if (viewRasterInfo.opaqueVisibilitySRVDescriptorIndex == 0xFFFFFFFFu)
    {
        return;
    }

    const uint2 rasterPixel = input.position.xy;
    if (rasterPixel.x < viewRasterInfo.scissorMinX ||
        rasterPixel.y < viewRasterInfo.scissorMinY ||
        rasterPixel.x >= viewRasterInfo.scissorMaxX ||
        rasterPixel.y >= viewRasterInfo.scissorMaxY)
    {
        return;
    }

#if defined(CLOD_AVBOIT_LOW_RES_RASTER)
    const uint2 lowPixel = rasterPixel;
    const uint2 pixel = min(
        rasterPixel * AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR +
            AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR / 2u,
        uint2(perFrameBuffer.screenResX - 1u, perFrameBuffer.screenResY - 1u));
#else
    const uint2 pixel = rasterPixel;
#endif

#if defined(PSO_ALPHA_TEST)
#if defined(CLOD_AVBOIT_FORWARD_TRANSPARENT)
    ClodHostAlphaTest(input.rasterMaterial, input.texcoord);
#else
    ClodHostAlphaTest(input.rasterMaterial, input.texcoord);
#endif
#endif

    Texture2D<uint64_t> opaqueVisibility =
        ResourceDescriptorHeap[NonUniformResourceIndex(viewRasterInfo.opaqueVisibilitySRVDescriptorIndex)];
    const uint64_t opaqueVisKey = opaqueVisibility[pixel];
    if (opaqueVisKey != 0xFFFFFFFFFFFFFFFFu)
    {
        float opaqueDepth;
        uint opaqueClusterIndex;
        uint opaquePrimID;
        UnpackVisKey(opaqueVisKey, opaqueDepth, opaqueClusterIndex, opaquePrimID);
        if (input.linearDepth >= opaqueDepth)
        {
            return;
        }
    }

    ClodHostSurface sample;
#if defined(CLOD_AVBOIT_FORWARD_TRANSPARENT)
    if (!ClodLoadTransparentSurface(input, pixel, !isFrontFace, sample))
#else
    if (!ClodLoadTransparentSurface(input, pixel, !isFrontFace, primID, sample))
#endif
    {
        return;
    }

    // The surface's throughput Q (clod.material.shade.v2): a fragment that passes everything adds nothing.
    const float3 through = saturate(ClodHostSurfaceThrough(sample));
    if (all(through >= 1.0f))
    {
        return;
    }

#if !defined(CLOD_AVBOIT_LOW_RES_RASTER)
    const uint2 lowPixel = pixel / AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR;
#endif
    if (any(lowPixel >= OitLowResolutionSize()))
    {
        return;
    }

#if defined(CLOD_AVBOIT_VBOIT_OCCUPANCY_ONLY)
    OitWriteOccupancy(lowPixel, ClodHostSurfaceLinearDepth(sample));
#else
#if defined(CLOD_AVBOIT_LOW_RES_RASTER)
    const float lowResolutionPixelCoverage = 1.0f;
#else
    const float lowResolutionPixelCoverage = rcp((float)(
        AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR *
        AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR));
#endif
    OitCaptureExtinction(lowPixel, ClodHostSurfaceLinearDepth(sample), through, lowResolutionPixelCoverage);
#endif
}
