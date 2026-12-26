#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterSurfaceFetch.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "CLodShaders/include/visibilityPacking.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "OitShaders/include/oitFragment.hlsli"
#include "CLodShaders/include/clodTransparentSurface.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"

[shader("pixel")]
void AVBOITCapturePSMain(VisBufferPSInput input, bool isFrontFace : SV_IsFrontFace, uint primID : SV_PrimitiveID)
{
    ConstantBuffer<ClodFrameConstants> perFrameBuffer = ClodFrame();
    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];

    const ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[input.viewID];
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
    ClodHostRasterCoverage(CLodRasterSampleFromInput(input, isFrontFace));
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

    // The surface's throughput Q alone (clod.material.resolve's ClodHostEvaluateThroughput): a fragment that passes everything
    // has no extinction to add (the shade raster still shades it where it covers).
    ClodHostThroughput throughput;
    float linearDepth;
    if (!ClodLoadTransparentThroughput(input, pixel, !isFrontFace, primID, throughput, linearDepth))
    {
        return;
    }
    const float3 through = saturate(ClodHostThroughputThrough(throughput));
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
    OitWriteOccupancy(lowPixel, linearDepth);
#else
#if defined(CLOD_AVBOIT_LOW_RES_RASTER)
    const float lowResolutionPixelCoverage = 1.0f;
#else
    const float lowResolutionPixelCoverage = rcp((float)(
        AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR *
        AVBOIT_DEFAULT_DOWNSAMPLE_FACTOR));
#endif
    OitCaptureExtinction(lowPixel, linearDepth, through, lowResolutionPixelCoverage);
#endif
}
