#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterSurfaceFetch.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "CLodShaders/include/visibilityPacking.hlsli"
#include "OitShaders/include/oitFragment.hlsli"
#include "CLodShaders/include/clodTransparentSurface.hlsli"
#include "CLodHost/clod_material_shade.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"

struct AVBOITShadeOutput
{
    float4 accumulation : SV_Target0;
    float4 normalization : SV_Target1;
    float4 shadingExtinction : SV_Target2;
};

AVBOITShadeOutput MakeAVBOITShadeOutput(float4 accumulation, float4 normalization, float4 shadingExtinction)
{
    AVBOITShadeOutput output;
    output.accumulation = accumulation;
    output.normalization = normalization;
    output.shadingExtinction = shadingExtinction;
    return output;
}

// Shading writes the host's buffers (its shadow page requests, its texture feedback), so the depth test has to be asked for ahead of
// it: a fragment behind the early depth would otherwise be shaded and ask for what nobody sees. The pass writes no depth.
[shader("pixel")]
[earlydepthstencil]
AVBOITShadeOutput AVBOITShadePSMain(VisBufferPSInput input, bool isFrontFace : SV_IsFrontFace, uint primID : SV_PrimitiveID)
{
    ConstantBuffer<ClodFrameConstants> perFrameBuffer = ClodFrame();
    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];

    const ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[input.viewID];
    if (viewRasterInfo.opaqueVisibilitySRVDescriptorIndex == 0xFFFFFFFFu)
    {
        return MakeAVBOITShadeOutput(0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx);
    }

    const uint2 pixel = input.position.xy;
    if (pixel.x < viewRasterInfo.scissorMinX ||
        pixel.y < viewRasterInfo.scissorMinY ||
        pixel.x >= viewRasterInfo.scissorMaxX ||
        pixel.y >= viewRasterInfo.scissorMaxY)
    {
        return MakeAVBOITShadeOutput(0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx);
    }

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
            return MakeAVBOITShadeOutput(0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx);
        }
    }

    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera mainCamera = cameras[perFrameBuffer.mainCameraIndex];

    ClodHostSurface sample;
    if (!ClodLoadTransparentSurface(input, pixel, !isFrontFace, primID, sample))
    {
        return MakeAVBOITShadeOutput(0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx);
    }
    const float linearDepth = ClodHostSurfaceLinearDepth(sample);

    // Coverage, not the throughput, decides that a fragment adds nothing: a clear surface passes everything and still reflects.
    const float3 through = saturate(ClodHostSurfaceThrough(sample));
    if (ClodHostSurfaceCoverage(sample) <= 0.0f)
    {
        return MakeAVBOITShadeOutput(0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx);
    }

    float3 transmittance;
    if (!OitShadeTransmittance(pixel, linearDepth, transmittance))
    {
        return MakeAVBOITShadeOutput(0.0f.xxxx, 0.0f.xxxx, 0.0f.xxxx);
    }

    const ClodHostShadingOptions shadingOptions = ClodHostMakeShadingOptions(
        (CLOD_RASTER_SHADING_FLAGS & CLOD_SHADING_FLAG_SHADOW_MAP) != 0u, (CLOD_RASTER_SHADING_FLAGS & CLOD_SHADING_FLAG_PUNCTUAL_LIGHTS) != 0u);
    // Premultiplied by the surface's coverage (clod.material.shade), as oit.fragment takes it.
    const float3 radiance = ClodHostShadeSurface(sample, mainCamera, pixel, isFrontFace, shadingOptions);
    float4 accumulation;
    float4 normalization;
    float4 shadingExtinction;
    OitShadeOutputs(through, radiance, transmittance, accumulation, normalization, shadingExtinction);
    return MakeAVBOITShadeOutput(accumulation, normalization, shadingExtinction);
}
