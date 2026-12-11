// Each fragment is shaded here, through the host's clod.material.shade.v2 as AVBOIT's shading raster does (AVBOITShade.hlsl), and
// its node keeps the two oit.fragment.v3 values; the resolve sorts the nodes and composites them. A host's forward bucket (a
// material program, CLodRasterBucketTraitShadingVariant) shades with its own kernel, so deep visibility and AVBOIT share it.
// Transparent fragments lie anywhere in front of the opaque surface: read the light grid's forward runs (lightGrid.hlsli).
#define LIGHT_GRID_FORWARD 1
#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterSurfaceFetch.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"
#include "CLodShaders/include/visibilityPacking.hlsli"
#include "CLodShaders/include/clodTransparentSurface.hlsli"
#include "CLodHost/clod_material_shade.hlsli"

uint2 PackDeepVisibilityHalf3(float3 value)
{
    return uint2(f32tof16(value.x) | (f32tof16(value.y) << 16u), f32tof16(value.z));
}

[shader("pixel")]
void DeepVisibilityBufferPSMain(VisBufferPSInput input, bool isFrontFace : SV_IsFrontFace, uint primID : SV_PrimitiveID)
{
    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
    ClodViewRasterInfo viewRasterInfo = viewRasterInfoBuffer[input.viewID];

    if (viewRasterInfo.opaqueVisibilitySRVDescriptorIndex == 0xFFFFFFFFu ||
        viewRasterInfo.deepVisibilityHeadPointerUAVDescriptorIndex == 0xFFFFFFFFu)
    {
        return;
    }

    uint2 pixel = input.position.xy;

    if (pixel.x < viewRasterInfo.scissorMinX ||
        pixel.y < viewRasterInfo.scissorMinY ||
        pixel.x >= viewRasterInfo.scissorMaxX ||
        pixel.y >= viewRasterInfo.scissorMaxY)
    {
        return;
    }

    Texture2D<uint64_t> opaqueVisibility =
        ResourceDescriptorHeap[NonUniformResourceIndex(viewRasterInfo.opaqueVisibilitySRVDescriptorIndex)];
    RWTexture2D<uint> deepVisibilityHeadPointers =
        ResourceDescriptorHeap[NonUniformResourceIndex(viewRasterInfo.deepVisibilityHeadPointerUAVDescriptorIndex)];
    RWStructuredBuffer<CLodDeepVisibilityNode> deepVisibilityNodes =
        ResourceDescriptorHeap[CLOD_RASTER_DEEP_VISIBILITY_NODE_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> deepVisibilityNodeCounter =
        ResourceDescriptorHeap[CLOD_RASTER_DEEP_VISIBILITY_NODE_COUNTER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> deepVisibilityOverflowCounter =
        ResourceDescriptorHeap[CLOD_RASTER_DEEP_VISIBILITY_OVERFLOW_COUNTER_DESCRIPTOR_INDEX];

    uint2 dims;
    deepVisibilityHeadPointers.GetDimensions(dims.x, dims.y);
    if (pixel.x >= dims.x || pixel.y >= dims.y)
    {
        return;
    }

#if defined(PSO_ALPHA_TEST)
    ClodHostAlphaTest(input.rasterMaterial, input.texcoord);
#endif

    uint64_t opaqueVisKey = opaqueVisibility[pixel];
    if (opaqueVisKey != 0xFFFFFFFFFFFFFFFF)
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

    ConstantBuffer<ClodFrameConstants> perFrameBuffer = ClodFrame();
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera mainCamera = cameras[perFrameBuffer.mainCameraIndex];
    ClodHostSurface sample;
    if (!ClodLoadTransparentSurface(input, pixel, !isFrontFace, primID, sample))
    {
        return;
    }
    const float3 through = saturate(ClodHostSurfaceThrough(sample));
    const ClodHostShadingOptions shadingOptions = ClodHostMakeShadingOptions(
        (CLOD_RASTER_SHADING_FLAGS & CLOD_SHADING_FLAG_SHADOW_MAP) != 0u, (CLOD_RASTER_SHADING_FLAGS & CLOD_SHADING_FLAG_PUNCTUAL_LIGHTS) != 0u);
    // Premultiplied by the surface's coverage (clod.material.shade.v2), as oit.fragment.v3 takes it.
    const float3 radiance = ClodHostShadeSurface(sample, mainCamera, pixel, isFrontFace, shadingOptions);

    uint nodeIndex;
    InterlockedAdd(deepVisibilityNodeCounter[0], 1u, nodeIndex);
    if (nodeIndex >= CLOD_RASTER_DEEP_VISIBILITY_NODE_CAPACITY)
    {
        uint ignored;
        InterlockedAdd(deepVisibilityOverflowCounter[0], 1u, ignored);
        return;
    }

    uint previousHead;
    InterlockedExchange(deepVisibilityHeadPointers[pixel], nodeIndex, previousHead);

    CLodDeepVisibilityNode node;
    node.visKey = PackVisKey(input.linearDepth, input.visibleClusterIndex, primID);
    node.next = previousHead;
    node.flags = (isFrontFace ? 0u : CLOD_DEEP_VISIBILITY_NODE_BACKFACE) | CLOD_DEEP_VISIBILITY_NODE_SHADED;
    node.radiance = PackDeepVisibilityHalf3(radiance);
    node.through = PackDeepVisibilityHalf3(through);
    deepVisibilityNodes[nodeIndex] = node;
}
