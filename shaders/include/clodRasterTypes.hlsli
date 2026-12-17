#ifndef CLOD_RASTER_TYPES_HLSLI
#define CLOD_RASTER_TYPES_HLSLI

// CLod raster and visibility GPU types: the visibility-buffer pixel shader input, per-view raster info and the
// deep visibility node list. structs.hlsli includes this at its original position, so declaration order is unchanged.

// The virtual shadow raster's output is kept small: a mesh shader group's outputs are allocated at their declared
// maximum, out of the same SM memory as groupshared, so every per-vertex word costs groups in flight.
#if defined(CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW) && CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
#define CLOD_VSM_RASTER_OUTPUT 1
#else
#define CLOD_VSM_RASTER_OUTPUT 0
#endif
// Clip distances that cut a block-local record's triangles to its block's active pages. The virtual shadow pixel
// shader rejects pixels outside them anyway, so these only trade output space for pixel shader invocations.
#ifndef CLOD_VSM_RASTER_BLOCK_CLIP_DISTANCES
#define CLOD_VSM_RASTER_BLOCK_CLIP_DISTANCES 1
#endif

#include "CLodShaders/include/clodRasterSample.hlsli"

struct VisBufferPSInput
{
    float4 position : SV_POSITION; // Screen-space position, required for rasterization
#if CLOD_VSM_RASTER_OUTPUT && CLOD_VSM_RASTER_BLOCK_CLIP_DISTANCES
    float4 virtualShadowClipDistances : SV_ClipDistance0;
#endif
    float linearDepth : TEXCOORD0;
#if defined (PSO_ALPHA_TEST)
    float2 texcoord : TEXCOORD1;
    nointerpolation uint rasterMaterial : TEXCOORD2;
#if !CLOD_VSM_RASTER_OUTPUT
    nointerpolation uint visibleClusterIndex : TEXCOORD3;
#endif
#if !defined(CLOD_RASTER_SINGLE_VIEW)
    nointerpolation uint viewID : TEXCOORD4;
#endif
#if defined(CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW) && CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
    nointerpolation uint shadowClipmapIndex : TEXCOORD5;
#endif
    // The raster sample's fields on demand (clodRasterSample.hlsli).
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_POSITION)
    float3 samplePosition : TEXCOORD6;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_INSTANCE)
    nointerpolation uint2 sampleInstance : TEXCOORD7; // draw record, assembly transform index
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(0))
    float2 sampleUv0 : TEXCOORD8;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(1))
    float2 sampleUv1 : TEXCOORD9;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(2))
    float2 sampleUv2 : TEXCOORD10;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(3))
    float2 sampleUv3 : TEXCOORD11;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_COLOR)
    float3 sampleColor : TEXCOORD12;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_NORMAL)
    float3 sampleNormal : TEXCOORD13;
#endif
#else
#if !CLOD_VSM_RASTER_OUTPUT
    nointerpolation uint visibleClusterIndex : TEXCOORD1;
#endif
#if !defined(CLOD_RASTER_SINGLE_VIEW)
    nointerpolation uint viewID : TEXCOORD2;
#endif
#if defined(CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW) && CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
    nointerpolation uint shadowClipmapIndex : TEXCOORD3;
#endif
#endif
};

#if defined(PSO_ALPHA_TEST)
// The pixel's raster sample from the interpolants (clodRasterSample.hlsli); isFrontFace is the pixel shader's SV_IsFrontFace.
CLodRasterSample CLodRasterSampleFromInput(VisBufferPSInput input, bool isFrontFace)
{
    CLodRasterSample sample = (CLodRasterSample)0;
    sample.rasterMaterial = input.rasterMaterial;
    sample.uv = input.texcoord;
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_POSITION)
    sample.position = input.samplePosition;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_INSTANCE)
    sample.drawRecordIndex = input.sampleInstance.x;
    sample.assemblyTransformIndex = input.sampleInstance.y;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(0))
    sample.uvSets[0] = input.sampleUv0;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(1))
    sample.uvSets[1] = input.sampleUv1;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(2))
    sample.uvSets[2] = input.sampleUv2;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(3))
    sample.uvSets[3] = input.sampleUv3;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_COLOR)
    sample.color = input.sampleColor;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_NORMAL)
    const float normalLength = length(input.sampleNormal);
    sample.normal = normalLength > 0.0f ? input.sampleNormal / normalLength : 0.0f.xxx;
    sample.normal = isFrontFace ? sample.normal : -sample.normal;
#endif
    return sample;
}
#endif

struct VisibilityPerPrimitive
{
    uint triangleIndex : SV_PrimitiveID;
};

struct ClodViewRasterInfo
{
    uint visibilityUAVDescriptorIndex;
    uint opaqueVisibilitySRVDescriptorIndex;
    uint deepVisibilityHeadPointerUAVDescriptorIndex;
    uint scissorMinX;
    uint scissorMinY;
    uint scissorMaxX;
    uint scissorMaxY;
    float viewportScaleX;
    float viewportScaleY;
    uint pad0;
    uint pad1;
    uint pad2;
};

// flags: bit 0 back face; bit 1 shaded at capture, radiance and through hold the fragment's oit.fragment values (the
// radiance premultiplied by coverage and the throughput Q, each as three halves). A node without it (Reyes patches) is
// shaded by the resolve.
#define CLOD_DEEP_VISIBILITY_NODE_BACKFACE 0x1u
#define CLOD_DEEP_VISIBILITY_NODE_SHADED 0x2u
struct CLodDeepVisibilityNode
{
    uint64_t visKey;
    uint next;
    uint flags;
    uint2 radiance;
    uint2 through;
};

struct CLodDeepVisibilityStats
{
    uint truncatedPixelCount;
    uint truncatedNodeCount;
    uint totalResolvedSamples;
    uint maxRawNodeCount;
    uint maxResolvedSamples;
    uint pad0;
    uint pad1;
    uint pad2;
};

// One raster bucket's indirect raster command: the bucket's first entry in the compacted cluster list, the dispatch's x extent
// and the dispatch (clodUtil.hlsl's bucket compaction, virtualShadowBlockExpansion.hlsl's VSM raster arguments).
struct RasterizeClustersCommand
{
    uint baseClusterOffset;
    uint xDim;
    uint rasterBucketID;
    uint dispatchX, dispatchY, dispatchZ;
};

#endif // CLOD_RASTER_TYPES_HLSLI
