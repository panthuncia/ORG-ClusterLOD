// Transparent fragments lie anywhere in front of the opaque surface: read the light grid's forward runs (lightGrid.hlsli).
#define LIGHT_GRID_FORWARD 1
#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/include/clodSurface.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_material_shade.hlsli"
#include "CLodHost/clod_debug.hlsli"
#include "CLodShaders/CLod/RootConstants/clodDeepVisibilityResolveRootConstants.h"

#define CLOD_DEEP_VISIBILITY_LIST_NULL 0xffffffffu
#define CLOD_DEEP_VISIBILITY_MAX_SAMPLES 64u
#define CLOD_DEEP_VISIBILITY_EARLY_ALPHA 0.995f

struct DeepVisibilityResolveSample
{
    uint64_t visKey;
    uint flags;
    float depth;
    uint2 radiance;
    uint2 through;
};

float3 UnpackDeepVisibilityHalf3(uint2 packed)
{
    return float3(f16tof32(packed.x & 0xFFFFu), f16tof32(packed.x >> 16u), f16tof32(packed.y & 0xFFFFu));
}

bool IsTransparentDebugOutput(uint outputType)
{
    return outputType == CLOD_DEBUG_MODE_TRANSPARENT_NODE_COUNT ||
        outputType == CLOD_DEBUG_MODE_TRANSPARENT_DEPTH_COMPLEXITY ||
        outputType == CLOD_DEBUG_MODE_TRANSPARENT_RESOLVED_SAMPLE_COUNT;
}

float3 TransparentDepthComplexityHeatmap(uint count)
{
    float t = saturate((float)count / 16.0f);
    return saturate(float3(
        smoothstep(0.0f, 0.35f, t) + smoothstep(0.55f, 0.9f, t),
        smoothstep(0.1f, 0.6f, t),
        1.0f - smoothstep(0.25f, 0.8f, t)));
}

void SortDeepVisibilitySamples(inout DeepVisibilityResolveSample samples[CLOD_DEEP_VISIBILITY_MAX_SAMPLES], uint count)
{
    [loop]
    for (uint i = 1u; i < count; ++i)
    {
        DeepVisibilityResolveSample key = samples[i];
        uint j = i;
        while (j > 0u && samples[j - 1u].depth > key.depth)
        {
            samples[j] = samples[j - 1u];
            --j;
        }
        samples[j] = key;
    }
}

uint2 MakeTransparentDebugPayload(uint outputType, uint rawNodeCount, uint resolvedSampleCount)
{
    switch (outputType)
    {
    case CLOD_DEBUG_MODE_TRANSPARENT_NODE_COUNT:
        return ClodHostPackDebugUint(rawNodeCount);
    case CLOD_DEBUG_MODE_TRANSPARENT_DEPTH_COMPLEXITY:
        return ClodHostPackDebugFloat3(TransparentDepthComplexityHeatmap(rawNodeCount));
    case CLOD_DEBUG_MODE_TRANSPARENT_RESOLVED_SAMPLE_COUNT:
        return ClodHostPackDebugUint(resolvedSampleCount);
    default:
        return CLOD_DEBUG_NO_PAYLOAD;
    }
}

void CommitDeepVisibilityStatsWave(
    RWStructuredBuffer<CLodDeepVisibilityStats> statsBuffer,
    uint truncatedPixelContribution,
    uint truncatedNodeContribution,
    uint resolvedSampleContribution,
    uint rawNodeCount,
    uint resolvedSampleCount)
{
    uint waveTruncatedPixels = WaveActiveSum(truncatedPixelContribution);
    uint waveTruncatedNodes = WaveActiveSum(truncatedNodeContribution);
    uint waveResolvedSamples = WaveActiveSum(resolvedSampleContribution);
    uint waveMaxRawNodeCount = WaveActiveMax(rawNodeCount);
    uint waveMaxResolvedSamples = WaveActiveMax(resolvedSampleCount);

    if (!WaveIsFirstLane())
    {
        return;
    }

    if (waveTruncatedPixels > 0u)
    {
        InterlockedAdd(statsBuffer[0].truncatedPixelCount, waveTruncatedPixels);
    }
    if (waveTruncatedNodes > 0u)
    {
        InterlockedAdd(statsBuffer[0].truncatedNodeCount, waveTruncatedNodes);
    }
    if (waveResolvedSamples > 0u)
    {
        InterlockedAdd(statsBuffer[0].totalResolvedSamples, waveResolvedSamples);
    }
    if (waveMaxRawNodeCount > 0u)
    {
        InterlockedMax(statsBuffer[0].maxRawNodeCount, waveMaxRawNodeCount);
    }
    if (waveMaxResolvedSamples > 0u)
    {
        InterlockedMax(statsBuffer[0].maxResolvedSamples, waveMaxResolvedSamples);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void CLodDeepVisibilityResolveCS(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    ConstantBuffer<ClodFrameConstants> perFrameBuffer = ClodFrame();

    Texture2D<uint> headPointers = ResourceDescriptorHeap[CLOD_DEEP_VISIBILITY_RESOLVE_HEAD_POINTER_DESCRIPTOR_INDEX];
    RWTexture2D<float4> hdrTarget = ResourceDescriptorHeap[ResourceDescriptorIndex(CLodIn::Outputs::HDRColor)];
    uint width, height;
    hdrTarget.GetDimensions(width, height);

    if (dispatchThreadId.x >= width || dispatchThreadId.y >= height)
    {
        return;
    }

    uint2 pixel = dispatchThreadId.xy;
    uint outputType = perFrameBuffer.debugMode;
    bool transparentDebugOutput = IsTransparentDebugOutput(outputType);
    uint head = headPointers[pixel];
    if (head == CLOD_DEEP_VISIBILITY_LIST_NULL)
    {
        if (transparentDebugOutput)
        {
            RWTexture2D<uint2> debugVisTex = ClodHostDebugTarget();
            ClodHostWriteDebugPixel(debugVisTex, pixel, MakeTransparentDebugPayload(outputType, 0u, 0u));
        }
        return;
    }

    StructuredBuffer<CLodDeepVisibilityNode> nodeBuffer = ResourceDescriptorHeap[CLOD_DEEP_VISIBILITY_RESOLVE_NODE_BUFFER_DESCRIPTOR_INDEX];
    RWStructuredBuffer<CLodDeepVisibilityStats> statsBuffer = ResourceDescriptorHeap[CLOD_DEEP_VISIBILITY_RESOLVE_STATS_DESCRIPTOR_INDEX];
    uint rawNodeCount = 0u;
    uint gatheredCount = 0u;
    DeepVisibilityResolveSample gathered[CLOD_DEEP_VISIBILITY_MAX_SAMPLES];

    uint current = head;
    [loop]
    while (current != CLOD_DEEP_VISIBILITY_LIST_NULL)
    {
        CLodDeepVisibilityNode node = nodeBuffer[current];
        ++rawNodeCount;

        if (gatheredCount < CLOD_DEEP_VISIBILITY_MAX_SAMPLES)
        {
            float depth;
            uint clusterIndex;
            uint primitiveID;
            UnpackVisKey(node.visKey, depth, clusterIndex, primitiveID);
            gathered[gatheredCount].visKey = node.visKey;
            gathered[gatheredCount].flags = node.flags;
            gathered[gatheredCount].depth = depth;
            gathered[gatheredCount].radiance = node.radiance;
            gathered[gatheredCount].through = node.through;
            ++gatheredCount;
        }

        current = node.next;
    }

    uint truncatedPixelContribution = rawNodeCount > CLOD_DEEP_VISIBILITY_MAX_SAMPLES ? 1u : 0u;
    uint truncatedNodeContribution = rawNodeCount > CLOD_DEEP_VISIBILITY_MAX_SAMPLES ? (rawNodeCount - CLOD_DEEP_VISIBILITY_MAX_SAMPLES) : 0u;

    uint resolvedSampleCount = 0u;
    // Front to back: the premultiplied radiance seen through what is in front, and the throughput of everything so far.
    float3 accumulatedPremultiplied = 0.0f.xxx;
    float3 remaining = 1.0f.xxx;

    if (gatheredCount > 0u)
    {
        StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
        ClodCamera mainCamera = cameras[perFrameBuffer.mainCameraIndex];

        SortDeepVisibilitySamples(gathered, gatheredCount);
        const ClodHostShadingOptions shadingOptions = ClodHostMakeShadingOptions(
            (CLOD_DEEP_VISIBILITY_RESOLVE_SHADING_FLAGS & CLOD_SHADING_FLAG_SHADOW_MAP) != 0u,
            (CLOD_DEEP_VISIBILITY_RESOLVE_SHADING_FLAGS & CLOD_SHADING_FLAG_PUNCTUAL_LIGHTS) != 0u);

        [loop]
        for (uint i = 0u; i < gatheredCount; ++i)
        {
            bool isBackface = (gathered[i].flags & CLOD_DEEP_VISIBILITY_NODE_BACKFACE) != 0u;

            // Premultiplied by the surface's coverage, with its throughput Q (oit.fragment.v3): shaded at capture
            // (DeepVisibilityOutput.hlsl), or here for a node without them (a Reyes patch's).
            float3 radiance;
            float3 through;
            if ((gathered[i].flags & CLOD_DEEP_VISIBILITY_NODE_SHADED) != 0u)
            {
                radiance = UnpackDeepVisibilityHalf3(gathered[i].radiance);
                through = UnpackDeepVisibilityHalf3(gathered[i].through);
            }
            else
            {
                ClodHostSurface sample;
                if (!ClodResolveSurfaceFromVisKey(gathered[i].visKey, pixel, isBackface, sample))
                {
                    continue;
                }
                radiance = ClodHostShadeSurface(sample, mainCamera, pixel, !isBackface, shadingOptions);
                through = saturate(ClodHostSurfaceThrough(sample));
            }
            accumulatedPremultiplied += radiance * remaining;
            remaining *= through;

            ++resolvedSampleCount;
            if (max(remaining.r, max(remaining.g, remaining.b)) <= 1.0f - CLOD_DEEP_VISIBILITY_EARLY_ALPHA)
            {
                break;
            }
        }
    }

    CommitDeepVisibilityStatsWave(
        statsBuffer,
        truncatedPixelContribution,
        truncatedNodeContribution,
        resolvedSampleCount,
        rawNodeCount,
        resolvedSampleCount);

    if (transparentDebugOutput)
    {
        RWTexture2D<uint2> debugVisTex = ClodHostDebugTarget();
        ClodHostWriteDebugPixel(debugVisTex, pixel, MakeTransparentDebugPayload(outputType, rawNodeCount, resolvedSampleCount));
    }

    if (resolvedSampleCount == 0u)
    {
        return;
    }

    float4 existingHdr = hdrTarget[pixel];
    const float oneMinusAlpha = (remaining.r + remaining.g + remaining.b) / 3.0f;
    float3 compositeRgb = accumulatedPremultiplied + existingHdr.rgb * remaining;
    float compositeAlpha = (1.0f - oneMinusAlpha) + existingHdr.a * oneMinusAlpha;
    hdrTarget[pixel] = float4(compositeRgb, compositeAlpha);
}
