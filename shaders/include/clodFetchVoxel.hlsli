#ifndef CLOD_FETCH_VOXEL_HLSLI
#define CLOD_FETCH_VOXEL_HLSLI

// The voxel half of the CLod geometry fetch: the size of a pixel on it, and sampling a normal from its SGGX
// distribution. ClodFetchVoxel (clodFetch.hlsli) builds the voxel's geometry sample from these.

#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/sggxCommon.hlsli"

uint3 CLodDecodeVoxelCubeCoord(uint packedCoord)
{
    return uint3(packedCoord & 0x3FFu, (packedCoord >> 10u) & 0x3FFu, (packedCoord >> 20u) & 0x3FFu);
}

float CLodVoxelMaxWorldUnitsPerObjectUnit(float4x4 localToWorld)
{
    const float3 axisScales = float3(
        length(mul(float4(1.0f, 0.0f, 0.0f, 0.0f), localToWorld).xyz),
        length(mul(float4(0.0f, 1.0f, 0.0f, 0.0f), localToWorld).xyz),
        length(mul(float4(0.0f, 0.0f, 1.0f, 0.0f), localToWorld).xyz));
    const float3 finiteAxisScales = float3(
        isfinite(axisScales.x) ? axisScales.x : 0.0f,
        isfinite(axisScales.y) ? axisScales.y : 0.0f,
        isfinite(axisScales.z) ? axisScales.z : 0.0f);
    return max(max(finiteAxisScales.x, finiteAxisScales.y), max(finiteAxisScales.z, 1.0e-6f));
}

float CLodVoxelEstimateObjectUnitsPerPixel(
    float3 worldPosition,
    float worldUnitsPerObjectUnit,
    float4x4 view,
    float projectionY,
    float zNear,
    bool isOrtho,
    float viewportHeight)
{
    const float projectionScale = max(abs(projectionY), 1.0e-5f) *
        (0.5f * max(viewportHeight, 1.0f));
    float worldUnitsPerPixel = rcp(max(projectionScale, 1.0e-5f));
    if (!isOrtho)
    {
        const float viewDepth = abs(mul(float4(worldPosition, 1.0f), view).z);
        worldUnitsPerPixel *= max(viewDepth, max(zNear, 1.0e-3f));
    }
    return worldUnitsPerPixel / max(worldUnitsPerObjectUnit, 1.0e-6f);
}

uint CLodVoxelHash(uint v)
{
    v ^= v >> 16u;
    v *= 0x7FEB352Du;
    v ^= v >> 15u;
    v *= 0x846CA68Bu;
    v ^= v >> 16u;
    return v;
}

float CLodVoxelHashToUnitFloat(uint v)
{
    return (float)(CLodVoxelHash(v) & 0x00FFFFFFu) / 16777216.0f;
}

uint CLodVoxelHilbertIndex(uint posX, uint posY)
{
    const uint width = 64u;
    uint index = 0u;
    posX &= width - 1u;
    posY &= width - 1u;
    for (uint curLevel = width / 2u; curLevel > 0u; curLevel /= 2u)
    {
        const uint regionX = (posX & curLevel) != 0u;
        const uint regionY = (posY & curLevel) != 0u;
        index += curLevel * curLevel * ((3u * regionX) ^ regionY);
        if (regionY == 0u)
        {
            if (regionX != 0u)
            {
                posX = (width - 1u) - posX;
                posY = (width - 1u) - posY;
            }

            const uint temp = posX;
            posX = posY;
            posY = temp;
        }
    }
    return index;
}

float2 CLodVoxelR2Sequence(uint n)
{
    return frac(float2(
        0.5f + (float)n * 0.7548776662466927f,
        0.5f + (float)n * 0.5698402909980532f));
}

float2 CLodVoxelSGGXSpatiotemporalSample(uint2 pixel, uint frameIndex, uint stableSeed)
{
    const uint hilbertIndex = CLodVoxelHilbertIndex(pixel.x, pixel.y);
    const uint temporalIndex = frameIndex & 63u;
    const float2 screenTemporal = CLodVoxelR2Sequence(hilbertIndex + 288u * temporalIndex);
    const float2 stableOffset = float2(
        CLodVoxelHashToUnitFloat(stableSeed),
        CLodVoxelHashToUnitFloat(stableSeed ^ 0xD1B54A35u));
    return frac(screenTemporal + stableOffset);
}

void CLodVoxelBuildOrthonormalBasis(float3 direction, out float3 tangent, out float3 bitangent)
{
    SGGXBuildOrthonormalBasis(direction, tangent, bitangent);
}

float3 CLodVoxelMulSGGX(float3 sDiag, float3 sOff, float3 v)
{
    return SGGXMul(sDiag, sOff, v);
}

float3 CLodVoxelDecodeOctAxis(float2 encoded)
{
    return SGGXDecodeOctAxis(encoded);
}

float3 CLodVoxelMulAxialSGGX(float4 sggxAxisAndSigmas, float3 v)
{
    return SGGXMulAxial(sggxAxisAndSigmas, v);
}

float CLodVoxelDetSGGX(float3 sDiag, float3 sOff)
{
    return SGGXDet(sDiag, sOff);
}

float3 CLodVoxelDominantSGGXNormal(float3 sDiag, float3 sOff)
{
    return SGGXDominantNormal(sDiag, sOff);
}

float3 CLodVoxelDominantAxialSGGXNormal(float4 sggxAxisAndSigmas)
{
    return SGGXDominantAxialNormal(sggxAxisAndSigmas);
}

float3 CLodVoxelSampleSGGXVNDF(float4 sggxAxisAndSigmas, float3 wi, float u1, float u2)
{
    return SGGXSampleVNDF(sggxAxisAndSigmas, wi, u1, u2);
}

float3x3 CLodAssemblyAwareNormalMatrix(ClodInstanceTransform obj)
{
    return transpose((float3x3)obj.modelInverse);
}

#endif // CLOD_FETCH_VOXEL_HLSLI
