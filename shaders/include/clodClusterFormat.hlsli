#ifndef CLOD_CLUSTER_FORMAT_HLSLI
#define CLOD_CLUSTER_FORMAT_HLSLI

// Fetchers for the streams of a cluster page: triangles and UVs. Raster and resolve paths
// call these instead of keeping their own copy of the layout.
// Requires clodStructs.hlsli and clodPageAccess.hlsli.

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"

// Reads up to 32 bits from a bitstream, spanning at most two words.
// bitCount bits at startBit after byteBase, a multiple of 4. A pool buffer has more bits than 32 bits count: never add the two up in bits.
uint CLodReadPackedBits32(ByteAddressBuffer slab, uint byteBase, uint startBit, uint bitCount)
{
    if (bitCount == 0u)
    {
        return 0u;
    }

    const uint wordIndex = startBit >> 5u;
    const uint bitOffset = startBit & 31u;
    uint packed = slab.Load(byteBase + wordIndex * 4u) >> bitOffset;
    if (bitOffset + bitCount > 32u)
    {
        packed |= slab.Load(byteBase + (wordIndex + 1u) * 4u) << (32u - bitOffset);
    }

    const uint mask = bitCount >= 32u ? 0xffffffffu : ((1u << bitCount) - 1u);
    return packed & mask;
}

// Triangle indices are three bytes per triangle with no alignment, so one can straddle two words.
uint3 CLodDecodeTriangle(ByteAddressBuffer slab, uint triangleStreamAddress, uint triangleIndex)
{
    const uint byteAddress = triangleStreamAddress + triangleIndex * 3u;
    const uint alignedAddress = byteAddress & ~3u;
    const uint byteOffset = byteAddress & 3u;

    uint packed = slab.Load(alignedAddress);
    if (byteOffset != 0u)
    {
        packed >>= byteOffset * 8u;
        if (byteOffset > 1u)
        {
            packed |= slab.Load(alignedAddress + 4u) << ((4u - byteOffset) * 8u);
        }
    }

    return uint3(packed & 0xffu, (packed >> 8u) & 0xffu, (packed >> 16u) & 0xffu);
}

// Decodes triangleBlockBase + laneIndex for each lane of a full 32-lane wave, loading the block's
// words once between them. Compute only: this pattern stalled the GPU in a mesh shader.
uint3 CLodDecodeTriangleWave32(
    ByteAddressBuffer slab,
    uint triangleStreamAddress,
    uint triangleBlockBase,
    uint laneIndex)
{
    const uint blockAddress = triangleStreamAddress + triangleBlockBase * 3u;
    const uint alignedAddress = blockAddress & ~3u;
    const uint prefixBytes = blockAddress & 3u;
    const uint blockWordCount = (prefixBytes + 32u * 3u + 3u) >> 2u;
    const uint laneWord = laneIndex < blockWordCount
        ? slab.Load(alignedAddress + laneIndex * 4u)
        : 0u;

    const uint relativeByteOffset = prefixBytes + laneIndex * 3u;
    const uint sourceWordLane = relativeByteOffset >> 2u;
    const uint sourceByteOffset = relativeByteOffset & 3u;
    const uint firstWord = WaveReadLaneAt(laneWord, sourceWordLane);
    const uint secondWord = WaveReadLaneAt(laneWord, sourceWordLane + 1u);
    const uint packed = sourceByteOffset == 0u
        ? firstWord
        : (firstWord >> (sourceByteOffset * 8u)) | (secondWord << ((4u - sourceByteOffset) * 8u));
    return uint3(packed & 0xffu, (packed >> 8u) & 0xffu, (packed >> 16u) & 0xffu);
}

// One meshlet's view of one UV set. Load it once, then decode as many vertices as needed.
struct CLodAttributeStream
{
    uint byteBase;
    uint firstBit; // after byteBase
    uint bitsU;
    uint bitsV;
    float2 uvMin;
    float2 uvScale;
};

// What ClodHostDisplacementUvSet returns for a displacement that reads no UV set. Its patches are displaced on any page, with
// zero UVs; other displacements need their UV set in the page. Not ~0, which hosts use for "not a point".
static const uint CLOD_NO_UV_SET = 0xFFFFFFFEu;

bool CLodPageHasDisplacementUvSet(uint displacementUvSet, uint attributeSetCount)
{
    return displacementUvSet == CLOD_NO_UV_SET || displacementUvSet < attributeSetCount;
}

// A UV set the page doesn't have yields a stream that decodes every vertex to zero.
CLodAttributeStream CLodLoadAttributeStream(
    uint slabDescriptorIndex,
    uint pageByteOffset,
    uint attributeSetCount,
    uint attributeDescriptorOffset,
    uint attributeBitstreamDirectoryOffset,
    uint meshletIndex,
    uint attributeSetIndex)
{
    CLodAttributeStream stream = (CLodAttributeStream)0;
    if (attributeSetIndex >= attributeSetCount)
    {
        return stream;
    }

    const CLodMeshletAttributeDescriptor descriptor = LoadMeshletAttributeDescriptor(
        slabDescriptorIndex, pageByteOffset, attributeDescriptorOffset, attributeSetCount, meshletIndex, attributeSetIndex);
    const uint bitstreamBase = pageByteOffset + LoadPageAttributeBitstreamOffset(
        slabDescriptorIndex, pageByteOffset, attributeBitstreamDirectoryOffset, attributeSetIndex);

    stream.byteBase = bitstreamBase;
    stream.firstBit = descriptor.bitOffset;
    stream.bitsU = CLodAttributeDescBitsX(descriptor);
    stream.bitsV = CLodAttributeDescBitsY(descriptor);
    stream.uvMin = float2(descriptor.minX, descriptor.minY);
    stream.uvScale = float2(descriptor.scaleX, descriptor.scaleY);
    return stream;
}

float2 CLodDecodeUv(ByteAddressBuffer slab, CLodAttributeStream stream, uint vertexIndex)
{
    const uint bitCursor = stream.firstBit + vertexIndex * (stream.bitsU + stream.bitsV);
    const uint encodedU = CLodReadPackedBits32(slab, stream.byteBase, bitCursor, stream.bitsU);
    const uint encodedV = CLodReadPackedBits32(slab, stream.byteBase, bitCursor + stream.bitsU, stream.bitsV);
    return stream.uvMin + float2(encodedU, encodedV) * stream.uvScale;
}

// Normals are stored octahedral in two snorm16s.
float3 CLodDecodeNormal(uint packed)
{
    const int signedPacked = asint(packed);
    const float2 encoded = max(
        float2((signedPacked << 16) >> 16, signedPacked >> 16) / 32767.0f,
        float2(-1.0f, -1.0f));
    float3 normal = float3(encoded, 1.0f - abs(encoded.x) - abs(encoded.y));
    if (normal.z < 0.0f)
    {
        normal.xy = (1.0f - abs(normal.yx)) * float2(normal.x >= 0.0f ? 1.0f : -1.0f, normal.y >= 0.0f ? 1.0f : -1.0f);
    }
    return normalize(normal);
}

float4 CLodDecodeColor(uint packed)
{
    return float4(packed & 0xffu, (packed >> 8u) & 0xffu, (packed >> 16u) & 0xffu, packed >> 24u) / 255.0f;
}

#endif // CLOD_CLUSTER_FORMAT_HLSLI
