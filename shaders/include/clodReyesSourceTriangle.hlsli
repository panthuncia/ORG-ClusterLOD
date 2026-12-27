#ifndef CLOD_REYES_SOURCE_TRIANGLE_HLSLI
#define CLOD_REYES_SOURCE_TRIANGLE_HLSLI

// The source triangle of a Reyes patch in the pose it is drawn in: skinned with the palette and bone remap of its assembly
// part, in the part's local space. Every Reyes stage takes its positions from here, so what split and raster work cull and
// size is what the patch raster draws. The matrix to world is ClodLoadAssemblyInstanceTransformForDraw of the same index.

#include "ORGModuleServices/Modules/orgLoadingUtils.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/vertexFlags.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodSkinning.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"

struct CLodReyesSourceTriangle
{
    float3 position0;
    float3 position1;
    float3 position2;
};

// The skinning slot a draw's clusters are drawn with (the ordinary rasters' in clodRasterCluster.hlsli, and the resolve's): the
// draw's own skeleton this frame where the host makes one (a wind pose), else the mesh's. A rigid mesh has none.
uint CLodReyesSkinningSlot(uint drawRecordIndex, uint vertexFlags, uint sourceSkinningInstanceSlot)
{
    if ((vertexFlags & VERTEX_SKINNED) == 0u)
    {
        return 0xFFFFFFFFu;
    }
    return ClodHostResolveSkinningSlot(drawRecordIndex, sourceSkinningInstanceSlot);
}

// The skinning slot a shadow cluster is drawn with: pages of the static layer hold the bind pose.
uint CLodReyesShadowSkinningSlot(uint4 packedCluster, uint vertexFlags, uint sourceSkinningInstanceSlot)
{
    if (!CLodVisibleClusterUsesDynamicShadowLayer(packedCluster))
    {
        return 0xFFFFFFFFu;
    }
    return CLodReyesSkinningSlot(CLodVisibleClusterInstanceID(packedCluster), vertexFlags, sourceSkinningInstanceSlot);
}

bool CLodReyesVertexIsSkinned(uint vertexFlags, uint skinningInstanceSlot)
{
    return (vertexFlags & VERTEX_SKINNED) != 0u && ClodHostIsValidSkinningSlot(skinningInstanceSlot);
}

SkinningInfluences CLodReyesLoadSkinningInfluences(
    uint meshletLocalVertex,
    CLodPageHeader hdr,
    CLodMeshletDescriptor desc,
    uint pageByteOffset,
    uint pagePoolSlabDescriptorIndex,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex)
{
    SkinningInfluences skinning = (SkinningInfluences)0;
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pagePoolSlabDescriptorIndex)];
    const uint vertexOffset = (desc.vertexAttributeOffset + meshletLocalVertex) * 32u;
    if ((hdr.attributeMask & CLOD_PAGE_ATTRIBUTE_JOINTS) != 0u)
    {
        const uint jointAddress = pageByteOffset + hdr.jointArrayOffset + vertexOffset;
        skinning.joints0 = LoadUint4(jointAddress, slab);
        skinning.joints1 = LoadUint4(jointAddress + 16u, slab);
    }
    if ((hdr.attributeMask & CLOD_PAGE_ATTRIBUTE_WEIGHTS) != 0u)
    {
        const uint weightAddress = pageByteOffset + hdr.weightArrayOffset + vertexOffset;
        skinning.weights0 = LoadFloat4(weightAddress, slab);
        skinning.weights1 = LoadFloat4(weightAddress + 16u, slab);
    }
    return ResolveAssemblySkinningInfluences(skinning, metadata, assemblyTransformIndex);
}

float3 CLodReyesLoadSourcePosition(
    uint meshletLocalVertex,
    CLodPageHeader hdr,
    CLodMeshletDescriptor desc,
    uint pageByteOffset,
    uint pagePoolSlabDescriptorIndex,
    uint vertexFlags,
    uint skinningInstanceSlot,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pagePoolSlabDescriptorIndex)];
    float3 position = CLodLoadMeshletPosition(slab, pageByteOffset, hdr, desc, meshletLocalVertex);
    if (CLodReyesVertexIsSkinned(vertexFlags, skinningInstanceSlot))
    {
        const SkinningInfluences skinning = CLodReyesLoadSkinningInfluences(
            meshletLocalVertex, hdr, desc, pageByteOffset, pagePoolSlabDescriptorIndex, metadata, assemblyTransformIndex);
        position = ApplyAssemblySkinningToPosition(skinningInstanceSlot, skinning, assemblyTransformIndex, position);
    }
    return position;
}

CLodReyesSourceTriangle CLodReyesLoadSourceTriangle(
    uint3 meshletLocalVertices,
    CLodPageHeader hdr,
    CLodMeshletDescriptor desc,
    uint pageByteOffset,
    uint pagePoolSlabDescriptorIndex,
    uint vertexFlags,
    uint skinningInstanceSlot,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex)
{
    CLodReyesSourceTriangle source;
    source.position0 = CLodReyesLoadSourcePosition(meshletLocalVertices.x, hdr, desc, pageByteOffset, pagePoolSlabDescriptorIndex, vertexFlags, skinningInstanceSlot, metadata, assemblyTransformIndex);
    source.position1 = CLodReyesLoadSourcePosition(meshletLocalVertices.y, hdr, desc, pageByteOffset, pagePoolSlabDescriptorIndex, vertexFlags, skinningInstanceSlot, metadata, assemblyTransformIndex);
    source.position2 = CLodReyesLoadSourcePosition(meshletLocalVertices.z, hdr, desc, pageByteOffset, pagePoolSlabDescriptorIndex, vertexFlags, skinningInstanceSlot, metadata, assemblyTransformIndex);
    return source;
}

#endif // CLOD_REYES_SOURCE_TRIANGLE_HLSLI
