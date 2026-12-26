#ifndef CLOD_PAGE_ACCESS_HLSLI
#define CLOD_PAGE_ACCESS_HLSLI

#include "CLodShaders/include/clodStructs.hlsli"

// Load a CLodPageHeader from a slab ByteAddressBuffer at a given byte offset.
CLodPageHeader LoadPageHeader(uint slabDescriptorIndex, uint pageByteOffset)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodPageHeader_Load(slab, pageByteOffset);
}

// Load a CLodMeshletDescriptor from a slab ByteAddressBuffer.
CLodMeshletDescriptor LoadMeshletDescriptor(uint slabDescriptorIndex, uint pageByteOffset, uint descriptorOffset, uint meshletIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodMeshletDescriptor_Load(slab, pageByteOffset + descriptorOffset + meshletIndex * CLOD_MESHLET_DESCRIPTOR_STRIDE);
}

// A meshlet vertex's position.
float3 CLodLoadMeshletPosition(ByteAddressBuffer slab, uint pageByteOffset, CLodPageHeader hdr, CLodMeshletDescriptor desc, uint meshletLocalVertex)
{
    return CLodLoadPagePosition(slab, hdr.positionFormat, pageByteOffset + hdr.positionArrayOffset, desc.positionByteOffset, meshletLocalVertex);
}

// Rigid culling needs only the sphere and packed refined-group word.
CLodClusterCullHeader LoadMeshletCullHeader(
    uint slabDescriptorIndex,
    uint pageByteOffset,
    uint descriptorOffset,
    uint meshletIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    const uint addr = pageByteOffset + descriptorOffset + meshletIndex * CLOD_MESHLET_DESCRIPTOR_STRIDE;
    const uint4 d0 = slab.Load4(addr + CLOD_CLUSTER_CULL_HEADER_BOUNDS_BYTE_OFFSET);
    const uint triangleCountAndRefinedGroup = slab.Load(addr + CLOD_CLUSTER_CULL_HEADER_PRIMITIVE_COUNT_AND_REFINED_GROUP_BYTE_OFFSET);

    CLodClusterCullHeader header;
    header.bounds = asfloat(d0);
    header.payloadBase = 0u;
    header.primitiveCountAndRefinedGroup = triangleCountAndRefinedGroup;
    header.boneListOffset = 0u;
    header.kindFlagsAndBoneCount = 0u;
    return header;
}

// A cluster's host word (ClusterLODBuilderSettings::clusterHostWord), CLod-opaque: from the page's host-word array, which follows
// the core descriptors when the page's attributeMask has CLOD_PAGE_ATTRIBUTE_HOST_WORDS; `fallback` when it does not.
uint CLodLoadMeshletHostWord(
    uint slabDescriptorIndex,
    uint pageByteOffset,
    uint descriptorOffset,
    uint meshletCount,
    uint attributeMask,
    uint meshletIndex,
    uint fallback)
{
    if ((attributeMask & CLOD_PAGE_ATTRIBUTE_HOST_WORDS) == 0u)
    {
        return fallback;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return slab.Load(pageByteOffset + descriptorOffset + meshletCount * CLOD_MESHLET_DESCRIPTOR_STRIDE + meshletIndex * 4u);
}

CLodMeshletAttributeDescriptor LoadMeshletAttributeDescriptor(
    uint slabDescriptorIndex,
    uint pageByteOffset,
    uint attributeDescriptorOffset,
    uint pageAttributeSetCount,
    uint meshletIndex,
    uint attributeSetIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    uint descriptorIndex = meshletIndex * pageAttributeSetCount + attributeSetIndex;
    return CLodMeshletAttributeDescriptor_Load(slab, pageByteOffset + attributeDescriptorOffset + descriptorIndex * CLOD_MESHLET_ATTRIBUTE_DESCRIPTOR_STRIDE);
}

uint LoadPageAttributeBitstreamOffset(uint slabDescriptorIndex, uint pageByteOffset, uint attributeBitstreamDirectoryOffset, uint attributeSetIndex)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return slab.Load(pageByteOffset + attributeBitstreamDirectoryOffset + attributeSetIndex * 4u);
}

// Load only the meshletCount from the common page prefix (second uint32).
uint LoadPageMeshletCount(uint slabDescriptorIndex, uint pageByteOffset)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return slab.Load(pageByteOffset + CLOD_PAGE_HEADER_MESHLET_COUNT_BYTE_OFFSET);
}

// Resolve a group-local page index to a physical slab location via the GroupPageMap buffer.
GroupPageMapEntry LoadGroupPageMapEntry(uint pageMapBase, uint pageIndex)
{
    StructuredBuffer<GroupPageMapEntry> pageMap =
        ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::GroupPageMap)];
    return pageMap[pageMapBase + pageIndex];
}

// Whether streaming gave up loading a group that is not resident and has pages: nothing more of it will arrive.
bool CLodGroupIsUnloadable(ClusterLODGroup group)
{
    const GroupPageMapEntry entry = LoadGroupPageMapEntry(group.pageMapBase, 0u);
    return entry.slabDescriptorIndex == 0u && entry.slabByteOffset == CLOD_PAGE_MAP_UNLOADABLE_BYTE_OFFSET;
}

#endif // CLOD_PAGE_ACCESS_HLSLI
