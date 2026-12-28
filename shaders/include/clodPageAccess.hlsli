#ifndef CLOD_PAGE_ACCESS_HLSLI
#define CLOD_PAGE_ACCESS_HLSLI

#include "CLodShaders/include/clodStructs.hlsli"

// The part header follows the triangle or voxel page header, which are the same size.
static const uint CLOD_PART_PAGE_HEADER_OFFSET = 64u;

// Load a CLodPageHeader from a slab ByteAddressBuffer at a given byte offset.
CLodPageHeader LoadPageHeader(uint slabDescriptorIndex, uint pageByteOffset)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodPageHeader_Load(slab, pageByteOffset);
}

// The part's half of a page's header: owner, content stamp, runs. Triangle and voxel pages both have it.
CLodPartPageHeader CLodLoadPartPageHeader(uint slabDescriptorIndex, uint pageByteOffset)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodPartPageHeader_Load(slab, pageByteOffset + CLOD_PART_PAGE_HEADER_OFFSET);
}

// A run of the page, below the part header's runCount; runsOffset is the part header's.
CLodPageRun CLodLoadPageRun(uint slabDescriptorIndex, uint pageByteOffset, uint runsOffset, uint run)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptorIndex)];
    return CLodPageRun_Load(slab, pageByteOffset + runsOffset * CLOD_PAGE_SECTION_UNIT + run * CLOD_PAGE_RUN_STRIDE);
}

// Whether a triangle page's clusters follow a skeleton. Its part's vertices say so in every page: a merged or assembled root's own
// record says nothing of the parts its portals reach.
bool CLodPageIsSkinned(CLodPageHeader header)
{
    return (header.attributeMask & CLOD_PAGE_ATTRIBUTE_JOINTS) != 0u;
}

// A name for a cluster's group that holds as long as its part is loaded, wherever its page is: the owner and the run's group.
uint CLodClusterGroupName(uint pageAddress, uint localMeshlet)
{
    const CLodPagePlace page = CLodPagePlaceOf(pageAddress);
    const CLodPartPageHeader part = CLodLoadPartPageHeader(page.slabDescriptorIndex, page.slabByteOffset);
    const CLodPageHeader header = LoadPageHeader(page.slabDescriptorIndex, page.slabByteOffset);
    // Both kinds of page have their descriptor offset at the same place.
    const uint run = header.formatAndKind == CLOD_VOXEL_PAGE_MAGIC
        ? CLodLoadVoxelClusterFromPage(page.slabDescriptorIndex, page.slabByteOffset, header.descriptorOffset, localMeshlet).run
        : CLodMeshletDescriptor_Load(ResourceDescriptorHeap[NonUniformResourceIndex(page.slabDescriptorIndex)],
            page.slabByteOffset + header.descriptorOffset + localMeshlet * CLOD_MESHLET_DESCRIPTOR_STRIDE).run;
    const uint group = CLodLoadPageRun(page.slabDescriptorIndex, page.slabByteOffset, part.runsOffset, run).group;
    return part.owner * 0x9E3779B1u ^ group;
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

#endif // CLOD_PAGE_ACCESS_HLSLI
