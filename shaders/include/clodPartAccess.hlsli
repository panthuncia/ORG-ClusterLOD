#ifndef CLOD_PART_ACCESS_HLSLI
#define CLOD_PART_ACCESS_HLSLI

// What shaders read of a part before they are in its pages, and by name: its record, where a page of it is, and what a placement
// gives it (docs/glossary.md). clodPartPages.hlsli and clodPageWalk.hlsli read the rest. No other shader names the buffers below
// (CLodPartAccessAudit).

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"

// ---- Part records

CLodMeshMetadata CLodLoadMeshMetadata(uint partIndex)
{
    StructuredBuffer<CLodMeshMetadata> metadata = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshMetadata)];
    return metadata[partIndex];
}

// ---- Placements

// A placement's name (CLodInstanceName): bit 31, then the record's 64-byte block in its page above the page's address.
// The sentinel for no placement has bit 31 too, so callers test for it first.
static const uint CLOD_INSTANCE_NAME_IN_PAGE = 0x80000000u;

uint CLodInstanceName(uint pageAddress, uint instancesOffset, uint instance)
{
    return CLOD_INSTANCE_NAME_IN_PAGE | ((((instancesOffset * CLOD_PAGE_SECTION_UNIT) >> 6u) + instance) << CLOD_PAGE_ADDRESS_BITS) |
        (pageAddress & CLOD_PAGE_ADDRESS_MASK);
}

uint CLodInstanceByteOffset(uint instanceName)
{
    return CLodPageByteOffset(instanceName) + (((instanceName >> CLOD_PAGE_ADDRESS_BITS) & 0x3FFu) << 6u);
}

ClusterLODAssemblyTransform CLodLoadAssemblyTransform(uint instanceName)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(instanceName))];
    const uint address = CLodInstanceByteOffset(instanceName);
    ClusterLODAssemblyTransform transform;
    transform.row0 = asfloat(slab.Load4(address + CLOD_PART_INSTANCE_RECORD_ROW0_BYTE_OFFSET));
    transform.row1 = asfloat(slab.Load4(address + CLOD_PART_INSTANCE_RECORD_ROW1_BYTE_OFFSET));
    transform.row2 = asfloat(slab.Load4(address + CLOD_PART_INSTANCE_RECORD_ROW2_BYTE_OFFSET));
    return transform;
}

// What a placement gives its part; zeros for no placement.
CLodAssemblyPlacement CLodLoadAssemblyPlacement(uint instanceName)
{
    CLodAssemblyPlacement placement = (CLodAssemblyPlacement)0;
    if (instanceName == CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
    {
        return placement;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(instanceName))];
    const uint3 words = slab.Load3(CLodInstanceByteOffset(instanceName) + CLOD_PART_INSTANCE_RECORD_MATERIAL_BASE_BYTE_OFFSET);
    placement.materialBase = words.x;
    placement.boneRemapCount = words.z & 0xFFFFu;
    placement.skinBase = words.z >> 16u;
    if (placement.boneRemapCount != 0u)
    {
        const uint page = CLodPageByteOffset(instanceName);
        const uint section = slab.Load(page + CLOD_PART_PAGE_HEADER_OFFSET + CLOD_PART_PAGE_HEADER_BONE_REMAPS_OFFSET_BYTE_OFFSET) & 0xFFFFu;
        // For CLodLoadAssemblyBoneRemapIndex: the pool's buffer, and the first index's place there in words.
        placement.boneRemapBase = (CLodPageBufferIndex(instanceName) << 29u) | (((page + section * CLOD_PAGE_SECTION_UNIT) >> 2u) + words.y);
    }
    return placement;
}

// CLodLoadAssemblyPlacement's skinBase alone.
uint CLodLoadPlacementSkinBase(uint instanceName)
{
    if (instanceName == CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
    {
        return 0u;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(instanceName))];
    return slab.Load(CLodInstanceByteOffset(instanceName) + CLOD_PART_INSTANCE_RECORD_BONE_REMAP_COUNT_BYTE_OFFSET) >> 16u;
}

// The draw's joint for a part's joint, by index from the placement's boneRemapBase.
uint CLodLoadAssemblyBoneRemapIndex(uint remapIndex)
{
    ConstantBuffer<ClodFrameConstants> frame = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Frame)];
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(frame.pagePoolDescriptorBase + ((remapIndex >> 29u) & 3u))];
    return slab.Load((remapIndex & 0x1FFFFFFFu) << 2u);
}

// ---- Pages

// Raised by streaming when the use report has to start over (CLodUseReport.h).
uint CLodUseReportRestart()
{
    StructuredBuffer<CLodStreamingRuntimeState> runtimeState = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingRuntimeState)];
    return runtimeState[0].useRestart;
}

// The name streaming knows a page by: its part, and its entry there (CLodPackEntryName).
uint CLodPageName(uint partIndex, uint entry)
{
    return entry | (partIndex << 15u);
}

uint CLodPageNamePart(uint name)
{
    return name >> 15u;
}

uint CLodPageNameEntry(uint name)
{
    return name & 0x7FFFu;
}

// Where a part's page is, by its entry: from the part's root page, whose directory says where the others are. CLOD_PAGE_NONE when it is not in.
uint CLodFindPage(uint partIndex, uint entry)
{
    StructuredBuffer<CLodMeshMetadata> parts = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshMetadata)];
    uint count = 0u;
    uint stride = 0u;
    parts.GetDimensions(count, stride);
    if (partIndex >= count)
    {
        return CLOD_PAGE_NONE;
    }
    StructuredBuffer<uint> rootPages = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::RootPages)];
    uint rows = 0u;
    rootPages.GetDimensions(rows, stride);
    const uint slot = parts[partIndex].rootPageSlot;
    if (slot == 0u || slot > rows)
    {
        return CLOD_PAGE_NONE;
    }
    const uint root = rootPages[slot - 1u] & CLOD_PAGE_ADDRESS_MASK;
    if (root == CLOD_PAGE_NONE)
    {
        return CLOD_PAGE_NONE;
    }
    const CLodPagePlace place = CLodPagePlaceOf(root);
    const CLodPartPageHeader header = CLodLoadPartPageHeader(place.slabDescriptorIndex, place.slabByteOffset);
    // Another page: the row is of a table from before the root page went, or of the part that had it before.
    if (header.owner != partIndex || header.entry != 0u || entry >= header.directoryEntries)
    {
        return CLOD_PAGE_NONE;
    }
    if (entry == 0u)
    {
        return root;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(place.slabDescriptorIndex)];
    const uint word = slab.Load(place.slabByteOffset + header.directoryOffset * CLOD_PAGE_SECTION_UNIT + entry * 4u);
    return word == CLOD_DIRECTORY_UNLOADABLE ? CLOD_PAGE_NONE : word & CLOD_PAGE_ADDRESS_MASK;
}

#endif // CLOD_PART_ACCESS_HLSLI
