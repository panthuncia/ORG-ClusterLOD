#ifndef CLOD_PART_PAGES_HLSLI
#define CLOD_PART_PAGES_HLSLI

// How the hierarchy walk finds pages. A part is entered once, by number and root slot (CLodEnterPart): the root page is checked to
// be that part's, and its directory's name is then good for the whole frame. With the name, whether a page of the part is in is one
// load (CLodPageInPart). Other parts are entered by their row in front of the directory (CLodEnterReference).
//
// Nothing here waits or loops, and a part or page that is not in is 0. Names go no further than the frame they were made in: a root
// page can move or go between frames.

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"

// A directory's name: the root page's address, and above it the directory's place in that page in 64-byte blocks.
static const uint CLOD_DIRECTORY_NONE = 0u;

// The pages that the frame used, a bit for each address, behind the bits for groups in CLod::StreamingTouchedGroupsBits.
static const uint CLOD_USED_PAGE_BITS_FIRST_WORD = (1u << 24u) >> 5u; // CLodTouchedGroupBitsWordCount

uint CLodDirectoryName(uint rootPage, uint directoryOffset)
{
    return (rootPage & CLOD_PAGE_ADDRESS_MASK) | ((directoryOffset * CLOD_PAGE_SECTION_UNIT) >> 6u) << CLOD_PAGE_ADDRESS_BITS;
}

uint CLodDirectoryByteOffset(uint directory)
{
    return CLodPageByteOffset(directory) + ((directory >> CLOD_PAGE_ADDRESS_BITS) << 6u);
}

// The directory of a part whose root page is in, else CLOD_DIRECTORY_NONE.
uint CLodEnterPart(uint partIndex, uint rootSlot)
{
    StructuredBuffer<uint> rootPages = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::RootPages)];
    uint rows = 0u;
    uint stride = 0u;
    rootPages.GetDimensions(rows, stride);
    if (rootSlot == 0u || rootSlot > rows)
    {
        return CLOD_DIRECTORY_NONE;
    }
    const uint root = rootPages[rootSlot - 1u] & CLOD_PAGE_ADDRESS_MASK;
    if (root == CLOD_PAGE_NONE)
    {
        return CLOD_DIRECTORY_NONE;
    }
    const CLodPagePlace place = CLodPagePlaceOf(root);
    const CLodPartPageHeader header = CLodLoadPartPageHeader(place.slabDescriptorIndex, place.slabByteOffset);
    // Another page: the row is of a table from before the root page went, or of the part that had it before. The flag is for part 0,
    // whose number a page of zeros has too.
    if (header.owner != partIndex || (header.flags & CLOD_PAGE_FLAG_ROOT) == 0u)
    {
        return CLOD_DIRECTORY_NONE;
    }
    return CLodDirectoryName(root, header.directoryOffset);
}

// Whether streaming gave up on the part itself.
bool CLodPartIsUnloadable(uint rootSlot)
{
    StructuredBuffer<uint> rootPages = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::RootPages)];
    return rootSlot != 0u && rootPages[rootSlot - 1u] == CLOD_DIRECTORY_UNLOADABLE;
}

// The directory of the part that a page is of. The page's header is at hand wherever a node is read.
uint CLodEnterPageOwner(uint pageAddress, CLodPartPageHeader header)
{
    if ((header.flags & CLOD_PAGE_FLAG_ROOT) != 0u)
    {
        return CLodDirectoryName(pageAddress, header.directoryOffset);
    }
    StructuredBuffer<CLodMeshMetadata> parts = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshMetadata)];
    return CLodEnterPart(header.owner, parts[header.owner].rootPageSlot);
}

// The part that a link's target or an instance names (CLodPartReference); 0 is the directory's own part. The part has its number
// whether it is in or not.
CLodPartReference CLodLoadPartReference(uint directory, uint reference)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(directory))];
    return CLodPartReference_Load(slab, CLodDirectoryByteOffset(directory) - reference * CLOD_PART_REFERENCE_STRIDE);
}

uint CLodEnterReference(uint directory, uint reference)
{
    if (reference == 0u || directory == CLOD_DIRECTORY_NONE)
    {
        return directory;
    }
    const CLodPartReference row = CLodLoadPartReference(directory, reference);
    return CLodEnterPart(row.part, row.rootSlot);
}

// The directory's word for an entry of its part: the page's address, 0 while it is not in, or CLOD_DIRECTORY_UNLOADABLE when streaming
// gave up on it.
uint CLodDirectoryWord(uint directory, uint entry)
{
    if (entry == 0u || directory == CLOD_DIRECTORY_NONE)
    {
        return directory & CLOD_PAGE_ADDRESS_MASK;
    }
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(directory))];
    return slab.Load(CLodDirectoryByteOffset(directory) + entry * 4u);
}

// A page of the part by its entry, CLOD_PAGE_NONE when it is not in.
uint CLodPageInPart(uint directory, uint entry)
{
    return CLodDirectoryWord(directory, entry) & CLOD_PAGE_ADDRESS_MASK;
}

// ---- Links

// One target of a link, by its number below 1 + CLodLinkNameMoreTargets. index: the link's record, from 0.
uint CLodLoadLinkTargetWord(uint pageAddress, uint linksOffset, uint index, uint target)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(pageAddress))];
    const uint link = CLodPageByteOffset(pageAddress) + linksOffset * CLOD_PAGE_SECTION_UNIT + index * CLOD_LINK_STRIDE;
    return slab.Load(link + CLOD_LINK_TARGET_BYTE_OFFSET + target * 4u);
}

CLodLink CLodLoadLink(uint pageAddress, uint linksOffset, uint index)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(pageAddress))];
    return CLodLink_Load(slab, CLodPageByteOffset(pageAddress) + linksOffset * CLOD_PAGE_SECTION_UNIT + index * CLOD_LINK_STRIDE);
}

uint CLodLinkWordEntry(uint word)
{
    return word & 0x7FFFu;
}

uint CLodLinkWordPart(uint word)
{
    return word >> 15u;
}

// ---- Nodes. A node's name: its page's address, and above it its 64-byte block in the page.

uint CLodNodeName(uint pageAddress, uint block)
{
    return (pageAddress & CLOD_PAGE_ADDRESS_MASK) | (block << CLOD_PAGE_ADDRESS_BITS);
}

// Whether a node is the top of the part with this root slot. So is the name of a part that was not in when it was made, with page 0.
bool CLodNodeIsPartsTop(uint nodeName, uint rootSlot)
{
    StructuredBuffer<uint> rootPages = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::RootPages)];
    const uint page = nodeName & CLOD_PAGE_ADDRESS_MASK;
    return ((nodeName >> CLOD_PAGE_ADDRESS_BITS) & 0x1FFu) == CLOD_PAGE_FIRST_NODE_BLOCK &&
        (page == CLOD_PAGE_NONE || (rootSlot != 0u && (rootPages[rootSlot - 1u] & CLOD_PAGE_ADDRESS_MASK) == page));
}

CLodPageNode CLodLoadPageNode(uint nodeName)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(CLodPageDescriptorIndex(nodeName))];
    return CLodPageNode_Load(slab, CLodPageByteOffset(nodeName) + (((nodeName >> CLOD_PAGE_ADDRESS_BITS) & 0x1FFu) << 6u));
}

// A node's bones: its row in the page's node skinning, and where its list starts.
struct CLodNodeBones
{
    uint count;
    uint flags; // CLOD_NODE_SKINNING_FLAG_*
    uint slabDescriptorIndex;
    uint firstByteOffset;
};

// False when the page's part has no skeleton.
bool CLodTryFindPageNodeBones(uint nodeName, out CLodNodeBones bones)
{
    bones = (CLodNodeBones)0;
    const CLodPagePlace page = CLodPagePlaceOf(nodeName);
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(page.slabDescriptorIndex)];
    const uint2 words = slab.Load2(page.slabByteOffset + CLOD_PART_PAGE_HEADER_OFFSET + CLOD_PART_PAGE_HEADER_NODE_SKINNING_OFFSET_BYTE_OFFSET);
    const uint rows = words.x & 0xFFFFu;
    if (rows == 0u)
    {
        return false;
    }
    const uint row = ((nodeName >> CLOD_PAGE_ADDRESS_BITS) & 0x1FFu) - CLOD_PAGE_FIRST_NODE_BLOCK;
    const CLodPageNodeSkinning skinning =
        CLodPageNodeSkinning_Load(slab, page.slabByteOffset + rows * CLOD_PAGE_SECTION_UNIT + row * CLOD_PAGE_NODE_SKINNING_STRIDE);
    bones.count = skinning.boneCount;
    bones.flags = skinning.flags;
    bones.slabDescriptorIndex = page.slabDescriptorIndex;
    bones.firstByteOffset = page.slabByteOffset + (words.y & 0xFFFFu) * CLOD_PAGE_SECTION_UNIT + skinning.firstBone * 4u;
    return true;
}

uint CLodLoadPageNodeBone(CLodNodeBones bones, uint bone)
{
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(bones.slabDescriptorIndex)];
    return slab.Load(bones.firstByteOffset + bone * 4u);
}

#endif // CLOD_PART_PAGES_HLSLI
