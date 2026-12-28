#ifndef CLOD_PAGE_ADDRESS_HLSLI
#define CLOD_PAGE_ADDRESS_HLSLI

// Where a geometry page is in the page pool (org::clod::PagePool): 20 bits, the pool buffer in the top 2 and the page's
// offset in that buffer in 4 KiB steps in the low 18. The buffers' raw views are next to each other in the descriptor heap from
// ClodFrameConstants::pagePoolDescriptorBase on, so an address gives the view without a table. 0 is no page.
//
// A pass that turns an address into a view declares CLod::Frame.

#include "CLodShaders/include/clodSceneTypes.hlsli"

static const uint CLOD_PAGE_ADDRESS_BITS = 20u;
static const uint CLOD_PAGE_ADDRESS_MASK = (1u << CLOD_PAGE_ADDRESS_BITS) - 1u;
static const uint CLOD_PAGE_ADDRESS_OFFSET_BITS = 18u;
static const uint CLOD_PAGE_ADDRESS_OFFSET_SHIFT = 12u;
static const uint CLOD_PAGE_NONE = 0u;

// The pool buffer's descriptor-heap index and the page's byte offset in it. Threads of a wave can name different buffers.
struct CLodPagePlace
{
    uint slabDescriptorIndex;
    uint slabByteOffset;
};

uint CLodPageBufferIndex(uint pageAddress)
{
    return (pageAddress & CLOD_PAGE_ADDRESS_MASK) >> CLOD_PAGE_ADDRESS_OFFSET_BITS;
}

uint CLodPageByteOffset(uint pageAddress)
{
    return (pageAddress & ((1u << CLOD_PAGE_ADDRESS_OFFSET_BITS) - 1u)) << CLOD_PAGE_ADDRESS_OFFSET_SHIFT;
}

uint CLodPageDescriptorIndex(uint pageAddress)
{
    ConstantBuffer<ClodFrameConstants> frame = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Frame)];
    return frame.pagePoolDescriptorBase + CLodPageBufferIndex(pageAddress);
}

CLodPagePlace CLodPagePlaceOf(uint pageAddress)
{
    CLodPagePlace place;
    place.slabDescriptorIndex = CLodPageDescriptorIndex(pageAddress);
    place.slabByteOffset = CLodPageByteOffset(pageAddress);
    return place;
}

#endif // CLOD_PAGE_ADDRESS_HLSLI
