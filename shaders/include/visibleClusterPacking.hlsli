#ifndef CLOD_VISIBLE_CLUSTER_PACKING_HLSLI
#define CLOD_VISIBLE_CLUSTER_PACKING_HLSLI

#include "VsmShaders/vsmClipmap.hlsli"
#include "CLodShaders/include/clodPageAddress.hlsli"

static const uint CLOD_PACKED_VISIBLE_CLUSTER_STRIDE = 16u;
// Word 0: view ID (camera buffer index) in the low 10 bits, draw record index in the high 22.
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VIEW_BITS = 10u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VIEW_MASK = (1u << CLOD_PACKED_VISIBLE_CLUSTER_VIEW_BITS) - 1u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_INSTANCE_MASK = (1u << (32u - CLOD_PACKED_VISIBLE_CLUSTER_VIEW_BITS)) - 1u;
// Word 1: the page's address (clodPageAddress.hlsli) in the low 20 bits, the low 12 of the global group index above it.
// Word 2: the cluster's number in its page in the low 14 bits, the group's other 9 above it.
static const uint CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_BITS = 14u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_MASK = (1u << CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_BITS) - 1u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_GROUP_LOW_BITS = 32u - CLOD_PAGE_ADDRESS_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX = 0xFFFFFFFFu;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_BITS = 5u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_COORD_BITS = 5u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_PAGE_BITS = 2u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_MASK =
    (1u << CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_BITS) - 1u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_INVALID_CLIPMAP_BITS = CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_MASK;
// The 5-bit field names a sun clip's slice (0..21), or, for a local light face's view, the mip it renders as
// LOCAL_MIP_BASE + mip; that slice follows from the view (CLodVisibleClusterVsmSliceFromPayload).
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE = 23u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_SHIFT = 0u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_X_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_Y_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_X_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_COORD_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_X_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_Y_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_COORD_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_Y_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_X_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_PAGE_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_X_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_Y_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_PAGE_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_Y_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_X_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_PAGE_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_OVERFLOW_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_Y_SHIFT + CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_PAGE_BITS;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_HAS_BLOCK_DATA_SHIFT =
    CLOD_PACKED_VISIBLE_CLUSTER_VSM_OVERFLOW_SHIFT + 1u;
// Bits 25 to 28 and 30 are free. Keep cache-layer routing with the cluster instead of
// inferring it later from deformation type.
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VSM_DYNAMIC_LAYER_FLAG = 0x20000000u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_VOXEL_FLAG = 0x80000000u;

uint4 CLodLoadVisibleClusterPacked(ByteAddressBuffer buffer, uint clusterIndex)
{
    const uint byteOffset = clusterIndex * CLOD_PACKED_VISIBLE_CLUSTER_STRIDE;
    return uint4(
        buffer.Load(byteOffset + 0u),
        buffer.Load(byteOffset + 4u),
        buffer.Load(byteOffset + 8u),
        buffer.Load(byteOffset + 12u));
}

uint4 CLodLoadVisibleClusterPackedRW(RWByteAddressBuffer buffer, uint clusterIndex)
{
    const uint byteOffset = clusterIndex * CLOD_PACKED_VISIBLE_CLUSTER_STRIDE;
    return uint4(
        buffer.Load(byteOffset + 0u),
        buffer.Load(byteOffset + 4u),
        buffer.Load(byteOffset + 8u),
        buffer.Load(byteOffset + 12u));
}

uint4 CLodLoadVisibleClusterPackedGloballyCoherent(globallycoherent RWByteAddressBuffer buffer, uint clusterIndex)
{
    const uint byteOffset = clusterIndex * CLOD_PACKED_VISIBLE_CLUSTER_STRIDE;
    return uint4(
        buffer.Load(byteOffset + 0u),
        buffer.Load(byteOffset + 4u),
        buffer.Load(byteOffset + 8u),
        buffer.Load(byteOffset + 12u));
}

void CLodStoreVisibleClusterPackedWordsRW(RWByteAddressBuffer buffer, uint clusterIndex, uint4 packedCluster)
{
    const uint byteOffset = clusterIndex * CLOD_PACKED_VISIBLE_CLUSTER_STRIDE;
    buffer.Store(byteOffset + 0u, packedCluster.x);
    buffer.Store(byteOffset + 4u, packedCluster.y);
    buffer.Store(byteOffset + 8u, packedCluster.z);
    buffer.Store(byteOffset + 12u, packedCluster.w);
}

void CLodStoreVisibleClusterPackedWordsGloballyCoherent(globallycoherent RWByteAddressBuffer buffer, uint clusterIndex, uint4 packedCluster)
{
    const uint byteOffset = clusterIndex * CLOD_PACKED_VISIBLE_CLUSTER_STRIDE;
    buffer.Store(byteOffset + 0u, packedCluster.x);
    buffer.Store(byteOffset + 4u, packedCluster.y);
    buffer.Store(byteOffset + 8u, packedCluster.z);
    buffer.Store(byteOffset + 12u, packedCluster.w);
}

uint CLodVisibleClusterViewID(uint4 packedCluster)
{
    return packedCluster.x & CLOD_PACKED_VISIBLE_CLUSTER_VIEW_MASK;
}

uint CLodVisibleClusterInstanceID(uint4 packedCluster)
{
    return packedCluster.x >> CLOD_PACKED_VISIBLE_CLUSTER_VIEW_BITS;
}

uint CLodVisibleClusterLocalMeshletIndex(uint4 packedCluster)
{
    return packedCluster.z & CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_MASK;
}

// The page the cluster is in (clodPageAddress.hlsli).
uint CLodVisibleClusterPage(uint4 packedCluster)
{
    return packedCluster.y & CLOD_PAGE_ADDRESS_MASK;
}

// Global group index (21 bits), for clodSourceGroupValidation.hlsli and diagnostics. A ray hit's record has none.
static const uint CLOD_PACKED_VISIBLE_CLUSTER_NO_GROUP = 0x1FFFFFu;
uint CLodVisibleClusterGroupID(uint4 packedCluster)
{
    return (packedCluster.y >> CLOD_PAGE_ADDRESS_BITS) |
        (((packedCluster.z >> CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_BITS) & 0x1FFu) << CLOD_PACKED_VISIBLE_CLUSTER_GROUP_LOW_BITS);
}

uint CLodVisibleClusterPageSlabDescriptorIndex(uint4 packedCluster)
{
    return CLodPageDescriptorIndex(CLodVisibleClusterPage(packedCluster));
}

uint CLodVisibleClusterPageSlabByteOffset(uint4 packedCluster)
{
    return CLodPageByteOffset(CLodVisibleClusterPage(packedCluster));
}

uint CLodVisibleClusterVsmPayload(uint4 packedCluster)
{
    return packedCluster.w;
}

bool CLodVisibleClusterIsVoxel(uint4 packedCluster)
{
    return (packedCluster.w & CLOD_PACKED_VISIBLE_CLUSTER_VOXEL_FLAG) != 0u;
}

bool CLodVisibleClusterIsVoxelCube(uint4 packedCluster)
{
    return CLodVisibleClusterIsVoxel(packedCluster);
}

uint CLodVisibleClusterMarkVoxelPayload(uint vsmPayload)
{
    return vsmPayload | CLOD_PACKED_VISIBLE_CLUSTER_VOXEL_FLAG;
}

uint CLodVisibleClusterMarkDynamicShadowPayload(uint vsmPayload)
{
    return vsmPayload | CLOD_PACKED_VISIBLE_CLUSTER_VSM_DYNAMIC_LAYER_FLAG;
}

bool CLodVisibleClusterUsesDynamicShadowLayerFromPayload(uint vsmPayload)
{
    return (vsmPayload & CLOD_PACKED_VISIBLE_CLUSTER_VSM_DYNAMIC_LAYER_FLAG) != 0u;
}

bool CLodVisibleClusterUsesDynamicShadowLayer(uint4 packedCluster)
{
    return CLodVisibleClusterUsesDynamicShadowLayerFromPayload(
        CLodVisibleClusterVsmPayload(packedCluster));
}

uint CLodBuildVisibleClusterVsmPayloadFromClipmapIndex(uint shadowClipmapIndex)
{
    // Only a sun clip's slice fits the field; a local face's record names its mip (CLodVisibleClusterVsmFieldForLocalMip).
    const uint encodedClipmapIndex =
        shadowClipmapIndex < kVsmClipmapCount
            ? shadowClipmapIndex
            : CLOD_PACKED_VISIBLE_CLUSTER_VSM_INVALID_CLIPMAP_BITS;
    return encodedClipmapIndex << CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_SHIFT;
}

uint CLodPackVisibleClusterVsmPayloadForBlock(
    uint shadowClipmapIndex,
    uint2 blockCoord,
    uint2 minLocalPageCoord,
    uint2 maxLocalPageCoord,
    bool overflowed)
{
    // shadowClipmapIndex is the payload field: a sun clip's slice, or a local face's CLodVisibleClusterVsmFieldForLocalMip.
    const uint encodedField = shadowClipmapIndex < CLOD_PACKED_VISIBLE_CLUSTER_VSM_INVALID_CLIPMAP_BITS
        ? shadowClipmapIndex
        : CLOD_PACKED_VISIBLE_CLUSTER_VSM_INVALID_CLIPMAP_BITS;
    uint payload = encodedField << CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_SHIFT;
    payload |= (blockCoord.x & 0x1Fu) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_X_SHIFT;
    payload |= (blockCoord.y & 0x1Fu) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_Y_SHIFT;
    payload |= (minLocalPageCoord.x & 0x3u) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_X_SHIFT;
    payload |= (minLocalPageCoord.y & 0x3u) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_Y_SHIFT;
    payload |= (maxLocalPageCoord.x & 0x3u) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_X_SHIFT;
    payload |= (maxLocalPageCoord.y & 0x3u) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_Y_SHIFT;
    payload |= (overflowed ? 1u : 0u) << CLOD_PACKED_VISIBLE_CLUSTER_VSM_OVERFLOW_SHIFT;
    payload |= 1u << CLOD_PACKED_VISIBLE_CLUSTER_VSM_HAS_BLOCK_DATA_SHIFT;
    return payload;
}

uint CLodVisibleClusterShadowClipmapIndexFromPayload(uint vsmPayload)
{
    const uint encodedClipmapIndex =
        (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_SHIFT) & CLOD_PACKED_VISIBLE_CLUSTER_VSM_CLIPMAP_MASK;
    return encodedClipmapIndex == CLOD_PACKED_VISIBLE_CLUSTER_VSM_INVALID_CLIPMAP_BITS
        ? CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX
        : encodedClipmapIndex;
}

uint CLodVisibleClusterShadowClipmapIndex(uint4 packedCluster)
{
    return CLodVisibleClusterShadowClipmapIndexFromPayload(CLodVisibleClusterVsmPayload(packedCluster));
}

uint CLodVisibleClusterVsmFieldForLocalMip(uint mip)
{
    return CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE + mip;
}

// The mip a local face's payload renders, or kVsmLocalMipCount for a sun clip's or an invalid payload.
uint CLodVisibleClusterVsmLocalMipFromPayload(uint vsmPayload)
{
    const uint field = CLodVisibleClusterShadowClipmapIndexFromPayload(vsmPayload);
    return field >= CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE &&
            field < CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE + kVsmLocalMipCount
        ? field - CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE
        : kVsmLocalMipCount;
}

uint CLodVisibleClusterVsmSliceFromField(uint field, uint viewSlice)
{
    if (field < kVsmClipmapCount)
    {
        return field;
    }
    if (field < CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE ||
        field >= CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE + kVsmLocalMipCount ||
        viewSlice < kVsmFirstLocalSlice || viewSlice >= kVsmMaxSliceCount)
    {
        return kVsmInvalidSlice;
    }
    return viewSlice + VsmLocalMipSliceOffset(field - CLOD_PACKED_VISIBLE_CLUSTER_VSM_LOCAL_MIP_BASE);
}

// The slice a visible cluster's VSM payload renders into, or kVsmInvalidSlice. A sun clip's payload names
// its slice; a local face's names a mip, so its slice comes from the view's (Vsm::ViewSlices).
uint CLodVisibleClusterVsmSliceFromPayload(uint vsmPayload, uint viewID, StructuredBuffer<uint> viewSlices)
{
    const uint field = CLodVisibleClusterShadowClipmapIndexFromPayload(vsmPayload);
    if (field < kVsmClipmapCount)
    {
        return field;
    }
    return CLodVisibleClusterVsmSliceFromField(field, VsmFindClipmapIndexForView(viewID, viewSlices));
}

bool CLodVisibleClusterHasVsmBlockDataFromPayload(uint vsmPayload)
{
    return ((vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_HAS_BLOCK_DATA_SHIFT) & 0x1u) != 0u;
}

uint2 CLodVisibleClusterVsmBlockCoordFromPayload(uint vsmPayload)
{
    return uint2(
        (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_X_SHIFT) & 0x1Fu,
        (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_BLOCK_Y_SHIFT) & 0x1Fu);
}

uint2 CLodVisibleClusterVsmBlockOriginPageCoordFromPayload(uint vsmPayload)
{
    return VsmBlockOriginFromBlockCoord(CLodVisibleClusterVsmBlockCoordFromPayload(vsmPayload));
}

uint CLodVisibleClusterVsmActiveRectFromPayload(uint vsmPayload)
{
    return VsmPackBlockActiveRect(
        uint2(
            (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_X_SHIFT) & 0x3u,
            (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MIN_Y_SHIFT) & 0x3u),
        uint2(
            (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_X_SHIFT) & 0x3u,
            (vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_RECT_MAX_Y_SHIFT) & 0x3u),
        ((vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_OVERFLOW_SHIFT) & 0x1u) != 0u);
}

bool CLodVisibleClusterVsmBlockOverflowedFromPayload(uint vsmPayload)
{
    return ((vsmPayload >> CLOD_PACKED_VISIBLE_CLUSTER_VSM_OVERFLOW_SHIFT) & 0x1u) != 0u;
}

uint4 CLodPackVisibleCluster(
    uint viewID,
    uint instanceID,
    uint localMeshletIndex,
    uint groupID,
    uint pageAddress,
    uint shadowClipmapIndex)
{
    return uint4(
        (viewID & CLOD_PACKED_VISIBLE_CLUSTER_VIEW_MASK) |
            ((instanceID & CLOD_PACKED_VISIBLE_CLUSTER_INSTANCE_MASK) << CLOD_PACKED_VISIBLE_CLUSTER_VIEW_BITS),
        (pageAddress & CLOD_PAGE_ADDRESS_MASK) | (groupID << CLOD_PAGE_ADDRESS_BITS),
        (localMeshletIndex & CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_MASK) |
            ((groupID >> CLOD_PACKED_VISIBLE_CLUSTER_GROUP_LOW_BITS) << CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_BITS),
        CLodBuildVisibleClusterVsmPayloadFromClipmapIndex(shadowClipmapIndex));
}

uint4 CLodPackVisibleClusterWithVsmPayload(
    uint viewID,
    uint instanceID,
    uint localMeshletIndex,
    uint groupID,
    uint pageAddress,
    uint vsmPayload)
{
    return uint4(
        (viewID & CLOD_PACKED_VISIBLE_CLUSTER_VIEW_MASK) |
            ((instanceID & CLOD_PACKED_VISIBLE_CLUSTER_INSTANCE_MASK) << CLOD_PACKED_VISIBLE_CLUSTER_VIEW_BITS),
        (pageAddress & CLOD_PAGE_ADDRESS_MASK) | (groupID << CLOD_PAGE_ADDRESS_BITS),
        (localMeshletIndex & CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_MASK) |
            ((groupID >> CLOD_PACKED_VISIBLE_CLUSTER_GROUP_LOW_BITS) << CLOD_PACKED_VISIBLE_CLUSTER_MESHLET_BITS),
        vsmPayload);
}

void CLodStoreVisibleClusterRW(
    RWByteAddressBuffer buffer,
    uint clusterIndex,
    uint viewID,
    uint instanceID,
    uint localMeshletIndex,
    uint groupID,
    uint pageAddress,
    uint shadowClipmapIndex)
{
    CLodStoreVisibleClusterPackedWordsRW(
        buffer,
        clusterIndex,
        CLodPackVisibleCluster(
            viewID,
            instanceID,
            localMeshletIndex,
            groupID,
            pageAddress,
            shadowClipmapIndex));
}

void CLodStoreVisibleClusterWithVsmPayloadRW(
    RWByteAddressBuffer buffer,
    uint clusterIndex,
    uint viewID,
    uint instanceID,
    uint localMeshletIndex,
    uint groupID,
    uint pageAddress,
    uint vsmPayload)
{
    CLodStoreVisibleClusterPackedWordsRW(
        buffer,
        clusterIndex,
        CLodPackVisibleClusterWithVsmPayload(
            viewID,
            instanceID,
            localMeshletIndex,
            groupID,
            pageAddress,
            vsmPayload));
}

void CLodStoreVisibleClusterGloballyCoherent(
    globallycoherent RWByteAddressBuffer buffer,
    uint clusterIndex,
    uint viewID,
    uint instanceID,
    uint localMeshletIndex,
    uint groupID,
    uint pageAddress,
    uint shadowClipmapIndex)
{
    CLodStoreVisibleClusterPackedWordsGloballyCoherent(
        buffer,
        clusterIndex,
        CLodPackVisibleCluster(
            viewID,
            instanceID,
            localMeshletIndex,
            groupID,
            pageAddress,
            shadowClipmapIndex));
}

void CLodStoreVisibleClusterWithVsmPayloadGloballyCoherent(
    globallycoherent RWByteAddressBuffer buffer,
    uint clusterIndex,
    uint viewID,
    uint instanceID,
    uint localMeshletIndex,
    uint groupID,
    uint pageAddress,
    uint vsmPayload)
{
    CLodStoreVisibleClusterPackedWordsGloballyCoherent(
        buffer,
        clusterIndex,
        CLodPackVisibleClusterWithVsmPayload(
            viewID,
            instanceID,
            localMeshletIndex,
            groupID,
            pageAddress,
            vsmPayload));
}

#endif
