#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <DirectXMath.h>

#include <ORGClusterLOD/ClusterLODShaderTypes.h>

// CLod's GPU structures and packed-record constants. Each layout matches its HLSL mirror byte for byte; BasicRenderer's
// ShaderBuffers.h includes this header, so the names stay where its users find them.

namespace org::clod {

// One root palette row: the host's material record for one material of a hierarchy root, two words. The host stores palette
// rows in its material record table and its shaders read them through clod.material; CLod carries the words and never reads
// them.
struct CLodMaterialPaletteEntry {
    unsigned int hostWords[2] = {};
};
static_assert(sizeof(CLodMaterialPaletteEntry) == 8u);

// The page pool's GPU-visible page table entry - maps a virtual page ID to a slab + byte offset.
struct PageTableEntry
{
    uint32_t slabIndex      = 0; // Which slab ByteAddressBuffer this page lives in.
    uint32_t slabByteOffset = 0; // Byte offset of the page start within that slab.
};

struct CLodRuntimeAssemblyTransform
{
    DirectX::XMFLOAT4 modelRow0 = {};
    DirectX::XMFLOAT4 modelRow1 = {};
    DirectX::XMFLOAT4 modelRow2 = {};
    DirectX::XMFLOAT4 prevModelRow0 = {};
    DirectX::XMFLOAT4 prevModelRow1 = {};
    DirectX::XMFLOAT4 prevModelRow2 = {};
};

struct CLodMeshMetadata
{
    uint32_t groupsBase;
    uint32_t segmentsBase;
    uint32_t lodNodesBase;
    uint32_t topNode; // global node index to start traversal from
    uint32_t groupChunkTableBase;
    uint32_t groupChunkTableCount;
    uint32_t pageMapBase; // global offset into GroupPageMap buffer for this mesh
    uint32_t lodLevelInfoBase;
    uint32_t lodLevelCount;
    uint32_t maxDepth;
    uint32_t assemblyTransformBase;
    uint32_t assemblyTransformCount;
    uint32_t assemblyInstanceBase;
    uint32_t assemblyInstanceCount;
    uint32_t assemblyBoneRemapBase;
    uint32_t assemblyBoneRemapCount;
    uint32_t nodeSkinningInfoBase;
    uint32_t nodeSkinningInfoCount;
    uint32_t nodeBoneIndexBase;
    uint32_t nodeBoneIndexCount;
    uint32_t nodeBoneLimit;
    uint32_t meshIdentityLo;
    uint32_t meshIdentityHi;
    uint32_t materialSlotCount; // >1: descriptors store a material slot (word 15)
    float coarseCutSphere[4]{};
    float coarseCutRefineError = -1.0f;
    float coarseCutMinError = 0.0f;
    uint32_t vertexFlags = 0u; // the host's vertex layout flags (VERTEX_*), as the mesh's pages and skinning take them
    uint32_t meshFlags = 0u; // CLOD_MESH_FLAG_*
    uint32_t vertexByteSize = 0u; // the host's vertex stride
    uint32_t numVertices = 0u; // the host mesh's vertex count
    uint32_t pad0[2]{};
};
static_assert(sizeof(CLodMeshMetadata) == 144, "CLodMeshMetadata must match the HLSL structured-buffer layout");
// A hierarchy root: its portals open other meshes (parts) with transforms, which ray tracing places per row.
inline constexpr uint32_t CLOD_MESH_FLAG_PART_PORTAL_ROOT = 1u << 0;

// A group as shaders read it, in global indices. The builder's record is ClusterLODGroup; CLodGeometryStore makes this from it at
// registration.
struct CLodGpuGroup
{
    clodBounds bounds; // center/radius/error
    uint32_t firstMeshlet = 0;
    uint32_t meshletCount = 0;
    int32_t depth = 0;
    uint32_t partIndex = 0; // the CLodMeshMetadata row of the part that owns the group
    float measuredGeometricError = 0.0f; // mesh units; bounds.error when the part has no error channels
    uint32_t firstSegment = 0;
    uint32_t segmentCount = 0;
    float appearanceError = 0.0f; // mesh units; 0 when the part has no error channels
    uint32_t flags = 0; // CLOD_GROUP_FLAG_*
    uint32_t pageMapBase = 0;
    uint32_t pageCount = 0;
    int32_t parentGroupId = -1; // -1 at the top of the part
    float maxParentError = 0.0f;
    float representationError = 0.0f;
    int32_t branchGroupId = -1;
};
static_assert(sizeof(CLodGpuGroup) == 80, "CLodGpuGroup must match clodStructs.hlsli");

struct CLodHierarchyLevelInfo
{
    uint32_t topNode = 0;
    uint32_t nodeRangeOffset = 0;
    uint32_t nodeRangeCount = 0;
    uint32_t pad0 = 0;
};

struct CLodStreamingRequest
{
    uint32_t groupGlobalIndex = 0;
    uint32_t drawRecordIndex = 0;
    uint32_t reserved = 0; // zero; keeps the 16-byte request layout
    uint32_t viewId = 0; // low 16 bits: viewId, high 16 bits: quantized priority
};

struct CLodStreamingRuntimeState
{
    uint32_t activeGroupScanCount = 0;
    uint32_t unloadAfterFrames = 120;
    uint32_t activeGroupsBitsetWordCount = 0;
    uint32_t pad2 = 0;
};

struct CLodReplayBufferState {
    uint32_t nodeWriteCount = 0;
    uint32_t meshletWriteCount = 0;
    uint32_t nodeDropped = 0;
    uint32_t meshletDropped = 0;
    uint32_t visibleClusterCombinedCount = 0;
    uint32_t reyesSplitWriteCount = 0;
    uint32_t reyesDiceWriteCount = 0;
    uint32_t reyesSplitDropped = 0;
    uint32_t reyesDiceDropped = 0;
    // Virtual shadow map culling work dropped for a full queue or buffer or a page not resident, beyond the counts
    // above. The shadow map completes admitted pages that received no depth only when all of these are zero.
    uint32_t shadowWorkDropped = 0;
};

struct CLodViewDepthSRVIndex {
    uint32_t cameraBufferIndex = 0;
    uint32_t linearDepthSRVIndex = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};

struct CLodNodeGpuInput {
    uint32_t entrypointIndex = 0;
    uint32_t numRecords = 0;
    uint64_t recordsAddress = 0;
    uint64_t recordStride = 0;
};

struct CLodMultiNodeGpuInput {
    uint32_t numNodeInputs = 0;
    uint32_t pad0 = 0;
    uint64_t nodeInputsAddress = 0;
    uint64_t nodeInputStride = 0;
};

struct VisibleCluster {
    unsigned int viewID;
    unsigned int instanceID;
    unsigned int localMeshletIndex;       // page-local meshlet index
    unsigned int groupID;
    unsigned int pageSlabDescriptorIndex;
    unsigned int pageSlabByteOffset;
    unsigned int shadowClipmapIndex;      // Virtual shadow clipmap index, or 0xFFFFFFFF when not applicable
    unsigned int virtualShadowPayload;
    bool hasVirtualShadowBlockData;
    bool virtualShadowBlockOverflowed;
    unsigned int virtualShadowBlockCoordX;
    unsigned int virtualShadowBlockCoordY;
    unsigned int virtualShadowActiveMinPageX;
    unsigned int virtualShadowActiveMinPageY;
    unsigned int virtualShadowActiveMaxPageX;
    unsigned int virtualShadowActiveMaxPageY;
};

inline constexpr uint32_t PackedVisibleClusterViewBits = 10u;
inline constexpr uint32_t PackedVisibleClusterInstanceBits = 22u;
inline constexpr uint32_t PackedVisibleClusterViewMask = (1u << PackedVisibleClusterViewBits) - 1u;
// Draw record indices above this do not fit a packed visible cluster.
inline constexpr uint32_t PackedVisibleClusterInstanceMask = (1u << PackedVisibleClusterInstanceBits) - 1u;
inline constexpr uint32_t PackedVisibleClusterLocalMeshletBits = 14u;
inline constexpr uint32_t PackedVisibleClusterGroupBits = 21u; // 20 in words 1-2, the 21st in word 3 bit 30
// Global CLod index spaces, bounded by what the packed records hold.
inline constexpr uint64_t CLodMaxGlobalGroups = 1ull << PackedVisibleClusterGroupBits;

// CLod::LinkTargets: a link group's targets in a row from its firstSegment, a group each. clodPartAccess.hlsli reads them.
inline constexpr uint32_t CLodLinkTargetGroupMask = (1u << 24) - 1u;
inline constexpr uint32_t CLodLinkTargetBranchShift = 24u; // the CLOD_BRANCH_* of the views that need the target
inline constexpr uint32_t CLodLinkTargetLastBit = 1u << 31;
static_assert(CLodMaxGlobalGroups <= CLodLinkTargetGroupMask + 1ull);
inline constexpr uint64_t CLodMaxGlobalNodes = 1ull << 29; // TraverseNodeRecord node id
inline constexpr uint64_t CLodMaxGlobalPageMapEntries = 1ull << 20; // voxel clusters pack their page-map slot in 20 bits
inline constexpr uint32_t PackedVisibleClusterPageDescriptorBits = 20u;
inline constexpr uint32_t PackedVisibleClusterPageOffsetLowBits = 10u;
inline constexpr uint32_t PackedVisibleClusterPageOffsetHighBits = 4u;
// Page offsets in 4 KiB units, 14 bits: slabs of up to 64 MiB (PagePool::kMaxSlabBytes).
inline constexpr uint32_t PackedVisibleClusterPageOffsetShift = 12u;
inline constexpr uint32_t PackedVisibleClusterInvalidShadowClipmapIndex = 0xFFFFFFFFu;
inline constexpr uint32_t PackedVisibleClusterStrideBytes = 16u;
// Per visible cluster beside the packed record: (assembly transform index, material palette index).
inline constexpr uint32_t CLodVisibleClusterSideBandStride = 2u * sizeof(uint32_t);
inline constexpr uint32_t PackedVisibleClusterVsmClipmapBits = 5u;
inline constexpr uint32_t PackedVisibleClusterVsmBlockCoordBits = 5u;
inline constexpr uint32_t PackedVisibleClusterVsmLocalPageBits = 2u;
inline constexpr uint32_t PackedVisibleClusterVsmClipmapMask = (1u << PackedVisibleClusterVsmClipmapBits) - 1u;
inline constexpr uint32_t PackedVisibleClusterVsmInvalidClipmapBits = PackedVisibleClusterVsmClipmapMask;
inline constexpr uint32_t PackedVisibleClusterVsmClipmapShift = 0u;
inline constexpr uint32_t PackedVisibleClusterVsmBlockXShift = PackedVisibleClusterVsmClipmapShift + PackedVisibleClusterVsmClipmapBits;
inline constexpr uint32_t PackedVisibleClusterVsmBlockYShift = PackedVisibleClusterVsmBlockXShift + PackedVisibleClusterVsmBlockCoordBits;
inline constexpr uint32_t PackedVisibleClusterVsmRectMinXShift = PackedVisibleClusterVsmBlockYShift + PackedVisibleClusterVsmBlockCoordBits;
inline constexpr uint32_t PackedVisibleClusterVsmRectMinYShift = PackedVisibleClusterVsmRectMinXShift + PackedVisibleClusterVsmLocalPageBits;
inline constexpr uint32_t PackedVisibleClusterVsmRectMaxXShift = PackedVisibleClusterVsmRectMinYShift + PackedVisibleClusterVsmLocalPageBits;
inline constexpr uint32_t PackedVisibleClusterVsmRectMaxYShift = PackedVisibleClusterVsmRectMaxXShift + PackedVisibleClusterVsmLocalPageBits;
inline constexpr uint32_t PackedVisibleClusterVsmOverflowShift = PackedVisibleClusterVsmRectMaxYShift + PackedVisibleClusterVsmLocalPageBits;
inline constexpr uint32_t PackedVisibleClusterVsmHasBlockDataShift = PackedVisibleClusterVsmOverflowShift + 1u;

inline VisibleCluster DecodePackedVisibleCluster(const std::byte* data)
{
    uint32_t word0 = 0;
    uint32_t word1 = 0;
    uint32_t word2 = 0;
    uint32_t word3 = 0;
    std::memcpy(&word0, data + 0, sizeof(uint32_t));
    std::memcpy(&word1, data + 4, sizeof(uint32_t));
    std::memcpy(&word2, data + 8, sizeof(uint32_t));
    std::memcpy(&word3, data + 12, sizeof(uint32_t));

    VisibleCluster cluster{};
    cluster.viewID = word0 & PackedVisibleClusterViewMask;
    cluster.instanceID = (word0 >> PackedVisibleClusterViewBits) & PackedVisibleClusterInstanceMask;
    cluster.localMeshletIndex = word1 & 0x3FFFu;
    cluster.groupID = ((word1 >> PackedVisibleClusterLocalMeshletBits) & 0x3FFFFu) | ((word2 & 0x3u) << 18u) |
        (((word3 >> 30u) & 0x1u) << 20u);
    cluster.pageSlabDescriptorIndex = (word2 >> 2u) & 0xFFFFFu;
    const uint32_t pageOffsetUnits =
        ((word2 >> 22u) & 0x3FFu) |
        (((word3 >> 25u) & 0xFu) << PackedVisibleClusterPageOffsetLowBits);
    cluster.pageSlabByteOffset = pageOffsetUnits << PackedVisibleClusterPageOffsetShift;
    cluster.virtualShadowPayload = word3 & ~((0xFu << 25u) | (1u << 30u));

    const uint32_t encodedClipmapIndex =
        (word3 >> PackedVisibleClusterVsmClipmapShift) & PackedVisibleClusterVsmClipmapMask;
    cluster.shadowClipmapIndex = encodedClipmapIndex == PackedVisibleClusterVsmInvalidClipmapBits
        ? PackedVisibleClusterInvalidShadowClipmapIndex
        : encodedClipmapIndex;
    cluster.hasVirtualShadowBlockData = ((word3 >> PackedVisibleClusterVsmHasBlockDataShift) & 0x1u) != 0u;
    cluster.virtualShadowBlockOverflowed = ((word3 >> PackedVisibleClusterVsmOverflowShift) & 0x1u) != 0u;
    cluster.virtualShadowBlockCoordX = (word3 >> PackedVisibleClusterVsmBlockXShift) & 0x1Fu;
    cluster.virtualShadowBlockCoordY = (word3 >> PackedVisibleClusterVsmBlockYShift) & 0x1Fu;
    cluster.virtualShadowActiveMinPageX = (word3 >> PackedVisibleClusterVsmRectMinXShift) & 0x3u;
    cluster.virtualShadowActiveMinPageY = (word3 >> PackedVisibleClusterVsmRectMinYShift) & 0x3u;
    cluster.virtualShadowActiveMaxPageX = (word3 >> PackedVisibleClusterVsmRectMaxXShift) & 0x3u;
    cluster.virtualShadowActiveMaxPageY = (word3 >> PackedVisibleClusterVsmRectMaxYShift) & 0x3u;
    return cluster;
}

} // namespace org::clod
