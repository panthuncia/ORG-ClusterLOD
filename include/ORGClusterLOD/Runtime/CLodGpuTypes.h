#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <DirectXMath.h>

#include <ORGClusterLOD/ClusterLODShaderTypes.h>

// CLod's GPU structures and packed-record constants. Each layout matches its HLSL mirror byte for byte; BasicRenderer's
// ShaderBuffers.h includes this header, so the names stay where its users find them.

namespace org::clod {

// One root palette row: the host's material record for one material of a hierarchy root, three words. The host stores palette
// rows in its material record table and its shaders read them through clod.material; CLod carries the words and never reads
// them.
struct CLodMaterialPaletteEntry {
    unsigned int hostWords[3] = {};
};
static_assert(sizeof(CLodMaterialPaletteEntry) == 12u);

// Where a material's clusters go, by what the material does (clodMaterialSlot.hlsli has the same bits; ClodHostMaterialRoutes gives
// a slot's). 0: it writes depth, and its clusters go to the visibility buffer's list. A mesh's union is the OR of its slots'.
inline constexpr uint32_t CLOD_ROUTE_LATE_TRANSPARENT = 1u << 0u; // the late list of blended surfaces
inline constexpr uint32_t CLOD_ROUTE_LATE_MASK = 0xFFu;           // one bit for each late list
inline constexpr uint32_t CLOD_ROUTE_NO_SHADOW_MAP = 1u << 8u;    // casts no shadow map shadow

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
    float cutSphere[4]{}; // Object space, enclosing every group of the triangles' branch.
    uint32_t firstCutGroup = 0u; // its rows of CLod::CutGroups
    uint32_t cutGroupCount = 0u; // and CLOD_CUT_GROUPS_PARTIAL; 0: each instance is walked
    uint32_t lodLevelCount = 0u;
    uint32_t maxDepth = 0u;
    uint32_t meshIdentityLo = 0u;
    uint32_t meshIdentityHi = 0u;
    uint32_t materialSlotCount = 0u; // >1: descriptors store a material slot (word 15)
    uint32_t rootPageSlot = 0u; // the part's row of CLod::RootPages + 1; 0: it has no pages
    uint32_t vertexFlags = 0u; // the host's vertex layout flags (VERTEX_*), as the mesh's pages and skinning take them
    uint32_t meshFlags = 0u; // CLOD_MESH_FLAG_*
    uint32_t vertexByteSize = 0u; // the host's vertex stride
    uint32_t numVertices = 0u; // the host mesh's vertex count
};
static_assert(sizeof(CLodMeshMetadata) == 64, "CLodMeshMetadata must match the HLSL structured-buffer layout");

// A row of CLod::CutGroups: a group of a part's triangle branch, which are sorted by error. They decide together which clusters rays draw.
struct CLodCutGroup
{
    float sphere[4]{}; // Object space: the LOD bounds
    float error = 0.0f;
};
static_assert(sizeof(CLodCutGroup) == 20, "CLodCutGroup must match the HLSL structured-buffer layout");
// CLodMeshMetadata::cutGroupCount: groups are left out, all with errors up to that of the first row.
inline constexpr uint32_t CLOD_CUT_GROUPS_PARTIAL = 1u << 31u;

// A hierarchy root: its portals open other meshes (parts) with transforms, which ray tracing places per row.
inline constexpr uint32_t CLOD_MESH_FLAG_PART_PORTAL_ROOT = 1u << 0;
// Its nodes and clusters have bone lists: traversal deforms their bounds.
inline constexpr uint32_t CLOD_MESH_FLAG_NODE_SKINNING = 1u << 1;

struct CLodStreamingRequest
{
    uint32_t page = 0; // CLodPackEntryName
    uint32_t drawRecordIndex = 0;
    uint32_t reserved = 0; // zero; keeps the 16-byte request layout
    uint32_t viewId = 0; // low 16 bits: viewId, high 16 bits: quantized priority
};

struct CLodStreamingRuntimeState
{
    uint32_t useRestart = 0; // CLOD_USE_REPORT_RESTART (clodUsedPagesRootConstants.h)
    uint32_t pad[3]{};
};

struct CLodReplayBufferState {
    uint32_t nodeWriteCount = 0;
    uint32_t meshletWriteCount = 0;
    uint32_t nodeDropped = 0; // nodes, leaves and cluster runs: of the replay, of the walk's lists, and those no level was left for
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
    unsigned int pageAddress;             // PagePool::GetPageAddress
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
inline constexpr uint32_t PackedVisibleClusterPageAddressBits = 20u; // PagePool::kPageAddressBits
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
    cluster.pageAddress = word1 & ((1u << PackedVisibleClusterPageAddressBits) - 1u);
    cluster.localMeshletIndex = word2 & ((1u << PackedVisibleClusterLocalMeshletBits) - 1u);
    cluster.virtualShadowPayload = word3;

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
