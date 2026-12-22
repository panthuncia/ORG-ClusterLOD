#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include <rhi.h>

#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodRasterBucketTraits.h>
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGClusterLOD/RootConstants/clodClearUintBufferRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodVirtualShadowBlockExpandRootConstants.h>

namespace org { class Buffer; }
namespace org { class ResourceGroup; }

namespace org::clod {

enum class VirtualShadowBlockExpandMode : uint8_t
{
    Histogram,
    Emit,
};

struct VirtualShadowBlockFrameData {
    std::vector<uint8_t> bucketSkinned; // one entry per raster bucket; empty records nothing
};

struct VirtualShadowBlockBindings {
    org::modules::ModulePipeline rigidPipeline, skinnedPipeline, clearPipeline;
    org::modules::ModuleCommandSignature commandSignature;
    VirtualShadowBlockExpandMode mode = VirtualShadowBlockExpandMode::Histogram;
    uint32_t expandedRecordCapacity = 0;
    org::DeclaredViewToken sourceVisible, sourceTransforms, sourceHistogram;
    org::ResourceBindingToken sourceArgs;
    org::DeclaredViewToken expandedHistogram, expandedOffsets, expandedCursor, expandedVisible, expandedTransforms;
    org::DeclaredViewToken rigidMetadata, skinnedMetadata, coverage, stats;
};

class VirtualShadowBlockExpandPass : public org::TypedRenderGraphPass<VirtualShadowBlockExpandPass,
    VirtualShadowBlockFrameData, VirtualShadowBlockBindings> {
public:
    VirtualShadowBlockExpandPass(
        VirtualShadowBlockExpandMode mode,
        std::shared_ptr<org::Buffer> sourceVisibleClustersBuffer,
        std::shared_ptr<org::Buffer> sourceVisibleClusterTransformIndicesBuffer,
        std::shared_ptr<org::Buffer> sourceHistogramBuffer,
        std::shared_ptr<org::Buffer> sourceIndirectArgsBuffer,
        std::shared_ptr<org::Buffer> expandedHistogramBuffer,
        std::shared_ptr<org::Buffer> expandedOffsetsBuffer,
        std::shared_ptr<org::Buffer> expandedWriteCursorBuffer,
        std::shared_ptr<org::Buffer> expandedVisibleClustersBuffer,
        std::shared_ptr<org::Buffer> expandedVisibleClusterTransformIndicesBuffer,
        std::shared_ptr<org::Buffer> virtualShadowActiveBlockMetadataBuffer,
        std::shared_ptr<org::Buffer> virtualShadowDynamicActiveBlockMetadataBuffer,
        std::shared_ptr<org::Buffer> virtualShadowBlockClusterCoverageBuffer,
        std::shared_ptr<org::Buffer> virtualShadowStatsBuffer,
        uint32_t expandedRecordCapacity,
        std::shared_ptr<org::ResourceGroup> slabResourceGroup = nullptr,
        bool runWhenComputeSWRasterEnabledOnly = false)
        : m_mode(mode)
        , m_sourceVisibleClustersBuffer(std::move(sourceVisibleClustersBuffer))
        , m_sourceVisibleClusterTransformIndicesBuffer(std::move(sourceVisibleClusterTransformIndicesBuffer))
        , m_sourceHistogramBuffer(std::move(sourceHistogramBuffer))
        , m_sourceIndirectArgsBuffer(std::move(sourceIndirectArgsBuffer))
        , m_expandedHistogramBuffer(std::move(expandedHistogramBuffer))
        , m_expandedOffsetsBuffer(std::move(expandedOffsetsBuffer))
        , m_expandedWriteCursorBuffer(std::move(expandedWriteCursorBuffer))
        , m_expandedVisibleClustersBuffer(std::move(expandedVisibleClustersBuffer))
        , m_expandedVisibleClusterTransformIndicesBuffer(std::move(expandedVisibleClusterTransformIndicesBuffer))
        , m_virtualShadowActiveBlockMetadataBuffer(std::move(virtualShadowActiveBlockMetadataBuffer))
        , m_virtualShadowDynamicActiveBlockMetadataBuffer(std::move(virtualShadowDynamicActiveBlockMetadataBuffer))
        , m_virtualShadowBlockClusterCoverageBuffer(std::move(virtualShadowBlockClusterCoverageBuffer))
        , m_virtualShadowStatsBuffer(std::move(virtualShadowStatsBuffer))
        , m_expandedRecordCapacity(expandedRecordCapacity)
        , m_slabResourceGroup(std::move(slabResourceGroup))
        , m_runWhenComputeSWRasterEnabledOnly(runWhenComputeSWRasterEnabledOnly)
    {
    }

    VirtualShadowBlockBindings Declare(org::PassBuilder& declaration)
    {
        declaration.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
        auto* builder = &declaration;
        builder->ShaderResource(
            org::clod::res::MeshTemplates,
            org::clod::res::MeshMetadata,
            org::clod::res::AssemblyTransforms,
            org::clod::res::AssemblyBoneRemaps,
            org::clod::res::AssemblyBoneRemapIndices,
            org::clod::in::view::Cameras,
            org::vsm::res::ClipmapInfo,
            org::vsm::res::ViewSlices);
        org::clod::DeclareCLodSceneImports(*builder);
        org::clod::DeclareCLodDeformationImports(*builder);
        builder->ConstantBuffer(org::clod::res::Frame);

        if (m_slabResourceGroup) {
            builder->ShaderResource(org::modules::ResourceGroupResolver(m_slabResourceGroup));
        }
        const wchar_t* entryPoint = m_mode == VirtualShadowBlockExpandMode::Histogram
            ? L"CLodVirtualShadowBlockHistogramCSMain"
            : L"CLodVirtualShadowBlockEmitCSMain";
        const char* rigidName = m_mode == VirtualShadowBlockExpandMode::Histogram
            ? "CLod_VirtualShadowBlockHistogramPSO"
            : "CLod_VirtualShadowBlockEmitPSO";
        const char* skinnedName = m_mode == VirtualShadowBlockExpandMode::Histogram
            ? "CLod_VirtualShadowBlockHistogramSkinnedPSO"
            : "CLod_VirtualShadowBlockEmitSkinnedPSO";
        VirtualShadowBlockBindings bindings{
            org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/virtualShadowBlockExpansion.hlsl",
                entryPoint, rigidName)),
            org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/virtualShadowBlockExpansion.hlsl",
                entryPoint, skinnedName, {{L"PSO_SKINNED", L"1"}})),
            org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
                L"ClearUintStructuredBufferCSMain", "CLod_VirtualShadowBlockExpandClearUintPSO")),
            org::clod::CLodPipelineService().DeclareCommandSignature(org::modules::ConstantsDispatchCommandSignature(
                3, sizeof(RasterizeClustersCommand), "CLod.VirtualShadowBlockExpand.Signature")),
            m_mode, m_expandedRecordCapacity,
            builder->ShaderResource(m_sourceVisibleClustersBuffer),
            builder->ShaderResource(m_sourceVisibleClusterTransformIndicesBuffer),
            builder->ShaderResource(m_sourceHistogramBuffer),
            builder->IndirectArguments(m_sourceIndirectArgsBuffer),
            builder->UnorderedAccess(m_expandedHistogramBuffer),
            {}, {}, {}, {},
            builder->ShaderResource(m_virtualShadowActiveBlockMetadataBuffer),
            builder->ShaderResource(m_virtualShadowDynamicActiveBlockMetadataBuffer),
            m_mode == VirtualShadowBlockExpandMode::Histogram
                ? builder->UnorderedAccess(m_virtualShadowBlockClusterCoverageBuffer).View()
                : builder->ShaderResource(m_virtualShadowBlockClusterCoverageBuffer).View(),
            builder->UnorderedAccess(m_virtualShadowStatsBuffer)};
        if (m_mode == VirtualShadowBlockExpandMode::Emit) {
            bindings.expandedOffsets = builder->ShaderResource(m_expandedOffsetsBuffer);
            bindings.expandedCursor = builder->UnorderedAccess(m_expandedWriteCursorBuffer);
            bindings.expandedVisible = builder->UnorderedAccess(m_expandedVisibleClustersBuffer);
            bindings.expandedTransforms = builder->UnorderedAccess(m_expandedVisibleClusterTransformIndicesBuffer);
        }
        return bindings;
    }

    void Update(const org::UpdateExecutionContext& executionContext) override
    {
        if (m_runWhenComputeSWRasterEnabledOnly &&
            !CLodSoftwareRasterUsesCompute(org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName))) {
            return;
        }

        const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
        const uint32_t numBuckets = frame->rasterBucketCount;

        if (m_mode == VirtualShadowBlockExpandMode::Histogram) {
            if (m_expandedHistogramBuffer->GetSize() < static_cast<size_t>(numBuckets) * sizeof(uint32_t)) {
                m_expandedHistogramBuffer->ResizeStructured(numBuckets);
            }
        }

        if (m_mode == VirtualShadowBlockExpandMode::Emit) {
            if (m_expandedWriteCursorBuffer->GetSize() < static_cast<size_t>(numBuckets) * sizeof(uint32_t)) {
                m_expandedWriteCursorBuffer->ResizeStructured(numBuckets);
            }
        }
    }

    VirtualShadowBlockFrameData Prepare(const VirtualShadowBlockBindings&,
        const org::PassPrepareContext& preparation) const {
        VirtualShadowBlockFrameData data{};
        if (m_runWhenComputeSWRasterEnabledOnly &&
            !CLodSoftwareRasterUsesCompute(org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName))) return data;
        const auto frame = org::clod::ReadCLodFrame(preparation.preparationData);
        const auto numBuckets = frame->rasterBucketCount;
        data.bucketSkinned.reserve(numBuckets);
        for (uint32_t bucketIndex = 0; bucketIndex < numBuckets; ++bucketIndex) {
            // The host's flag list may be shorter than its bucket count; indexing past it throws, as the list's at() did.
            if (bucketIndex >= frame->rasterBucketFlags.size())
                throw std::out_of_range("VirtualShadowBlockExpandPass: raster bucket without flags");
            const uint32_t flags = frame->rasterBucketFlags[bucketIndex];
            data.bucketSkinned.push_back(CLodRasterBucketHasTrait(flags, CLodRasterBucketTraitSkinned) ? 1u : 0u);
        }
        return data;
    }

    // Clears the per-bucket counters (histogram or write cursor), then one indirect dispatch per raster bucket.
    static void Record(const VirtualShadowBlockBindings& bindings, const VirtualShadowBlockFrameData& data,
        org::PassRecordContext& recording) {
        const auto numBuckets = static_cast<uint32_t>(data.bucketSkinned.size());
        if (numBuckets == 0u) return;
        const bool histogram = bindings.mode == VirtualShadowBlockExpandMode::Histogram;
        const auto clearToken = histogram ? bindings.expandedHistogram : bindings.expandedCursor;
        org::modules::record::MiscConstants clear{};
        clear[CLOD_CLEAR_UINT_BUFFER_DESCRIPTOR_INDEX] = recording.Index(clearToken);
        clear[CLOD_CLEAR_UINT_BUFFER_VALUE] = 0u;
        clear[CLOD_CLEAR_UINT_BUFFER_COUNT] = numBuckets;
        org::modules::record::DispatchCompute(recording, bindings.clearPipeline, clear, (numBuckets + 63u) / 64u);
        recording.BufferBarriers({clearToken.Resource()},
            rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::UnorderedAccess);

        org::modules::record::MiscConstants misc{};
        misc[CLOD_VSM_BLOCK_EXPAND_SOURCE_HISTOGRAM_DESCRIPTOR_INDEX] = recording.Index(bindings.sourceHistogram);
        misc[CLOD_VSM_BLOCK_EXPAND_SOURCE_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = recording.Index(bindings.sourceVisible);
        misc[CLOD_VSM_BLOCK_EXPAND_SOURCE_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = recording.Index(bindings.sourceTransforms);
        misc[CLOD_VSM_BLOCK_EXPAND_EXPANDED_HISTOGRAM_DESCRIPTOR_INDEX] = recording.Index(bindings.expandedHistogram);
        misc[CLOD_VSM_BLOCK_EXPAND_CLUSTER_COVERAGE_DESCRIPTOR_INDEX] = recording.Index(bindings.coverage);
        misc[CLOD_VSM_BLOCK_EXPAND_RECORD_CAPACITY] = bindings.expandedRecordCapacity;
        misc[CLOD_VSM_BLOCK_EXPAND_STATS_DESCRIPTOR_INDEX] = recording.Index(bindings.stats);
        if (!histogram) {
            misc[CLOD_VSM_BLOCK_EXPAND_EXPANDED_OFFSETS_DESCRIPTOR_INDEX] = recording.Index(bindings.expandedOffsets);
            misc[CLOD_VSM_BLOCK_EXPAND_EXPANDED_WRITE_CURSOR_DESCRIPTOR_INDEX] = recording.Index(bindings.expandedCursor);
            misc[CLOD_VSM_BLOCK_EXPAND_EXPANDED_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = recording.Index(bindings.expandedVisible);
            misc[CLOD_VSM_BLOCK_EXPAND_EXPANDED_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = recording.Index(bindings.expandedTransforms);
        }
        const uint32_t rigidMetadata = recording.Index(bindings.rigidMetadata);
        const uint32_t skinnedMetadata = recording.Index(bindings.skinnedMetadata);
        for (uint32_t bucketIndex = 0; bucketIndex < numBuckets; ++bucketIndex) {
            const bool skinned = data.bucketSkinned[bucketIndex] != 0;
            misc[CLOD_VSM_BLOCK_EXPAND_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX] = skinned ? skinnedMetadata : rigidMetadata;
            org::modules::record::DispatchComputeIndirect(recording, skinned ? bindings.skinnedPipeline : bindings.rigidPipeline, misc,
                bindings.commandSignature, bindings.sourceArgs,
                static_cast<uint64_t>(bucketIndex) * sizeof(RasterizeClustersCommand));
        }
    }

private:
    VirtualShadowBlockExpandMode m_mode = VirtualShadowBlockExpandMode::Histogram;
    std::shared_ptr<org::Buffer> m_sourceVisibleClustersBuffer;
    std::shared_ptr<org::Buffer> m_sourceVisibleClusterTransformIndicesBuffer;
    std::shared_ptr<org::Buffer> m_sourceHistogramBuffer;
    std::shared_ptr<org::Buffer> m_sourceIndirectArgsBuffer;
    std::shared_ptr<org::Buffer> m_expandedHistogramBuffer;
    std::shared_ptr<org::Buffer> m_expandedOffsetsBuffer;
    std::shared_ptr<org::Buffer> m_expandedWriteCursorBuffer;
    std::shared_ptr<org::Buffer> m_expandedVisibleClustersBuffer;
    std::shared_ptr<org::Buffer> m_expandedVisibleClusterTransformIndicesBuffer;
    std::shared_ptr<org::Buffer> m_virtualShadowActiveBlockMetadataBuffer;
    std::shared_ptr<org::Buffer> m_virtualShadowDynamicActiveBlockMetadataBuffer;
    std::shared_ptr<org::Buffer> m_virtualShadowBlockClusterCoverageBuffer;
    std::shared_ptr<org::Buffer> m_virtualShadowStatsBuffer;
    uint32_t m_expandedRecordCapacity = 0u;
    std::shared_ptr<org::ResourceGroup> m_slabResourceGroup;
    bool m_runWhenComputeSWRasterEnabledOnly = false;
};

} // namespace org::clod
