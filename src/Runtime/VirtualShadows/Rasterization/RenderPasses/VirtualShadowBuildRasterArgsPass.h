#pragma once

#include <memory>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <ORGClusterLOD/RootConstants/clodVirtualShadowBuildArgsRootConstants.h>

namespace org { class Buffer; }

namespace org::clod {

struct VirtualShadowBuildRasterArgsBindings {
    org::modules::ModulePipeline pipeline;
    org::DeclaredViewToken histogram, offsets, arguments;
};
struct VirtualShadowBuildRasterArgsFrame {
    uint32_t numBuckets = 0;
};

class VirtualShadowBuildRasterArgsPass : public org::TypedRenderGraphPass<VirtualShadowBuildRasterArgsPass,
    VirtualShadowBuildRasterArgsFrame, VirtualShadowBuildRasterArgsBindings> {
public:
    VirtualShadowBuildRasterArgsPass(
        std::shared_ptr<org::Buffer> histogramBuffer,
        std::shared_ptr<org::Buffer> offsetsBuffer,
        std::shared_ptr<org::Buffer> indirectArgsBuffer,
        bool runWhenComputeSWRasterEnabledOnly = false)
        : m_histogramBuffer(std::move(histogramBuffer))
        , m_offsetsBuffer(std::move(offsetsBuffer))
        , m_indirectArgsBuffer(std::move(indirectArgsBuffer))
        , m_runWhenComputeSWRasterEnabledOnly(runWhenComputeSWRasterEnabledOnly)
    {
    }

    VirtualShadowBuildRasterArgsBindings Declare(org::PassBuilder& declaration) {
        declaration.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
        declaration.ConstantBuffer(org::clod::res::Frame);
        return {org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/virtualShadowBlockExpansion.hlsl",
                    L"CLodVirtualShadowBuildRasterArgsCSMain", "CLod_VirtualShadowBuildRasterArgsPSO")),
            declaration.ShaderResource(m_histogramBuffer),
            declaration.ShaderResource(m_offsetsBuffer),
            declaration.UnorderedAccess(m_indirectArgsBuffer)};
    }

    void Update(const org::UpdateExecutionContext& executionContext) override
    {
        if (m_runWhenComputeSWRasterEnabledOnly &&
            !CLodSoftwareRasterUsesCompute(org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName))) {
            return;
        }

        const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
        const uint32_t numBuckets = frame->rasterBucketCount;
        if (m_indirectArgsBuffer->GetSize() < static_cast<size_t>(numBuckets) * sizeof(RasterizeClustersCommand)) {
            m_indirectArgsBuffer->ResizeStructured(numBuckets);
        }
    }

    VirtualShadowBuildRasterArgsFrame Prepare(const VirtualShadowBuildRasterArgsBindings&,
        const org::PassPrepareContext& preparation) const {

        if (m_runWhenComputeSWRasterEnabledOnly &&
            !CLodSoftwareRasterUsesCompute(org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName))) {
            return {};
        }

        return {org::clod::ReadCLodFrame(preparation.preparationData)->rasterBucketCount};
    }

    // Zero buckets (or a skipped frame) dispatches nothing.
    static void Record(const VirtualShadowBuildRasterArgsBindings& bindings,
        const VirtualShadowBuildRasterArgsFrame& frame, org::PassRecordContext& recording) {
        org::modules::record::MiscConstants constants{};
        constants[CLOD_VSM_BUILD_ARGS_HISTOGRAM_DESCRIPTOR_INDEX] = recording.Index(bindings.histogram);
        constants[CLOD_VSM_BUILD_ARGS_OFFSETS_DESCRIPTOR_INDEX] = recording.Index(bindings.offsets);
        constants[CLOD_VSM_BUILD_ARGS_INDIRECT_ARGS_DESCRIPTOR_INDEX] = recording.Index(bindings.arguments);
        constants[CLOD_VSM_BUILD_ARGS_NUM_BUCKETS] = frame.numBuckets;
        org::modules::record::DispatchCompute(recording, bindings.pipeline, constants, (frame.numBuckets + 63u) / 64u);
    }

private:
    std::shared_ptr<org::Buffer> m_histogramBuffer;
    std::shared_ptr<org::Buffer> m_offsetsBuffer;
    std::shared_ptr<org::Buffer> m_indirectArgsBuffer;
    bool m_runWhenComputeSWRasterEnabledOnly = false;
};

} // namespace org::clod
