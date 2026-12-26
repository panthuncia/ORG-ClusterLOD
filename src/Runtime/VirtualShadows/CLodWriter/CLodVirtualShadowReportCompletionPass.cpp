#include "VirtualShadows/CLodWriter/CLodVirtualShadowReportCompletionPass.h"
#include "Render/PassBuilders.h"

#include <algorithm>

#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include "Resources/Buffers/Buffer.h"

#include <ORGClusterLOD/RootConstants/clodVirtualShadowReportCompletionRootConstants.h>

namespace org::clod {

CLodVirtualShadowReportCompletionPass::CLodVirtualShadowReportCompletionPass(
    std::shared_ptr<org::Buffer> replayStateBuffer,
    std::array<std::shared_ptr<org::Buffer>, 3> reyesOverflowBuffers,
    std::shared_ptr<org::Buffer> reyesRasterWorkCounterBuffer,
    uint32_t reyesRasterWorkCapacity,
    std::shared_ptr<org::Buffer> writersIncompleteBuffer)
    : m_replayStateBuffer(std::move(replayStateBuffer))
    , m_reyesOverflowBuffers(std::move(reyesOverflowBuffers))
    , m_reyesRasterWorkCounterBuffer(std::move(reyesRasterWorkCounterBuffer))
    , m_reyesRasterWorkCapacity(reyesRasterWorkCapacity)
    , m_writersIncompleteBuffer(std::move(writersIncompleteBuffer))
{
}

CLodVirtualShadowReportCompletionBindings CLodVirtualShadowReportCompletionPass::Declare(org::PassBuilder& builder)
{
    builder.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    CLodVirtualShadowReportCompletionBindings bindings{
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodVsmWriter.hlsl",
            L"CLodVirtualShadowReportWriterCompletionCSMain", "CLod.VirtualShadow.ReportWriterCompletion.PSO")),
        builder.ShaderResource(m_replayStateBuffer),
        builder.UnorderedAccess(m_writersIncompleteBuffer)};
    bindings.hasReyesOverflows = std::ranges::all_of(m_reyesOverflowBuffers, [](const auto& buffer) { return buffer != nullptr; });
    if (bindings.hasReyesOverflows) {
        for (size_t i = 0; i < m_reyesOverflowBuffers.size(); ++i) {
            bindings.reyesOverflows[i] = builder.ShaderResource(m_reyesOverflowBuffers[i]);
        }
    }
    if (m_reyesRasterWorkCounterBuffer) {
        bindings.reyesRasterWorkCounter = builder.ShaderResource(m_reyesRasterWorkCounterBuffer);
        bindings.hasReyesRasterWorkCounter = true;
    }
    bindings.reyesRasterWorkCapacity = m_reyesRasterWorkCapacity;
    return bindings;
}

void CLodVirtualShadowReportCompletionPass::Record(const CLodVirtualShadowReportCompletionBindings& bindings, org::PassRecordContext& recording)
{
    org::modules::record::MiscConstants constants{};
    constants[CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REPLAY_STATE_DESCRIPTOR_INDEX] = recording.Index(bindings.replayState);
    constants[CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_WRITERS_INCOMPLETE_DESCRIPTOR_INDEX] = recording.Index(bindings.writersIncomplete);
    const uint32_t reyesOverflowSlots[3] = {
        CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_SPLIT_OVERFLOW_A_DESCRIPTOR_INDEX,
        CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_SPLIT_OVERFLOW_B_DESCRIPTOR_INDEX,
        CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_DICE_OVERFLOW_DESCRIPTOR_INDEX};
    for (size_t i = 0; i < 3; ++i) {
        constants[reyesOverflowSlots[i]] = bindings.hasReyesOverflows ? recording.Index(bindings.reyesOverflows[i]) : 0xFFFFFFFFu;
    }
    constants[CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_RASTER_WORK_COUNTER_DESCRIPTOR_INDEX] =
        bindings.hasReyesRasterWorkCounter ? recording.Index(bindings.reyesRasterWorkCounter) : 0xFFFFFFFFu;
    constants[CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_RASTER_WORK_CAPACITY] = bindings.reyesRasterWorkCapacity;
    org::modules::record::DispatchCompute(recording, bindings.pipeline, constants, 1u);
}

} // namespace org::clod
