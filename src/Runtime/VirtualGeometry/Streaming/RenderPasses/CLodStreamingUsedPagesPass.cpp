#include "VirtualGeometry/Streaming/RenderPasses/CLodStreamingUsedPagesPass.h"

#include <utility>

#include <ORGClusterLOD/RootConstants/clodUsedPagesRootConstants.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGModuleServices/Modules/PassRevision.h>
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include "Render/PassBuilders.h"
#include "Resources/Buffers/Buffer.h"

namespace org::clod {

namespace {
constexpr uint32_t kThreads = 64u; // CLOD_USED_PAGES_THREADS
static_assert(CLOD_USE_MAP_WORDS == (1u << PagePool::kPageAddressBits) / 32u);
static_assert(CLOD_USE_MAP_WORDS % kThreads == 0u && CLodTouchedGroupBitsWordCount % kThreads == 0u);
}

CLodStreamingUsedPagesPass::CLodStreamingUsedPagesPass(std::shared_ptr<org::Buffer> state, std::shared_ptr<org::Buffer> report,
    std::shared_ptr<org::Buffer> groups,
    std::shared_ptr<org::ResourceGroup> slabs)
    : m_state(std::move(state)), m_report(std::move(report)), m_groups(std::move(groups)), m_slabs(std::move(slabs)) {}

CLodStreamingUsedPagesBindings CLodStreamingUsedPagesPass::Declare(org::PassBuilder& builder) {
    builder.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    CLodStreamingUsedPagesBindings bindings;
    const auto pipeline = [](const wchar_t* entry, const char* name) {
        return org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUsedPages.hlsl", entry, name));
    };
    bindings.pipelines = { pipeline(L"BeginCSMain", "CLod.UsedPages.Begin.PSO"), pipeline(L"CollectCSMain", "CLod.UsedPages.Collect.PSO"),
        pipeline(L"ReportCSMain", "CLod.UsedPages.Report.PSO") };
    bindings.state = builder.UnorderedAccess(m_state);
    bindings.report = builder.UnorderedAccess(m_report);
    bindings.groups = builder.ShaderResource(m_groups);
    builder.ShaderResource(org::clod::res::Groups, org::clod::res::MeshMetadata, org::clod::res::RootPages, org::clod::res::StreamingRuntimeState);
    if (m_slabs) builder.ShaderResource(static_cast<const org::IResourceResolver&>(org::modules::ResourceGroupResolver(m_slabs)));
    builder.ConstantBuffer(org::clod::res::Frame);
    m_pipelines = bindings.pipelines;
    return bindings;
}

void CLodStreamingUsedPagesPass::Revision(std::vector<uint64_t>& out) const {
    for (const auto& pipeline : m_pipelines) org::modules::AppendPipelineRevision(out, pipeline);
}

void CLodStreamingUsedPagesPass::Record(const CLodStreamingUsedPagesBindings& bindings, org::PassRecordContext& context) {
    org::modules::record::MiscConstants constants{};
    constants[CLOD_USED_PAGES_STATE_DESCRIPTOR_INDEX] = context.Index(bindings.state);
    constants[CLOD_USED_PAGES_REPORT_DESCRIPTOR_INDEX] = context.Index(bindings.report);
    constants[CLOD_USED_PAGES_GROUPS_DESCRIPTOR_INDEX] = context.Index(bindings.groups);
    constexpr std::array<uint32_t, 3> dispatches{ CLOD_USE_MAP_WORDS / kThreads, CLodTouchedGroupBitsWordCount / kThreads, CLOD_USE_MAP_WORDS / kThreads };
    for (size_t i = 0; i < dispatches.size(); ++i) {
        if (i != 0u) {
            context.BufferBarriers({ bindings.state.Resource(), bindings.report.Resource() }, rhi::ResourceAccessType::UnorderedAccess,
                rhi::ResourceAccessType::UnorderedAccess);
        }
        context.BindComputePipeline(bindings.pipelines[i]);
        org::modules::record::PushMiscConstants(context, constants);
        context.Commands().Dispatch(dispatches[i], 1, 1);
    }
}

} // namespace org::clod
