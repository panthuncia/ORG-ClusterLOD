#include "VirtualGeometry/Culling/RenderPasses/LateClusterCullPass.h"
#include "Render/PassBuilders.h"

#include <stdexcept>
#include <utility>

#include <ORGClusterLOD/RootConstants/clodLateClusterCullRootConstants.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/UploadTypes.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"

namespace org::clod {

LateClusterCullPass::LateClusterCullPass(LateClusterCullInputs inputs)
    : m_inputs(std::move(inputs))
{
    if (!m_inputs.route || !m_inputs.lateCapacity || !m_inputs.visibleCapacity)
        throw std::invalid_argument("LateClusterCullPass: no route, or a list without room");
    m_arguments = CreateAliasedUnmaterializedStructuredBuffer(1u, 3u * sizeof(uint32_t), true, false, false, false);
    m_arguments->SetName("CLod Late Cluster Cull Dispatch Args");
    org::memory::SetResourceUsageHint(*m_arguments, "Cluster LOD visibility");
}

LateClusterCullBindings LateClusterCullPass::Declare(org::PassBuilder& builder)
{
    // A new graph's first declaration: from the views its build started with, as the first Update will see them.
    if (const auto seed = org::clod::ReadCLodBuildSeed()) (void)m_viewDepthLayout.Update(seed->views, false);
    auto& service = org::clod::CLodPipelineService();
    LateClusterCullBindings bindings{};
    bindings.argumentsPipeline = service.DeclarePipeline(org::modules::ComputePipeline(
        L"CLodShaders/lateClusterCull.hlsl", L"BuildLateClusterDispatchArgsCS", "CLod.LateClusters.BuildDispatchArgs"));
    bindings.cullPipeline = service.DeclarePipeline(org::modules::ComputePipeline(
        L"CLodShaders/lateClusterCull.hlsl", L"LateClusterCullCS", "CLod.LateClusters.Cull"));
    bindings.dispatchSignature = service.DeclareCommandSignature(org::modules::RawDispatchCommandSignature());
    m_pipelines.Clear();
    m_pipelines.Add(bindings.argumentsPipeline);
    m_pipelines.Add(bindings.cullPipeline);

    bindings.list = builder.ShaderResource(org::clod::res::LateClusters).View();
    bindings.listSideBand = builder.ShaderResource(org::clod::res::LateClusterSideBand).View();
    bindings.listCounter = builder.ShaderResource(org::clod::res::LateClustersCounter).View();
    bindings.visible = builder.UnorderedAccess(m_inputs.visibleClusters).View();
    bindings.visibleSideBand = builder.UnorderedAccess(m_inputs.visibleClusterTransformIndices).View();
    bindings.visibleCounter = builder.UnorderedAccess(m_inputs.visibleClustersCounter).View();
    bindings.arguments = builder.UnorderedAccess(m_arguments).View();
    builder.InternalTransition(m_arguments, org::ResourceState{rhi::ResourceAccessType::IndirectArgument,
        rhi::ResourceLayout::GenericRead, rhi::ResourceSyncState::ExecuteIndirect});
    builder.ShaderResource(org::clod::res::MeshTemplates, org::clod::res::MeshMetadata, org::clod::in::view::Cameras);
    if (m_inputs.pagePoolSlabs) builder.ShaderResource(org::modules::ResourceGroupResolver(m_inputs.pagePoolSlabs));
    org::clod::DeclareCLodSceneImports(builder);
    org::clod::DeclareCLodDeformationImports(builder);
    org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialRaster });
    m_viewDepthLayout.Declare(builder);
    bindings.viewDepthLayout = m_viewDepthLayout.Layout();
    builder.ConstantBuffer(org::clod::res::Frame);

    bindings.route = m_inputs.route;
    bindings.lateCapacity = m_inputs.lateCapacity;
    bindings.visibleCapacity = m_inputs.visibleCapacity;
    bindings.occlusionCulling = m_inputs.occlusionCulling;
    return bindings;
}

LateClusterCullFrame LateClusterCullPass::Prepare(
    const LateClusterCullBindings& bindings, const org::PassPrepareContext& preparation) const
{
    if (!org::clod::ReadCLodFrame(preparation.preparationData) || !preparation.bindings) return {};
    return {true, m_viewDepthLayout.Publish(preparation, m_viewDepthTable, bindings.viewDepthLayout)};
}

void LateClusterCullPass::TakeFrameValues(const org::UpdateExecutionContext& execution)
{
    const auto frame = org::clod::ReadCLodFrame(execution.hostData);
    m_hasFrame = static_cast<bool>(frame);
    // A staged recording's frame has no Update (ComputeCullingPass::TakeFrameValues).
    if (frame && frame->stagedRun != org::clod::kCLodNotStaged)
        m_declaredResourcesChanged = m_viewDepthLayout.Update(frame->views, false);
}

void LateClusterCullPass::Revision(std::vector<uint64_t>& out) const
{
    out.push_back(m_hasFrame ? 1u : 0u);
    m_pipelines.Append(out);
    m_viewDepthLayout.AppendRevision(out);
}

void LateClusterCullPass::Update(const org::UpdateExecutionContext& execution)
{
    const auto frame = org::clod::ReadCLodFrame(execution.hostData);
    if (!frame) return;
    // This frame's depth: the pass follows the last depth pyramid.
    m_declaredResourcesChanged = m_viewDepthLayout.Update(frame->views, false);
    const uint32_t zero = 0u;
    UploadBufferData(&zero, sizeof(zero), org::runtime::UploadTarget::FromShared(m_inputs.visibleClustersCounter), 0);
}

void LateClusterCullPass::Record(
    const LateClusterCullBindings& bindings, const LateClusterCullFrame& frame, org::PassRecordContext& context)
{
    if (!frame.active) return;
    org::modules::record::MiscConstants constants{};
    constants[CLOD_LATE_CULL_LIST_DESCRIPTOR_INDEX] = context.Index(bindings.list);
    constants[CLOD_LATE_CULL_LIST_SIDE_BAND_DESCRIPTOR_INDEX] = context.Index(bindings.listSideBand);
    constants[CLOD_LATE_CULL_LIST_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.listCounter);
    constants[CLOD_LATE_CULL_LIST_CAPACITY] = bindings.lateCapacity;
    constants[CLOD_LATE_CULL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = context.Index(bindings.visible);
    constants[CLOD_LATE_CULL_VISIBLE_SIDE_BAND_DESCRIPTOR_INDEX] = context.Index(bindings.visibleSideBand);
    constants[CLOD_LATE_CULL_VISIBLE_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.visibleCounter);
    constants[CLOD_LATE_CULL_VISIBLE_CAPACITY] = bindings.visibleCapacity;
    constants[CLOD_LATE_CULL_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX] = frame.viewDepthTable;
    constants[CLOD_LATE_CULL_ROUTE] = bindings.route;
    constants[CLOD_LATE_CULL_TEST_OCCLUSION] = bindings.occlusionCulling ? 1u : 0u;
    constants[CLOD_LATE_CULL_DISPATCH_ARGS_DESCRIPTOR_INDEX] = context.Index(bindings.arguments);
    org::modules::record::DispatchCompute(context, bindings.argumentsPipeline, constants, 1u);
    context.BufferBarriers({bindings.arguments.Resource()}, rhi::ResourceAccessType::UnorderedAccess,
        rhi::ResourceAccessType::IndirectArgument, rhi::ResourceSyncState::ComputeShading, rhi::ResourceSyncState::ExecuteIndirect);
    org::modules::record::DispatchComputeIndirect(
        context, bindings.cullPipeline, constants, bindings.dispatchSignature, bindings.arguments.Resource());
}

} // namespace org::clod
