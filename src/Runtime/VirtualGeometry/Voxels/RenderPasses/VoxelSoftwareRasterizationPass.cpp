#include "VirtualGeometry/Voxels/RenderPasses/VoxelSoftwareRasterizationPass.h"
#include "Render/PassBuilders.h"

#include <algorithm>

#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include "Render/Runtime/UploadTypes.h"
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include "Resources/Buffers/Buffer.h"
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodVoxelRasterMetrics.h>
#include <ORGClusterLOD/RootConstants/clodRasterizationRootConstants.h>

namespace org::clod {

void VoxelSoftwareRasterizationPass::Record(const VoxelRasterBindings& bindings, const VoxelRasterFrame& frame,
    org::PassRecordContext& context) {
    org::modules::record::MiscConstants misc{};
    misc[CLOD_RASTER_VOXEL_WORK_CAPACITY] = bindings.voxelWorkCapacity;
    misc[CLOD_RASTER_VOXEL_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = context.Index(bindings.visible);
    misc[CLOD_RASTER_VOXEL_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = context.Index(bindings.transforms);
    misc[CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX] = frame.telemetry ? context.Index(bindings.telemetry) : 0xFFFFFFFFu;
    misc[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX] = frame.viewRasterInfoTable;
    if (bindings.virtualShadow) {
        misc[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX] = context.Index(bindings.pageTable);
        misc[CLOD_RASTER_VIRTUAL_SHADOW_PHYSICAL_PAGES_DESCRIPTOR_INDEX] = context.Index(bindings.physicalPages);
        misc[CLOD_RASTER_VIRTUAL_SHADOW_DYNAMIC_PAGES_DESCRIPTOR_INDEX] = context.Index(bindings.dynamicPages);
        misc[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_RESOLUTION] = frame.pageTableResolution;
        misc[CLOD_RASTER_VIRTUAL_SHADOW_CLIPMAP_COUNT] = CLodVirtualShadowClipmapCount;
        misc[CLOD_RASTER_VIRTUAL_SHADOW_VIRTUAL_RESOLUTION] = frame.virtualResolution;
    }
    std::array constants{misc, misc};
    for (uint32_t i = 0; i < 2; ++i) {
        constants[i][CLOD_RASTER_VOXEL_WORK_RECORDS_DESCRIPTOR_INDEX] = context.Index(bindings.workRecords[i]);
        constants[i][CLOD_RASTER_VOXEL_WORK_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.workCounters[i]);
        constants[i][CLOD_RASTER_VOXEL_INDIRECT_ARGS_DESCRIPTOR_INDEX] = context.Index(bindings.indirectArgs[i]);
        constants[i][CLOD_RASTER_VOXEL_TILES_DESCRIPTOR_INDEX] = context.Index(bindings.tileLists[i]);
    }
    // The clusters first, rigid and skinned, then the tiles of the large cubes those left. Each step writes the arguments of the next.
    const auto step = [&](const org::modules::ModulePipeline& buildArgs, const std::array<org::modules::ModulePipeline, 2>& pipelines) {
        const auto rigid = bindings.indirectArgs[0].Resource(), skinned = bindings.indirectArgs[1].Resource();
        const auto rigidTiles = bindings.tileLists[0].Resource(), skinnedTiles = bindings.tileLists[1].Resource();
        for (const auto& kind : constants) org::modules::record::DispatchCompute(context, buildArgs, kind, 1u);
        context.BufferBarriers({rigid, skinned}, rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::IndirectArgument,
            rhi::ResourceSyncState::ComputeShading, rhi::ResourceSyncState::ExecuteIndirect);
        context.BufferBarriers({rigidTiles, skinnedTiles}, rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::UnorderedAccess);
        for (uint32_t i = 0; i < 2; ++i)
            org::modules::record::DispatchComputeIndirect(context, pipelines[i], constants[i], bindings.commandSignature, bindings.indirectArgs[i].Resource());
    };
    const bool counting = frame.telemetry || bindings.metrics;
    const auto argumentsToShader = [&] { context.BufferBarriers({bindings.indirectArgs[0].Resource(), bindings.indirectArgs[1].Resource()},
        rhi::ResourceAccessType::IndirectArgument, rhi::ResourceAccessType::UnorderedAccess,
        rhi::ResourceSyncState::ExecuteIndirect, rhi::ResourceSyncState::ComputeShading); };
    step(bindings.buildArgs, counting ? bindings.telemetryRaster : bindings.raster);
    argumentsToShader();
    context.BufferBarriers({bindings.tileLists[0].Resource(), bindings.tileLists[1].Resource()},
        rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::UnorderedAccess);
    step(bindings.buildTileArgs, counting ? bindings.telemetryTiles : bindings.tiles);
    if (!bindings.metrics) return;
    context.UavBarrier();
    argumentsToShader();
    step(bindings.buildArgs, bindings.examine);
    if (bindings.virtualShadow) return;
    argumentsToShader();
    org::modules::record::DispatchCompute(context, bindings.pictureArgs, constants[0], 1u);
    context.BufferBarriers({bindings.indirectArgs[0].Resource(), bindings.indirectArgs[1].Resource()}, rhi::ResourceAccessType::UnorderedAccess,
        rhi::ResourceAccessType::IndirectArgument, rhi::ResourceSyncState::ComputeShading, rhi::ResourceSyncState::ExecuteIndirect);
    org::modules::record::DispatchComputeIndirect(context, bindings.picture, constants[0], bindings.commandSignature, bindings.indirectArgs[0].Resource());
}

VoxelSoftwareRasterizationPass::VoxelSoftwareRasterizationPass(
    std::shared_ptr<org::Buffer> visibleClustersBuffer,
    std::shared_ptr<org::Buffer> visibleClusterTransformIndicesBuffer,
    std::shared_ptr<org::Buffer> rigidVoxelWorkRecordsBuffer,
    std::shared_ptr<org::Buffer> rigidVoxelWorkCounterBuffer,
    std::shared_ptr<org::Buffer> skinnedVoxelWorkRecordsBuffer,
    std::shared_ptr<org::Buffer> skinnedVoxelWorkCounterBuffer,
    std::shared_ptr<org::Buffer> rigidVoxelIndirectArgsBuffer,
    std::shared_ptr<org::Buffer> skinnedVoxelIndirectArgsBuffer,
    std::shared_ptr<org::Buffer> rigidVoxelTilesBuffer,
    std::shared_ptr<org::Buffer> skinnedVoxelTilesBuffer,
    std::shared_ptr<org::Buffer> telemetryBuffer,
    CLodRasterOutputKind outputKind,
    std::shared_ptr<org::PixelBuffer> virtualShadowPageTableTexture,
    std::shared_ptr<org::PixelBuffer> virtualShadowPhysicalPagesTexture,
    std::shared_ptr<org::PixelBuffer> virtualShadowDynamicPagesTexture,
    std::shared_ptr<org::ResourceGroup> slabResourceGroup,
    uint32_t voxelWorkCapacity,
    uint32_t phaseIndex)
    : m_visibleClustersBuffer(std::move(visibleClustersBuffer))
    , m_visibleClusterTransformIndicesBuffer(std::move(visibleClusterTransformIndicesBuffer))
    , m_voxelWorkRecordsBuffers{ std::move(rigidVoxelWorkRecordsBuffer), std::move(skinnedVoxelWorkRecordsBuffer) }
    , m_voxelWorkCounterBuffers{ std::move(rigidVoxelWorkCounterBuffer), std::move(skinnedVoxelWorkCounterBuffer) }
    , m_voxelIndirectArgsBuffers{ std::move(rigidVoxelIndirectArgsBuffer), std::move(skinnedVoxelIndirectArgsBuffer) }
    , m_voxelTilesBuffers{ std::move(rigidVoxelTilesBuffer), std::move(skinnedVoxelTilesBuffer) }
    , m_telemetryBuffer(std::move(telemetryBuffer))
    , m_virtualShadowPageTableTexture(std::move(virtualShadowPageTableTexture))
    , m_virtualShadowPhysicalPagesTexture(std::move(virtualShadowPhysicalPagesTexture))
    , m_virtualShadowDynamicPagesTexture(std::move(virtualShadowDynamicPagesTexture))
    , m_slabResourceGroup(std::move(slabResourceGroup))
    , m_outputKind(outputKind)
    , m_voxelWorkCapacity(voxelWorkCapacity)
    , m_phaseIndex(phaseIndex)
{
}

VoxelSoftwareRasterizationPass::~VoxelSoftwareRasterizationPass() = default;

VoxelRasterBindings VoxelSoftwareRasterizationPass::Declare(org::PassBuilder& declaration)
{
    // A new graph's first declaration: from the views its build started with, as the first Update will see them.
    if (const auto seed = org::clod::ReadCLodBuildSeed())
        (void)m_viewRasterInfoTable.Update(seed->views, seed->viewCameraBufferSize, m_outputKind);
    auto* builder = &declaration;
    builder->PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    const org::ResourceState indirectState{
        rhi::ResourceAccessType::IndirectArgument,
        rhi::ResourceLayout::GenericRead,
        rhi::ResourceSyncState::ExecuteIndirect
    };

    builder->ShaderResource(
        org::clod::res::MeshTemplates,
        org::clod::in::view::Cameras);
    org::clod::DeclareCLodSceneImports(*builder);
    org::clod::DeclareCLodDeformationImports(*builder);
    builder->UnorderedAccess(org::clod::in::outputs::DebugVisualization, org::clod::res::StreamingLoadCounter);
    builder->InternalTransition(m_voxelIndirectArgsBuffers[0], indirectState)
        .InternalTransition(m_voxelIndirectArgsBuffers[1], indirectState);
    builder->ConstantBuffer(org::clod::res::Frame);

    m_viewRasterInfoTable.Declare(*builder);
#if CLOD_WITH_VIRTUAL_SHADOWS
    if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
        builder->ShaderResource(org::vsm::res::ClipmapInfo, org::vsm::res::PhysicalPageInfo, org::vsm::res::ViewSlices);
    }
#endif

    if (m_slabResourceGroup) {
        builder->ShaderResource(org::modules::ResourceGroupResolver(m_slabResourceGroup));
    }
    const std::string pipelineSuffix =
        m_outputKind == CLodRasterOutputKind::VirtualShadow ? ".VirtualShadow" : "";
    const auto pipelineId = [&pipelineSuffix](std::string_view base) {
        return std::string(base) + pipelineSuffix;
    };
    std::vector<org::modules::PipelineShaderDefine> defines = {
        { L"CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW", m_outputKind == CLodRasterOutputKind::VirtualShadow ? L"1" : L"0" },
        { L"CLOD_VSM_TWO_LAYER_VOXEL_VERSION", m_outputKind == CLodRasterOutputKind::VirtualShadow ? L"2" : L"0" },
        { org::clod::CLodVoxelRasterWorkStrideDefine, std::to_wstring(org::clod::CLodVoxelRasterWorkStrideBytes) },
    };
    auto skinnedDefines = defines;
    skinnedDefines.push_back({ L"PSO_SKINNED", L"1" });
    auto telemetryDefines = defines;
    telemetryDefines.push_back({ L"CLOD_VOXEL_RASTER_TELEMETRY", L"1" });
    auto skinnedTelemetryDefines = skinnedDefines;
    skinnedTelemetryDefines.push_back({ L"CLOD_VOXEL_RASTER_TELEMETRY", L"1" });
    const bool metrics = CLodVoxelRasterMetricsWanted();
    const auto withMetrics = [&](std::vector<org::modules::PipelineShaderDefine> of, const wchar_t* kind) {
        of.push_back({ L"CLOD_VOXEL_RASTER_METRICS", kind });
        of.push_back({ L"CLOD_VOXEL_RASTER_METRICS_PHASE", m_phaseIndex == 2u ? L"1u" : L"0u" });
        return of;
    };
    if (metrics) {
        telemetryDefines = withMetrics(std::move(telemetryDefines), L"1");
        skinnedTelemetryDefines = withMetrics(std::move(skinnedTelemetryDefines), L"1");
    }
    const auto rasterPipeline = [&](std::string_view base, std::vector<org::modules::PipelineShaderDefine> rasterDefines) {
        return org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/voxelSoftwareRaster.hlsl",
            L"VoxelRasterCS", pipelineId(base), std::move(rasterDefines)));
    };
    const auto tilePipeline = [&](std::string_view base, std::vector<org::modules::PipelineShaderDefine> tileDefines) {
        tileDefines.push_back({ L"CLOD_VOXEL_RASTER_TILES", L"1" });
        return rasterPipeline(base, std::move(tileDefines));
    };

    VoxelRasterBindings bindings{
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/voxelSoftwareRaster.hlsl",
            L"VoxelRasterBuildDispatchArgsCS", pipelineId("CLod.VoxelRaster.BuildDispatchArgs"), defines)),
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/voxelSoftwareRaster.hlsl",
            L"VoxelRasterBuildTileArgsCS", pipelineId("CLod.VoxelRaster.BuildTileArgs"), defines)),
        {rasterPipeline("CLod.VoxelRaster.Rasterize.Rigid", defines),
            rasterPipeline("CLod.VoxelRaster.Rasterize.Skinned", skinnedDefines)},
        {rasterPipeline("CLod.VoxelRaster.Rasterize.Rigid.Telemetry", telemetryDefines),
            rasterPipeline("CLod.VoxelRaster.Rasterize.Skinned.Telemetry", skinnedTelemetryDefines)},
        {tilePipeline("CLod.VoxelRaster.Tiles.Rigid", defines),
            tilePipeline("CLod.VoxelRaster.Tiles.Skinned", skinnedDefines)},
        {tilePipeline("CLod.VoxelRaster.Tiles.Rigid.Telemetry", telemetryDefines),
            tilePipeline("CLod.VoxelRaster.Tiles.Skinned.Telemetry", skinnedTelemetryDefines)},
        org::clod::CLodPipelineService().DeclareCommandSignature(org::modules::RawDispatchCommandSignature()),
        builder->ShaderResource(m_visibleClustersBuffer).View(),
        builder->ShaderResource(m_visibleClusterTransformIndicesBuffer).View(),
        {}};
    bindings.metrics = metrics;
    if (metrics) {
        bindings.examine = {rasterPipeline("CLod.VoxelRaster.Examine.Rigid", withMetrics(defines, L"2")),
            rasterPipeline("CLod.VoxelRaster.Examine.Skinned", withMetrics(skinnedDefines, L"2"))};
        if (m_outputKind != CLodRasterOutputKind::VirtualShadow) {
            const auto picturePipeline = [&](const wchar_t* entry, std::string_view name) {
                return org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/voxelSoftwareRaster.hlsl", entry,
                    pipelineId(name), withMetrics(defines, L"2")));
            };
            bindings.pictureArgs = picturePipeline(L"VoxelRasterPictureArgsCS", "CLod.VoxelRaster.PictureArgs");
            bindings.picture = picturePipeline(L"VoxelRasterPictureCS", "CLod.VoxelRaster.Picture");
        }
    }
    bindings.viewRasterInfoLayout = m_viewRasterInfoTable.Declaration();
    bindings.voxelWorkCapacity = m_voxelWorkCapacity;
    bindings.hasTelemetry = static_cast<bool>(m_telemetryBuffer);
    if (bindings.hasTelemetry) bindings.telemetry = builder->UnorderedAccess(m_telemetryBuffer).View();
    for (uint32_t i = 0; i < 2; ++i) {
        bindings.workRecords[i] = builder->ShaderResource(m_voxelWorkRecordsBuffers[i]).View();
        bindings.workCounters[i] = builder->ShaderResource(m_voxelWorkCounterBuffers[i]).View();
        bindings.indirectArgs[i] = builder->UnorderedAccess(m_voxelIndirectArgsBuffers[i]).View();
        bindings.tileLists[i] = builder->UnorderedAccess(m_voxelTilesBuffers[i]).View();
    }
    if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
        bindings.pageTable = builder->UnorderedAccess(m_virtualShadowPageTableTexture,
            org::UavView{static_cast<uint32_t>(org::UAVViewType::Texture2DArrayFull)}).View();
        bindings.physicalPages = builder->UnorderedAccess(m_virtualShadowPhysicalPagesTexture).View();
        bindings.dynamicPages = builder->UnorderedAccess(m_virtualShadowDynamicPagesTexture).View();
        bindings.virtualShadow = true;
    }
    m_pipelines.Clear();
    m_pipelines.Add(bindings.buildArgs);
    m_pipelines.Add(bindings.buildTileArgs);
    for (const auto* pipelines : {&bindings.raster, &bindings.telemetryRaster, &bindings.tiles, &bindings.telemetryTiles})
        for (const auto& pipeline : *pipelines) m_pipelines.Add(pipeline);
    if (metrics) {
        for (const auto& pipeline : bindings.examine) m_pipelines.Add(pipeline);
        if (!bindings.virtualShadow) {
            m_pipelines.Add(bindings.pictureArgs);
            m_pipelines.Add(bindings.picture);
        }
    }
    return bindings;
}

void VoxelSoftwareRasterizationPass::Update(const org::UpdateExecutionContext& executionContext)
{
    const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
    const auto& context = *frame;
    m_declaredResourcesChanged = m_viewRasterInfoTable.Update(context.views, context.viewCameraBufferSize, m_outputKind);
}

bool VoxelSoftwareRasterizationPass::DeclaredResourcesChanged() const
{
    return m_declaredResourcesChanged;
}

VoxelRasterFrame VoxelSoftwareRasterizationPass::Prepare(const VoxelRasterBindings& bindings,
    const org::PassPrepareContext& preparation) const
{
    VoxelRasterFrame frame = m_taken;
    frame.telemetry = bindings.hasTelemetry && m_taken.telemetry;
    frame.viewRasterInfoTable =
        m_viewRasterInfoTable.Publish(preparation, m_viewRasterInfoPublisher, bindings.viewRasterInfoLayout);
    if (!bindings.virtualShadow) frame.pageTableResolution = frame.virtualResolution = 0;
    return frame;
}

void VoxelSoftwareRasterizationPass::TakeFrameValues(const org::UpdateExecutionContext&)
{
    m_taken = {};
    m_taken.telemetry = IsCLodWorkGraphTelemetryEnabled();
    if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
        const auto config = CLodVirtualShadowBuildRuntimeResolutionConfig();
        m_taken.pageTableResolution = config.pageTableResolution;
        m_taken.virtualResolution = config.virtualResolution;
    }
}

void VoxelSoftwareRasterizationPass::Revision(std::vector<uint64_t>& out) const
{
    m_pipelines.Append(out);
    out.push_back(m_taken.pageTableResolution | (uint64_t{m_taken.virtualResolution} << 32) | (uint64_t{m_taken.telemetry} << 63));
    m_viewRasterInfoTable.AppendRevision(out);
}

} // namespace org::clod
