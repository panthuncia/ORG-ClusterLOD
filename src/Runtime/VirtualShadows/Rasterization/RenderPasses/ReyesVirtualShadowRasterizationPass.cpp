#include "VirtualShadows/Rasterization/RenderPasses/ReyesVirtualShadowRasterizationPass.h"
#include "Render/PassBuilders.h"

#include <string_view>

#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/UploadTypes.h"
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include "Resources/Buffers/Buffer.h"
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include "VirtualGeometry/GraphIntegration/CLodViewTables.h"
#include <ORGClusterLOD/RootConstants/clodRasterizationRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodReyesPatchRasterRootConstants.h>

namespace org::clod {

ReyesVirtualShadowRasterizationPass::ReyesVirtualShadowRasterizationPass(
    std::shared_ptr<org::Buffer> visibleClustersBuffer,
    std::shared_ptr<org::Buffer> visibleClusterTransformIndicesBuffer,
    std::shared_ptr<org::Buffer> diceQueueBuffer,
    std::shared_ptr<org::Buffer> diceQueueCounterBuffer,
    std::shared_ptr<org::Buffer> rasterWorkBuffer,
    std::shared_ptr<org::Buffer> rasterWorkCounterBuffer,
    std::shared_ptr<org::Buffer> tessTableConfigsBuffer,
    std::shared_ptr<org::Buffer> tessTableVerticesBuffer,
    std::shared_ptr<org::Buffer> tessTableTrianglesBuffer,
    std::shared_ptr<org::Buffer> indirectArgsBuffer,
    std::shared_ptr<org::Buffer> telemetryBuffer,
    std::shared_ptr<org::PixelBuffer> virtualShadowPageTableTexture,
    std::shared_ptr<org::PixelBuffer> virtualShadowPhysicalPagesTexture,
    std::shared_ptr<org::PixelBuffer> virtualShadowDynamicPagesTexture,
    std::shared_ptr<org::ResourceGroup> slabResourceGroup,
    std::string_view resourceName,
    uint32_t phaseIndex)
    : m_visibleClustersBuffer(std::move(visibleClustersBuffer))
    , m_visibleClusterTransformIndicesBuffer(std::move(visibleClusterTransformIndicesBuffer))
    , m_diceQueueBuffer(std::move(diceQueueBuffer))
    , m_diceQueueCounterBuffer(std::move(diceQueueCounterBuffer))
    , m_rasterWorkBuffer(std::move(rasterWorkBuffer))
    , m_rasterWorkCounterBuffer(std::move(rasterWorkCounterBuffer))
    , m_tessTableConfigsBuffer(std::move(tessTableConfigsBuffer))
    , m_tessTableVerticesBuffer(std::move(tessTableVerticesBuffer))
    , m_tessTableTrianglesBuffer(std::move(tessTableTrianglesBuffer))
    , m_indirectArgsBuffer(std::move(indirectArgsBuffer))
    , m_telemetryBuffer(std::move(telemetryBuffer))
    , m_virtualShadowPageTableTexture(std::move(virtualShadowPageTableTexture))
    , m_virtualShadowPhysicalPagesTexture(std::move(virtualShadowPhysicalPagesTexture))
    , m_virtualShadowDynamicPagesTexture(std::move(virtualShadowDynamicPagesTexture))
    , m_slabResourceGroup(std::move(slabResourceGroup))
    , m_phaseIndex(phaseIndex)
{
    m_viewRasterInfoBuffer = CreateAliasedUnmaterializedStructuredBuffer(1, sizeof(CLodViewRasterInfo), false, false, false, false);
    m_viewRasterInfoBuffer->SetName(std::string(resourceName));
    org::memory::SetResourceUsageHint(*m_viewRasterInfoBuffer, "Cluster LOD Reyes virtual shadow");
}

ReyesVirtualShadowRasterBindings ReyesVirtualShadowRasterizationPass::Declare(org::PassBuilder& declaration)
{
    declaration.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    auto* builder = &declaration;
    builder->ShaderResource(
        org::clod::res::AssemblyMaterialBases,
        org::clod::res::MeshTemplates,
        org::clod::in::view::Cameras,
        org::vsm::res::ClipmapInfo,
        org::vsm::res::PhysicalPageInfo,
        org::vsm::res::ViewSlices,
        org::clod::res::MeshMetadata);
    org::clod::DeclareCLodSceneImports(*builder);
    org::clod::DeclareCLodDeformationImports(*builder);
    // The displacement material and what the host's displacement reads.
    org::clod::DeclareCLodShaderInterfaces(*builder, { org::clod::kShaderInterfaceMaterialDisplacement });
    builder->ConstantBuffer(org::clod::res::Frame);

    if (m_slabResourceGroup) {
        builder->ShaderResource(org::modules::ResourceGroupResolver(m_slabResourceGroup));
    }
    auto defines = org::clod::CLodHostPipelineDebugDefines("CLod.ReyesPatchVirtualShadowRaster.PSO");
    defines.push_back({ L"CLOD_VSM_TWO_LAYER_REYES_VERSION", L"2" });
    org::modules::CommandSignatureDesc signature;
    signature.args = {{.kind = rhi::IndirectArgKind::Dispatch}};
    signature.byteStride = sizeof(CLodReyesDispatchIndirectCommand);
    signature.name = "CLod.ReyesPatchVirtualShadowRaster.Signature";
    return {org::clod::CLodDisplacingPipeline::Declare(org::modules::ComputePipeline(L"CLodShaders/reyesPatchVirtualShadowRaster.hlsl",
                L"ReyesPatchVirtualShadowRasterCS", "CLod.ReyesPatchVirtualShadowRaster.PSO", std::move(defines))),
        org::clod::CLodPipelineService().DeclareCommandSignature(signature), builder->ShaderResource(m_visibleClustersBuffer).View(), builder->ShaderResource(m_visibleClusterTransformIndicesBuffer).View(),
        builder->ShaderResource(m_diceQueueBuffer).View(), builder->ShaderResource(m_diceQueueCounterBuffer).View(),
        builder->ShaderResource(m_rasterWorkBuffer).View(), builder->ShaderResource(m_rasterWorkCounterBuffer).View(),
        builder->ShaderResource(m_tessTableConfigsBuffer).View(), builder->ShaderResource(m_tessTableVerticesBuffer).View(),
        builder->ShaderResource(m_tessTableTrianglesBuffer).View(), builder->IndirectArguments(m_indirectArgsBuffer),
        builder->UnorderedAccess(m_telemetryBuffer).View(), builder->ShaderResource(m_viewRasterInfoBuffer).View(),
        builder->UnorderedAccess(m_virtualShadowPageTableTexture, org::UavView{static_cast<uint32_t>(org::UAVViewType::Texture2DArrayFull)}).View(), builder->UnorderedAccess(m_virtualShadowPhysicalPagesTexture).View(),
        builder->UnorderedAccess(m_virtualShadowDynamicPagesTexture).View(),
        m_phaseIndex};
}

void ReyesVirtualShadowRasterizationPass::Update(const org::UpdateExecutionContext& executionContext)
{
    const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
    // Before Prepare reads the active displacement variant (a new one becomes active in every displacing pass at once).
    org::clod::TickCLodDisplacementVariants(frame->scalars.frameNumber);
    const org::vsm::VsmResolutionConfig virtualShadowConfig = CLodVirtualShadowBuildRuntimeResolutionConfig();
    m_shadowConfig = virtualShadowConfig;

    const auto numViews = frame->viewCameraBufferSize;
    std::vector<CLodViewRasterInfo> nextViewRasterInfos(numViews);

    for (const auto& viewInfo : frame->views) {
        const auto cameraIndex = viewInfo.cameraBufferIndex;
        if (cameraIndex >= nextViewRasterInfos.size()) continue;
        CLodViewRasterInfo info{};
        if (viewInfo.IsShadow() && viewInfo.IsDirectionalLight()) {
            info.scissorMinX = 0u;
            info.scissorMinY = 0u;
            info.scissorMaxX = virtualShadowConfig.virtualResolution;
            info.scissorMaxY = virtualShadowConfig.virtualResolution;
            info.viewportScaleX = 1.0f;
            info.viewportScaleY = 1.0f;
        }
        nextViewRasterInfos[cameraIndex] = info;
    }

    if (m_viewRasterInfos != nextViewRasterInfos) {
        m_viewRasterInfos = std::move(nextViewRasterInfos);
        m_viewRasterInfoBuffer->ResizeStructured(static_cast<uint32_t>(m_viewRasterInfos.size()));
        UploadBufferData(
            m_viewRasterInfos.data(),
            static_cast<uint32_t>(m_viewRasterInfos.size() * sizeof(CLodViewRasterInfo)),
            org::runtime::UploadTarget::FromShared(m_viewRasterInfoBuffer),
            0);
    }
    // The rows are uploaded into a buffer declared by pointer; resizing it is a new backing, which the graph rebinds.
    // Nothing the pass declares depends on the row values.
    m_declaredResourcesChanged = false;
}

bool ReyesVirtualShadowRasterizationPass::DeclaredResourcesChanged() const
{
    return m_declaredResourcesChanged;
}

ReyesVirtualShadowRasterFrame ReyesVirtualShadowRasterizationPass::Prepare(
    const ReyesVirtualShadowRasterBindings& bindings, const org::PassPrepareContext&) const
{
    return {m_shadowConfig.pageTableResolution, m_shadowConfig.virtualResolution, bindings.pipeline.Active()};
}

void ReyesVirtualShadowRasterizationPass::Record(const ReyesVirtualShadowRasterBindings& bindings,
    const ReyesVirtualShadowRasterFrame& frame, org::PassRecordContext& recording) {
    const auto index = [&](const org::DeclaredViewToken& token) { return recording.Index(token); };
    org::modules::record::MiscConstants constants{};
    constants[CLOD_REYES_PATCH_RASTER_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = index(bindings.visible);
    constants[CLOD_REYES_PATCH_RASTER_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = index(bindings.transforms);
    constants[CLOD_REYES_PATCH_RASTER_DICE_QUEUE_COUNTER_DESCRIPTOR_INDEX] = index(bindings.diceCounter);
    constants[CLOD_REYES_PATCH_RASTER_WORK_BUFFER_DESCRIPTOR_INDEX] = index(bindings.work);
    constants[CLOD_REYES_PATCH_RASTER_DICE_QUEUE_DESCRIPTOR_INDEX] = index(bindings.diceQueue);
    constants[CLOD_REYES_PATCH_RASTER_VIEW_RASTER_INFO_DESCRIPTOR_INDEX] = index(bindings.viewInfo);
    constants[CLOD_REYES_PATCH_RASTER_TELEMETRY_DESCRIPTOR_INDEX] = index(bindings.telemetry);
    constants[CLOD_REYES_PATCH_RASTER_PHASE_INDEX] = bindings.phase;
    constants[CLOD_REYES_PATCH_RASTER_WORK_COUNTER_DESCRIPTOR_INDEX] = index(bindings.workCounter);
    constants[CLOD_REYES_PATCH_RASTER_PATCH_INDEX_BASE] = 0u;
    constants[CLOD_REYES_PATCH_RASTER_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX] = index(bindings.tessConfigs);
    constants[CLOD_REYES_PATCH_RASTER_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX] = index(bindings.tessVertices);
    constants[CLOD_REYES_PATCH_RASTER_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX] = index(bindings.tessTriangles);

    constants[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX] = index(bindings.pageTable);
    constants[CLOD_RASTER_VIRTUAL_SHADOW_PHYSICAL_PAGES_DESCRIPTOR_INDEX] = index(bindings.physicalPages);
    constants[CLOD_RASTER_VIRTUAL_SHADOW_DYNAMIC_PAGES_DESCRIPTOR_INDEX] = index(bindings.dynamicPages);
    constants[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_RESOLUTION] = frame.pageTableResolution;
    constants[CLOD_RASTER_VIRTUAL_SHADOW_CLIPMAP_COUNT] = org::vsm::VsmMaxSupportedClipmapCount;
    constants[CLOD_RASTER_VIRTUAL_SHADOW_VIRTUAL_RESOLUTION] = frame.virtualResolution;
    org::modules::record::DispatchComputeIndirect(recording, frame.pipeline, constants, bindings.commandSignature, bindings.indirectArgs);
}

} // namespace org::clod
