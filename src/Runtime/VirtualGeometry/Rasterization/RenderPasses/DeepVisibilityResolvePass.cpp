#include "VirtualGeometry/Rasterization/RenderPasses/DeepVisibilityResolvePass.h"
#include "Render/PassBuilders.h"

#include <bit>

#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"
#include "VirtualGeometry/GraphIntegration/CLodViewTables.h"
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodRasterPipelines.h>
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGClusterLOD/RootConstants/clodDeepVisibilityResolveRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodFetchRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodMaterialResolveRootConstants.h>

namespace org::clod {

DeepVisibilityResolvePass::DeepVisibilityResolvePass(
    std::shared_ptr<org::Buffer> visibleClustersBuffer,
    std::shared_ptr<org::Buffer> reyesDiceQueueBuffer,
    std::shared_ptr<org::Buffer> reyesTessTableConfigsBuffer,
    std::shared_ptr<org::Buffer> reyesTessTableVerticesBuffer,
    std::shared_ptr<org::Buffer> reyesTessTableTrianglesBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityNodesBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityCounterBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityOverflowCounterBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityStatsBuffer,
    uint32_t patchVisibilityIndexBase,
    bool readsVirtualShadowMap,
    std::shared_ptr<org::ResourceGroup> slabs)
    : m_visibleClustersBuffer(std::move(visibleClustersBuffer))
    , m_reyesDiceQueueBuffer(std::move(reyesDiceQueueBuffer))
    , m_reyesTessTableConfigsBuffer(std::move(reyesTessTableConfigsBuffer))
    , m_reyesTessTableVerticesBuffer(std::move(reyesTessTableVerticesBuffer))
    , m_reyesTessTableTrianglesBuffer(std::move(reyesTessTableTrianglesBuffer))
    , m_deepVisibilityNodesBuffer(std::move(deepVisibilityNodesBuffer))
    , m_deepVisibilityCounterBuffer(std::move(deepVisibilityCounterBuffer))
    , m_deepVisibilityOverflowCounterBuffer(std::move(deepVisibilityOverflowCounterBuffer))
    , m_deepVisibilityStatsBuffer(std::move(deepVisibilityStatsBuffer))
    , m_patchVisibilityIndexBase(patchVisibilityIndexBase)
    , m_readsVirtualShadowMap(readsVirtualShadowMap)
    , m_slabs(std::move(slabs))
{
}

DeepVisibilityResolveBindings DeepVisibilityResolvePass::Declare(org::PassBuilder& declaration)
{
    declaration.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    auto* builder = &declaration;
    const bool shadowsEnabled = m_readsVirtualShadowMap;
    builder->ShaderResource(
        org::clod::res::AssemblyPlacements,
        org::clod::res::MeshTemplates,
        org::clod::in::view::Cameras,
        org::clod::res::AssemblyTransforms,
        org::clod::res::AssemblyBoneRemapIndices);
    org::clod::DeclareCLodSceneImports(*builder);
    org::clod::DeclareCLodDeformationImports(*builder);
    // What the host's shading of a surface reads (clod.material.shade, ClodHostShadeSurface), then the resolve's material reads.
    org::clod::DeclareCLodShaderInterfaces(*builder, { org::clod::kShaderInterfaceMaterialShade, org::clod::kShaderInterfaceMaterialResolve });
    builder->UnorderedAccess(org::clod::in::outputs::HDRColor);
    builder->UnorderedAccess(org::clod::in::outputs::DebugVisualization);

    if (m_slabs) builder->ShaderResource(org::modules::ResourceGroupResolver(m_slabs)); // the surface fetch reads the parts' pages

    DeepVisibilityResolveBindings bindings;
    // With the host's shading defines for the host flags this declaration sees, as the pass always took them.
    bindings.pipeline = org::clod::CLodPipelineService().DeclarePipeline(org::clod::CLodDeepVisibilityResolvePipelineDesc(m_globalPsoFlags));
    bindings.visibleClusters = builder->ShaderResource(m_visibleClustersBuffer);
    bindings.nodes = builder->ShaderResource(m_deepVisibilityNodesBuffer);
    bindings.counter = builder->ShaderResource(m_deepVisibilityCounterBuffer);
    bindings.overflow = builder->ShaderResource(m_deepVisibilityOverflowCounterBuffer);
    bindings.stats = builder->UnorderedAccess(m_deepVisibilityStatsBuffer);

#if CLOD_WITH_VIRTUAL_SHADOWS
    if (shadowsEnabled) {
        builder->ConstantBuffer(org::vsm::res::Frame);
        builder->ShaderResource(
            org::vsm::res::ClipmapInfo,
            org::vsm::res::PhysicalPageInfo,
            org::vsm::res::PhysicalPages,
            org::vsm::res::SliceCameras);
        builder->ShaderResource(org::vsm::res::PageTable,
            org::SrvView{static_cast<uint32_t>(org::SRVViewType::Texture2DArrayFull)});
    }
#endif

    if (m_reyesDiceQueueBuffer) {
        bindings.diceQueue = builder->ShaderResource(m_reyesDiceQueueBuffer);
        bindings.hasDiceQueue = true;
    }

    if (m_reyesTessTableConfigsBuffer && m_reyesTessTableVerticesBuffer && m_reyesTessTableTrianglesBuffer) {
        bindings.tessConfigs = builder->ShaderResource(m_reyesTessTableConfigsBuffer);
        bindings.tessVertices = builder->ShaderResource(m_reyesTessTableVerticesBuffer);
        bindings.tessTriangles = builder->ShaderResource(m_reyesTessTableTrianglesBuffer);
        bindings.hasTessTables = true;
    }

    if (m_primaryHeadPointerTexture) {
        bindings.headPointers = builder->ShaderResource(m_primaryHeadPointerTexture);
    }

    builder->ConstantBuffer(org::clod::res::Frame);
    bindings.patchIndexBase = m_patchVisibilityIndexBase;
    bindings.width = m_renderWidth;
    bindings.height = m_renderHeight;
    bindings.ready = m_primaryHeadPointerTexture && m_pHDRTarget;
    bindings.shadows = shadowsEnabled;
    bindings.useNormalMaps = CLodReyesUseNormalMaps();
    bindings.objectNormalMapBlend = CLodReyesObjectNormalMapBlend();
    return bindings;
}

void DeepVisibilityResolvePass::Initialize()
{
    m_pHDRTarget = m_resourceRegistryView->RequestPtr<org::PixelBuffer>(org::clod::in::outputs::HDRColor);
}

void DeepVisibilityResolvePass::Update(const org::UpdateExecutionContext& executionContext)
{
    const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
    const auto& context = *frame;
    m_renderWidth = context.scalars.renderSize.width;
    m_renderHeight = context.scalars.renderSize.height;
    m_globalPsoFlags = context.hostPipelineFlags;
    m_punctualLights = context.punctualLights;

    std::shared_ptr<org::PixelBuffer> primaryHeadPointers;
    for (const auto& view : context.views) if (view.IsPrimary()) {
        primaryHeadPointers = view.deepVisibilityHeads;
        break;
    }

    m_declaredResourcesChanged = m_primaryHeadPointerTexture != primaryHeadPointers;
    m_primaryHeadPointerTexture = std::move(primaryHeadPointers);
}

bool DeepVisibilityResolvePass::DeclaredResourcesChanged() const
{
    return m_declaredResourcesChanged;
}

DeepVisibilityResolveFrame DeepVisibilityResolvePass::Prepare(
    const DeepVisibilityResolveBindings& bindings, const org::PassPrepareContext&) const
{
    if (!bindings.ready) return {};
    return {static_cast<bool>(bindings.pipeline), m_punctualLights};
}

void DeepVisibilityResolvePass::Record(const DeepVisibilityResolveBindings& bindings,
    const DeepVisibilityResolveFrame& frame, org::PassRecordContext& context) {
    if (!frame.ready) return;
    org::modules::record::MiscConstants constants{};
    constants[CLOD_DEEP_VISIBILITY_RESOLVE_SHADING_FLAGS] =
        (bindings.shadows ? CLOD_SHADING_FLAG_SHADOW_MAP : 0u) | (frame.punctualLights ? CLOD_SHADING_FLAG_PUNCTUAL_LIGHTS : 0u);
    constants[CLOD_DEEP_VISIBILITY_RESOLVE_HEAD_POINTER_DESCRIPTOR_INDEX] = context.Index(bindings.headPointers);
    constants[CLOD_DEEP_VISIBILITY_RESOLVE_NODE_BUFFER_DESCRIPTOR_INDEX] = context.Index(bindings.nodes);
    constants[CLOD_DEEP_VISIBILITY_RESOLVE_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.counter);
    constants[CLOD_DEEP_VISIBILITY_RESOLVE_OVERFLOW_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.overflow);
    constants[VISBUF_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = context.Index(bindings.visibleClusters);
    constants[CLOD_DEEP_VISIBILITY_RESOLVE_STATS_DESCRIPTOR_INDEX] = context.Index(bindings.stats);
    constants[VISBUF_REYES_DICE_QUEUE_DESCRIPTOR_INDEX] = bindings.hasDiceQueue ? context.Index(bindings.diceQueue) : 0xFFFFFFFFu;
    constants[VISBUF_REYES_PATCH_INDEX_BASE] = bindings.patchIndexBase;
    constants[VISBUF_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX] = bindings.hasTessTables ? context.Index(bindings.tessConfigs) : 0xFFFFFFFFu;
    constants[VISBUF_REYES_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX] = bindings.hasTessTables ? context.Index(bindings.tessVertices) : 0xFFFFFFFFu;
    constants[VISBUF_REYES_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX] = bindings.hasTessTables ? context.Index(bindings.tessTriangles) : 0xFFFFFFFFu;
    constants[VISBUF_REYES_USE_NORMAL_MAPS] = bindings.useNormalMaps ? 1u : 0u;
    constants[VISBUF_REYES_OBJECT_NORMAL_MAP_BLEND_AS_UINT] = std::bit_cast<uint32_t>(bindings.objectNormalMapBlend);
    org::modules::record::DispatchCompute(context, bindings.pipeline, constants,
        (bindings.width + 7u) / 8u, (bindings.height + 7u) / 8u);
}

} // namespace org::clod
