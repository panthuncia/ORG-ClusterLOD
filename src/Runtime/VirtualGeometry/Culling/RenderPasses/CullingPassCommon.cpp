#include "VirtualGeometry/Culling/RenderPasses/CullingPassCommon.h"
#include "Render/PassBuilders.h"

#include <algorithm>
#include <stdexcept>

#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Resources/Buffers/Buffer.h"
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/RootConstants/clodWorkGraphRootConstants.h>

namespace org::clod {

namespace {

// Debug switch: cull against every virtual shadow page, not just dirty ones.
constexpr bool kDisableVirtualShadowDirtyPageCulling = false;

}

CullingSettingReaders::CullingSettingReaders(const CullingPassConfig& config)
#if CLOD_WITH_VIRTUAL_SHADOWS
    : predictiveInvalidation(org::clod::CLodBoolSettingGetter(org::vsm::VsmDirectionalPredictiveLodInvalidationSettingName))
#else
    : predictiveInvalidation([] { return false; })
#endif
    , frustumCulling(org::clod::CLodBoolSettingGetter(CLodFrustumCullingSettingName))
    , raysKeepPages([unified = config.unifiedRayTracing, wanted = org::clod::CLodBoolSettingGetter(CLodRaysKeepPagesSettingName),
                        may = config.raysMayKeepPages] { return unified && wanted() && (!may || may()); })
    , softwareRasterThreshold(org::clod::CLodIntSettingGetter(config.UsesVirtualShadowOutput()
        ? CLodVirtualShadowSoftwareRasterDiameterThresholdSettingName
        : CLodSoftwareRasterDiameterThresholdSettingName))
    , forcedTraversalDepth(org::clod::CLodIntSettingGetter(CLodForceTraversalDepthRootSettingName))
{
}

CullingSettings ReadCullingSettings(const CullingSettingReaders& readers, uint32_t maskReceiverSubpageMode)
{
    CullingSettings result;
    result.telemetry = IsCLodWorkGraphTelemetryEnabled();
    // Every culling pass reads these every frame: by getters made with the pass.
    result.predictiveInvalidation = readers.predictiveInvalidation();
    result.frustumCulling = readers.frustumCulling();
    result.raysKeepPages = readers.raysKeepPages();
    result.softwareRasterThreshold = std::min(static_cast<uint32_t>(readers.softwareRasterThreshold()), 0xFFFFu);
    result.forcedTraversalDepth = static_cast<uint32_t>(readers.forcedTraversalDepth());
    result.receiverSubpageMode = maskReceiverSubpageMode;
    return result;
}

uint32_t BuildCullingFlags(const CullingPassConfig& config, const CullingSettings& settings)
{
    uint32_t flags = 0u;
    if (settings.telemetry) flags |= CLOD_WG_FLAG_TELEMETRY_ENABLED;
    if (config.UsesPerViewDepthOcclusion() && config.occlusionCulling) flags |= CLOD_WG_FLAG_OCCLUSION_ENABLED;
    if (config.UsesSWClassification()) flags |= CLOD_WG_FLAG_SW_RASTER_ENABLED;
    if (config.softwareRaster == CLodSoftwareRasterMode::Compute) flags |= CLOD_WG_FLAG_COMPUTE_SW_RASTER;
    if (config.UsesVirtualShadowOutput()) {
        if (kDisableVirtualShadowDirtyPageCulling) flags |= CLOD_WG_FLAG_DISABLE_SHADOW_DIRTY_PAGE_CULLING;
        if (settings.predictiveInvalidation) flags |= CLOD_WG_FLAG_VSM_PREDICTIVE_LOD_INVALIDATION;
        if (settings.receiverSubpageMode != CLodReceiverSubpageModeOff)
            flags |= CLOD_WG_FLAG_VSM_RECEIVER_SUBPAGE_MASK;
    }
    if (!settings.frustumCulling) flags |= CLOD_WG_FLAG_DISABLE_FRUSTUM_CULLING;
    if (settings.raysKeepPages) flags |= CLOD_WG_FLAG_RAYS_KEEP_PAGES;
    if (config.rayTracingView) {
        flags |= CLOD_WG_FLAG_DISABLE_FRUSTUM_CULLING;
        flags &= ~CLOD_WG_FLAG_OCCLUSION_ENABLED;
    }
    flags |= settings.softwareRasterThreshold << CLOD_WG_SW_RASTER_THRESHOLD_SHIFT;
    if (!config.isFirstPass) flags |= CLOD_WG_FLAG_PHASE2;
    return flags;
}

void DeclareCullingWorkloadInputs(org::RenderPassBuilder& builder, const CullingPassConfig& config)
{
    org::clod::CLodPublishedState().DeclareCullingInputs(builder, config.renderPhase, config.clodOnlyWorkloads);
    if (!config.latePhase.Empty())
        org::clod::CLodPublishedState().DeclareCullingInputs(builder, config.latePhase, config.clodOnlyWorkloads);
}

void AppendMaterialRouteDefines(std::vector<org::modules::PipelineShaderDefine>& defines, const CullingPassConfig& config)
{
    // Named only when compiled in, so that a scene without such materials keeps the programs that it has.
    if (config.materialRoutes) defines.push_back({ L"CLOD_ROUTES", L"1" });
    if (config.WritesLateList()) defines.push_back({ L"CLOD_LATE_LIST", L"1" });
}

void DeclareLateList(org::RenderPassBuilder& builder, const CullingPassConfig& config)
{
    if (config.WritesLateList())
        builder.UnorderedAccess(org::clod::res::LateClusters, org::clod::res::LateClusterSideBand, org::clod::res::LateClustersCounter);
}

void ResetCullingCounter(const std::shared_ptr<org::Buffer>& counter, const CullingUploader& upload)
{
    const uint32_t zero = 0u;
    upload(&zero, sizeof(zero), counter);
}

void ResetOcclusionReplayState(const std::shared_ptr<org::Buffer>& state, const CullingUploader& upload)
{
    const CLodReplayBufferState replayState{};
    upload(&replayState, sizeof(replayState), state);
}

void ResetCullingTelemetry(const std::shared_ptr<org::Buffer>& telemetry, std::vector<uint32_t>& scratch,
    const CullingUploader& upload)
{
    scratch.assign(CLodWorkGraphTelemetryBufferCount, 0u);
    upload(scratch.data(), scratch.size() * sizeof(uint32_t), telemetry);
}

CullingVoxelQueueTable::CullingVoxelQueueTable(const std::string& stablePassIdentifier, const char* debugName,
    bool enabled)
    : m_id(std::string(CLodVoxelRasterQueueDescriptorBufferId) + "." + stablePassIdentifier)
{
    if (!enabled) return;
    m_buffer = CreateAliasedUnmaterializedStructuredBuffer(1u, sizeof(CLodVoxelRasterQueueDescriptors),
        false, false, false, false);
    m_buffer->SetName(debugName);
    org::memory::SetResourceUsageHint(*m_buffer, "Cluster LOD voxel rasterization");
}

std::wstring CullingVoxelQueueTable::ShaderDefine() const
{
    return L"\"" + std::wstring(m_id.begin(), m_id.end()) + L"\"";
}

void CullingVoxelQueueTable::Upload(const CLodVoxelRasterQueueDescriptors& table, const CullingUploader& upload) const
{
    if (m_buffer) upload(&table, sizeof(table), m_buffer);
}

void CullingVoxelQueueTable::ValidateInterface(const org::PipelineResources& resources, bool expectsTable,
    const char* program) const
{
    const org::ResourceIdentifier id{m_id};
    const bool readsTable = std::ranges::find(resources.mandatoryResourceDescriptorSlots, id)
        != resources.mandatoryResourceDescriptorSlots.end();
    if (readsTable != expectsTable) {
        throw std::runtime_error(std::string("CLod culling shader '") + program
            + "' has an inconsistent voxel-output resource interface (expected="
            + (expectsTable ? "true" : "false") + ", reflected=" + (readsTable ? "true" : "false") + ")");
    }
}

}
