#include "VirtualGeometry/Rasterization/RenderPasses/RasterBucketHistogramPass.h"
#include "Render/PassBuilders.h"

#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "Render/Runtime/UploadTypes.h"
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGClusterLOD/RootConstants/clodClearUintBufferRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodHistogramRootConstants.h>

namespace org::clod {

namespace {
// The frame's raster bucket count; `enabled` is false without buckets or while the pass is gated off (software raster in
// compute only).
uint32_t TakeRasterBucketCount(const org::UpdateExecutionContext& execution, bool computeSoftwareRasterOnly, bool& enabled) {
    const auto context = org::clod::ReadCLodFrame(execution.hostData);
    const uint32_t numBuckets = context ? context->rasterBucketCount : 0u;
    enabled = numBuckets != 0u && (!computeSoftwareRasterOnly || CLodSoftwareRasterUsesCompute(
        org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName)));
    return numBuckets;
}
}

RasterBucketHistogramPass::RasterBucketHistogramPass(
    std::shared_ptr<org::Buffer> visibleClustersBuffer,
    std::shared_ptr<org::Buffer> visibleClustersCounterBuffer,
    std::shared_ptr<org::Buffer> histogramIndirectCommand,
    std::shared_ptr<org::Buffer> histogramBuffer,
    std::shared_ptr<org::Buffer> reyesOwnershipBitsetBuffer,
    std::shared_ptr<org::Buffer> telemetryBuffer,
    std::shared_ptr<org::Buffer> readBaseCounterBuffer,
    bool readReverse,
    uint32_t visibleClustersCapacity,
    bool runWhenComputeSWRasterEnabledOnly) {
    if (visibleClustersCapacity == 0u) {
        throw std::invalid_argument("RasterBucketHistogramPass requires a non-zero visible-cluster capacity");
    }
    m_visibleClustersBuffer = std::move(visibleClustersBuffer);
    m_visibleClustersCounterBuffer = std::move(visibleClustersCounterBuffer);
    m_histogramIndirectCommand = std::move(histogramIndirectCommand);
    m_histogramBuffer = std::move(histogramBuffer);
    m_reyesOwnershipBitsetBuffer = std::move(reyesOwnershipBitsetBuffer);
    m_telemetryBuffer = std::move(telemetryBuffer);
    m_readBaseCounterBuffer = std::move(readBaseCounterBuffer);
    m_readReverse = readReverse;
    m_visibleClustersCapacity = visibleClustersCapacity;
    m_runWhenComputeSWRasterEnabledOnly = runWhenComputeSWRasterEnabledOnly;
}

RasterBucketHistogramPass::~RasterBucketHistogramPass() = default;

void RasterBucketHistogramPass::SetSourceGroupValidation(std::shared_ptr<org::ResourceGroup> pagePool,
    std::shared_ptr<org::Buffer> counter, std::shared_ptr<org::Buffer> details) {
    static const bool enabled = [] {
        const char* text = std::getenv("ORGCLOD_SOURCE_GROUP_VALIDATION");
        return text != nullptr && text[0] == '1';
    }();
    if (!enabled || !pagePool || !counter || !details) return;
    m_validatedPagePool = std::move(pagePool);
    m_mismatchCounter = std::move(counter);
    m_mismatchDetails = std::move(details);
}

RasterBucketHistogramBindings RasterBucketHistogramPass::Declare(org::PassBuilder& builder) {
    // Sized for the build's bucket count (org::clod::ReadCLodBuildSeed) as the first Update would size them: the graph then
    // places them at that size, so a recording of the new graph made ahead (staged, M6 step 9) still binds them at its first
    // run.
    if (const auto seed = org::clod::ReadCLodBuildSeed(); seed && (!m_runWhenComputeSWRasterEnabledOnly ||
        CLodSoftwareRasterUsesCompute(org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName))))
        SizeBuffers(seed->rasterBucketCount);
    std::vector<org::modules::PipelineShaderDefine> histogramDefines;
    if (m_validatedPagePool) {
        histogramDefines.push_back({ L"CLOD_ENABLE_SOURCE_GROUP_VALIDATION", L"1" });
#if defined(CLOD_MESH_IDENTITY_VALIDATION) && CLOD_MESH_IDENTITY_VALIDATION
        histogramDefines.push_back({ L"CLOD_MESH_IDENTITY_VALIDATION", L"1" });
#endif
    }
    RasterBucketHistogramBindings bindings{
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
            L"ClearUintStructuredBufferCSMain", "ClearUintStructuredBufferCSMain")),
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
            L"ClusterRasterBucketsHistogramCSMain", "ClusterRasterBucketsHistogramCSMain", histogramDefines)),
        org::clod::CLodPipelineService().DeclareCommandSignature(org::modules::ConstantsDispatchCommandSignature(2,
            sizeof(RasterBucketsHistogramIndirectCommand), "CLod_RasterBucketsHistogram.Signature")),
        builder.ShaderResource(m_visibleClustersBuffer), builder.ShaderResource(m_visibleClustersCounterBuffer),
        builder.IndirectArguments(m_histogramIndirectCommand), builder.UnorderedAccess(m_histogramBuffer)};
    builder.ShaderResource(
        org::clod::res::AssemblyMaterialBases,
        org::clod::res::MeshTemplates);
    org::clod::DeclareCLodSceneImports(builder);
    org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialRaster });
    if (m_reyesOwnershipBitsetBuffer) {
        bindings.reyesOwnership = builder.ShaderResource(m_reyesOwnershipBitsetBuffer);
    }
    if (m_telemetryBuffer) {
        bindings.telemetry = builder.UnorderedAccess(m_telemetryBuffer);
    }
    if (m_readBaseCounterBuffer) {
        bindings.readBaseCounter = builder.ShaderResource(m_readBaseCounterBuffer);
    }
    if (m_sideBandBuffer) {
        bindings.sideBand = builder.ShaderResource(m_sideBandBuffer);
        bindings.hasSideBand = true;
    }

    if (m_validatedPagePool) {
        builder.ShaderResource(org::clod::res::Groups, org::clod::res::Segments, org::clod::res::GroupPageMap,
            org::clod::res::MeshMetadata);
        builder.ShaderResource(static_cast<const org::IResourceResolver&>(org::modules::ResourceGroupResolver(m_validatedPagePool)));
        bindings.mismatchCounter = builder.UnorderedAccess(m_mismatchCounter);
        bindings.mismatchDetails = builder.UnorderedAccess(m_mismatchDetails);
        bindings.validates = true;
    }

    builder.ConstantBuffer(org::clod::res::Frame);
    bindings.visibleCapacity = m_visibleClustersCapacity;
    bindings.readReverse = m_readReverse;
    bindings.hasReyesOwnership = static_cast<bool>(m_reyesOwnershipBitsetBuffer);
    bindings.hasTelemetry = static_cast<bool>(m_telemetryBuffer);
    bindings.hasReadBaseCounter = static_cast<bool>(m_readBaseCounterBuffer);
    m_pipelines.Clear();
    m_pipelines.Add(bindings.clearPipeline);
    m_pipelines.Add(bindings.histogramPipeline);
    return bindings;
}

RasterBucketHistogramFrame RasterBucketHistogramPass::Prepare(
    const RasterBucketHistogramBindings&, const org::PassPrepareContext& preparation) const {
    (void)preparation;
    return m_taken;
}

void RasterBucketHistogramPass::TakeFrameValues(const org::UpdateExecutionContext& execution) {
    bool enabled = false;
    const uint32_t numBuckets = TakeRasterBucketCount(execution, m_runWhenComputeSWRasterEnabledOnly, enabled);
    m_taken = {numBuckets, enabled, IsCLodWorkGraphTelemetryEnabled()};
}

void RasterBucketHistogramPass::Revision(std::vector<uint64_t>& out) const {
    m_pipelines.Append(out);
    out.push_back(m_taken.numBuckets | (uint64_t{m_taken.enabled} << 32) | (uint64_t{m_taken.telemetryEnabled} << 33));
}

void RasterBucketHistogramPass::Record(const RasterBucketHistogramBindings& bindings,
    const RasterBucketHistogramFrame& frame, org::PassRecordContext& context) {
    if (!frame.enabled) return;
    org::modules::record::MiscConstants clear{};
    clear[CLOD_CLEAR_UINT_BUFFER_DESCRIPTOR_INDEX] = context.Index(bindings.histogram);
    clear[CLOD_CLEAR_UINT_BUFFER_COUNT] = frame.numBuckets;
    org::modules::record::DispatchCompute(context, bindings.clearPipeline, clear, (frame.numBuckets + 63u) / 64u);
    context.BufferBarriers({bindings.histogram.Resource()},
        rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::UnorderedAccess);

    org::modules::record::MiscConstants c{};
    c[CLOD_HISTOGRAM_READ_BASE_COUNTER_DESCRIPTOR_INDEX] =
        bindings.hasReadBaseCounter ? context.Index(bindings.readBaseCounter) : 0xFFFFFFFFu;
    c[CLOD_HISTOGRAM_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = context.Index(bindings.visibleClusters);
    c[CLOD_HISTOGRAM_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.visibleCount);
    c[CLOD_HISTOGRAM_RASTER_BUCKETS_HISTOGRAM_DESCRIPTOR_INDEX] = context.Index(bindings.histogram);
    c[CLOD_HISTOGRAM_TELEMETRY_DESCRIPTOR_INDEX] =
        bindings.hasTelemetry && frame.telemetryEnabled ? context.Index(bindings.telemetry) : 0xFFFFFFFFu;
    c[CLOD_HISTOGRAM_REYES_OWNERSHIP_BITSET_DESCRIPTOR_INDEX] =
        bindings.hasReyesOwnership ? context.Index(bindings.reyesOwnership) : 0xFFFFFFFFu;
    c[CLOD_HISTOGRAM_NUM_RASTER_BUCKETS] = frame.numBuckets;
    c[CLOD_HISTOGRAM_VISIBLE_CLUSTER_SIDE_BAND_DESCRIPTOR_INDEX] =
        bindings.hasSideBand ? context.Index(bindings.sideBand) : 0xFFFFFFFFu;
    c[CLOD_HISTOGRAM_READ_MODE_FLAGS] = (bindings.readReverse ? CLOD_HISTOGRAM_READ_FLAG_REVERSED : 0u)
        | (bindings.hasReyesOwnership ? CLOD_HISTOGRAM_READ_FLAG_SKIP_REYES_OWNED : 0u);
    c[CLOD_HISTOGRAM_READ_CAPACITY] = bindings.visibleCapacity;
    if (bindings.validates) {
        c[CLOD_SOURCE_GROUP_MISMATCH_COUNTER_INDEX] = context.Index(bindings.mismatchCounter);
        c[CLOD_SOURCE_GROUP_MISMATCH_DETAILS_INDEX] = context.Index(bindings.mismatchDetails);
    }
    org::modules::record::DispatchComputeIndirect(context, bindings.histogramPipeline, c, bindings.commandSignature,
        bindings.indirectArguments);
}

void RasterBucketHistogramPass::Update(const org::UpdateExecutionContext& executionContext) {
    m_enabled = !m_runWhenComputeSWRasterEnabledOnly ||
        CLodSoftwareRasterUsesCompute(org::clod::CLodEnumSetting<CLodSoftwareRasterMode>(CLodSoftwareRasterModeSettingName));
    if (!m_enabled) {
        return;
    }

    const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
    const auto& context = *frame;

    SizeBuffers(context.rasterBucketCount);
}

void RasterBucketHistogramPass::SizeBuffers(uint32_t numBuckets) {
    if (m_histogramBuffer->GetSize() < static_cast<size_t>(numBuckets) * sizeof(uint32_t)) {
        m_histogramBuffer->ResizeStructured(numBuckets);
    }
}

} // namespace org::clod
