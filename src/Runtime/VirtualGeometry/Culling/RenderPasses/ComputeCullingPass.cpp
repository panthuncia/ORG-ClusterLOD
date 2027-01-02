#include "VirtualGeometry/Culling/RenderPasses/ComputeCullingPass.h"
#include "Render/PassBuilders.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/PassRevision.h>

#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/UploadTypes.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>

namespace org::clod {

namespace {

struct DispatchArguments {
    uint32_t x, y, z;
};

std::shared_ptr<org::Buffer> CreateWorkingBuffer(uint32_t elementCount, uint32_t elementSize, bool aliasable,
    const char* name, const char* usage)
{
    auto buffer = CreateAliasedUnmaterializedStructuredBuffer(elementCount, elementSize, true, false, false, aliasable);
    buffer->SetName(name);
    org::memory::SetResourceUsageHint(*buffer, usage);
    return buffer;
}

}

ComputeCullingPass::ComputeCullingPass(CullingPassConfig config, CullingPassResources resources)
    : m_config(std::move(config))
    , m_resources(std::move(resources))
    , m_voxelQueueTable(m_config.stablePassIdentifier, "CLod Pure Compute Voxel Raster Queue Descriptors",
        m_resources.voxelQueues.Enabled())
    , m_settingReaders(m_config)
    , m_getExpansionFactor(org::clod::CLodIntSettingGetter(m_config.isFirstPass
        ? CLodPureComputePhase2ExpansionFactorSettingName
        : CLodPureComputeReplayExpansionFactorSettingName))
{
    CreateWindCache();
    CreateFrontiers();
}

ComputeCullingPass::~ComputeCullingPass() = default;

void ComputeCullingPass::CreateWindCache()
{
    if (!m_config.isFirstPass || !m_config.UsesVirtualShadowOutput()
        || !org::clod::CLodBoolSetting(CLodDynamicWindBoundsCacheEnabledSettingName)) {
        return;
    }
    constexpr uint64_t entryStride = 48u;
    const uint64_t budgetMiB = std::min<uint32_t>(
        static_cast<uint32_t>(org::clod::CLodIntSetting(CLodDynamicWindBoundsCacheMiBSettingName)), 256u);
    m_windCache.entryCount = static_cast<uint32_t>(budgetMiB * 1024u * 1024u / entryStride);
    if (m_windCache.entryCount == 0u) return;
    m_windCache.bounds = CreateAliasedUnmaterializedRawBuffer(
        static_cast<uint64_t>(m_windCache.entryCount) * entryStride, true, false, true);
    m_windCache.bounds->SetName("CLod DynamicWind Meshlet Bounds Cache");
    org::memory::SetResourceUsageHint(*m_windCache.bounds, "DynamicWind VSM bounds cache");
}

void ComputeCullingPass::CreateFrontiers()
{
    m_listCapacities = CLodListCapacitiesFor(
        m_config.UsesVirtualShadowOutput() ? CLOD_LIST_VIEW_SHADOW : m_config.rayTracingView ? CLOD_LIST_VIEW_RAYS : CLOD_LIST_VIEW_CAMERA,
        m_config.maxVisibleClusters);
    const auto mebibytes = [&](uint32_t list, uint32_t stride) { return static_cast<double>(uint64_t{m_listCapacities.of[list]} * stride) / (1024.0 * 1024.0); };
    spdlog::info(
        "CLod pure compute frontier allocation '{}': nodes={} ({} MiB, twice) leaves={} ({} MiB) cluster runs={} ({} MiB)",
        m_config.stablePassIdentifier,
        m_listCapacities.of[CLOD_LIST_NODES], mebibytes(CLOD_LIST_NODES, CLodPureComputeNodeFrontierStrideBytes),
        m_listCapacities.of[CLOD_LIST_LEAVES], mebibytes(CLOD_LIST_LEAVES, CLodPureComputeNodeFrontierStrideBytes),
        m_listCapacities.of[CLOD_LIST_RUNS], mebibytes(CLOD_LIST_RUNS, CLodPureComputeClusterFrontierStrideBytes));

    constexpr const char* frontierUsage = "Cluster LOD pure compute frontiers";
    constexpr const char* usage = "Cluster LOD pure compute";
    const auto frontier = [&](uint32_t list, uint32_t stride, const char* name) {
        return CreateWorkingBuffer(m_listCapacities.of[list], stride, true, name, frontierUsage);
    };
    const auto scalar = [&](uint32_t size, const char* name) {
        return CreateWorkingBuffer(1u, size, false, name, usage);
    };
    auto& f = m_frontiers;
    f.currentNodes = frontier(CLOD_LIST_NODES, CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Current Node Frontier");
    f.nextNodes = frontier(CLOD_LIST_NODES, CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Next Node Frontier");
    f.leaves = frontier(CLOD_LIST_LEAVES, CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Leaf Frontier");
    f.clusters = frontier(CLOD_LIST_RUNS, CLodPureComputeClusterFrontierStrideBytes, "CLod Pure Compute Cluster Frontier");
    f.currentNodeCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Current Node Counter");
    f.nextNodeCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Next Node Counter");
    f.leafCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Leaf Counter");
    f.clusterCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Cluster Counter");
    f.nodeDispatchArgs = scalar(sizeof(DispatchArguments), "CLod Pure Compute Node Dispatch Args");
    f.leafDispatchArgs = scalar(sizeof(DispatchArguments), "CLod Pure Compute Leaf Dispatch Args");
    f.clusterDispatchArgs = scalar(sizeof(DispatchArguments), "CLod Pure Compute Cluster Dispatch Args");
    if (m_voxelQueueTable.Enabled()) {
        f.voxelLeaves = frontier(CLOD_LIST_VOXEL_LEAVES, CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Skinned Voxel Leaves");
        f.voxelLeafCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Skinned Voxel Leaf Counter");
    }
}

ComputeCullingPrograms ComputeCullingPass::DeclarePrograms() const
{
    const std::wstring voxelTableDefine = m_voxelQueueTable.ShaderDefine();
    std::vector<org::modules::PipelineShaderDefine> defines = {
        { L"CLOD_WG_ENABLE_SW_CLASSIFICATION", m_config.UsesSWClassification() ? L"1" : L"0" },
        { L"CLOD_WG_ENABLE_SW_NODE_OUTPUT", L"0" },
        { L"CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW", m_config.UsesVirtualShadowOutput() ? L"1" : L"0" },
        { L"CLOD_VSM_TWO_LAYER_COMPUTE_CULL_VERSION", m_config.UsesVirtualShadowOutput() ? L"2" : L"0" },
        { L"CLOD_WG_ENABLE_VOXEL_OUTPUT", m_voxelQueueTable.Enabled() ? L"1" : L"0" },
        { L"CLOD_COMPUTE_INCLUDE_ONLY", L"1" },
        { L"CLOD_WG_VOXEL_RASTER_QUEUE_DESCRIPTOR_BUFFER_ID", voxelTableDefine },
        { org::clod::CLodVoxelRasterWorkStrideDefine, std::to_wstring(org::clod::CLodVoxelRasterWorkStrideBytes) },
        { L"CLOD_RT_VIEW", m_config.rayTracingView ? L"1" : L"0" },
        { L"CLOD_RT_VIEW_STREAMS", m_config.rayTracingViewStreams ? L"1" : L"0" },
        { L"CLOD_RT_VIEW_PATH_TRACED", m_config.rayTracingViewPathTraced ? L"1" : L"0" },
        { L"CLOD_SKIP_RT_COVERED", m_config.skipRayTracingCoveredDraws ? L"1" : L"0" },
        { L"CLOD_UNIFIED_RT", m_config.unifiedRayTracing ? L"1" : L"0" },
        { L"CLOD_FORCE_VIEW_BRANCH", GetClusterLODForcedViewBranch() == 1u ? L"1" : GetClusterLODForcedViewBranch() == 2u ? L"2" : L"0" },
    };
    org::clod::AppendMaterialRouteDefines(defines, m_config);
    auto leafDefines = defines;
    leafDefines.push_back({ L"CLOD_PC_LEAF_ONLY", L"1" });

    auto& service = org::clod::CLodPipelineService();
    const auto culling = [&](const wchar_t* entry, const std::vector<org::modules::PipelineShaderDefine>& programDefines, const char* name) {
        return service.DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/computeCulling.hlsl", entry, name, programDefines));
    };
    ComputeCullingPrograms p;
    p.clearCounter = service.DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
        L"ClearUintStructuredBufferCSMain", "HierarchicalDispatchCulling.ClearUint"));
    p.createRasterBucketCommand = service.DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
        L"CreateRasterBucketsHistogramCommandCSMain", "HierarchicalDispatchCulling.CreateRasterBucketsHistogramCommand"));
    p.buildDispatchArgs = culling(L"BuildPureComputeDispatchArgsCS", defines, "CLod.PureCompute.BuildDispatchArgs");
    p.clearTraversalCounters = culling(L"ClearPureComputeTraversalCountersCS", defines, "CLod.PureCompute.ClearTraversalCounters");
    p.buildReplayDispatchArgs = culling(L"BuildPureComputeReplayDispatchArgsCS", defines, "CLod.PureCompute.BuildReplayDispatchArgs");
    p.beginLevel = culling(L"BeginPureComputeLevelCS", defines, "CLod.PureCompute.BeginLevel");
    p.noteUnfinished = culling(L"NotePureComputeUnfinishedCS", defines, "CLod.PureCompute.NoteUnfinished");
    p.objectCull = culling(L"PureComputeObjectCullCS", defines, "CLod.PureCompute.ObjectCull");
    p.seedReplayNodes = culling(L"SeedPureComputeReplayNodesCS", defines, "CLod.PureCompute.SeedReplayNodes");
    p.seedReplayClusters = culling(L"SeedPureComputeReplayClustersCS", defines, "CLod.PureCompute.SeedReplayClusters");
    p.traverseNodes = culling(L"PureComputeTraverseFrontierCS", defines, "CLod.PureCompute.Traverse");
    p.traverseLeaves = culling(L"PureComputeTraverseFrontierCS", leafDefines, "CLod.PureCompute.Leaf");
    if (m_voxelQueueTable.Enabled()) {
        auto voxelLeafDefines = defines;
        voxelLeafDefines.push_back({ L"CLOD_PC_VOXEL_LEAF_ONLY", L"1" });
        p.expandVoxelLeaves = culling(L"ExpandPureComputeVoxelLeavesCS", voxelLeafDefines, "CLod.PureCompute.ExpandVoxelLeaves");
        p.skinnedVoxelClusters = culling(L"PureComputeSkinnedVoxelClustersCS", voxelLeafDefines, "CLod.PureCompute.SkinnedVoxelClusters");
    }
    p.cullClusters = culling(L"PureComputeDenseClusterWorkCS", defines, "CLod.PureCompute.DenseClusterCull");
    p.dispatchSignature = service.DeclareCommandSignature(org::modules::RawDispatchCommandSignature());
    return p;
}

// Traversal emits voxel work; nothing else may read the voxel table. Checked against each device's build once: builds land
// before the pass is first prepared on a device, and a rebuild may not change a shader's resource interface.
void ComputeCullingPass::ValidatePrograms(const ComputeCullingPrograms& p, org::BackendInstanceId device) const
{
    const auto* identity = p.objectCull.PayloadFor(device).get();
    if (m_validatedPrograms.load(std::memory_order_acquire) == identity) return;
    const auto slots = [&](const org::modules::ModulePipeline& pipeline) -> const org::PipelineResources& {
        const auto payload = pipeline.PayloadFor(device);
        if (!payload || !payload->pso) throw std::logic_error("Compute culling prepared before its pipelines were built");
        return payload->pipelineResources;
    };
    const bool voxels = m_voxelQueueTable.Enabled();
    m_voxelQueueTable.ValidateInterface(slots(p.objectCull), false, "object-cull");
    m_voxelQueueTable.ValidateInterface(slots(p.traverseNodes), voxels, "traverse");
    m_voxelQueueTable.ValidateInterface(slots(p.traverseLeaves), voxels, "leaf");
    if (voxels) m_voxelQueueTable.ValidateInterface(slots(p.expandVoxelLeaves), false, "expand-voxel-leaves");
    if (voxels) m_voxelQueueTable.ValidateInterface(slots(p.skinnedVoxelClusters), true, "skinned-voxel-clusters");
    m_voxelQueueTable.ValidateInterface(slots(p.cullClusters), false, "dense-cluster");
    m_validatedPrograms.store(identity, std::memory_order_release);
}

org::clod::CullingUploader ComputeCullingPass::Uploader() const
{
    return [this](const void* data, size_t size, const std::shared_ptr<org::Buffer>& target) {
        UploadBufferData(data, size, org::runtime::UploadTarget::FromShared(target), 0);
    };
}

ComputeCullingShadowViews ComputeCullingPass::DeclareVirtualShadow(org::PassBuilder& builder) const
{
    const auto& shadow = m_resources.virtualShadow;
#if CLOD_WITH_VIRTUAL_SHADOWS
    builder.ShaderResource(
        org::vsm::res::ClipmapInfo,
        org::vsm::res::PhysicalPageInfo,
        org::vsm::res::SliceCameras,
        org::vsm::res::ViewSlices);
#endif
    ComputeCullingShadowViews views;
    const auto srv = [&](const auto& resource, org::DeclaredViewToken& token) {
        if (resource) token = builder.ShaderResource(resource).View();
    };
    const auto uav = [&](const auto& resource, org::DeclaredViewToken& token) {
        if (resource) token = builder.UnorderedAccess(resource).View();
    };
    srv(shadow.dirtyPageHierarchy, views.dirtyPageHierarchy);
    srv(shadow.invalidatedInstancesBitset, views.invalidatedInstancesBitset);
    srv(shadow.invalidationCount, views.invalidationCount);
    uav(shadow.predictiveInvalidationCandidates, views.predictiveInvalidationCandidates);
    uav(shadow.predictiveInvalidationCandidateCount, views.predictiveInvalidationCandidateCount);
    uav(shadow.pageTable, views.pageTable);
    uav(shadow.staticPhysicalPages, views.staticPhysicalPages);
    uav(shadow.dynamicPhysicalPages, views.dynamicPhysicalPages);
    srv(shadow.activeBlockMetadata, views.activeBlockMetadata);
    srv(shadow.receiverSubpageMask, views.receiverSubpageMask);
    srv(shadow.dynamicActiveBlockMetadata, views.dynamicActiveBlockMetadata);
    return views;
}

ComputeCullingBindings ComputeCullingPass::Declare(org::PassBuilder& builder)
{
    // A new graph's first declaration: from the views its build started with, as the first Update will see them.
    if (const auto seed = org::clod::ReadCLodBuildSeed()) (void)UpdateViewTables(*seed);
    const org::ResourceState computeReadState{
        rhi::ResourceAccessType::ShaderResource,
        rhi::ResourceLayout::ShaderResource,
        rhi::ResourceSyncState::ComputeShading
    };
    const org::ResourceState indirectState{
        rhi::ResourceAccessType::IndirectArgument,
        rhi::ResourceLayout::GenericRead,
        rhi::ResourceSyncState::ExecuteIndirect
    };
    const auto& outputs = m_resources.outputs;
    const auto& replay = m_resources.occlusionReplay;
    const auto& f = m_frontiers;

    ComputeCullingBindings bindings{};
    bindings.programs = DeclarePrograms();
    m_programs = bindings.programs;
    bindings.maxVisibleClusters = m_config.maxVisibleClusters;
    bindings.listCapacities = m_listCapacities;
    bindings.isFirstPass = m_config.isFirstPass;
    bindings.perViewDepthOcclusion = m_config.UsesPerViewDepthOcclusion();
    bindings.rtCoarseCut = m_config.rtCoarseCutDescriptor;
    if (m_config.rtCoarseCut) builder.UnorderedAccess(m_config.rtCoarseCut); // Persistent: its own descriptor is the one bound.
    const auto uav = [&](const auto& resource) { return builder.UnorderedAccess(resource).View(); };
    bindings.visibleClusters = uav(outputs.visibleClusters);
    bindings.visibleClusterTransformIndices = uav(outputs.visibleClusterTransformIndices);
    bindings.visibleClustersCounter = uav(outputs.visibleClustersCounter);
    if (m_config.rtVisibleClusters) {
        bindings.rtVisibleClusters = uav(m_config.rtVisibleClusters);
        bindings.rtVisibleClusterTransformIndices = uav(m_config.rtVisibleClusterTransformIndices);
        bindings.rtVisibleClustersCounter = uav(m_config.rtVisibleClustersCounter);
        bindings.rtVisibleClusterCapacity = m_config.rtVisibleClusterCapacity;
    }
    bindings.rasterBucketHistogramCommand = uav(outputs.rasterBucketHistogramCommand);
    bindings.telemetry = uav(m_resources.telemetry);
    bindings.replay = uav(replay.replay);
    bindings.replayState = uav(replay.state);
    auto& fv = bindings.frontiers;
    fv.currentNodes = uav(f.currentNodes);
    fv.nextNodes = uav(f.nextNodes);
    fv.leaves = uav(f.leaves);
    fv.clusters = uav(f.clusters);
    fv.currentNodeCounter = uav(f.currentNodeCounter);
    fv.nextNodeCounter = uav(f.nextNodeCounter);
    fv.leafCounter = uav(f.leafCounter);
    fv.clusterCounter = uav(f.clusterCounter);
    fv.nodeDispatchArgs = uav(f.nodeDispatchArgs);
    fv.leafDispatchArgs = uav(f.leafDispatchArgs);
    fv.clusterDispatchArgs = uav(f.clusterDispatchArgs);
    if (f.voxelLeaves) {
        fv.voxelLeaves = uav(f.voxelLeaves);
        fv.voxelLeafCounter = uav(f.voxelLeafCounter);
    }
    builder.UnorderedAccess(
        org::clod::res::StreamingLoadRequestKeys,
        org::clod::res::StreamingLoadRequests,
        org::clod::res::StreamingLoadCounter,
        org::clod::res::StreamingUsedPageBits);
    builder.ShaderResource(
        org::clod::res::MeshTemplates,
        org::clod::res::MeshMetadata,
        org::clod::res::CutGroups,
        org::clod::res::RootPages,
        org::clod::in::view::Cameras);
    org::clod::DeclareCLodSceneImports(builder);
    org::clod::DeclareCLodDeformationImports(builder);
    org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialRaster });
    org::clod::DeclareCullingWorkloadInputs(builder, m_config);
    org::clod::DeclareLateList(builder, m_config);
    builder.InternalTransition(outputs.visibleClustersCounter, computeReadState);
    builder.InternalTransition(replay.state, computeReadState);
    builder.InternalTransition(f.currentNodes, computeReadState);
    builder.InternalTransition(f.currentNodeCounter, computeReadState);
    builder.InternalTransition(f.leaves, computeReadState);
    builder.InternalTransition(f.leafCounter, computeReadState);

    if (m_voxelQueueTable.Enabled()) {
        const auto& voxels = m_resources.voxelQueues;
        bindings.voxelQueues = std::array{
            builder.UnorderedAccess(voxels.rigidWork).View(),
            builder.UnorderedAccess(voxels.rigidWorkCounter).View(),
            builder.UnorderedAccess(voxels.skinnedWork).View(),
            builder.UnorderedAccess(voxels.skinnedWorkCounter).View()};
        builder.ShaderResource(m_voxelQueueTable.Id().c_str());
    }

    // The traversal buffers leave in the states a traversal frame leaves them in, whether or not any level ran. These
    // are end states only: the graph moves the buffers there either way. So the declaration doesn't change when
    // streamed geometry first has traversal levels.
    builder.InternalTransition(f.nodeDispatchArgs, indirectState)
        .InternalTransition(f.leafDispatchArgs, indirectState)
        .InternalTransition(f.clusterDispatchArgs, indirectState);
    builder.InternalTransition(f.nextNodes, computeReadState)
        .InternalTransition(f.nextNodeCounter, computeReadState);

    if (m_config.UsesSWClassification() && outputs.swVisibleClustersCounter) {
        bindings.swVisibleClustersCounter = uav(outputs.swVisibleClustersCounter);
    }
    if (m_resources.pagePoolSlabs) {
        builder.ShaderResource(org::modules::ResourceGroupResolver(m_resources.pagePoolSlabs));
    }
    // The bounds cache needs the host's wind membership (CLodIn::Deformation::WindSkeletonMembership, which a host binds while a wind cache is on).
    const std::string_view windMembership = org::clod::in::deformation::WindSkeletonMembership;
    if (m_windCache.bounds && !windMembership.empty()) {
        bindings.windBounds = uav(m_windCache.bounds);
        // This read both enforces SimulateInstancesPhase2 -> shadow traversal
        // ordering and limits caching to placements accepted by DynamicWind.
        bindings.windMembership = builder.ShaderResource(windMembership).View();
    }
    if (m_config.UsesVirtualShadowOutput()) {
        bindings.shadow = DeclareVirtualShadow(builder);
    }
    if (m_config.UsesPerViewDepthOcclusion()) {
        m_viewDepthLayout.Declare(builder);
        bindings.viewDepthLayout = m_viewDepthLayout.Layout();
    }
    m_viewRasterInfoLayout.Declare(builder);
    bindings.viewRasterInfoLayout = m_viewRasterInfoLayout.Declaration();
    if (!m_config.isFirstPass) {
        if (m_resources.phase1Counters.visibleClustersCounter)
            bindings.phase1VisibleClustersCounter =
                builder.ShaderResource(m_resources.phase1Counters.visibleClustersCounter).View();
        if (m_resources.phase1Counters.swVisibleClustersCounter)
            bindings.phase1SwVisibleClustersCounter =
                builder.ShaderResource(m_resources.phase1Counters.swVisibleClustersCounter).View();
    }

    builder.ConstantBuffer(org::clod::res::Frame);
    return bindings;
}

ComputeCullingFrame ComputeCullingPass::Prepare(
    const ComputeCullingBindings& declared, const org::PassPrepareContext& preparation) const
{
    const auto hostFrame = org::clod::ReadCLodFrame(preparation.preparationData);
    if (!hostFrame || !preparation.bindings) return {};
    ValidatePrograms(declared.programs, preparation.backendInstance);

    if (declared.voxelQueues) {
        const auto& queues = *declared.voxelQueues;
        const auto view = [&](org::DeclaredViewToken token) { return preparation.Resolve(token).index; };
        CLodVoxelRasterQueueDescriptors descriptors{};
        descriptors.rigidWorkRecordsUAVDescriptorIndex = view(queues[0]);
        descriptors.rigidWorkRecordCounterUAVDescriptorIndex = view(queues[1]);
        descriptors.skinnedWorkRecordsUAVDescriptorIndex = view(queues[2]);
        descriptors.skinnedWorkRecordCounterUAVDescriptorIndex = view(queues[3]);
        m_voxelQueueTable.Upload(descriptors, Uploader());
    }

    ComputeCullingFrame frame;
    frame.active = true;
    frame.settings = m_taken.settings;
    frame.cullingFlags = m_taken.cullingFlags;
    frame.traversalDepth = m_traversalDepth;
    frame.expansionFactor = m_taken.expansionFactor;
    frame.rasterBucketCount = m_taken.rasterBucketCount;
    frame.viewRasterInfoTable =
        m_viewRasterInfoLayout.Publish(preparation, m_viewRasterInfoTable, declared.viewRasterInfoLayout);
    if (m_config.UsesPerViewDepthOcclusion())
        frame.viewDepthTable =
            m_viewDepthLayout.Publish(preparation, m_viewDepthTable, declared.viewDepthLayout);
    frame.windEntryCount = m_windCache.entryCount;
    frame.windGeneration = m_windCache.generation;
    if (m_windCache.bounds && m_windCache.generation == 1u) {
        spdlog::info("CLod DynamicWind bounds cache bindings: entries={} cacheDescriptor={} membershipDescriptor={}",
            m_windCache.entryCount,
            preparation.Resolve(declared.windBounds).index,
            preparation.Resolve(declared.windMembership).index);
    }
    frame.publication = hostFrame->hostPublication;
    if (m_config.isFirstPass) {
        // Only the views these bindings' declaration can serve: a newer one may still be building on a worker.
        std::vector<org::clod::CLodViewInput> admitted;
        for (const auto& view : hostFrame->views)
            if (m_viewRasterInfoLayout.Admits(declared.viewRasterInfoLayout, view.cameraBufferIndex)) admitted.push_back(view);
        frame.workloads = org::clod::PrepareCLodCullingWorkloads(admitted, hostFrame->scene.get(),
            m_config.renderPhase, m_config.clodOnlyWorkloads, m_config.useShadowCascadeViews,
            m_config.rasterOutputKind, kComputeCullingObjectThreadsPerGroup, "ComputeCullingPass",
            m_config.latePhase.Empty() ? nullptr : &m_config.latePhase);
        org::clod::CLodSetGauge("CLod.Culling.GraphWorkloadRecords.Dispatch",
            static_cast<std::int64_t>(frame.workloads.size()));
    }
    return frame;
}

void ComputeCullingPass::TakeFrameValues(const org::UpdateExecutionContext& execution)
{
    m_taken = {};
    // The published traversal depth is a value of the frame, not of the pass's declarations: taken here rather than in Update,
    // so a recording made ahead (staged, M6 step 9) names the depth its frame publishes.
    const auto frame = org::clod::ReadCLodFrame(execution.hostData);
    if (!frame) return;
    UpdateTraversalDepth(*frame);
    // A staged recording's frame (CLodFrame::stagedRun), whose Update does not run: the view tables as its Update would
    // take them (which views have depth history differs between a new graph's first run and the later ones). Then the
    // preparation declares again only if they changed, as in a frame.
    if (frame->stagedRun != org::clod::kCLodNotStaged) m_declaredResourcesChanged = UpdateViewTables(*frame);
    m_taken.hasContext = true;
    const auto& shadow = m_resources.virtualShadow;
    m_taken.settings = org::clod::ReadCullingSettings(m_settingReaders,
        shadow.receiverSubpageMask ? shadow.receiverSubpageMode : CLodReceiverSubpageModeOff);
    m_taken.cullingFlags = org::clod::BuildCullingFlags(m_config, m_taken.settings);
    m_taken.expansionFactor = CLodNormalizePureComputePhase2ExpansionFactor(static_cast<uint32_t>(m_getExpansionFactor()));
    m_taken.rasterBucketCount = frame->rasterBucketCount;
    if (!m_config.isFirstPass) return;
    // PrepareCLodCullingWorkloads reads the published indirect workloads for the views it admits (each view's id, slot and kind).
    m_taken.indirectWorkloads = frame->drawListIdentity;
    std::vector<uint64_t> views;
    for (const auto& view : frame->views) {
        views.push_back(view.id);
        views.push_back(view.cameraBufferIndex | (uint64_t{view.IsPrimary()} << 32) | (uint64_t{view.IsShadow()} << 33)
            | (uint64_t{view.IsCascade()} << 34) | (uint64_t{view.hostLightType} << 40));
    }
    std::vector<uint64_t> hashed;
    org::modules::AppendRevisionRows(hashed, views.data(), views.size());
    m_taken.viewsHash = hashed[0] ^ (hashed[1] << 48);
}

void ComputeCullingPass::Revision(std::vector<uint64_t>& out) const
{
    out.push_back(m_taken.hasContext ? 1u : 0u);
    if (!m_taken.hasContext) return;
    if (m_programs) {
        const auto& programs = *m_programs;
        for (const auto* pipeline : {&programs.clearCounter, &programs.createRasterBucketCommand, &programs.buildDispatchArgs,
                 &programs.buildReplayDispatchArgs, &programs.clearTraversalCounters,
                 &programs.objectCull, &programs.seedReplayNodes, &programs.seedReplayClusters, &programs.traverseNodes,
                 &programs.traverseLeaves, &programs.cullClusters, &programs.noteUnfinished})
            org::modules::AppendPipelineRevision(out, *pipeline);
        org::modules::AppendPipelineRevision(out, programs.beginLevel);
        if (m_voxelQueueTable.Enabled()) {
            org::modules::AppendPipelineRevision(out, programs.expandVoxelLeaves);
            org::modules::AppendPipelineRevision(out, programs.skinnedVoxelClusters);
        }
    }
    const auto& s = m_taken.settings;
    out.push_back((s.telemetry ? 1u : 0u) |(s.predictiveInvalidation ? 4u : 0u)
        | (s.frustumCulling ? 8u : 0u) | (uint64_t{s.softwareRasterThreshold} << 32));
    out.push_back(s.forcedTraversalDepth | (uint64_t{s.receiverSubpageMode} << 32));
    out.push_back(m_taken.cullingFlags | (uint64_t{m_taken.expansionFactor} << 32));
    out.push_back(m_taken.rasterBucketCount | (uint64_t{m_traversalDepth} << 32));
    out.push_back(reinterpret_cast<uintptr_t>(m_taken.indirectWorkloads));
    out.push_back(m_taken.viewsHash);
    out.push_back(m_windCache.entryCount | (uint64_t{m_windCache.generation} << 32));
    m_viewRasterInfoLayout.AppendRevision(out);
    if (m_config.UsesPerViewDepthOcclusion()) m_viewDepthLayout.AppendRevision(out);
}

void ComputeCullingPass::UpdateTraversalDepth(const org::clod::CLodFrame& frame)
{
    ZoneScopedN("ComputeCullingPass::UpdateTraversalDepth");
    if (!frame.publishedTraversalDepth) org::clod::CLodAddCounter("CLod.GeometryResidency.MissingAcceptedPublication");
    const uint32_t depth = frame.publishedTraversalDepth.value_or(0u);
    org::clod::CLodSetGauge("CLod.GeometryResidency.PublishedDepth", static_cast<std::int64_t>(depth));
    org::clod::CLodSetGauge("CLod.GeometryResidency.SelectedDepth", static_cast<std::int64_t>(depth));
    m_traversalDepth = depth;
}

bool ComputeCullingPass::UpdateViewTables(const org::clod::CLodFrame& frame)
{
    const auto& views = frame.views;
    bool changed = m_viewRasterInfoLayout.Update(
        views, frame.viewCameraBufferSize, m_config.rasterOutputKind, false);
    if (m_config.UsesPerViewDepthOcclusion())
        changed |= m_viewDepthLayout.Update(views, m_config.isFirstPass);
    return changed;
}

void ComputeCullingPass::Update(const org::UpdateExecutionContext& executionContext)
{
    ZoneScopedN("ComputeCullingPass::Update");

    const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
    if (!frame) {
        return;
    }
    const auto upload = Uploader();
    // This is a logical-frame cache tag, not a recording side effect. Advance
    // it on the preparation owner so delayed/concurrent recording consumes the
    // generation captured for that frame and never mutates pass state.
    if (m_windCache.bounds) {
        ++m_windCache.generation;
        if (m_windCache.generation == 0u || m_windCache.generation >= 0x7FFFFFFFu) {
            m_windCache.generation = 1u;
        }
    }

    m_declaredResourcesChanged = UpdateViewTables(*frame);

    org::clod::ResetCullingCounter(m_resources.outputs.visibleClustersCounter, upload);
    if (m_config.rtVisibleClustersCounter) {
        org::clod::ResetCullingCounter(m_config.rtVisibleClustersCounter, upload);
    }
    if (m_resources.outputs.swVisibleClustersCounter) {
        org::clod::ResetCullingCounter(m_resources.outputs.swVisibleClustersCounter, upload);
    }

    auto& f = m_frontiers;
    if (!m_listsSized) {
        ZoneScopedN("ComputeCullingPass::ResizeFrontiers");
        m_listsSized = true;
        for (const auto& nodes : {f.currentNodes, f.nextNodes}) nodes->ResizeStructured(m_listCapacities.of[CLOD_LIST_NODES]);
        f.leaves->ResizeStructured(m_listCapacities.of[CLOD_LIST_LEAVES]);
        f.clusters->ResizeStructured(m_listCapacities.of[CLOD_LIST_RUNS]);
        if (f.voxelLeaves) f.voxelLeaves->ResizeStructured(m_listCapacities.of[CLOD_LIST_VOXEL_LEAVES]);
        for (const auto& scalar : {f.currentNodeCounter, f.nextNodeCounter, f.leafCounter,
                 f.clusterCounter, f.nodeDispatchArgs, f.leafDispatchArgs, f.clusterDispatchArgs})
            scalar->ResizeStructured(1u);
    }
    for (const auto& counter : {f.currentNodeCounter, f.nextNodeCounter, f.leafCounter,
             f.clusterCounter})
        org::clod::ResetCullingCounter(counter, upload);
    if (f.voxelLeafCounter) org::clod::ResetCullingCounter(f.voxelLeafCounter, upload);

    // Phase 2 continues from phase 1's replay state and telemetry.
    if (!m_config.isFirstPass) {
        return;
    }
    org::clod::ResetOcclusionReplayState(m_resources.occlusionReplay.state, upload);
    if (m_config.WritesLateList()) org::clod::ResetCullingCounter(m_config.lateClustersCounter, upload);
    if (IsCLodWorkGraphTelemetryEnabled()) {
        org::clod::ResetCullingTelemetry(m_resources.telemetry, m_zeroTelemetryScratch, upload);
    }
}

std::shared_ptr<org::Resource> ComputeCullingPass::ProvideResource(org::ResourceIdentifier const& key)
{
    if (m_voxelQueueTable.Enabled() && key == m_voxelQueueTable.Id()) return m_voxelQueueTable.Buffer();
    return nullptr;
}

std::vector<org::ResourceIdentifier> ComputeCullingPass::GetSupportedKeys()
{
    if (!m_voxelQueueTable.Enabled()) return {};
    return {org::ResourceIdentifier{m_voxelQueueTable.Id()}};
}

} // namespace org::clod
