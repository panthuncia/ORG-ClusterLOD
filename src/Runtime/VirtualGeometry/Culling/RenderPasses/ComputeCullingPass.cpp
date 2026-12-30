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
#include <ORGClusterLOD/RootConstants/clodWalkCompareRootConstants.h>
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
    if (m_walkMode == CLodWalkMode::Compare || (m_walkMode == CLodWalkMode::Split && m_config.rtVisibleClusters))
        m_comparison = std::make_unique<CLodWalkComparison>(m_config.stablePassIdentifier);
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
    const uint32_t capacity = std::max(1u, m_config.maxVisibleClusters);
    spdlog::info(
        "CLod pure compute frontier allocation '{}': capacity={} nodeFrontier={} MiB each clusterFrontier={} MiB",
        m_config.stablePassIdentifier,
        capacity,
        static_cast<double>(uint64_t{capacity} * CLodPureComputeNodeFrontierStrideBytes) / (1024.0 * 1024.0),
        static_cast<double>(uint64_t{capacity} * CLodPureComputeClusterFrontierStrideBytes) / (1024.0 * 1024.0));

    constexpr const char* frontierUsage = "Cluster LOD pure compute frontiers";
    constexpr const char* usage = "Cluster LOD pure compute";
    const auto frontier = [&](uint32_t stride, const char* name) {
        return CreateWorkingBuffer(capacity, stride, true, name, frontierUsage);
    };
    const auto scalar = [&](uint32_t size, const char* name) {
        return CreateWorkingBuffer(1u, size, false, name, usage);
    };
    auto& f = m_frontiers;
    f.currentNodes = frontier(CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Current Node Frontier");
    f.nextNodes = frontier(CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Next Node Frontier");
    f.currentLeaves = frontier(CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Current Leaf Frontier");
    f.nextLeaves = frontier(CLodPureComputeNodeFrontierStrideBytes, "CLod Pure Compute Next Leaf Frontier");
    f.clusters = frontier(CLodPureComputeClusterFrontierStrideBytes, "CLod Pure Compute Cluster Frontier");
    f.currentNodeCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Current Node Counter");
    f.nextNodeCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Next Node Counter");
    f.currentLeafCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Current Leaf Counter");
    f.nextLeafCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Next Leaf Counter");
    f.clusterCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Cluster Counter");
    f.nodeDispatchArgs = scalar(sizeof(DispatchArguments), "CLod Pure Compute Node Dispatch Args");
    f.leafDispatchArgs = scalar(sizeof(DispatchArguments), "CLod Pure Compute Leaf Dispatch Args");
    f.clusterDispatchArgs = scalar(sizeof(DispatchArguments), "CLod Pure Compute Cluster Dispatch Args");
    if (m_voxelQueueTable.Enabled()) {
        f.voxelLeaves = CreateWorkingBuffer(CLOD_PC_VOXEL_LEAF_CAPACITY, CLodPureComputeNodeFrontierStrideBytes, true,
            "CLod Pure Compute Skinned Voxel Leaves", frontierUsage);
        f.voxelLeafCounter = scalar(sizeof(uint32_t), "CLod Pure Compute Skinned Voxel Leaf Counter");
    }
}

ComputeCullingPrograms ComputeCullingPass::DeclarePrograms(CLodWalk walk) const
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
        { L"CLOD_RT_VIEW", m_config.rayTracingView ? L"1" : L"0" },
        { L"CLOD_RT_VIEW_STREAMS", m_config.rayTracingViewStreams ? L"1" : L"0" },
        { L"CLOD_RT_VIEW_PATH_TRACED", m_config.rayTracingViewPathTraced ? L"1" : L"0" },
        { L"CLOD_SKIP_RT_COVERED", m_config.skipRayTracingCoveredDraws ? L"1" : L"0" },
        { L"CLOD_UNIFIED_RT", m_config.unifiedRayTracing ? L"1" : L"0" },
        { L"CLOD_PAGE_WALK", walk == CLodWalk::Pages ? L"1" : L"0" },
        { L"CLOD_FORCE_VIEW_BRANCH", GetClusterLODForcedViewBranch() == 1u ? L"1" : GetClusterLODForcedViewBranch() == 2u ? L"2" : L"0" },
    };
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
    p.buildDualDispatchArgs = culling(L"BuildPureComputeDualDispatchArgsCS", defines, "CLod.PureCompute.BuildDualDispatchArgs");
    p.clearTraversalCounters = culling(L"ClearPureComputeTraversalCountersCS", defines, "CLod.PureCompute.ClearTraversalCounters");
    p.buildReplayDispatchArgs = culling(L"BuildPureComputeReplayDispatchArgsCS", defines, "CLod.PureCompute.BuildReplayDispatchArgs");
    p.objectCull = culling(L"PureComputeObjectCullCS", defines, "CLod.PureCompute.ObjectCull");
    p.seedReplayNodes = culling(L"SeedPureComputeReplayNodesCS", defines, "CLod.PureCompute.SeedReplayNodes");
    p.seedReplayClusters = culling(L"SeedPureComputeReplayClustersCS", defines, "CLod.PureCompute.SeedReplayClusters");
    p.traverseNodes = culling(L"PureComputeTraverseFrontierCS", defines, "CLod.PureCompute.Traverse");
    p.traverseLeaves = culling(L"PureComputeTraverseFrontierCS", leafDefines, "CLod.PureCompute.Leaf");
    if (m_voxelQueueTable.Enabled()) {
        auto voxelLeafDefines = defines;
        voxelLeafDefines.push_back({ L"CLOD_PC_VOXEL_LEAF_ONLY", L"1" });
        p.skinnedVoxelLeaves = culling(L"PureComputeSkinnedVoxelLeavesCS", voxelLeafDefines, "CLod.PureCompute.SkinnedVoxelLeaf");
    }
    p.cullClusters = culling(L"PureComputeDenseClusterWorkCS", defines, "CLod.PureCompute.DenseClusterCull");
    p.dispatchSignature = service.DeclareCommandSignature(org::modules::RawDispatchCommandSignature());
    return p;
}

// Traversal emits voxel work; nothing else may read the voxel table. Checked against each device's build once: builds land
// before the pass is first prepared on a device, and a rebuild may not change a shader's resource interface.
void ComputeCullingPass::ValidatePrograms(CLodWalk walk, const ComputeCullingPrograms& p, org::BackendInstanceId device) const
{
    auto& validated = m_validatedPrograms[static_cast<size_t>(walk)];
    const auto* identity = p.objectCull.PayloadFor(device).get();
    if (validated.load(std::memory_order_acquire) == identity) return;
    const auto slots = [&](const org::modules::ModulePipeline& pipeline) -> const org::PipelineResources& {
        const auto payload = pipeline.PayloadFor(device);
        if (!payload || !payload->pso) throw std::logic_error("Compute culling prepared before its pipelines were built");
        return payload->pipelineResources;
    };
    const bool voxels = m_voxelQueueTable.Enabled();
    m_voxelQueueTable.ValidateInterface(slots(p.objectCull), false, "object-cull");
    m_voxelQueueTable.ValidateInterface(slots(p.traverseNodes), voxels, "traverse");
    m_voxelQueueTable.ValidateInterface(slots(p.traverseLeaves), voxels, "leaf");
    if (voxels) m_voxelQueueTable.ValidateInterface(slots(p.skinnedVoxelLeaves), true, "skinned-voxel-leaf");
    m_voxelQueueTable.ValidateInterface(slots(p.cullClusters), false, "dense-cluster");
    validated.store(identity, std::memory_order_release);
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
    if (m_walkMode != CLodWalkMode::Tables)
        bindings.programs[static_cast<size_t>(CLodWalk::Pages)] = DeclarePrograms(CLodWalk::Pages);
    if (m_walkMode != CLodWalkMode::Pages && m_walkMode != CLodWalkMode::Split)
        bindings.programs[static_cast<size_t>(CLodWalk::Tables)] = DeclarePrograms(CLodWalk::Tables);
    m_programs = bindings.programs;
    bindings.maxVisibleClusters = m_config.maxVisibleClusters;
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
    if (m_comparison) {
        const auto program = [](const wchar_t* entry, const char* name) {
            return org::clod::CLodPipelineService().DeclarePipeline(
                org::modules::ComputePipeline(L"CLodShaders/clodWalkCompare.hlsl", entry, name));
        };
        bindings.comparison = ComputeCullingComparison{
            .hash = program(L"HashCSMain", "CLod.WalkCompare.Hash"),
            .diff = program(L"DiffCSMain", "CLod.WalkCompare.Diff"),
            .finish = program(L"FinishCSMain", "CLod.WalkCompare.Finish"),
            .replay = uav(m_resources.comparedReplay.replay),
            .replayState = uav(m_resources.comparedReplay.state),
            .table = uav(m_comparison->Table()),
            .samples = uav(m_comparison->Samples()),
            .result = uav(m_comparison->Result()),
        };
    }
    auto& fv = bindings.frontiers;
    fv.currentNodes = uav(f.currentNodes);
    fv.nextNodes = uav(f.nextNodes);
    fv.currentLeaves = uav(f.currentLeaves);
    fv.nextLeaves = uav(f.nextLeaves);
    fv.clusters = uav(f.clusters);
    fv.currentNodeCounter = uav(f.currentNodeCounter);
    fv.nextNodeCounter = uav(f.nextNodeCounter);
    fv.currentLeafCounter = uav(f.currentLeafCounter);
    fv.nextLeafCounter = uav(f.nextLeafCounter);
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
        org::clod::res::StreamingTouchedGroupsBits);
    builder.ShaderResource(
        org::clod::res::MeshTemplates,
        org::clod::res::Groups,
        org::clod::res::Segments,
        org::clod::res::Nodes,
        org::clod::res::NodeSkinningInfos,
        org::clod::res::NodeBoneIndices,
        org::clod::res::AssemblyInstances,
        org::clod::res::AssemblyTransforms,
        org::clod::res::AssemblyBoneRemapIndices,
        org::clod::res::StreamingNonResidentBits,
        org::clod::res::MeshMetadata,
        org::clod::res::RootPages,
        org::clod::res::LevelInfos,
        org::clod::res::GroupPageMap,
        org::clod::res::StreamingRuntimeState,
        org::clod::in::view::Cameras,
        org::clod::res::AssemblyPlacements,
        org::clod::res::LinkTargets);
    org::clod::DeclareCLodSceneImports(builder);
    org::clod::DeclareCLodDeformationImports(builder);
    org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialRaster });
    org::clod::DeclareCullingWorkloadInputs(builder, m_config);
    builder.InternalTransition(outputs.visibleClustersCounter, computeReadState);
    builder.InternalTransition(replay.state, computeReadState);
    builder.InternalTransition(f.currentNodes, computeReadState);
    builder.InternalTransition(f.currentNodeCounter, computeReadState);
    builder.InternalTransition(f.currentLeaves, computeReadState);
    builder.InternalTransition(f.currentLeafCounter, computeReadState);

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
        .InternalTransition(f.nextNodeCounter, computeReadState)
        .InternalTransition(f.nextLeaves, computeReadState)
        .InternalTransition(f.nextLeafCounter, computeReadState);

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
    for (const CLodWalk walk : {CLodWalk::Pages, CLodWalk::Tables})
        if (const auto& programs = declared.programs[static_cast<size_t>(walk)]) ValidatePrograms(walk, *programs, preparation.backendInstance);

    if (declared.voxelQueues) {
        const auto& queues = *declared.voxelQueues;
        const auto view = [&](org::DeclaredViewToken token) { return preparation.Resolve(token).index; };
        CLodVoxelRasterQueueDescriptors descriptors{};
        descriptors.rigidWorkRecordsUAVDescriptorIndex = view(queues[0]);
        descriptors.rigidWorkRecordCounterUAVDescriptorIndex = view(queues[1]);
        descriptors.skinnedWorkRecordsUAVDescriptorIndex = view(queues[2]);
        descriptors.skinnedWorkRecordCounterUAVDescriptorIndex = view(queues[3]);
        descriptors.workRecordCapacity = m_resources.voxelQueues.capacity;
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
    frame.walk = m_taken.walk;
    frame.nameWalk = m_walkMode == CLodWalkMode::Alternate;
    if (declared.comparison) {
        frame.splitRaysAndRaster = m_walkMode == CLodWalkMode::Split;
        frame.comparedWalk = frame.splitRaysAndRaster ? CLodWalk::Pages : CLodWalk::Tables;
    }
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
            m_config.rayTracingOnlyPhase.Empty() ? nullptr : &m_config.rayTracingOnlyPhase);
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
    // Both phases of a frame, and everything that replays the first one's records, take the same walk.
    if (m_walkMode == CLodWalkMode::Tables ||
        (m_walkMode == CLodWalkMode::Alternate && (frame->scalars.frameNumber / kCLodWalkAlternateFrames) % 2u != 0u))
        m_taken.walk = CLodWalk::Tables;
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
    for (const auto& programs : m_programs) {
        if (!programs) continue;
        for (const auto* pipeline : {&programs->clearCounter, &programs->createRasterBucketCommand, &programs->buildDispatchArgs,
                 &programs->buildDualDispatchArgs, &programs->buildReplayDispatchArgs, &programs->clearTraversalCounters,
                 &programs->objectCull, &programs->seedReplayNodes, &programs->seedReplayClusters, &programs->traverseNodes,
                 &programs->traverseLeaves, &programs->cullClusters})
            org::modules::AppendPipelineRevision(out, *pipeline);
        if (m_voxelQueueTable.Enabled()) org::modules::AppendPipelineRevision(out, programs->skinnedVoxelLeaves);
    }
    out.push_back(static_cast<uint64_t>(m_taken.walk));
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
    if (m_comparison) {
        if (!std::exchange(m_comparisonCleared, true)) {
            const std::vector<uint32_t> zeros(CLOD_WALK_COMPARE_RESULT_WORDS, 0u);
            upload(zeros.data(), zeros.size() * sizeof(uint32_t), m_comparison->Result());
        }
        m_comparison->Update();
    }

    org::clod::ResetCullingCounter(m_resources.outputs.visibleClustersCounter, upload);
    if (m_config.rtVisibleClustersCounter) {
        org::clod::ResetCullingCounter(m_config.rtVisibleClustersCounter, upload);
    }
    if (m_resources.outputs.swVisibleClustersCounter) {
        org::clod::ResetCullingCounter(m_resources.outputs.swVisibleClustersCounter, upload);
    }

    auto& f = m_frontiers;
    const uint32_t frontierCapacity = std::max(1u, m_config.maxVisibleClusters);
    if (frontierCapacity != m_sizedFrontierCapacity) {
        ZoneScopedN("ComputeCullingPass::ResizeFrontiers");
        m_sizedFrontierCapacity = frontierCapacity;
        for (const auto& frontier : {f.currentNodes, f.nextNodes, f.currentLeaves, f.nextLeaves, f.clusters})
            frontier->ResizeStructured(frontierCapacity);
        for (const auto& scalar : {f.currentNodeCounter, f.nextNodeCounter, f.currentLeafCounter, f.nextLeafCounter,
                 f.clusterCounter, f.nodeDispatchArgs, f.leafDispatchArgs, f.clusterDispatchArgs})
            scalar->ResizeStructured(1u);
    }
    for (const auto& counter : {f.currentNodeCounter, f.nextNodeCounter, f.currentLeafCounter, f.nextLeafCounter,
             f.clusterCounter})
        org::clod::ResetCullingCounter(counter, upload);
    if (f.voxelLeafCounter) org::clod::ResetCullingCounter(f.voxelLeafCounter, upload);

    // Phase 2 continues from phase 1's replay state and telemetry.
    if (!m_config.isFirstPass) {
        return;
    }
    org::clod::ResetOcclusionReplayState(m_resources.occlusionReplay.state, upload);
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
