#include "VirtualGeometry/Culling/RenderPasses/ComputeCullingCommands.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <optional>
#include <utility>

#include <Render/Runtime/IStatisticsService.h>

#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <rhi_debug.h>
#include <ORGClusterLOD/RootConstants/clodClearUintBufferRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodCreateCommandRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodWorkGraphRootConstants.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>

namespace org::clod {

namespace {

// The traversal stages keep every shared slot they emit voxel clusters through, so their own
// outputs must not reuse one. Sharing a slot sends those writes to the wrong buffer without any error.
constexpr bool TraversalOutputsKeepSharedSlots()
{
    constexpr uint32_t outputs[] = {CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX, CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX,
        CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX, CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX, CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX,
        CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX, CLOD_PC_LEAF_OUTPUT_DESCRIPTOR_INDEX, CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX,
        CLOD_PC_VOXEL_LEAF_OUTPUT_DESCRIPTOR_INDEX, CLOD_PC_VOXEL_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX};
    constexpr uint32_t shared[] = {CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX, CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX,
        CLOD_WG_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX, CLOD_WG_HW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX,
        CLOD_WG_SW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX, CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX, CLOD_WG_VISIBLE_CLUSTERS_CAPACITY,
        CLOD_WG_RT_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX, CLOD_WG_RT_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX,
        CLOD_WG_RT_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX, CLOD_WG_RT_VISIBLE_CLUSTERS_CAPACITY,
        CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX, CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX};
    for (const uint32_t output : outputs) {
        for (const uint32_t slot : shared) {
            if (output == slot) return false;
        }
    }
    return true;
}
static_assert(TraversalOutputsKeepSharedSlots());

static_assert(
    CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS >
        CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX &&
    CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX >
        CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX &&
    CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX >
        CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX &&
    CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS !=
        CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX &&
    CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS !=
        CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX &&
    CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX !=
        CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX,
    "Object-cull-only constants must not overwrite shared CLod traversal state");

constexpr uint32_t kTraverseThreadsPerGroup = 64u;
constexpr uint32_t kReplayClusterThreadsPerGroup = 32u;
constexpr uint32_t kReplaySourceNodes = 0u;
constexpr uint32_t kReplaySourceClusters = 1u;

using RootConstants = org::modules::record::MiscConstants;
using Token = org::DeclaredViewToken;
using TokenList = std::initializer_list<Token>;

bool Declared(const Token& token) { return token.layout != nullptr; }

class ComputeCullingRecorder {
public:
    ComputeCullingRecorder(const ComputeCullingBindings& bindings, const ComputeCullingFrame& frame,
        org::PassRecordContext& context)
        : m_bindings(bindings), m_frame(frame), m_context(context), m_programs(&bindings.programs)
    {
    }

    void Record()
    {
        m_shared = SharedConstants();
        ClearFrameCounters();
        if (m_bindings.isFirstPass) SeedFromObjectCull();
        else SeedFromOcclusionReplay();
        Traverse();
        CullSkinnedVoxelLeaves();
        CreateRasterBucketCommand();
    }

private:
    // Views and commands.

    uint32_t Uav(const Token& token) { return m_context.Index(token); }
    uint32_t Uav(const Token& token, uint32_t variant)
    {
        return m_context.Index(token.Resource(), org::UavView{variant});
    }
    // Shader-resource view of a declared resource; for frontiers and counters
    // declared for unordered access, read after an in-pass barrier.
    uint32_t Srv(const Token& token, uint32_t variant = UINT32_MAX)
    {
        return m_context.Index(token.Resource(), org::SrvView{variant});
    }
    uint32_t SrvOrZero(const Token& token, uint32_t variant = UINT32_MAX)
    {
        return Declared(token) ? Srv(token, variant) : 0u;
    }
    uint32_t UavOrZero(const Token& token) { return Declared(token) ? Uav(token) : 0u; }
    uint32_t UavOrZero(const Token& token, uint32_t variant) { return Declared(token) ? Uav(token, variant) : 0u; }

    void Bind(const org::modules::ModulePipeline& pipeline) { m_context.BindComputePipeline(pipeline.Bound()); }
    void Push(const RootConstants& constants) { org::modules::record::PushMiscConstants(m_context, constants); }
    void Dispatch() { m_context.Commands().Dispatch(1u, 1u, 1u); }
    void ExecuteIndirect(const Token& arguments)
    {
        m_context.ExecuteIndirect(m_programs->dispatchSignature, arguments.Resource());
    }
    // Names the next indirect dispatch for PIX and DRED breadcrumbs (a hang report then says which stage and level),
    // and opens a sub-range of the pass for it ("<pass>/<stage> L<level>"), timed and profiled when the graph's
    // recording is. The sub-range closes at the next Mark or EndStage.
    void Mark(const char* stage)
    {
        char label[64];
        std::snprintf(label, sizeof(label), "CLod culling: %s, level %u", stage, m_level);
        rhi::debug::Marker(m_context.Commands(), rhi::debug::Color{ 0xFF808080u }, label);
        BeginStage(stage);
    }
    void BeginStage(const char* stage)
    {
        EndStage();
        char name[64];
        std::snprintf(name, sizeof(name), "%s L%u", stage, m_level);
        m_stage.emplace(name);
    }
    void EndStage() { m_stage.reset(); }

    // One batch over the declared buffers in the list; absent ones are skipped.
    void Barrier(TokenList buffers, rhi::ResourceAccessType before, rhi::ResourceAccessType after,
        rhi::ResourceSyncState beforeSync = rhi::ResourceSyncState::ComputeShading,
        rhi::ResourceSyncState afterSync = rhi::ResourceSyncState::ComputeShading)
    {
        std::vector<rhi::BufferBarrier> barriers;
        barriers.reserve(buffers.size());
        for (const auto& token : buffers) {
            if (!Declared(token)) continue;
            rhi::BufferBarrier barrier{};
            barrier.buffer = m_context.Resolve(token).GetHandle();
            barrier.beforeAccess = before;
            barrier.afterAccess = after;
            barrier.beforeSync = beforeSync;
            barrier.afterSync = afterSync;
            barriers.push_back(barrier);
        }
        if (barriers.empty()) return;
        rhi::BarrierBatch batch{};
        batch.buffers = rhi::Span<rhi::BufferBarrier>(barriers.data(), static_cast<uint32_t>(barriers.size()));
        m_context.Commands().Barriers(batch);
    }
    void UavBarrier(TokenList buffers)
    {
        Barrier(buffers, rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::UnorderedAccess);
    }
    void UavToRead(TokenList buffers)
    {
        Barrier(buffers, rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::ShaderResource);
    }
    void ReadToUav(TokenList buffers)
    {
        Barrier(buffers, rhi::ResourceAccessType::ShaderResource, rhi::ResourceAccessType::UnorderedAccess);
    }
    void UavToIndirect(TokenList buffers)
    {
        Barrier(buffers, rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceAccessType::IndirectArgument,
            rhi::ResourceSyncState::ComputeShading, rhi::ResourceSyncState::ExecuteIndirect);
    }
    void IndirectToUav(const Token& buffer)
    {
        Barrier({buffer}, rhi::ResourceAccessType::IndirectArgument, rhi::ResourceAccessType::UnorderedAccess,
            rhi::ResourceSyncState::ExecuteIndirect, rhi::ResourceSyncState::ComputeShading);
    }
    // Argument buffers are rewritten by later dispatches; the first rewrite after
    // an indirect launch must wait for that launch to read them.
    void ReclaimArgs(const Token& buffer, bool& inUse)
    {
        if (!inUse) return;
        IndirectToUav(buffer);
        inUse = false;
    }

    // Small utility dispatches.

    void ClearCounter(const Token& buffer, uint32_t count = 1u)
    {
        Bind(m_programs->clearCounter);
        RootConstants constants{};
        constants[CLOD_CLEAR_UINT_BUFFER_DESCRIPTOR_INDEX] = Uav(buffer);
        constants[CLOD_CLEAR_UINT_BUFFER_VALUE] = 0u;
        constants[CLOD_CLEAR_UINT_BUFFER_COUNT] = count;
        Push(constants);
        m_context.Commands().Dispatch((count + 63u) / 64u, 1u, 1u);
    }

    void BuildDispatchArgs(const Token& counter, const Token& arguments, uint32_t itemsPerGroup, uint32_t countLimit, uint32_t list)
    {
        Bind(m_programs->buildDispatchArgs);
        RootConstants constants = m_shared;
        constants[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX] = Srv(counter);
        constants[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX] = Uav(arguments);
        constants[CLOD_PC_DISPATCH_THREADS_PER_GROUP] = itemsPerGroup;
        constants[CLOD_PC_DISPATCH_COUNT_LIMIT] = countLimit;
        constants[CLOD_PC_DISPATCH_LIST] = list;
        Push(constants);
        Dispatch();
    }

    void BuildReplayDispatchArgs(const Token& arguments, uint32_t replaySource, uint32_t threadsPerGroup)
    {
        Bind(m_programs->buildReplayDispatchArgs);
        RootConstants constants{};
        constants[CLOD_PC_LIST_CAPACITIES] = m_bindings.listCapacities.Packed();
        constants[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX] = Uav(m_bindings.replayState);
        constants[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX] = Uav(arguments);
        constants[CLOD_PC_DISPATCH_THREADS_PER_GROUP] = threadsPerGroup;
        constants[CLOD_PC_REPLAY_SOURCE_INDEX] = replaySource;
        Push(constants);
        Dispatch();
    }

    // The root constants every traversal stage reads.
    RootConstants SharedConstants()
    {
        const auto& b = m_bindings;
        const auto& shadow = b.shadow;
        const uint32_t arrayView = static_cast<uint32_t>(org::SRVViewType::Texture2DArrayFull);
        RootConstants shared{};
        shared[CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = Uav(b.visibleClusters);
        shared[CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = Uav(b.visibleClusterTransformIndices);
        shared[CLOD_WG_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = Uav(b.visibleClustersCounter);
        shared[CLOD_WG_FORCED_LEVEL] = m_frame.settings.forcedTraversalDepth;
        shared[CLOD_WG_SW_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = UavOrZero(b.swVisibleClustersCounter);
        shared[CLOD_WG_TELEMETRY_DESCRIPTOR_INDEX] = Uav(b.telemetry);
        shared[CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX] = Uav(m_bindings.replay);
        shared[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX] = Uav(m_bindings.replayState);
        shared[CLOD_WG_WORKGRAPH_NODE_INPUTS_DESCRIPTOR_INDEX] = 0u;
        shared[CLOD_WG_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX] = m_frame.viewRasterInfoTable;
        shared[CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX] = b.perViewDepthOcclusion ? m_frame.viewDepthTable : 0u;
        shared[CLOD_WG_VISIBLE_CLUSTERS_CAPACITY] = b.maxVisibleClusters;
        shared[CLOD_PC_LIST_CAPACITIES] = b.listCapacities.Packed();
        shared[CLOD_WG_RT_COARSE_CUT_DESCRIPTOR_INDEX] = b.rtCoarseCut;
        shared[CLOD_WG_RT_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = UavOrZero(b.rtVisibleClusters);
        shared[CLOD_WG_RT_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = UavOrZero(b.rtVisibleClusterTransformIndices);
        shared[CLOD_WG_RT_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = UavOrZero(b.rtVisibleClustersCounter);
        shared[CLOD_WG_RT_VISIBLE_CLUSTERS_CAPACITY] = b.rtVisibleClusterCapacity;

        shared[CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_DESCRIPTOR_INDEX] = UavOrZero(b.windBounds);
        shared[CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_COUNT] = m_frame.windEntryCount;
        shared[CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_GENERATION] = m_frame.windGeneration;
        shared[CLOD_WG_DYNAMIC_WIND_VISIBLE_MEMBERSHIP_DESCRIPTOR_INDEX] =
            Declared(b.windBounds) ? m_context.Index(b.windMembership) : 0u;

        shared[CLOD_WG_SHADOW_DIRTY_HIERARCHY_DESCRIPTOR_INDEX] = SrvOrZero(shadow.dirtyPageHierarchy, arrayView);
        shared[CLOD_WG_SHADOW_INVALIDATED_INSTANCES_DESCRIPTOR_INDEX] = SrvOrZero(shadow.invalidatedInstancesBitset);
        shared[CLOD_WG_SHADOW_PREDICTIVE_INVALIDATION_CANDIDATES_DESCRIPTOR_INDEX] =
            UavOrZero(shadow.predictiveInvalidationCandidates);
        shared[CLOD_WG_SHADOW_PREDICTIVE_INVALIDATION_CANDIDATE_COUNT_DESCRIPTOR_INDEX] =
            UavOrZero(shadow.predictiveInvalidationCandidateCount);
        shared[CLOD_WG_VIRTUAL_SHADOW_PAGE_TABLE_UAV_DESCRIPTOR_INDEX] = UavOrZero(shadow.pageTable,
            static_cast<uint32_t>(org::UAVViewType::Texture2DArrayFull));
        shared[CLOD_WG_VIRTUAL_SHADOW_PHYSICAL_PAGES_UAV_DESCRIPTOR_INDEX] = UavOrZero(shadow.staticPhysicalPages);
        shared[CLOD_WG_VIRTUAL_SHADOW_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX] = SrvOrZero(shadow.activeBlockMetadata);
        shared[CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_DESCRIPTOR_INDEX] = SrvOrZero(shadow.receiverSubpageMask);
        shared[CLOD_WG_VIRTUAL_SHADOW_RECEIVER_MASK_MODE] = m_frame.settings.receiverSubpageMode;
        shared[CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_PAGES_UAV_DESCRIPTOR_INDEX] = UavOrZero(shadow.dynamicPhysicalPages);
        shared[CLOD_WG_VIRTUAL_SHADOW_DYNAMIC_ACTIVE_BLOCK_METADATA_DESCRIPTOR_INDEX] =
            SrvOrZero(shadow.dynamicActiveBlockMetadata);

        // Phase 2 appends after phase 1's clusters.
        shared[CLOD_WG_HW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX] = Srv(Declared(b.phase1VisibleClustersCounter)
            ? b.phase1VisibleClustersCounter : b.visibleClustersCounter);
        shared[CLOD_WG_SW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX] = SrvOrZero(Declared(b.phase1SwVisibleClustersCounter)
            ? b.phase1SwVisibleClustersCounter : b.swVisibleClustersCounter);
        shared[CLOD_PC_PHASE2_EXPANSION_FACTOR] = m_frame.expansionFactor;
        shared[CLOD_WG_FLAGS] = m_frame.cullingFlags;
        return shared;
    }

    // Stages.

    void ClearFrameCounters()
    {
        const auto& frontiers = m_bindings.frontiers;
        if (m_bindings.isFirstPass && m_frame.settings.telemetry) {
            ClearCounter(m_bindings.telemetry, CLodWorkGraphTelemetryBufferCount);
            UavBarrier({m_bindings.telemetry});
        }
        if (m_bindings.voxelQueues) {
            const auto& voxels = *m_bindings.voxelQueues;
            ClearCounter(voxels[1]);
            ClearCounter(voxels[3]);
            UavBarrier({voxels[1], voxels[3]});
        }
        ClearCounter(frontiers.currentNodeCounter);
        ClearCounter(frontiers.nextNodeCounter);
        ClearCounter(frontiers.leafCounter);
        ClearCounter(frontiers.clusterCounter);
        UavBarrier({frontiers.currentNodeCounter, frontiers.nextNodeCounter, frontiers.leafCounter,
            frontiers.clusterCounter});
        if (Declared(frontiers.voxelLeafCounter)) {
            ClearCounter(frontiers.voxelLeafCounter);
            UavBarrier({frontiers.voxelLeafCounter});
        }
    }

    // Phase 1: object culling writes the root nodes of visible instances into
    // the first node frontier, one dispatch per workload.
    void SeedFromObjectCull()
    {
        const auto& frontiers = m_bindings.frontiers;
        Bind(m_programs->objectCull);
        BeginStage("object cull");
        RootConstants constants = m_shared;
        constants[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX] = Uav(frontiers.currentNodes);
        constants[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.currentNodeCounter);
        constants[CLOD_PC_OBJECT_CULL_INVALIDATION_COUNT_SRV_INDEX] = SrvOrZero(m_bindings.shadow.invalidationCount);
        for (const auto& workload : m_frame.workloads) {
            constants[CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_COUNT] = workload.activeDrawCount;
            constants[CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX] = workload.viewDataIndex;
            constants[CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_SET_SRV_INDEX] = workload.activeDrawSetIndicesSRVIndex;
            constants[CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_SRV_INDEX] = workload.drawRecordVisibilityGenerationSRVIndex;
            constants[CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_COUNT] = workload.drawRecordVisibilityGenerationCount;
            constants[CLOD_PC_OBJECT_CULL_SHADOW_CASTER_CLASS] = workload.shadowCasterClass;
            Push(constants);
            m_context.Commands().Dispatch(workload.dispatchGridX, workload.dispatchGridY, workload.dispatchGridZ);
        }
        EndStage();
        UavToRead({frontiers.currentNodes, frontiers.currentNodeCounter});
    }

    // Phase 2: replayed nodes reseed the node frontier, and replayed clusters
    // are culled straight away against the new depth pyramid.
    void SeedFromOcclusionReplay()
    {
        const auto& frontiers = m_bindings.frontiers;
        BuildReplayDispatchArgs(frontiers.nodeDispatchArgs, kReplaySourceNodes, kTraverseThreadsPerGroup);
        UavToIndirect({frontiers.nodeDispatchArgs});
        Bind(m_programs->seedReplayNodes);
        RootConstants nodes = m_shared;
        nodes[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX] = Uav(frontiers.currentNodes);
        nodes[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.currentNodeCounter);
        Push(nodes);
        Mark("seed replay nodes");
        ExecuteIndirect(frontiers.nodeDispatchArgs);
        EndStage();
        m_nodeArgsInUse = true;

        BuildReplayDispatchArgs(frontiers.clusterDispatchArgs, kReplaySourceClusters, kReplayClusterThreadsPerGroup);
        UavToIndirect({frontiers.clusterDispatchArgs});
        Bind(m_programs->seedReplayClusters);
        RootConstants clusters = m_shared;
        clusters[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX] = Uav(frontiers.clusters);
        clusters[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.clusterCounter);
        clusters[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.leafCounter); // Of the replayed voxel clusters.
        Push(clusters);
        Mark("seed replay clusters");
        ExecuteIndirect(frontiers.clusterDispatchArgs);
        EndStage();
        m_clusterArgsInUse = true;

        UavToRead({frontiers.currentNodes, frontiers.currentNodeCounter, frontiers.clusters, frontiers.clusterCounter});
        CullClusterFrontier();
        if (Declared(frontiers.voxelLeaves) && m_bindings.perViewDepthOcclusion) CullReplayedVoxelClusters();
        ReadToUav({frontiers.clusters, frontiers.clusterCounter});
    }

    // The voxel clusters phase 1 put off, tested against the new depth pyramid. They are at the end of the list whose front the replayed
    // triangle clusters have, and their count is where the traversal will count leaves: it starts that list and its arguments anew.
    void CullReplayedVoxelClusters()
    {
        const auto& frontiers = m_bindings.frontiers;
        UavToRead({frontiers.leafCounter});
        ReclaimArgs(frontiers.leafDispatchArgs, m_leafArgsInUse);
        BuildDispatchArgs(frontiers.leafCounter, frontiers.leafDispatchArgs, kTraverseThreadsPerGroup,
            m_bindings.listCapacities.of[CLOD_LIST_RUNS], CLOD_LIST_KINDS);
        UavToIndirect({frontiers.leafDispatchArgs});
        CullVoxelClusters(frontiers.leafCounter, frontiers.leafDispatchArgs, true, "cull replayed voxel clusters");
        m_leafArgsInUse = true;
        ReadToUav({frontiers.leafCounter});
    }

    // Raster work for the voxel clusters at the front or at the end of the list of cluster runs, a thread each.
    void CullVoxelClusters(const Token& counter, const Token& arguments, bool fromEnd, const char* stage)
    {
        Bind(m_programs->skinnedVoxelClusters);
        RootConstants constants = m_shared;
        constants[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX] = Srv(m_bindings.frontiers.clusters);
        constants[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX] = Srv(counter);
        constants[CLOD_PC_VOXEL_CLUSTERS_FROM_END] = fromEnd ? 1u : 0u;
        Push(constants);
        Mark(stage);
        ExecuteIndirect(arguments);
        EndStage();
    }

    // Dense cluster culling: each cluster record expands across
    // expansionFactor lanes of a group.
    void CullClusterFrontier()
    {
        const auto& frontiers = m_bindings.frontiers;
        ReclaimArgs(frontiers.clusterDispatchArgs, m_clusterArgsInUse);
        BuildDispatchArgs(frontiers.clusterCounter, frontiers.clusterDispatchArgs, 64u / m_frame.expansionFactor,
            m_bindings.listCapacities.of[CLOD_LIST_RUNS], CLOD_LIST_RUNS);
        UavToIndirect({frontiers.clusterDispatchArgs});
        Bind(m_programs->cullClusters);
        RootConstants constants = m_shared;
        constants[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX] = Srv(frontiers.clusters);
        constants[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX] = Srv(frontiers.clusterCounter);
        Push(constants);
        Mark("cull clusters");
        ExecuteIndirect(frontiers.clusterDispatchArgs);
        EndStage();
        m_clusterArgsInUse = true;
    }

    // Expands one frontier (interior nodes or leaves) into the next level's
    // frontiers and the cluster frontier.
    void ExpandFrontier(const org::modules::ModulePipeline& program, const Token& frontier, const Token& counter,
        const Token& arguments, const char* stage)
    {
        const auto& frontiers = m_bindings.frontiers;
        Bind(program);
        RootConstants constants = m_shared;
        constants[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX] = Srv(frontier);
        constants[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX] = Srv(counter);
        constants[CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX] = Uav(m_nextNodes);
        constants[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(m_nextNodeCounter);
        constants[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX] = Uav(frontiers.clusters);
        constants[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.clusterCounter);
        constants[CLOD_PC_LEAF_OUTPUT_DESCRIPTOR_INDEX] = Uav(frontiers.leaves);
        constants[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.leafCounter);
        constants[CLOD_PC_VOXEL_LEAF_OUTPUT_DESCRIPTOR_INDEX] = UavOrZero(frontiers.voxelLeaves);
        constants[CLOD_PC_VOXEL_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX] = UavOrZero(frontiers.voxelLeafCounter);
        Push(constants);
        Mark(stage);
        ExecuteIndirect(arguments);
        EndStage();
    }

    // Node levels to record. The deepest hierarchy with the portals in it, as published: an object that is occluded as a whole goes to
    // phase 2 with its root, so phase 2 can need as many as phase 1. NoteUnfinished reports what a wrong count would cut off.
    uint32_t Levels() const { return std::min(m_frame.traversalDepth, kComputeCullingMaxTraversalLevels); }

    // Counts the nodes that are left after the last level (CLodReplayBufferState::nodeDropped).
    void NoteUnfinished(const Token& nodeCounter)
    {
        Bind(m_programs->noteUnfinished);
        RootConstants constants = m_shared;
        constants[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX] = Srv(nodeCounter);
        Push(constants);
        Dispatch();
        UavBarrier({m_bindings.replayState});
    }

    // A level is two dispatches: its arguments, and its nodes. The leaves and cluster runs of all levels collect in one list each and are
    // culled once, after the last: most levels have few, and a dispatch has a price of its own. That is right because nothing depends
    // on what another level drew. Phase 1 tests all of it against the last frame's depth, and phase 2 against phase 1's.
    void Traverse()
    {
        const auto& frontiers = m_bindings.frontiers;
        const auto& b = m_bindings;
        const uint32_t levels = Levels();
        if (levels == 0u) return LeaveListsUntraversed();

        m_currentNodes = frontiers.currentNodes;
        m_currentNodeCounter = frontiers.currentNodeCounter;
        m_nextNodes = frontiers.nextNodes;
        m_nextNodeCounter = frontiers.nextNodeCounter;

        if (!b.isFirstPass) { // The replayed clusters are culled (SeedFromOcclusionReplay), and their list starts again.
            Bind(m_programs->clearTraversalCounters);
            RootConstants clear = m_shared;
            clear[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(m_nextNodeCounter);
            clear[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.leafCounter);
            clear[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.clusterCounter);
            Push(clear);
            Dispatch();
        }
        UavBarrier({m_nextNodeCounter, frontiers.leafCounter, frontiers.clusterCounter, b.visibleClustersCounter, b.replay, b.replayState});

        for (uint32_t level = 0u; level < levels; ++level) {
            m_level = level;
            if (level > 0u) ReadToUav({m_nextNodes, m_nextNodeCounter});
            ReclaimArgs(frontiers.nodeDispatchArgs, m_nodeArgsInUse);
            Bind(m_programs->beginLevel);
            RootConstants begin = m_shared;
            begin[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX] = Srv(m_currentNodeCounter);
            begin[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX] = Uav(frontiers.nodeDispatchArgs);
            begin[CLOD_PC_DISPATCH_THREADS_PER_GROUP] = kTraverseThreadsPerGroup;
            begin[CLOD_PC_DISPATCH_COUNT_LIMIT] = b.listCapacities.of[CLOD_LIST_NODES];
            begin[CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(m_nextNodeCounter);
            Push(begin);
            Dispatch();
            UavToIndirect({frontiers.nodeDispatchArgs});
            UavBarrier({m_nextNodeCounter});
            ExpandFrontier(m_programs->traverseNodes, m_currentNodes, m_currentNodeCounter, frontiers.nodeDispatchArgs, "traverse nodes");
            m_nodeArgsInUse = true;
            UavToRead({m_nextNodes, m_nextNodeCounter});
            std::swap(m_currentNodes, m_nextNodes);
            std::swap(m_currentNodeCounter, m_nextNodeCounter);
        }

        UavToRead({frontiers.leaves, frontiers.leafCounter});
        UavBarrier({frontiers.clusters, frontiers.clusterCounter, b.replay, b.replayState});
        NoteUnfinished(m_currentNodeCounter);
        ReclaimArgs(frontiers.leafDispatchArgs, m_leafArgsInUse);
        BuildDispatchArgs(frontiers.leafCounter, frontiers.leafDispatchArgs, kTraverseThreadsPerGroup,
            b.listCapacities.of[CLOD_LIST_LEAVES], CLOD_LIST_LEAVES);
        UavToIndirect({frontiers.leafDispatchArgs});
        ExpandFrontier(m_programs->traverseLeaves, frontiers.leaves, frontiers.leafCounter, frontiers.leafDispatchArgs, "traverse leaves");
        m_leafArgsInUse = true;

        UavToRead({frontiers.clusters, frontiers.clusterCounter});
        UavBarrier({b.replay, b.replayState});
        CullClusterFrontier();
        ReadToUav({frontiers.clusters, frontiers.clusterCounter});
        UavBarrier({b.visibleClusters, b.visibleClustersCounter, b.replay, b.replayState});
    }

    // Without levels nothing below ran, but the pass declares one set of end states for every frame.
    void LeaveListsUntraversed()
    {
        const auto& f = m_bindings.frontiers;
        UavToRead({f.nextNodes, f.nextNodeCounter, f.leaves, f.leafCounter});
        if (!m_nodeArgsInUse) UavToIndirect({f.nodeDispatchArgs});
        if (!m_leafArgsInUse) UavToIndirect({f.leafDispatchArgs});
        if (!m_clusterArgsInUse) UavToIndirect({f.clusterDispatchArgs});
    }

    // Voxel raster work for the leaves of skinned voxels the levels set aside. They end in the raster queues, so this is once, after the
    // last level: the leaves' clusters are listed where the cluster runs were, which are culled by now, and then culled a thread each.
    void CullSkinnedVoxelLeaves()
    {
        const auto& frontiers = m_bindings.frontiers;
        if (!Declared(frontiers.voxelLeaves) || m_frame.traversalDepth == 0u) return;
        UavToRead({frontiers.voxelLeaves, frontiers.voxelLeafCounter});
        ClearCounter(frontiers.clusterCounter);
        UavBarrier({frontiers.clusterCounter});
        ReclaimArgs(frontiers.leafDispatchArgs, m_leafArgsInUse);
        BuildDispatchArgs(frontiers.voxelLeafCounter, frontiers.leafDispatchArgs, kTraverseThreadsPerGroup,
            m_bindings.listCapacities.of[CLOD_LIST_VOXEL_LEAVES], CLOD_LIST_VOXEL_LEAVES);
        UavToIndirect({frontiers.leafDispatchArgs});
        Bind(m_programs->expandVoxelLeaves);
        RootConstants constants = m_shared;
        constants[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX] = Srv(frontiers.voxelLeaves);
        constants[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX] = Srv(frontiers.voxelLeafCounter);
        constants[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX] = Uav(frontiers.clusters);
        constants[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Uav(frontiers.clusterCounter);
        Push(constants);
        Mark("list skinned voxel clusters");
        ExecuteIndirect(frontiers.leafDispatchArgs);
        EndStage();
        m_leafArgsInUse = true;

        UavToRead({frontiers.clusters, frontiers.clusterCounter});
        ReclaimArgs(frontiers.clusterDispatchArgs, m_clusterArgsInUse);
        BuildDispatchArgs(frontiers.clusterCounter, frontiers.clusterDispatchArgs, kTraverseThreadsPerGroup,
            m_bindings.listCapacities.of[CLOD_LIST_RUNS], CLOD_LIST_RUNS);
        UavToIndirect({frontiers.clusterDispatchArgs});
        CullVoxelClusters(frontiers.clusterCounter, frontiers.clusterDispatchArgs, false, "cull skinned voxel clusters");
        m_clusterArgsInUse = true;
        UavBarrier({m_bindings.replay}); // Phase 1 puts off clusters here last.
        ReadToUav({frontiers.voxelLeaves, frontiers.voxelLeafCounter, frontiers.clusters, frontiers.clusterCounter});
    }

    void CreateRasterBucketCommand()
    {
        const auto& b = m_bindings;
        UavToRead({b.visibleClustersCounter, b.replayState});
        Bind(m_programs->createRasterBucketCommand);
        RootConstants constants = m_shared;
        constants[CLOD_CREATE_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = Srv(b.visibleClustersCounter);
        constants[CLOD_CREATE_RASTER_BUCKET_HISTOGRAM_COMMAND_DESCRIPTOR_INDEX] = Uav(b.rasterBucketHistogramCommand);
        constants[CLOD_CREATE_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX] = Srv(b.replayState);
        // Compute replay seeds frontiers directly; there are no work-graph node inputs to patch.
        constants[CLOD_CREATE_WORKGRAPH_NODE_INPUTS_DESCRIPTOR_INDEX] = 0xFFFFFFFFu;
        constants[CLOD_CREATE_NUM_RASTER_BUCKETS] = m_frame.rasterBucketCount;
        constants[CLOD_CREATE_VISIBLE_CLUSTERS_CAPACITY] = b.maxVisibleClusters;
        Push(constants);
        Dispatch();
    }

    const ComputeCullingBindings& m_bindings;
    const ComputeCullingFrame& m_frame;
    org::PassRecordContext& m_context;
    const ComputeCullingPrograms* m_programs = nullptr;
    RootConstants m_shared{};
    bool m_nodeArgsInUse = false;
    bool m_leafArgsInUse = false;
    bool m_clusterArgsInUse = false;
    uint32_t m_level = 0; // The traversal level being recorded, for Mark.
    std::optional<org::runtime::RecordingSubRangeScope> m_stage; // The open stage's sub-range (BeginStage).
    // Ping-pong frontier roles for the level being traversed.
    Token m_currentNodes, m_currentNodeCounter, m_nextNodes, m_nextNodeCounter;

};

}

void RecordComputeCulling(const ComputeCullingBindings& bindings, const ComputeCullingFrame& frame,
    org::PassRecordContext& context)
{
    if (!frame.active) return;
    ComputeCullingRecorder(bindings, frame, context).Record();
}

} // namespace org::clod
