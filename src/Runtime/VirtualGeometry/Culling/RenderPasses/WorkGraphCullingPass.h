#pragma once

// Hierarchical cluster culling as one D3D12 work graph. Object culling, BVH
// traversal, cluster culling and, per variant, software raster and Reyes patch
// visibility run as nodes of a single graph launch per phase. Phase 1 launches
// from CPU records (one per culling workload); phase 2 launches from GPU records
// that replay what phase 1 rejected for occlusion.

#include <array>
#include <atomic>
#include <mutex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <rhi.h>

#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGClusterLOD/Runtime/CLodDisplacementVariants.h>
#include "Interfaces/IDynamicDeclaredResources.h"
#include "Render/PreparedTablePublisher.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "VirtualGeometry/Culling/RenderPasses/CullingPassCommon.h"
#include "VirtualGeometry/GraphIntegration/CLodViewTables.h"

namespace org::clod {

// Virtual shadow state the graph reads and writes.
struct WorkGraphVirtualShadowBindings {
    org::DeclaredViewToken pageTable, activeMetadata;
    std::optional<org::DeclaredViewToken> dirtyHierarchy, invalidatedInstances;
    struct PredictiveInvalidation { org::DeclaredViewToken candidates, count; };
    std::optional<PredictiveInvalidation> predictiveInvalidation;
    // The graph's software raster node writes shadow pages directly.
    struct PageRaster { org::DeclaredViewToken staticPages, dynamicPages, dynamicMetadata; };
    std::optional<PageRaster> pageRaster;
};

struct WorkGraphReyesBindings {
    org::DeclaredViewToken diceQueue, diceQueueCounter, diceQueueOverflow;
    org::DeclaredViewToken tessTableConfigs, tessTableVertices, tessTableTriangles, telemetry;
};

struct WorkGraphCullingBindings {
    org::modules::ModulePipeline clearPipeline, createCommandPipeline;
    org::ResourceBindingToken scratch;
    CLodViewRasterDeclaration viewRasterInfoLayout;  // SW classification only.
    org::DeclaredTableLayout<CLodViewDepthSRVIndex> viewDepthLayout;    // Per-view depth occlusion only.
    org::DeclaredViewToken visible, transforms, visibleCounter, visibleCounterSrv, swCounter, histogram, telemetry;
    org::DeclaredViewToken replay, replayState, replayStateSrv, nodeInputs;
    std::optional<org::DeclaredViewToken> phase1Counter, phase1SwCounter;
    std::optional<std::array<org::DeclaredViewToken, 4>> voxelQueues;
    std::optional<WorkGraphVirtualShadowBindings> virtualShadow;
    std::optional<WorkGraphReyesBindings> reyes;
    uint32_t maxVisibleClusters = 0u;
    uint32_t reyesDiceQueueCapacity = 0u;
    bool isFirstPass = true;
    bool swClassification = false;
    bool perViewDepthOcclusion = false;
};

struct WorkGraphCullingFrame {
    // The installed graph generation; shader hot reload installs a new one.
    std::shared_ptr<const rhi::WorkGraphPtr> workGraph;
    // The graph's ResourceDescriptorIndex slots and the global root signature, as a payload without a pipeline.
    std::shared_ptr<const org::PipelineStatePayload> workGraphSlots;
    org::clod::CullingSettings settings;
    uint32_t cullingFlags = 0u;
    uint32_t viewRasterInfoTable = 0u;
    uint32_t viewDepthTable = 0u;
    uint32_t rasterBucketCount = 0u;
    // Phase 1 launches from these CPU records (entry point 0).
    std::vector<std::byte> cpuRecords;
    uint32_t cpuRecordStride = 0u;
    bool initializeBacking = false;
    // False when the frame has no render snapshot or no graph: nothing is recorded.
    bool active = false;
};

class WorkGraphCullingPass
    : public org::TypedRenderGraphPass<WorkGraphCullingPass,
          WorkGraphCullingFrame, WorkGraphCullingBindings>
    , public org::IDynamicDeclaredResources
    , public org::clod::ICLodDisplacementParticipant {
public:
    WorkGraphCullingPass(CullingPassConfig config, CullingPassResources resources);
    ~WorkGraphCullingPass();

    WorkGraphCullingBindings Declare(org::PassBuilder& builder);
    void Initialize() {}
    WorkGraphCullingFrame Prepare(const WorkGraphCullingBindings&, const org::PassPrepareContext& preparation) const;
    static void Record(const WorkGraphCullingBindings& bindings, const WorkGraphCullingFrame& frame,
        org::PassRecordContext& context);
    void Update(const org::UpdateExecutionContext& executionContext) override;
    bool DeclaredResourcesChanged() const override { return m_declaredResourcesChanged || m_scratchChanged; }
    std::shared_ptr<org::Resource> ProvideResource(org::ResourceIdentifier const& key) override;
    std::vector<org::ResourceIdentifier> GetSupportedKeys() override;

    // Rebuilds every live pass's work graph (shader hot reload) in the background; each pass keeps its graph until the new one
    // is built (Update installs it).
    static size_t ReloadAllWorkGraphs();
    // Lets go of the work graphs kept for later passes (org::clod::ReleaseCLodPipelines).
    static void ReleaseWorkGraphs();

    // With Reyes, the graph's patch raster node displaces through the host (clod.material.displacement), so the graph is built per
    // host displacement variant (CLodDisplacementVariants.h): in the background, installed by Update once the variant is active.
    bool DisplacementVariantReady(const org::clod::CLodDisplacementVariant& variant) override;

private:
    struct ObjectCullRecord {
        uint32_t viewDataIndex;
        uint32_t activeDrawSetIndicesSRVIndex;
        uint32_t activeDrawCount;
        uint32_t drawRecordVisibilityGenerationSRVIndex;
        uint32_t drawRecordVisibilityGenerationCount;
        uint32_t dispatchGridX;
        uint32_t dispatchGridY;
        uint32_t dispatchGridZ;
    };
    struct WorkGraphInitializationState { std::atomic_bool initialized{false}; };

    // The graph's description for a host displacement variant (its defines join the graph's when Reyes is on).
    org::modules::WorkGraphPipelineDesc WorkGraphDesc(const org::clod::CLodDisplacementVariant& variant) const;
    // Built now, or taken from the process's cache of built graphs when another pass (an earlier graph's) built the same one.
    org::modules::ModuleWorkGraph BuildOrReuseWorkGraph(const org::modules::WorkGraphPipelineDesc& desc) const;
    void InstallWorkGraph(org::modules::ModuleWorkGraph compiled);
    // Starts a background build for the variant (replacing a pending one for another variant). Holds m_variantMutex.
    void RequestWorkGraphLocked(const org::clod::CLodDisplacementVariant& variant);
    // Installs the pending build once it is ready and its variant is the active one.
    void InstallPendingWorkGraph();
    org::ResourceBindingToken DeclareSceneInputs(org::PassBuilder& builder);
    std::optional<WorkGraphVirtualShadowBindings> DeclareVirtualShadow(org::PassBuilder& builder);
    std::optional<WorkGraphReyesBindings> DeclareReyes(org::PassBuilder& builder);
    org::clod::CullingUploader Uploader() const;

    CullingPassConfig m_config;
    CullingPassResources m_resources;
    org::clod::CullingVoxelQueueTable m_voxelQueueTable;
    org::clod::CullingSettingReaders m_settingReaders;

    // Work-graph generations are immutable shared owners so prepared packets
    // may safely outlive a live-reload replacement on the pass object.
    std::shared_ptr<rhi::WorkGraphPtr> m_workGraph;
    std::shared_ptr<const org::PipelineStatePayload> m_workGraphSlots;
    std::shared_ptr<org::Buffer> m_scratchBuffer;
    std::shared_ptr<WorkGraphInitializationState> m_workGraphInitialization =
        std::make_shared<WorkGraphInitializationState>();
    // The host displacement variant the installed graph was built for, and a build in the background (a variant or a reload).
    std::mutex m_variantMutex;
    uint64_t m_graphVariant = 0;
    struct PendingWorkGraph {
        uint64_t variant = 0;
        org::modules::WorkGraphPipelineDesc desc;
        org::modules::ModuleWorkGraphRequest request;
    };
    std::optional<PendingWorkGraph> m_pendingGraph;

    // Tables the graph reads. They embed descriptors, so they are published
    // during preparation from the frame's bindings.
    CLodDeclaredViewRasterTable m_viewRasterInfoLayout;
    CLodDeclaredViewDepthTable m_viewDepthLayout;
    org::PreparedTablePublisher m_viewRasterInfoTable{"CLod Culling View Raster Info"};
    org::PreparedTablePublisher m_viewDepthTable{"CLod Culling View Depth SRV Indices"};

    std::vector<uint32_t> m_zeroTelemetryScratch;
    bool m_declaredResourcesChanged = true;
    bool m_scratchChanged = false; // A recompiled work graph needed a new scratch buffer (Declare clears it).
};

} // namespace org::clod
