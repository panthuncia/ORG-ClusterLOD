#pragma once

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGModuleServices/Memory/MemoryShares.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include "Render/RenderGraph/RenderGraphExtension.h"
namespace org { class RenderGraph; class ExternalClient; }
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "VirtualGeometry/Streaming/CLodPageStreamer.h"
#include "VirtualGeometry/Streaming/CLodStreamingReadbackSources.h"
#include "VirtualGeometry/Streaming/CLodStreamingGraphBinding.h"
#include "VirtualGeometry/Streaming/CLodStreamingTrace.h"
#include "VirtualGeometry/Streaming/CLodUploadStream.h"
#include "VirtualGeometry/Streaming/CLodUseReport.h"
#include "Resources/Buffers/Buffer.h"
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>
#include <ORGClusterLOD/Util/BoundedSpscQueue.h>
#if CLOD_WITH_VIRTUAL_SHADOWS
#include "VirtualShadows/StreamingIntegration/VirtualShadowUpgradeService.h"
#endif

namespace org { class UploadInstance; }

namespace org::clod {

struct CLodFrame;

struct CLodActiveGroupsSnapshot {
    uint32_t activeGroupScanCount = 0;
    uint64_t generation = 0;
};

struct CLodDecodedRequest {
    uint32_t page = 0; // CLodPackEntryName
    uint32_t priority = 0u;
    uint64_t decodedNs = 0u;
};

struct CLodVirtualShadowUpgradeQueueStats {
    uint64_t inputRecords = 0u;
    uint64_t uniqueInputRecords = 0u;
    uint64_t expandedDependencyPairs = 0u;
    uint64_t dependenciesObserved = 0u;
    uint64_t dependenciesDeduplicated = 0u;
    uint64_t lateResidentDependencies = 0u;
    uint64_t promotionsWithDependencies = 0u;
    uint64_t promotionsWithoutDependencies = 0u;
    uint64_t eventsQueued = 0u;
    uint64_t eventsUploaded = 0u;
    uint64_t staleEvents = 0u;
    uint64_t clearedDependencies = 0u;
    uint32_t activeDependencyGroups = 0u;
    uint32_t activeDependencyPairs = 0u;
    uint32_t queuedEvents = 0u;
    uint32_t peakActiveDependencyPairs = 0u;
    uint64_t oldestQueuedTick = 0u;
};

class CLodStreamingSystem {
public:
    CLodStreamingSystem();
    ~CLodStreamingSystem();

    // Renderer-scoped geometry storage. This dependency is installed before
    // AttachGraph and remains valid until Shutdown completes; streaming workers
    // no longer discover it through the process-global settings registry.
    void SetGeometryStorage(ICLodGeometryStorage* storage) noexcept { m_geometryStorage = storage; }
    // The CLOD_BRANCH_* of forked DAGs the views take (set at graph construction). Only those branches' coarsest groups
    // are kept in, and what a page waits for follows the voxel branch while it is active. Applied by the streaming service.
    void SetActiveBranches(uint32_t branches) noexcept { m_requestedActiveBranches.store(branches, std::memory_order_release); }

    void SetPriorityMode(CLodPriorityMode mode) { m_priorityMode = mode; }
    CLodPriorityMode GetPriorityMode() const { return m_priorityMode; }

    void Shutdown();
    // Render thread, after a frame graph build and before that graph's first frame (Renderer::PublishFrameBuild): the
    // service now runs with this graph's binding. Keeps residency, pending disk work and upload batches. Drops
    // only what belongs to the previous graph: readbacks in flight, the virtual shadow upgrade state, the snapshots.
    void AttachGraph(std::shared_ptr<CLodStreamingGraphBinding> binding);
    // Stops the service and drops its binding: at renderer teardown, or when the attached graph has no CLod. With a
    // binding, does nothing unless that binding is the attached one.
    void DetachGraph(const CLodStreamingGraphBinding* binding = nullptr);
    // A build's streaming passes, over the build's binding. They read only `binding` and the service's own state, and
    // change neither.
    void GatherStructuralPasses(org::RenderGraph& rg, CLodStreamingGraphBinding& binding, std::vector<org::ExternalPassDesc>& outPasses);
    // The binding's resources by their ids (and the non-resident bits' resolver), for a graph whose CLod passes read them.
    void RegisterGraphResources(org::RenderGraph& rg, const CLodStreamingGraphBinding& binding);
    // The frame tail's passes (the feedback sort, the DirectStorage launch) and its after-execution work, in the last graph that
    // writes the feedback. The work is the caller's to keep (CLodStreamingTailExtension), not the binding's.
    CLodStreamingTailWork GatherStructuralTailPasses(org::RenderGraph& rg, CLodStreamingGraphBinding& binding, std::vector<org::ExternalPassDesc>& outPasses);
    // Submits this frame's async uploads (on `uploadQueueSlot` of the client's graph) and streaming feedback readback through
    // `client`, then takes the newest active-group snapshot for the next frame. Call it after the tail's graph executes, with
    // the binding its passes were built with: nothing happens unless it shares the attached binding's buffers.
    void SubmitExternalWork(org::ExternalClient& client, const CLodStreamingGraphBinding* binding, const CLodStreamingTailWork& work,
        org::QueueSlotIndex uploadQueueSlot);
#if CLOD_WITH_VIRTUAL_SHADOWS
    VirtualShadowUpgradeQueue GetVirtualShadowUpgradeQueue() const { return m_virtualShadowUpgradeQueue; }
#endif

private:
#if CLOD_WITH_VIRTUAL_SHADOWS
    void SetVirtualShadowUpgradeUploadBuffers(std::vector<std::shared_ptr<org::Buffer>> buffers);

    struct VirtualShadowDependency;
    struct VirtualShadowDependencyBucket;
#else
    // Without the VSM writer there are no page upgrades to track (CLodStreamingShadowNotifications.cpp is not built).
    void SetVirtualShadowUpgradeUploadBuffers(std::vector<std::shared_ptr<org::Buffer>>) {}
    void QueueVirtualShadowUpgradeForPromotion(uint32_t) {}
    void DropVirtualShadowDependencies(uint32_t) {}
    void PublishVirtualShadowUpgradeUpload() {}
    void InvalidateVirtualShadowUpgradeUploadMappings() {}
    void ClearVirtualShadowUpgradeState() {}
#endif

    static uint32_t BitWordAddress(uint32_t key) { return key >> 5u; }
    static uint32_t BitMask(uint32_t key) { return 1u << (key & 31u); }
    static uint32_t UnpackStreamingRequestPriority(const CLodStreamingRequest& req) { return (req.viewId >> 16u) & 0xffffu; }

    // One pass of the service. The pages are CLodPageStreamer's; the order is that of its functions.
    void RunStreamingServiceWork();
    void BeginServiceTick();
    void ProcessStreamingDomainEvents();
    void RebuildStreamingDomainFromSnapshot(ICLodGeometryStorage* meshManager);
    void ProcessReadbacks();
    void LaunchArmedDirectStorageReads();
    uint32_t ReadBudget(uint32_t requestBudget) const;
    void MovePages();
    void PublishServiceStats();
    void WriteStreamingTraceReport();

    // The bits and page maps that traversal reads until it reads the directories (stage 7 of BasicRenderer docs/clod-unified-parts-plan.md):
    // written here alone, from what the streamer tells the GPU.
    void WriteOldTables(const CLodPageStreamer::Change& change);
    void SetGroupResidentBit(uint32_t groupIndex, bool resident);
    bool IsGroupResident(uint32_t groupIndex) const;
    void EnsureStreamingStorageCapacity(uint32_t requiredGroupCount);
    void QueuePendingNonResidentBitsUpload();
    void CreateResidencyStorage(uint32_t capacity);
    void PublishFilledResidencyStorages(uint64_t completedBatchId);
    uint32_t BoundResidencyCapacity(const org::clod::CLodFrame& frame) const;
    void MarkStreamingNonResidentBitsDirtyWord(uint32_t wordAddress);
    void MarkStreamingNonResidentBitsDirtyAll();
    // The next run of changed words; with everythingLeft, all the rest and the words between, which are the same on the GPU.
    bool TryConsumeStreamingNonResidentBitsUpload(std::vector<uint32_t>& outBits, uint32_t& outFirstWord, uint32_t maxWords, bool everythingLeft);

    // These visit everything, so only on request.
    // ORGCLOD_STREAMING_VALIDATE=1: the streamer's own state, what the GPU was told, and that the old bits say the same; and that every
    // group with its bit has all groups it refines from.
    void ValidateResidency();
    // ORGCLOD_PAGE_SLAB_VALIDATE=1 or 2, when slabs went: no page is in them.
    void ValidateGoneSlabs();
    // ORGCLOD_PAGE_POOL_USE=1, now and then, if it changed: slabs and pages of each size class.
    void LogPagePoolUse();

#if CLOD_WITH_VIRTUAL_SHADOWS
    void RecordVirtualShadowUpgradeDependencies(
        std::span<const org::vsm::VsmPredictedPage> dependencies);
    void QueueVirtualShadowReadyDependency(const VirtualShadowDependency& dependency);
    bool InsertVirtualShadowDependency(
        VirtualShadowDependencyBucket& bucket,
        const VirtualShadowDependency& dependency);
    VirtualShadowDependencyBucket& GetOrCreateVirtualShadowDependencyBucket(uint32_t page);
    void RehashVirtualShadowDependencyBucket(
        VirtualShadowDependencyBucket& bucket,
        size_t capacity);
    std::vector<VirtualShadowDependency> RemoveVirtualShadowDependencyBucket(uint32_t page);
    void RecycleVirtualShadowDependencies(std::vector<VirtualShadowDependency>&& dependencies);
    // The page is usable, or is another part's now: what waited for it is drawn again.
    void QueueVirtualShadowUpgradeForPromotion(uint32_t page);
    // The page is not usable any more: nothing that is drawn waits for it.
    void DropVirtualShadowDependencies(uint32_t page);
    void PublishVirtualShadowUpgradeUpload();
    void InvalidateVirtualShadowUpgradeUploadMappings();
    void ClearVirtualShadowUpgradeState();
#endif

    void StreamingDrainTask(const org::clod::CLodTaskContext& context);
    // Takes the readbacks that arrived up to a fence value, in their order. The value that is done with.
    uint64_t DecodeReadbackSlots(uint64_t completedFence);
    void ScheduleStreamingDrain();
    void RequestStreamingFrameWork();
    void PublishStreamingFrameWorkForFrame();
    void ClearStreamingUploadFunction(ICLodGeometryStorage* meshManager);
    void InstallStreamingUploadFunction(ICLodGeometryStorage* meshManager);
    bool PublishRetainedUploadBatch();
    void SealStreamingUploadBatch();
    void ObserveUploadBatchTickets();
    // The newest batch that has arrived, with all before it.
    uint64_t ArrivedUploadBatch() const;
    void PublishActiveGroupSnapshot();
    void StartStreamingService();
    void StopStreamingService();
    void ResetStreamingStateForShutdown();
    // Forgets the readbacks in flight: they copy the old graph's feedback, on its queues. Their requests are advisory and
    // will be made again.
    void DiscardGraphReadbacks();

    // Non-resident bitset allocations, newest last. A capacity increase is a new
    // allocation that the worker fills through its upload batches and publishes
    // as a CLodResidencyStorage revision once that fill completes; it never
    // resizes a bitset a frame may be reading. Every allocation a published
    // state can still bind keeps receiving residency changes in the same batches
    // as the newest, so page reuse remains ordered after every reader.
    struct ResidencyStorage {
        uint32_t capacity = 0;
        std::shared_ptr<org::Buffer> retained; // until published
        std::weak_ptr<org::Buffer> buffer;
        bool fillQueued = false;
        uint64_t fillBatchId = 0;
        bool published = false;
    };
    std::vector<ResidencyStorage> m_residencyStorages; // streaming worker
    // Frames bind the bitset of their published geometry cut; before the first
    // cut this falls back to the initial allocation.
    std::shared_ptr<org::clod::ICLodNonResidentBitsBinding> m_nonResidentBits;
    std::shared_ptr<org::Buffer> m_initialResidencyStorage; // resolver fallback
    // The attached graph's binding (AttachGraph). Changed only while the service is stopped.
    std::shared_ptr<CLodStreamingGraphBinding> m_binding;

    std::vector<uint32_t> m_streamingNonResidentBitsCpu;
    uint32_t m_streamingResidentGroupsCount = 0u;
    uint32_t m_streamingActiveGroupScanCount = 0u;
    uint32_t m_streamingStorageGroupCapacity = CLodStreamingInitialGroupCapacity;
    std::atomic<uint32_t> m_streamingGpuStorageGroupCapacity{CLodStreamingInitialGroupCapacity};
    bool m_streamingNonResidentBitsUploadPending = false;
    bool m_activeGroupSnapshotPending = true;
    std::vector<uint32_t> m_streamingNonResidentBitsDirtyWords;
    std::vector<uint8_t> m_streamingNonResidentBitsDirtyWordFlags;
    size_t m_streamingNonResidentBitsDirtyWordCursor = 0u;
    bool m_streamingNonResidentBitsDirtyWordsSorted = true;

    CLodStreamingTrace m_trace;
    CLodPageStreamer m_streamer;
    std::shared_ptr<org::services::memory::MemoryShares::Client> m_memoryClient; // of the host's shares, if it has any
    uint64_t m_idlePageMs = 60000u; // CLodPageStreamer::Tick::idleMs, while memory is not short. ORGCLOD_PAGE_IDLE_SECONDS
    CLodUseReportReader m_useReports;
    uint64_t m_streamingTick = 0u;
    std::function<double()> m_seconds = [start = std::chrono::steady_clock::now()] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    uint64_t m_prevTotalStreamedBytes = 0u;
    uint32_t m_decodedRequestsThisTick = 0u;
    uint32_t m_begunLoadsThisTick = 0u;
    uint64_t m_residencyViolationCount = 0u;
    std::string m_lastPoolUse;
    // ORGCLOD_SOURCE_GROUP_VALIDATION=1, over the readbacks so far.
    uint64_t m_sourceGroupsChecked = 0u;
    uint64_t m_sourceGroupsMismatched = 0u;

    uint32_t m_streamingReadbackRingSize = 3u;
    uint32_t m_streamingCpuUploadBudgetRequests = 0u;
    ICLodGeometryStorage* m_geometryStorage = nullptr;
    // The uint32_t setting, widened (org::clod::CLodIntSettingGetter).
    std::function<int64_t()> m_getStreamingCpuUploadBudgetRequests;
    CLodPriorityMode m_priorityMode = CLodPriorityMode::Max;

#if CLOD_WITH_VIRTUAL_SHADOWS
    struct VirtualShadowPageKey {
        uint32_t physicalPageIndex = 0u;
        uint32_t allocationGeneration = 0u;
        uint32_t contentGeneration = 0u;
        bool operator==(const VirtualShadowPageKey&) const = default;
    };
    struct VirtualShadowDependency {
        org::vsm::VsmPageToken page{};
        uint32_t residencyGeneration = 1u; // of the shadow's record; nothing reads it
    };
    struct VirtualShadowDependencyBucket {
        uint32_t dependencyCount = 0u;
        std::vector<VirtualShadowDependency> dependencies;
    };
    enum class VirtualShadowUpgradeUploadState : uint8_t {
        Free,
        Filling,
        Published,
    };
    struct VirtualShadowUpgradeUploadSlot {
        std::shared_ptr<org::Buffer> buffer;
        void* mapped = nullptr;
        uint64_t mappedBackingGeneration = 0u;
        std::atomic<VirtualShadowUpgradeUploadState> state{
            VirtualShadowUpgradeUploadState::Free};
        std::atomic<uint32_t> inputCount{0u};
    };
    static constexpr uint32_t VirtualShadowUpgradeUploadSlotCapacity = 8u;
    // By the page (CLodPackEntryName) that the shadow pages are drawn again for, once it is usable.
    std::unordered_map<uint32_t, VirtualShadowDependencyBucket> m_virtualShadowDependencyBuckets;
    uint64_t m_virtualShadowActiveDependencyPairCount = 0u;
    uint64_t m_virtualShadowActiveDependencySlotCount = 0u;
    std::vector<std::vector<VirtualShadowDependency>> m_virtualShadowDependencyBucketPool;
    std::vector<VirtualShadowDependency> m_virtualShadowReadyByPhysicalPage;
    std::vector<uint8_t> m_virtualShadowReadyFlagsByPhysicalPage;
    std::vector<uint32_t> m_virtualShadowReadyTouchedPhysicalPages;
    std::vector<org::vsm::VsmPredictedPage> m_virtualShadowReadbackBatchScratch;
    std::vector<uint32_t> m_virtualShadowMissingPagesScratch;
    std::array<std::shared_ptr<VirtualShadowUpgradeUploadSlot>, VirtualShadowUpgradeUploadSlotCapacity>
        m_virtualShadowUpgradeUploadSlots;
    uint32_t m_virtualShadowUpgradeUploadSlotCount = 0u;
    VirtualShadowUpgradeQueue m_virtualShadowUpgradeQueue;
    CLodVirtualShadowUpgradeQueueStats m_virtualShadowUpgradeStats;
#endif

    std::vector<org::clod::CLodStreamingDomainEvent> m_streamingDomainEventScratch;
    // A newly-created streaming owner has not consumed the already-live mesh
    // domain. Incremental domain events are not replayable, so its first update
    // must bootstrap residency from MeshManager's authoritative snapshot.
    bool m_streamingDomainFullResetPending = true;
    std::atomic<uint32_t> m_requestedActiveBranches{ 3u };

    struct StreamingWakeState {
        std::mutex mutex;
        CLodStreamingSystem* owner = nullptr;
    };
    std::shared_ptr<StreamingWakeState> m_streamingWakeState =
        std::make_shared<StreamingWakeState>();
    std::atomic<uint64_t> m_streamingServiceEpoch{1};
    std::atomic<bool> m_streamingServiceRunning{false};
    uint64_t m_streamingServicePublishedGeneration = 0;
    uint32_t m_publishedActiveGroupScanCount = 0;
    BoundedSpscQueue<CLodActiveGroupsSnapshot, 4> m_activeGroupsSnapshotQueue;
    std::optional<CLodActiveGroupsSnapshot> m_retainedActiveGroupsSnapshot;

    BoundedSpscQueue<std::shared_ptr<CLodUploadBatch>, 16> m_uploadBatchQueue;
    std::shared_ptr<CLodUploadBatch> m_retainedUploadBatch;
    // Sealed and not yet known to have arrived, in the order they were sealed.
    std::vector<std::shared_ptr<CLodUploadBatch>> m_outstandingUploadBatches;
    std::atomic<uint64_t> m_nextUploadBatchId{0};
    uint64_t m_uploadBatchGeneration = 1;
    uint64_t m_cancelledUploadBatchCount = 0;
    uint64_t m_replayedUploadBatchCount = 0;

    // Self-managed readback pipeline 
    // Dedicated fence signalled when a readback copy completes on the copy queue.
    rhi::TimelinePtr m_streamingReadbackFencePtr;
    rhi::Timeline m_streamingReadbackFenceHandle;
    std::atomic<uint64_t> m_streamingReadbackFenceCounter{0};
    std::atomic<uint64_t> m_streamingReadbackDiscardedFenceCounter{0};
    rhi::TimelinePtr m_streamingUploadCompletionFencePtr;
    rhi::Timeline m_streamingUploadCompletionFenceHandle;
    std::atomic<uint64_t> m_streamingUploadCompletionFenceCounter{0};
    std::shared_ptr<rhi::TimelinePtr> m_directStorageLaunchFencePtr;
    rhi::Timeline m_directStorageLaunchFenceHandle;
    std::atomic<uint64_t> m_directStorageLaunchFenceCounter{0};
    // Worker publishes launch demand; the graph thread supplies the queue
    // fence, and the worker consumes it after completion.
    std::atomic<bool> m_directStorageLaunchRequested{false};
    std::atomic<uint64_t> m_directStorageArmedLaunchFenceValue{0};

    struct ReadbackStagingSlot {
        enum class State : uint8_t { Free, Recording, Submitted, Decoding };
        CLodReadbackBuffers staging;
        uint64_t fenceValue = 0;
        std::atomic<State> state{State::Free};
        // Whether the copy failed on the host's submission thread, as for CLodUploadTicket: false until SubmitTo has the flag.
        std::shared_ptr<const std::atomic<bool>> failed;
        std::atomic<bool> outcomeKnown{true};
    };
    std::deque<ReadbackStagingSlot> m_readbackStagingSlots; // never moved: the slots are shared with the graph's thread
    uint32_t m_readbackStagingCursor = 0;
    uint64_t m_readbackSlotFullEvents = 0;
    bool m_virtualShadowFeedbackLossPending = false;
    uint64_t m_virtualShadowFeedbackRecoveryRequests = 0u;

    // Serial scheduler-owned streaming coordinator. GPU completion is polled
    // by frame/service kicks; this task never waits on a fence.
    std::shared_ptr<org::clod::ICLodTaskScope> m_streamingTaskScope;
    std::atomic<bool> m_streamingDrainScheduled{false};
    std::atomic<bool> m_streamingServiceStop{false};
    uint64_t m_streamingLastProcessedFence = 0;
    uint64_t m_streamingObservedServiceEpoch = 0;
    uint64_t m_streamingLastLongSliceDiagnosticMs = 0;
    // From the readbacks, until the next service pass.
    std::vector<CLodDecodedRequest> m_decodedRequests;
    std::vector<std::vector<uint32_t>> m_decodedUseReports;

    // Whether the attached graph sorts the feedback before the readback (its binding has the sort scratch).
    bool m_parallelSortAvailable = false;

    // Staging for async CLod streaming uploads. Their queue is the attached graph's (CLodStreamingGraphBinding).
    std::unique_ptr<CLodUploadStream> m_uploadStream;
};

} // namespace org::clod
