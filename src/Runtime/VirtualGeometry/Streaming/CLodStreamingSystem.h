#pragma once

#include <algorithm>
#include <atomic>
#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include "Render/RenderGraph/RenderGraphExtension.h"
namespace org { class RenderGraph; class ExternalClient; }
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "VirtualGeometry/Streaming/CLodPageLRU.h"
#include "VirtualGeometry/Streaming/CLodStreamingGraphBinding.h"
#include "VirtualGeometry/Streaming/CLodUploadStream.h"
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
    // are pinned, and streaming parents follow the voxel branch while it is active. Applied by the streaming service.
    void SetActiveBranches(uint32_t branches) noexcept { m_requestedActiveBranches.store(branches, std::memory_order_release); }

    void SetPriorityMode(CLodPriorityMode mode) { m_priorityMode = mode; }
    CLodPriorityMode GetPriorityMode() const { return m_priorityMode; }

    void Shutdown();
    // Render thread, after a frame graph build and before that graph's first frame (Renderer::PublishFrameBuild): the
    // service now runs with this graph's binding. Keeps residency, the LRU, pending disk work and upload batches. Drops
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
    void PublishVirtualShadowUpgradeUpload() {}
    void InvalidateVirtualShadowUpgradeUploadMappings() {}
    void ClearVirtualShadowUpgradeState() {}
#endif

    enum class CLodPhysicalPageState : uint8_t {
        Free,
        Resident,
        PreAllocatedCpuUpload,
        PendingDirectStorageWrite,
        Retiring,
    };

    enum class StreamingRequestState : uint8_t {
        None,
        PendingCpu,
        WaitingForPages,
        DiskIo,
    };

    struct StreamingServiceSummary {
        uint32_t requested = 0;
        uint32_t unique = 0;
        uint32_t applied = 0;
        uint32_t failed = 0;
    };

    struct PendingStreamingRequest {
        CLodStreamingRequest request{};
        uint32_t priority = 0u;
        uint32_t generation = 0u;
        uint64_t lastObservedTick = 0u;
    };

    struct CachedChildGroupLayout {
        uint32_t ownerGroupIndex = 0;
        CLodCache::GroupPayloadLayoutMetadata layout;
    };

    static uint32_t BitWordAddress(uint32_t key);
    static uint32_t BitMask(uint32_t key);
    static uint32_t UnpackStreamingRequestPriority(const CLodStreamingRequest& req);

    bool IsGroupPinned(uint32_t groupIndex) const;
    bool IsGroupActive(uint32_t groupIndex) const;
    bool IsGroupResident(uint32_t groupIndex) const;
    bool UsesPinnedStorage(uint32_t groupIndex) const;
    // Whether one of the group's pages is in pinned storage, also when the group that made it so is another one.
    bool HoldsPinnedPage(uint32_t groupIndex) const;
    bool TryQueuePendingLoadRequest(
        const CLodStreamingRequest& req,
        uint32_t priority,
        uint64_t readbackDecodedNs);
    uint32_t QueueLoadRequestWithParents(
        const CLodStreamingRequest& requestedLoad,
        uint32_t requestedPriority,
        uint64_t readbackDecodedNs);
    // A load that failed because of what was read. After MaxGroupLoadAttempts in a row the group is unloadable: it is reported
    // once and it and its finer groups are not requested again, so the object stays on the coarser groups that are resident.
    void RecordGroupLoadFailure(uint32_t groupIndex);
    // Whether the group, one of its coarser groups is unloadable: then it can never be shown.
    bool IsGroupUnloadable(uint32_t groupIndex);
    // The range's mesh is gone or replaced: its groups may be tried again.
    void ForgetGroupLoadFailures(uint32_t begin, uint32_t end);
    void EnsureStreamingStorageCapacity(uint32_t requiredGroupCount);
    void ProcessStreamingDomainEvents();
    void QueueEarlyLoads(const std::vector<CLodActiveGroupRange>& ranges);
    void RebuildStreamingDomainFromSnapshot(ICLodGeometryStorage* meshManager);
    void ApplyActiveBranches(ICLodGeometryStorage* meshManager, uint32_t branches);
    void ReleaseUnwantedGroup(uint32_t groupIndex, ICLodGeometryStorage* meshManager);
    void InitializeActiveRange(
        ICLodGeometryStorage* meshManager,
        uint32_t begin,
        uint32_t count,
        uint32_t& initializedGroups,
        uint32_t& queuedPinnedGroups);
    void ResetStreamingStateForShutdown();
    bool IsStreamingRequestInProgress(uint32_t groupIndex) const;
    void MarkStreamingRequestPending(uint32_t groupIndex);
    void MarkStreamingRequestWaitingForPages(uint32_t groupIndex);
    void MarkStreamingRequestDiskIo(uint32_t groupIndex);
    void ClearStreamingRequestInProgress(uint32_t groupIndex);
    // Whether the disk pipeline still has the group's read: a request in DiskIo whose completion is neither parked nor committed.
    bool IsGroupReadInFlight(uint32_t groupIndex) const;
    // Pages, page map entries and render metadata are staged: only the upload and coarser groups stand between it and its bit.
    bool IsGroupCommitReady(uint32_t groupIndex) const;
    // ORGCLOD_STREAMING_VALIDATE=1: every resident group's coarser group is resident. Reports what isn't.
    void ValidateResidency(ICLodGeometryStorage* meshManager);
    // With ORGCLOD_PAGE_POOL_USE=1, every kPoolUseLogTicks, if it changed: slabs and pages of each size class. Visits every page.
    void LogPagePoolUse(ICLodGeometryStorage* meshManager);
    // Ends a load whose read is not in flight: gives back its preallocated pages and clears its request.
    void AbandonGroupLoad(uint32_t groupIndex, ICLodGeometryStorage* meshManager);
    uint32_t GetPendingLoadPriority(uint32_t groupIndex) const;
    void SetPendingLoadPriority(uint32_t groupIndex, uint32_t priority);
    void ClearPendingLoadPriority(uint32_t groupIndex);
    void PushOrUpdatePendingStreamingRequest(const CLodStreamingRequest& req, uint32_t priority);
    void ParkStreamingRequestWaitingForPages(const PendingStreamingRequest& pending);
    void RequeueWaitingForPagesRequests(uint32_t maxRequests);
    void RequeuePendingStreamingRequest(const PendingStreamingRequest& pending);
    bool PopHighestPriorityPendingStreamingRequest(PendingStreamingRequest& outRequest);
    bool RemovePendingStreamingRequestAt(
        uint32_t heapIndex,
        PendingStreamingRequest& outRequest);
    void SetGroupUsesPinnedStorage(uint32_t groupIndex, bool usesPinnedStorage);
    void ApplyDiskStreamingCompletions(ICLodGeometryStorage* meshManager);
    void ParkReadyCompletionForSharedPage(
        uint32_t groupIndex,
        uint32_t page,
        uint64_t key,
        org::clod::CLodDiskStreamingCompletion&& completion);
    void ParkReadyCompletionForPageCredit(
        uint32_t groupIndex,
        org::clod::CLodDiskStreamingCompletion&& completion);
    void ParkReadyCompletionForParent(
        uint32_t groupIndex,
        uint32_t parentGroupIndex,
        org::clod::CLodDiskStreamingCompletion&& completion);
    void StoreReadyStreamingCompletion(
        uint32_t groupIndex,
        org::clod::CLodDiskStreamingCompletion&& completion);
    void WakeReadyPageCreditWaiters(uint32_t availablePageCredits);
    void PruneStaleReadyStreamingCompletions(uint32_t maxCompletions);
    void LogStuckReadyStreamingCompletions();
    void WakeReadyCompletionsForPage(uint32_t page, uint64_t key);
    void WakeReadyCompletionsForParent(
        uint32_t parentGroupIndex,
        std::vector<org::clod::CLodDiskStreamingCompletion>*
            immediateCompletions = nullptr);
    void CommitPendingResidencyPromotions(ICLodGeometryStorage* meshManager);
#if CLOD_WITH_VIRTUAL_SHADOWS
    void RecordVirtualShadowUpgradeDependencies(
        std::span<const org::vsm::VsmPredictedPage> dependencies);
    void QueueVirtualShadowReadyDependency(const VirtualShadowDependency& dependency);
    bool InsertVirtualShadowDependency(
        VirtualShadowDependencyBucket& bucket,
        const VirtualShadowDependency& dependency);
    VirtualShadowDependencyBucket& GetOrCreateVirtualShadowDependencyBucket(
        uint32_t groupIndex);
    void RehashVirtualShadowDependencyBucket(
        VirtualShadowDependencyBucket& bucket,
        size_t capacity);
    std::vector<VirtualShadowDependency> RemoveVirtualShadowDependencyBucket(
        uint32_t groupIndex);
    void QueueVirtualShadowUpgradeForPromotion(uint32_t groupIndex);
    void PublishVirtualShadowUpgradeUpload();
    void InvalidateVirtualShadowUpgradeUploadMappings();
    void ClearVirtualShadowUpgradeState();
#endif
    void ReconcileStaleDiskIoRequests(ICLodGeometryStorage* meshManager);
    bool PromoteGroupPagesAfterUploadDrain(uint32_t groupIndex);
    void EnsureStreamingDiagnosticsCapacity(uint32_t requiredGroupCount);
    // Lists a group whose diagnostics just became active, so the per-pass stats visit active groups only.
    void TrackActiveStreamingDiagnostic(uint32_t groupIndex);
    void RecordStreamingRequestObserved(
        uint32_t groupIndex,
        uint32_t priority,
        uint64_t readbackDecodedNs);
    void RecordStreamingRequestQueued(uint32_t groupIndex);
    void RecordStreamingDuplicateRequest(uint32_t groupIndex);
    void RecordStreamingDiskQueued(uint32_t groupIndex);
    void RecordStreamingCompletion(uint32_t groupIndex, const org::clod::CLodDiskStreamingCompletion& completion);
    void RecordStreamingUploadQueued(uint32_t groupIndex, uint64_t bytes);
    void RecordStreamingCommitQueued(uint32_t groupIndex);
    void RecordStreamingUploadSubmitted(uint32_t groupIndex);
    void RecordStreamingPromoted(uint32_t groupIndex);
    void RecordStreamingTerminal(uint32_t groupIndex);
    void CompleteStreamingRequestTrace(uint32_t groupIndex, bool resident);
    void WriteStreamingRequestTraceReport();
    void AccumulateStreamingDiagnostics(CLodStreamingOperationStats& stats);
    void QueuePendingNonResidentBitsUpload();
    void CreateResidencyStorage(uint32_t capacity);
    void PublishFilledResidencyStorages(uint64_t completedBatchId);
    uint32_t BoundResidencyCapacity(const org::clod::CLodFrame& frame) const;
    bool IsPhysicalPageResidentForKey(uint32_t page, uint64_t key) const;
    bool IsPhysicalPagePendingForKey(uint32_t page, uint64_t key) const;
    uint32_t GetPendingMeshPageRefCount(uint32_t page, uint64_t key) const;
    void AddPendingMeshPageReference(uint32_t page, uint64_t key);
    void ReleasePendingMeshPageReference(uint32_t page, uint64_t key);
    bool SetGroupResidentBit(uint32_t groupIndex, bool resident);
    void ForceGroupNonResident(uint32_t groupIndex, ICLodGeometryStorage* meshManager, bool clearPageMapEntries);
    void ForceGroupAndDescendantsNonResident(
        uint32_t groupIndex,
        ICLodGeometryStorage* meshManager,
        bool clearPageMapEntries);
    // The groups a group's resident bit waits for: those whose clusters refine into it, all of them (GetCLodParentGroups).
    std::span<const uint32_t> ParentGroups(uint32_t groupIndex);
    void ForgetParentGroups(); // when a mesh or the active branches change
    bool AreParentsResident(uint32_t groupIndex);
    // A parent that is neither resident nor about to be (IsGroupCommitReady).
    std::optional<uint32_t> FindUnavailableParent(uint32_t groupIndex);
    // Appends the group's missing ancestors, each after its own parents. What is above a resident group is resident.
    void AppendMissingAncestors(uint32_t groupIndex, std::vector<uint32_t>& outGroups);
    // Sorts items, each with a group, so that a group comes after its missing ancestors; otherwise they keep their order.
    template <class Item, class GroupOf>
    void SortParentsFirst(std::vector<Item>& items, const GroupOf& groupOf) {
        std::unordered_map<uint32_t, uint32_t> depths; // resident groups wait for nothing
        const auto depthOf = [&](const auto& self, uint32_t group) -> uint32_t {
            if (IsGroupResident(group)) {
                return 0u;
            }
            if (const auto known = depths.find(group); known != depths.end()) {
                return known->second;
            }
            uint32_t depth = 0u;
            for (const uint32_t parent : ParentGroups(group)) {
                depth = std::max(depth, self(self, parent));
            }
            depths.emplace(group, depth + 1u);
            return depth + 1u;
        };
        for (const Item& item : items) {
            depthOf(depthOf, groupOf(item));
        }
        const auto known = [&](const Item& item) {
            const auto it = depths.find(groupOf(item));
            return it != depths.end() ? it->second : 0u;
        };
        std::ranges::stable_sort(items, {}, known);
    }
    void TouchGroupPages(uint32_t groupIndex);
    void PrefetchChildGroupLayouts(uint32_t parentGroupIndex, ICLodGeometryStorage* meshManager);
    void InstallPrefetchedChildGroupLayouts(
        uint32_t parentGroupIndex,
        std::vector<org::clod::CLodPrefetchedChildLayout>&& prefetchedLayouts);
    void EvictPrefetchedChildLayoutsForOwner(uint32_t ownerGroupIndex);
    void ClearPrefetchedChildLayouts();
    void PollCompletedReadbackSlots();
    void StreamingDrainTask(const org::clod::CLodTaskContext& context);
    void ScheduleStreamingDrain();
    void ProcessStreamingRequestsBudgeted();
    void RequestStreamingFrameWork();
    void PublishStreamingFrameWorkForFrame();
    void RunStreamingServiceWork();
    void ClearStreamingUploadFunction(ICLodGeometryStorage* meshManager);
    void InstallStreamingUploadFunction(ICLodGeometryStorage* meshManager);
    bool PublishRetainedUploadBatch();
    void SealStreamingUploadBatch();
    void ObserveUploadBatchTickets();
    void ApplyArrivedUploadBatch(const CLodUploadBatch& batch, uint64_t completedFenceValue);
    void PublishActiveGroupSnapshot();
    void StartStreamingService();
    void StopStreamingService();
    // Forgets the readbacks in flight: they copy the old graph's feedback, on its queues. Their requests are advisory and
    // will be made again.
    void DiscardGraphReadbacks();

    // Page-level LRU helpers
    void InitializePageLru(ICLodGeometryStorage* meshManager);
    void EnsurePageTrackingCapacity(ICLodGeometryStorage* meshManager);
    struct PagePopFailureStats {
        uint32_t scanned = 0;
        uint32_t scanLimit = 0;
        uint32_t evictionBudgetLimit = 0;
        uint32_t evictionsUsed = 0;
        uint32_t rejectedUncommittedRef = 0;
        uint32_t rejectedProtected = 0;
        uint32_t rejectedPendingWrite = 0;
        uint32_t rejectedHierarchy = 0;
        uint32_t rejectedEvictFailed = 0;
        uint32_t rejectedEvictionBudget = 0;
        uint32_t rejectedDirtyMetadata = 0;
        uint32_t evicted = 0;
        uint32_t freeClean = 0;
        bool classTooSmall = false; // everything it could evict is in use
    };
    std::vector<uint32_t> PopFreePages(
        std::span<const uint32_t> pageSizeBytes,
        ICLodGeometryStorage* meshManager,
        PagePopFailureStats* outStats = nullptr);
    CLodPageLRU& PageLruForPage(uint32_t page);
    const CLodPageLRU& PageLruForPage(uint32_t page) const;
    uint32_t TotalPageLruSize() const;
    void ReleaseOwnedPagesForGroup(uint32_t groupIndex, ICLodGeometryStorage* meshManager);
    void ReleaseGroupResidency(uint32_t groupIndex, ICLodGeometryStorage* meshManager, bool clearPageMapEntries);
    void RetirePhysicalPage(uint32_t page, ICLodGeometryStorage* meshManager, bool pinned);
    void DrainRetiredPhysicalPages(ICLodGeometryStorage* meshManager);
    // Once per tick, between two updates of the protection, so that pages in use can leave a slab, too: opens and closes the pool's slabs,
    // evicts what is in a slab that changes class, and loads pinned groups that waited for memory.
    void AdvancePageSlabs(ICLodGeometryStorage* meshManager);
    void EvictLeavingPages(PagePool& pool, ICLodGeometryStorage* meshManager);
    void RetryPinnedGroups(PagePool& pool, ICLodGeometryStorage* meshManager, bool newPages);
    void ValidateGoneSlabs(const PagePool& pool, std::span<const std::pair<uint32_t, uint32_t>> gone) const;
    // The pool's counts of cold pages, for the choice of the slab that changes class. A page is noted when it stops being protected and
    // looked at once, kPageColdIdleTicks later.
    void AdvancePageCooling(PagePool& pool);
    void SetPageCold(uint32_t page, bool cold);
    bool IsPageIdleFor(uint32_t page, uint64_t ticks) const noexcept {
        const uint64_t lastUse = page < m_pageLastUseTick.size() ? m_pageLastUseTick[page] : 0u;
        return m_streamingDiagnosticTick >= lastUse + ticks;
    }
    bool IsPageProtected(uint32_t page) const noexcept {
        return page < m_pageProtectedUpdate.size() && m_pageProtectedUpdate[page] == m_protectionUpdate;
    }
    bool IsPhysicalPageRetired(uint32_t page);
    bool IsPhysicalPagePinnedStorage(uint32_t page) const;
    uint64_t StreamingUploadVisibilityDelayTicks() const;
    void RecordNonResidentBitsUploadQueued();
    void LogPageOverwriteInvariant(
        uint32_t page,
        uint32_t newGroupIndex,
        uint32_t segmentIndex,
        uint64_t meshPageKey,
        const char* reason) const;
    bool DoesGroupReferencePhysicalPage(uint32_t groupIndex, uint32_t page) const;
    bool DoesGroupReferencePageKey(uint32_t groupIndex, uint32_t page, uint64_t key) const;
    uint32_t CountResidentGroupsForPageKey(uint32_t page, uint64_t key) const;
    uint32_t FindResidentGroupForPageKey(uint32_t page, uint64_t key) const;
    uint32_t ScrubStaleResidentGroups(uint32_t page);
    void ProtectGroupAndAncestors(uint32_t groupIndex);
    void BeginPageProtectionUpdate();
    bool MarkGroupProtectedThisUpdate(uint32_t groupIndex);
    void MarkPageProtectedThisUpdate(uint32_t page);
    bool IsPhysicalPageCleanForFreshAllocation(uint32_t page) const;
    bool IsPhysicalPageEvictable(uint32_t page) const;
    bool EvictPhysicalPage(uint32_t page, ICLodGeometryStorage* meshManager);
    void MarkStreamingNonResidentBitsDirtyWord(uint32_t wordAddress);
    void MarkStreamingNonResidentBitsDirtyAll();
    // The next run of changed words; with everythingLeft, all the rest and the words between, which are the same on the GPU.
    bool TryConsumeStreamingNonResidentBitsUpload(std::vector<uint32_t>& outBits, uint32_t& outFirstWord, uint32_t maxWords, bool everythingLeft);
    void MarkStreamingActiveGroupsBitsDirty();

    struct PreAllocatedPages {
		std::vector<uint32_t> pagesBySegment; // segment index to page ID
        std::vector<bool> segmentNeedsFetch;  // true = need disk data; false = reused still-valid page
        std::vector<uint64_t> meshPageKeys;    // physical page identity key for each page slot
        uint32_t requestGeneration = 0u;
        uint32_t segmentCount = 0;
        bool usesPinnedStorage = false;
    };

    struct CommittedGroupPageMap {
        std::vector<PagePool::PageAllocation> pageAllocations;
        std::vector<GroupPageMapEntry> pageMapEntries;
        uint64_t commitTick = 0u;
        // The newest upload batch sealed before the commit: only a later one carries the group's pages.
        uint64_t lastSealedUploadBatchId = 0u;
    };

    PreAllocatedPages PreAllocatePagesForGroup(uint32_t groupIndex, const org::clod::CLodGroupStreamingInfo& info, ICLodGeometryStorage* meshManager);
    PreAllocatedPages PreAllocatePagesForGroup(
        uint32_t groupIndex,
        uint32_t groupsBase,
        std::span<const uint32_t> meshPageIndices,
        std::span<const uint32_t> meshPageBlobSizes,
        ICLodGeometryStorage* meshManager,
        bool buildMeshPageKeys = true);
    bool AssignPagesToGroup(uint32_t groupIndex, const PreAllocatedPages& pages, ICLodGeometryStorage* meshManager);
    void ReleasePreAllocatedPages(const PreAllocatedPages& pages, ICLodGeometryStorage* meshManager);
    bool ValidateRenderableCompletion(
        uint32_t groupIndex,
        const PreAllocatedPages& pages,
        const org::clod::CLodDiskStreamingCompletion& completion,
        uint32_t expectedPageCount,
        ICLodGeometryStorage* meshManager) const;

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
    std::vector<uint32_t> m_streamingActiveGroupsBitsCpu;
    std::vector<uint32_t> m_streamingPinnedGroupsBitsCpu;
    std::vector<uint32_t> m_streamingResidencyInitializedBitsCpu;
    std::vector<uint32_t> m_usedGroupsBitsCpu; // groups reported as visible by the GPU last frame
    std::vector<uint32_t> m_usedGroupsWordsCpu;
    std::vector<uint64_t> m_groupLastUsedTick;
    std::vector<uint32_t> m_recentlyUsedGroupsCpu;
    std::vector<uint8_t> m_recentlyUsedGroupTrackedCpu;
    // ParentGroups' lists, each behind its length, in the storage below. Null until asked for.
    std::vector<const uint32_t*> m_parentGroupsByGroup;
    std::pmr::monotonic_buffer_resource m_parentGroupsStorage;
    std::vector<uint32_t> m_parentGroupsScratch;
    // For walks over ancestors: the last one that came by a group. VisitAncestor says whether this one is the first to.
    void BeginAncestorWalk();
    bool VisitAncestor(uint32_t groupIndex);
    std::vector<uint32_t> m_ancestorVisitByGroup;
    uint32_t m_ancestorVisit = 0u;
    uint64_t m_residencyViolationCount = 0u;
    // ORGCLOD_SOURCE_GROUP_VALIDATION=1, over the readbacks so far.
    uint64_t m_sourceGroupsChecked = 0u;
    uint64_t m_sourceGroupsMismatched = 0u;
    std::unordered_map<uint32_t, CachedChildGroupLayout> m_prefetchedChildLayoutsByGroup;
    std::unordered_map<uint32_t, std::vector<uint32_t>> m_prefetchedChildLayoutKeysByOwner;
    std::unordered_set<uint32_t> m_errorOverriddenGroups; // groups whose GPU error is currently 0
    std::array<CLodPageLRU, PagePool::GetPageSizeClassCount()> m_pageLrus;
	std::vector<int32_t> m_pageOwnerGroup;       // page ID to group global index (-1 = unowned)
	std::vector<uint32_t> m_pageOwnerSegment;    // page ID to segment index within owning group
    std::vector<CLodPhysicalPageState> m_pageState;
    static constexpr uint64_t kRetireAfterUpload = ~uint64_t{ 0 };   // waits for the upload of the non-resident bits; its delay starts then
    std::vector<uint64_t> m_pageRetireAfterTick;
    std::vector<uint8_t> m_pageRetirePinned;
    std::vector<uint8_t> m_pagePinnedStorage;
    std::vector<uint64_t> m_pageReuseRequiresNonResidentEpoch;
    std::vector<uint64_t> m_pageReuseNonResidentQueuedTick;
    std::vector<uint64_t> m_pageReuseUploadFenceValue;
    std::vector<uint32_t> m_retiringPhysicalPages;
    std::vector<uint32_t> m_retiringPagesAwaitingUploadFence;
    std::vector<uint32_t> m_pendingPageOwnerGroup;
    std::vector<uint32_t> m_pendingPageOwnerSegment;
    std::vector<uint64_t> m_pageOwnerMeshPageKey;
    std::vector<std::unordered_set<uint32_t>> m_pageResidentGroups;
    std::vector<uint32_t> m_pageProtectedUpdate; // the last update of the protection that protected the page
    uint32_t m_protectionUpdate = 1u;
    std::vector<uint64_t> m_pageLastUseTick; // Streaming tick a page was last protected (used) or allocated.
    std::vector<uint8_t> m_pageCold; // Counted as cold in its slab.
    std::vector<uint8_t> m_pageRetiringCounted; // Counted in m_retiringPagesByClass.
    struct CoolingPage {
        uint32_t page = 0;
        uint64_t since = 0;
    };
    std::deque<CoolingPage> m_coolingPages;
    // By class: streaming pages on their way to being free, and pages that requests of this tick did not get. No more is evicted than the
    // second asks for beyond the first.
    std::array<uint32_t, PagePool::kPageSizeClassCount> m_retiringPagesByClass{};
    std::array<uint32_t, PagePool::kPageSizeClassCount> m_missedPagesByClass{};
    uint32_t m_leavingSlabNumber = 0;          // the slab whose pages are being evicted (PagePool::Leaving)
    uint32_t m_leavingSlabCursor = 0;
    std::vector<uint32_t> m_leavingPages;      // of that slab, became resident since the cursor came by
    // Pinned groups of ranges that became active before the pool had the pages, and what they need.
    struct WaitingPinnedGroup {
        uint32_t groupIndex = 0;
        std::array<uint32_t, PagePool::kPageSizeClassCount> bytes{};
    };
    std::deque<WaitingPinnedGroup> m_waitingPinnedGroups;
    std::array<uint64_t, PagePool::kPageSizeClassCount> m_waitingPinnedBytes{};
    std::array<uint32_t, PagePool::kPageSizeClassCount> m_pinnedShortfall{}; // of the last pinned group that got no pages
    // Mesh pages that were evicted and not read again since, with the time, for PagePool::Traffic.
    std::unordered_map<uint64_t, uint64_t> m_evictedMeshPageMs;
    uint64_t m_streamedPageBytesTotal = 0; // Streaming pages handed out since start: far past the pool's size means churn.
    // Idle ticks after which a page counts as stale (evicted before the pool grows), cold (evicted once it can't) or warm (evicted
    // rather than refusing).
    static constexpr uint64_t kPageStaleIdleTicks = 3600u;
    static constexpr uint64_t kPageColdIdleTicks = 60u;
    static constexpr uint64_t kPageWarmIdleTicks = 16u;
    static constexpr uint64_t kPoolUseLogTicks = 300u;
    std::string m_lastPoolUse;
    std::vector<uint32_t> m_pagesProtectedThisUpdate;
    std::vector<uint32_t> m_pagesProtectedLastUpdate;
    std::unordered_map<uint32_t, std::vector<uint32_t>> m_groupOwnedPages; // group to page IDs by segment (~0u = no page)
    std::unordered_map<uint32_t, std::vector<uint64_t>> m_groupOwnedMeshPageKeys; // group to mesh-page keys by page slot
    std::unordered_map<uint32_t, CommittedGroupPageMap> m_groupCommittedPageMaps;
    std::unordered_map<uint64_t, uint32_t> m_residentMeshPageToPhysicalPage;
    std::unordered_map<uint64_t, uint32_t> m_residentMeshPageRefCounts;
    std::unordered_map<uint64_t, uint32_t> m_pendingMeshPageToPhysicalPage;
    std::unordered_map<uint64_t, uint32_t> m_pendingMeshPageRefCounts;
    std::unordered_map<uint32_t, PreAllocatedPages> m_preAllocatedPagesByGroup;
    std::unordered_map<uint32_t, org::clod::CLodDiskStreamingCompletion> m_readyStreamingCompletionsByGroup;
    std::vector<uint32_t> m_readyStreamingCompletionRetryGroups;
    std::vector<uint8_t> m_readyStreamingCompletionRetryQueuedByGroup;
    std::vector<uint32_t> m_readyStreamingCompletionPageCreditWaitGroups;
    std::vector<uint8_t>
        m_readyStreamingCompletionPageCreditWaitQueuedByGroup;
    size_t m_readyStreamingCompletionPageCreditWaitCursor = 0u;
    uint64_t m_readyStreamingCompletionBytes = 0u;
    uint64_t m_peakReadyStreamingCompletionBytes = 0u;
    uint32_t m_peakReadyStreamingCompletionCount = 0u;
    uint64_t m_transactionalChildCompletionAdmissions = 0u;
    uint64_t m_transactionalChildPromotions = 0u;
    std::vector<uint32_t> m_staleReadyCompletionGroupsScratch;
    std::vector<uint32_t> m_readyStreamingCompletionWaitPageByGroup;
    std::vector<uint64_t> m_readyStreamingCompletionWaitKeyByGroup;
    std::vector<uint32_t> m_readyStreamingCompletionWaitGenerationByGroup;
    std::vector<std::vector<uint32_t>> m_readyStreamingCompletionWaitersByPage;
    std::vector<uint32_t> m_readyStreamingCompletionWaitParentByGroup;
    std::vector<uint32_t> m_readyStreamingCompletionWaitParentGenerationByGroup;
    std::unordered_map<uint32_t, std::vector<uint32_t>>
        m_readyStreamingCompletionWaitersByParent;
    std::unordered_set<uint32_t> m_pendingResidencyCommitGroups;
    std::unordered_map<uint32_t, uint64_t> m_pendingResidencyUploadFenceByGroup;
    std::vector<uint32_t> m_residencyGroupsAwaitingUploadFence;
    std::vector<StreamingRequestState> m_streamingRequestStateByGroup;
    std::vector<uint32_t> m_pendingLoadPriorityByGroup;
    std::vector<PendingStreamingRequest> m_waitingForPagesRequests;
    std::vector<uint32_t> m_waitingForPagesRequestIndexByGroup;
    uint32_t m_waitingForPagesRequestCount = 0u;

    struct StreamingDiagnosticsRecord {
        uint64_t requestId = 0u;
        uint64_t readbackDecodedNs = 0u;
        uint64_t cpuQueuedNs = 0u;
        uint64_t diskQueuedNs = 0u;
        uint64_t ioTaskQueuedNs = 0u;
        uint64_t ioTaskStartedNs = 0u;
        uint64_t ioTaskCompletedNs = 0u;
        uint64_t diskCompletedNs = 0u;
        uint64_t uploadQueuedNs = 0u;
        uint64_t commitQueuedNs = 0u;
        uint64_t uploadSubmittedNs = 0u;
        uint64_t residentNs = 0u;
        uint64_t firstRequestTick = 0u;
        uint64_t cpuQueuedTick = 0u;
        uint64_t diskQueuedTick = 0u;
        uint64_t diskCompletedTick = 0u;
        uint64_t uploadQueuedTick = 0u;
        uint64_t commitQueuedTick = 0u;
        uint64_t residentTick = 0u;
        uint64_t lastRequestTick = 0u;
        uint64_t uploadedBytes = 0u;
        uint32_t priority = 0u;
        uint32_t duplicateRequests = 0u;
        uint32_t preallocationDeferrals = 0u;
        uint32_t promotionDeferrals = 0u;
        bool liveAtAdmission = false;
        bool active = false;
    };
    struct CompletedStreamingRequestTrace {
        uint32_t groupIndex = UINT32_MAX;
        bool resident = false;
        StreamingDiagnosticsRecord diagnostics{};
    };
    std::vector<StreamingDiagnosticsRecord> m_streamingDiagnosticsByGroup;
    // Groups whose diagnostics were activated, possibly since cleared (pruned by AccumulateStreamingDiagnostics), and
    // whether each group is in that list. Scanning every group slot per service pass cost about 2 ms at 40k groups.
    std::vector<uint32_t> m_activeStreamingDiagnosticGroups;
    std::vector<uint8_t> m_activeStreamingDiagnosticListed;
    std::vector<CompletedStreamingRequestTrace>
        m_completedStreamingRequestTraces;
    uint64_t m_nextStreamingRequestTraceId = 1u;
    uint64_t m_droppedStreamingRequestTraceCount = 0u;
    uint64_t m_lastReadyCompletionProgressTick = 0u;
    uint32_t m_lastReadyCompletionResidentCount = 0u;
    bool m_stuckReadyCompletionsLogged = false;
    uint32_t m_streamingDiagnosticsDecodedRequestsThisFrame = 0u;
    uint32_t m_streamingDiagnosticsQueuedLoadRequestsThisFrame = 0u;
    uint32_t m_streamingDiagnosticsDuplicateRequestsThisFrame = 0u;
    uint32_t m_streamingDiagnosticsPreallocationDeferralsThisFrame = 0u;
    uint32_t m_streamingDiagnosticsPromotionDeferralsThisFrame = 0u;
    uint32_t m_streamingDiagnosticsCompletionSuccessThisFrame = 0u;
    uint32_t m_streamingDiagnosticsCompletionFailedThisFrame = 0u;
    uint32_t m_streamingDiagnosticsUploadQueuedGroupsThisFrame = 0u;
    uint64_t m_streamingDiagnosticsUploadQueuedBytesThisFrame = 0u;
    uint32_t m_streamingDiagnosticsRequestToUploadSamplesThisFrame = 0u;
    uint64_t m_streamingDiagnosticsRequestToUploadSumThisFrame = 0u;
    uint32_t m_streamingDiagnosticsRequestToUploadWorstThisFrame = 0u;
    uint32_t m_streamingDiagnosticsRequestToUploadWorstGroupThisFrame = 0u;
    uint32_t m_streamingDiagnosticsRequestToResidentSamplesThisFrame = 0u;
    uint64_t m_streamingDiagnosticsRequestToResidentSumThisFrame = 0u;
    uint32_t m_streamingDiagnosticsRequestToResidentWorstThisFrame = 0u;
    uint32_t m_streamingDiagnosticsRequestToResidentWorstGroupThisFrame = 0u;
    uint32_t m_streamingDiagnosticsDiskQueueToCompleteSamplesThisFrame = 0u;
    uint64_t m_streamingDiagnosticsDiskQueueToCompleteSumThisFrame = 0u;
    uint32_t m_streamingDiagnosticsDiskQueueToCompleteWorstThisFrame = 0u;
    uint32_t m_streamingDiagnosticsUploadToResidentSamplesThisFrame = 0u;
    uint64_t m_streamingDiagnosticsUploadToResidentSumThisFrame = 0u;
    uint32_t m_streamingDiagnosticsUploadToResidentWorstThisFrame = 0u;
    uint32_t m_streamingDiagnosticsCommitToResidentSamplesThisFrame = 0u;
    uint64_t m_streamingDiagnosticsCommitToResidentSumThisFrame = 0u;
    uint32_t m_streamingDiagnosticsCommitToResidentWorstThisFrame = 0u;
    uint64_t m_streamingDiagnosticsLastOutlierLogTick = 0u;
    uint32_t m_streamingRequestsInProgressCount = 0u;
    uint32_t m_pendingStreamingRequestCount = 0u;
    uint32_t m_pagePopEvictionsThisUpdate = 0u;
    uint32_t m_pagePopEvictionBudgetThisUpdate = 0u;
    std::unordered_set<uint32_t> m_groupsUsingPinnedStorage;
    static constexpr uint32_t MaxGroupLoadAttempts = 3u;
    // Failed loads in a row, only for groups whose last load failed; and the groups that reached the limit.
    std::unordered_map<uint32_t, uint32_t> m_groupLoadFailures;
    std::unordered_set<uint32_t> m_unloadableGroups;
    // The groups that stand for parts (CLodStreamingDomainEventKind::PartNamed). One whose part failed is an unloadable group too.
    struct PartStandIn {
        bool loaded = false;
        std::vector<CLodActiveGroupRange> baseRanges; // of a loaded part
    };
    std::unordered_map<uint32_t, PartStandIn> m_partStandIns;
    // Calls visit(group) for the coarsest groups, in the active branches, of the loaded part that standIn stands for.
    template <typename Visit>
    void ForEachPartBaseGroup(const PartStandIn& standIn, Visit&& visit) const {
        for (const auto& range : standIn.baseRanges) {
            if ((range.branches & m_activeBranches) == 0u) continue;
            for (uint32_t group = range.groupsBase; group < range.groupsBase + range.groupCount; ++group) visit(group);
        }
    }
    bool m_pageLruInitialized = false;
    uint32_t m_streamingResidentGroupsCount = 0u;
    uint32_t m_streamingActiveGroupScanCount = 0u;
    uint32_t m_streamingStorageGroupCapacity = CLodStreamingInitialGroupCapacity;
    std::atomic<uint32_t> m_streamingGpuStorageGroupCapacity{CLodStreamingInitialGroupCapacity};
    bool m_streamingNonResidentBitsUploadPending = false;
    bool m_streamingActiveGroupsBitsUploadPending = true;
    uint32_t m_streamingNonResidentBitsDirtyBegin = 0u;
    uint32_t m_streamingNonResidentBitsDirtyEnd = 0u;
    std::vector<uint32_t> m_streamingNonResidentBitsDirtyWords;
    std::vector<uint8_t> m_streamingNonResidentBitsDirtyWordFlags;
    size_t m_streamingNonResidentBitsDirtyWordCursor = 0u;
    bool m_streamingNonResidentBitsDirtyWordsSorted = true;
    uint32_t m_streamingReadbackRingSize = 3u;
    uint32_t m_streamingCpuUploadBudgetRequests = 0u;
    uint64_t m_prevTotalStreamedBytes = 0u;
    uint64_t m_streamingResidencyMutationEpoch = 0u;
    uint64_t m_streamingNonResidentBitsQueuedEpoch = 0u;
    uint64_t m_streamingNonResidentBitsQueuedTick = 0u;
    uint64_t m_streamingNonResidentBitsUploadFenceEpoch = 0u;
    uint64_t m_streamingNonResidentBitsUploadFenceValue = 0u;
    ICLodGeometryStorage* m_geometryStorage = nullptr;
    // The uint32_t setting, widened (org::clod::CLodIntSettingGetter).
    std::function<int64_t()> m_getStreamingCpuUploadBudgetRequests;

    std::vector<PendingStreamingRequest> m_pendingStreamingRequests;
    std::vector<uint32_t> m_pendingStreamingRequestHeapIndexByGroup;
    std::vector<uint32_t> m_pendingStreamingRequestGenerationByGroup;
    CLodPriorityMode m_priorityMode = CLodPriorityMode::Max;
    uint64_t m_streamingDiagnosticTick = 0;
    uint32_t m_streamingIoAdmissionDepth = 0u;
    uint32_t m_streamingIoWorkerCount = 0u;
    uint32_t m_streamingIoTaskBatchSize = 0u;

#if CLOD_WITH_VIRTUAL_SHADOWS
    struct VirtualShadowPageKey {
        uint32_t physicalPageIndex = 0u;
        uint32_t allocationGeneration = 0u;
        uint32_t contentGeneration = 0u;
        bool operator==(const VirtualShadowPageKey&) const = default;
    };
    struct VirtualShadowDependency {
        org::vsm::VsmPageToken page{};
        uint32_t residencyGeneration = 0u;
    };
    struct VirtualShadowDependencyBucket {
        uint32_t groupIndex = UINT32_MAX;
        uint32_t dependencyCount = 0u;
        std::vector<VirtualShadowDependency> dependencies;
    };
    struct VirtualShadowMissingGroup {
        uint32_t groupIndex = UINT32_MAX;
        uint32_t residencyGeneration = 0u;
        uint32_t dependencyBucketIndex = UINT32_MAX;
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
    std::vector<VirtualShadowDependencyBucket> m_virtualShadowDependencyBuckets;
    std::vector<int32_t> m_virtualShadowDependencyBucketIndexByGroup;
    uint64_t m_virtualShadowActiveDependencyPairCount = 0u;
    uint64_t m_virtualShadowActiveDependencySlotCount = 0u;
    std::vector<std::vector<VirtualShadowDependency>> m_virtualShadowDependencyBucketPool;
    std::vector<VirtualShadowDependency> m_virtualShadowReadyByPhysicalPage;
    std::vector<uint8_t> m_virtualShadowReadyFlagsByPhysicalPage;
    std::vector<uint32_t> m_virtualShadowReadyTouchedPhysicalPages;
    std::vector<org::vsm::VsmPredictedPage> m_virtualShadowReadbackBatchScratch;
    std::vector<VirtualShadowMissingGroup> m_virtualShadowMissingGroupsScratch;
    std::vector<uint32_t> m_virtualShadowBatchSourceGenerationByGroup;
    std::vector<uint32_t> m_virtualShadowBatchSourceChainOffsetByGroup;
    std::vector<uint32_t> m_virtualShadowBatchSourceChainCountByGroup;
    uint32_t m_virtualShadowBatchSourceGeneration = 0u;
    std::array<std::shared_ptr<VirtualShadowUpgradeUploadSlot>, VirtualShadowUpgradeUploadSlotCapacity>
        m_virtualShadowUpgradeUploadSlots;
    uint32_t m_virtualShadowUpgradeUploadSlotCount = 0u;
    VirtualShadowUpgradeQueue m_virtualShadowUpgradeQueue;
    std::vector<uint32_t> m_virtualShadowResidencyGenerationByGroup;
    CLodVirtualShadowUpgradeQueueStats m_virtualShadowUpgradeStats;
#endif

    std::vector<org::clod::CLodStreamingDomainEvent> m_streamingDomainEventScratch;
    std::vector<uint32_t> m_childGroupsScratch;
    uint64_t m_lastStreamingDomainEventGeneration = 0;
    // A newly-created streaming owner has not consumed the already-live mesh
    // domain. Incremental domain events are not replayable, so its first update
    // must bootstrap residency from MeshManager's authoritative snapshot.
    bool m_streamingDomainFullResetPending = true;
    std::atomic<uint32_t> m_requestedActiveBranches{ 3u };
    uint32_t m_activeBranches = 3u;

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
        std::shared_ptr<org::Buffer> counterStaging;
        std::shared_ptr<org::Buffer> requestsStaging;
        std::shared_ptr<org::Buffer> usedGroupsCounterStaging;
        std::shared_ptr<org::Buffer> usedGroupsBufferStaging;
        std::shared_ptr<org::Buffer> sourceGroupMismatchCounterStaging;
        std::shared_ptr<org::Buffer> sourceGroupMismatchDetailsStaging;
        std::shared_ptr<org::Buffer> virtualShadowDependencyCountStaging;
        std::shared_ptr<org::Buffer> virtualShadowDependenciesStaging;
        uint64_t fenceValue = 0;
        std::atomic<State> state{State::Free};
        // Whether the copy failed on the host's submission thread, as for CLodUploadTicket: false until SubmitTo has the flag.
        std::shared_ptr<const std::atomic<bool>> failed;
        std::atomic<bool> outcomeKnown{true};

        ReadbackStagingSlot() = default;
        ReadbackStagingSlot(const ReadbackStagingSlot&) = delete;
        ReadbackStagingSlot& operator=(const ReadbackStagingSlot&) = delete;
        ReadbackStagingSlot(ReadbackStagingSlot&& other) noexcept
            : counterStaging(std::move(other.counterStaging))
            , requestsStaging(std::move(other.requestsStaging))
            , usedGroupsCounterStaging(std::move(other.usedGroupsCounterStaging))
            , usedGroupsBufferStaging(std::move(other.usedGroupsBufferStaging))
            , sourceGroupMismatchCounterStaging(std::move(other.sourceGroupMismatchCounterStaging))
            , sourceGroupMismatchDetailsStaging(std::move(other.sourceGroupMismatchDetailsStaging))
            , virtualShadowDependencyCountStaging(std::move(other.virtualShadowDependencyCountStaging))
            , virtualShadowDependenciesStaging(std::move(other.virtualShadowDependenciesStaging))
            , fenceValue(other.fenceValue)
            , state(other.state.load(std::memory_order_relaxed))
            , failed(std::move(other.failed))
            , outcomeKnown(other.outcomeKnown.load(std::memory_order_relaxed)) {}
        ReadbackStagingSlot& operator=(ReadbackStagingSlot&& other) noexcept {
            counterStaging = std::move(other.counterStaging);
            requestsStaging = std::move(other.requestsStaging);
            usedGroupsCounterStaging = std::move(other.usedGroupsCounterStaging);
            usedGroupsBufferStaging = std::move(other.usedGroupsBufferStaging);
            sourceGroupMismatchCounterStaging = std::move(other.sourceGroupMismatchCounterStaging);
            sourceGroupMismatchDetailsStaging = std::move(other.sourceGroupMismatchDetailsStaging);
            virtualShadowDependencyCountStaging = std::move(other.virtualShadowDependencyCountStaging);
            virtualShadowDependenciesStaging = std::move(other.virtualShadowDependenciesStaging);
            fenceValue = other.fenceValue;
            state.store(other.state.load(std::memory_order_relaxed), std::memory_order_relaxed);
            failed = std::move(other.failed);
            outcomeKnown.store(other.outcomeKnown.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };
    std::vector<ReadbackStagingSlot> m_readbackStagingSlots;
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
    struct DecodedStreamingRequest {
        uint32_t groupIndex = UINT32_MAX;
        uint32_t priority = 0u;
        uint64_t decodedNs = 0u;
    };
    // Decoded requests produced by the worker, consumed by the streaming service.
    std::vector<DecodedStreamingRequest> m_decodedReadbackBatch;
    // Deduplicated group indices from the GPU used-groups buffer, consumed by
    // the streaming service for page protection and LRU bookkeeping.
    std::vector<uint32_t> m_decodedUsedGroupsBatch;
    uint64_t m_decodedUsedGroupsSampleGeneration = 0;
    uint64_t m_usedGroupsCpuSampleGeneration = 0;
    std::vector<DecodedStreamingRequest> m_readbackBatchScratch;
    std::vector<uint32_t> m_usedGroupsBatchScratch;
    std::vector<uint32_t> m_expiredReadbackGapGroupsScratch;
    std::vector<uint32_t> m_missingAncestorsScratch;
    std::vector<uint32_t> m_touchOrderScratch;
    std::vector<uint32_t> m_protectedGroupsBitsScratch;
    std::vector<uint32_t> m_protectedGroupWordsScratch;
    std::vector<uint32_t> m_decodeSeenGenerationByGroup;
    std::vector<uint32_t> m_decodePriorityAccumByGroup;
    std::vector<uint64_t> m_decodeFirstSeenNsByGroup;
    std::vector<uint32_t> m_decodeUsedSeenGenerationByGroup;
    uint32_t m_decodeSeenGeneration = 1u;
    uint32_t m_decodeUsedSeenGeneration = 1u;

    // Whether the attached graph sorts the feedback before the readback (its binding has the sort scratch).
    bool m_parallelSortAvailable = false;

    // Staging for async CLod streaming uploads. Their queue is the attached graph's (CLodStreamingGraphBinding).
    std::unique_ptr<CLodUploadStream> m_uploadStream;
};

} // namespace org::clod
