#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#include "VirtualGeometry/Streaming/CLodStreamingInternals.h"
#include "VirtualGeometry/Streaming/CLodStreamingTraceInternals.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <format>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <ranges>
#include <vector>

#include <BasicTelemetry/Telemetry.h>
#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

namespace org::clod {

void CLodStreamingSystem::CommitPendingResidencyPromotions(ICLodGeometryStorage* meshManager) {
    ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions");

    if (m_pendingResidencyCommitGroups.empty()) {
        return;
    }

    std::vector<uint32_t> groups;
    {
        ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::CollectGroups");
        groups.reserve(m_pendingResidencyCommitGroups.size());
        for (uint32_t groupIndex : m_pendingResidencyCommitGroups) {
            groups.push_back(groupIndex);
        }
        m_pendingResidencyCommitGroups.clear();
    }
    // So that what is ready together goes in together.
    SortParentsFirst(groups, [](uint32_t group) { return group; });

    TracyPlot(
        "CLodStreaming.ApplyPromotions.InputGroups",
        static_cast<int64_t>(groups.size()));

    {
        ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions");
        const uint64_t completedUploadFence = [&]() {
            ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::ReadCompletedUploadFence");
            return m_streamingUploadCompletionFenceHandle.IsValid()
                ? m_streamingUploadCompletionFenceHandle.GetCompletedValue()
                : UINT64_MAX;
        }();

        uint32_t inactiveGroups = 0u;
        uint32_t missingOwnedPages = 0u;
        uint32_t uploadFenceDeferrals = 0u;
        uint32_t pagePromotionDeferrals = 0u;
        uint32_t parentResidencyDeferrals = 0u;
        uint32_t promotedGroups = 0u;
        uint64_t promotedPageSlots = 0u;
        uint32_t shadowPromotionGroups = 0u;
        std::optional<std::unordered_set<uint32_t>> groupsAwaitingFenceSeal;
        std::optional<std::unordered_set<uint32_t>> groupsWithRetainedUploadBatch;
        std::unordered_set<uint32_t> promotedThisBatch;
        promotedThisBatch.reserve(groups.size());

        for (uint32_t groupIndex : groups) {
            {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::ValidateGroup");
                if (groupIndex >= m_streamingStorageGroupCapacity || !IsGroupActive(groupIndex)) {
                    ++inactiveGroups;
                    ReleaseGroupResidency(groupIndex, meshManager, true);
                    ClearStreamingRequestInProgress(groupIndex);
                    ClearPendingLoadPriority(groupIndex);
                    continue;
                }
            }

            const auto ownedPagesIt = m_groupOwnedPages.find(groupIndex);
            if (ownedPagesIt == m_groupOwnedPages.end()) {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::DiscardMissingOwnedPages");
                ++missingOwnedPages;
                m_pendingResidencyUploadFenceByGroup.erase(groupIndex);
                ClearStreamingRequestInProgress(groupIndex);
                ClearPendingLoadPriority(groupIndex);
                continue;
            }

            if (!AreParentsResident(groupIndex)) {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::DeferForParents");
                if (IsGroupUnloadable(groupIndex)) {
                    // What it waits for never comes: give the pages back instead of holding them for it.
                    ReleaseGroupResidency(groupIndex, meshManager, true);
                    ClearStreamingRequestInProgress(groupIndex);
                    ClearPendingLoadPriority(groupIndex);
                    continue;
                }
                m_pendingResidencyCommitGroups.insert(groupIndex);
                if (groupIndex < m_streamingDiagnosticsByGroup.size()) {
                    ++m_streamingDiagnosticsByGroup[groupIndex].promotionDeferrals;
                }
                ++m_streamingDiagnosticsPromotionDeferralsThisFrame;
                ++parentResidencyDeferrals;
                continue;
            }

            bool hasUploadFence = false;
            bool uploadBatchReady = false;
            {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::ResolveGroupFence");
                const auto resolvedUploadFenceIt =
                    m_pendingResidencyUploadFenceByGroup.find(groupIndex);
                hasUploadFence =
                    resolvedUploadFenceIt != m_pendingResidencyUploadFenceByGroup.end();
                uploadBatchReady = hasUploadFence &&
                    completedUploadFence >= resolvedUploadFenceIt->second;
            }

            bool pagesReady = false;
            if (uploadBatchReady) {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::PromotePhysicalPages");
                promotedPageSlots += ownedPagesIt->second.size();
                pagesReady = PromoteGroupPagesAfterUploadDrain(groupIndex);
            }

            if (!uploadBatchReady || !pagesReady) {
                if (!hasUploadFence) {
                    ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::DiagnoseMissingFence");
                    if (!groupsAwaitingFenceSeal) {
                        ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::BuildMissingFenceLookup");
                        groupsAwaitingFenceSeal.emplace(
                            m_residencyGroupsAwaitingUploadFence.begin(),
                            m_residencyGroupsAwaitingUploadFence.end());
                        groupsWithRetainedUploadBatch.emplace();
                        size_t affectedGroupCount = 0u;
                        for (const auto& batch : m_outstandingUploadBatches) {
                            if (batch && batch->ticket) {
                                affectedGroupCount += batch->affectedGroups.size();
                            }
                        }
                        groupsWithRetainedUploadBatch->reserve(affectedGroupCount);
                        for (const auto& batch : m_outstandingUploadBatches) {
                            if (!batch || !batch->ticket) {
                                continue;
                            }
                            groupsWithRetainedUploadBatch->insert(
                                batch->affectedGroups.begin(),
                                batch->affectedGroups.end());
                        }
                    }
                    const bool awaitingSeal = groupsAwaitingFenceSeal->contains(groupIndex);
                    const bool hasBatchTicket =
                        groupsWithRetainedUploadBatch->contains(groupIndex);
                    if (!awaitingSeal && !hasBatchTicket) {
                        spdlog::critical(
                            "CLod streaming invariant: pending-commit group {} has no published or retained upload batch",
                            groupIndex);
#if !defined(NDEBUG)
                        __debugbreak();
#endif
                    }
                }

                {
                    ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::RequeueDeferred");
                    m_pendingResidencyCommitGroups.insert(groupIndex);
                    if (groupIndex < m_streamingDiagnosticsByGroup.size()) {
                        ++m_streamingDiagnosticsByGroup[groupIndex].promotionDeferrals;
                    }
                    ++m_streamingDiagnosticsPromotionDeferralsThisFrame;
                }
                uploadFenceDeferrals += !uploadBatchReady ? 1u : 0u;
                pagePromotionDeferrals += uploadBatchReady && !pagesReady ? 1u : 0u;
                continue;
            }

            const bool parentPromotedInThisBatch = std::ranges::any_of(
                ParentGroups(groupIndex), [&](uint32_t parent) { return promotedThisBatch.contains(parent); });
            bool residencyChanged = false;
            {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::SetResident");
                residencyChanged = SetGroupResidentBit(groupIndex, true);
            }
            if (residencyChanged) {
                promotedThisBatch.insert(groupIndex);
                m_transactionalChildPromotions +=
                    parentPromotedInThisBatch ? 1u : 0u;
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::QueueVirtualShadowUpgrade");
                QueueVirtualShadowUpgradeForPromotion(groupIndex);
                WakeReadyCompletionsForParent(groupIndex);
                ++shadowPromotionGroups;
            }

            {
                ZoneScopedN("CLodStreamingSystem::CommitPendingResidencyPromotions::ApplyPromotions::FinalizeBookkeeping");
                m_pendingResidencyUploadFenceByGroup.erase(groupIndex);
                m_groupLoadFailures.erase(groupIndex);
                m_unloadableGroups.erase(groupIndex);
                RecordStreamingPromoted(groupIndex);
                ClearStreamingRequestInProgress(groupIndex);
                ClearPendingLoadPriority(groupIndex);
            }
            ++promotedGroups;
        }

        TracyPlot("CLodStreaming.ApplyPromotions.InactiveGroups", static_cast<int64_t>(inactiveGroups));
        TracyPlot("CLodStreaming.ApplyPromotions.MissingOwnedPages", static_cast<int64_t>(missingOwnedPages));
        TracyPlot("CLodStreaming.ApplyPromotions.UploadFenceDeferrals", static_cast<int64_t>(uploadFenceDeferrals));
        TracyPlot("CLodStreaming.ApplyPromotions.PagePromotionDeferrals", static_cast<int64_t>(pagePromotionDeferrals));
        TracyPlot("CLodStreaming.ApplyPromotions.ParentResidencyDeferrals", static_cast<int64_t>(parentResidencyDeferrals));
        TracyPlot("CLodStreaming.ApplyPromotions.PromotedGroups", static_cast<int64_t>(promotedGroups));
        TracyPlot("CLodStreaming.ApplyPromotions.PageSlotsVisited", static_cast<int64_t>(promotedPageSlots));
        TracyPlot("CLodStreaming.ApplyPromotions.ShadowPromotionGroups", static_cast<int64_t>(shadowPromotionGroups));
    }
}

void CLodStreamingSystem::ReconcileStaleDiskIoRequests(ICLodGeometryStorage* meshManager) {
    ZoneScopedN("CLodStreamingSystem::ReconcileStaleDiskIoRequests");

    if (meshManager == nullptr || m_streamingRequestsInProgressCount == 0u) {
        return;
    }

    const auto debugStats = meshManager->GetCLodStreamingDebugStats();
    if (debugStats.queuedRequests != 0u ||
        debugStats.queuedOrInFlightGroups != 0u ||
        debugStats.completedResults != 0u) {
        return;
    }

    uint32_t cleared = 0u;
    uint32_t releasedPreallocations = 0u;
    for (uint32_t groupIndex = 0; groupIndex < static_cast<uint32_t>(m_streamingRequestStateByGroup.size()); ++groupIndex) {
        if (m_streamingRequestStateByGroup[groupIndex] != StreamingRequestState::DiskIo) {
            continue;
        }
        if (m_pendingResidencyCommitGroups.find(groupIndex) != m_pendingResidencyCommitGroups.end()) {
            continue;
        }
        if (m_readyStreamingCompletionsByGroup.find(groupIndex) != m_readyStreamingCompletionsByGroup.end()) {
            continue;
        }

        if (auto preAllocIt = m_preAllocatedPagesByGroup.find(groupIndex);
            preAllocIt != m_preAllocatedPagesByGroup.end()) {
            ReleasePreAllocatedPages(preAllocIt->second, meshManager);
            m_preAllocatedPagesByGroup.erase(preAllocIt);
            ++releasedPreallocations;
        }

        ClearStreamingRequestInProgress(groupIndex);
        ClearPendingLoadPriority(groupIndex);
        ++cleared;
    }

    if (cleared == 0u) {
        return;
    }

    static uint64_t s_lastStaleDiskIoLogTick = 0u;
    if (m_streamingDiagnosticTick >= s_lastStaleDiskIoLogTick + 120u) {
        s_lastStaleDiskIoLogTick = m_streamingDiagnosticTick;
        spdlog::warn(
            "CLod streaming diag[tick={}]: cleared {} stale DiskIo request states after MeshManager reported no queued/in-flight/completed work; releasedPreallocations={} cpuPending={} cpuInProgress={}",
            m_streamingDiagnosticTick,
            cleared,
            releasedPreallocations,
            m_pendingStreamingRequestCount,
            m_streamingRequestsInProgressCount);
    }
}

bool CLodStreamingSystem::PromoteGroupPagesAfterUploadDrain(uint32_t groupIndex) {
    ZoneScopedN("CLodStreamingSystem::PromoteGroupPagesAfterUploadDrain");

    const auto pagesIt = m_groupOwnedPages.find(groupIndex);
    if (pagesIt == m_groupOwnedPages.end()) {
        return true;
    }

    const auto keysIt = m_groupOwnedMeshPageKeys.find(groupIndex);
    bool waitingForSharedPendingPage = false;
    for (uint32_t seg = 0; seg < static_cast<uint32_t>(pagesIt->second.size()); ++seg) {
        const uint32_t page = pagesIt->second[seg];
        if (page == ~0u || page >= m_pageState.size()) {
            continue;
        }

        const uint64_t key = keysIt != m_groupOwnedMeshPageKeys.end() && seg < static_cast<uint32_t>(keysIt->second.size())
            ? keysIt->second[seg]
            : kInvalidCLodMeshPageKey;

        if (IsPhysicalPageResidentForKey(page, key)) {
            ZoneScopedN("CLodStreamingSystem::PromoteGroupPagesAfterUploadDrain::AttachSharedResidentPage");
            bool insertedGroup = false;
            if (page < m_pageResidentGroups.size()) {
                insertedGroup = m_pageResidentGroups[page].insert(groupIndex).second;
            }
            if (insertedGroup && key != kInvalidCLodMeshPageKey) {
                m_residentMeshPageRefCounts[key]++;
            }
            ReleasePendingMeshPageReference(page, key);
            if (!IsPhysicalPagePinnedStorage(page)) {
                PageLruForPage(page).Insert(page);
            }
            continue;
        }

        if (m_pageState[page] != CLodPhysicalPageState::PreAllocatedCpuUpload &&
            m_pageState[page] != CLodPhysicalPageState::PendingDirectStorageWrite) {
            continue;
        }

        if (page < m_pendingPageOwnerGroup.size() &&
            m_pendingPageOwnerGroup[page] != ~0u &&
            m_pendingPageOwnerGroup[page] != groupIndex) {
            ZoneScopedN("CLodStreamingSystem::PromoteGroupPagesAfterUploadDrain::WaitForSharedPendingPage");
            if (IsPhysicalPagePendingForKey(page, key)) {
                waitingForSharedPendingPage = true;
                spdlog::debug(
                    "CLod streaming: group {} waiting to promote shared pending page {} key {} owned by group {}",
                    groupIndex,
                    page,
                    key,
                    m_pendingPageOwnerGroup[page]);
            }
            continue;
        }

        ZoneScopedN("CLodStreamingSystem::PromoteGroupPagesAfterUploadDrain::CommitPhysicalPage");
        m_pageState[page] = CLodPhysicalPageState::Resident;
        if (page < m_pendingPageOwnerGroup.size()) {
            m_pendingPageOwnerGroup[page] = ~0u;
            m_pendingPageOwnerSegment[page] = 0u;
        }
        if (key != kInvalidCLodMeshPageKey) {
            m_residentMeshPageToPhysicalPage[key] = page;
            m_residentMeshPageRefCounts[key]++;
            ReleasePendingMeshPageReference(page, key);
        }
        if (page < m_pageResidentGroups.size()) {
            m_pageResidentGroups[page].insert(groupIndex);
        }
        if (!IsPhysicalPagePinnedStorage(page)) {
            PageLruForPage(page).Insert(page);
        }
        WakeReadyCompletionsForPage(page, key);
    }

    return !waitingForSharedPendingPage;
}

void CLodStreamingSystem::ForceGroupNonResident(uint32_t groupIndex, ICLodGeometryStorage* meshManager, bool clearPageMapEntries) {
    SetGroupResidentBit(groupIndex, false);
    ReleaseGroupResidency(groupIndex, meshManager, clearPageMapEntries);
    m_pendingResidencyCommitGroups.erase(groupIndex);
}

void CLodStreamingSystem::ForceGroupAndDescendantsNonResident(
    uint32_t groupIndex,
    ICLodGeometryStorage* meshManager,
    bool clearPageMapEntries) {
    if (meshManager == nullptr) {
        ForceGroupNonResident(groupIndex, meshManager, clearPageMapEntries);
        return;
    }

    // Build a child-first order so shared pages remain attributed to a valid
    // resident owner until every finer dependency has been removed.
    std::vector<std::pair<uint32_t, bool>> traversal;
    std::vector<uint32_t> evictionOrder;
    std::unordered_set<uint32_t> visited;
    traversal.emplace_back(groupIndex, false);
    while (!traversal.empty()) {
        const auto [current, expanded] = traversal.back();
        traversal.pop_back();
        if (expanded) {
            evictionOrder.push_back(current);
            continue;
        }
        if (!visited.insert(current).second) {
            continue;
        }

        traversal.emplace_back(current, true);
        std::vector<uint32_t> children;
        meshManager->GetCLodChildGroups(current, children);
        for (uint32_t child : children) {
            if (child != current) {
                traversal.emplace_back(child, false);
            }
        }
    }

    for (uint32_t current : evictionOrder) {
        // Leave already-non-resident descendants' in-flight uploads intact;
        // the promotion gate below will hold them until their parents return.
        // The requested root is always released because it owns the physical
        // page that initiated this eviction.
        if (current == groupIndex || IsGroupResident(current)) {
            ForceGroupNonResident(current, meshManager, clearPageMapEntries);
        }
    }
}

bool CLodStreamingSystem::AreParentsResident(uint32_t groupIndex) {
    return std::ranges::all_of(ParentGroups(groupIndex), [this](uint32_t parent) { return IsGroupResident(parent); });
}

std::optional<uint32_t> CLodStreamingSystem::FindUnavailableParent(uint32_t groupIndex) {
    for (const uint32_t parent : ParentGroups(groupIndex)) {
        // Commit-ready means the parent's pages and render metadata have already
        // been validated and staged. Its upload fence may be sealed later in this
        // service transaction, but no further page allocation can invalidate it.
        if (!IsGroupResident(parent) && !IsGroupCommitReady(parent)) {
            return parent;
        }
    }
    return std::nullopt;
}

void CLodStreamingSystem::LogPagePoolUse(ICLodGeometryStorage* meshManager) {
    // It visits every page, so only on request.
    static const bool enabled = [] {
        const char* text = std::getenv("ORGCLOD_PAGE_POOL_USE");
        return text != nullptr && text[0] == '1';
    }();
    const PagePool* pool = enabled && meshManager != nullptr ? meshManager->GetCLodPagePool() : nullptr;
    if (pool == nullptr || m_streamingDiagnosticTick % kPoolUseLogTicks != 0u) return;
    struct Use {
        uint32_t slabs = 0u, used = 0u, idle = 0u, busy = 0u, free = 0u;
    };
    std::array<Use, PagePool::GetPageSizeClassCount()> classes{};
    for (const auto& slab : pool->GetGeneralSlabs()) {
        Use& use = classes[pool->SelectPageSizeClassIndex(slab.pageSize)];
        ++use.slabs;
        for (uint32_t page = slab.firstPageID; page < slab.firstPageID + slab.pageCount; ++page) {
            const auto state = page < m_pageState.size() ? m_pageState[page] : CLodPhysicalPageState::Free;
            if (state == CLodPhysicalPageState::Free) ++use.free;
            else if (state != CLodPhysicalPageState::Resident) ++use.busy;
            else if (IsPageIdleFor(page, kPageColdIdleTicks)) ++use.idle;
            else ++use.used;
        }
    }
    const auto pinned = pool->GetPinnedUse();
    std::string text;
    for (uint32_t index = 0u; index < classes.size(); ++index) {
        const Use& use = classes[index];
        text += std::format("{}{} KiB: {} slabs, pages used {} idle {} loading or retiring {} free {}, pinned {} slabs, {} of {} pages", index == 0u ? "" : "; ",
            pool->GetClassPageSize(index) / 1024u, use.slabs, use.used, use.idle, use.busy, use.free, pinned[index].slabs, pinned[index].used, pinned[index].pages);
    }
    if (text == m_lastPoolUse) return;
    spdlog::info("CLod page pool use at tick {}: {}", m_streamingDiagnosticTick, text);
    m_lastPoolUse = std::move(text);
}

void CLodStreamingSystem::ValidateResidency(ICLodGeometryStorage* meshManager) {
    static const bool enabled = [] {
        const char* text = std::getenv("ORGCLOD_STREAMING_VALIDATE");
        return text != nullptr && text[0] == '1';
    }();
    if (!enabled || meshManager == nullptr) {
        return;
    }
    ZoneScopedN("CLodStreamingSystem::ValidateResidency");
    uint32_t violations = 0u;
    for (uint32_t word = 0u; word < m_streamingActiveGroupsBitsCpu.size(); ++word) {
        uint32_t bits = m_streamingActiveGroupsBitsCpu[word] & ~m_streamingNonResidentBitsCpu[word];
        while (bits != 0u) {
            const uint32_t groupIndex = (word << 5u) | static_cast<uint32_t>(std::countr_zero(bits));
            bits &= bits - 1u;
            if (AreParentsResident(groupIndex)) {
                continue;
            }
            ++violations;
            if (m_residencyViolationCount++ < 32u) {
                const auto parents = ParentGroups(groupIndex);
                const uint32_t missing = *std::ranges::find_if(parents, [this](uint32_t parent) { return !IsGroupResident(parent); });
                spdlog::error("CLod streaming invariant: group {} is resident without group {}, one of its {} coarser groups (tick {})", groupIndex, missing, parents.size(), m_streamingDiagnosticTick);
            }
        }
    }
    if (m_streamingDiagnosticTick % 1200u == 0u) {
        spdlog::info("CLod streaming: residency validated at tick {}, {} violations so far", m_streamingDiagnosticTick, m_residencyViolationCount);
    }
    TracyPlot("CLodStreaming.ResidencyViolations", static_cast<int64_t>(violations));
}

void CLodStreamingSystem::TouchGroupPages(uint32_t groupIndex) {
    ZoneScopedN("CLodStreamingSystem::TouchGroupPages");

    // Each after everything finer, so that the coarsest are the last to go.
    std::vector<uint32_t>& order = m_touchOrderScratch;
    order.clear();
    BeginAncestorWalk();
    const auto visit = [&](const auto& self, uint32_t group) -> void {
        if (!VisitAncestor(group)) {
            return;
        }
        for (const uint32_t parent : ParentGroups(group)) {
            self(self, parent);
        }
        order.push_back(group);
    };
    visit(visit, groupIndex);
    for (const uint32_t group : std::views::reverse(order)) {
        const auto pagesIt = m_groupOwnedPages.find(group);
        if (pagesIt == m_groupOwnedPages.end()) {
            continue;
        }
        for (const uint32_t page : pagesIt->second) {
            if (page != ~0u) {
                PageLruForPage(page).Touch(page);
            }
        }
    }
}

} // namespace org::clod

