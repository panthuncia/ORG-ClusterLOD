#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#include "VirtualGeometry/Streaming/CLodStreamingInternals.h"

#include <algorithm>
#include <utility>
#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

namespace org::clod {

void CLodStreamingSystem::RecordGroupLoadFailure(uint32_t groupIndex) {
    if (++m_groupLoadFailures[groupIndex] < MaxGroupLoadAttempts || !m_unloadableGroups.insert(groupIndex).second) {
        return;
    }
    if (m_geometryStorage != nullptr) {
        m_geometryStorage->MarkCLodGroupUnloadable(groupIndex);
    }
    uint32_t parent = UINT32_MAX;
    if (TryGetCachedParentGroup(groupIndex, parent)) {
        spdlog::error(
            "CLod streaming: group {} could not be loaded in {} attempts and is not requested again; the coarser group {} stands in for it",
            groupIndex, MaxGroupLoadAttempts, parent);
    } else {
        spdlog::error(
            "CLod streaming: group {} could not be loaded in {} attempts and is not requested again; it is a coarsest group, so nothing stands in for it",
            groupIndex, MaxGroupLoadAttempts);
    }
}

bool CLodStreamingSystem::IsGroupUnloadable(uint32_t groupIndex) {
    if (m_unloadableGroups.empty()) {
        return false;
    }
    uint32_t current = groupIndex;
    for (uint32_t hop = 0u; hop <= m_streamingStorageGroupCapacity; ++hop) {
        if (m_unloadableGroups.contains(current)) {
            return true;
        }
        const auto dependencies = m_groupDependencies.find(current);
        if (dependencies != m_groupDependencies.end() &&
            std::any_of(dependencies->second.begin(), dependencies->second.end(), [this](uint32_t needed) { return m_unloadableGroups.contains(needed); })) {
            return true;
        }
        uint32_t parent = 0u;
        if (!TryGetCachedParentGroup(current, parent) || parent == current) {
            return false;
        }
        current = parent;
    }
    return false;
}

void CLodStreamingSystem::ForgetGroupLoadFailures(uint32_t begin, uint32_t end) {
    const auto inRange = [begin, end](uint32_t groupIndex) { return groupIndex >= begin && groupIndex < end; };
    std::erase_if(m_groupLoadFailures, [&](const auto& entry) { return inRange(entry.first); });
    std::erase_if(m_unloadableGroups, [&](uint32_t groupIndex) {
        if (!inRange(groupIndex)) {
            return false;
        }
        if (m_geometryStorage != nullptr) {
            m_geometryStorage->EvictCLodGroupResidency(groupIndex, true); // Not resident: this clears its unloadable mark.
        }
        return true;
    });
}

bool CLodStreamingSystem::TryQueuePendingLoadRequest(
    const CLodStreamingRequest& req,
    uint32_t priority,
    uint64_t readbackDecodedNs) {
    const uint32_t groupIndex = req.groupGlobalIndex;
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }
    RecordStreamingRequestObserved(
        groupIndex,
        priority,
        readbackDecodedNs);

    if (IsGroupResident(groupIndex)) {
        RecordStreamingTerminal(groupIndex);
        return false;
    }

    if (IsStreamingRequestInProgress(groupIndex)) {
        RecordStreamingDuplicateRequest(groupIndex);
        // Update priority without enqueueing a duplicate request.
        const uint32_t oldPriority = GetPendingLoadPriority(groupIndex);
        uint32_t newPriority = oldPriority;
        if (m_priorityMode == CLodPriorityMode::Sum) {
            newPriority += priority;
        } else {
            newPriority = std::max(newPriority, priority);
        }
        if (newPriority != oldPriority) {
            if (groupIndex < m_streamingRequestStateByGroup.size()
                && m_streamingRequestStateByGroup[groupIndex] == StreamingRequestState::PendingCpu) {
                CLodStreamingRequest pendingReq = req;
                pendingReq.groupGlobalIndex = groupIndex;
                PushOrUpdatePendingStreamingRequest(pendingReq, newPriority);
            } else if (groupIndex < m_streamingRequestStateByGroup.size()
                && m_streamingRequestStateByGroup[groupIndex] == StreamingRequestState::WaitingForPages) {
                PendingStreamingRequest pending{};
                pending.request = req;
                pending.request.groupGlobalIndex = groupIndex;
                pending.priority = newPriority;
                pending.generation = groupIndex < m_pendingStreamingRequestGenerationByGroup.size()
                    ? m_pendingStreamingRequestGenerationByGroup[groupIndex]
                    : 0u;
                ParkStreamingRequestWaitingForPages(pending);
            } else {
                SetPendingLoadPriority(groupIndex, newPriority);
            }
        }

        return false;
    }

    PushOrUpdatePendingStreamingRequest(req, priority);
    RecordStreamingRequestQueued(groupIndex);
    return true;
}

uint32_t CLodStreamingSystem::QueueLoadRequestWithParents(
    const CLodStreamingRequest& requestedLoad,
    uint32_t requestedPriority,
    uint64_t readbackDecodedNs) {
    ZoneScopedN("CLodStreamingSystem::QueueLoadRequestWithParents");

    if (requestedLoad.groupGlobalIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(requestedLoad.groupGlobalIndex + 1u);
    }

    uint32_t queuedCount = 0u;
    // Before a group with portals, what the portals enter. False when some of it can't be loaded: then neither can the group.
    const auto queueDependencies = [&](uint32_t groupIndex, uint32_t groupPriority) {
        const std::vector<uint32_t>& dependencies = GroupDependencies(groupIndex);
        if (!m_unloadableGroups.empty() &&
            std::any_of(dependencies.begin(), dependencies.end(), [this](uint32_t needed) { return IsGroupUnloadable(needed); })) {
            return false;
        }
        const uint32_t dependencyPriority = groupPriority == std::numeric_limits<uint32_t>::max() ? groupPriority : groupPriority + 1u;
        for (const uint32_t needed : dependencies) {
            if (IsGroupResident(needed)) {
                continue;
            }
            CLodStreamingRequest dependencyLoad = requestedLoad;
            dependencyLoad.groupGlobalIndex = needed;
            queuedCount += QueueLoadRequestWithParents(dependencyLoad, dependencyPriority, readbackDecodedNs);
        }
        return true;
    };
    // Its own, because dependencies queue their parents through here too.
    std::vector<uint32_t> parentChain = std::exchange(m_parentChainScratch, {});
    parentChain.clear();
    uint32_t currentGroup = requestedLoad.groupGlobalIndex;
    const size_t maxHops = m_streamingStorageGroupCapacity;
    for (size_t hop = 0; hop < maxHops; ++hop) {
        uint32_t parentGroup = 0;
        if (!TryGetCachedParentGroup(currentGroup, parentGroup) ||
            parentGroup == currentGroup) {
            break;
        }
        parentChain.push_back(parentGroup);
        currentGroup = parentGroup;
    }
    const auto keepScratch = [&](uint32_t result) {
        m_parentChainScratch = std::move(parentChain);
        return result;
    };

    for (auto it = parentChain.rbegin(); it != parentChain.rend(); ++it) {
        const uint32_t parentGroup = *it;

        if (IsGroupResident(parentGroup)) {
            continue;
        }
        // A finer group is shown only over resident coarser ones.
        if (m_unloadableGroups.contains(parentGroup)) {
            return keepScratch(queuedCount);
        }

        CLodStreamingRequest parentLoad = requestedLoad;
        parentLoad.groupGlobalIndex = parentGroup;
        const uint32_t parentPriority =
            (requestedPriority == std::numeric_limits<uint32_t>::max())
                ? requestedPriority
                : requestedPriority + 1u;
        if (!queueDependencies(parentGroup, parentPriority)) {
            return keepScratch(queuedCount);
        }
        if (TryQueuePendingLoadRequest(
                parentLoad,
                parentPriority,
                readbackDecodedNs)) {
            queuedCount++;
        }
    }

    if (m_unloadableGroups.contains(requestedLoad.groupGlobalIndex) ||
        !queueDependencies(requestedLoad.groupGlobalIndex, requestedPriority)) {
        return keepScratch(queuedCount);
    }
    if (TryQueuePendingLoadRequest(
            requestedLoad,
            requestedPriority,
            readbackDecodedNs)) {
        queuedCount++;
    }

    return keepScratch(queuedCount);
}

const std::vector<uint32_t>& CLodStreamingSystem::GroupDependencies(uint32_t groupIndex) {
    static const std::vector<uint32_t> kNone;
    if (groupIndex >= m_groupDependencyStateByGroup.size()) {
        m_groupDependencyStateByGroup.resize(std::max<size_t>(m_streamingStorageGroupCapacity, size_t{ groupIndex } + 1u), GroupDependencyState::Unknown);
    }
    GroupDependencyState& state = m_groupDependencyStateByGroup[groupIndex];
    if (state == GroupDependencyState::Unknown) {
        if (m_geometryStorage == nullptr) {
            return kNone;
        }
        std::vector<uint32_t> dependencies;
        m_geometryStorage->GetCLodGroupDependencies(groupIndex, dependencies);
        if (dependencies.empty()) {
            state = GroupDependencyState::None;
        } else {
            state = GroupDependencyState::Some;
            for (const uint32_t needed : dependencies) {
                m_groupDependents[needed].push_back(groupIndex);
            }
            return m_groupDependencies.insert_or_assign(groupIndex, std::move(dependencies)).first->second;
        }
    }
    return state == GroupDependencyState::Some ? m_groupDependencies.at(groupIndex) : kNone;
}

void CLodStreamingSystem::ForgetGroupDependencies() {
    std::fill(m_groupDependencyStateByGroup.begin(), m_groupDependencyStateByGroup.end(), GroupDependencyState::Unknown);
    m_groupDependencies.clear();
    m_groupDependents.clear();
    // The dependency each waits for may not be one any more: they look again.
    m_dependencyWaitersByGroup.clear();
    for (const auto& waits = std::exchange(m_dependencyWaits, {}); const auto& [groupIndex, wait] : waits) {
        PushOrUpdatePendingStreamingRequest(wait.pending.request, wait.pending.priority);
    }
}

uint32_t CLodStreamingSystem::FindMissingGroupDependency(uint32_t groupIndex, bool commitReadyCounts) {
    const std::vector<uint32_t>& dependencies = GroupDependencies(groupIndex);
    for (auto it = dependencies.rbegin(); it != dependencies.rend(); ++it) {
        if (!IsGroupResident(*it) && !(commitReadyCounts && IsGroupCommitReady(*it))) {
            return *it;
        }
    }
    return UINT32_MAX;
}

bool CLodStreamingSystem::IsGroupCommitReady(uint32_t groupIndex) const {
    return m_pendingResidencyCommitGroups.contains(groupIndex) &&
        m_groupOwnedPages.contains(groupIndex) &&
        m_groupCommittedPageMaps.contains(groupIndex);
}

void CLodStreamingSystem::ParkRequestForDependency(const PendingStreamingRequest& pending, uint32_t dependency) {
    const uint32_t groupIndex = pending.request.groupGlobalIndex;
    auto& state = m_streamingRequestStateByGroup[groupIndex];
    if (state == StreamingRequestState::None) {
        ++m_streamingRequestsInProgressCount;
    }
    if (state == StreamingRequestState::PendingCpu && m_pendingStreamingRequestCount > 0u) {
        --m_pendingStreamingRequestCount;
    }
    if (state == StreamingRequestState::WaitingForPages && m_waitingForPagesRequestCount > 0u) {
        --m_waitingForPagesRequestCount;
    }
    state = StreamingRequestState::WaitingForDependencies;
    SetPendingLoadPriority(groupIndex, pending.priority);
    m_dependencyWaits.insert_or_assign(groupIndex, DependencyWait{ pending, dependency });
    m_dependencyWaitersByGroup[dependency].push_back(groupIndex);
}

void CLodStreamingSystem::WakeRequestsForDependency(uint32_t dependency) {
    const auto waitersIt = m_dependencyWaitersByGroup.find(dependency);
    if (waitersIt == m_dependencyWaitersByGroup.end()) {
        return;
    }
    const std::vector<uint32_t> waiters = std::move(waitersIt->second);
    m_dependencyWaitersByGroup.erase(waitersIt);
    for (const uint32_t groupIndex : waiters) {
        const auto waitIt = m_dependencyWaits.find(groupIndex);
        if (waitIt == m_dependencyWaits.end() || waitIt->second.dependency != dependency) {
            continue;
        }
        if (const uint32_t missing = FindMissingGroupDependency(groupIndex, true); missing != UINT32_MAX) {
            waitIt->second.dependency = missing;
            m_dependencyWaitersByGroup[missing].push_back(groupIndex);
            continue;
        }
        const CLodStreamingRequest request = waitIt->second.pending.request;
        m_dependencyWaits.erase(waitIt);
        PushOrUpdatePendingStreamingRequest(request, GetPendingLoadPriority(groupIndex));
    }
}

void CLodStreamingSystem::PruneStaleDependencyWaits() {
    if (m_dependencyWaits.empty()) {
        return;
    }
    const uint64_t liveWindow = static_cast<uint64_t>(m_streamingReadbackRingSize + 2u);
    m_staleReadyCompletionGroupsScratch.clear();
    for (const auto& [groupIndex, _] : m_dependencyWaits) {
        uint32_t parent = 0u;
        // Nothing stands in for a group without a coarser one: it is wanted before a view asks (QueueTopPortalGroups).
        if (groupIndex >= m_streamingDiagnosticsByGroup.size() || (IsGroupActive(groupIndex) && !TryGetCachedParentGroup(groupIndex, parent))) {
            continue;
        }
        const uint64_t lastRequestTick = m_streamingDiagnosticsByGroup[groupIndex].lastRequestTick;
        if (lastRequestTick == 0u || m_streamingDiagnosticTick > lastRequestTick + liveWindow) {
            m_staleReadyCompletionGroupsScratch.push_back(groupIndex);
        }
    }
    for (const uint32_t groupIndex : m_staleReadyCompletionGroupsScratch) {
        ClearStreamingRequestInProgress(groupIndex);
        ClearPendingLoadPriority(groupIndex);
    }
}

void CLodStreamingSystem::StageGroupWithoutPages(uint32_t groupIndex, ICLodGeometryStorage* meshManager) {
    MarkStreamingRequestDiskIo(groupIndex);
    if (!meshManager->CommitCLodGroupResidency(groupIndex, {}, {}, {}, {})) {
        ClearStreamingRequestInProgress(groupIndex);
        ClearPendingLoadPriority(groupIndex);
        return;
    }
    m_groupOwnedPages[groupIndex] = {};
    m_groupOwnedMeshPageKeys[groupIndex] = {};
    m_groupCommittedPageMaps[groupIndex] = {};
    m_pendingResidencyCommitGroups.insert(groupIndex);
    RecordStreamingCommitQueued(groupIndex);
    WakeReadyCompletionsForParent(groupIndex);
}

bool CLodStreamingSystem::IsStreamingRequestInProgress(uint32_t groupIndex) const {
    return groupIndex < m_streamingRequestStateByGroup.size()
        && m_streamingRequestStateByGroup[groupIndex] != StreamingRequestState::None;
}

void CLodStreamingSystem::MarkStreamingRequestPending(uint32_t groupIndex) {
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }

    auto& state = m_streamingRequestStateByGroup[groupIndex];
    if (state == StreamingRequestState::None) {
        ++m_streamingRequestsInProgressCount;
    }
    if (state != StreamingRequestState::PendingCpu) {
        ++m_pendingStreamingRequestCount;
    }
    if (state == StreamingRequestState::WaitingForPages && m_waitingForPagesRequestCount > 0u) {
        --m_waitingForPagesRequestCount;
    }
    state = StreamingRequestState::PendingCpu;
}

void CLodStreamingSystem::MarkStreamingRequestWaitingForPages(uint32_t groupIndex) {
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }

    auto& state = m_streamingRequestStateByGroup[groupIndex];
    if (state == StreamingRequestState::None) {
        ++m_streamingRequestsInProgressCount;
    }
    if (state == StreamingRequestState::PendingCpu && m_pendingStreamingRequestCount > 0u) {
        --m_pendingStreamingRequestCount;
    }
    if (state != StreamingRequestState::WaitingForPages) {
        ++m_waitingForPagesRequestCount;
    }
    state = StreamingRequestState::WaitingForPages;
}

void CLodStreamingSystem::MarkStreamingRequestDiskIo(uint32_t groupIndex) {
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }

    auto& state = m_streamingRequestStateByGroup[groupIndex];
    if (state == StreamingRequestState::None) {
        ++m_streamingRequestsInProgressCount;
    }
    if (state == StreamingRequestState::PendingCpu && m_pendingStreamingRequestCount > 0u) {
        --m_pendingStreamingRequestCount;
    }
    if (state == StreamingRequestState::WaitingForPages && m_waitingForPagesRequestCount > 0u) {
        --m_waitingForPagesRequestCount;
    }
    state = StreamingRequestState::DiskIo;
    RecordStreamingDiskQueued(groupIndex);
}

void CLodStreamingSystem::ClearStreamingRequestInProgress(uint32_t groupIndex) {
    ZoneScopedN("CLodStreamingSystem::ClearStreamingRequestInProgress");

    if (groupIndex >= m_streamingRequestStateByGroup.size()) {
        return;
    }

    auto& state = m_streamingRequestStateByGroup[groupIndex];
    if (state == StreamingRequestState::None) {
        return;
    }

    if (state == StreamingRequestState::PendingCpu
        && groupIndex < m_pendingStreamingRequestHeapIndexByGroup.size()) {
        ZoneScopedN("CLodStreamingSystem::ClearStreamingRequestInProgress::RemovePendingHeapEntry");
        const uint32_t heapIndex = m_pendingStreamingRequestHeapIndexByGroup[groupIndex];
        if (heapIndex != UINT32_MAX
            && heapIndex < m_pendingStreamingRequests.size()
            && m_pendingStreamingRequests[heapIndex].request.groupGlobalIndex == groupIndex) {
            auto higherPriority = [this](uint32_t lhsIndex, uint32_t rhsIndex) {
                const auto& lhs = m_pendingStreamingRequests[lhsIndex];
                const auto& rhs = m_pendingStreamingRequests[rhsIndex];
                if (lhs.priority != rhs.priority) {
                    return lhs.priority > rhs.priority;
                }
                return lhs.request.groupGlobalIndex < rhs.request.groupGlobalIndex;
            };

            auto swapEntries = [this](uint32_t a, uint32_t b) {
                std::swap(m_pendingStreamingRequests[a], m_pendingStreamingRequests[b]);
                m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[a].request.groupGlobalIndex] = a;
                m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[b].request.groupGlobalIndex] = b;
            };

            auto siftUp = [&](uint32_t index) {
                while (index > 0u) {
                    const uint32_t parent = (index - 1u) >> 1u;
                    if (!higherPriority(index, parent)) {
                        break;
                    }
                    swapEntries(index, parent);
                    index = parent;
                }
                return index;
            };

            auto siftDown = [&](uint32_t index) {
                for (;;) {
                    const uint32_t left = index * 2u + 1u;
                    const uint32_t right = left + 1u;
                    uint32_t best = index;
                    if (left < m_pendingStreamingRequests.size() && higherPriority(left, best)) {
                        best = left;
                    }
                    if (right < m_pendingStreamingRequests.size() && higherPriority(right, best)) {
                        best = right;
                    }
                    if (best == index) {
                        break;
                    }
                    swapEntries(index, best);
                    index = best;
                }
            };

            m_pendingStreamingRequestHeapIndexByGroup[groupIndex] = UINT32_MAX;
            if (heapIndex + 1u == m_pendingStreamingRequests.size()) {
                m_pendingStreamingRequests.pop_back();
            } else {
                m_pendingStreamingRequests[heapIndex] = m_pendingStreamingRequests.back();
                m_pendingStreamingRequests.pop_back();
                const uint32_t movedGroup = m_pendingStreamingRequests[heapIndex].request.groupGlobalIndex;
                m_pendingStreamingRequestHeapIndexByGroup[movedGroup] = heapIndex;
                const uint32_t adjustedIndex = siftUp(heapIndex);
                siftDown(adjustedIndex);
            }
        }
    }

    if (state == StreamingRequestState::PendingCpu && m_pendingStreamingRequestCount > 0u) {
        --m_pendingStreamingRequestCount;
    }
    if (state == StreamingRequestState::WaitingForPages && m_waitingForPagesRequestCount > 0u) {
        --m_waitingForPagesRequestCount;
    }
    if (m_streamingRequestsInProgressCount > 0u) {
        --m_streamingRequestsInProgressCount;
    }
    if (state == StreamingRequestState::WaitingForDependencies) {
        m_dependencyWaits.erase(groupIndex);
    }
    state = StreamingRequestState::None;
    {
        ZoneScopedN("CLodStreamingSystem::ClearStreamingRequestInProgress::EraseReadyCompletion");
        auto readyIt =
            m_readyStreamingCompletionsByGroup.find(groupIndex);
        if (readyIt != m_readyStreamingCompletionsByGroup.end()) {
            m_readyStreamingCompletionBytes -=
                std::min(
                    m_readyStreamingCompletionBytes,
                    CLodReadyCompletionStorageBytes(readyIt->second));
            m_readyStreamingCompletionsByGroup.erase(readyIt);
        }
    }
    if (groupIndex < m_readyStreamingCompletionRetryQueuedByGroup.size()) {
        m_readyStreamingCompletionRetryQueuedByGroup[groupIndex] = 0u;
    }
    if (groupIndex <
        m_readyStreamingCompletionPageCreditWaitQueuedByGroup.size()) {
        m_readyStreamingCompletionPageCreditWaitQueuedByGroup[groupIndex] =
            0u;
    }
    if (groupIndex < m_readyStreamingCompletionWaitPageByGroup.size()) {
        m_readyStreamingCompletionWaitPageByGroup[groupIndex] = UINT32_MAX;
        m_readyStreamingCompletionWaitKeyByGroup[groupIndex] =
            kInvalidCLodMeshPageKey;
    }
    if (groupIndex < m_readyStreamingCompletionWaitParentByGroup.size()) {
        m_readyStreamingCompletionWaitParentByGroup[groupIndex] = UINT32_MAX;
    }
    if (groupIndex < m_pendingStreamingRequestHeapIndexByGroup.size()) {
        m_pendingStreamingRequestHeapIndexByGroup[groupIndex] = UINT32_MAX;
    }
    if (groupIndex < m_pendingStreamingRequestGenerationByGroup.size()) {
        ++m_pendingStreamingRequestGenerationByGroup[groupIndex];
    }
    if (groupIndex < m_waitingForPagesRequestIndexByGroup.size()) {
        ZoneScopedN("CLodStreamingSystem::ClearStreamingRequestInProgress::RemoveWaitingForPagesEntry");
        const uint32_t waitingIndex = m_waitingForPagesRequestIndexByGroup[groupIndex];
        if (waitingIndex != UINT32_MAX &&
            waitingIndex < m_waitingForPagesRequests.size() &&
            m_waitingForPagesRequests[waitingIndex].request.groupGlobalIndex == groupIndex) {
            if (waitingIndex + 1u != m_waitingForPagesRequests.size()) {
                m_waitingForPagesRequests[waitingIndex] = m_waitingForPagesRequests.back();
                const uint32_t movedGroup = m_waitingForPagesRequests[waitingIndex].request.groupGlobalIndex;
                if (movedGroup < m_waitingForPagesRequestIndexByGroup.size()) {
                    m_waitingForPagesRequestIndexByGroup[movedGroup] = waitingIndex;
                }
            }
            m_waitingForPagesRequests.pop_back();
        }
        m_waitingForPagesRequestIndexByGroup[groupIndex] = UINT32_MAX;
    }
    RecordStreamingTerminal(groupIndex);
}

bool CLodStreamingSystem::IsGroupReadInFlight(uint32_t groupIndex) const {
    return groupIndex < m_streamingRequestStateByGroup.size()
        && m_streamingRequestStateByGroup[groupIndex] == StreamingRequestState::DiskIo
        && !m_readyStreamingCompletionsByGroup.contains(groupIndex)
        && !m_pendingResidencyCommitGroups.contains(groupIndex);
}

void CLodStreamingSystem::AbandonGroupLoad(uint32_t groupIndex, ICLodGeometryStorage* meshManager) {
    if (const auto preAllocIt = m_preAllocatedPagesByGroup.find(groupIndex);
        preAllocIt != m_preAllocatedPagesByGroup.end()) {
        ReleasePreAllocatedPages(preAllocIt->second, meshManager);
        m_preAllocatedPagesByGroup.erase(preAllocIt);
    }
    ClearStreamingRequestInProgress(groupIndex);
    ClearPendingLoadPriority(groupIndex);
}

uint32_t CLodStreamingSystem::GetPendingLoadPriority(uint32_t groupIndex) const {
    return groupIndex < m_pendingLoadPriorityByGroup.size() ? m_pendingLoadPriorityByGroup[groupIndex] : 0u;
}

void CLodStreamingSystem::SetPendingLoadPriority(uint32_t groupIndex, uint32_t priority) {
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }
    m_pendingLoadPriorityByGroup[groupIndex] = priority;
}

void CLodStreamingSystem::ClearPendingLoadPriority(uint32_t groupIndex) {
    if (groupIndex < m_pendingLoadPriorityByGroup.size()) {
        m_pendingLoadPriorityByGroup[groupIndex] = 0u;
    }
}

void CLodStreamingSystem::PushOrUpdatePendingStreamingRequest(const CLodStreamingRequest& req, uint32_t priority) {
    const uint32_t groupIndex = req.groupGlobalIndex;
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }

    MarkStreamingRequestPending(groupIndex);
    SetPendingLoadPriority(groupIndex, priority);
    const uint32_t generation = ++m_pendingStreamingRequestGenerationByGroup[groupIndex];

    auto higherPriority = [this](uint32_t lhsIndex, uint32_t rhsIndex) {
        const auto& lhs = m_pendingStreamingRequests[lhsIndex];
        const auto& rhs = m_pendingStreamingRequests[rhsIndex];
        if (lhs.priority != rhs.priority) {
            return lhs.priority > rhs.priority;
        }
        return lhs.request.groupGlobalIndex < rhs.request.groupGlobalIndex;
    };

    auto swapEntries = [this](uint32_t a, uint32_t b) {
        std::swap(m_pendingStreamingRequests[a], m_pendingStreamingRequests[b]);
        m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[a].request.groupGlobalIndex] = a;
        m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[b].request.groupGlobalIndex] = b;
    };

    auto siftUp = [&](uint32_t index) {
        while (index > 0u) {
            const uint32_t parent = (index - 1u) >> 1u;
            if (!higherPriority(index, parent)) {
                break;
            }
            swapEntries(index, parent);
            index = parent;
        }
    };

    auto siftDown = [&](uint32_t index) {
        for (;;) {
            const uint32_t left = index * 2u + 1u;
            const uint32_t right = left + 1u;
            uint32_t best = index;
            if (left < m_pendingStreamingRequests.size() && higherPriority(left, best)) {
                best = left;
            }
            if (right < m_pendingStreamingRequests.size() && higherPriority(right, best)) {
                best = right;
            }
            if (best == index) {
                break;
            }
            swapEntries(index, best);
            index = best;
        }
    };

    uint32_t heapIndex = m_pendingStreamingRequestHeapIndexByGroup[groupIndex];
    if (heapIndex == UINT32_MAX || heapIndex >= m_pendingStreamingRequests.size()
        || m_pendingStreamingRequests[heapIndex].request.groupGlobalIndex != groupIndex) {
        PendingStreamingRequest pending{};
        pending.request = req;
        pending.priority = priority;
        pending.generation = generation;
        pending.lastObservedTick = m_streamingDiagnosticTick;
        m_pendingStreamingRequests.push_back(pending);
        heapIndex = static_cast<uint32_t>(m_pendingStreamingRequests.size() - 1u);
        m_pendingStreamingRequestHeapIndexByGroup[groupIndex] = heapIndex;
        siftUp(heapIndex);
        return;
    }

    const uint32_t oldPriority = m_pendingStreamingRequests[heapIndex].priority;
    m_pendingStreamingRequests[heapIndex].request = req;
    m_pendingStreamingRequests[heapIndex].priority = priority;
    m_pendingStreamingRequests[heapIndex].generation = generation;
    m_pendingStreamingRequests[heapIndex].lastObservedTick =
        m_streamingDiagnosticTick;
    if (priority > oldPriority) {
        siftUp(heapIndex);
    } else if (priority < oldPriority) {
        siftDown(heapIndex);
    }
}

void CLodStreamingSystem::ParkStreamingRequestWaitingForPages(const PendingStreamingRequest& pending) {
    const uint32_t groupIndex = pending.request.groupGlobalIndex;
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }
    if (groupIndex >= m_streamingRequestStateByGroup.size()) {
        return;
    }

    MarkStreamingRequestWaitingForPages(groupIndex);
    SetPendingLoadPriority(groupIndex, pending.priority);

    uint32_t waitingIndex = groupIndex < m_waitingForPagesRequestIndexByGroup.size()
        ? m_waitingForPagesRequestIndexByGroup[groupIndex]
        : UINT32_MAX;
    if (waitingIndex != UINT32_MAX &&
        waitingIndex < m_waitingForPagesRequests.size() &&
        m_waitingForPagesRequests[waitingIndex].request.groupGlobalIndex == groupIndex) {
        m_waitingForPagesRequests[waitingIndex] = pending;
        return;
    }

    PendingStreamingRequest parked = pending;
    parked.generation = groupIndex < m_pendingStreamingRequestGenerationByGroup.size()
        ? m_pendingStreamingRequestGenerationByGroup[groupIndex]
        : pending.generation;
    m_waitingForPagesRequests.push_back(parked);
    waitingIndex = static_cast<uint32_t>(m_waitingForPagesRequests.size() - 1u);
    m_waitingForPagesRequestIndexByGroup[groupIndex] = waitingIndex;
}

void CLodStreamingSystem::RequeueWaitingForPagesRequests(uint32_t maxRequests) {
    if (maxRequests == 0u || m_waitingForPagesRequests.empty()) {
        return;
    }

    uint32_t requeued = 0u;
    uint32_t scanCount = std::min<uint32_t>(maxRequests, static_cast<uint32_t>(m_waitingForPagesRequests.size()));
    while (scanCount-- > 0u && !m_waitingForPagesRequests.empty()) {
        PendingStreamingRequest pending = m_waitingForPagesRequests.back();
        m_waitingForPagesRequests.pop_back();

        const uint32_t groupIndex = pending.request.groupGlobalIndex;
        if (groupIndex < m_waitingForPagesRequestIndexByGroup.size()) {
            m_waitingForPagesRequestIndexByGroup[groupIndex] = UINT32_MAX;
        }
        if (groupIndex >= m_streamingRequestStateByGroup.size() ||
            groupIndex >= m_pendingStreamingRequestGenerationByGroup.size()) {
            continue;
        }
        if (m_streamingRequestStateByGroup[groupIndex] != StreamingRequestState::WaitingForPages) {
            continue;
        }
        if (pending.generation != m_pendingStreamingRequestGenerationByGroup[groupIndex]) {
            ClearStreamingRequestInProgress(groupIndex);
            ClearPendingLoadPriority(groupIndex);
            continue;
        }
        if (!IsGroupActive(groupIndex) || IsGroupResident(groupIndex)) {
            ClearStreamingRequestInProgress(groupIndex);
            ClearPendingLoadPriority(groupIndex);
            continue;
        }

        const uint32_t priority = std::max<uint32_t>(pending.priority, GetPendingLoadPriority(groupIndex));
        PushOrUpdatePendingStreamingRequest(pending.request, priority);
        ++requeued;
    }

    if (requeued != 0u) {
        TracyPlot("CLodStreaming.Service.RequeuedWaitingForPages", static_cast<int64_t>(requeued));
    }
}

void CLodStreamingSystem::RequeuePendingStreamingRequest(const PendingStreamingRequest& pending) {
    const uint32_t groupIndex = pending.request.groupGlobalIndex;
    if (groupIndex >= m_streamingStorageGroupCapacity) {
        EnsureStreamingStorageCapacity(groupIndex + 1u);
    }
    if (groupIndex >= m_streamingRequestStateByGroup.size() ||
        m_streamingRequestStateByGroup[groupIndex] != StreamingRequestState::PendingCpu) {
        return;
    }
    if (groupIndex < m_pendingStreamingRequestHeapIndexByGroup.size()) {
        const uint32_t heapIndex = m_pendingStreamingRequestHeapIndexByGroup[groupIndex];
        if (heapIndex != UINT32_MAX &&
            heapIndex < m_pendingStreamingRequests.size() &&
            m_pendingStreamingRequests[heapIndex].request.groupGlobalIndex == groupIndex) {
            return;
        }
    }

    auto higherPriority = [this](uint32_t lhsIndex, uint32_t rhsIndex) {
        const auto& lhs = m_pendingStreamingRequests[lhsIndex];
        const auto& rhs = m_pendingStreamingRequests[rhsIndex];
        if (lhs.priority != rhs.priority) {
            return lhs.priority > rhs.priority;
        }
        return lhs.request.groupGlobalIndex < rhs.request.groupGlobalIndex;
    };

    auto swapEntries = [this](uint32_t a, uint32_t b) {
        std::swap(m_pendingStreamingRequests[a], m_pendingStreamingRequests[b]);
        m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[a].request.groupGlobalIndex] = a;
        m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[b].request.groupGlobalIndex] = b;
    };

    m_pendingStreamingRequests.push_back(pending);
    uint32_t index = static_cast<uint32_t>(m_pendingStreamingRequests.size() - 1u);
    m_pendingStreamingRequestHeapIndexByGroup[groupIndex] = index;
    while (index > 0u) {
        const uint32_t parent = (index - 1u) >> 1u;
        if (!higherPriority(index, parent)) {
            break;
        }
        swapEntries(index, parent);
        index = parent;
    }
}

bool CLodStreamingSystem::RemovePendingStreamingRequestAt(
    uint32_t removeIndex,
    PendingStreamingRequest& outRequest) {
    if (removeIndex >= m_pendingStreamingRequests.size()) {
        return false;
    }
    auto higherPriority = [this](uint32_t lhsIndex, uint32_t rhsIndex) {
        const auto& lhs = m_pendingStreamingRequests[lhsIndex];
        const auto& rhs = m_pendingStreamingRequests[rhsIndex];
        if (lhs.priority != rhs.priority) {
            return lhs.priority > rhs.priority;
        }
        return lhs.request.groupGlobalIndex < rhs.request.groupGlobalIndex;
    };

    auto swapEntries = [this](uint32_t a, uint32_t b) {
        std::swap(m_pendingStreamingRequests[a], m_pendingStreamingRequests[b]);
        m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[a].request.groupGlobalIndex] = a;
        m_pendingStreamingRequestHeapIndexByGroup[m_pendingStreamingRequests[b].request.groupGlobalIndex] = b;
    };

    outRequest = m_pendingStreamingRequests[removeIndex];
    const uint32_t groupIndex = outRequest.request.groupGlobalIndex;
    if (groupIndex < m_pendingStreamingRequestHeapIndexByGroup.size()
        && m_pendingStreamingRequestHeapIndexByGroup[groupIndex] == removeIndex) {
        m_pendingStreamingRequestHeapIndexByGroup[groupIndex] = UINT32_MAX;
    }

    if (m_pendingStreamingRequests.size() == 1u) {
        m_pendingStreamingRequests.pop_back();
        return true;
    }

    if (removeIndex == m_pendingStreamingRequests.size() - 1u) {
        m_pendingStreamingRequests.pop_back();
        return true;
    }

    m_pendingStreamingRequests[removeIndex] =
        m_pendingStreamingRequests.back();
    m_pendingStreamingRequests.pop_back();
    m_pendingStreamingRequestHeapIndexByGroup[
        m_pendingStreamingRequests[removeIndex].request.groupGlobalIndex] =
        removeIndex;

    uint32_t index = removeIndex;
    while (index > 0u) {
        const uint32_t parent = (index - 1u) >> 1u;
        if (!higherPriority(index, parent)) {
            break;
        }
        swapEntries(index, parent);
        index = parent;
    }
    if (index != removeIndex) {
        return true;
    }

    for (;;) {
        const uint32_t left = index * 2u + 1u;
        const uint32_t right = left + 1u;
        uint32_t best = index;
        if (left < m_pendingStreamingRequests.size() && higherPriority(left, best)) {
            best = left;
        }
        if (right < m_pendingStreamingRequests.size() && higherPriority(right, best)) {
            best = right;
        }
        if (best == index) {
            break;
        }
        swapEntries(index, best);
        index = best;
    }

    return true;
}

bool CLodStreamingSystem::PopHighestPriorityPendingStreamingRequest(
    PendingStreamingRequest& outRequest) {
    if (m_pendingStreamingRequests.empty()) {
        return false;
    }
    const uint32_t groupIndex =
        m_pendingStreamingRequests.front().request.groupGlobalIndex;
    if (groupIndex < m_streamingDiagnosticsByGroup.size()) {
        auto& diag = m_streamingDiagnosticsByGroup[groupIndex];
        diag.liveAtAdmission =
            diag.lastRequestTick != 0u &&
            m_streamingDiagnosticTick <=
                diag.lastRequestTick +
                    static_cast<uint64_t>(m_streamingReadbackRingSize + 2u);
    }
    return RemovePendingStreamingRequestAt(0u, outRequest);
}

} // namespace org::clod
