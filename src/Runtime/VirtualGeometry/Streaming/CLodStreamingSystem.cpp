#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#include "Render/RenderGraph/RenderGraph.h"
#include <ORGClusterLOD/Runtime/CLodAnchors.h>

#include <algorithm>
#include <bit>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <format>
#include <numeric>
#include <optional>
#include <span>
#include <unordered_set>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>
#include <BasicTelemetry/Tracy.h>
#include <nlohmann/json.hpp>

#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>
#include "VirtualGeometry/Streaming/RenderPasses/CLodStreamingBeginFramePass.h"
#include "VirtualGeometry/Streaming/RenderPasses/CLodStreamingFeedbackSortPass.h"
#include "VirtualGeometry/Streaming/RenderPasses/CLodStreamingUsedPagesPass.h"
#include "VirtualGeometry/Streaming/CLodStreamingReadbackSources.h"
#include "VirtualGeometry/Streaming/RenderPasses/CLodDirectStorageLaunchPass.h"
#include "Render/Runtime/ExternalSignalReservation.h"
#include "Render/Runtime/UploadTypes.h"
#include "OpenRenderGraph/ExternalClient.h"
#include "Managers/UploadInstance.h"
#include "Interfaces/IDynamicDeclaredResources.h"
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/OpenRenderGraphSettings.h"
#include "RenderPasses/StreamingUploadPass.h"
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGModuleServices/Buffers/DynamicBuffer.h>
#include "Resources/BackedResource.h"
#include <BasicTelemetry/Telemetry.h>
#include <ORGModuleServices/Modules/FileReadService.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>

namespace org::clod {

namespace {
uint64_t ClodDiagNowMs()
{
    using Clock = std::chrono::steady_clock;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count());
}

bool HostHoldsCLodStreamingService()
{
    static bool logged = false;
    const bool suppressed = (org::clod::CLodHostStreamingHold() & org::clod::CLodStreamingHoldService) != 0u;
    if (suppressed && !logged) {
        logged = true;
        spdlog::info("CLod streaming: suspending streaming service while the host holds it");
    }
    return suppressed;
}

bool HostHoldsCLodStreamingReadbacks()
{
    static bool logged = false;
    const bool suppressed = (org::clod::CLodHostStreamingHold() & org::clod::CLodStreamingHoldReadbacks) != 0u;
    if (suppressed && !logged) {
        logged = true;
        spdlog::info("CLod streaming: suppressing new streaming feedback readbacks for deterministic sampling");
    }
    return suppressed;
}

// Whether a variable is set to a number from 1 to `most`.
bool EnvironmentAsks(const char* name, char most) {
    const char* text = std::getenv(name);
    return text != nullptr && text[0] >= '1' && text[0] <= most;
}

uint32_t EnvironmentLimit(const char* name, uint32_t otherwise, uint32_t most) {
    const char* text = std::getenv(name);
    const unsigned long value = text != nullptr && text[0] != 0 ? std::strtoul(text, nullptr, 10) : 0ul;
    return value != 0ul ? static_cast<uint32_t>(std::min<unsigned long>(value, most)) : otherwise;
}

org::services::memory::MemoryShares* HostMemoryShares() {
    return org::clod::CLodHostServicesInstalled() ? org::clod::InstalledCLodHostServices().memoryShares.get() : nullptr;
}

// Shows visit(const void*) a buffer that the GPU has written.
template <class Visit>
void ReadStaging(const std::shared_ptr<org::Buffer>& buffer, Visit&& visit) {
    if (!buffer) return;
    auto resource = buffer->GetAPIResource();
    void* mapped = nullptr;
    resource.Map(&mapped);
    if (mapped == nullptr) return;
    visit(static_cast<const void*>(mapped));
    resource.Unmap(0, 0);
}

uint32_t ReadStagedCount(const std::shared_ptr<org::Buffer>& buffer, uint32_t most) {
    uint32_t count = 0u;
    ReadStaging(buffer, [&](const void* mapped) { std::memcpy(&count, mapped, sizeof(count)); });
    return std::min(count, most);
}

}

namespace {
    struct CLodStreamingUploadSnapshotKey {
        uint64_t dstResourceId = 0;
        uint64_t srcResourceId = 0;
        size_t dstOffset = 0;
        size_t srcOffset = 0;
        size_t size = 0;

        bool operator==(const CLodStreamingUploadSnapshotKey&) const = default;
    };

    std::vector<CLodStreamingUploadSnapshotKey> MakeStreamingUploadSnapshotKey(
        const std::vector<org::StreamingUploadDescriptor>& uploads) {
        std::vector<CLodStreamingUploadSnapshotKey> key;
        key.reserve(uploads.size());
        for (const auto& upload : uploads) {
            key.push_back({
                upload.dstResource ? upload.dstResource->GetGlobalResourceID() : 0ull,
                upload.srcUploadBuffer ? upload.srcUploadBuffer->GetGlobalResourceID() : 0ull,
                upload.dstOffset,
                upload.srcOffset,
                upload.size,
            });
        }
        return key;
    }

    struct CLodStructuralStreamingUploadFrameData {
        struct Copy {
            org::PreparedResourceReference destination{};
            org::PreparedResourceReference source{};
            uint64_t destinationOffset = 0;
            uint64_t sourceOffset = 0;
            uint64_t size = 0;
            std::shared_ptr<org::TrackedUploadTicket> ticket;
        };
        std::vector<Copy> copies;
    };

    class CLodStructuralStreamingUploadPass final
        : public org::TypedRenderGraphPass<CLodStructuralStreamingUploadPass,
              CLodStructuralStreamingUploadFrameData>,
          public org::IDynamicDeclaredResources {
    public:
        using ConsumeUploadsFn = std::function<std::vector<org::StreamingUploadDescriptor>()>;

        explicit CLodStructuralStreamingUploadPass(ConsumeUploadsFn consumeUploads)
            : m_consumeUploads(std::move(consumeUploads)) {}

        bool DeclaredResourcesChanged() const override {
            ZoneScopedN("CLodStructuralStreamingUploadPass::DeclaredResourcesChanged::SnapshotOnly");

            if (!m_uploadSnapshotValid) {
                m_uploadSnapshot = m_consumeUploads ? m_consumeUploads() : std::vector<org::StreamingUploadDescriptor>{};
                m_uploadSnapshotValid = true;
            }

            org::StreamingUploadInputs nextInputs{};
            nextInputs.uploads = m_uploadSnapshot;

            auto nextKey = MakeStreamingUploadSnapshotKey(nextInputs.uploads);
            const bool changed = !m_initialized || nextKey != m_snapshotKey;
            m_initialized = true;
            m_snapshotKey = std::move(nextKey);
            m_inputs = std::move(nextInputs);
            return changed;
        }

        bool RequiresPassRebindAfterDeclarationRefresh() const noexcept override { return false; }
        bool DeclarationsProvidedByImmediateCommands() const noexcept override { return true; }

        void Declare(org::PassBuilder& builder) {
            for (const auto& upload : m_inputs.uploads) {
                if (!upload.dstResource || !upload.srcUploadBuffer || upload.size == 0) continue;
                builder.CopySource(upload.srcUploadBuffer);
                builder.CopyDestination(upload.dstResource);
            }
            builder.PreferQueue(org::QueueKind::Copy);
        }

        CLodStructuralStreamingUploadFrameData Prepare(const org::PassPrepareContext& preparation) {
            if (!m_uploadSnapshotValid) {
                m_uploadSnapshot = m_consumeUploads
                    ? m_consumeUploads() : std::vector<org::StreamingUploadDescriptor>{};
                m_uploadSnapshotValid = true;
                m_inputs.uploads = m_uploadSnapshot;
            }
            CLodStructuralStreamingUploadFrameData frame;
            frame.copies.reserve(m_inputs.uploads.size());
            for (const auto& upload : m_inputs.uploads) {
                if (upload.ticket && upload.ticket->state.load(std::memory_order_acquire) ==
                    org::TrackedUploadTicketState::Cancelled) {
                    continue;
                }
                if (!upload.dstResource || !upload.srcUploadBuffer || upload.size == 0) {
                    continue;
                }
                frame.copies.push_back({
                    preparation.CaptureResource(upload.dstResource->GetGlobalResourceID()),
                    preparation.CaptureResource(upload.srcUploadBuffer->GetGlobalResourceID()),
                    upload.dstOffset, upload.srcOffset, upload.size, upload.ticket});
            }
            m_uploadSnapshot.clear();
            m_uploadSnapshotValid = false;
            return frame;
        }

        static void Record(const CLodStructuralStreamingUploadFrameData& frame,
            org::PassRecordContext& recording) {
            for (const auto& copy : frame.copies) {
                if (copy.ticket && copy.ticket->state.load(std::memory_order_acquire) ==
                    org::TrackedUploadTicketState::Cancelled) continue;
                recording.Commands().CopyBufferRegion(
                    recording.Resolve(copy.destination).GetHandle(), copy.destinationOffset,
                    recording.Resolve(copy.source).GetHandle(), copy.sourceOffset, copy.size);
            }
        }

    private:
        ConsumeUploadsFn m_consumeUploads;
        mutable std::vector<org::StreamingUploadDescriptor> m_uploadSnapshot;
        mutable org::StreamingUploadInputs m_inputs;
        mutable std::vector<CLodStreamingUploadSnapshotKey> m_snapshotKey;
        mutable bool m_uploadSnapshotValid = false;
        mutable bool m_initialized = false;
    };

    struct CLodAsyncUploadSnapshot {
        std::vector<std::shared_ptr<CLodUploadBatch>> batches;
        std::vector<std::shared_ptr<org::Resource>> destinations;
        rhi::Timeline completionTimeline;
        uint64_t completionValue = 0;
    };

    // The state a copy pass declares for a resource (as PassBuilder::CopySource and CopyDestination do).
    org::ResourceState CopyState(rhi::ResourceAccessType access) {
        return {access, rhi::AccessToLayout(access, true), rhi::RenderSyncFromAccess(access)};
    }

    struct CLodStructuralAsyncUploadFrameData {
        struct Copy {
            org::PreparedResourceReference destination{}, source{};
            uint64_t destinationOffset = 0, sourceOffset = 0, size = 0;
        };
        std::vector<Copy> copies;
    };

    class CLodUploadSignalReservation final : public org::PreparedLifecycleEffect {
    public:
        CLodUploadSignalReservation(rhi::Timeline timeline, uint64_t value,
            std::vector<std::shared_ptr<CLodUploadBatch>> batches)
            : m_signal{timeline, value}, m_batches(std::move(batches)) {}
        std::span<const org::ExternalTimelinePoint> SignalsAfterCompletion() const override {
            return {&m_signal, 1u};
        }
        void Submitted(org::SubmissionContext) const override {
            (void)m_resolved.exchange(true, std::memory_order_acq_rel);
        }
        void Abandoned(org::AbandonReason) const override {
            if (m_resolved.exchange(true)) return;
            for (const auto& batch : m_batches) {
                if (!batch || !batch->ticket) continue;
                auto expected = CLodUploadTicketState::Submitted;
                batch->ticket->state.compare_exchange_strong(expected,
                    CLodUploadTicketState::Cancelled, std::memory_order_acq_rel);
            }
        }
    private:
        org::ExternalTimelinePoint m_signal{};
        std::vector<std::shared_ptr<CLodUploadBatch>> m_batches;
        mutable std::atomic<bool> m_resolved{false};
    };

    class CLodStructuralAsyncUploadPass final
        : public org::TypedRenderGraphPass<CLodStructuralAsyncUploadPass,
              CLodStructuralAsyncUploadFrameData>,
          public org::IDynamicDeclaredResources {
    public:
        using TryAcquireSnapshotFn = std::function<bool(CLodAsyncUploadSnapshot&)>;
        using SubmitSnapshotFn = std::function<org::PassReturn(CLodAsyncUploadSnapshot&)>;

        CLodStructuralAsyncUploadPass(
            TryAcquireSnapshotFn tryAcquireSnapshot,
            SubmitSnapshotFn submitSnapshot)
            : m_tryAcquireSnapshot(std::move(tryAcquireSnapshot))
            , m_submitSnapshot(std::move(submitSnapshot)) {}

        // Prepare copies the snapshot DeclaredResourcesChanged took last, not the declaration's, so a declaration
        // must be in place before the frame that copies it.
        bool PreparesOnlyDeclaredWork() const noexcept override { return false; }
        bool DeclaredResourcesChanged() const override {
            ZoneScopedN("CLodStructuralAsyncUploadPass::DeclaredResourcesChanged::SnapshotOnly");

            CancelClaimedSnapshot();
            CLodAsyncUploadSnapshot nextSnapshot{};
            bool armed = false;
            {
                ZoneScopedN("CLodStructuralAsyncUploadPass::DeclaredResourcesChanged::AcquireSnapshot");
                armed = m_tryAcquireSnapshot && m_tryAcquireSnapshot(nextSnapshot);
            }
            std::vector<uint64_t> nextResourceIds;
            if (armed) {
                ZoneScopedN("CLodStructuralAsyncUploadPass::DeclaredResourcesChanged::BuildResourceIds");
                for (const auto& batch : nextSnapshot.batches) {
                    if (!batch) continue;
                    nextResourceIds.reserve(nextResourceIds.size() + batch->copies.size() * 2u);
                    for (const auto& copy : batch->copies) {
                        if (!copy.destination || !copy.staging || copy.size == 0u) continue;
                        nextResourceIds.push_back(copy.destination->GetGlobalResourceID());
                        nextResourceIds.push_back(copy.staging->GetGlobalResourceID());
                    }
                }
            }

            bool changed = false;
            {
                ZoneScopedN("CLodStructuralAsyncUploadPass::DeclaredResourcesChanged::InstallSnapshot");
                changed = !m_initialized || nextResourceIds != m_declaredResourceIds;
                m_initialized = true;
                m_declaredResourceIds = std::move(nextResourceIds);
                m_armed = armed;
                m_snapshot = std::move(nextSnapshot);
            }
            return changed;
        }

        bool RequiresPassRebindAfterDeclarationRefresh() const noexcept override { return false; }
        void Declare(org::PassBuilder& builder) {
            ZoneScopedN("CLodStructuralAsyncUploadPass::DeclareResourceUsages");
            for (const auto& batch : m_snapshot.batches) {
                if (!batch) continue;
                for (const auto& copy : batch->copies) {
                    if (!copy.destination || !copy.staging || copy.size == 0u) continue;
                    builder.CopySource(copy.staging);
                    builder.CopyDestination(copy.destination);
                }
            }
            builder.PreferQueue(org::QueueKind::Graphics);
        }

        CLodStructuralAsyncUploadFrameData Prepare(const org::PassPrepareContext& preparation) {
            CLodStructuralAsyncUploadFrameData data;
            if (!m_armed) return data;
            for (const auto& batch : m_snapshot.batches) {
                if (!batch) continue;
                for (const auto& copy : batch->copies) {
                    if (!copy.destination || !copy.staging || !copy.size) continue;
                    data.copies.push_back({
                        preparation.CaptureResource(copy.destination->GetGlobalResourceID()),
                        preparation.CaptureResource(copy.staging->GetGlobalResourceID()),
                        copy.destinationOffset, copy.stagingOffset, copy.size});
                }
            }
            if (data.copies.empty() || !m_submitSnapshot) return data;
            auto submission = m_submitSnapshot(m_snapshot);
            if (submission.fence || submission.fenceValue ||
                submission.externalSignalsAfterCompletion.size() != 1u) return {};
            const auto completionValue = m_snapshot.completionValue;
            preparation.Reserve(std::make_shared<CLodUploadSignalReservation>(
                m_snapshot.completionTimeline, completionValue, m_snapshot.batches));
            m_armed = false;
            return data;
        }

        static void Record(const CLodStructuralAsyncUploadFrameData& data,
            org::PassRecordContext& recording) {
            for (const auto& copy : data.copies) recording.Commands().CopyBufferRegion(
                recording.Resolve(copy.destination).GetHandle(), copy.destinationOffset,
                recording.Resolve(copy.source).GetHandle(), copy.sourceOffset, copy.size);
        }

        void ShutdownPass() { CancelClaimedSnapshot(); }

        // Takes the published upload batches and submits their copies through `client` on `queueSlot`.
        // The copies signal the batches' completion timeline. If the submission fails, the batches are cancelled.
        void SubmitTo(org::ExternalClient& client, uint32_t queueSlot) {
            ZoneScopedN("CLodAsyncUpload::SubmitTo");
            CLodAsyncUploadSnapshot snapshot{};
            if (!m_tryAcquireSnapshot || !m_tryAcquireSnapshot(snapshot)) return;
            struct Copy { rhi::ResourceHandle destination, source; uint64_t destinationOffset, sourceOffset, size; };
            std::vector<Copy> copies;
            std::vector<org::ExternalClient::Access> accesses;
            const auto copySource = CopyState(rhi::ResourceAccessType::CopySource);
            const auto copyDest = CopyState(rhi::ResourceAccessType::CopyDest);
            for (const auto& batch : snapshot.batches) {
                if (!batch) continue;
                for (const auto& copy : batch->copies) {
                    if (!copy.destination || !copy.staging || !copy.size) continue;
                    accesses.push_back({copy.staging.get(), {}, copySource});
                    accesses.push_back({copy.destination.get(), {}, copyDest});
                    copies.push_back({copy.destination->GetAPIResource().GetHandle(), copy.staging->GetAPIResource().GetHandle(),
                        copy.destinationOffset, copy.stagingOffset, copy.size});
                }
            }
            auto cancel = [](const std::vector<std::shared_ptr<CLodUploadBatch>>& cancelled) {
                for (const auto& batch : cancelled) {
                    if (!batch || !batch->ticket) continue;
                    for (auto state : {CLodUploadTicketState::Claimed, CLodUploadTicketState::Submitted}) {
                        auto expected = state;
                        if (batch->ticket->state.compare_exchange_strong(expected, CLodUploadTicketState::Cancelled,
                                std::memory_order_acq_rel, std::memory_order_acquire)) break;
                    }
                }
            };
            if (copies.empty() || !m_submitSnapshot) { cancel(snapshot.batches); return; }
            for (const auto& batch : snapshot.batches) {
                if (!batch || !batch->ticket) continue;
                batch->ticket->failed.reset();
                batch->ticket->outcomeKnown.store(false, std::memory_order_relaxed);  // m_submitSnapshot's release publishes it
            }
            const auto submission = m_submitSnapshot(snapshot);
            if (submission.fence || submission.fenceValue || submission.externalSignalsAfterCompletion.size() != 1u) {
                cancel(snapshot.batches);
                return;
            }
            const rhi::TimelinePoint signal{snapshot.completionTimeline.GetHandle(), snapshot.completionValue};
            // Queued behind the submission thread, it can still fail there: the tickets keep the flag, and ObserveUploadBatchTickets
            // cancels the batches then.
            const auto batches = snapshot.batches;
            try {
                const auto submitted = client.Submit(queueSlot, accesses, [&](rhi::CommandList& list) {
                    for (const auto& copy : copies)
                        list.CopyBufferRegion(copy.destination, copy.destinationOffset, copy.source, copy.sourceOffset, copy.size);
                }, {&signal, 1}, std::make_shared<CLodAsyncUploadSnapshot>(std::move(snapshot)), {}, true);
                for (const auto& batch : batches) {
                    if (!batch || !batch->ticket) continue;
                    batch->ticket->failed = submitted.failed;
                    batch->ticket->outcomeKnown.store(true, std::memory_order_release);
                }
            } catch (const std::exception& error) {
                spdlog::error("CLod async upload submission failed: {}", error.what());
                cancel(batches);
                for (const auto& batch : batches)
                    if (batch && batch->ticket) batch->ticket->outcomeKnown.store(true, std::memory_order_release);
            }
        }

    private:
        TryAcquireSnapshotFn m_tryAcquireSnapshot;
        SubmitSnapshotFn m_submitSnapshot;
        mutable CLodAsyncUploadSnapshot m_snapshot;
        mutable std::vector<uint64_t> m_declaredResourceIds;
        mutable bool m_armed = false;
        mutable bool m_initialized = false;

        void CancelClaimedSnapshot() const {
            for (const auto& batch : m_snapshot.batches) {
                if (!batch || !batch->ticket) continue;
                auto expected = CLodUploadTicketState::Claimed;
                batch->ticket->state.compare_exchange_strong(
                    expected,
                    CLodUploadTicketState::Cancelled,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire);
            }
            m_snapshot = {};
            m_armed = false;
        }
    };

    struct CLodStreamingReadbackSnapshot {
        CLodReadbackBuffers sources;
        CLodReadbackBuffers staging;
        uint32_t selectedSlot = UINT32_MAX;
    };

    struct CLodStructuralReadbackFrameData {
        struct Copy {
            org::PreparedResourceReference destination{}, source{};
            uint64_t bytes = 0;
        };
        std::vector<Copy> copies;
    };

    class CLodReadbackSignalReservation final : public org::PreparedLifecycleEffect {
    public:
        CLodReadbackSignalReservation(org::ExternalTimelinePoint signal,
            std::function<void()> cancel)
            : m_signal(signal), m_cancel(std::move(cancel)) {}
        std::span<const org::ExternalTimelinePoint> SignalsAfterCompletion() const override {
            return {&m_signal, 1u};
        }
        void Submitted(org::SubmissionContext) const override {
            (void)m_resolved.exchange(true, std::memory_order_acq_rel);
        }
        void Abandoned(org::AbandonReason) const override {
            if (!m_resolved.exchange(true) && m_cancel) m_cancel();
        }
    private:
        org::ExternalTimelinePoint m_signal{};
        std::function<void()> m_cancel;
        mutable std::atomic<bool> m_resolved{false};
    };

    class CLodStructuralStreamingReadbackCopyPass final
        : public org::TypedRenderGraphPass<CLodStructuralStreamingReadbackCopyPass,
              CLodStructuralReadbackFrameData>,
          public org::IDynamicDeclaredResources {
    public:
        using TryAcquireSnapshotFn = std::function<bool(CLodStreamingReadbackSnapshot&)>;
        using CompleteSnapshotFn = std::function<org::PassReturn(uint32_t)>;
        using CancelSnapshotFn = std::function<void(uint32_t)>;
        // After a successful Submit: the slot and the submission's failure flag (org::ExternalClient::Signal::failed).
        using NoteSubmittedFn = std::function<void(uint32_t, std::shared_ptr<const std::atomic<bool>>)>;

        CLodStructuralStreamingReadbackCopyPass(
            TryAcquireSnapshotFn tryAcquireSnapshot,
            CompleteSnapshotFn completeSnapshot,
            CancelSnapshotFn cancelSnapshot,
            NoteSubmittedFn noteSubmitted)
            : m_tryAcquireSnapshot(std::move(tryAcquireSnapshot))
            , m_completeSnapshot(std::move(completeSnapshot))
            , m_cancelSnapshot(std::move(cancelSnapshot))
            , m_noteSubmitted(std::move(noteSubmitted)) {}

        // Prepare copies the snapshot DeclaredResourcesChanged took last, not the declaration's, so a declaration
        // must be in place before the frame that copies it.
        bool PreparesOnlyDeclaredWork() const noexcept override { return false; }
        bool DeclaredResourcesChanged() const override {
            ZoneScopedN("CLodStructuralStreamingReadbackCopyPass::DeclaredResourcesChanged::SnapshotOnly");

            CancelArmedSnapshot();
            CLodStreamingReadbackSnapshot nextSnapshot{};
            const bool armed = m_tryAcquireSnapshot && m_tryAcquireSnapshot(nextSnapshot);
            std::vector<uint64_t> nextKey;
            if (armed) {
                for (size_t i = 0; i < nextSnapshot.sources.size(); ++i) {
                    nextKey.push_back(nextSnapshot.sources[i] ? nextSnapshot.sources[i]->GetGlobalResourceID() : 0ull);
                    nextKey.push_back(nextSnapshot.staging[i] ? nextSnapshot.staging[i]->GetGlobalResourceID() : 0ull);
                }
                nextKey.push_back(nextSnapshot.selectedSlot);
            }

            const bool changed = !m_initialized || nextKey != m_snapshotKey;
            m_initialized = true;
            m_armed = armed;
            m_snapshot = std::move(nextSnapshot);
            m_snapshotKey = std::move(nextKey);
            return changed;
        }

        bool RequiresPassRebindAfterDeclarationRefresh() const noexcept override { return false; }
        void Declare(org::PassBuilder& builder) {
            for (size_t i = 0; i < m_snapshot.sources.size(); ++i) DeclareCopy(builder, m_snapshot.staging[i], m_snapshot.sources[i]);
            builder.PreferQueue(org::QueueKind::Graphics);
        }

        CLodStructuralReadbackFrameData Prepare(const org::PassPrepareContext& preparation) {
            CLodStructuralReadbackFrameData frame;
            if (!m_armed || !m_completeSnapshot) return frame;
            for (size_t i = 0; i < m_snapshot.sources.size(); ++i) CaptureCopy(frame, preparation, m_snapshot.staging[i], m_snapshot.sources[i]);
            const uint32_t selectedSlot = m_snapshot.selectedSlot;
            org::PassReturn ret = m_completeSnapshot(selectedSlot);
            if (ret.fence && ret.fenceValue) {
                preparation.Reserve(std::make_shared<CLodReadbackSignalReservation>(
                    org::ExternalTimelinePoint{*ret.fence, ret.fenceValue},
                    [cancel = m_cancelSnapshot, selectedSlot] {
                        if (cancel) cancel(selectedSlot);
                    }));
            }
            m_armed = false;
            return frame;
        }

        static void Record(const CLodStructuralReadbackFrameData& frame,
            org::PassRecordContext& recording) {
            for (const auto& copy : frame.copies) recording.Commands().CopyBufferRegion(
                recording.Resolve(copy.destination).GetHandle(), 0u,
                recording.Resolve(copy.source).GetHandle(), 0u, copy.bytes);
        }

        void ShutdownPass() { CancelArmedSnapshot(); }

        // Takes the next readback staging slot and submits copies of the streaming feedback buffers into it, through
        // `client` on `queueSlot`. The copies signal the slot's readback fence. If the submission fails, the slot is freed.
        void SubmitTo(org::ExternalClient& client, uint32_t queueSlot) {
            ZoneScopedN("CLodStreamingReadback::SubmitTo");
            CLodStreamingReadbackSnapshot snapshot{};
            if (!m_tryAcquireSnapshot || !m_tryAcquireSnapshot(snapshot) || !m_completeSnapshot) return;
            struct Copy { rhi::ResourceHandle destination, source; uint64_t bytes; };
            std::vector<Copy> copies;
            std::vector<org::ExternalClient::Access> accesses;
            const auto copySource = CopyState(rhi::ResourceAccessType::CopySource);
            const auto copyDest = CopyState(rhi::ResourceAccessType::CopyDest);
            auto add = [&](const std::shared_ptr<org::Buffer>& staging, const std::shared_ptr<org::Buffer>& source) {
                uint64_t bytes = 0;
                if (!source || !staging || !source->TryGetBufferByteSize(bytes) || !bytes) return;
                accesses.push_back({source.get(), {}, copySource});
                accesses.push_back({staging.get(), {}, copyDest});
                copies.push_back({staging->GetAPIResource().GetHandle(), source->GetAPIResource().GetHandle(), bytes});
            };
            for (size_t i = 0; i < snapshot.sources.size(); ++i) add(snapshot.staging[i], snapshot.sources[i]);
            const auto selectedSlot = snapshot.selectedSlot;
            const auto completed = m_completeSnapshot(selectedSlot);
            if (!completed.fence || !completed.fenceValue) {
                if (m_cancelSnapshot) m_cancelSnapshot(selectedSlot);
                return;
            }
            const rhi::TimelinePoint signal{completed.fence->GetHandle(), completed.fenceValue};
            try {
                const auto submitted = client.Submit(queueSlot, accesses, [&](rhi::CommandList& list) {
                    for (const auto& copy : copies) list.CopyBufferRegion(copy.destination, 0u, copy.source, 0u, copy.bytes);
                }, {&signal, 1}, std::make_shared<CLodStreamingReadbackSnapshot>(std::move(snapshot)), {}, true);
                if (m_noteSubmitted) m_noteSubmitted(selectedSlot, submitted.failed);
            } catch (const std::exception& error) {
                spdlog::error("CLod streaming readback submission failed: {}", error.what());
                if (m_cancelSnapshot) m_cancelSnapshot(selectedSlot);
            }
        }

    private:
        static void DeclareCopy(org::PassBuilder& builder,
            const std::shared_ptr<org::Buffer>& staging,
            const std::shared_ptr<org::Buffer>& source) {
            if (!source || !staging) return;
            builder.CopySource(source);
            builder.CopyDestination(staging);
        }

        static void CaptureCopy(CLodStructuralReadbackFrameData& frame,
            const org::PassPrepareContext& preparation,
            const std::shared_ptr<org::Buffer>& staging,
            const std::shared_ptr<org::Buffer>& source) {
            if (!source || !staging) return;
            uint64_t bytes = 0;
            if (source->TryGetBufferByteSize(bytes) && bytes > 0) {
                frame.copies.push_back({
                    preparation.CaptureResource(staging->GetGlobalResourceID()),
                    preparation.CaptureResource(source->GetGlobalResourceID()), bytes});
            }
        }

        TryAcquireSnapshotFn m_tryAcquireSnapshot;
        CompleteSnapshotFn m_completeSnapshot;
        CancelSnapshotFn m_cancelSnapshot;
        NoteSubmittedFn m_noteSubmitted;
        mutable CLodStreamingReadbackSnapshot m_snapshot;
        mutable std::vector<uint64_t> m_snapshotKey;
        mutable bool m_armed = false;
        mutable bool m_initialized = false;

        void CancelArmedSnapshot() const {
            if (m_armed && m_cancelSnapshot && m_snapshot.selectedSlot != UINT32_MAX) {
                m_cancelSnapshot(m_snapshot.selectedSlot);
            }
            m_armed = false;
            m_snapshot = {};
        }
    };


}

std::shared_ptr<CLodStreamingGraphBinding> CLodStreamingGraphBinding::CreateSharing(const CLodStreamingGraphBinding& previous) {
    auto binding = std::make_shared<CLodStreamingGraphBinding>();
    binding->loadRequestKeys = previous.loadRequestKeys;
    binding->loadRequests = previous.loadRequests;
    binding->loadCounter = previous.loadCounter;
    binding->runtimeState = previous.runtimeState;
    binding->usedGroupsBits = previous.usedGroupsBits;
    binding->useState = previous.useState;
    binding->useReport = previous.useReport;
    binding->sourceGroupMismatchCounter = previous.sourceGroupMismatchCounter;
    binding->sourceGroupMismatchDetails = previous.sourceGroupMismatchDetails;
    binding->frameConstants = previous.frameConstants;
    binding->sort = previous.sort;
    return binding;
}

std::shared_ptr<CLodStreamingGraphBinding> CLodStreamingGraphBinding::Create() {
    auto binding = std::make_shared<CLodStreamingGraphBinding>();
    auto tagBufferUsage = [](const std::shared_ptr<org::Buffer>& buffer, std::string_view usage) {
        if (buffer) {
            org::memory::SetResourceUsageHint(*buffer, std::string(usage));
        }
    };


    binding->loadRequests = CreateAliasedUnmaterializedStructuredBuffer(
        CLodStreamingRequestCapacity,
        sizeof(CLodStreamingRequest),
        true,
        false,
        false,
        false);
    binding->loadRequests->SetName("CLod Streaming Load Requests");
    tagBufferUsage(binding->loadRequests, "Cluster LOD streaming");

    binding->loadRequestKeys = CreateAliasedUnmaterializedStructuredBuffer(
        CLodStreamingRequestCapacity,
        sizeof(uint32_t),
        true,
        false,
        false,
        false);
    binding->loadRequestKeys->SetName("CLod Streaming Load Request Keys");
    tagBufferUsage(binding->loadRequestKeys, "Cluster LOD streaming");

    binding->loadCounter = CreateAliasedUnmaterializedStructuredBuffer(1, sizeof(uint32_t), true, false, false, false);
    binding->loadCounter->SetName("CLod Streaming Load Counter");
    tagBufferUsage(binding->loadCounter, "Cluster LOD streaming");

    binding->runtimeState = CreateAliasedUnmaterializedStructuredBuffer(1, sizeof(CLodStreamingRuntimeState), true, false, false, false);
    binding->runtimeState->SetName("CLod Streaming Runtime State");
    tagBufferUsage(binding->runtimeState, "Cluster LOD streaming");

    binding->frameConstants = org::clod::AcquireCLodFrameConstantsBuffer();

    // A bit per group, cleared each frame: the groups that this frame's cuts want. The clear is its first use, so it can share memory.
    binding->usedGroupsBits = CreateAliasedUnmaterializedStructuredBuffer(
        CLodTouchedGroupBitsWordCount, sizeof(uint32_t), true, false, false, true);
    binding->usedGroupsBits->SetName("CLod Used Groups Bits");
    tagBufferUsage(binding->usedGroupsBits, "Cluster LOD streaming");

    // Keeps its contents between frames. What a new one holds does not matter (CLOD_USE_FLAG_RESTART).
    binding->useState = org::Buffer::CreateUnmaterializedStructuredBuffer(
        rhi::ContentLifetime::Persistent, CLOD_USE_STATE_WORDS, sizeof(uint32_t), true, false, false, rhi::HeapType::DeviceLocal);
    binding->useState->SetName("CLod Used Pages State");
    tagBufferUsage(binding->useState, "Cluster LOD streaming");

    binding->useReport = CreateAliasedUnmaterializedStructuredBuffer(
        CLOD_USE_REPORT_HEADER_WORDS + CLOD_USE_REPORT_CAPACITY, sizeof(uint32_t), true, false, false, false);
    binding->useReport->SetName("CLod Used Pages Report");
    tagBufferUsage(binding->useReport, "Cluster LOD streaming");

    binding->sourceGroupMismatchCounter = CreateAliasedUnmaterializedStructuredBuffer(2, sizeof(uint32_t), true, false, false, false);
    binding->sourceGroupMismatchCounter->SetName("CLod Source Group Mismatch Counter");
    tagBufferUsage(binding->sourceGroupMismatchCounter, "Cluster LOD diagnostics");

    binding->sourceGroupMismatchDetails = CreateAliasedUnmaterializedStructuredBuffer(
        CLodSourceGroupMismatchDetailCapacity,
        sizeof(CLodSourceGroupMismatchDetail),
        true,
        false,
        false,
        false);
    binding->sourceGroupMismatchDetails->SetName("CLod Source Group Mismatch Details");
    tagBufferUsage(binding->sourceGroupMismatchDetails, "Cluster LOD diagnostics");

    // The feedback sort.
    constexpr uint32_t blockSize = 4u * 128u;
    constexpr uint32_t sortBinCount = 16u;
    constexpr uint32_t numBlocks = (CLodStreamingRequestCapacity + blockSize - 1u) / blockSize;
    constexpr uint32_t numReducedBlocks = (numBlocks + blockSize - 1u) / blockSize;
    constexpr uint32_t sumTableElements = sortBinCount * numBlocks;
    constexpr uint32_t reduceTableElements = sortBinCount * numReducedBlocks;
    constexpr uint32_t radixIterationCount = 8u;

    binding->sort.keyScratch = CreateAliasedUnmaterializedStructuredBuffer(
        CLodStreamingRequestCapacity,
        sizeof(uint32_t),
        true,
        false,
        false,
        false);
    binding->sort.keyScratch->SetName("CLod Streaming Sort Key Scratch");

    binding->sort.payloadScratch = CreateAliasedUnmaterializedStructuredBuffer(
        CLodStreamingRequestCapacity,
        sizeof(CLodStreamingRequest),
        true,
        false,
        false,
        false);
    binding->sort.payloadScratch->SetName("CLod Streaming Sort Payload Scratch");

    binding->sort.sumTable = CreateAliasedUnmaterializedStructuredBuffer(
        sumTableElements,
        sizeof(uint32_t),
        true,
        false,
        false,
        false);
    binding->sort.sumTable->SetName("CLod Streaming Sort Sum Table");

    binding->sort.reduceTable = CreateAliasedUnmaterializedStructuredBuffer(
        reduceTableElements,
        sizeof(uint32_t),
        true,
        false,
        false,
        false);
    binding->sort.reduceTable->SetName("CLod Streaming Sort Reduce Table");

    struct ParallelSortConstantsCpu {
        uint32_t numKeys;
        int32_t numBlocksPerThreadGroup;
        uint32_t numThreadGroups;
        uint32_t numThreadGroupsWithAdditionalBlocks;
        uint32_t numReduceThreadgroupPerBin;
        uint32_t numScanValues;
        uint32_t shift;
        uint32_t padding;
    };
    static_assert(sizeof(ParallelSortConstantsCpu) == 32u);

    binding->sort.constants = CreateAliasedUnmaterializedStructuredBuffer(
        radixIterationCount,
        sizeof(ParallelSortConstantsCpu),
        true,
        false,
        false,
        false);
    binding->sort.constants->SetName("CLod Streaming Sort Constants");

    binding->sort.countScatterArgs = CreateAliasedUnmaterializedStructuredBuffer(
        3u,
        sizeof(uint32_t),
        true,
        false,
        false,
        false);
    binding->sort.countScatterArgs->SetName("CLod Streaming Sort Count Scatter Args");

    binding->sort.reduceScanArgs = CreateAliasedUnmaterializedStructuredBuffer(
        3u,
        sizeof(uint32_t),
        true,
        false,
        false,
        false);
    binding->sort.reduceScanArgs->SetName("CLod Streaming Sort Reduce Scan Args");

    tagBufferUsage(binding->sort.keyScratch, "Cluster LOD streaming sort");
    tagBufferUsage(binding->sort.payloadScratch, "Cluster LOD streaming sort");
    tagBufferUsage(binding->sort.sumTable, "Cluster LOD streaming sort");
    tagBufferUsage(binding->sort.reduceTable, "Cluster LOD streaming sort");
    tagBufferUsage(binding->sort.constants, "Cluster LOD streaming sort");
    tagBufferUsage(binding->sort.countScatterArgs, "Cluster LOD streaming sort");
    tagBufferUsage(binding->sort.reduceScanArgs, "Cluster LOD streaming sort");

    return binding;
}

CLodStreamingSystem::CLodStreamingSystem() {
    auto tagBufferUsage = [](const std::shared_ptr<org::Buffer>& buffer, std::string_view usage) {
        if (buffer) {
            org::memory::SetResourceUsageHint(*buffer, std::string(usage));
        }
    };

    m_streamingNonResidentBitsCpu.assign(CLodBitsetWordCount(m_streamingStorageGroupCapacity), ~0u);
    m_streamingNonResidentBitsDirtyWordFlags.assign(m_streamingNonResidentBitsCpu.size(), 0u);
    m_streamer.trace = &m_trace;
    m_idlePageMs = EnvironmentLimit("ORGCLOD_PAGE_IDLE_SECONDS", 60u, 86400u) * 1000ull;
    m_streamer.onChange = [this](const CLodPageStreamer::Change& change) {
        WriteOldTables(change);
        const uint32_t page = CLodPackEntryName(change.entry, change.part);
        if (change.now == CLodPageStreamer::Published::Usable) QueueVirtualShadowUpgradeForPromotion(page);
        else if (change.before == CLodPageStreamer::Published::Usable) DropVirtualShadowDependencies(page);
    };
    MarkStreamingNonResidentBitsDirtyAll();

    // Shadow-page dependencies are transient: unlike load requests, a
    // dropped frame may never be regenerated after its page becomes
    // cache-valid. Three slots saturated during normal scene loading and
    // caused permanently stale VSM pages, while eight kept every tested
    // feedback frame lossless. At least eight, and at least the host's frames in flight.
    m_streamingReadbackRingSize = std::max<uint32_t>(org::clod::CLodFramesInFlight(), 8u);

    m_getStreamingCpuUploadBudgetRequests = org::clod::CLodIntSettingGetter(CLodStreamingCpuUploadBudgetSettingName);
    m_streamingCpuUploadBudgetRequests = std::max(static_cast<uint32_t>(m_getStreamingCpuUploadBudgetRequests()), 1u);

    CreateResidencyStorage(m_streamingStorageGroupCapacity);

    // Frames bind the bitset of their published geometry cut; before the first cut, the initial allocation. Made once:
    // every graph registers the same resolver.
    m_nonResidentBits = org::clod::CLodPublishedState().BindNonResidentBits(m_initialResidencyStorage);

    // Self-managed readback pipeline
    {
        auto device = org::clod::CLodDevice();
        auto result = device.CreateTimeline(m_streamingReadbackFencePtr, 0, "CLodStreamingReadbackFence");
        if (result == rhi::Result::Ok && m_streamingReadbackFencePtr) {
            m_streamingReadbackFenceHandle = m_streamingReadbackFencePtr.Get();
        }
        result = device.CreateTimeline(m_streamingUploadCompletionFencePtr, 0, "CLodStreamingUploadCompletionFence");
        if (result == rhi::Result::Ok && m_streamingUploadCompletionFencePtr) {
            m_streamingUploadCompletionFenceHandle = m_streamingUploadCompletionFencePtr.Get();
        }
        m_directStorageLaunchFencePtr = std::make_shared<rhi::TimelinePtr>();
        result = device.CreateTimeline(*m_directStorageLaunchFencePtr, 0, "CLodDirectStorageLaunchFence");
        if (result == rhi::Result::Ok && *m_directStorageLaunchFencePtr) {
            m_directStorageLaunchFenceHandle = m_directStorageLaunchFencePtr->Get();
        }
    }

    std::array<uint64_t, static_cast<size_t>(CLodReadback::Count)> stagingBytes{};
    const auto size = [&](CLodReadback which, uint64_t count, size_t stride) { stagingBytes[static_cast<size_t>(which)] = count * stride; };
    size(CLodReadback::RequestCount, 1u, sizeof(uint32_t));
    size(CLodReadback::Requests, CLodStreamingRequestCapacity, sizeof(CLodStreamingRequest));
    size(CLodReadback::UseReport, CLOD_USE_REPORT_HEADER_WORDS + CLOD_USE_REPORT_CAPACITY, sizeof(uint32_t));
    size(CLodReadback::SourceMismatchCount, 2u, sizeof(uint32_t));
    size(CLodReadback::SourceMismatchDetails, CLodSourceGroupMismatchDetailCapacity, sizeof(CLodSourceGroupMismatchDetail));
#if CLOD_WITH_VIRTUAL_SHADOWS
    size(CLodReadback::ShadowDependencyCount, 1u, sizeof(uint32_t));
    size(CLodReadback::ShadowDependencies, org::vsm::VsmPredictedPageListCapacity(), sizeof(org::vsm::VsmPredictedPage));
#endif
    static constexpr std::array<const char*, stagingBytes.size()> kStagingNames{ "RequestCount", "Requests", "UsedPages", "SourceGroupMismatchCounter",
        "SourceGroupMismatchDetails", "VsmFallbackDependencyCount", "VsmFallbackDependencies" };
    for (uint32_t i = 0; i < m_streamingReadbackRingSize; ++i) {
        ReadbackStagingSlot& slot = m_readbackStagingSlots.emplace_back();
        for (size_t which = 0; which < stagingBytes.size(); ++which) {
            if (stagingBytes[which] == 0u) continue;
            slot.staging[which] = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Readback, stagingBytes[which]);
            slot.staging[which]->SetName(std::format("CLodReadback{}_{}", kStagingNames[which], i).c_str());
            tagBufferUsage(slot.staging[which], "Cluster LOD streaming readback");
        }
    }

    StartStreamingService();
}

CLodStreamingSystem::~CLodStreamingSystem() {
    {
        std::lock_guard lock(m_streamingWakeState->mutex);
        m_streamingWakeState->owner = nullptr;
    }
    Shutdown();
}

void CLodStreamingSystem::DetachGraph(const CLodStreamingGraphBinding* binding) {
    if (binding && binding != m_binding.get()) return;
    StopStreamingService();

    if (ICLodGeometryStorage* meshManager = m_geometryStorage) {
        ClearStreamingUploadFunction(meshManager);
    }
    DiscardGraphReadbacks();
    InvalidateVirtualShadowUpgradeUploadMappings();
    m_binding.reset();
}

void CLodStreamingSystem::DiscardGraphReadbacks() {
    m_decodedRequests.clear();
    m_decodedUseReports.clear();
    m_useReports.Restart();
    for (auto& slot : m_readbackStagingSlots) {
        slot.state.store(ReadbackStagingSlot::State::Free, std::memory_order_relaxed);
        slot.fenceValue = 0;
    }
    m_readbackStagingCursor = 0;
    m_streamingReadbackDiscardedFenceCounter.store(
        m_streamingReadbackFenceCounter.load(std::memory_order_acquire),
        std::memory_order_release);
}

void CLodStreamingSystem::Shutdown() {
    const bool wasAlreadyQuitting = m_streamingServiceStop.load(std::memory_order_acquire);
    if (!wasAlreadyQuitting && m_geometryStorage) {
        if (ICLodGeometryStorage* meshManager = m_geometryStorage) {
            const auto [pendingLaunches, pendingUploads] = meshManager->GetPendingCLodGpuReadCounts();
            if (pendingLaunches != 0u || pendingUploads != 0u) {
                spdlog::warn(
                    "CLod streaming shutdown with pending DirectStorage work: launches={} uploads={}",
                    pendingLaunches,
                    pendingUploads);
            }
        }
    }
    StopStreamingService();
    WriteStreamingTraceReport();

    // Destruction transfers streaming ownership back to MeshManager/PagePool.
    // A render-graph registry reset does not: the same streaming system remains
    // alive and must retain its resident pages across the graph rebuild.
    ResetStreamingStateForShutdown();
}

void CLodStreamingSystem::AttachGraph(std::shared_ptr<CLodStreamingGraphBinding> binding) {
    if (!binding) {
        DetachGraph();
        return;
    }
    StopStreamingService();
    ClearVirtualShadowUpgradeState();
    // The shadow pages outlive a graph, and a page reports the finer geometry it waits for only when it is drawn: what the old
    // graph's pages reported is lost here, so the cached pages are drawn once more.
    if (m_binding) m_virtualShadowFeedbackLossPending = true;
    ICLodGeometryStorage* meshManager = m_geometryStorage;
    if (meshManager != nullptr) {
        ClearStreamingUploadFunction(meshManager);
    }

    // The CPU domain, the pages, pending disk work and upload batches are not the graph's and
    // carry over. The old binding stays alive in the old graph's passes until that graph retires.
    m_binding = std::move(binding);
    m_parallelSortAvailable = m_binding->sort.keyScratch != nullptr;
    SetVirtualShadowUpgradeUploadBuffers(m_binding->virtualShadowUpgradeUploadBuffers);
    if (m_binding->activeBranches != 0u) SetActiveBranches(m_binding->activeBranches);
    if (meshManager != nullptr) {
        if (const auto storages = meshManager->GetCLodResidencyStorages()) storages->AttachProducer();
    }

    // Residency storages are published state rather than graph-local backings
    // and keep their contents. Re-upload the authoritative CPU mirror anyway,
    // and refill any storage whose fill batch may not survive the rebuild.
    for (auto& storage : m_residencyStorages) {
        if (!storage.published) {
            storage.fillQueued = false;
            storage.fillBatchId = 0;
        }
    }
    MarkStreamingNonResidentBitsDirtyAll();
    m_activeGroupSnapshotPending = true;
    m_publishedActiveGroupScanCount = 0u;
    m_activeGroupsSnapshotQueue.Reset();
    m_retainedActiveGroupsSnapshot.reset();
    m_streamingServicePublishedGeneration = 0;

    // Readbacks reference graph queue timelines/backings and cannot cross a
    // rebuild. Their streaming requests are advisory and will be regenerated;
    // their shadow page dependencies are not (the feedback loss above).
    DiscardGraphReadbacks();

    if (!m_uploadStream) {
        m_uploadStream = std::make_unique<CLodUploadStream>();
    }
    if (meshManager != nullptr) {
        InstallStreamingUploadFunction(meshManager);
    }
    m_streamingServiceEpoch.fetch_add(1u, std::memory_order_release);
    ++m_uploadBatchGeneration;
    StartStreamingService();
}

void CLodStreamingSystem::ResetStreamingStateForShutdown() {
    StopStreamingService();
    ClearVirtualShadowUpgradeState();
    // The graph-facing buffers go with the graphs that hold them.
    m_binding.reset();
    ICLodGeometryStorage* meshManager = m_geometryStorage;

    if (meshManager != nullptr) {
        ClearStreamingUploadFunction(meshManager);
        meshManager->InvalidateCLodDiskStreamingPipeline();
    }
    if (m_uploadStream) {
        m_uploadStream->Cleanup();
        m_uploadStream.reset();
    }
    m_uploadBatchQueue.Reset();
    m_retainedUploadBatch.reset();
    m_outstandingUploadBatches.clear();

    // Full extension shutdown happens only after Renderer::StallPipeline, so no command list can still reference the pages: they go
    // at once, without the delay that eviction has.
    spdlog::info("CLod streaming shutdown: {:.1f} MiB of streaming pages allocated since start, {} ticks",
        static_cast<double>(m_streamer.StreamedBytes()) / 1048576.0, m_streamingTick);
    if (m_streamer.IsAttached()) {
        // Without the upload function that went above, what this says to the storage only changes its own copies.
        m_streamer.Clear();
    }

    m_streamingResidentGroupsCount = 0u;
    std::fill(m_streamingNonResidentBitsCpu.begin(), m_streamingNonResidentBitsCpu.end(), ~0u);
    m_streamingTick = 0;
    m_streamingActiveGroupScanCount = 0u;
    for (auto& storage : m_residencyStorages) {
        if (!storage.published) {
            storage.fillQueued = false;
            storage.fillBatchId = 0;
        }
    }
    MarkStreamingNonResidentBitsDirtyAll();
    m_activeGroupSnapshotPending = true;
    m_publishedActiveGroupScanCount = 0u;
    m_activeGroupsSnapshotQueue.Reset();
    m_retainedActiveGroupsSnapshot.reset();
    m_streamingServicePublishedGeneration = 0;
    m_streamingDomainEventScratch.clear();
    m_streamingDomainFullResetPending = true;
    DiscardGraphReadbacks();
    m_streamingServiceEpoch.fetch_add(1u, std::memory_order_release);
    m_streamingServiceEpoch.notify_one();
}

void CLodStreamingSystem::StartStreamingService() {
    if (m_streamingTaskScope) return;
    m_streamingServiceStop.store(false, std::memory_order_release);
    m_streamingLastProcessedFence = 0;
    m_streamingObservedServiceEpoch = 0;
    m_streamingDrainScheduled.store(false, std::memory_order_release);
    m_streamingTaskScope = org::clod::CLodTaskRunner().CreateScope("CLodStreaming");
    if (!m_streamingTaskScope) {
        spdlog::error("CLod streaming cannot start before the unified task scheduler");
        m_streamingServiceStop.store(true, std::memory_order_release);
        return;
    }
    ScheduleStreamingDrain();
}

void CLodStreamingSystem::StopStreamingService() {
    m_streamingServiceStop.store(true, std::memory_order_release);
    m_streamingServiceEpoch.fetch_add(1u, std::memory_order_release);
    if (m_streamingTaskScope) m_streamingTaskScope->CancelAndWait();
    m_streamingTaskScope = {};
    m_streamingDrainScheduled.store(false, std::memory_order_release);
}

void CLodStreamingSystem::ClearStreamingUploadFunction(ICLodGeometryStorage* meshManager) {
    if (meshManager == nullptr) {
        return;
    }

    meshManager->SetCLodStreamingWakeFunction({});
    {
        std::lock_guard<std::mutex> lock(m_streamingWakeState->mutex);
        m_streamingWakeState->owner = nullptr;
    }
    meshManager->SetCLodStreamingUploadFunction({});
    if (PagePool* pool = meshManager->GetCLodPagePool()) {
        pool->SetUploadFunction({});
    }
}

void CLodStreamingSystem::InstallStreamingUploadFunction(ICLodGeometryStorage* meshManager) {
    if (meshManager == nullptr || m_uploadStream == nullptr) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(m_streamingWakeState->mutex);
        m_streamingWakeState->owner = this;
    }
    meshManager->SetCLodStreamingWakeFunction(
        [wakeState = m_streamingWakeState]() {
            std::lock_guard<std::mutex> lock(wakeState->mutex);
            if (wakeState->owner != nullptr) {
                wakeState->owner->RequestStreamingFrameWork();
            }
        });

    PagePool* pool = meshManager->GetCLodPagePool();
    if (pool == nullptr) {
        meshManager->SetCLodStreamingWakeFunction({});
        std::lock_guard<std::mutex> lock(m_streamingWakeState->mutex);
        m_streamingWakeState->owner = nullptr;
        return;
    }

    auto pagePoolUploadFn = [stream = m_uploadStream.get()](
        const void* data, size_t size,
        org::runtime::UploadTarget target, size_t offset, const uint32_t* part) {
        stream->UploadPageData(data, size, std::move(target), offset, part);
    };
    auto meshUploadFn = [stream = m_uploadStream.get()](
        const void* data, size_t size,
        org::runtime::UploadTarget target, size_t offset) {
        if (target.kind == org::runtime::UploadTarget::Kind::PinnedShared) {
            if (auto dynamicBuffer = std::dynamic_pointer_cast<org::DynamicBuffer>(target.pinned)) {
                dynamicBuffer->RetainExternalUpload(data, size, offset);
            }
        }
        stream->UploadData(data, size, std::move(target), offset);
    };
    meshManager->SetCLodStreamingUploadFunction(
        std::move(meshUploadFn));
    // Pages take the bulk staging path, without a dynamic buffer's shadow copy.
    pool->SetUploadFunction(std::move(pagePoolUploadFn));
    pool->SetUploadBatch(m_nextUploadBatchId.load(std::memory_order_relaxed) + 1u);
}

void CLodStreamingSystem::RequestStreamingFrameWork() {
    ZoneScopedN("CLodStreamingSystem::RequestStreamingFrameWork");
    m_streamingServiceEpoch.fetch_add(1u, std::memory_order_release);
    ScheduleStreamingDrain();
}

void CLodStreamingSystem::PublishStreamingFrameWorkForFrame() {
    ZoneScopedN("CLodStreamingSystem::PublishStreamingFrameWorkForFrame");
#if CLOD_WITH_VIRTUAL_SHADOWS
    const auto upgradeJobs = m_virtualShadowUpgradeQueue.ReadCounters();
    BT_PLOT("CLodStreaming.VSMUpgrade.AcceptedJobs", static_cast<int64_t>(upgradeJobs.accepted));
    BT_PLOT("CLodStreaming.VSMUpgrade.PendingJobs", static_cast<int64_t>(upgradeJobs.pending));
    BT_PLOT("CLodStreaming.VSMUpgrade.ReservedJobs", static_cast<int64_t>(upgradeJobs.reserved));
    BT_PLOT("CLodStreaming.VSMUpgrade.SubmittedJobs", static_cast<int64_t>(upgradeJobs.submitted));
    BT_PLOT("CLodStreaming.VSMUpgrade.ReturnedJobs", static_cast<int64_t>(upgradeJobs.returned));
    BT_PLOT("CLodStreaming.VSMUpgrade.DiscardedJobs", static_cast<int64_t>(upgradeJobs.discarded));
#endif
    CLodActiveGroupsSnapshot newest;
    bool received = false;
    m_activeGroupsSnapshotQueue.Drain([&](CLodActiveGroupsSnapshot&& snapshot) {
        newest = std::move(snapshot);
        received = true;
    });
    if (received) {
        m_publishedActiveGroupScanCount = newest.activeGroupScanCount;
        m_streamingServicePublishedGeneration = newest.generation;
    }
}

void CLodStreamingSystem::PublishActiveGroupSnapshot() {
    if (m_retainedActiveGroupsSnapshot) {
        if (!m_activeGroupsSnapshotQueue.TryPush(std::move(*m_retainedActiveGroupsSnapshot))) {
            if (m_activeGroupSnapshotPending) {
                const uint32_t capacity =
                    m_streamingGpuStorageGroupCapacity.load(std::memory_order_acquire);
                m_retainedActiveGroupsSnapshot->activeGroupScanCount =
                    std::min(m_streamingActiveGroupScanCount, capacity);
                m_retainedActiveGroupsSnapshot->generation = ++m_streamingServicePublishedGeneration;
                m_activeGroupSnapshotPending = false;
            }
            return;
        }
        m_retainedActiveGroupsSnapshot.reset();
    }
    if (!m_activeGroupSnapshotPending) return;

    CLodActiveGroupsSnapshot snapshot;
    snapshot.activeGroupScanCount = std::min(
        m_streamingActiveGroupScanCount,
        m_streamingGpuStorageGroupCapacity.load(std::memory_order_acquire));
    snapshot.generation = ++m_streamingServicePublishedGeneration;
    m_activeGroupSnapshotPending = false;
    if (!m_activeGroupsSnapshotQueue.TryPush(std::move(snapshot))) {
        // Latest-value traffic is deliberately coalesced. This retained value
        // is replaced below on the next dirty publication if the queue remains full.
        m_retainedActiveGroupsSnapshot = std::move(snapshot);
    }
    TracyPlot("CLodStreaming.ActiveSnapshotDepth", static_cast<int64_t>(m_activeGroupsSnapshotQueue.Depth()));
}

// ---- The service

void CLodStreamingSystem::RunStreamingServiceWork() {
    ZoneScopedN("CLodStreamingSystem::RunStreamingServiceWork");
    const auto serviceBegin = std::chrono::steady_clock::now();
    const auto measure = [](uint64_t& elapsed, auto&& operation) {
        const auto begin = std::chrono::steady_clock::now();
        operation();
        elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - begin).count());
    };
    if (HostHoldsCLodStreamingService()) {
        return;
    }

    if (!PublishRetainedUploadBatch()) {
        return; // lossless backpressure: do not accept more completions yet
    }
    ObserveUploadBatchTickets();
    if (m_retainedUploadBatch || m_uploadStream == nullptr || m_geometryStorage == nullptr || m_geometryStorage->GetCLodPagePool() == nullptr) {
        return;
    }
    // Geometry cuts wait for a published bitset covering their group tables;
    // grow to whatever capacity they have asked for.
    if (const auto storages = m_geometryStorage->GetCLodResidencyStorages()) {
        EnsureStreamingStorageCapacity(storages->RequestedCapacity());
    }

    uint64_t beginUs = 0, domainUs = 0, readbackUs = 0, pagesUs = 0;
    uint64_t shadowUs = 0, residencyUploadUs = 0, finalizeUs = 0;
    measure(beginUs, [this] { BeginServiceTick(); });
    measure(domainUs, [this] { ProcessStreamingDomainEvents(); });
    measure(readbackUs, [this] { ProcessReadbacks(); });
    m_geometryStorage->ServiceCLodParts();
    measure(pagesUs, [this] { MovePages(); });
    measure(shadowUs, [this] { PublishVirtualShadowUpgradeUpload(); });
    measure(residencyUploadUs, [this] { QueuePendingNonResidentBitsUpload(); });
    measure(finalizeUs, [this] {
        SealStreamingUploadBatch();
        PublishActiveGroupSnapshot();
        PublishServiceStats();
    });

    const auto totalUs = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - serviceBegin).count());
    if (org::clod::CLodTelemetryEnabled()) {
        org::clod::CLodRecord("CLod.Streaming.Tick", totalUs * 1000u);
        org::clod::CLodRecord("CLod.Streaming.Tick.Use", readbackUs * 1000u);
        org::clod::CLodRecord("CLod.Streaming.Tick.Pages", pagesUs * 1000u);
    }
    ValidateGoneSlabs();
    ValidateResidency();
    LogPagePoolUse();

    const uint64_t nowMs = ClodDiagNowMs();
    if (totalUs > 4000u && nowMs - m_streamingLastLongSliceDiagnosticMs >= 5000u) {
        m_streamingLastLongSliceDiagnosticMs = nowMs;
        spdlog::warn(
            "CLod scheduler slice {}us: begin={} domain={} readback={} pages={} shadow={} residency_upload={} finalize={} queued={}",
            totalUs, beginUs, domainUs, readbackUs, pagesUs, shadowUs, residencyUploadUs, finalizeUs, m_streamer.GetFigures().queued);
    }
}

void CLodStreamingSystem::BeginServiceTick() {
    ZoneScopedN("CLodStreamingSystem::BeginServiceTick");
    if (!m_streamer.IsAttached()) {
        m_streamer.Attach(m_geometryStorage);
        InstallStreamingUploadFunction(m_geometryStorage);
    }
    m_streamingCpuUploadBudgetRequests = std::max(static_cast<uint32_t>(m_getStreamingCpuUploadBudgetRequests()), 1u);
    m_streamer.sumPriorities = m_priorityMode == CLodPriorityMode::Sum;
    m_trace.BeginTick(++m_streamingTick);
    const CLodPageStreamer::Figures loads = m_streamer.GetFigures();
    const uint32_t underWay = loads.queued + loads.reading + loads.ready + loads.uploading;
    const auto* const shares = HostMemoryShares();
    m_streamer.BeginTick({
        .number = m_streamingTick,
        .uploadBatch = m_nextUploadBatchId.load(std::memory_order_relaxed) + 1u,
        .arrivedBatch = ArrivedUploadBatch(),
        // As long as a readback can take, and two more.
        .quietTicks = m_streamingReadbackRingSize + 2u,
        .mostEvictions = std::max({ 32u, std::clamp(m_streamingCpuUploadBudgetRequests / 8u, 16u, 512u), std::clamp(underWay / 16u, 16u, 512u) }),
        .idleMs = shares ? std::min(m_idlePageMs, shares->IdleMs()) : m_idlePageMs,
        // A loading burst's worth when others wait for the memory.
        .idleBytesPerSecond = shares && shares->Short() ? 1ull << 30u : 128ull << 20u,
        .seconds = m_seconds(),
    });
}

void CLodStreamingSystem::RebuildStreamingDomainFromSnapshot(ICLodGeometryStorage* meshManager) {
    ZoneScopedN("CLodStreamingSystem::RebuildStreamingDomainFromSnapshot");
    org::clod::CLodStreamingDomainSnapshot snapshot{};
    meshManager->GetCLodStreamingDomainSnapshot(snapshot);
    EnsureStreamingStorageCapacity(snapshot.maxGroupIndex);
    m_streamingActiveGroupScanCount = snapshot.maxGroupIndex;
    m_streamer.SetParts(snapshot.streamedParts, snapshot.parts);
    m_activeGroupSnapshotPending = true;
    MarkStreamingNonResidentBitsDirtyAll();
    TracyPlot("CLodStreaming.Domain.FallbackFullReset", static_cast<int64_t>(1));
}

void CLodStreamingSystem::ProcessStreamingDomainEvents() {
    ZoneScopedN("CLodStreamingSystem::ProcessStreamingDomainEvents");
    ICLodGeometryStorage* const meshManager = m_geometryStorage;
    // A view mode change (a graph rebuild) can change which branches of forked DAGs are drawn, and with them what is kept and what
    // pages wait for.
    const uint32_t branches = m_requestedActiveBranches.load(std::memory_order_acquire);
    if (m_streamingDomainFullResetPending || branches != m_streamer.Branches()) {
        meshManager->SetCLodActiveBranches(branches);
        m_streamer.SetBranches(branches);
        spdlog::info("CLod streaming: active branches {} (triangle={} voxel={})", branches, (branches & 1u) != 0u, (branches & 2u) != 0u);
    }
    if (std::exchange(m_streamingDomainFullResetPending, false)) RebuildStreamingDomainFromSnapshot(meshManager);

    uint64_t eventGeneration = 0;
    meshManager->DrainCLodStreamingDomainEvents(m_streamingDomainEventScratch, eventGeneration);
    for (const auto& event : m_streamingDomainEventScratch) {
        using Kind = org::clod::CLodStreamingDomainEventKind;
        if (event.kind == Kind::FullReset) {
            spdlog::warn("CLod streaming: processing full domain reset fallback event");
            ClearVirtualShadowUpgradeState();
            RebuildStreamingDomainFromSnapshot(meshManager);
            continue;
        }
        const uint32_t rangeEnd = event.groupsBase + event.groupCount;
        EnsureStreamingStorageCapacity(rangeEnd);
        if (rangeEnd > m_streamingActiveGroupScanCount) {
            m_streamingActiveGroupScanCount = rangeEnd;
            m_activeGroupSnapshotPending = true;
        }
        switch (event.kind) {
        case Kind::ActiveRangeAdded:
            m_streamer.AddPart(event.streamed);
            break;
        case Kind::ActiveRangeRemoved:
            m_streamer.RemovePart(event.streamed.part);
            break;
        case Kind::PartNamed:
            m_streamer.NamePart(event.standInPart);
            break;
        case Kind::PartLoaded:
            m_streamer.PartLoaded(event.standInPart, event.loadedPart, event.priority);
            // Shadow pages drawn without the part are drawn again, and then wait for its pages.
            QueueVirtualShadowUpgradeForPromotion(CLodPackEntryName(0u, event.standInPart));
            break;
        case Kind::PartFailed:
            m_streamer.PartFailed(event.standInPart);
            break;
        default:
            break;
        }
    }
    m_streamingDomainEventScratch.clear();
    m_streamer.RequestEarlyPages();
}

void CLodStreamingSystem::ProcessReadbacks() {
    ZoneScopedN("CLodStreamingSystem::ProcessReadbacks");
    uint32_t useChanges = 0u;
    for (const std::vector<uint32_t>& report : m_decodedUseReports) useChanges += m_useReports.Read(report, m_streamer);
    m_decodedUseReports.clear();

    for (const CLodDecodedRequest& request : m_decodedRequests) {
        // The GPU asks for an unloadable page as long as it is in view: such a request is answered, not outstanding.
        if (m_streamer.IsUnloadable(request.page)) continue;
        ++m_decodedRequestsThisTick;
        m_begunLoadsThisTick += m_streamer.Request(request.page, request.priority, request.decodedNs);
    }
    m_decodedRequests.clear();
    TracyPlot("CLodStreaming.Service.UseChanges", static_cast<int64_t>(useChanges));
    TracyPlot("CLodStreaming.Service.UseReportGaps", static_cast<int64_t>(m_useReports.Gaps()));
}

void CLodStreamingSystem::LaunchArmedDirectStorageReads() {
    const uint64_t armed = m_directStorageArmedLaunchFenceValue.load(std::memory_order_acquire);
    if (armed == 0u) return;
    ZoneScopedN("CLodStreamingSystem::LaunchArmedDirectStorageReads");
    // Not waited for: each frame asks for another pass. The reads that are armed stay as they are, the rest goes on.
    if (m_directStorageLaunchFenceHandle.GetCompletedValue() < armed) return;
    m_geometryStorage->LaunchPendingCLodGpuReads(org::modules::FileReadFencePoint{ m_directStorageLaunchFenceHandle, armed });
    m_directStorageArmedLaunchFenceValue.store(0u, std::memory_order_release);
}

// How many reads may start: no more than a pass takes, than the disk's queue has room for, and than what is read and not placed leaves.
uint32_t CLodStreamingSystem::ReadBudget(uint32_t requestBudget) const {
    // Each pass has fixed costs, so a small cap bounds throughput: 32 held a radius-100 load at a third of what 500 does.
    static const uint32_t passLimit = EnvironmentLimit("ORGCLOD_STREAMING_PASS_REQUESTS", 4096u, 4096u);
    static const uint32_t stagedLimit = EnvironmentLimit("ORGCLOD_STAGED_PAYLOAD_GROUP_LIMIT", 1536u, 65536u);
    const org::clod::CLodStreamingDebugStats io = m_geometryStorage->GetCLodStreamingDebugStats();
    const auto left = [](uint32_t limit, uint32_t taken) { return limit > taken ? limit - taken : 0u; };
    const uint32_t staged = io.queuedOrInFlightReads + m_streamer.GetFigures().ready;
    return std::min({ requestBudget, passLimit, left(std::max(io.ioAdmissionTarget, 1u), io.queuedOrInFlightReads), left(stagedLimit, staged) });
}

void CLodStreamingSystem::MovePages() {
    ZoneScopedN("CLodStreamingSystem::MovePages");
    LaunchArmedDirectStorageReads();
    m_streamer.MoveSlabs();
    m_geometryStorage->ProcessCLodDiskStreamingIO();
    m_uploadStream->BeginBulkUpload();
    m_streamer.TakeReads();
    m_uploadStream->EndBulkUpload();
    m_streamer.StartReads(ReadBudget(m_streamingCpuUploadBudgetRequests));
    m_streamer.LetIdleGo();
    if (auto* const shares = HostMemoryShares()) {
        if (!m_memoryClient) m_memoryClient = shares->Register({ .name = "geometry pages" });
        const PagePool::MemoryUse& use = m_geometryStorage->GetCLodPagePool()->GetMemoryUse();
        m_memoryClient->Report({ .held = use.held, .leaving = use.leaving, .idle = use.cold, .busy = m_streamer.HasIdleToLetGo() });
    }
    m_geometryStorage->ProcessCLodDiskStreamingIO();
    m_streamer.Publish();
}

void CLodStreamingSystem::PublishServiceStats() {
    ZoneScopedN("CLodStreamingSystem::PublishServiceStats");
    const org::clod::CLodStreamingDebugStats io = m_geometryStorage->GetCLodStreamingDebugStats();
    const CLodPageStreamer::Figures pages = m_streamer.GetFigures();
    if (io.pendingDirectStorageLaunches != 0u) m_directStorageLaunchRequested.store(true, std::memory_order_release);
    const PagePool& pool = *m_geometryStorage->GetCLodPagePool();
    CLodStreamingOperationStats stats{};
    m_trace.TakeFigures(stats);
    stats.decodedRequests = std::exchange(m_decodedRequestsThisTick, 0u);
    stats.queuedLoadRequests = std::exchange(m_begunLoadsThisTick, 0u);
    stats.loadRequested = stats.loadUnique = stats.queuedLoadRequests;
    stats.loadFailed = stats.completionFailed;
    stats.pendingCpuRequests = stats.pendingCpuHeapRequests = pages.queued;
    stats.inProgressRequests = pages.queued + pages.reading + pages.ready + pages.uploading;
    stats.diskIoRequests = pages.reading;
    stats.readyCompletions = stats.waitingForPagesRequests = pages.ready;
    stats.pendingCommitGroups = pages.uploading;
    stats.residentGroups = m_streamingResidentGroupsCount;
    stats.residentAllocations = pages.usablePages;
    stats.residentAllocationBytes = pool.GetGeneralPageBytes() + pool.GetPinnedPageBytes();
    stats.queuedRequests = io.queuedRequests;
    stats.queuedOrInFlightGroups = io.queuedOrInFlightReads;
    stats.dispatchedOrInFlightGroups = io.dispatchedOrInFlightReads;
    stats.completedResults = io.completedResults;
    stats.pendingDirectStorageLaunches = io.pendingDirectStorageLaunches;
    stats.pendingDirectStorageUploads = io.pendingDirectStorageUploads;
    stats.completedResultBytes = io.completedResultBytes;
    stats.streamedBytesThisFrame = m_streamer.StreamedBytes() - std::exchange(m_prevTotalStreamedBytes, m_streamer.StreamedBytes());
    PublishCLodStreamingOperationStats(stats);
    TracyPlot("CLodStreaming.Service.PendingCpuRequests", static_cast<int64_t>(pages.queued));
    TracyPlot("CLodStreaming.Service.UsedPages", static_cast<int64_t>(pages.usedPages));
}

void CLodStreamingSystem::WriteStreamingTraceReport() {
    if (!m_trace.WantsTimes()) return;
    const CLodPageStreamer::Figures pages = m_streamer.GetFigures();
    m_trace.WriteReport(nlohmann::json{ { "queued", pages.queued }, { "reading", pages.reading }, { "ready", pages.ready }, { "ready_bytes", pages.readyBytes },
        { "uploading", pages.uploading }, { "usable_pages", pages.usablePages }, { "ticks", m_streamingTick } }.dump());
}

// ---- What traversal reads until stage 7

void CLodStreamingSystem::WriteOldTables(const CLodPageStreamer::Change& change) {
    const uint32_t count = change.pages.pages[change.entry].setCount;
    if (change.now == CLodPageStreamer::Published::Usable) {
        m_geometryStorage->WriteCLodPageMap(change.part, change.entry, change.addresses);
    } else {
        const std::vector<uint32_t> nowhere(change.now == CLodPageStreamer::Published::Unloadable ? 0u : count, 0u);
        m_geometryStorage->WriteCLodPageMap(change.part, change.entry, nowhere);
    }
    for (const uint32_t group : change.pages.Groups(change.entry)) SetGroupResidentBit(change.groupsBase + group, change.now == CLodPageStreamer::Published::Usable);
}

bool CLodStreamingSystem::IsGroupResident(uint32_t groupIndex) const {
    const uint32_t word = BitWordAddress(groupIndex);
    return word < m_streamingNonResidentBitsCpu.size() && (m_streamingNonResidentBitsCpu[word] & BitMask(groupIndex)) == 0u;
}

void CLodStreamingSystem::SetGroupResidentBit(uint32_t groupIndex, bool resident) {
    const uint32_t word = BitWordAddress(groupIndex);
    if (word >= m_streamingNonResidentBitsCpu.size() || IsGroupResident(groupIndex) == resident) return;
    m_streamingNonResidentBitsCpu[word] ^= BitMask(groupIndex);
    if (resident) ++m_streamingResidentGroupsCount;
    else --m_streamingResidentGroupsCount;
    MarkStreamingNonResidentBitsDirtyWord(word);
}

// ---- Checks on request

void CLodStreamingSystem::LogPagePoolUse() {
    static const bool enabled = EnvironmentAsks("ORGCLOD_PAGE_POOL_USE", '1');
    constexpr uint64_t kPoolUseLogTicks = 600u;
    if (!enabled || m_streamingTick % kPoolUseLogTicks != 0u) return;
    const PagePool& pool = *m_geometryStorage->GetCLodPagePool();
    std::string text;
    for (uint32_t index = 0u; index < PagePool::GetPageSizeClassCount(); ++index) {
        const auto use = pool.GetClassUse(PagePool::Role::Streaming, index);
        const auto pinned = pool.GetClassUse(PagePool::Role::Pinned, index);
        text += std::format("{}{} KiB: {} slabs, {} of {} pages taken, {} of those cold, pinned {} slabs, {} of {} pages", index == 0u ? "" : "; ",
            pool.GetClassPageSize(index) / 1024u, use.slabs, use.used, use.pages, use.cold, pinned.slabs, pinned.used, pinned.pages);
    }
    if (text == m_lastPoolUse) return;
    spdlog::info("CLod page pool use at tick {}: {}", m_streamingTick, text);
    m_lastPoolUse = std::move(text);
}

void CLodStreamingSystem::ValidateGoneSlabs() {
    static const bool enabled = EnvironmentAsks("ORGCLOD_PAGE_SLAB_VALIDATE", '2');
    if (!enabled || m_streamer.GoneSlabs().empty()) return;
    const uint32_t wrong = m_streamer.CountPagesIn(m_streamer.GoneSlabs());
    if (wrong != 0u) spdlog::error("CLod page pool: {} pages are in {} slabs that went (tick {})", wrong, m_streamer.GoneSlabs().size(), m_streamingTick);
    else spdlog::info("CLod page pool: {} slabs went at tick {}, no page is in them", m_streamer.GoneSlabs().size(), m_streamingTick);
}

void CLodStreamingSystem::ValidateResidency() {
    static const bool enabled = EnvironmentAsks("ORGCLOD_STREAMING_VALIDATE", '1');
    if (!enabled) return;
    ZoneScopedN("CLodStreamingSystem::ValidateResidency");
    const auto report = [&](const std::string& what) {
        if (m_residencyViolationCount++ < 32u) spdlog::error("CLod streaming invariant: {} (tick {})", what, m_streamingTick);
    };
    if (const std::string error = m_streamer.FindError(); !error.empty()) report(error);
    uint32_t resident = 0u;
    std::vector<uint32_t> parents;
    m_streamer.ForEachPart([&](uint32_t part, const CLodStreamedPart& info) {
        for (uint32_t entry = 0u; entry < info.pages->EntryCount(); ++entry) {
            const bool usable = m_streamer.IsPublished(CLodPackEntryName(entry, part));
            for (const uint32_t local : info.pages->Groups(entry)) {
                const uint32_t group = info.groupsBase + local;
                if (IsGroupResident(group) != usable) {
                    report(std::format("group {}'s bit says {}, its page otherwise: {}", group, usable ? "absent" : "resident", m_streamer.Describe(CLodPackEntryName(entry, part))));
                }
                if (!usable) continue;
                ++resident;
                parents.clear();
                m_geometryStorage->GetCLodParentGroups(group, parents);
                for (const uint32_t parent : parents) {
                    if (!IsGroupResident(parent)) report(std::format("group {} is resident without group {}, one of its {} coarser groups", group, parent, parents.size()));
                }
            }
        }
    });
    if (resident != m_streamingResidentGroupsCount) report(std::format("{} groups have their bit, {} are in", m_streamingResidentGroupsCount, resident));
    if (m_streamingTick % 1200u == 0u) {
        spdlog::info("CLod streaming: residency validated at tick {}, {} violations so far", m_streamingTick, m_residencyViolationCount);
    }
}

void CLodStreamingSystem::RegisterGraphResources(org::RenderGraph& rg, const CLodStreamingGraphBinding& binding) {
    // The residency storages learn of their producer when the binding is attached (AttachGraph).
    rg.RegisterResolver(org::clod::res::StreamingNonResidentBits, m_nonResidentBits->Resolver());
    rg.RegisterResource(org::clod::res::StreamingLoadRequestKeys, binding.loadRequestKeys);
    rg.RegisterResource(org::clod::res::StreamingLoadRequests, binding.loadRequests);
    rg.RegisterResource(org::clod::res::StreamingLoadCounter, binding.loadCounter);
    rg.RegisterResource(org::clod::res::StreamingRuntimeState, binding.runtimeState);
    rg.RegisterResource(org::clod::res::StreamingTouchedGroupsBits, binding.usedGroupsBits);
}

void CLodStreamingSystem::GatherStructuralPasses(
    org::RenderGraph& rg, CLodStreamingGraphBinding& binding, std::vector<org::ExternalPassDesc>& outPasses) {
    RegisterGraphResources(rg, binding);

	const PagePool* framePool = m_geometryStorage != nullptr ? m_geometryStorage->GetCLodPagePool() : nullptr;
	const uint32_t pagePoolDescriptorBase = framePool != nullptr ? framePool->GetDescriptorBase() : 0u;
	auto streamingBeginPass = std::make_shared<CLodStreamingBeginFramePass>(
		[]() -> org::UploadInstance* { return nullptr; },
		binding.loadCounter,
        binding.loadRequestKeys,
		binding.usedGroupsBits,
        binding.sourceGroupMismatchCounter,
		binding.runtimeState,
		binding.frameConstants,
		pagePoolDescriptorBase,
		[](std::vector<uint32_t>& outBits, uint32_t& outFirstWord, org::UploadInstance*) {
            // Non-resident data is sealed by the single streaming writer into
            // the same ticketed batch as page payload and page-map changes.
            outBits.clear();
            outFirstWord = 0u;
            return false;
        },
		[this](const org::clod::CLodFrame& frame) {
            // Groups past the capacity of the bitset this frame binds read as
            // nonresident; its published geometry never references them.
            return std::min(m_publishedActiveGroupScanCount, BoundResidencyCapacity(frame));
		},
        [this]() {
            PublishStreamingFrameWorkForFrame();
        },
        [this]() {
            RequestStreamingFrameWork();
        },
        [this]() { return m_useReports.RestartNumber(); });

    auto streamingBeginPassDesc = org::ExternalPassDesc::Compute(
        "CLod::StreamingBeginFramePass",
        streamingBeginPass);
    // Keep the CLod front-end behind the visibility/depth clear so the graph
    // cannot legally sink ClearVisibilityBufferPass after CLod rasterization.
    auto streamingBeginInsertPoint =
        org::ExternalInsertPoint::After(std::string(org::clod::kAnchorVisibilityClear));
    streamingBeginInsertPoint.keepExtensionOrder = false;
    streamingBeginPassDesc.At(std::move(streamingBeginInsertPoint));
    outPasses.push_back(std::move(streamingBeginPassDesc));
}

CLodStreamingTailWork CLodStreamingSystem::GatherStructuralTailPasses(
    org::RenderGraph& rg, CLodStreamingGraphBinding& binding, std::vector<org::ExternalPassDesc>& outPasses) {
    CLodStreamingTailWork work;
    // The async uploads are submitted through the tail's graph's external client after each frame (SubmitExternalWork).
    auto asyncUpload = std::make_shared<CLodStructuralAsyncUploadPass>(
                [this](CLodAsyncUploadSnapshot& outSnapshot) -> bool {
                    ZoneScopedN("CLodAsyncUpload::AcquireSnapshot");
                    if (!m_uploadStream || !m_streamingUploadCompletionFenceHandle.IsValid()) {
                        return false;
                    }
                    std::shared_ptr<CLodUploadBatch> batch;
                    m_uploadBatchQueue.Drain([&](std::shared_ptr<CLodUploadBatch>&& candidate) {
                        if (!candidate || !candidate->ticket) return;
                        auto expected = CLodUploadTicketState::Published;
                        if (!candidate->ticket->state.compare_exchange_strong(
                                expected, CLodUploadTicketState::Claimed,
                                std::memory_order_acq_rel, std::memory_order_acquire)) {
                            return;
                        }
                        outSnapshot.batches.push_back(std::move(candidate));
                    });
                    if (outSnapshot.batches.empty()) return false;

                    outSnapshot.completionTimeline = m_streamingUploadCompletionFenceHandle;
                    std::unordered_set<uint64_t> seen;
                    for (const auto& claimed : outSnapshot.batches) {
                        for (const auto& destination : claimed->destinations) {
                            if (destination && seen.insert(destination->GetGlobalResourceID()).second) {
                                outSnapshot.destinations.push_back(destination);
                            }
                        }
                    }
                    TracyPlot("CLodAsyncUpload.BatchQueueDepth", static_cast<int64_t>(m_uploadBatchQueue.Depth()));
                    return true;
                },
                [this](CLodAsyncUploadSnapshot& snapshot) -> org::PassReturn {
                    org::PassReturn result{};
                    if (snapshot.batches.empty() || !snapshot.completionTimeline.IsValid()) return result;
                    const uint64_t completionValue =
                        m_streamingUploadCompletionFenceCounter.fetch_add(1, std::memory_order_relaxed) + 1u;
                    snapshot.completionValue = completionValue;
                    for (const auto& batch : snapshot.batches) {
                        if (!batch || !batch->ticket) continue;
                        batch->ticket->completionValue.store(completionValue, std::memory_order_relaxed);
                        batch->ticket->state.store(CLodUploadTicketState::Submitted, std::memory_order_release);
                    }
                    result.externalSignalsAfterCompletion.push_back({snapshot.completionTimeline, completionValue});
                    RequestStreamingFrameWork();
                    return result;
                });
    // The upload queue is the tail's graph's (CLodStreamingTailExtension::Initialize), given at submission.
    work.submitAsyncUploads = [asyncUpload](org::ExternalClient& client, org::QueueSlotIndex uploadQueueSlot) {
        asyncUpload->SubmitTo(client, org::ToUnderlying(uploadQueueSlot));
    };

    const bool hasStreamingFeedbackSort = binding.sort.keyScratch != nullptr;
    if (hasStreamingFeedbackSort) {
        auto feedbackSortPass = std::make_shared<CLodStreamingFeedbackSortPass>(
            binding.loadRequestKeys,
            binding.loadRequests,
            binding.loadCounter,
            binding.sort.keyScratch,
            binding.sort.payloadScratch,
            binding.sort.sumTable,
            binding.sort.reduceTable,
            binding.sort.constants,
            binding.sort.countScatterArgs,
            binding.sort.reduceScanArgs);

        // At the end of the graph that writes the feedback (CLodStreamingTailExtension): after every pass that writes a request.
        outPasses.push_back(
            org::ExternalPassDesc::Compute(
                "CLod::StreamingFeedbackSort",
                feedbackSortPass)
                .At(org::ExternalInsertPoint::End())
                .PreferQueue(org::QueueKind::Graphics));
    }

    // After every pass that marks a group as used, too.
    const PagePool* const framePool = m_geometryStorage != nullptr ? m_geometryStorage->GetCLodPagePool() : nullptr;
    outPasses.push_back(
        org::ExternalPassDesc::Compute(
            "CLod::StreamingUsedPages",
            std::make_shared<CLodStreamingUsedPagesPass>(binding.useState, binding.useReport, binding.usedGroupsBits,
                framePool != nullptr ? framePool->GetSlabResourceGroup() : nullptr))
            .At(org::ExternalInsertPoint::End())
            .PreferQueue(org::QueueKind::Graphics));

    // The readback copies this graph's feedback: the binding's buffers, captured. The shadow variant recorded its fallback dependency list in its PrepareForBuild,
    // which runs before any gather.
    CLodReadbackBuffers readbackSources{};
    const auto source = [&](CLodReadback which) -> std::shared_ptr<org::Buffer>& { return readbackSources[static_cast<size_t>(which)]; };
    source(CLodReadback::RequestCount) = binding.loadCounter;
    source(CLodReadback::Requests) = binding.loadRequests;
    source(CLodReadback::UseReport) = binding.useReport;
    source(CLodReadback::SourceMismatchCount) = binding.sourceGroupMismatchCounter;
    source(CLodReadback::SourceMismatchDetails) = binding.sourceGroupMismatchDetails;
    source(CLodReadback::ShadowDependencyCount) = binding.virtualShadowFallbackDependencyCount;
    source(CLodReadback::ShadowDependencies) = binding.virtualShadowFallbackDependencies;
    auto readbackPass = std::make_shared<CLodStructuralStreamingReadbackCopyPass>(
        [this, readbackSources](CLodStreamingReadbackSnapshot& snapshot) -> bool {
            if (HostHoldsCLodStreamingReadbacks()) {
                return false;
            }
            if (!m_streamingReadbackFenceHandle.IsValid() || m_readbackStagingSlots.empty()) {
                return false;
            }

            uint32_t selectedSlot = UINT32_MAX;
            for (uint32_t i = 0; i < static_cast<uint32_t>(m_readbackStagingSlots.size()); ++i) {
                const uint32_t idx =
                    (m_readbackStagingCursor + i) % static_cast<uint32_t>(m_readbackStagingSlots.size());
                auto expected = ReadbackStagingSlot::State::Free;
                if (m_readbackStagingSlots[idx].state.compare_exchange_strong(
                        expected, ReadbackStagingSlot::State::Recording,
                        std::memory_order_acq_rel, std::memory_order_acquire)) {
                    selectedSlot = idx;
                    break;
                }
            }

            if (selectedSlot == UINT32_MAX) {
                TracyPlot("CLodStreaming.ReadbackSlotFullEvents", static_cast<int64_t>(++m_readbackSlotFullEvents));
                m_virtualShadowFeedbackLossPending = true;
                return false;
            }
            if (m_virtualShadowFeedbackLossPending) {
                m_virtualShadowFeedbackLossPending = false;
                ++m_virtualShadowFeedbackRecoveryRequests;
#if CLOD_WITH_VIRTUAL_SHADOWS
                g_clodVirtualShadowFeedbackRecoveryRequested.store(
                    true,
                    std::memory_order_release);
#endif
                spdlog::info(
                    "CLOD VSM streaming feedback was lost (a new graph, or no free readback slot); the cached pages are drawn again.");
            }

            m_readbackStagingCursor =
                (selectedSlot + 1u) % static_cast<uint32_t>(m_readbackStagingSlots.size());
            auto& selected = m_readbackStagingSlots[selectedSlot];
            selected.fenceValue = 0;

            auto& slot = m_readbackStagingSlots[selectedSlot];
            snapshot.sources = readbackSources;
            snapshot.staging = slot.staging;
            snapshot.selectedSlot = selectedSlot;
            return true;
        },
        [this](uint32_t selectedSlot) -> org::PassReturn {
            if (!m_streamingReadbackFenceHandle.IsValid()) {
                return {};
            }

            if (selectedSlot >= m_readbackStagingSlots.size()) return {};

            auto& armedSlot = m_readbackStagingSlots[selectedSlot];
            if (armedSlot.state.load(std::memory_order_acquire) != ReadbackStagingSlot::State::Recording) {
                return {};
            }

            const uint64_t fenceValue = m_streamingReadbackFenceCounter.fetch_add(1, std::memory_order_relaxed) + 1;
            armedSlot.fenceValue = fenceValue;
            armedSlot.failed.reset();
            armedSlot.outcomeKnown.store(false, std::memory_order_relaxed);
            armedSlot.state.store(ReadbackStagingSlot::State::Submitted, std::memory_order_release);
            RequestStreamingFrameWork();
            return { m_streamingReadbackFenceHandle, fenceValue };
        },
        [wakeState = m_streamingWakeState](uint32_t selectedSlot) {
            std::lock_guard lock(wakeState->mutex);
            auto* owner = wakeState->owner;
            if (!owner || selectedSlot >= owner->m_readbackStagingSlots.size()) return;
            auto expected = ReadbackStagingSlot::State::Recording;
            if (owner->m_readbackStagingSlots[selectedSlot].state.compare_exchange_strong(
                expected, ReadbackStagingSlot::State::Free,
                std::memory_order_acq_rel, std::memory_order_acquire)) return;
            expected = ReadbackStagingSlot::State::Submitted;
            owner->m_readbackStagingSlots[selectedSlot].state.compare_exchange_strong(
                expected, ReadbackStagingSlot::State::Free,
                std::memory_order_acq_rel, std::memory_order_acquire);
        },
        [wakeState = m_streamingWakeState](uint32_t selectedSlot, std::shared_ptr<const std::atomic<bool>> failed) {
            std::lock_guard lock(wakeState->mutex);
            auto* owner = wakeState->owner;
            if (!owner || selectedSlot >= owner->m_readbackStagingSlots.size()) return;
            owner->m_readbackStagingSlots[selectedSlot].failed = std::move(failed);
            owner->m_readbackStagingSlots[selectedSlot].outcomeKnown.store(true, std::memory_order_release);
        });

    // The streaming feedback readback is submitted through the graph's external client after each frame, so it copies
    // what the frame wrote (SubmitExternalWork).
    work.submitStreamingReadback = [readbackPass, slot = org::ToUnderlying(rg.GetQueueRegistry().FindGraphicsSlot())](
        org::ExternalClient& client) { readbackPass->SubmitTo(client, slot); };

    CLodDirectStorageLaunchInputs launchInputs{};
    if (m_geometryStorage) {
        if (ICLodGeometryStorage* meshManager = m_geometryStorage) {
            if (PagePool* pool = meshManager->GetCLodPagePool()) {
                launchInputs.targetSlabResolver = std::make_unique<org::modules::ResourceGroupResolver>(pool->GetSlabResourceGroup());
            }
        }
    }
    launchInputs.reserveLaunch = [wakeState = m_streamingWakeState]() -> std::shared_ptr<const org::PreparedLifecycleEffect> {
        std::shared_ptr<org::runtime::ExternalSignalReservation> reservation;
        {
            std::lock_guard lock(wakeState->mutex);
            auto* owner = wakeState->owner;
            if (!owner || !owner->m_directStorageLaunchFenceHandle.IsValid() ||
                owner->m_directStorageArmedLaunchFenceValue.load(std::memory_order_acquire) != 0u ||
                !owner->m_directStorageLaunchRequested.load(std::memory_order_acquire)) return {};
            const auto value = owner->m_directStorageLaunchFenceCounter.fetch_add(1, std::memory_order_relaxed) + 1u;
            reservation = std::make_shared<org::runtime::ExternalSignalReservation>(
                owner->m_directStorageLaunchFencePtr, value, [wakeState, value] {
                    std::lock_guard cancelLock(wakeState->mutex);
                    auto* current = wakeState->owner;
                    if (!current) return;
                    auto expected = value;
                    if (current->m_directStorageArmedLaunchFenceValue.compare_exchange_strong(
                        expected, 0u, std::memory_order_acq_rel)) {
                        current->m_directStorageLaunchRequested.store(true, std::memory_order_release);
                        current->RequestStreamingFrameWork();
                    }
                });
            if (!owner->m_directStorageLaunchRequested.exchange(false, std::memory_order_acq_rel)) return {};
            owner->m_directStorageArmedLaunchFenceValue.store(value, std::memory_order_release);
        }
        return reservation;
    };
    launchInputs.launchWanted = [wakeState = m_streamingWakeState]() {
        std::lock_guard lock(wakeState->mutex);
        auto* owner = wakeState->owner;
        return owner && owner->m_directStorageLaunchFenceHandle.IsValid()
            && owner->m_directStorageArmedLaunchFenceValue.load(std::memory_order_acquire) == 0u
            && owner->m_directStorageLaunchRequested.load(std::memory_order_acquire);
    };

    outPasses.push_back(
        org::ExternalPassDesc::Copy(
            "CLod::DirectStorageLaunch",
            std::make_shared<CLodDirectStorageLaunchPass>(std::move(launchInputs)))
            .At(org::ExternalInsertPoint::End())
            .PreferQueue(org::QueueKind::Graphics));
    return work;
}

void CLodStreamingSystem::SubmitExternalWork(org::ExternalClient& client, const CLodStreamingGraphBinding* binding,
    const CLodStreamingTailWork& work, org::QueueSlotIndex uploadQueueSlot) {
    if (!binding || !m_binding || !binding->SharesBuffersWith(*m_binding)) return;
    if (work.submitAsyncUploads) work.submitAsyncUploads(client, uploadQueueSlot);
    if (work.submitStreamingReadback) work.submitStreamingReadback(client);
    PublishStreamingFrameWorkForFrame();
}

void CLodStreamingSystem::MarkStreamingNonResidentBitsDirtyWord(uint32_t wordAddress) {
    if (wordAddress >= m_streamingNonResidentBitsCpu.size()) {
        return;
    }

    if (m_streamingNonResidentBitsDirtyWordFlags.size() < m_streamingNonResidentBitsCpu.size()) {
        m_streamingNonResidentBitsDirtyWordFlags.resize(m_streamingNonResidentBitsCpu.size(), 0u);
    }
    if (m_streamingNonResidentBitsDirtyWordFlags[wordAddress] == 0u) {
        m_streamingNonResidentBitsDirtyWordFlags[wordAddress] = 1u;
        if (!m_streamingNonResidentBitsDirtyWords.empty() &&
            wordAddress < m_streamingNonResidentBitsDirtyWords.back()) {
            m_streamingNonResidentBitsDirtyWordsSorted = false;
        }
        m_streamingNonResidentBitsDirtyWords.push_back(wordAddress);
    }

    if (!m_streamingNonResidentBitsUploadPending) {
        m_streamingNonResidentBitsUploadPending = true;
        return;
    }

}

void CLodStreamingSystem::MarkStreamingNonResidentBitsDirtyAll() {
    const auto wordCount = static_cast<uint32_t>(m_streamingNonResidentBitsCpu.size());
    if (wordCount == 0u) {
        m_streamingNonResidentBitsUploadPending = false;
        m_streamingNonResidentBitsDirtyWords.clear();
        m_streamingNonResidentBitsDirtyWordCursor = 0u;
        m_streamingNonResidentBitsDirtyWordFlags.clear();
        m_streamingNonResidentBitsDirtyWordsSorted = true;
        return;
    }

    m_streamingNonResidentBitsDirtyWordFlags.assign(wordCount, 1u);
    m_streamingNonResidentBitsDirtyWords.resize(wordCount);
    m_streamingNonResidentBitsDirtyWordCursor = 0u;
    std::iota(
        m_streamingNonResidentBitsDirtyWords.begin(),
        m_streamingNonResidentBitsDirtyWords.end(),
        0u);
    m_streamingNonResidentBitsDirtyWordsSorted = true;
    m_streamingNonResidentBitsUploadPending = true;
}

bool CLodStreamingSystem::TryConsumeStreamingNonResidentBitsUpload(
    std::vector<uint32_t>& outBits,
    uint32_t& outFirstWord,
    uint32_t maxWords,
    bool everythingLeft) {
    ZoneScopedN("CLodStreamingSystem::TryConsumeNonResidentBitsUpload");
    outBits.clear();
    outFirstWord = 0u;
    if (!m_streamingNonResidentBitsUploadPending || maxWords == 0u) {
        return false;
    }

    const uint32_t gpuWordCount = CLodBitsetWordCount(m_streamingGpuStorageGroupCapacity);
    const uint32_t cpuWordCount = static_cast<uint32_t>(m_streamingNonResidentBitsCpu.size());
    const uint32_t validWordCount = std::min(gpuWordCount, cpuWordCount);
    if (validWordCount == 0u) {
        m_streamingNonResidentBitsUploadPending = false;
        m_streamingNonResidentBitsDirtyWords.clear();
        m_streamingNonResidentBitsDirtyWordCursor = 0u;
        return false;
    }

    if (m_streamingNonResidentBitsDirtyWordFlags.size() < cpuWordCount) {
        m_streamingNonResidentBitsDirtyWordFlags.resize(cpuWordCount, 0u);
    }

    if (!m_streamingNonResidentBitsDirtyWordsSorted) {
        ZoneScopedN("CLodStreamingSystem::TryConsumeNonResidentBitsUpload::CompactSortDirtyWords");
        size_t writeIndex = 0u;
        for (size_t readIndex = m_streamingNonResidentBitsDirtyWordCursor;
            readIndex < m_streamingNonResidentBitsDirtyWords.size();
            ++readIndex) {
            const uint32_t word = m_streamingNonResidentBitsDirtyWords[readIndex];
            if (word < cpuWordCount && m_streamingNonResidentBitsDirtyWordFlags[word] != 0u) {
                m_streamingNonResidentBitsDirtyWords[writeIndex++] = word;
            }
        }
        m_streamingNonResidentBitsDirtyWords.resize(writeIndex);
        m_streamingNonResidentBitsDirtyWordCursor = 0u;
        std::sort(m_streamingNonResidentBitsDirtyWords.begin(), m_streamingNonResidentBitsDirtyWords.end());
        m_streamingNonResidentBitsDirtyWords.erase(
            std::unique(m_streamingNonResidentBitsDirtyWords.begin(), m_streamingNonResidentBitsDirtyWords.end()),
            m_streamingNonResidentBitsDirtyWords.end());
        m_streamingNonResidentBitsDirtyWordsSorted = true;
    }

    size_t beginIndex = m_streamingNonResidentBitsDirtyWordCursor;
    while (beginIndex < m_streamingNonResidentBitsDirtyWords.size() &&
        (m_streamingNonResidentBitsDirtyWords[beginIndex] >= cpuWordCount ||
            m_streamingNonResidentBitsDirtyWordFlags[m_streamingNonResidentBitsDirtyWords[beginIndex]] == 0u)) {
        ++beginIndex;
    }
    m_streamingNonResidentBitsDirtyWordCursor = beginIndex;

    if (beginIndex >= m_streamingNonResidentBitsDirtyWords.size() ||
        m_streamingNonResidentBitsDirtyWords[beginIndex] >= validWordCount) {
        m_streamingNonResidentBitsUploadPending = false;
        for (uint32_t word : m_streamingNonResidentBitsDirtyWords) {
            if (word < m_streamingNonResidentBitsDirtyWordFlags.size()) {
                m_streamingNonResidentBitsDirtyWordFlags[word] = 0u;
            }
        }
        m_streamingNonResidentBitsDirtyWords.clear();
        m_streamingNonResidentBitsDirtyWordCursor = 0u;
        return false;
    }

    const uint32_t firstWord = m_streamingNonResidentBitsDirtyWords[beginIndex];
    uint32_t lastWordExclusive = firstWord + 1u;
    size_t endIndex = beginIndex + 1u;
    while (endIndex < m_streamingNonResidentBitsDirtyWords.size() &&
        m_streamingNonResidentBitsDirtyWords[endIndex] < validWordCount &&
        (everythingLeft || (lastWordExclusive - firstWord < maxWords &&
            m_streamingNonResidentBitsDirtyWords[endIndex] == lastWordExclusive))) {
        lastWordExclusive = m_streamingNonResidentBitsDirtyWords[endIndex] + 1u;
        ++endIndex;
    }

    {
        ZoneScopedN("CLodStreamingSystem::TryConsumeNonResidentBitsUpload::CopyRun");
        outBits.assign(
            m_streamingNonResidentBitsCpu.begin() + firstWord,
            m_streamingNonResidentBitsCpu.begin() + lastWordExclusive);
    }
    outFirstWord = firstWord;

    for (size_t i = beginIndex; i < endIndex; ++i) {
        const uint32_t word = m_streamingNonResidentBitsDirtyWords[i];
        if (word < m_streamingNonResidentBitsDirtyWordFlags.size()) {
            m_streamingNonResidentBitsDirtyWordFlags[word] = 0u;
        }
    }
    m_streamingNonResidentBitsDirtyWordCursor = endIndex;

    size_t nextIndex = m_streamingNonResidentBitsDirtyWordCursor;
    while (nextIndex < m_streamingNonResidentBitsDirtyWords.size() &&
        (m_streamingNonResidentBitsDirtyWords[nextIndex] >= cpuWordCount ||
            m_streamingNonResidentBitsDirtyWordFlags[m_streamingNonResidentBitsDirtyWords[nextIndex]] == 0u)) {
        ++nextIndex;
    }
    m_streamingNonResidentBitsDirtyWordCursor = nextIndex;

    if (m_streamingNonResidentBitsDirtyWordCursor >= m_streamingNonResidentBitsDirtyWords.size()) {
        m_streamingNonResidentBitsDirtyWords.clear();
        m_streamingNonResidentBitsDirtyWordCursor = 0u;
        m_streamingNonResidentBitsUploadPending = false;
    }
    else {
        m_streamingNonResidentBitsUploadPending = true;
    }

    TracyPlot("CLodStreaming.NonResidentBits.UploadWords", static_cast<int64_t>(outBits.size()));
    TracyPlot(
        "CLodStreaming.NonResidentBits.PendingWords",
        static_cast<int64_t>(m_streamingNonResidentBitsDirtyWords.size() - m_streamingNonResidentBitsDirtyWordCursor));
    return !outBits.empty();
}

void CLodStreamingSystem::QueuePendingNonResidentBitsUpload() {
    ZoneScopedN("CLodStreamingWorker::QueueNonResidentBitsUpload");
    if (m_uploadStream == nullptr) {
        return;
    }

    // Storages still bindable by some published state or in-flight frame. A
    // storage nothing else references can never be read again.
    std::vector<std::pair<std::shared_ptr<org::Buffer>, uint32_t>> liveStorages;
    liveStorages.reserve(m_residencyStorages.size());
    for (auto it = m_residencyStorages.begin(); it != m_residencyStorages.end();) {
        auto buffer = it->buffer.lock();
        if (!buffer) {
            it = m_residencyStorages.erase(it);
            continue;
        }
        if (!it->fillQueued) {
            // The complete mirror, in the same batch stream as every later change,
            // so the storage is exact once this batch completes.
            const uint32_t words = std::min<uint32_t>(
                CLodBitsetWordCount(it->capacity), static_cast<uint32_t>(m_streamingNonResidentBitsCpu.size()));
            if (words != 0u) {
                m_uploadStream->UploadData(
                    m_streamingNonResidentBitsCpu.data(),
                    static_cast<size_t>(words) * sizeof(uint32_t),
                    org::runtime::UploadTarget::FromShared(buffer),
                    0u);
            }
            it->fillQueued = true;
            it->fillBatchId = 0u;
        }
        liveStorages.emplace_back(std::move(buffer), CLodBitsetWordCount(it->capacity));
        ++it;
    }
    if (!m_streamingNonResidentBitsUploadPending) {
        return;
    }

    constexpr uint32_t kWorkerMaxNonResidentUploadWordsPerRun = 16384u;
    constexpr uint32_t kWorkerMaxNonResidentUploadRuns = 64u;
    std::vector<uint32_t> uploadBits;
    uint32_t firstWord = 0u;
    uint32_t uploadedRuns = 0u;
    uint64_t uploadedWords = 0u;
    // All of them in this batch: a frame that saw one half of a change could find a group resident whose coarser group or
    // dependencies are not.
    while (TryConsumeStreamingNonResidentBitsUpload(uploadBits, firstWord, kWorkerMaxNonResidentUploadWordsPerRun,
        uploadedRuns + 1u >= kWorkerMaxNonResidentUploadRuns)) {
        for (const auto& [storage, storageWords] : liveStorages) {
            if (firstWord >= storageWords) continue;
            const uint32_t words = std::min<uint32_t>(
                static_cast<uint32_t>(uploadBits.size()), storageWords - firstWord);
            m_uploadStream->UploadData(
                uploadBits.data(),
                static_cast<size_t>(words) * sizeof(uint32_t),
                org::runtime::UploadTarget::FromShared(storage),
                firstWord * sizeof(uint32_t));
        }
        uploadedWords += static_cast<uint64_t>(uploadBits.size());
        ++uploadedRuns;
    }

    TracyPlot("CLodStreaming.NonResidentBits.WorkerUploadRuns", static_cast<int64_t>(uploadedRuns));
    TracyPlot("CLodStreaming.NonResidentBits.WorkerUploadWords", static_cast<int64_t>(uploadedWords));
}

void CLodStreamingSystem::EnsureStreamingStorageCapacity(uint32_t requiredGroupCount) {
    if (requiredGroupCount <= m_streamingStorageGroupCapacity) {
        return;
    }

    const uint32_t newCapacity = CLodRoundUpCapacity(requiredGroupCount);
    const uint32_t newWordCount = CLodBitsetWordCount(newCapacity);

    m_streamingNonResidentBitsCpu.resize(newWordCount, ~0u);
    m_streamingNonResidentBitsDirtyWordFlags.resize(newWordCount, 0u);
    m_streamingStorageGroupCapacity = newCapacity;
    // Existing storages keep their (still exact) contents; the new one is filled
    // from the grown mirror by the next worker upload.
    CreateResidencyStorage(newCapacity);
    m_activeGroupSnapshotPending = true;
}

void CLodStreamingSystem::CreateResidencyStorage(uint32_t capacity) {
    // Allocated on the streaming worker, outside any graph: the buffer is not
    // bindable until its filled revision is published through the state graph.
    org::Resource::ScopedECSRegistrationSuppression suppressECS;
    auto buffer = org::Buffer::CreateUnmaterializedStructuredBuffer(
        rhi::ContentLifetime::Persistent, CLodBitsetWordCount(capacity), static_cast<uint32_t>(sizeof(uint32_t)), true, false, false, rhi::HeapType::DeviceLocal);
    buffer->Materialize();
    buffer->SetName("CLod Streaming NonResident Bits");
    org::memory::SetResourceUsageHint(*buffer, "Cluster LOD streaming");
    if (!m_initialResidencyStorage) {
        m_initialResidencyStorage = buffer;
    }
    m_residencyStorages.push_back(ResidencyStorage{
        .capacity = capacity,
        .retained = buffer,
        .buffer = buffer,
    });
    m_streamingGpuStorageGroupCapacity.store(capacity, std::memory_order_release);
    TracyPlot("CLodStreaming.Storage.Capacity", static_cast<int64_t>(capacity));
}

void CLodStreamingSystem::PublishFilledResidencyStorages(uint64_t completedBatchId) {
    const auto storages = m_geometryStorage ? m_geometryStorage->GetCLodResidencyStorages() : nullptr;
    for (auto& storage : m_residencyStorages) {
        if (storage.published || !storage.fillQueued || storage.fillBatchId != completedBatchId) continue;
        if (!storages || !storage.retained) {
            // Nothing to publish into yet: refill once the directory exists.
            storage.fillQueued = false;
            storage.fillBatchId = 0u;
            continue;
        }
        storage.published = true;
        spdlog::info("CLod streaming: publishing filled residency bitset capacity={}", storage.capacity);
        storages->PublishStorage(storage.capacity, storage.retained);
        // From here the published state holds it for as long as any frame can
        // bind it; the weak reference keeps it written until then.
        storage.retained.reset();
    }
}

uint32_t CLodStreamingSystem::BoundResidencyCapacity(const org::clod::CLodFrame& frame) const {
    if (!m_nonResidentBits) return 0u;
    const auto buffer = m_nonResidentBits->FrameBits(frame);
    return buffer ? static_cast<uint32_t>(buffer->GetSize() / sizeof(uint32_t)) * 32u : 0u;
}

bool CLodStreamingSystem::PublishRetainedUploadBatch() {
    if (!m_retainedUploadBatch) return true;
    if (!m_uploadBatchQueue.TryPush(m_retainedUploadBatch)) {
        TracyPlot("CLodAsyncUpload.BatchQueueFull", static_cast<int64_t>(1));
        static uint64_t lastFullLogMs = 0u;
        const uint64_t nowMs = ClodDiagNowMs();
        if (nowMs >= lastFullLogMs + 1000u) {
            lastFullLogMs = nowMs;
            spdlog::warn(
                "CLod upload batch queue full: depth={} highWater={} fullEvents={} retainedBatch={}",
                m_uploadBatchQueue.Depth(),
                m_uploadBatchQueue.HighWaterMark(),
                m_uploadBatchQueue.FullEvents(),
                m_retainedUploadBatch && m_retainedUploadBatch->ticket
                    ? m_retainedUploadBatch->ticket->batchId : 0u);
        }
        return false;
    }
    TracyPlot("CLodAsyncUpload.BatchQueueFull", static_cast<int64_t>(0));
    m_retainedUploadBatch.reset();
    return true;
}

void CLodStreamingSystem::SealStreamingUploadBatch() {
    if (!m_uploadStream || !m_uploadStream->HasPendingWork() || m_retainedUploadBatch) return;

    auto batch = m_uploadStream->Seal(
        m_uploadBatchGeneration,
        m_nextUploadBatchId.fetch_add(1, std::memory_order_relaxed) + 1u);
    if (!batch) return;

    for (auto& storage : m_residencyStorages) {
        if (storage.fillQueued && storage.fillBatchId == 0u) storage.fillBatchId = batch->ticket->batchId;
    }
    m_outstandingUploadBatches.push_back(batch);
    if (PagePool* pool = m_geometryStorage != nullptr ? m_geometryStorage->GetCLodPagePool() : nullptr) {
        pool->SetUploadBatch(batch->ticket->batchId + 1u);
    }
    if (!m_uploadBatchQueue.TryPush(batch)) {
        m_retainedUploadBatch = std::move(batch);
    }
    TracyPlot("CLodAsyncUpload.BatchQueueDepth", static_cast<int64_t>(m_uploadBatchQueue.Depth()));
    TracyPlot("CLodAsyncUpload.BatchQueueHighWater", static_cast<int64_t>(m_uploadBatchQueue.HighWaterMark()));
    TracyPlot("CLodAsyncUpload.BatchQueueFullEvents", static_cast<int64_t>(m_uploadBatchQueue.FullEvents()));
}

void CLodStreamingSystem::ObserveUploadBatchTickets() {
    // Read before the tickets: a batch's failure is set before its value is signalled, and a batch submitted later has a higher value.
    const uint64_t completed = m_streamingUploadCompletionFenceHandle.IsValid()
        ? m_streamingUploadCompletionFenceHandle.GetCompletedValue()
        : 0u;

    for (size_t i = 0; i < m_outstandingUploadBatches.size(); ++i) {
        const auto& batch = m_outstandingUploadBatches[i];
        CLodUploadTicket& ticket = *batch->ticket;
        auto state = ticket.state.load(std::memory_order_acquire);
        if (state == CLodUploadTicketState::Submitted) m_streamer.NoteSubmitted(ticket.batchId); // the trace keeps the first time
        if (state == CLodUploadTicketState::Submitted && ticket.outcomeKnown.load(std::memory_order_acquire)) {
            const uint64_t fenceValue = ticket.completionValue.load(std::memory_order_acquire);
            if (fenceValue != 0u && completed >= fenceValue) {
                if (ticket.failed && ticket.failed->load(std::memory_order_acquire)) {
                    spdlog::error("CLod async upload submission failed on the submission thread; its batch is cancelled");
                    state = CLodUploadTicketState::Cancelled;
                } else {
                    ticket.state.store(CLodUploadTicketState::Completed, std::memory_order_release);
                }
            }
        }
        if (state != CLodUploadTicketState::Cancelled) continue;

        // Submitted again, behind the batches sealed since. Those may be on the GPU already (a failed submission does not stop the
        // next one), so this one must not bring back what they have written over.
        ++m_cancelledUploadBatchCount;
        RemoveSupersededCopies(*batch, std::span(m_outstandingUploadBatches).subspan(i + 1u));
        ticket.completionValue.store(0u, std::memory_order_relaxed);
        if (batch->copies.empty()) {
            ticket.state.store(CLodUploadTicketState::Completed, std::memory_order_release);
            continue;
        }
        ticket.state.store(CLodUploadTicketState::Published, std::memory_order_release);
        if (!m_uploadBatchQueue.TryPush(batch)) {
            m_retainedUploadBatch = batch;
            return;
        }
        ++m_replayedUploadBatchCount;
    }

    // A batch's effects count once it, every batch before it and those that hold bytes it gave up have arrived: the residency epoch
    // promises every earlier bit, and a page's contents may have come with an earlier batch than its word.
    size_t arrived = 0u;
    uint64_t newestNeeded = 0u;
    for (size_t i = 0; i < m_outstandingUploadBatches.size(); ++i) {
        const auto& batch = m_outstandingUploadBatches[i];
        if (batch->ticket->state.load(std::memory_order_acquire) != CLodUploadTicketState::Completed) break;
        newestNeeded = std::max(newestNeeded, batch->supersededBy);
        if (batch->ticket->batchId >= newestNeeded) arrived = i + 1u;
    }
    for (size_t i = 0; i < arrived; ++i) {
        PublishFilledResidencyStorages(m_outstandingUploadBatches[i]->ticket->batchId);
        if (m_uploadStream) m_uploadStream->Recycle(m_outstandingUploadBatches[i]);
    }
    m_outstandingUploadBatches.erase(m_outstandingUploadBatches.begin(), m_outstandingUploadBatches.begin() + static_cast<std::ptrdiff_t>(arrived));

    TracyPlot("CLodAsyncUpload.OutstandingBatches", static_cast<int64_t>(m_outstandingUploadBatches.size()));
    TracyPlot("CLodAsyncUpload.CancelledBatches", static_cast<int64_t>(m_cancelledUploadBatchCount));
    TracyPlot("CLodAsyncUpload.ReplayedBatches", static_cast<int64_t>(m_replayedUploadBatchCount));
}

uint64_t CLodStreamingSystem::ArrivedUploadBatch() const {
    return m_outstandingUploadBatches.empty() ? m_nextUploadBatchId.load(std::memory_order_relaxed)
                                              : m_outstandingUploadBatches.front()->ticket->batchId - 1u;
}

void CLodStreamingSystem::ScheduleStreamingDrain() {
    if (m_streamingServiceStop.load(std::memory_order_acquire) || !m_streamingTaskScope) return;
    bool expected = false;
    if (!m_streamingDrainScheduled.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel, std::memory_order_acquire)) return;
    if (!org::clod::CLodTaskRunner().Submit(
            m_streamingTaskScope,
            org::clod::CLodTaskLane::Streaming,
            org::clod::CLodTaskKind::General,
            "CLodStreamingDrain",
            [this](const org::clod::CLodTaskContext& context) { StreamingDrainTask(context); })) {
        m_streamingDrainScheduled.store(false, std::memory_order_release);
        spdlog::error("CLod streaming drain submission was rejected");
    }
}

void CLodStreamingSystem::StreamingDrainTask(const org::clod::CLodTaskContext& context) {
        const auto finishDrain = [this]() {
            m_streamingDrainScheduled.store(false, std::memory_order_release);
            if (!m_streamingServiceStop.load(std::memory_order_acquire) &&
                m_streamingServiceEpoch.load(std::memory_order_acquire) != m_streamingObservedServiceEpoch) {
                ScheduleStreamingDrain();
            }
        };
        if (context.StopRequested() || m_streamingServiceStop.load(std::memory_order_acquire)) {
            finishDrain();
            return;
        }
        uint64_t requestedEpoch = m_streamingServiceEpoch.load(std::memory_order_acquire);
        const bool serviceRequested = requestedEpoch != m_streamingObservedServiceEpoch;
        m_streamingObservedServiceEpoch = requestedEpoch;
        uint64_t& lastProcessed = m_streamingLastProcessedFence;

        const uint64_t discardedThrough =
            m_streamingReadbackDiscardedFenceCounter.load(std::memory_order_acquire);
        if (discardedThrough > lastProcessed) {
            lastProcessed = discardedThrough;
        }

        const uint64_t submittedTarget = m_streamingReadbackFenceCounter.load(std::memory_order_acquire);
        const bool hasFenceWork = submittedTarget > lastProcessed;
        bool readbackReady = false;
        uint64_t decodeTarget = lastProcessed;
        if (hasFenceWork) {
            ZoneScopedN("CLodStreamingDrain::PollReadbackFence");
            uint64_t completed = m_streamingReadbackFenceHandle.GetCompletedValue();
            if (completed > lastProcessed) {
                decodeTarget = std::min(completed, submittedTarget);
                readbackReady = true;
            }
        }

        if (readbackReady) {
            lastProcessed = DecodeReadbackSlots(decodeTarget);
        }

        const uint64_t latestEpoch = m_streamingServiceEpoch.load(std::memory_order_acquire);
        if (serviceRequested || latestEpoch != m_streamingObservedServiceEpoch) {
            m_streamingObservedServiceEpoch = latestEpoch;
            ZoneScopedN("CLodStreamingWorker::RunStreamingServiceWork");
            m_streamingServiceRunning.store(true, std::memory_order_release);
            RunStreamingServiceWork();
            m_streamingServiceRunning.store(false, std::memory_order_release);
        }
        finishDrain();
}

// The slots are taken in the order the GPU wrote them: a use report says what changed since the one before.
uint64_t CLodStreamingSystem::DecodeReadbackSlots(uint64_t completedFence) {
    ZoneScopedN("CLodStreamingWorker::DecodeReadbackSlots");
    std::vector<ReadbackStagingSlot*> slots;
    for (ReadbackStagingSlot& slot : m_readbackStagingSlots) {
        if (slot.state.load(std::memory_order_acquire) == ReadbackStagingSlot::State::Submitted && slot.fenceValue != 0u && slot.fenceValue <= completedFence) {
            slots.push_back(&slot);
        }
    }
    std::ranges::sort(slots, {}, &ReadbackStagingSlot::fenceValue);
    size_t requests = 0u, dependencies = 0u, reports = 0u;
#if CLOD_WITH_VIRTUAL_SHADOWS
    m_virtualShadowReadbackBatchScratch.clear();
#endif
    for (ReadbackStagingSlot* const each : slots) {
        ReadbackStagingSlot& slot = *each;
        if (!slot.outcomeKnown.load(std::memory_order_acquire)) {
            completedFence = slot.fenceValue - 1u; // it and those behind it come next time
            break;
        }
        auto expected = ReadbackStagingSlot::State::Submitted;
        if (slot.failed && slot.failed->load(std::memory_order_acquire)) {
            // Queued behind the submission thread and failed there: nothing was copied. The slot is freed, as when Submit throws.
            spdlog::error("CLod streaming readback submission failed on the submission thread");
            slot.state.compare_exchange_strong(expected, ReadbackStagingSlot::State::Free, std::memory_order_acq_rel, std::memory_order_acquire);
            continue;
        }
        if (!slot.state.compare_exchange_strong(expected, ReadbackStagingSlot::State::Decoding, std::memory_order_acq_rel, std::memory_order_acquire)) {
            continue;
        }
        const auto staging = [&](CLodReadback which) -> const std::shared_ptr<org::Buffer>& { return slot.staging[static_cast<size_t>(which)]; };
        const uint64_t decodedNs = m_trace.Now();

#if CLOD_WITH_VIRTUAL_SHADOWS
        if (const uint32_t count = ReadStagedCount(staging(CLodReadback::ShadowDependencyCount), org::vsm::VsmPredictedPageListCapacity()); count != 0u) {
            ReadStaging(staging(CLodReadback::ShadowDependencies), [&](const void* mapped) {
                const auto* first = static_cast<const org::vsm::VsmPredictedPage*>(mapped);
                m_virtualShadowReadbackBatchScratch.insert(m_virtualShadowReadbackBatchScratch.end(), first, first + count);
                dependencies += count;
            });
        }
#endif

        if (const uint32_t count = ReadStagedCount(staging(CLodReadback::RequestCount), CLodStreamingRequestCapacity); count != 0u) {
            ReadStaging(staging(CLodReadback::Requests), [&](const void* mapped) {
                // Many groups are in one page, and views ask for the same. The sum of the priorities needs all.
                const bool all = m_priorityMode == CLodPriorityMode::Sum;
                std::unordered_map<uint32_t, size_t> known;
                for (const CLodStreamingRequest& request : std::span(static_cast<const CLodStreamingRequest*>(mapped), count)) {
                    const CLodDecodedRequest decoded{ request.page, UnpackStreamingRequestPriority(request), decodedNs };
                    if (!all) {
                        const auto [it, isNew] = known.try_emplace(decoded.page, m_decodedRequests.size());
                        if (!isNew) {
                            CLodDecodedRequest& first = m_decodedRequests[it->second];
                            first.priority = std::max(first.priority, decoded.priority);
                            continue;
                        }
                    }
                    m_decodedRequests.push_back(decoded);
                }
            });
            requests += count;
        }

        ReadStaging(staging(CLodReadback::UseReport), [&](const void* mapped) {
            const std::span words(static_cast<const uint32_t*>(mapped), size_t{ CLOD_USE_REPORT_HEADER_WORDS } + CLOD_USE_REPORT_CAPACITY);
            m_decodedUseReports.emplace_back(words.begin(), words.begin() + CLOD_USE_REPORT_HEADER_WORDS + CLodUseReportReader::EntryCount(words));
            ++reports;
        });

        uint32_t sourceGroupCounts[2] = {}; // mismatches, clusters checked
        ReadStaging(staging(CLodReadback::SourceMismatchCount), [&](const void* mapped) { std::memcpy(sourceGroupCounts, mapped, sizeof(sourceGroupCounts)); });
        if (sourceGroupCounts[1] != 0u) {
            // Only the readbacks' frames are counted. Said each time the total doubles, so that a clean run shows it ran.
            const uint64_t before = m_sourceGroupsChecked;
            m_sourceGroupsChecked += sourceGroupCounts[1];
            m_sourceGroupsMismatched += sourceGroupCounts[0];
            if (std::bit_width(before) != std::bit_width(m_sourceGroupsChecked)) {
                spdlog::info("CLod source group validation: {} clusters checked, {} disagree", m_sourceGroupsChecked,
                    m_sourceGroupsMismatched);
            }
        }
        if (sourceGroupCounts[0] != 0u) {
            const uint32_t shown = std::min(sourceGroupCounts[0], 8u);
            spdlog::error("CLod source group validation: {} of {} visible clusters disagree with their page, {} shown",
                sourceGroupCounts[0], sourceGroupCounts[1], shown);
            ReadStaging(staging(CLodReadback::SourceMismatchDetails), [&](const void* mapped) {
                for (const CLodSourceGroupMismatchDetail& d : std::span(static_cast<const CLodSourceGroupMismatchDetail*>(mapped), shown)) {
                    spdlog::error("  reasons={:#x} page={:#x} owner={} stamp={:08x} meshlet={} run={} runGroup={} kind={:08x}; "
                        "group={} part={} groupsBase={} flags={:#x}; cluster={} draw={} view={} payload={:08x}",
                        d.reasons, d.pageAddress, d.pageOwner, d.pageStamp, d.localMeshlet, d.run, d.runGroup, d.pageKind,
                        d.group, d.groupPart, d.groupsBase, d.groupFlags, d.visibleClusterIndex, d.drawRecordIndex, d.viewId,
                        d.payload);
                }
            });
        }
        slot.state.store(ReadbackStagingSlot::State::Free, std::memory_order_release);
    }

#if CLOD_WITH_VIRTUAL_SHADOWS
    RecordVirtualShadowUpgradeDependencies(m_virtualShadowReadbackBatchScratch);
#endif
    if (requests != 0u || dependencies != 0u || reports != 0u) RequestStreamingFrameWork();
    TracyPlot("CLodStreaming.Worker.DecodedRequests", static_cast<int64_t>(requests));
    TracyPlot("CLodStreaming.Worker.DecodedVsmDependencies", static_cast<int64_t>(dependencies));
    return completedFence;
}

} // namespace org::clod
