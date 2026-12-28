#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <vector>

#include "Render/Runtime/UploadTypes.h"

namespace org { class Buffer; }
namespace org { class Resource; }

namespace org::clod {

enum class CLodUploadTicketState : uint8_t {
    Published,
    Claimed,
    Submitted,
    Cancelled,
    Completed,
};

struct CLodUploadTicket {
    std::atomic<CLodUploadTicketState> state{CLodUploadTicketState::Published};
    std::atomic<uint64_t> completionValue{0};
    // Whether the submission failed on the host's submission thread (org::ExternalClient::Signal::failed). Its completion value
    // is signalled then too, so ObserveUploadBatchTickets checks it once the value is reached and cancels the batch instead of
    // completing it. outcomeKnown is false from before the batch is submitted until `failed` is in place: the value can be
    // reached first.
    std::shared_ptr<const std::atomic<bool>> failed;
    std::atomic<bool> outcomeKnown{true};
    uint64_t generation = 0;
    uint64_t batchId = 0;
};

struct CLodUploadPage {
    std::shared_ptr<org::Buffer> buffer;
    size_t capacity = 0;
    size_t tail = 0;
};

struct CLodUploadCopy {
    std::shared_ptr<org::Resource> destination;
    std::shared_ptr<org::Buffer> staging;
    size_t destinationOffset = 0;
    size_t stagingOffset = 0;
    size_t size = 0;
};

struct CLodUploadBatch {
    std::shared_ptr<CLodUploadTicket> ticket;
    std::vector<CLodUploadCopy> copies;
    std::vector<std::shared_ptr<CLodUploadPage>> pages;
    std::vector<std::shared_ptr<org::Resource>> destinations;
    std::vector<uint32_t> affectedGroups;
    std::vector<uint32_t> retiringPages;
    uint64_t nonResidentEpoch = 0;
    // Worker-owned. The newest batch that holds bytes this one gave up (RemoveSupersededCopies): what this batch says is on the GPU
    // only once that one has arrived too. 0: none.
    uint64_t supersededBy = 0;
};

// Takes out of a batch that will be submitted again, behind batches sealed after it, every byte that one of those also writes. A
// cancelled batch does not hold back the ones behind it, so its older bytes could land last. `newer`: every such batch that has
// not arrived, in any order. May leave the batch without copies. The caller owns `batch`: no submission may be reading it.
void RemoveSupersededCopies(CLodUploadBatch& batch, std::span<const std::shared_ptr<CLodUploadBatch>> newer);

// Single-producer staging allocator used only by the CLod streaming worker.
// Sealing transfers every open page to an immutable batch; the render thread
// reads batches but never mutates allocator state.
class CLodUploadStream {
public:
    // Streaming payloads are normally much smaller than a page. Smaller pages
    // reduce tail waste, while four recycled pages still cover 16 MiB of burst
    // staging without an allocation.
    static constexpr size_t DefaultPageSize = 4u * 1024u * 1024u;
    static constexpr size_t MaxCachedPages = 4u;

    explicit CLodUploadStream(size_t pageSize = DefaultPageSize) : m_pageSize(pageSize) {}

    void BeginBulkUpload();
    void EndBulkUpload();
    // PagePool::PageUploadFn: with a part, `data` is a whole page and gets that owner in its header.
    void UploadPageData(
        const void* data,
        size_t size,
        org::runtime::UploadTarget target,
        size_t destinationOffset,
        const uint32_t* part = nullptr);
    void UploadData(
        const void* data,
        size_t size,
        org::runtime::UploadTarget target,
        size_t destinationOffset) { Stage(data, size, std::move(target), destinationOffset, nullptr); }
    [[nodiscard]] bool HasPendingWork() const noexcept { return !m_copies.empty(); }
    std::shared_ptr<CLodUploadBatch> Seal(
        uint64_t generation,
        uint64_t batchId,
        std::vector<uint32_t>& affectedGroups,
        std::vector<uint32_t>& retiringPages,
        uint64_t nonResidentEpoch);
    void Recycle(const std::shared_ptr<CLodUploadBatch>& batch);
    void Cleanup();

private:
    struct DeferredUpload {
        // Bulk publication may be separated from the manager mutation that
        // supplied the bytes by hundreds of residency operations.  Callers
        // frequently supply stack-local chunks/zero entries, so retaining a
        // borrowed pointer here corrupts the eventual page-map publication.
        // Capture an immutable image at journal time instead.
        std::vector<std::byte> data;
        org::runtime::UploadTarget target;
        size_t destinationOffset = 0;
    };

    std::shared_ptr<CLodUploadPage> AcquirePage(size_t minimumSize);
    void Stage(const void* data, size_t size, org::runtime::UploadTarget target, size_t destinationOffset, const uint32_t* part);

    size_t m_pageSize;
    uint64_t m_nextPageId = 0;
    std::deque<std::shared_ptr<CLodUploadPage>> m_freePages;
    std::shared_ptr<CLodUploadPage> m_activePage;
    bool m_bulkUploadActive = false;
    std::vector<DeferredUpload> m_deferredUploads;
    std::vector<std::shared_ptr<CLodUploadPage>> m_openPages;
    std::vector<CLodUploadCopy> m_copies;
};

} // namespace org::clod
