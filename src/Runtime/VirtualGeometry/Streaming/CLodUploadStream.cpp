#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include "VirtualGeometry/Streaming/CLodUploadStream.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>
#include <BasicTelemetry/Telemetry.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>

#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/Buffers/DynamicBufferBase.h"

namespace org::clod {

namespace {
size_t AlignUp(size_t value, size_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

bool UploadRangeFits(const std::shared_ptr<org::Resource>& resource,
    size_t offset, size_t size, const char* phase) {
	auto destination = std::dynamic_pointer_cast<org::BufferBase>(resource);
    if (!destination) {
		org::clod::CLodAddCounter("CLodStreaming.InvalidUploadDestinations");
		spdlog::error("CLOD upload destination rejected: phase={} resource={} name='{}' is not a buffer wrapper",
			phase, resource ? resource->GetGlobalResourceID() : 0u,
			resource ? resource->GetName() : std::string{});
		return false;
	}
    const auto capacity = destination->GetBufferSize();
    if (offset <= capacity && size <= capacity - offset) return true;
    org::clod::CLodAddCounter("CLodStreaming.InvalidUploadRanges");
    org::clod::CLodSetGauge("CLodStreaming.InvalidUploadDestinationBytes",
        static_cast<std::int64_t>(capacity));
    org::clod::CLodSetGauge("CLodStreaming.InvalidUploadEndBytes",
        static_cast<std::int64_t>(offset + size));
    spdlog::error(
        "CLOD upload range rejected: phase={} resource={} name='{}' capacity={} offset={} size={} end={}",
        phase, destination->GetGlobalResourceID(), destination->GetName(),
        capacity, offset, size, offset + size);
    return false;
}
}

void RemoveSupersededCopies(CLodUploadBatch& batch, std::span<const std::shared_ptr<CLodUploadBatch>> newer) {
    for (const auto& other : newer) {
        if (!other || !other->ticket) continue;
        std::unordered_map<const org::Resource*, std::vector<std::pair<size_t, size_t>>> written; // begin, end
        for (const auto& copy : other->copies) {
            if (copy.size != 0u) written[copy.destination.get()].emplace_back(copy.destinationOffset, copy.destinationOffset + copy.size);
        }
        for (auto& [destination, ranges] : written) std::sort(ranges.begin(), ranges.end());

        bool superseded = false;
        std::vector<CLodUploadCopy> kept;
        kept.reserve(batch.copies.size());
        const auto keep = [&kept](const CLodUploadCopy& copy, size_t begin, size_t end) {
            CLodUploadCopy part = copy;
            part.destinationOffset = begin;
            part.stagingOffset += begin - copy.destinationOffset;
            part.size = end - begin;
            kept.push_back(std::move(part));
        };
        for (const auto& copy : batch.copies) {
            const auto found = written.find(copy.destination.get());
            size_t at = copy.destinationOffset;
            const size_t end = at + copy.size;
            if (found != written.end()) {
                for (const auto& [rangeBegin, rangeEnd] : found->second) {
                    if (rangeEnd <= at) continue;
                    if (rangeBegin >= end) break;
                    superseded = true;
                    if (rangeBegin > at) keep(copy, at, rangeBegin);
                    at = rangeEnd;
                    if (at >= end) break;
                }
            }
            if (at < end) keep(copy, at, end);
        }
        if (superseded) {
            batch.copies = std::move(kept);
            batch.supersededBy = std::max(batch.supersededBy, other->ticket->batchId);
        }
    }
}

void CLodUploadStream::BeginBulkUpload() {
    if (m_bulkUploadActive) {
        return;
    }
    m_bulkUploadActive = true;
}

void CLodUploadStream::EndBulkUpload() {
    ZoneScopedN("CLodUploadStream::EndBulkUpload");
    if (!m_bulkUploadActive) {
        return;
    }
    m_bulkUploadActive = false;
    if (m_deferredUploads.empty()) {
        return;
    }
    ZoneValue(m_deferredUploads.size());

    struct StagedUpload {
        DeferredUpload* upload = nullptr;
        std::shared_ptr<CLodUploadPage> page;
        size_t stagingOffset = 0u;
        void* mappedData = nullptr;
    };
    std::vector<StagedUpload> stagedUploads;
    stagedUploads.reserve(m_deferredUploads.size());
    {
        ZoneScopedN("CLodUploadStream::EndBulkUpload::PlanStaging");
        for (auto& upload : m_deferredUploads) {
            if (!m_activePage) {
                m_activePage = AcquirePage(upload.data.size() + 15u);
            }
            size_t stagingOffset = AlignUp(m_activePage->tail, 16u);
            if (stagingOffset + upload.data.size() > m_activePage->capacity) {
                m_activePage = AcquirePage(upload.data.size() + 15u);
                stagingOffset = 0u;
            }
            stagedUploads.push_back({
                .upload = &upload,
                .page = m_activePage,
                .stagingOffset = stagingOffset,
            });
            m_activePage->tail = stagingOffset + upload.data.size();
        }
    }

    struct MappedPage {
        std::shared_ptr<CLodUploadPage> page;
        void* data = nullptr;
    };
    std::vector<MappedPage> mappedPages;
    mappedPages.reserve(m_openPages.size());
    CLodUploadPage* previousPage = nullptr;
    void* mappedData = nullptr;
    {
        ZoneScopedN("CLodUploadStream::EndBulkUpload::MapStagingPages");
        for (auto& staged : stagedUploads) {
            if (staged.page.get() != previousPage) {
                mappedData = nullptr;
                staged.page->buffer->GetAPIResource().Map(
                    &mappedData,
                    0,
                    0);
                if (mappedData == nullptr) {
                    spdlog::error(
                        "CLodUploadStream failed to map a bulk staging page");
                }
                mappedPages.push_back({staged.page, mappedData});
                previousPage = staged.page.get();
            }
            staged.mappedData = mappedData;
        }
    }

    {
        ZoneScopedN("CLodUploadStream::EndBulkUpload::ParallelCopyPayloads");
		org::clod::CLodTaskRunner().ParallelFor(
			"CLodUploadStream::CopyPayloads", stagedUploads.size(),
			[&stagedUploads](size_t index) {
                const auto& staged = stagedUploads[index];
                if (staged.mappedData == nullptr) {
                    return;
                }
                std::memcpy(
                    static_cast<std::byte*>(staged.mappedData) +
                        staged.stagingOffset,
                    staged.upload->data.data(),
                    staged.upload->data.size());
            });
    }

    {
        ZoneScopedN("CLodUploadStream::EndBulkUpload::UnmapStagingPages");
        for (auto& mapped : mappedPages) {
            if (mapped.data != nullptr) {
                mapped.page->buffer->GetAPIResource().Unmap(
                    0,
                    mapped.page->tail);
            }
        }
    }

    {
        ZoneScopedN("CLodUploadStream::EndBulkUpload::PublishCopies");
        for (const auto& staged : stagedUploads) {
            if (staged.mappedData == nullptr) {
                continue;
            }
			if (!UploadRangeFits(staged.upload->target.pinned,
				staged.upload->destinationOffset, staged.upload->data.size(), "bulk")) {
				continue;
			}
            CLodUploadCopy copy{
                .destination = std::move(staged.upload->target.pinned),
                .staging = staged.page->buffer,
                .destinationOffset = staged.upload->destinationOffset,
                .stagingOffset = staged.stagingOffset,
                .size = staged.upload->data.size(),
            };
            if (!m_copies.empty()) {
                auto& previous = m_copies.back();
                if (previous.destination == copy.destination &&
                    previous.staging == copy.staging &&
                    previous.destinationOffset + previous.size ==
                        copy.destinationOffset &&
                    previous.stagingOffset + previous.size ==
                        copy.stagingOffset) {
                    previous.size += copy.size;
                    continue;
                }
            }
            m_copies.push_back(std::move(copy));
        }
    }
    m_deferredUploads.clear();
}

std::shared_ptr<CLodUploadPage> CLodUploadStream::AcquirePage(size_t minimumSize) {
    const size_t capacity = std::max(m_pageSize, minimumSize);
    std::shared_ptr<CLodUploadPage> page;
    if (capacity == m_pageSize && !m_freePages.empty()) {
        page = std::move(m_freePages.front());
        m_freePages.pop_front();
    } else {
        page = std::make_shared<CLodUploadPage>();
        page->capacity = capacity;
        page->buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Transient, rhi::HeapType::Upload, capacity, false);
        page->buffer->SetName("CLodStreamingUploadPage_" + std::to_string(++m_nextPageId));
        org::memory::SetResourceUsageHint(*page->buffer, "Cluster LOD streaming upload staging");
    }
    page->tail = 0;
    m_openPages.push_back(page);
    return page;
}

void CLodUploadStream::UploadPageData(
    const void* data,
    size_t size,
    org::runtime::UploadTarget target,
    size_t destinationOffset,
    const uint32_t* part) {
    if (m_bulkUploadActive && data != nullptr && size != 0u &&
        target.kind == org::runtime::UploadTarget::Kind::PinnedShared &&
        target.pinned != nullptr) {
        DeferredUpload upload{
            .data = std::vector<std::byte>(size),
            .target = std::move(target),
            .destinationOffset = destinationOffset,
        };
        std::memcpy(upload.data.data(), data, size);
        if (part != nullptr) std::memcpy(upload.data.data() + PagePool::kPageOwnerByteOffset, part, sizeof(*part));
        m_deferredUploads.push_back(std::move(upload));
        org::clod::CLodAddCounter("CLodStreaming.BulkJournalBytes",
            static_cast<std::int64_t>(size));
        return;
    }
    Stage(data, size, std::move(target), destinationOffset, part);
}

void CLodUploadStream::Stage(
    const void* data,
    size_t size,
    org::runtime::UploadTarget target,
    size_t destinationOffset,
    const uint32_t* part) {
    if (!data || size == 0u) return;
    if (target.kind != org::runtime::UploadTarget::Kind::PinnedShared || !target.pinned) {
        spdlog::error("CLodUploadStream requires a pinned shared destination");
        return;
    }
	if (!UploadRangeFits(target.pinned, destinationOffset, size, "single")) return;
    if (!m_activePage) m_activePage = AcquirePage(size + 15u);
    size_t stagingOffset = AlignUp(m_activePage->tail, 16u);
    if (stagingOffset + size > m_activePage->capacity) {
        m_activePage = AcquirePage(size + 15u);
        stagingOffset = 0u;
    }

    void* mapped = nullptr;
    m_activePage->buffer->GetAPIResource().Map(&mapped, 0, 0);
    if (!mapped) {
        spdlog::error("CLodUploadStream failed to map a staging page");
        return;
    }
    std::memcpy(static_cast<std::byte*>(mapped) + stagingOffset, data, size);
    if (part != nullptr) std::memcpy(static_cast<std::byte*>(mapped) + stagingOffset + PagePool::kPageOwnerByteOffset, part, sizeof(*part));
    m_activePage->tail = stagingOffset + size;
    m_activePage->buffer->GetAPIResource().Unmap(stagingOffset, size);

    CLodUploadCopy copy{
        .destination = std::move(target.pinned),
        .staging = m_activePage->buffer,
        .destinationOffset = destinationOffset,
        .stagingOffset = stagingOffset,
        .size = size,
    };
    if (!m_copies.empty()) {
        auto& previous = m_copies.back();
        if (previous.destination == copy.destination && previous.staging == copy.staging &&
            previous.destinationOffset + previous.size == copy.destinationOffset &&
            previous.stagingOffset + previous.size == copy.stagingOffset) {
            previous.size += copy.size;
            return;
        }
    }
    m_copies.push_back(std::move(copy));
}

std::shared_ptr<CLodUploadBatch> CLodUploadStream::Seal(
    uint64_t generation,
    uint64_t batchId,
    std::vector<uint32_t>& affectedGroups,
    std::vector<uint32_t>& retiringPages,
    uint64_t nonResidentEpoch) {
    EndBulkUpload();
    if (m_copies.empty()) return {};
    auto batch = std::make_shared<CLodUploadBatch>();
    batch->ticket = std::make_shared<CLodUploadTicket>();
    batch->ticket->generation = generation;
    batch->ticket->batchId = batchId;
    batch->copies.swap(m_copies);
    batch->pages.swap(m_openPages);
    batch->affectedGroups.swap(affectedGroups);
    batch->retiringPages.swap(retiringPages);
    batch->nonResidentEpoch = nonResidentEpoch;
    m_activePage.reset();

    std::unordered_set<org::Resource*> seen;
    for (const auto& copy : batch->copies) {
        if (copy.destination && seen.insert(copy.destination.get()).second) {
            batch->destinations.push_back(copy.destination);
        }
    }
    return batch;
}

void CLodUploadStream::Recycle(const std::shared_ptr<CLodUploadBatch>& batch) {
    if (!batch) return;
    for (const auto& page : batch->pages) {
        if (page && page->capacity == m_pageSize &&
            m_freePages.size() < MaxCachedPages) {
            page->tail = 0;
            m_freePages.push_back(page);
        }
    }
}

void CLodUploadStream::Cleanup() {
    EndBulkUpload();
    m_deferredUploads.clear();
    m_copies.clear();
    m_openPages.clear();
    m_activePage.reset();
    m_freePages.clear();
}

} // namespace org::clod
