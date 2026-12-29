#include <ORGClusterLOD/Runtime/CLodPagePool.h>

#include <cassert>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <tuple>
#include <spdlog/spdlog.h>

#include <ORGClusterLOD/Generated/CLodPageLayout.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/IDescriptorService.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/OutOfMemory.h"

namespace org::clod {

namespace {
	rhi::SrvDesc RawView(uint64_t byteSize)
	{
		return rhi::SrvDesc{
			.dimension = rhi::SrvDim::Buffer,
			.formatOverride = rhi::Format::R32_Typeless,
			.buffer = {
				.kind = rhi::BufferViewKind::Raw,
				.firstElement = 0,
				.numElements = static_cast<uint32_t>(byteSize / 4u),
				.structureByteStride = 0,
			},
		};
	}

	std::shared_ptr<org::Buffer> CreatePoolBuffer(uint64_t byteSize, const std::string& name)
	{
		auto buffer = org::Buffer::CreateShared(rhi::ContentLifetime::Persistent, rhi::HeapType::DeviceLocal, byteSize, false);
		buffer->SetName(name);

		org::BufferBase::DescriptorRequirements requirements{};
		requirements.createSRV = true;
		requirements.srvDesc = RawView(byteSize);
		buffer->SetDescriptorRequirements(requirements);
		return buffer;
	}
}

// PagePool implementation
PagePool::PagePool(const Config& config)
	: m_config(config)
{
	for (uint32_t pageSize : m_config.pageSizes) {
		assert(pageSize > 0u && (pageSize & (pageSize - 1u)) == 0u);
		assert(m_config.slabSize >= pageSize);
		assert(m_config.pinnedSlabSize >= pageSize);
	}
	assert(m_config.numStreamingSlabs > 0);
	for (const uint64_t bytes : m_config.bufferBytes) {
		if (bytes > kMaxBufferBytes) throw std::invalid_argument("PagePool buffers are limited to 1 GiB: page addresses have 18 bits of 4 KiB steps");
	}
	if (CLodHostServicesInstalled()) {
		if (const auto& descriptors = InstalledCLodHostServices().descriptors) {
			m_descriptorSlots = descriptors->AllocateDescriptorSlotRange(rhi::DescriptorHeapType::CbvSrvUav, true, kMaxBuffers);
			if (m_descriptorSlots.size() != kMaxBuffers) throw std::runtime_error("PagePool: the descriptor service gave no range for the pool's views");
		}
	}

	// Resource group for the pool's buffers (render graph auto-invalidation).
	m_slabResourceGroup = std::make_shared<org::ResourceGroup>(m_config.debugName + "::Slabs");

	for (uint32_t classIndex = 0u;
		classIndex < static_cast<uint32_t>(m_config.pageSizes.size());
		++classIndex) {
		for (uint32_t slab = 0u;
			slab < m_config.initialStreamingSlabs[classIndex];
			++slab) {
			const uint32_t pageSize = m_config.pageSizes[classIndex];
			if (!AllocateNewSlab(SlabRole::General, pageSize)) {
				spdlog::error("PagePool: failed to allocate initial {} KiB streaming slab", pageSize / 1024u);
				break;
			}
		}
	}

	spdlog::info("PagePool: initialized {} general slabs ({} total pages)",
		static_cast<uint32_t>(m_generalSlabCount), m_totalPageCapacity);
}

PagePool::~PagePool() {
	// The views go when the frames that can still read them are done, and the buffers with them.
	if (m_descriptorSlots.empty() || !CLodHostServicesInstalled()) return;
	const auto& descriptors = InstalledCLodHostServices().descriptors;
	if (!descriptors) return;
	for (size_t index = 0; index < m_descriptorSlots.size(); ++index) {
		descriptors->RetireDescriptorSlotWithOwner(m_descriptorSlots[index],
			index < m_buffers.size() ? std::shared_ptr<const void>(m_buffers[index].buffer) : nullptr);
	}
}

bool PagePool::AddBuffer(uint64_t minimumBytes) {
	const uint32_t index = static_cast<uint32_t>(m_buffers.size());
	if (index >= kMaxBuffers) return false;
	const uint64_t head = index == 0u ? kReservedHeadBytes : 0u;
	uint64_t bytes = std::min(std::max(m_config.bufferBytes[index], minimumBytes) + head, kMaxBufferBytes);
	const rhi::Device device = CLodHostServicesInstalled() ? CLodDevice() : rhi::Device{};
	// Past the memory budget too, as Windows allows: it is often short for a moment while a scene loads, and a smaller buffer would
	// take one of the few there can be for good.
	const auto begin = std::chrono::steady_clock::now();
	std::shared_ptr<org::Buffer> buffer;
	for (;;) {
		try {
			buffer = CreatePoolBuffer(bytes, m_config.debugName + "::Buffer" + std::to_string(index));
			break;
		}
		catch (const org::OutOfMemory&) {
			if (bytes / 2u < minimumBytes + head) {
				spdlog::error("PagePool: no memory for a buffer of {} MiB", bytes >> 20u);
				return false;
			}
			bytes /= 2u;
		}
	}
	org::memory::SetResourceUsageHint(*buffer, "Cluster LOD page pool");
	if (!m_descriptorSlots.empty()) {
		// No page is in this buffer yet, so no shader reads the slot while it is written.
		if (!device || !rhi::IsOk(rhi::Device(device).CreateShaderResourceView(m_descriptorSlots[index], buffer->GetAPIResource().GetHandle(), RawView(bytes)))) {
			throw std::runtime_error("PagePool: could not make the view of a pool buffer");
		}
	}
	m_slabResourceGroup->AddResource(buffer);
	m_bufferBytes.fetch_add(bytes, std::memory_order_relaxed);
	spdlog::info("PagePool: buffer {} of {} MiB made in {:.1f} ms", index, bytes >> 20u,
		std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
	std::unique_lock lock(m_slabMutex);
	m_buffers.push_back({ std::move(buffer), bytes, head });
	return true;
}

bool PagePool::PlaceSlab(uint64_t byteSize, uint32_t& bufferIndex, uint64_t& byteOffset) {
	for (;;) {
		for (uint32_t index = 0u; index < static_cast<uint32_t>(m_buffers.size()); ++index) {
			PoolBuffer& buffer = m_buffers[index];
			if (buffer.bytes - buffer.used < byteSize) continue;
			bufferIndex = index;
			byteOffset = buffer.used;
			buffer.used += byteSize;
			return true;
		}
		if (!AddBuffer(byteSize)) return false;
	}
}

// Slab management
bool PagePool::AllocateNewSlab(
	SlabRole role,
	uint32_t pageSizeBytes,
	std::vector<uint32_t>* outPageIDs) {
	if (role == SlabRole::General && m_generalSlabCount >= m_config.numStreamingSlabs) {
		spdlog::error("PagePool: cannot allocate new streaming slab - numStreamingSlabs ({}) reached", m_config.numStreamingSlabs);
		return false;
	}

	// Only the streaming worker grows the table, so the index and first page
	// read here stay valid until the exclusive section below publishes the slab.
	uint32_t slabIndex = 0u;
	{
		std::shared_lock lock(m_slabMutex);
		slabIndex = static_cast<uint32_t>(m_slabs.size());
	}
	Slab slab;
	slab.role = role;
	slab.pageSize = pageSizeBytes;
	const uint64_t slabByteSize =
		role == SlabRole::Pinned ? m_config.pinnedSlabSize : m_config.slabSize;
	const uint32_t slabPageCount = static_cast<uint32_t>(slabByteSize / pageSizeBytes);
	if (!PlaceSlab(slabByteSize, slab.bufferIndex, slab.byteOffset)) {
		if (!m_generalOutOfRoom) spdlog::error("PagePool: no room for another {} slab: {} buffers of {} MiB in all are full",
			role == SlabRole::Pinned ? "pinned" : "streaming", m_buffers.size(), GetBufferBytes() >> 20u);
		if (role == SlabRole::General) m_generalOutOfRoom = true;
		return false;
	}
	const uint64_t slabByteOffset = slab.byteOffset;
	const uint32_t placedBuffer = slab.bufferIndex;
	const auto [firstGlobal, pageIdCapacity] = AcquirePageIds(slabPageCount);
	slab.firstPageID = firstGlobal;
	slab.pageCount = slabPageCount;
	slab.pageIdCapacity = pageIdCapacity;

	{
		std::unique_lock lock(m_slabMutex);
		m_slabs.push_back(std::move(slab));
		std::fill_n(m_pageSlabIndex.begin() + firstGlobal, pageIdCapacity, static_cast<uint32_t>(m_slabs.size() - 1u));
	}
	if (role == SlabRole::General) {
		m_generalSlabCount++;
	}
	(role == SlabRole::General ? m_generalSlabBytes : m_pinnedSlabBytes).fetch_add(slabByteSize, std::memory_order_relaxed);

	// Return global physical page identifiers for the new slab.
	for (uint32_t i = 0; i < slabPageCount; ++i) {
		if (outPageIDs != nullptr) {
			outPageIDs->push_back(firstGlobal + i);
		}
	}

	spdlog::info("PagePool: {} {} KiB slab {} ({:.1f} MB, {} pages) at {:.1f} MB of buffer {}",
				 role == SlabRole::Pinned ? "pinned" : "general",
				 pageSizeBytes / 1024u,
				 slabIndex,
				 static_cast<double>(slabByteSize) / (1024.0 * 1024.0),
				 slabPageCount,
				 static_cast<double>(slabByteOffset) / (1024.0 * 1024.0),
				 placedBuffer);
	return true;
}

std::pair<uint32_t, uint32_t> PagePool::AcquirePageIds(uint32_t count) {
	const auto best = std::ranges::min_element(m_freePageIdRanges, {}, [&](const auto& range) { return range.second < count ? UINT32_MAX : range.second; });
	if (best != m_freePageIdRanges.end() && best->second >= count) {
		const auto range = *best;
		m_freePageIdRanges.erase(best);
		return range;
	}
	std::unique_lock lock(m_slabMutex);
	const uint32_t first = m_totalPageCapacity;
	m_totalPageCapacity += count;
	m_pageSlabIndex.resize(m_totalPageCapacity, UINT32_MAX);
	return { first, count };
}

// Upload
void PagePool::UploadPage(uint32_t globalPageID, std::span<const std::byte> page, uint32_t part) {
	static_assert(kPageOwnerByteOffset == sizeof(CLodPageHeader) + offsetof(CLodPartPageHeader, owner));
	if (page.size() < kPageOwnerByteOffset + sizeof(part)) throw std::invalid_argument("PagePool: a page without room for its header");
	UploadToPage(globalPageID, 0u, page.data(), page.size(), &part);
}

void PagePool::UploadPageOwner(uint32_t globalPageID, uint32_t part) {
	UploadToPage(globalPageID, kPageOwnerByteOffset, &part, sizeof(part), nullptr);
}

void PagePool::UploadToPage(uint32_t globalPageID, uint32_t intraPageByteOffset,
							const void* data, size_t dataSize, const uint32_t* part) {
	std::shared_ptr<org::Buffer> slabBuffer;
	uint64_t slabOffset = 0u;
	{
		std::shared_lock lock(m_slabMutex);
		const uint32_t si = PageToSlabIndexLocked(globalPageID);
		if (si >= m_slabs.size()) {
			throw std::out_of_range("PagePool upload targets an unknown page");
		}
		assert(intraPageByteOffset + dataSize <= m_slabs[si].pageSize);
		slabOffset = PageByteOffsetLocked(m_slabs[si], globalPageID) + intraPageByteOffset;
		slabBuffer = m_buffers[m_slabs[si].bufferIndex].buffer;
	}
	auto target = org::runtime::UploadTarget::FromShared(slabBuffer);
	if (m_uploadFn) {
		m_uploadFn(data, dataSize, target, slabOffset, part);
	} else {
		throw std::runtime_error("PagePool upload owner is not configured");
	}
}

// Accessors
uint32_t PagePool::GetSlabCount() const {
	std::shared_lock lock(m_slabMutex);
	return static_cast<uint32_t>(m_slabs.size());
}

uint32_t PagePool::GetBufferCount() const {
	std::shared_lock lock(m_slabMutex);
	return static_cast<uint32_t>(m_buffers.size());
}

std::shared_ptr<org::Buffer> PagePool::GetBuffer(uint32_t bufferIndex) const {
	std::shared_lock lock(m_slabMutex);
	return bufferIndex < m_buffers.size() ? m_buffers[bufferIndex].buffer : nullptr;
}

uint32_t PagePool::GetPageAddress(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	if (slabIndex >= m_slabs.size()) return 0u;
	const Slab& slab = m_slabs[slabIndex];
	return (slab.bufferIndex << kPageAddressOffsetBits) | static_cast<uint32_t>(PageByteOffsetLocked(slab, globalPageID) >> kPageAddressStepShift);
}

std::shared_ptr<org::Buffer> PagePool::GetPageBuffer(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? m_buffers[m_slabs[slabIndex].bufferIndex].buffer : nullptr;
}

uint64_t PagePool::GetPageByteOffset(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? PageByteOffsetLocked(m_slabs[slabIndex], globalPageID) : 0u;
}

uint64_t PagePool::PageByteOffsetLocked(const Slab& slab, uint32_t globalPageID) const {
	return slab.byteOffset + static_cast<uint64_t>(globalPageID - slab.firstPageID) * slab.pageSize;
}

uint32_t PagePool::PageToSlabIndex(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	return PageToSlabIndexLocked(globalPageID);
}

uint32_t PagePool::PageToSlabIndexLocked(uint32_t globalPageID) const {
	// A dense lookup: this runs for every page the streaming pass touches, and pinned slabs alone number in the hundreds.
	if (globalPageID >= m_pageSlabIndex.size()) return UINT32_MAX;
	const uint32_t slabIndex = m_pageSlabIndex[globalPageID];
	if (slabIndex >= m_slabs.size()) return UINT32_MAX;
	const Slab& slab = m_slabs[slabIndex];
	// A converted general slab may use fewer page IDs than it reserves.
	return globalPageID - slab.firstPageID < slab.pageCount ? slabIndex : UINT32_MAX;
}

uint32_t PagePool::GetTotalPageCount() const {
	std::shared_lock lock(m_slabMutex);
	return m_totalPageCapacity;
}

uint32_t PagePool::GetGeneralPageCount() const {
	std::shared_lock lock(m_slabMutex);
	uint32_t result = 0u;
	for (const Slab& slab : m_slabs) {
		if (slab.role == SlabRole::General) {
			result += slab.pageCount;
		}
	}
	return result;
}

uint32_t PagePool::SelectPageSize(uint64_t payloadBytes) const {
	return m_config.pageSizes[SelectPageSizeClassIndex(payloadBytes)];
}

uint32_t PagePool::SelectPageSizeClassIndex(uint64_t payloadBytes) const {
	for (uint32_t index = 0u; index < static_cast<uint32_t>(m_config.pageSizes.size()); ++index) {
		if (payloadBytes <= m_config.pageSizes[index]) {
			return index;
		}
	}
	return static_cast<uint32_t>(m_config.pageSizes.size() - 1u);
}

uint32_t PagePool::GetPageSize(uint32_t globalPageID) const {
	std::shared_lock lock(m_slabMutex);
	const uint32_t slabIndex = PageToSlabIndexLocked(globalPageID);
	return slabIndex < m_slabs.size() ? m_slabs[slabIndex].pageSize : 0u;
}

uint32_t PagePool::GetPageSizeClassIndex(uint32_t globalPageID) const {
	return SelectPageSizeClassIndex(GetPageSize(globalPageID));
}

std::vector<uint32_t> PagePool::GrowGeneralPageClass(uint32_t pageSizeBytes) {
	std::vector<uint32_t> pages;
	if (SelectPageSize(pageSizeBytes) != pageSizeBytes ||
		m_generalSlabCount >= m_config.numStreamingSlabs) {
		return pages;
	}
	AllocateNewSlab(SlabRole::General, pageSizeBytes, &pages);
	return pages;
}

std::vector<uint32_t> PagePool::GetGeneralPageIDs(uint32_t pageSizeBytes) const {
	std::shared_lock lock(m_slabMutex);
	std::vector<uint32_t> pages;
	for (const Slab& slab : m_slabs) {
		if (slab.role != SlabRole::General || slab.pageSize != pageSizeBytes) {
			continue;
		}
		for (uint32_t offset = 0u; offset < slab.pageCount; ++offset) {
			pages.push_back(slab.firstPageID + offset);
		}
	}
	return pages;
}

std::vector<PagePool::GeneralSlabInfo> PagePool::GetGeneralSlabs() const {
	std::shared_lock lock(m_slabMutex);
	std::vector<GeneralSlabInfo> result;
	for (uint32_t index = 0u; index < static_cast<uint32_t>(m_slabs.size()); ++index) {
		const Slab& slab = m_slabs[index];
		if (slab.role == SlabRole::General) result.push_back({ index, slab.firstPageID, slab.pageCount, slab.pageSize });
	}
	return result;
}

std::array<PagePool::PinnedClassUse, PagePool::kPageSizeClassCount> PagePool::GetPinnedUse() const {
	std::array<PinnedClassUse, kPageSizeClassCount> result{};
	std::shared_lock lock(m_slabMutex);
	for (const Slab& slab : m_slabs) {
		if (slab.role != SlabRole::Pinned) continue;
		auto& use = result[SelectPageSizeClassIndex(slab.pageSize)];
		++use.slabs;
		use.pages += slab.pageCount;
	}
	for (size_t index = 0; index < result.size(); ++index) result[index].used = m_pinnedPagesUsed[index].load(std::memory_order_relaxed);
	return result;
}

std::vector<uint32_t> PagePool::ConvertGeneralSlab(uint32_t slabIndex, uint32_t pageSizeBytes) {
	std::vector<uint32_t> pages;
	if (SelectPageSize(pageSizeBytes) != pageSizeBytes) return pages;
	uint32_t firstPageID = 0u;
	uint32_t pageCount = 0u;
	uint32_t previousPageSize = 0u;
	pageCount = static_cast<uint32_t>(m_config.slabSize / pageSizeBytes);
	std::pair<uint32_t, uint32_t> pageIds{ 0u, 0u };
	{
		std::shared_lock lock(m_slabMutex);
		if (slabIndex >= m_slabs.size() || m_slabs[slabIndex].role != SlabRole::General) return pages;
		pageIds = { m_slabs[slabIndex].firstPageID, m_slabs[slabIndex].pageIdCapacity };
	}
	if (pageCount > pageIds.second) {
		m_freePageIdRanges.push_back(pageIds);
		pageIds = AcquirePageIds(pageCount);
	}
	{
		std::unique_lock lock(m_slabMutex);
		Slab& slab = m_slabs[slabIndex];
		previousPageSize = slab.pageSize;
		std::tie(slab.firstPageID, slab.pageIdCapacity) = pageIds;
		std::fill_n(m_pageSlabIndex.begin() + pageIds.first, pageIds.second, slabIndex);
		firstPageID = slab.firstPageID;
		slab.pageSize = pageSizeBytes;
		slab.pageCount = pageCount;
	}
	pages.reserve(pageCount);
	for (uint32_t i = 0u; i < pageCount; ++i) pages.push_back(firstPageID + i);
	spdlog::info("PagePool: slab {} changed from {} KiB to {} KiB pages ({} pages)",
		slabIndex, previousPageSize / 1024u, pageSizeBytes / 1024u, pageCount);
	return pages;
}

std::vector<uint32_t> PagePool::AllocatePinnedPages(std::span<const uint32_t> pageSizeBytes) {
	std::vector<uint32_t> pageIDs;
	pageIDs.reserve(pageSizeBytes.size());
	for (uint32_t requestedBytes : pageSizeBytes) {
		const uint32_t classIndex = SelectPageSizeClassIndex(requestedBytes);
		auto& freePages = m_freePinnedPageIDs[classIndex];
		if (freePages.empty()) {
			std::vector<uint32_t> newPages;
			if (!AllocateNewSlab(SlabRole::Pinned, m_config.pageSizes[classIndex], &newPages)) {
				FreePinnedPages(pageIDs);
				return {};
			}
			freePages.insert(freePages.end(), newPages.begin(), newPages.end());
		}
		pageIDs.push_back(freePages.back());
		freePages.pop_back();
		m_pinnedPageBytes.fetch_add(m_config.pageSizes[classIndex], std::memory_order_relaxed);
		m_pinnedPagesUsed[classIndex].fetch_add(1u, std::memory_order_relaxed);
	}
	return pageIDs;
}

std::vector<uint32_t> PagePool::AllocatePinnedPages(uint32_t count) {
	std::vector<uint32_t> sizes(count, m_config.pageSizes.back());
	return AllocatePinnedPages(sizes);
}

void PagePool::FreePinnedPages(const std::vector<uint32_t>& pageIDs) {
	for (uint32_t pageID : pageIDs) {
		uint32_t pageSize = 0u;
		{
			std::shared_lock lock(m_slabMutex);
			const uint32_t slabIndex = PageToSlabIndexLocked(pageID);
			if (slabIndex >= m_slabs.size() || m_slabs[slabIndex].role != SlabRole::Pinned) {
				continue;
			}
			pageSize = m_slabs[slabIndex].pageSize;
		}
		m_freePinnedPageIDs[SelectPageSizeClassIndex(pageSize)].push_back(pageID);
		m_pinnedPageBytes.fetch_sub(pageSize, std::memory_order_relaxed);
		m_pinnedPagesUsed[SelectPageSizeClassIndex(pageSize)].fetch_sub(1u, std::memory_order_relaxed);
	}
}

} // namespace org::clod
