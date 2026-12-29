#pragma once

#include <cstdint>
#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <span>
#include <vector>

#include <rhi.h>

#include "Resources/Resource.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/ResourceGroup.h"
#include "Render/Runtime/UploadTypes.h"
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>

namespace org { class GpuBufferBacking; }

namespace org::clod {

// Size-class page allocator in a few large GPU buffers.
//
// - The pool is at most kMaxBuffers raw buffers of up to 1 GiB, made one at a time as it fills. A page's **address** is 20 bits:
//   its buffer and its offset there in 4 KiB steps (shaders: clodPageAddress.hlsli). The buffers' views are next to each other
//   in the descriptor heap, so an address gives the view without a table. Address 0 is no page.
// - Each **slab** is a region of a buffer. General and pinned slabs share the buffers, so all pages have the same addresses.
// - Every slab contains pages of exactly one size class.
// - Logical pages are single LRU/eviction units; no contiguous-run allocation.
//
// Advantages over per-stream DynamicBuffer pools:
//   - No free-list fragmentation, pages are uniform.
//   - Adding a slab never copies existing data.
//   - Eviction is O(1)
class PagePool {
public:
	static constexpr uint32_t kPageSizeClassCount = 7u;
	static constexpr uint32_t kMaxBuffers = 4u;
	static constexpr uint32_t kPageAddressBits = 20u;       // CLOD_PAGE_ADDRESS_BITS
	static constexpr uint32_t kPageAddressOffsetBits = 18u; // CLOD_PAGE_ADDRESS_OFFSET_BITS
	static constexpr uint32_t kPageAddressStepShift = 12u;  // CLOD_PAGE_ADDRESS_OFFSET_SHIFT
	static constexpr uint64_t kMaxBufferBytes = 1ull << (kPageAddressOffsetBits + kPageAddressStepShift);
	// Left out at the start of the first buffer, which keeps address 0 free.
	static constexpr uint64_t kReservedHeadBytes = 64ull * 1024ull;
	// Configuration for the page pool.
	struct Config {
		std::array<uint32_t, kPageSizeClassCount> pageSizes{
			4 * 1024, 8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024, 128 * 1024, 256 * 1024
		};
		// General streaming slab size: the unit of growth and of rebalancing. Small, because every class has slabs of its own.
		uint64_t slabSize     = 16 * 1024 * 1024;
		uint64_t pinnedSlabSize = 4 * 1024 * 1024; // Per-class pinned growth increment.
		uint32_t numStreamingSlabs = 16; // Shared cap across all size classes.
		// A class without a slab can only get one while the pool may grow.
		std::array<uint32_t, kPageSizeClassCount> initialStreamingSlabs{
			1u, 1u, 1u, 1u, 1u, 1u, 1u
		};
		// The buffers' sizes, in the order they are made: small first, as what a buffer has left over is video memory nobody else
		// can use.
		std::array<uint64_t, kMaxBuffers> bufferBytes{ 256ull << 20u, 512ull << 20u, 1024ull << 20u, 1024ull << 20u };
		std::string debugName = "CLodPagePool";
	};

	// Represents a contiguous allocation of pages.
	struct PageAllocation {
		uint32_t firstPageID = 0; // Global virtual page ID of the first page.
		uint32_t pageCount   = 0; // Number of contiguous pages in this allocation.

		bool IsValid() const { return pageCount > 0; }
		void Reset() { firstPageID = 0; pageCount = 0; }
	};

	// What streaming did with the pool since start. Written by the streaming worker, read by any thread.
	struct Traffic {
		std::atomic<uint64_t> readBytes{ 0 };       // page contents read into streaming and pinned pages
		std::atomic<uint64_t> readPageBytes{ 0 };   // the pages those took
		std::atomic<uint64_t> rereadBytes{ 0 };     // of readBytes: pages that had been evicted before
		std::atomic<uint64_t> reread10sBytes{ 0 };  // of rereadBytes: evicted at most 10 s before
		std::atomic<uint64_t> evictedBytes{ 0 };    // page bytes evicted
		std::atomic<uint64_t> evictedWithRoomBytes{ 0 }; // of evictedBytes: while the pool could still have grown
	};
	Traffic& GetTraffic() { return m_traffic; }
	const Traffic& GetTraffic() const { return m_traffic; }
	uint64_t GetPinnedSlabBytes() const { return m_pinnedSlabBytes.load(std::memory_order_relaxed); }
	uint64_t GetPinnedPageBytes() const { return m_pinnedPageBytes.load(std::memory_order_relaxed); } // of those, in use
	uint64_t GetGeneralSlabBytes() const { return m_generalSlabBytes.load(std::memory_order_relaxed); }
	uint64_t GetBufferBytes() const { return m_bufferBytes.load(std::memory_order_relaxed); } // of all the pool's buffers
	bool CanGrow() const { return m_generalSlabCount < m_config.numStreamingSlabs && !m_generalOutOfRoom; }

	PagePool() : PagePool(Config{}) {}
	explicit PagePool(const Config& config);
	~PagePool();

	// Non-copyable, non-movable.
	PagePool(const PagePool&) = delete;
	PagePool& operator=(const PagePool&) = delete;

	// Uploads a page as its file has it, with the number of the part that owns it in its header.
	void UploadPage(uint32_t globalPageID, std::span<const std::byte> page, uint32_t part);
	// The owner alone, for a page that was read straight into the pool. That read is done.
	void UploadPageOwner(uint32_t globalPageID, uint32_t part);

	// Accessors

	// Number of slabs currently allocated.
	uint32_t GetSlabCount() const;
	// The buffers so far. One is only ever added, at the end.
	uint32_t GetBufferCount() const;
	std::shared_ptr<org::Buffer> GetBuffer(uint32_t bufferIndex) const;
	// The descriptor-heap index of the first buffer's raw view; the others follow it (null views until they are made).
	// ClodFrameConstants::pagePoolDescriptorBase.
	uint32_t GetDescriptorBase() const { return m_descriptorSlots.empty() ? 0u : m_descriptorSlots.front().index; }
	// Where a page is: its address, or its buffer and byte offset there. 0 and null for an unknown page.
	uint32_t GetPageAddress(uint32_t globalPageID) const;
	std::shared_ptr<org::Buffer> GetPageBuffer(uint32_t globalPageID) const;
	uint64_t GetPageByteOffset(uint32_t globalPageID) const;

	// Get the ResourceGroup tracking all pool buffers (for render graph declarations).
	std::shared_ptr<org::ResourceGroup> GetSlabResourceGroup() const { return m_slabResourceGroup; }

	// Total pages across all slabs.
	uint32_t GetTotalPageCount() const;

	// Total pages across general-purpose slabs.
	uint32_t GetGeneralPageCount() const;

	// Largest supported page size (legacy payload validation accessor).
	uint64_t GetPageSize() const { return m_config.pageSizes.back(); }
	uint32_t GetPageSize(uint32_t globalPageID) const;
	uint32_t GetPageSizeClassIndex(uint32_t globalPageID) const;
	uint32_t SelectPageSize(uint64_t payloadBytes) const;
	uint32_t SelectPageSizeClassIndex(uint64_t payloadBytes) const;
	static constexpr uint32_t GetPageSizeClassCount() { return kPageSizeClassCount; }
	uint32_t GetClassPageSize(uint32_t classIndex) const { return m_config.pageSizes[classIndex]; }

	// Slab size in bytes.
	uint64_t GetSlabSize() const { return m_config.slabSize; }

	// Number of streaming slabs created up-front.
	uint32_t GetNumStreamingSlabs() const { return m_config.numStreamingSlabs; }

	uint32_t PageToSlabIndex(uint32_t globalPageID) const;

	// Add a general slab for a class, respecting the shared slab cap. Returns
	// the page IDs added so the matching LRU can be populated.
	std::vector<uint32_t> GrowGeneralPageClass(uint32_t pageSizeBytes);
	std::vector<uint32_t> GetGeneralPageIDs(uint32_t pageSizeBytes) const;

	// Rebalancing between classes. A slab that changes class takes new page IDs when it needs more than it has, and leaves its
	// old ones to the next slab that needs as many. No other slab's IDs move.
	struct GeneralSlabInfo {
		uint32_t slabIndex = 0;
		uint32_t firstPageID = 0;
		uint32_t pageCount = 0;
		uint32_t pageSize = 0;
	};
	std::vector<GeneralSlabInfo> GetGeneralSlabs() const;
	struct PinnedClassUse {
		uint32_t slabs = 0;
		uint32_t pages = 0;
		uint32_t used = 0;
	};
	std::array<PinnedClassUse, kPageSizeClassCount> GetPinnedUse() const;
	uint32_t GetGeneralSlabCount() const { return m_generalSlabCount; }
	// Streaming worker only: every page of the slab must be free and out of every LRU. Returns the slab's new page IDs.
	std::vector<uint32_t> ConvertGeneralSlab(uint32_t slabIndex, uint32_t pageSizeBytes);

	// Allocate/free pinned pages from per-class small slabs.
	std::vector<uint32_t> AllocatePinnedPages(std::span<const uint32_t> pageSizeBytes);
	std::vector<uint32_t> AllocatePinnedPages(uint32_t count);

	// Return pinned pages to the dedicated pinned-slab free list.
	void FreePinnedPages(const std::vector<uint32_t>& pageIDs);

	// Upload callback signature: (data, dataSize, target, dstOffset).
	using UploadFn = std::function<void(const void*, size_t, org::runtime::UploadTarget, size_t)>;

	// (data, dataSize, target, dstOffset, part). With a part, the bytes are a whole page as its file has it, and its owner word
	// (kPageOwnerByteOffset), which the file leaves 0, is written as *part in the same copy.
	using PageUploadFn = std::function<void(const void*, size_t, org::runtime::UploadTarget, size_t, const uint32_t* part)>;
	static constexpr uint32_t kPageOwnerByteOffset = 64u; // CLodPartPageHeader::owner

	// Install the generation-bound upload function used by UploadPage. It fails if no owner is installed.
	void SetUploadFunction(PageUploadFn fn) { m_uploadFn = std::move(fn); }

private:
	enum class SlabRole : uint8_t {
		General,
		Pinned,
	};

	struct Slab {
		uint32_t bufferIndex = 0;
		uint64_t byteOffset = 0; // of the slab in its buffer
		SlabRole role = SlabRole::General;
		uint32_t firstPageID = 0;
		uint32_t pageCount = 0;
		uint32_t pageSize = 0;
		uint32_t pageIdCapacity = 0; // IDs from firstPageID that are this slab's; pageCount of them are in use.
	};

	Config     m_config;
	uint32_t   m_generalSlabCount = 0;
	Traffic    m_traffic;
	std::atomic<uint64_t> m_pinnedSlabBytes{ 0 };
	std::atomic<uint64_t> m_pinnedPageBytes{ 0 };
	std::array<std::atomic<uint32_t>, kPageSizeClassCount> m_pinnedPagesUsed{};
	std::atomic<uint64_t> m_generalSlabBytes{ 0 };
	std::atomic<uint64_t> m_bufferBytes{ 0 };
	bool m_generalOutOfRoom = false; // a general slab found no room, and no buffer can be added

	// The streaming worker grows the slab table while other threads (graph
	// declaration, ray-tracing refresh) read it. Guards m_slabs, m_buffers and
	// m_totalPageCapacity; everything else is owned by the streaming worker.
	mutable std::shared_mutex m_slabMutex;
	uint32_t   m_totalPageCapacity = 0;
	std::vector<Slab> m_slabs;
	struct PoolBuffer {
		std::shared_ptr<org::Buffer> buffer;
		uint64_t bytes = 0;
		uint64_t used = 0; // slabs are never given back, so they are placed one after the other
	};
	std::vector<PoolBuffer> m_buffers;
	std::vector<rhi::DescriptorSlot> m_descriptorSlots; // kMaxBuffers in a row; empty without a descriptor service
	std::vector<std::pair<uint32_t, uint32_t>> m_freePageIdRanges; // first ID and count, left by slabs that changed class
	std::array<std::vector<uint32_t>, kPageSizeClassCount> m_freePinnedPageIDs;
	std::vector<uint32_t> m_pageSlabIndex; // Slab of each page ID; guarded by m_slabMutex.

	// ResourceGroup tracking all pool buffers for render graph auto-invalidation.
	std::shared_ptr<org::ResourceGroup> m_slabResourceGroup;

	// Generation-bound upload function. Cleared when the streaming owner shuts down.
	PageUploadFn m_uploadFn;
	void UploadToPage(uint32_t globalPageID, uint32_t intraPageByteOffset, const void* data, size_t dataSize, const uint32_t* part);

	uint32_t PageToSlabIndexLocked(uint32_t globalPageID) const;
	uint64_t PageByteOffsetLocked(const Slab& slab, uint32_t globalPageID) const;

	// Room for a slab: the buffer and the offset in it. Adds a buffer when none has any; false when that is not possible.
	bool PlaceSlab(uint64_t byteSize, uint32_t& bufferIndex, uint64_t& byteOffset);
	bool AddBuffer(uint64_t minimumBytes);

	// `count` page IDs in a row that no slab has: a range left over, or new ones.
	std::pair<uint32_t, uint32_t> AcquirePageIds(uint32_t count);

	// Allocate a new slab. Streaming slabs are capped by numStreamingSlabs.
	bool AllocateNewSlab(SlabRole role, uint32_t pageSizeBytes, std::vector<uint32_t>* outPageIDs = nullptr);
};

} // namespace org::clod
