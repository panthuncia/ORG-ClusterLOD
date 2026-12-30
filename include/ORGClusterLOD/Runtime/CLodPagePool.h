#pragma once

#include <cstdint>
#include <array>
#include <atomic>
#include <bit>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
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
#include <ORGClusterLOD/Runtime/CLodPageClasses.h>
#include <ORGModuleServices/Memory/SlabPool.h>

namespace org::clod {

// Size-class page allocator in up to four large GPU buffers whose memory comes and goes in slabs (SlabPool).
//
// - The buffers are address ranges of up to 1 GiB, made at the start and without memory. Streaming pages are in the first ones, pinned
//   pages in the others. A page's **address** is 20 bits: its buffer and its offset there in 4 KiB steps (shaders:
//   clodPageAddress.hlsli). The buffers' views are next to each other in the descriptor heap, so an address gives the view without a
//   table. Address 0 is no page.
// - Each **slab** is a region of a buffer with memory of its own, and has pages of exactly one size class. Streaming slabs of small pages are
//   small. They share the buffers with the large ones, each of which is a run of units of the small size. A slab gets memory a few frames
//   before it is likely to be needed and gives it back once it holds no page. No page is handed out where there is no memory.
// - Pages are single eviction units; no runs of pages.
//
// The streaming worker owns it: every function that isn't marked otherwise is for that thread. What streaming keeps per page (state,
// owner, use) is its own; the pool keeps a count per slab, changed as pages come, go and cool, so nothing here visits the pages of a slab.
class PagePool {
public:
	static constexpr uint32_t kPageSizeClassCount = kPageClassCount;
	static constexpr uint32_t kMaxBuffers = 4u;
	static constexpr uint32_t kPageAddressBits = 20u;       // CLOD_PAGE_ADDRESS_BITS
	static constexpr uint32_t kPageAddressOffsetBits = 18u; // CLOD_PAGE_ADDRESS_OFFSET_BITS
	static constexpr uint32_t kPageAddressStepShift = 12u;  // CLOD_PAGE_ADDRESS_OFFSET_SHIFT
	static constexpr uint64_t kMaxBufferBytes = 1ull << (kPageAddressOffsetBits + kPageAddressStepShift);
	static constexpr uint32_t kNoPage = ~0u;

	// Whose slabs: pages that streaming may evict, or pages that stay.
	enum class Role : uint8_t { Streaming, Pinned };

	static constexpr uint32_t kAllClasses = (1u << kPageSizeClassCount) - 1u;
	static constexpr uint32_t PowersOfTwo(const std::array<uint32_t, kPageSizeClassCount>& pageSizes) {
		uint32_t classes = 0u;
		for (uint32_t c = 0u; c < kPageSizeClassCount; ++c) classes |= std::has_single_bit(pageSizes[c]) ? 1u << c : 0u;
		return classes;
	}

	struct Config {
		std::array<uint32_t, kPageSizeClassCount> pageSizes = kPageClassBytes; // ascending
		// The classes that pages of a role get, a bit each.
		std::array<uint32_t, 2> classes{ kAllClasses, kAllClasses };
		// The unit in which memory comes, goes and changes class. Small, because every class has slabs of its own.
		uint32_t slabSize = 16 * 1024 * 1024;
		// Streaming slabs of the classes up to largestSmallPage, which have few pages in use: a large one would stay mostly empty. slabSize is a
		// multiple of it. As large as slabSize, or more: all are large.
		uint32_t smallSlabSize = 4 * 1024 * 1024;
		uint32_t largestSmallPage = 48 * 1024;
		uint32_t pinnedSlabSize = 4 * 1024 * 1024;
		// Limits, not sizes. Together they take kMaxBuffers buffers of at most bufferBytes.
		uint64_t streamingBytes = 256ull << 20u;
		uint64_t pinnedBytes = 64ull << 20u;
		uint64_t bufferBytes = kMaxBufferBytes;
		// How long a class must have had a slab too many before that is given back, and how long a slab must have been empty: the frames
		// that may still read it.
		uint32_t settleTicks = 600;
		uint32_t quietTicks = 8;
		std::string debugName = "CLodPagePool";
		// For tests without a device: the memory of a buffer. Null: the device's.
		std::function<std::shared_ptr<org::SlabMemory>(const org::SlabBufferDesc&)> makeMemory;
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
	// Any thread: memory the slabs have, and what of it pages take. Without what is still on its way.
	uint64_t GetPinnedSlabBytes() const { return m_slabBytes[1].load(std::memory_order_relaxed); }
	uint64_t GetPinnedPageBytes() const { return m_pageBytes[1].load(std::memory_order_relaxed); }
	uint64_t GetGeneralSlabBytes() const { return m_slabBytes[0].load(std::memory_order_relaxed); }
	uint64_t GetGeneralPageBytes() const { return m_pageBytes[0].load(std::memory_order_relaxed); }

	// The worker's thread. For the process's memory shares: what the slabs take of the device, of that what is empty and on its way back, and the
	// pages that are cold.
	struct MemoryUse {
		uint64_t held = 0;
		uint64_t leaving = 0;
		uint64_t cold = 0;
	};
	const MemoryUse& GetMemoryUse() const { return m_memoryUse; }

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

	// Words of a page that is in: a root page's directory, for example. They land in the order of the uploads, between two frames.
	void UploadPageWords(uint32_t globalPageID, uint32_t byteOffset, std::span<const uint32_t> words) {
		UploadToPage(globalPageID, byteOffset, words.data(), words.size_bytes(), nullptr);
	}

	// Accessors

	// The buffers. They are all there from the start, at the same addresses for the pool's whole life.
	uint32_t GetBufferCount() const { return static_cast<uint32_t>(m_pools.size()); }
	std::shared_ptr<org::Buffer> GetBuffer(uint32_t bufferIndex) const;
	// The descriptor-heap index of the first buffer's raw view; the others follow it.
	// ClodFrameConstants::pagePoolDescriptorBase.
	uint32_t GetDescriptorBase() const { return m_descriptorSlots.empty() ? 0u : m_descriptorSlots.front().index; }
	// Any thread. Where a page is: its address, or its buffer and byte offset there. 0 and null for a page whose slab is gone.
	uint32_t GetPageAddress(uint32_t globalPageID) const;
	std::shared_ptr<org::Buffer> GetPageBuffer(uint32_t globalPageID) const;
	uint64_t GetPageByteOffset(uint32_t globalPageID) const;

	// Get the ResourceGroup tracking all pool buffers (for render graph declarations).
	std::shared_ptr<org::ResourceGroup> GetSlabResourceGroup() const { return m_slabResourceGroup; }

	// Page IDs are below this. It grows as slabs open; the IDs of a slab that went are given to another.
	uint32_t GetTotalPageCount() const;

	// Largest supported page size (legacy payload validation accessor).
	uint64_t GetPageSize() const { return m_config.pageSizes.back(); }
	uint32_t GetPageSize(uint32_t globalPageID) const;
	uint32_t GetPageSizeClassIndex(uint32_t globalPageID) const;
	// The class of a page with that many bytes. A table's answer, however many classes there are.
	uint32_t SelectPageSizeClassIndex(Role role, uint64_t payloadBytes) const;
	static constexpr uint32_t GetPageSizeClassCount() { return kPageSizeClassCount; }
	uint32_t GetClassPageSize(uint32_t classIndex) const { return m_config.pageSizes[classIndex]; }

	// A free page of an open slab, the lowest slab first, so that what is free gathers in the last ones. kNoPage: there is none now.
	uint32_t TakePage(Role role, uint32_t classIndex);
	// The page is free: nothing on the GPU reads it and nothing writes it, DirectStorage included.
	void GivePage(uint32_t page);
	// It was taken just now, and nothing was done with it.
	void GiveUnusedPage(uint32_t page);
	// Pages of this class were needed and there were none. The next Update asks for memory for them. To be said again until they come.
	void Want(Role role, uint32_t classIndex, uint64_t bytes) { m_demand[RoleIndex(role)][classIndex].wanted += bytes; }
	uint64_t GetWantedBytes() const {
		uint64_t bytes = 0u;
		for (const auto& classes : m_demand)
			for (const Demand& demand : classes) bytes += demand.wanted;
		return bytes;
	}
	// Whether a page is cold: taken, but its class would lose nothing without it. For the choice of a slab that changes class.
	void SetPageCold(uint32_t page, bool cold);
	bool IsPinned(uint32_t page) const;

	struct Tick {
		double seconds = 0.0; // since any fixed time
		// Uploads arrive in batches. Every one up to this has.
		uint64_t arrivedUploads = 0;
		// Streaming classes that get memory before they need it. Not one whose oldest pages could go instead.
		std::array<bool, kPageSizeClassCount> ahead{};
	};
	struct Changes {
		uint32_t newPages = 0; // free pages in slabs that opened
		// The addresses of the slabs that went, first and last.
		std::vector<std::pair<uint32_t, uint32_t>> gone;
	};
	// Once per tick of the streaming worker: slabs open, close and go. Its cost follows the slabs.
	const Changes& Update(const Tick& tick);
	// The batch that pages uploaded from now on go with.
	void SetUploadBatch(uint64_t batch) { m_uploadBatch = batch; }

	// Streaming may ask for more slabs of the class and expect to get them. At the limit there can be room for a small slab and none for a large one.
	bool CanGrow(uint32_t classIndex) const { return m_canGrow[classIndex]; }
	// Memory for the class is on its way.
	bool IsComing(Role role, uint32_t classIndex) const;
	// Some slab is on its way in or out.
	bool IsMemoryMoving() const;
	// The pool is at its limit: a slab of another class with a slab's worth of free or cold pages gives its memory to this one. The caller
	// evicts what is in it (LeavingSlab). For a class without a slab, any class that has two gives one. Small slabs in the place of a large one
	// can go together, one after the other. One move at a time. False: no class can, or one is under way.
	// With room for as many large slabs as there are classes, every class gets one: the others' only slabs are in fewer places than that.
	bool MoveSlabTo(uint32_t classIndex);
	struct LeavingSlab {
		uint32_t firstPage = 0;
		uint32_t pageCount = 0; // 0: none
		uint32_t number = 0;    // of the slabs that left so far
	};
	const LeavingSlab& Leaving() const { return m_leaving; }
	bool IsPageLeaving(uint32_t page) const { return page - m_leaving.firstPage < m_leaving.pageCount; }
	// For validation: the next streaming slab that has pages leaves, whatever its class has to spare.
	bool VacateNext();

	// The streaming owner is gone and with it all it had in the pool: every page is free.
	void Reset();

	struct ClassUse {
		uint32_t slabs = 0;
		uint32_t pages = 0;
		uint32_t used = 0;
		uint32_t cold = 0;
	};
	ClassUse GetClassUse(Role role, uint32_t classIndex) const;
	// A log line per buffer that has news. Seconds since any fixed time.
	void Report(double seconds);

	// Upload callback signature: (data, dataSize, target, dstOffset).
	using UploadFn = std::function<void(const void*, size_t, org::runtime::UploadTarget, size_t)>;

	// (data, dataSize, target, dstOffset, part). With a part, the bytes are a whole page as its file has it, and its owner word
	// (kPageOwnerByteOffset), which the file leaves 0, is written as *part in the same copy.
	using PageUploadFn = std::function<void(const void*, size_t, org::runtime::UploadTarget, size_t, const uint32_t* part)>;
	static constexpr uint32_t kPageOwnerByteOffset = 64u; // CLodPartPageHeader::owner

	// Install the generation-bound upload function used by UploadPage. It fails if no owner is installed.
	void SetUploadFunction(PageUploadFn fn) { m_uploadFn = std::move(fn); }

private:
	struct Slab {
		uint32_t pool = 0;       // m_pools
		uint32_t inPool = 0;     // its number there
		uint64_t byteOffset = 0; // of the slab in its buffer
		Role role = Role::Streaming;
		org::services::memory::SlabPool::State state = org::services::memory::SlabPool::State::None;
		uint32_t classIndex = 0;
		uint32_t firstPageID = 0;
		uint32_t pageCount = 0;      // 0: no memory
		uint32_t pageIdCapacity = 0; // IDs from firstPageID that are this slab's; pageCount of them are in use.
		uint32_t used = 0;           // pages taken
		uint32_t cold = 0;           // of those
		uint64_t lastUpload = 0;     // the newest batch that writes into it
		std::vector<uint32_t> free;  // the next one to take last
	};
	struct Pool {
		std::unique_ptr<org::services::memory::SlabPool> slabs;
		Role role = Role::Streaming;
		uint32_t firstSlab = 0; // m_slabs
	};
	struct Demand {
		uint64_t wanted = 0;               // since the last Update
		uint64_t taken = 0, takenBefore = 0; // in this stretch of time and in the one before
	};
	uint32_t SlabBytes(Role role, uint32_t classIndex) const {
		return role == Role::Pinned ? m_config.pinnedSlabSize : m_config.pageSizes[classIndex] <= m_config.largestSmallPage ? m_config.smallSlabSize : m_config.slabSize;
	}
	uint32_t UnitBytes(Role role) const { return role == Role::Pinned ? m_config.pinnedSlabSize : m_config.smallSlabSize; } // of the role's buffers
	// Whole pages: the rest of a slab is no room.
	uint64_t SlabCapacity(Role role, uint32_t classIndex) const {
		return SlabBytes(role, classIndex) / m_config.pageSizes[classIndex] * uint64_t{ m_config.pageSizes[classIndex] };
	}
	static constexpr size_t RoleIndex(Role role) { return static_cast<size_t>(role); }

	void MakePool(Role role, uint64_t bytes);
	void OpenSlab(uint32_t slabIndex, uint32_t classIndex);
	void CloseSlab(uint32_t slabIndex);
	void Refill(Slab& slab);
	void StartLeaving(uint32_t slabIndex, uint32_t targetClass);
	uint64_t RoomFor(Role role, uint32_t classIndex, const Tick& tick) const;
	void UpdateFigures();
	void UploadToPage(uint32_t globalPageID, uint32_t intraPageByteOffset, const void* data, size_t dataSize, const uint32_t* part);
	uint32_t PageToSlabIndexLocked(uint32_t globalPageID) const;
	uint64_t PageByteOffsetLocked(const Slab& slab, uint32_t globalPageID) const;
	// `count` page IDs in a row that no slab has: a range left over, or new ones.
	std::pair<uint32_t, uint32_t> AcquirePageIds(uint32_t count);

	Config m_config;
	std::array<std::vector<uint8_t>, 2> m_classOfSteps; // by role: of a page of so many 4 KiB steps, less one
	Traffic m_traffic;
	std::array<std::atomic<uint64_t>, 2> m_slabBytes{};
	std::array<std::atomic<uint64_t>, 2> m_pageBytes{};
	MemoryUse m_memoryUse;

	// The streaming worker opens and closes slabs while other threads (graph declaration, ray-tracing refresh) ask where a page is. Guards
	// where slabs are and which page IDs they have; the counts and free lists are the worker's.
	mutable std::shared_mutex m_slabMutex;
	uint32_t m_totalPageCapacity = 0;
	std::vector<Slab> m_slabs; // one for each unit of the buffers, fixed. A slab of several is at the first; the others have no state
	std::vector<uint32_t> m_pageSlabIndex;
	std::vector<Pool> m_pools; // one per buffer, fixed
	std::vector<rhi::DescriptorSlot> m_descriptorSlots; // kMaxBuffers in a row; empty without a descriptor service
	std::vector<std::pair<uint32_t, uint32_t>> m_freePageIdRanges; // first ID and count, left by slabs that went
	std::array<std::array<std::set<uint32_t>, kPageSizeClassCount>, 2> m_open; // open slabs with a free page
	std::array<std::array<Demand, kPageSizeClassCount>, 2> m_demand;
	std::array<std::array<bool, kPageSizeClassCount>, 2> m_classUsed{}; // had a page taken at the last Update
	double m_stretchStart = 0.0;
	std::array<bool, kPageSizeClassCount> m_canGrow = [] { std::array<bool, kPageSizeClassCount> all; all.fill(true); return all; }();
	uint64_t m_tick = 0;
	uint32_t m_leftSlabs = 0;
	LeavingSlab m_leaving;
	uint32_t m_leavingSlab = UINT32_MAX;
	// The class that gets the memory of the slab that leaves, until it has asked for it.
	uint32_t m_moveTarget = UINT32_MAX;
	std::vector<uint32_t> m_leavingNext; // slabs that leave after this one, to make room for one large slab
	std::array<uint64_t, kPageSizeClassCount> m_noDonorTick{}; // the last tick that found no slab for the class: looked for once a tick
	uint32_t m_nextVacated = 0;
	uint64_t m_uploadBatch = 0;
	Changes m_changes;

	// ResourceGroup tracking all pool buffers for render graph declarations.
	std::shared_ptr<org::ResourceGroup> m_slabResourceGroup;

	// Generation-bound upload function. Cleared when the streaming owner shuts down.
	PageUploadFn m_uploadFn;
};

} // namespace org::clod
