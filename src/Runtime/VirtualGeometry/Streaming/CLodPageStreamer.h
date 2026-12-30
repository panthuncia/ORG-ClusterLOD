#pragma once

// Loads, places and evicts the pages of parts. What follows from a page being in or not is CLodPageResidency's; here are the requests, the reads,
// the pages of the pool, and what the GPU is told:
//
//   contents and owner, in one upload batch  ->  the page's word in its part's directory, in a later one  ->  the GPU may read the page
//   word 0, in a batch                       ->  that batch has arrived, and some ticks later             ->  the pool's page is free
//
// A page's word is the only place that says where it is (a root page's is in CLod::RootPages). What else follows from it, the caller
// is told as a change (onChange).
//
// Nothing here visits all pages, groups or parts in a tick: the work follows requests, reads, reports of use and pages that come or go.

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodGeometryStorage.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>

#include "VirtualGeometry/Streaming/CLodPageResidency.h"

namespace org::clod {

class CLodStreamingTrace;

class CLodPageStreamer {
public:
	using Slot = CLodPageResidency::Slot;
	static constexpr Slot kNone = CLodPageResidency::kNone;
	static constexpr uint32_t kKeptPriority = UINT32_MAX;
	static constexpr uint32_t kMostFailures = 3u; // in a row, then the page is not asked for again

	enum class Published : uint8_t { Nothing, Usable, Unloadable };
	struct Change {
		uint32_t part = 0;
		uint32_t entry = 0; // the first of the pages that are only used together
		Published before = Published::Nothing, now = Published::Nothing;
		std::span<const uint32_t> addresses; // of a usable one's pages
		const CLodPartPages& pages;
	};
	// In the tick in which the GPU is told, before that batch is closed. Once a tick for a page at most.
	std::function<void(const Change&)> onChange;
	CLodStreamingTrace* trace = nullptr;
	bool sumPriorities = false; // of requests for the same page, instead of the highest

	void Attach(ICLodGeometryStorage* storage);
	bool IsAttached() const { return m_storage != nullptr && m_pool != nullptr; }
	// Forgets everything, and tells the storage and onChange that no page is there. The pool is reset: nothing on the GPU may read it any more.
	void Clear();

	// uploadBatch: the one that uploads go with from now on. arrivedBatch: it and all before it have, on the GPU. The frames' counts are the
	// host's (CLodFrameProgress), read after arrivedBatch: what a batch took away may be used by the frames submitted until it arrived and by the
	// one after them, which may be recorded already. Ticks say nothing of that: any number of them can fall into one frame.
	struct Tick {
		uint64_t number = 0;
		uint64_t uploadBatch = 1;
		uint64_t arrivedBatch = 0;
		uint64_t framesSubmitted = 0;
		uint64_t framesFinished = 0;
		uint32_t requestFrames = 10; // how many frames a page that is ready waits for room without a request
		uint32_t mostEvictions = 64; // that make room for requests
		// How long a page stays that nothing needs, and how fast such pages go then. Less and faster when memory is short.
		uint64_t idleMs = 60000;
		uint64_t idleBytesPerSecond = 128ull << 20u;
		double seconds = 0.0;
	};
	void BeginTick(const Tick& tick);

	// The parts, as the domain's events tell them.
	void AddPart(const CLodStreamedPart& part);
	void RemovePart(uint32_t part);
	// These parts and no others, and all stand-ins: for a snapshot instead of events.
	void SetParts(std::span<const CLodStreamedPart> parts, std::span<const CLodStreamingDomainSnapshot::Part> standIns);
	void NamePart(uint32_t standInPart) { m_standIns.try_emplace(standInPart); }
	// It may have been added before.
	void PartLoaded(uint32_t part, uint32_t priority);
	void PartFailed(uint32_t standInPart);
	// The part, there or a stand-in or neither, goes for good. Its number is named by no event until ICLodGeometryStorage::SetCLodPartGone.
	void ForgetPart(uint32_t part);
	// Loads the root page and the base at the lowest priority, if they are not in.
	void WantBase(uint32_t part) { RequestBase(part, 1u, 0u); }
	void SetBranches(uint32_t branches);
	uint32_t Branches() const { return m_branches; }
	// Early pages of the parts that were added: once all events of the tick are in.
	void RequestEarlyPages();

	// page: CLodPackEntryName. What it waits for is requested too, before it. How many loads that began.
	uint32_t Request(uint32_t page, uint32_t priority, uint64_t decodedNs = 0);
	// The GPU began or stopped to use what is at this address of the pool.
	void SetUsed(uint32_t address, bool used);
	// Nothing is known of what the GPU uses; it will say all of it again.
	void ForgetUse();

	// Slabs come and go; pages of a slab that goes are evicted.
	void MoveSlabs();
	// Pages that were idle for Tick::idleMs go, the longest idle first, also when there is room: their slabs become empty and give back their memory.
	void LetIdleGo();
	// There are more of them than LetIdleGo let go so far.
	bool HasIdleToLetGo() const { return m_idleLeft; }
	// Takes what was read, and gives it pages as far as there are any.
	void TakeReads();
	// Starts reads, the highest priority first: of what is always kept, and up to `budget` others.
	void StartReads(uint32_t budget);
	// Within the last 10 s a load found no page though the pool could not grow and all that is cold had gone. What is only nice to have in is
	// better not in use then: use holds a page against any load.
	bool IsShortOfPages() const { return NowMs() < m_shortUntilMs; }
	// Tells the GPU, and onChange, what this tick changed.
	void Publish();

	const CLodPageResidency& Residency() const { return m_residency; }
	// The first page, of those that are only used together, for a page's name; kNone when its part is not there.
	Slot Find(uint32_t page) const;
	bool IsPublished(uint32_t page) const;
	// What the page waits for that is not published, each after its own, and it itself, by name.
	void AppendUnpublished(uint32_t page, std::vector<uint32_t>& out);
	bool IsUnloadable(uint32_t page);
	// For the trace: the batch is on its way to the GPU.
	void NoteSubmitted(uint64_t batch);

	struct Figures {
		uint32_t queued = 0, reading = 0, ready = 0, uploading = 0; // loads
		uint32_t usablePages = 0;
		uint32_t retiringPages = 0;
		uint64_t readyBytes = 0;
		uint64_t usedPages = 0;
	};
	Figures GetFigures() const;
	uint64_t StreamedBytes() const { return m_streamedBytes; }

	// Visits everything, for tests and validation: the first thing that does not agree.
	std::string FindError() const;
	template <class Visit>
	void ForEachPart(const Visit& visit) const {
		for (const auto& [number, part] : m_parts) {
			if (!part.leaving) visit(number, part.info);
		}
	}
	// For tests: the part whose page is there; ~0 for none.
	uint32_t PartAt(uint32_t address) const { return m_slotOfAddress[address] == kNone ? ~0u : m_residency.PartOf(m_slotOfAddress[address]); }
	// Whether a page is in one of these ranges of addresses (first and last): of a slab that went.
	uint32_t CountPagesIn(std::span<const std::pair<uint32_t, uint32_t>> addresses) const;
	const std::vector<std::pair<uint32_t, uint32_t>>& GoneSlabs() const { return m_goneSlabs; } // since the last MoveSlabs
	std::string Describe(uint32_t page) const;
	// For tests: no part, no number that waits, no load.
	bool HasNothing() const { return m_parts.empty() && m_standIns.empty() && m_queue.empty() && m_ready.empty() && m_uploading.empty() && m_retiring.empty(); }
	// Of every page that the GPU can find. For tests: it visits them all.
	std::set<uint32_t> PublishedAddresses() const;

private:
	enum class Step : uint8_t { None, Queued, Reading, Ready, Uploading };
	struct Page {
		uint32_t poolPage = PagePool::kNoPage; // of the page itself, not of its set
		uint32_t word = 0;                     // in the directory, as the GPU has it or will with this batch
		uint64_t evictedMs = 0;                // when it last went
		uint64_t missedTick = 0;               // when there was last no room for it, or for what it waits for
		// Of the first page of a set, for all of it:
		Step step = Step::None;
		Published published = Published::Nothing;
		bool changed = false; // in m_changed
		bool pinned = false;  // its pages are in pinned storage
		uint8_t failures = 0;
		uint32_t priority = 0;
		uint32_t load = 0;    // counts the loads, so that one that was given up is not taken for the next
		uint64_t batch = 0;   // that its contents went with
		uint64_t lastRequest = 0;      // the tick
		uint64_t lastRequestFrame = 0; // the frames submitted then
		uint32_t lastPriority = 0;    // the highest it was asked for with in that tick, and what it waits for with it
		uint32_t directoryOffset = 0; // a root page's
	};
	// How long a page is idle is a matter of time: how often ticks come depends on the frame rate and on what else runs.
	uint64_t NowMs() const { return static_cast<uint64_t>(m_tick.seconds * 1000.0); }
	struct Part {
		CLodStreamedPart info;
		uint32_t reading = 0;
		bool leaving = false; // goes once its reads have ended: they may still write
		std::optional<CLodStreamedPart> next; // what comes in its place then
		bool forgotten = false;               // its number is free then
		// ICLodGeometryStorage::SetCLodPartBaseIn
		uint64_t baseBatch = 0; // that a page of the base was last published with
		bool baseNoted = false; // in m_basesNoted
		bool baseTold = false;  // that it is in
	};
	struct StandIn {
		bool loaded = false;
		bool failed = false;
	};
	struct Uploading {
		Slot slot = kNone;
		uint32_t load = 0;
		uint64_t batch = 0;
	};
	struct Retiring {
		uint32_t poolPage = PagePool::kNoPage; // none: the number of a part that was forgotten
		uint64_t batch = 0;
		std::optional<uint64_t> lastFrame; // that may use it, known once the batch has arrived
		uint32_t part = 0;
	};
	using QueueKey = std::pair<uint32_t, Slot>; // the highest priority first
	static QueueKey KeyOf(uint32_t priority, Slot slot) { return { UINT32_MAX - priority, slot }; }

	uint32_t NameOf(Slot slot) const { return CLodPackEntryName(m_residency.EntryOf(slot), m_residency.PartOf(slot)); }
	uint32_t SetCount(Slot slot) const { return m_residency.PageOf(slot).setCount; }
	Slot FirstOf(Slot page) const { return page - m_residency.PageOf(page).setPlace; }

	void Enter(const CLodStreamedPart& part);
	void Leave(uint32_t part);
	void FinishLeaving(uint32_t part);
	void RetireNumber(uint32_t part);
	void NoteBase(uint32_t part);
	bool IsBasePublished(uint32_t part) const;
	void TellBases();
	void KeepBase(uint32_t part, bool keep);
	uint32_t RequestBase(uint32_t part, uint32_t priority, uint64_t decodedNs);
	uint32_t RequestPage(uint32_t page, uint32_t priority, uint64_t decodedNs);
	bool Load(Slot slot, uint32_t priority, uint64_t decodedNs);
	void GiveUp(Slot slot);
	void Failed(Slot slot);
	bool Place(Slot slot);
	bool TakePages(Slot slot, std::vector<uint32_t>& pages);
	uint32_t TakeStreamingPage(uint32_t sizeClass, bool& tooSmall);
	uint32_t EvictIdle(uint32_t sizeClass, uint64_t idleMs, bool& budgetSpent);
	uint64_t Evict(Slot slot); // bytes of the pool's pages that went
	void TakePoolPage(Slot page, uint32_t poolPage);
	void Retire(Slot slot, uint64_t batch);
	void FreePage(uint32_t poolPage);
	void Arrived();
	void MarkChanged(Slot slot);
	void PublishSlot(Slot slot, Published now);
	void WriteWords();

	ICLodGeometryStorage* m_storage = nullptr;
	PagePool* m_pool = nullptr;
	CLodPageResidency m_residency;
	Tick m_tick;
	uint32_t m_branches = 3u;

	std::unordered_map<uint32_t, Part> m_parts;
	std::unordered_map<uint32_t, StandIn> m_standIns;
	std::vector<uint32_t> m_basesNoted; // parts whose base came, went, or is to be told of anew
	std::vector<CLodStreamedPart::EarlyPage> m_earlyPages;
	std::vector<Page> m_pages; // by slot
	std::set<QueueKey> m_queue;     // loads whose read has not started
	std::vector<Slot> m_missingKept; // kept, absent, and not queued
	std::unordered_map<Slot, CLodPageReadCompletion> m_ready; // read, and without pages of the pool
	uint64_t m_readyBytes = 0;
	std::deque<Uploading> m_uploading; // by batch
	std::deque<Retiring> m_retiring;   // by batch
	uint32_t m_retiringNumbers = 0;    // of m_retiring
	std::array<uint32_t, PagePool::kPageSizeClassCount> m_retiringPages{}; // streaming pages on their way to being free
	std::array<uint32_t, PagePool::kPageSizeClassCount> m_missedPages{};   // that this tick's loads did not get
	uint32_t m_evictions = 0; // of this tick, to make room
	uint64_t m_shortUntilMs = 0;
	int64_t m_idleBytes = 0;  // that LetIdleGo may evict now. Below 0 after one that took much with it
	double m_idleBytesAt = 0.0;
	bool m_idleLeft = false;
	std::array<uint64_t, 60> m_recentTicksMs{}; // when each of the last ticks was, by its number
	uint32_t m_reading = 0;
	uint32_t m_uploads = 0;

	std::vector<Slot> m_slotOfPoolPage;
	std::vector<Slot> m_slotOfAddress; // of every address a page can have
	std::vector<bool> m_usedAddress;
	std::vector<uint32_t> m_usedAddresses; // may name some that are not used any more
	uint64_t m_usedCount = 0;

	uint32_t m_leavingNumber = 0, m_leavingCursor = 0; // PagePool::Leaving
	std::vector<Slot> m_leavingArrivals;               // of that slab, came in since the cursor came by
	std::vector<std::pair<uint32_t, uint32_t>> m_goneSlabs;

	std::vector<Slot> m_changed;
	struct Word {
		uint32_t part = 0, entry = 0, value = 0;
		Slot slot = kNone;
	};
	std::vector<Word> m_words;
	uint64_t m_streamedBytes = 0;
	std::vector<Slot> m_missingScratch, m_goneScratch;
	std::vector<uint32_t> m_pagesScratch;
};

} // namespace org::clod
