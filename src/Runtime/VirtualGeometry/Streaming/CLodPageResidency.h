#pragma once

// Which pages of which parts are in, as plain CPU state: no device, no files. The streaming system tells it what happened to a page; it says what
// follows from that for others.
//
// Its rules (BasicRenderer docs/clod-unified-parts-plan.md, section 3.1):
//   - A page is usable when its own content is in and everything it waits for is usable. All of that is in its own part.
//   - A page goes only after the pages that wait for it.
//   - A page that is in use, wanted or being loaded holds what it waits for: none of it is idle.
// Pages that are only of use together (CLodPartPages::Page::setCount) are one page here, named by the first.
//
// Every call costs what it changes: nothing here visits all pages, or all parts.

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodPageClasses.h>
#include <ORGClusterLOD/Runtime/CLodPartPages.h>

namespace org::clod {

class CLodPageResidency {
public:
	// A page's index here: dense over the parts that are there, and reused after a part went. Streaming keeps its own state by it.
	using Slot = uint32_t;
	static constexpr Slot kNone = 0xFFFFFFFFu;
	static constexpr uint32_t kSizeClasses = kPageClassCount;
	static constexpr uint8_t kNoClass = 0xFFu;   // of a page that is never idle (pinned storage), or has no place

	enum class State : uint8_t { Absent, Loading, In, Usable };
	enum class ChangeKind : uint8_t { Usable, NotUsable, Unloadable };
	struct Change {
		Slot slot = kNone;
		ChangeKind kind = ChangeKind::Usable;
	};

	// Told of each page of a set when it has been idle for coldAfter, in the unit of every now here, and when it stops being so.
	std::function<void(Slot page, bool cold)> onCold;
	uint64_t coldAfter = 60u;

	// branches: the CLOD_BRANCH_* that views take. A page of a forked part waits for what it refines from in the voxel branch while that is taken.
	void AddPart(uint32_t part, std::shared_ptr<const CLodPartPages> pages, uint32_t branches);
	// The branches that views take changed. What is in stays in, but may no longer be usable, and the other way round; both are changes.
	void SetBranches(uint32_t part, uint32_t branches, uint64_t now);
	// None of its pages may be loading; those that are in are forgotten without a change.
	void RemovePart(uint32_t part);
	bool HasPart(uint32_t part) const { return m_parts.contains(part); }
	const CLodPartPages* PagesOf(uint32_t part) const;
	uint32_t SlotEnd() const { return static_cast<uint32_t>(m_slots.size()); }

	// The page of an entry; kNone without its part, or without that entry.
	Slot Find(uint32_t part, uint32_t entry) const;
	uint32_t PartOf(Slot slot) const { return m_owners[m_slots[slot].owner].part; }
	uint32_t EntryOf(Slot slot) const { return slot - m_owners[m_slots[slot].owner].firstSlot; }
	const CLodPartPages& PagesOfSlot(Slot slot) const { return *m_owners[m_slots[slot].owner].pages; }
	const CLodPartPages::Page& PageOf(Slot slot) const { return PagesOfSlot(slot).pages[EntryOf(slot)]; }
	bool IsPage(Slot slot) const { return slot < m_slots.size() && m_slots[slot].owner != kNone; }

	State StateOf(Slot slot) const { return m_slots[slot].state; }
	bool IsUsable(Slot slot) const { return m_slots[slot].state == State::Usable; }
	bool IsIn(Slot slot) const { return m_slots[slot].state >= State::In; }
	bool IsHeld(Slot slot) const { return m_slots[slot].holds != 0u; }
	bool IsUsed(Slot slot) const { return m_slots[slot].uses != 0u; }
	bool IsKept(Slot slot) const { return m_slots[slot].kept; }
	uint64_t IdleSince(Slot slot) const { return m_slots[slot].idleSince; }

	void BeginLoad(Slot slot, uint64_t now);
	void CancelLoad(Slot slot, uint64_t now);
	// sizeClasses: of each page of the set, kNoClass in pinned storage.
	void Arrive(Slot slot, std::span<const uint8_t> sizeClasses, uint64_t now);
	// The page and all that wait for it, those first, are absent now; appended to gone in that order. Loads under way go on.
	void Evict(Slot slot, uint64_t now, std::vector<Slot>& gone);

	// One more or one less of a set's pages is in use by the GPU.
	void AddUse(Slot slot, uint64_t now);
	void RemoveUse(Slot slot, uint64_t now);
	// Held whether it is in or not, as the base of a part that is drawn.
	void Keep(Slot slot, bool keep, uint64_t now);

	// What a page waits for that is absent or being loaded, each after its own; the page itself is not in it.
	void AppendMissingDependencies(Slot slot, std::vector<Slot>& out) {
		AppendMissingDependencies(slot, out, [](Slot) { return false; });
	}
	// Neither those for which known(slot) is true, nor what only they wait for.
	template <class Known>
	void AppendMissingDependencies(Slot slot, std::vector<Slot>& out, Known&& known) {
		++m_walk;
		WalkMissing(slot, out, known);
	}
	// Directly, a base as its pages. A base that is usable is left out.
	template <class Visit>
	void ForEachDependency(Slot slot, Visit&& visit) const {
		VisitDependencies(slot, [&](Slot on) {
			if (!IsBaseSlot(on)) visit(on);
			else if (!IsUsable(on)) ForEachBasePage(on, visit);
		});
	}

	// The page can never be loaded, nor what waits for it. False when that was known.
	bool SetUnloadable(Slot slot);
	void ClearUnloadable(Slot slot);
	// Whether it, or something it waits for, can never be loaded. Says so once per page as a change.
	bool IsUnloadable(Slot slot);
	bool IsKnownUnloadable(Slot slot) const { return m_slots[slot].unloadableTold; } // told as a change

	// Idle pages of a size class, the longest idle first: pages of sets by themselves. Evicting one also evicts what waits for it, which is as idle.
	Slot OldestIdle(uint32_t sizeClass) const { return m_idle[sizeClass].first; }
	Slot NextIdle(Slot page) const { return m_slots[page].next; }
	uint32_t IdleCount(uint32_t sizeClass) const { return m_idle[sizeClass].count; }
	// Reports pages that have become cold since the last call.
	void AdvanceCold(uint64_t now);

	// What became usable or not since the list was last cleared, in order.
	std::vector<Change>& Changes() { return m_changes; }

	uint32_t UsablePages() const { return m_usablePages; }
	uint32_t HeldPages() const { return m_heldPages; }

	// Recomputes everything from the states and the parts' lists, and says what does not agree. For tests and validation: visits every page.
	std::string FindError() const;

private:
	struct SlotState {
		uint32_t owner = kNone;   // m_owners; kNone: not a page of a part now
		uint32_t missing = 0;     // of a page that is in: what it waits for that is not usable
		uint32_t holds = 0;       // by its own use, keep and load, and by each held page that waits for it
		uint32_t walk = 0;        // the last that came by (m_walk)
		uint32_t loadable = 0;    // m_loadability when nothing kept it from being loaded
		uint16_t uses = 0;        // of its set, by the GPU
		State state = State::Absent;
		uint8_t sizeClass = kNoClass;
		bool kept = false;
		bool unloadable = false;      // itself
		bool unloadableTold = false;  // a change said so
		bool listed = false;          // idle
		bool cold = false;
		uint64_t idleSince = 0;
		Slot previous = kNone, next = kNone;
	};
	struct Owner {
		uint32_t part = 0;
		Slot firstSlot = 0;
		uint32_t branches = 3u;
		std::shared_ptr<const CLodPartPages> pages; // null: free
	};
	struct IdleList {
		Slot first = kNone, last = kNone;
		Slot firstWarm = kNone; // those before it are cold
		uint32_t count = 0;
	};

	// After a part's entries, a slot for the base of each branch: it has no content, and waits for all pages of that base, so that the pages above it
	// have one thing to wait for.
	static constexpr uint32_t kBaseSlots = 2u;
	bool IsBaseSlot(Slot slot) const { return EntryOf(slot) >= PagesOfSlot(slot).EntryCount(); }
	Slot BaseSlot(const Owner& owner, uint32_t branch) const { return owner.firstSlot + owner.pages->EntryCount() + (branch >> 1u); }
	static uint32_t Follows(const Owner& owner, uint32_t entry);
	template <class Visit>
	void ForEachBasePage(Slot base, Visit&& visit) const {
		const Owner& owner = m_owners[m_slots[base].owner];
		const uint32_t branch = 1u << (EntryOf(base) - owner.pages->EntryCount());
		visit(owner.firstSlot);
		for (const uint32_t entry : owner.pages->baseEntries) {
			if ((owner.pages->pages[entry].baseBranches & branch) != 0u) visit(owner.firstSlot + entry);
		}
	}
	// Each page once: there can be more ways to a page than can be counted.
	template <class Known>
	void WalkMissing(Slot slot, std::vector<Slot>& out, Known&& known) {
		ForEachDependency(slot, [&](Slot on) {
			// What is usable waits for nothing that is missing.
			if (m_slots[on].walk == m_walk || IsUsable(on) || known(on)) return;
			m_slots[on].walk = m_walk;
			WalkMissing(on, out, known);
			if (!IsIn(on)) out.push_back(on);
		});
	}
	template <class Visit>
	void VisitDependencies(Slot slot, Visit&& visit) const;
	template <class Visit>
	void VisitDependents(Slot slot, Visit&& visit) const;

	void AddHold(Slot slot, uint64_t now);
	void RemoveHold(Slot slot, uint64_t now);
	void List(Slot slot);
	void Unlist(Slot slot);
	void SetCold(Slot page, bool cold);
	void BecomeUsable(Slot slot);
	void StopBeingIn(Slot slot, uint64_t now, std::vector<Slot>& gone);
	Slot TakeSlots(uint32_t count);
	void GiveSlots(Slot first, uint32_t count);

	std::vector<SlotState> m_slots;
	std::vector<Owner> m_owners;
	std::vector<uint32_t> m_freeOwners;
	std::unordered_map<uint32_t, uint32_t> m_parts; // m_owners by part
	std::map<Slot, uint32_t> m_freeSlots;           // counts by first, never two in a row
	std::array<IdleList, kSizeClasses> m_idle;
	std::vector<Change> m_changes;
	std::vector<Slot> m_ready; // BecomeUsable's
	uint32_t m_walk = 0;
	uint32_t m_loadability = 1; // counts what can make a page unloadable that was not
	uint32_t m_usablePages = 0;
	uint32_t m_heldPages = 0;
};

template <class Visit>
void CLodPageResidency::VisitDependencies(Slot slot, Visit&& visit) const {
	const Owner& owner = m_owners[m_slots[slot].owner];
	const uint32_t entry = slot - owner.firstSlot;
	if (entry == 0u) return;
	if (entry >= owner.pages->EntryCount()) {
		ForEachBasePage(slot, visit);
		return;
	}
	const uint32_t branch = Follows(owner, entry);
	if ((owner.pages->pages[entry].baseBranches & branch) != 0u) {
		visit(owner.firstSlot);
		return;
	}
	visit(BaseSlot(owner, branch));
	for (const uint32_t word : owner.pages->Dependencies(entry)) {
		if ((CLodCache::PartDependencyBranches(word) & branch) != 0u) visit(owner.firstSlot + CLodCache::PartDependencyEntry(word));
	}
}

} // namespace org::clod
