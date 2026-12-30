#include "VirtualGeometry/Streaming/CLodPageResidency.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <string>

namespace org::clod {

const CLodPartPages* CLodPageResidency::PagesOf(uint32_t part) const {
	const auto found = m_parts.find(part);
	return found != m_parts.end() ? m_owners[found->second].pages.get() : nullptr;
}

CLodPageResidency::Slot CLodPageResidency::Find(uint32_t part, uint32_t entry) const {
	const auto found = m_parts.find(part);
	if (found == m_parts.end()) return kNone;
	const Owner& owner = m_owners[found->second];
	return entry < owner.pages->EntryCount() ? owner.firstSlot + owner.pages->First(entry) : kNone;
}

CLodPageResidency::Slot CLodPageResidency::TakeSlots(uint32_t count) {
	for (auto range = m_freeSlots.begin(); range != m_freeSlots.end(); ++range) {
		if (range->second < count) continue;
		const auto [first, free] = *range;
		m_freeSlots.erase(range);
		if (free > count) m_freeSlots.emplace(first + count, free - count);
		return first;
	}
	const Slot first = static_cast<Slot>(m_slots.size());
	m_slots.resize(m_slots.size() + count);
	return first;
}

void CLodPageResidency::GiveSlots(Slot first, uint32_t count) {
	auto after = m_freeSlots.lower_bound(first);
	if (after != m_freeSlots.end() && after->first == first + count) {
		count += after->second;
		after = m_freeSlots.erase(after);
	}
	if (after != m_freeSlots.begin()) {
		if (const auto before = std::prev(after); before->first + before->second == first) {
			before->second += count;
			return;
		}
	}
	m_freeSlots.emplace(first, count);
}

void CLodPageResidency::AddPart(uint32_t part, std::shared_ptr<const CLodPartPages> pages, uint32_t branches) {
	if (HasPart(part)) RemovePart(part);
	uint32_t number;
	if (m_freeOwners.empty()) {
		number = static_cast<uint32_t>(m_owners.size());
		m_owners.emplace_back();
	} else {
		number = m_freeOwners.back();
		m_freeOwners.pop_back();
	}
	const uint32_t count = pages->EntryCount() + kBaseSlots;
	Owner& owner = m_owners[number];
	owner = { .part = part, .firstSlot = TakeSlots(count), .branches = branches, .pages = std::move(pages) };
	m_parts.emplace(part, number);
	for (Slot slot = owner.firstSlot; slot < owner.firstSlot + count; ++slot) m_slots[slot] = { .owner = number };
	for (uint32_t branch = 1u; branch <= 2u; branch <<= 1u) {
		SlotState& base = m_slots[BaseSlot(owner, branch)];
		base.state = State::In;
		ForEachBasePage(BaseSlot(owner, branch), [&](Slot) { ++base.missing; });
	}
}

void CLodPageResidency::RemovePart(uint32_t part) {
	const auto found = m_parts.find(part);
	if (found == m_parts.end()) return;
	Owner& owner = m_owners[found->second];
	const uint32_t count = owner.pages->EntryCount() + kBaseSlots;
	for (Slot slot = owner.firstSlot; slot < owner.firstSlot + count; ++slot) {
		if (m_slots[slot].listed) Unlist(slot);
		const bool page = !IsBaseSlot(slot);
		if (page && m_slots[slot].holds != 0u) --m_heldPages;
		if (page && m_slots[slot].state == State::Usable) --m_usablePages;
	}
	// The slots may name another part by the time someone reads the changes.
	std::erase_if(m_changes, [&](const Change& change) { return change.slot - owner.firstSlot < count; });
	for (Slot slot = owner.firstSlot; slot < owner.firstSlot + count; ++slot) m_slots[slot] = {};
	GiveSlots(owner.firstSlot, count);
	owner = {};
	m_freeOwners.push_back(found->second);
	m_parts.erase(found);
}

void CLodPageResidency::SetBranches(uint32_t part, uint32_t branches, uint64_t now) {
	const auto found = m_parts.find(part);
	if (found == m_parts.end()) return;
	Owner& owner = m_owners[found->second];
	if (owner.branches == branches) return;
	++m_loadability;
	if (!owner.pages->forked) {
		owner.branches = branches;
		return;
	}
	// Every hold is on what a page waited for: all go, and come back on what it waits for now.
	struct Before {
		Slot slot = kNone;
		State state = State::Absent;
		uint16_t uses = 0;
		bool kept = false;
	};
	std::vector<Before> pages;
	for (Slot slot = owner.firstSlot; slot < owner.firstSlot + owner.pages->EntryCount(); ++slot) {
		SlotState& state = m_slots[slot];
		if (state.state == State::Absent && !state.kept) continue;
		pages.push_back({ slot, state.state, std::exchange(state.uses, uint16_t{ 0 }), std::exchange(state.kept, false) });
		const uint32_t holds = (pages.back().uses != 0u ? 1u : 0u) + (pages.back().kept ? 1u : 0u) + (state.state == State::Loading ? 1u : 0u);
		for (uint32_t hold = 0; hold < holds; ++hold) RemoveHold(slot, now);
	}
	for (const Before& page : pages) {
		if (m_slots[page.slot].listed) Unlist(page.slot);
		if (page.state == State::Usable) {
			--m_usablePages;
			m_changes.push_back({ page.slot, ChangeKind::NotUsable });
		}
		m_slots[page.slot].state = State::Absent;
	}
	owner.branches = branches;
	for (uint32_t branch = 1u; branch <= 2u; branch <<= 1u) {
		SlotState& base = m_slots[BaseSlot(owner, branch)];
		base.state = State::In;
		base.missing = 0u;
		ForEachBasePage(BaseSlot(owner, branch), [&](Slot) { ++base.missing; });
	}
	std::vector<uint8_t> classes;
	for (const Before& page : pages) {
		if (page.state != State::Absent) BeginLoad(page.slot, now);
		if (page.state >= State::In) {
			classes.clear();
			for (Slot each = page.slot; each < page.slot + PageOf(page.slot).setCount; ++each) classes.push_back(m_slots[each].sizeClass);
			Arrive(page.slot, classes, now);
		}
		if (page.kept) Keep(page.slot, true, now);
		if (page.uses != 0u) {
			m_slots[page.slot].uses = page.uses;
			AddHold(page.slot, now);
		}
	}
}

// The branch whose coarser pages a page waits for. A page that only the other branch draws waits for that one's.
uint32_t CLodPageResidency::Follows(const Owner& owner, uint32_t entry) {
	if (!owner.pages->forked) return CLOD_BRANCH_TRIANGLE;
	const uint32_t taken = (owner.branches & CLOD_BRANCH_VOXEL) != 0u ? CLOD_BRANCH_VOXEL : CLOD_BRANCH_TRIANGLE;
	const uint32_t own = owner.pages->pages[entry].branches;
	return (own & taken) != 0u ? taken : own;
}

template <class Visit>
void CLodPageResidency::VisitDependents(Slot slot, Visit&& visit) const {
	const Owner& owner = m_owners[m_slots[slot].owner];
	const CLodPartPages& part = *owner.pages;
	const uint32_t entry = slot - owner.firstSlot;
	if (entry >= part.EntryCount()) {
		const uint32_t branch = 1u << (entry - part.EntryCount());
		for (uint32_t other = part.pages[0].setCount; other < part.EntryCount(); other += part.pages[other].setCount) {
			if (Follows(owner, other) == branch && (part.pages[other].baseBranches & branch) == 0u) visit(owner.firstSlot + other);
		}
		return;
	}
	for (uint32_t branch = 1u; branch <= 2u; branch <<= 1u) {
		if (entry == 0u || (part.pages[entry].baseBranches & branch) != 0u) visit(BaseSlot(owner, branch));
	}
	if (entry == 0u) {
		for (const uint32_t base : part.baseEntries) {
			if ((part.pages[base].baseBranches & Follows(owner, base)) != 0u) visit(owner.firstSlot + base);
		}
		return;
	}
	for (const uint32_t word : part.Dependents(entry)) {
		const uint32_t other = CLodCache::PartDependencyEntry(word), branch = Follows(owner, other);
		if ((CLodCache::PartDependencyBranches(word) & branch) != 0u && (part.pages[other].baseBranches & branch) == 0u) visit(owner.firstSlot + other);
	}
}

void CLodPageResidency::AddHold(Slot slot, uint64_t now) {
	SlotState& state = m_slots[slot];
	if (state.holds++ != 0u) return;
	if (state.listed) Unlist(slot);
	if (!IsBaseSlot(slot)) ++m_heldPages;
	VisitDependencies(slot, [&](Slot on) { AddHold(on, now); });
}

void CLodPageResidency::RemoveHold(Slot slot, uint64_t now) {
	SlotState& state = m_slots[slot];
	if (--state.holds != 0u) return;
	state.idleSince = now;
	if (!IsBaseSlot(slot)) {
		--m_heldPages;
		if (IsIn(slot)) List(slot); // before what it waits for: the finer page is to go first
	}
	VisitDependencies(slot, [&](Slot on) { RemoveHold(on, now); });
}

// All of the set's pages, each in the list of its size. Times never go back, so the lists stay in order.
void CLodPageResidency::List(Slot slot) {
	const uint32_t count = PageOf(slot).setCount;
	for (Slot page = slot; page < slot + count; ++page) {
		SlotState& state = m_slots[page];
		if (state.sizeClass == kNoClass) continue;
		IdleList& list = m_idle[state.sizeClass];
		state.listed = true;
		state.idleSince = m_slots[slot].idleSince;
		state.previous = list.last;
		state.next = kNone;
		(list.last != kNone ? m_slots[list.last].next : list.first) = page;
		list.last = page;
		if (list.firstWarm == kNone) list.firstWarm = page;
		++list.count;
	}
	m_slots[slot].listed = true; // also when only a later page of the set is in a list
}

void CLodPageResidency::Unlist(Slot slot) {
	const uint32_t count = PageOf(slot).setCount;
	for (Slot page = slot; page < slot + count; ++page) {
		SlotState& state = m_slots[page];
		const bool listed = std::exchange(state.listed, false);
		if (!listed || state.sizeClass == kNoClass) continue;
		IdleList& list = m_idle[state.sizeClass];
		if (list.firstWarm == page) list.firstWarm = state.next;
		(state.previous != kNone ? m_slots[state.previous].next : list.first) = state.next;
		(state.next != kNone ? m_slots[state.next].previous : list.last) = state.previous;
		state.previous = state.next = kNone;
		--list.count;
		if (state.cold) SetCold(page, false);
	}
}

void CLodPageResidency::SetCold(Slot page, bool cold) {
	m_slots[page].cold = cold;
	if (onCold) onCold(page, cold);
}

void CLodPageResidency::AdvanceCold(uint64_t now) {
	for (IdleList& list : m_idle) {
		while (list.firstWarm != kNone && now >= m_slots[list.firstWarm].idleSince + coldAfter) {
			const Slot page = list.firstWarm;
			list.firstWarm = m_slots[page].next;
			SetCold(page, true);
		}
	}
}

void CLodPageResidency::BeginLoad(Slot slot, uint64_t now) {
	if (m_slots[slot].state != State::Absent) return;
	m_slots[slot].state = State::Loading;
	AddHold(slot, now);
}

void CLodPageResidency::CancelLoad(Slot slot, uint64_t now) {
	if (m_slots[slot].state != State::Loading) return;
	m_slots[slot].state = State::Absent;
	RemoveHold(slot, now);
}

void CLodPageResidency::Arrive(Slot slot, std::span<const uint8_t> sizeClasses, uint64_t now) {
	SlotState& state = m_slots[slot];
	if (state.state != State::Loading) return;
	for (size_t page = 0; page < sizeClasses.size(); ++page) m_slots[slot + page].sizeClass = sizeClasses[page];
	state.state = State::In;
	state.missing = 0u;
	VisitDependencies(slot, [&](Slot on) { state.missing += IsUsable(on) ? 0u : 1u; });
	RemoveHold(slot, now);
	if (state.missing == 0u) BecomeUsable(slot);
}

void CLodPageResidency::BecomeUsable(Slot slot) {
	m_ready.assign(1u, slot);
	while (!m_ready.empty()) {
		const Slot ready = m_ready.back();
		m_ready.pop_back();
		m_slots[ready].state = State::Usable;
		if (!IsBaseSlot(ready)) {
			++m_usablePages;
			m_changes.push_back({ ready, ChangeKind::Usable });
		}
		VisitDependents(ready, [&](Slot waiting) {
			if (m_slots[waiting].state == State::In && --m_slots[waiting].missing == 0u) m_ready.push_back(waiting);
		});
	}
}

void CLodPageResidency::Evict(Slot slot, uint64_t now, std::vector<Slot>& gone) {
	if (IsIn(slot)) StopBeingIn(slot, now, gone);
}

void CLodPageResidency::StopBeingIn(Slot slot, uint64_t now, std::vector<Slot>& gone) {
	// What waits for it goes first. A page that is in, but waits for something else too, goes with it: its content without this one is of no use.
	VisitDependents(slot, [&](Slot waiting) {
		if (!IsBaseSlot(waiting)) {
			if (IsIn(waiting)) StopBeingIn(waiting, now, gone);
			return;
		}
		SlotState& base = m_slots[waiting];
		if (base.state == State::Usable) {
			VisitDependents(waiting, [&](Slot above) {
				if (IsIn(above)) StopBeingIn(above, now, gone);
			});
			base.state = State::In;
		}
	});
	const bool usable = IsUsable(slot);
	SlotState& state = m_slots[slot];
	++m_loadability; // while it was in, nobody asked whether it could be
	if (state.listed) Unlist(slot);
	state.state = State::Absent;
	state.missing = 0u;
	if (usable) {
		--m_usablePages;
		m_changes.push_back({ slot, ChangeKind::NotUsable });
		VisitDependents(slot, [&](Slot waiting) {
			if (IsBaseSlot(waiting)) ++m_slots[waiting].missing;
		});
	}
	for (Slot page = slot; page < slot + PageOf(slot).setCount; ++page) m_slots[page].sizeClass = kNoClass;
	if (state.uses != 0u) {
		state.uses = 0u;
		RemoveHold(slot, now);
	}
	gone.push_back(slot);
}

void CLodPageResidency::AddUse(Slot slot, uint64_t now) {
	if (m_slots[slot].uses++ == 0u) AddHold(slot, now);
}

void CLodPageResidency::RemoveUse(Slot slot, uint64_t now) {
	if (m_slots[slot].uses != 0u && --m_slots[slot].uses == 0u) RemoveHold(slot, now);
}

void CLodPageResidency::Keep(Slot slot, bool keep, uint64_t now) {
	if (std::exchange(m_slots[slot].kept, keep) == keep) return;
	if (keep) AddHold(slot, now);
	else RemoveHold(slot, now);
}

bool CLodPageResidency::SetUnloadable(Slot slot) {
	++m_loadability;
	return !std::exchange(m_slots[slot].unloadable, true);
}

void CLodPageResidency::ClearUnloadable(Slot slot) {
	m_slots[slot].unloadable = m_slots[slot].unloadableTold = false;
}

bool CLodPageResidency::IsUnloadable(Slot slot) {
	if (m_slots[slot].unloadableTold) return true;
	// Asked for every page that is wanted in every pass, so what was found holds until something changes.
	if (IsIn(slot) || m_slots[slot].loadable == m_loadability) return false;
	bool unloadable = m_slots[slot].unloadable;
	if (!unloadable) ForEachDependency(slot, [&](Slot on) { unloadable = unloadable || IsUnloadable(on); });
	if (unloadable) {
		m_slots[slot].unloadableTold = true;
		m_changes.push_back({ slot, ChangeKind::Unloadable });
	} else {
		m_slots[slot].loadable = m_loadability;
	}
	return unloadable;
}

std::string CLodPageResidency::FindError() const {
	std::vector<uint32_t> holds(m_slots.size(), 0u);
	// By slot: those that wait for it, less those it knows of, as a sum of well mixed numbers. Comparing the lists takes the square of a large part's pages.
	std::vector<uint64_t> unknown(m_slots.size(), 0u);
	const auto mixed = [](Slot slot) {
		uint64_t x = (uint64_t{ slot } + 1u) * 0x9e3779b97f4a7c15ull;
		x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
		return x ^ (x >> 27u);
	};
	uint32_t usablePages = 0u, heldPages = 0u;
	std::array<uint32_t, kSizeClasses> listed{};
	for (Slot slot = 0; slot < m_slots.size(); ++slot) {
		const SlotState& state = m_slots[slot];
		if (state.owner == kNone) continue;
		const auto name = [&] { return std::format("part {} entry {}", PartOf(slot), EntryOf(slot)); };
		const bool base = IsBaseSlot(slot);
		if (!base && PageOf(slot).setPlace != 0u) {
			if (state.state != State::Absent || state.holds != 0u) return name() + ": a later page of a set has a state of its own";
			if (state.listed != (m_slots[slot - PageOf(slot).setPlace].listed && state.sizeClass != kNoClass)) return name() + ": listed otherwise than its set";
			if (state.listed) ++listed[state.sizeClass];
			continue;
		}
		uint32_t missing = 0u;
		VisitDependencies(slot, [&](Slot on) {
			missing += IsUsable(on) ? 0u : 1u;
			if (state.holds != 0u) ++holds[on];
			unknown[on] += mixed(slot);
		});
		VisitDependents(slot, [&](Slot waiting) { unknown[slot] -= mixed(waiting); });
		if (IsIn(slot) && missing != state.missing) return std::format("{}: waits for {} and counts {}", name(), missing, state.missing);
		if (IsIn(slot) && (missing == 0u) != IsUsable(slot)) return std::format("{}: usable is {} while it waits for {}", name(), IsUsable(slot), missing);
		holds[slot] += (state.uses != 0u ? 1u : 0u) + (state.kept ? 1u : 0u) + (state.state == State::Loading ? 1u : 0u);
		if (base) continue;
		usablePages += IsUsable(slot) ? 1u : 0u;
		heldPages += state.holds != 0u ? 1u : 0u;
		if (state.listed != (IsIn(slot) && state.holds == 0u)) return name() + ": idle and not listed, or listed and not idle";
		if (state.listed && state.sizeClass != kNoClass) ++listed[state.sizeClass];
	}
	for (Slot slot = 0; slot < m_slots.size(); ++slot) {
		if (unknown[slot] != 0u) return std::format("part {} entry {}: what waits for it is not what it knows of", PartOf(slot), EntryOf(slot));
		if (m_slots[slot].owner != kNone && holds[slot] != m_slots[slot].holds) {
			return std::format("part {} entry {}: held {} times and counts {}", PartOf(slot), EntryOf(slot), holds[slot], m_slots[slot].holds);
		}
	}
	if (usablePages != m_usablePages || heldPages != m_heldPages) return "the counts of usable or held pages are wrong";
	for (uint32_t c = 0; c < kSizeClasses; ++c) {
		uint32_t count = 0u;
		uint64_t time = 0u;
		bool warm = false;
		Slot previous = kNone;
		for (Slot page = m_idle[c].first; page != kNone; previous = page, page = m_slots[page].next, ++count) {
			if (count > listed[c]) break;
			warm |= page == m_idle[c].firstWarm;
			if (m_slots[page].previous != previous || m_slots[page].idleSince < time || m_slots[page].cold == warm) return std::format("idle list {} is broken", c);
			time = m_slots[page].idleSince;
		}
		if (count != listed[c] || count != m_idle[c].count || previous != m_idle[c].last) return std::format("idle list {} lacks pages", c);
	}
	return {};
}

} // namespace org::clod
