#pragma once

// Property "model" of pclod_streaming_random: CLodPageResidency over random parts, loads, uses and evictions. After every step its own books are
// recomputed, and the old tables' bits, kept from its changes alone, are compared with its state and with the rule those bits had.

#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "VirtualGeometry/Streaming/CLodPageResidency.h"

#include "../Support/RandomPart.h"

template <class Random>
struct PageResidencyModel {
	using Residency = org::clod::CLodPageResidency;
	using Slot = Residency::Slot;
	using State = Residency::State;

	struct Drawn {
		randompart::Part part;
		std::vector<bool> bits;            // by group, the old tables': the group can be drawn
		std::vector<uint32_t> directory;   // by entry: 1 usable, 2 can never load
	};
	Random& random;
	Residency residency;
	std::map<uint32_t, Drawn> parts;
	std::set<Slot> cold;
	uint32_t branches = 3u;
	uint64_t now = 100u;
	std::string error;
	uint64_t steps = 0, evictions = 0, usable = 0, waited = 0, forked = 0;

	explicit PageResidencyModel(Random& r) : random(r) {
		residency.onCold = [this](Slot page, bool isCold) {
			if (isCold ? !cold.insert(page).second : cold.erase(page) == 0u) error = "cold told twice";
		};
	}

	Slot AnyPage(auto&& accept) {
		if (parts.empty()) return Residency::kNone;
		for (int tries = 0; tries < 20; ++tries) {
			auto it = std::next(parts.begin(), random.Below(static_cast<uint32_t>(parts.size())));
			const Slot slot = residency.Find(it->first, random.Below(it->second.part.pages->EntryCount()));
			if (accept(slot)) return slot;
		}
		return Residency::kNone;
	}

	void AddPart(uint32_t number) {
		randompart::Shape shape;
		shape.groups = random.Range(1u, 30u);
		shape.hierarchyPages = random.Chance(60) ? 0u : random.Range(1u, 4u);
		shape.forked = random.Chance(35);
		Drawn drawn;
		drawn.part = randompart::Make(shape, [&](uint32_t n) { return random.Below(n); }, [&] { return random.Range(100u, 60000u); });
		if (!drawn.part.pages) {
			error = "a random part has an index that does not fit its groups";
			return;
		}
		forked += shape.forked ? 1u : 0u;
		parts[number] = std::move(drawn);
		Enter(number);
	}
	void Enter(uint32_t number) {
		Drawn& drawn = parts.at(number);
		residency.AddPart(number, drawn.part.pages, branches);
		drawn.bits.assign(drawn.part.groups.size(), false);
		drawn.directory.assign(drawn.part.pages->EntryCount(), 0u);
	}
	void Leave(uint32_t number) {
		const uint32_t entries = parts.at(number).part.pages->EntryCount();
		for (uint32_t entry = 0; entry < entries; ++entry) {
			const Slot slot = residency.Find(number, entry);
			if (residency.StateOf(slot) == State::Loading) residency.CancelLoad(slot, now);
		}
		residency.RemovePart(number);
	}

	void Load(Slot slot, bool withDependencies) {
		if (residency.StateOf(slot) != State::Absent) return;
		if (withDependencies) {
			std::vector<Slot> missing; // absent, or being loaded
			residency.AppendMissingDependencies(slot, missing);
			std::set<Slot> before;
			for (const Slot on : missing) {
				residency.ForEachDependency(on, [&](Slot deeper) {
					if (!residency.IsIn(deeper) && !before.contains(deeper)) error = "what a page waits for is listed before what that waits for";
				});
				before.insert(on);
				if (residency.StateOf(on) == State::Absent) residency.BeginLoad(on, now);
				else if (residency.StateOf(on) != State::Loading) error = "what is in is listed as missing";
			}
		}
		residency.BeginLoad(slot, now);
	}

	void Evict(Slot slot, bool idle) {
		std::vector<Slot> gone;
		std::set<Slot> held;
		for (Slot other = 0; other < residency.SlotEnd(); ++other) if (residency.IsPage(other) && residency.IsHeld(other)) held.insert(other);
		residency.Evict(slot, now, gone);
		evictions += gone.size();
		std::set<Slot> already;
		for (const Slot each : gone) {
			if (idle && held.contains(each)) error = "an idle page took a page with it that is in use";
			residency.ForEachDependency(each, [&](Slot on) { if (already.contains(on)) error = "a page went before one that waits for it"; });
			if (residency.StateOf(each) != State::Absent) error = "a page that went is not absent";
			already.insert(each);
		}
	}

	void Step() {
		++steps;
		if (random.Chance(30)) now += random.Range(1u, 20u);
		const uint32_t action = random.Below(100u);
		if (action < 3u) {
			const uint32_t number = random.Below(6u);
			if (parts.contains(number)) {
				Leave(number);
				parts.erase(number);
			} else {
				AddPart(number);
			}
		} else if (action < 4u) {
			branches = random.Range(1u, 3u);
			const bool inPlace = random.Chance(70);
			for (const auto& [number, drawn] : parts) {
				if (inPlace) {
					residency.SetBranches(number, branches, now);
					continue;
				}
				Leave(number);
				Enter(number);
			}
		} else if (action < 34u) {
			if (const Slot slot = AnyPage([&](Slot s) { return residency.StateOf(s) == State::Absent; }); slot != Residency::kNone) Load(slot, random.Chance(60));
		} else if (action < 68u) {
			if (const Slot slot = AnyPage([&](Slot s) { return residency.StateOf(s) == State::Loading; }); slot != Residency::kNone) {
				if (random.Chance(8)) {
					residency.CancelLoad(slot, now);
				} else {
					std::vector<uint8_t> classes(residency.PageOf(slot).setCount);
					for (uint8_t& c : classes) c = static_cast<uint8_t>(random.Below(3u));
					if (random.Chance(10)) std::ranges::fill(classes, Residency::kNoClass);
					residency.Arrive(slot, classes, now);
					if (residency.StateOf(slot) == State::In) ++waited;
				}
			}
		} else if (action < 78u) {
			if (const Slot slot = AnyPage([&](Slot s) { return residency.IsIn(s); }); slot != Residency::kNone) residency.AddUse(slot, now);
		} else if (action < 88u) {
			if (const Slot slot = AnyPage([&](Slot s) { return residency.IsUsed(s); }); slot != Residency::kNone) residency.RemoveUse(slot, now);
		} else if (action < 90u) {
			if (const Slot slot = AnyPage([](Slot) { return true; }); slot != Residency::kNone) residency.Keep(slot, !residency.IsKept(slot), now);
		} else if (action < 91u) {
			if (const Slot slot = AnyPage([](Slot) { return true; }); slot != Residency::kNone && residency.StateOf(slot) == State::Absent) residency.SetUnloadable(slot);
		} else if (action < 94u) {
			if (const Slot slot = AnyPage([&](Slot s) { return residency.StateOf(s) == State::Absent; }); slot != Residency::kNone) CheckUnloadable(slot);
		} else if (action < 95u) {
			if (const Slot slot = AnyPage([&](Slot s) { return residency.IsIn(s); }); slot != Residency::kNone) Evict(slot, false);
		} else {
			const uint32_t sizeClass = random.Below(3u);
			if (const Slot page = residency.OldestIdle(sizeClass); page != Residency::kNone) Evict(residency.Find(residency.PartOf(page), residency.EntryOf(page)), true);
		}
		residency.AdvanceCold(now);
	}

	void CheckUnloadable(Slot slot) {
		bool known = residency.IsUnloadable(slot);
		bool any = false;
		residency.ForEachDependency(slot, [&](Slot on) { any |= residency.IsUnloadable(on); });
		if (any && !known) error = "a page can be loaded though what it waits for cannot";
	}

	// The old tables, from the changes alone.
	void WriteOldTables() {
		for (const Residency::Change& change : residency.Changes()) {
			if (!residency.IsPage(change.slot)) {
				error = "a change of a page that is not there";
				continue;
			}
			Drawn& drawn = parts.at(residency.PartOf(change.slot));
			const uint32_t entry = residency.EntryOf(change.slot);
			drawn.directory[entry] = change.kind == Residency::ChangeKind::Usable ? 1u : change.kind == Residency::ChangeKind::Unloadable ? 2u : 0u;
			if (change.kind == Residency::ChangeKind::Unloadable) continue;
			for (const uint32_t group : drawn.part.pages->Groups(entry)) drawn.bits[group] = change.kind == Residency::ChangeKind::Usable;
		}
		residency.Changes().clear();
	}

	std::string Check() {
		if (!error.empty()) return error;
		if (std::string found = residency.FindError(); !found.empty()) return found;
		for (const auto& [number, drawn] : parts) {
			const randompart::Part& part = drawn.part;
			// Every group's bit is its page's state, and by the old rule it needs its own pages and all its coarser groups.
			for (uint32_t group = 0; group < part.groups.size(); ++group) {
				const uint32_t entry = part.pages->entryOfGroup[group];
				const Slot slot = residency.Find(number, entry);
				if (drawn.bits[group] != residency.IsUsable(slot)) return std::format("part {} group {}: the bit says {} and its page {}", number, group, bool(drawn.bits[group]), !drawn.bits[group]);
				if (!drawn.bits[group]) continue;
				++usable;
				for (const uint32_t parent : part.ParentsOf(group, branches)) {
					if (!drawn.bits[parent]) return std::format("part {} group {} can be drawn without its coarser group {}", number, group, parent);
				}
			}
			for (uint32_t entry = 0; entry < part.pages->EntryCount(); ++entry) {
				if (part.pages->pages[entry].setPlace != 0u) continue;
				const Slot slot = residency.Find(number, entry);
				if ((drawn.directory[entry] == 1u) != residency.IsUsable(slot)) return std::format("part {} entry {}: the directory differs from the state", number, entry);
				if (!residency.IsIn(slot) || residency.IsUsable(slot)) continue;
				// Its content is in and it cannot be used: then something is missing by the old rule, or its way, or the base.
				bool missing = false;
				residency.ForEachDependency(slot, [&](Slot on) { missing |= !residency.IsUsable(on); });
				if (!missing) return std::format("part {} entry {} waits for nothing", number, entry);
			}
		}
		for (Slot slot = 0; slot < residency.SlotEnd(); ++slot) {
			if (cold.contains(slot) && (!residency.IsPage(slot) || residency.IdleSince(slot) + residency.coldTicks > now)) return "a page is cold too early";
		}
		return {};
	}
};

template <class Random>
std::string CasePageResidency(uint64_t seed, std::string& text) {
	Random random(seed);
	PageResidencyModel<Random> model(random);
	const uint32_t steps = random.Range(200u, 3000u);
	for (uint32_t step = 0; step < steps; ++step) {
		model.Step();
		model.WriteOldTables();
		if (std::string error = model.Check(); !error.empty()) return std::format("{} (step {})", error, step);
	}
	text = std::format("{} steps, {} evictions, {} pages waited, {} forked parts, {} usable groups seen", steps, model.evictions, model.waited, model.forked, model.usable);
	// A run in which nothing happened would prove nothing.
	if (steps > 600u && (model.usable == 0u || model.evictions == 0u)) return "a long run loads and evicts something";
	return {};
}
