#include <ORGClusterLOD/Runtime/CLodPartPages.h>

#include <algorithm>

namespace org::clod {

namespace {

// Items grouped by key, each key's in the order they came.
void Group(uint32_t keys, std::span<const std::pair<uint32_t, uint32_t>> items, std::vector<uint32_t>& offsets, std::vector<uint32_t>& out) {
	offsets.assign(size_t{ keys } + 1u, 0u);
	out.resize(items.size());
	for (const auto& [key, item] : items) ++offsets[key + 1u];
	for (uint32_t key = 0; key < keys; ++key) offsets[key + 1u] += offsets[key];
	std::vector<uint32_t> next(offsets.begin(), offsets.end() - 1);
	for (const auto& [key, item] : items) out[next[key]++] = item;
}

}

std::shared_ptr<const CLodPartPages> MakeCLodPartPages(const CLodCache::PartIndex& index, std::span<const ClusterLODGroup> groups,
	std::span<const uint32_t> groupPageReferenceOffsets, std::span<const uint32_t> groupPageReferences, bool forked) {
	using namespace CLodCache;
	const uint32_t entries = static_cast<uint32_t>(index.pages.size());
	if (entries == 0u || entries > CLOD_PART_MAX_ENTRIES + 1u || index.pageNumbers.size() != entries ||
		groupPageReferenceOffsets.size() != groups.size() + 1u) {
		return nullptr;
	}
	auto part = std::make_shared<CLodPartPages>();
	part->forked = forked;
	part->pages.resize(entries);

	uint32_t tablePages = 0u;
	for (const uint32_t number : index.pageNumbers) {
		if (number != PartIndex::kNoPage) tablePages = std::max(tablePages, number + 1u);
	}
	std::vector<uint32_t> entryOfPage(tablePages, CLodPartPages::kNoEntry);
	for (uint32_t entry = 0; entry < entries; ++entry) {
		if (index.pageNumbers[entry] != PartIndex::kNoPage) entryOfPage[index.pageNumbers[entry]] = entry;
	}

	std::vector<std::pair<uint32_t, uint32_t>> waits, waiting;
	for (uint32_t entry = 0; entry < entries; ++entry) {
		const PartIndexPage& from = index.pages[entry];
		if (from.setCount == 0u || from.setPlace >= from.setCount || from.setPlace > entry || entry - from.setPlace + from.setCount > entries) return nullptr;
		part->pages[entry] = { .offset = from.offset, .bytes = from.bytes, .checksum = from.checksum, .setPlace = from.setPlace, .setCount = from.setCount,
			.baseBranches = static_cast<uint8_t>(PartPageBaseBranches(from)), .branches = 0u };
		if (from.setPlace != 0u) continue;
		if (entry != 0u && PartPageBaseBranches(from) != 0u) part->baseEntries.push_back(entry);
		if (size_t{ from.firstDependency } + from.dependencyCount > index.dependencies.size()) return nullptr;
		for (uint32_t i = 0; i < from.dependencyCount; ++i) {
			const uint32_t word = index.dependencies[from.firstDependency + i];
			const uint32_t on = PartDependencyEntry(word);
			if (on >= entries || on == entry || index.pages[on].setPlace != 0u) return nullptr;
			waits.emplace_back(entry, word);
			waiting.emplace_back(on, PackPartDependency(entry, PartDependencyBranches(word)));
		}
	}
	Group(entries, waits, part->dependencyOffsets, part->dependencies);
	Group(entries, waiting, part->dependentOffsets, part->dependents);

	std::vector<std::pair<uint32_t, uint32_t>> groupsOfEntry;
	part->entryOfGroup.assign(groups.size(), CLodPartPages::kNoEntry);
	for (uint32_t group = 0; group < groups.size(); ++group) {
		const uint32_t first = groupPageReferenceOffsets[group], end = groupPageReferenceOffsets[group + 1u];
		if (first >= end) continue;
		if (end > groupPageReferences.size() || groupPageReferences[first] >= tablePages) return nullptr;
		const uint32_t entry = entryOfPage[groupPageReferences[first]];
		if (entry == CLodPartPages::kNoEntry || part->pages[entry].setPlace != 0u) return nullptr;
		// A group's pages are a set of its own, in the group's order.
		for (uint32_t reference = first; reference < end; ++reference) {
			const uint32_t page = groupPageReferences[reference];
			if (page >= tablePages || entryOfPage[page] != entry + (reference - first)) return nullptr;
		}
		if (part->pages[entry].setCount != end - first) return nullptr;
		part->entryOfGroup[group] = entry;
		part->pages[entry].branches |= static_cast<uint8_t>(ClusterLODGroupBranches(groups[group].flags));
		groupsOfEntry.emplace_back(entry, group);
	}
	Group(entries, groupsOfEntry, part->groupOffsets, part->groups);
	for (uint32_t entry = 0; entry < entries; ++entry) {
		CLodPartPages::Page& page = part->pages[entry];
		if (page.branches == 0u) page.branches = 3u; // hierarchy only; or a set's later pages, whose branches nobody asks for
	}
	return part;
}

} // namespace org::clod
