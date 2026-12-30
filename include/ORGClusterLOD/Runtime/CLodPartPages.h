#pragma once

// What streaming needs of a part's pages: what each waits for and what waits for it, by entry (BasicRenderer
// docs/clod-unified-parts-plan.md, section 3.1), and, until traversal reads the pages (stage 7), the groups that are in each.
// Made once from the part's index when the part is read, and then shared and never changed.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <ORGClusterLOD/CLodPartIndex.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod {

// A page's name (CLodPackEntryName) taken apart.
constexpr uint32_t CLodEntryNameEntry(uint32_t name) { return name & 0x7FFFu; }
constexpr uint32_t CLodEntryNamePart(uint32_t name) { return name >> 15u; }
inline constexpr uint32_t kMaxCLodParts = 1u << 17u;

struct CLodPartPages {
	static constexpr uint32_t kNoEntry = 0xFFFFFFFFu;

	struct Page {
		uint64_t offset = 0; // in the container
		uint32_t bytes = 0;
		uint32_t checksum = 0;
		uint16_t setPlace = 0;     // among the pages that are only used together,
		uint16_t setCount = 1;     // and how many they are. All else here is of the set, at its first page
		uint8_t baseBranches = 0;  // the CLOD_BRANCH_* whose base it is of
		uint8_t branches = 3;      // the ones its groups are of; all for a page without groups
	};
	std::vector<Page> pages; // by entry
	bool forked = false;     // the part has a voxel branch beside its triangles

	// By entry: PackPartDependency words, of the entries it waits for, and of the entries that wait for it. The base is in neither.
	std::vector<uint32_t> dependencyOffsets, dependencies;
	std::vector<uint32_t> dependentOffsets, dependents;
	std::vector<uint32_t> baseEntries; // first pages of the sets of either base, but the root page

	// The part's groups by the entry of their first page, and that entry by group (kNoEntry for a group without pages).
	std::vector<uint32_t> groupOffsets, groups;
	std::vector<uint32_t> entryOfGroup;

	uint32_t EntryCount() const { return static_cast<uint32_t>(pages.size()); }
	uint32_t First(uint32_t entry) const { return entry - pages[entry].setPlace; }
	std::span<const uint32_t> Dependencies(uint32_t entry) const { return Of(dependencyOffsets, dependencies, entry); }
	std::span<const uint32_t> Dependents(uint32_t entry) const { return Of(dependentOffsets, dependents, entry); }
	std::span<const uint32_t> Groups(uint32_t entry) const { return Of(groupOffsets, groups, entry); }

private:
	static std::span<const uint32_t> Of(const std::vector<uint32_t>& offsets, const std::vector<uint32_t>& items, uint32_t entry) {
		return { items.data() + offsets[entry], items.data() + offsets[entry + 1u] };
	}
};

// Null when the index does not fit the groups (their page references name the tables' pages, as index.pageNumbers does).
std::shared_ptr<const CLodPartPages> MakeCLodPartPages(const CLodCache::PartIndex& index, std::span<const ClusterLODGroup> groups,
	std::span<const uint32_t> groupPageReferenceOffsets, std::span<const uint32_t> groupPageReferences, bool forked);

} // namespace org::clod
