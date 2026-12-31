#include "Build/ClusterLODPagePlanner.h"

#include <algorithm>
#include <bit>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace org::clod::clod_detail {

namespace {
	// How many bytes a page of some units takes.
	class PageSize
	{
	public:
		void Add(const PageUnit& unit)
		{
			m_extraBytes += unit.extraBytes + unit.partBytes;
			if (unit.voxel) {
				m_voxels.clusters += unit.voxels.clusters;
				m_voxels.cubes += unit.voxels.cubes;
				m_voxels.attributes += unit.voxels.attributes;
				m_voxels.bones += unit.voxels.bones;
				return;
			}
			const uint32_t sets = std::max(m_triangles.attributeSets, unit.triangles.attributeSets);
			m_bits.resize(sets, uint64_t{ m_triangles.vertices } * 2u); // a cluster without a set stores one bit a component
			for (uint32_t set = 0; set < sets; ++set) {
				m_bits[set] += set < unit.attributeBitsPerSet.size() ? unit.attributeBitsPerSet[set] : uint64_t{ unit.triangles.vertices } * 2u;
			}
			m_triangles.attributeSets = sets;
			m_triangles.attributeMask |= unit.triangles.attributeMask;
			m_triangles.meshlets += unit.triangles.meshlets;
			m_triangles.vertices += unit.triangles.vertices;
			m_triangles.triangles += unit.triangles.triangles;
			m_triangles.bones += unit.triangles.bones;
		}
		uint64_t Bytes(bool voxel) const
		{
			if (voxel) return CLodPlanVoxelPage(m_voxels).totalBytes + m_extraBytes;
			CLodTrianglePageCounts counts = m_triangles;
			counts.bitsPerSet = m_bits;
			return CLodPlanTrianglePage(counts).totalBytes + m_extraBytes;
		}

	private:
		CLodTrianglePageCounts m_triangles;
		std::vector<uint64_t> m_bits;
		CLodVoxelPageCounts m_voxels;
		uint64_t m_extraBytes = 0;
	};

	// The bytes of the pool a page takes: its slabs have pages of these sizes (PagePool), powers of two.
	uint64_t PooledBytes(uint64_t bytes)
	{
		constexpr uint64_t kSmallestPage = 4096u;
		return std::max(kSmallestPage, std::bit_ceil(bytes));
	}

	// Units that stay together: groups that share a page whatever else is in it, or a piece of a group.
	struct Item
	{
		std::vector<uint32_t> units;
		uint32_t groups = 1; // that count towards the most a page has
	};

	// Cuts a sequence of items into pages: the way that takes the least of the pool, where every page also costs kPageCost. Returns first
	// item and count of each page.
	std::vector<std::pair<size_t, size_t>> Split(std::span<const PageUnit> units, const std::vector<Item>& items, size_t groupsPerPage, uint64_t pageLimit)
	{
		// A page is a read, a request and an entry in the lists of the pages that wait for it.
		constexpr uint64_t kPageCost = 16u * 1024u;
		std::vector<uint64_t> cost(items.size() + 1u, UINT64_MAX);
		std::vector<size_t> from(items.size() + 1u, 0u);
		cost[0] = 0u;
		for (size_t first = 0; first < items.size(); ++first) {
			PageSize size;
			size_t groups = 0;
			for (size_t end = first + 1u; end <= items.size(); ++end) {
				groups += items[end - 1u].groups;
				if (groups > groupsPerPage) break;
				for (const uint32_t unit : items[end - 1u].units) size.Add(units[unit]);
				const uint64_t bytes = size.Bytes(units[items[first].units.front()].voxel);
				if (bytes > pageLimit) {
					if (end == first + 1u) throw std::runtime_error(std::format("ClusterLOD: the clusters of one leaf of group {} take {} bytes, more than a page", units[items[first].units.front()].group, bytes));
					break;
				}
				if (const uint64_t total = cost[first] + PooledBytes(bytes) + kPageCost; total < cost[end]) {
					cost[end] = total;
					from[end] = first;
				}
			}
		}
		std::vector<std::pair<size_t, size_t>> pages;
		for (size_t end = items.size(); end != 0u; end = from[end]) pages.emplace_back(from[end], end - from[end]);
		std::ranges::reverse(pages);
		return pages;
	}
}

std::vector<uint32_t> ComputeGroupLevels(std::span<const std::vector<uint32_t>> parents)
{
	constexpr uint32_t kOpen = UINT32_MAX - 1u, kUnknown = UINT32_MAX;
	std::vector<uint32_t> levels(parents.size(), kUnknown);
	std::vector<uint32_t> stack;
	for (uint32_t start = 0; start < parents.size(); ++start) {
		if (levels[start] != kUnknown) continue;
		stack.push_back(start);
		while (!stack.empty()) {
			const uint32_t group = stack.back();
			if (levels[group] == kUnknown) {
				levels[group] = kOpen;
				for (const uint32_t parent : parents[group]) {
					if (levels[parent] == kOpen) throw std::runtime_error(std::format("ClusterLOD: groups {} and {} refine into each other", group, parent));
					if (levels[parent] == kUnknown) stack.push_back(parent);
				}
				continue;
			}
			stack.pop_back();
			if (levels[group] != kOpen) continue; // pushed by several children
			uint32_t level = 0;
			for (const uint32_t parent : parents[group]) level = std::max(level, levels[parent] + 1u);
			levels[group] = level;
		}
	}
	return levels;
}

std::vector<std::vector<uint32_t>> CollectGroupParents(std::span<const ClusterLODGroup> groups, std::span<const ClusterLODGroupSegment> segments)
{
	std::vector<std::vector<uint32_t>> parents(groups.size());
	const auto refines = [&](uint32_t parent, int32_t group) {
		if (group >= 0 && static_cast<uint32_t>(group) < groups.size() && static_cast<uint32_t>(group) != parent) parents[static_cast<uint32_t>(group)].push_back(parent);
	};
	for (uint32_t index = 0; index < groups.size(); ++index) {
		const ClusterLODGroup& group = groups[index];
		if ((group.flags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u) continue;
		for (uint32_t s = 0; s < group.segmentCount && group.firstSegment + s < segments.size(); ++s) refines(index, segments[group.firstSegment + s].refinedGroup);
		if (group.parentGroupId >= 0 && static_cast<uint32_t>(group.parentGroupId) < groups.size()) refines(static_cast<uint32_t>(group.parentGroupId), static_cast<int32_t>(index));
	}
	for (std::vector<uint32_t>& of : parents) {
		std::ranges::sort(of);
		of.erase(std::ranges::unique(of).begin(), of.end());
	}
	return parents;
}

std::vector<PlannedPage> PlanPages(std::span<const PageUnit> units, std::span<const std::vector<uint32_t>> parents, std::span<const uint8_t> base,
	std::span<const uint8_t> joined, uint32_t pageLimit)
{
	struct Group
	{
		uint32_t index = 0;
		uint32_t firstUnit = 0;
		uint32_t unitCount = 0;
	};
	std::vector<Group> all;
	for (uint32_t u = 0; u < units.size();) {
		Group group{ units[u].group, u, 0u };
		while (u < units.size() && units[u].group == group.index) ++u;
		group.unitCount = u - group.firstUnit;
		all.push_back(group);
	}
	const auto fits = [&](size_t first, size_t end) {
		PageSize size;
		for (uint32_t u = all[first].firstUnit; u < all[end - 1u].firstUnit + all[end - 1u].unitCount; ++u) size.Add(units[u]);
		return size.Bytes(units[all[first].firstUnit].voxel) <= pageLimit;
	};
	// Runs of groups that share a page, as first and count into all. Such a run is one group to the levels.
	std::vector<std::pair<size_t, size_t>> runs;
	std::vector<uint32_t> firstOf(parents.size());
	std::iota(firstOf.begin(), firstOf.end(), 0u);
	for (size_t first = 0; first < all.size();) {
		size_t end = first + 1u;
		while (end < all.size() && all[end].index == all[end - 1u].index + 1u && joined[all[end - 1u].index] != 0u && base[all[end].index] == base[all[first].index] &&
			units[all[end].firstUnit].voxel == units[all[first].firstUnit].voxel) ++end;
		while (first < end) {
			const size_t count = fits(first, first + 1u) ? GroupsInOnePage(first, end, fits) : 1u;
			for (size_t i = first; i < first + count; ++i) firstOf[all[i].index] = all[first].index;
			runs.emplace_back(first, count);
			first += count;
		}
	}
	std::vector<std::vector<uint32_t>> runParents(parents.size());
	for (uint32_t group = 0; group < parents.size(); ++group) {
		for (const uint32_t parent : parents[group]) {
			if (firstOf[parent] != firstOf[group]) runParents[firstOf[group]].push_back(firstOf[parent]);
		}
	}
	const std::vector<uint32_t> levels = ComputeGroupLevels(runParents);
	// By kind, base, that in one branch and the rest, and level.
	std::map<std::tuple<bool, uint32_t, uint32_t>, std::vector<std::pair<size_t, size_t>>> batches;
	for (const auto& run : runs) {
		const Group& group = all[run.first];
		batches[{ units[group.firstUnit].voxel, CLOD_BRANCH_ALL - base[group.index], levels[group.index] }].push_back(run);
	}

	std::vector<PlannedPage> pages;
	for (const auto& [key, batch] : batches) {
		const bool voxel = std::get<0>(key), whollyBase = std::get<1>(key) == 0u;
		const auto addPages = [&](const std::vector<Item>& items, size_t groupsPerPage) {
			for (const auto& [first, count] : Split(units, items, groupsPerPage, pageLimit)) {
				PlannedPage page{ {}, voxel, whollyBase };
				for (size_t i = first; i < first + count; ++i) page.units.insert(page.units.end(), items[i].units.begin(), items[i].units.end());
				pages.push_back(std::move(page));
			}
		};
		std::vector<Item> whole;
		for (const auto& [first, count] : batch) {
			const Group& last = all[first + count - 1u];
			std::vector<uint32_t> of(last.firstUnit + last.unitCount - all[first].firstUnit);
			std::iota(of.begin(), of.end(), all[first].firstUnit);
			if (fits(first, first + count)) {
				whole.push_back({ std::move(of), static_cast<uint32_t>(count) });
				continue;
			}
			std::vector<Item> pieces;
			for (const uint32_t unit : of) pieces.push_back({ { unit } });
			addPages(pieces, pieces.size());
		}
		addPages(whole, kMaxGroupsPerPage);
	}
	return pages;
}

}
