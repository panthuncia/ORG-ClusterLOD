#include <ORGClusterLOD/CLodPartFile.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cstring>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodPartView.h>

#include "Cache/CLodPartTargets.h"

namespace org::clod::CLodCache {

namespace {
	constexpr uint32_t kNone = 0xFFFFFFFFu;
	constexpr size_t kPartHeaderAt = sizeof(CLodPageHeader);
	constexpr uint32_t kMaxLinkRecords = 1023u;                 // of a page: CLodPackLinkName counts them from 1 in 10 bits
	constexpr uint32_t kUnion = 0x80000000u;                    // PageLinks::names: a link of its own number, not of a group

	[[noreturn]] void Fail(std::string message) { throw std::runtime_error(std::move(message)); }

	template <typename T>
	T LoadAt(std::span<const std::byte> bytes, size_t offset)
	{
		if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) Fail("a page is shorter than its sections");
		T value{};
		std::memcpy(&value, bytes.data() + offset, sizeof(T));
		return value;
	}
	template <typename T>
	void StoreAt(std::span<std::byte> bytes, size_t offset, const T& value)
	{
		if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) Fail("a page is shorter than its sections");
		std::memcpy(bytes.data() + offset, &value, sizeof(T));
	}

	uint16_t Narrow(size_t value, const char* what)
	{
		if (value > 0xFFFFu) Fail(std::format("{} {} does not fit in 16 bits", what, value));
		return static_cast<uint16_t>(value);
	}

	// When a group gives way, in one branch.
	struct Boundary
	{
		DirectX::XMFLOAT4 sphere{};
		float quadric = 0.0f, measured = 0.0f, appearance = 0.0f;
	};

	// What clusters or portals that refine into a group link to. targets: CLodPackEntryName words.
	struct Link
	{
		Boundary triangle, voxel;
		std::vector<uint32_t> triangleTargets, voxelTargets;
		bool hasVoxelLink = false;
		bool allTriangles = false;
		uint32_t moreTargets = 0;

		uint32_t RecordsOfOne() const { return 1u + (moreTargets + 7u) / 8u; }
		uint32_t Records() const { return RecordsOfOne() * (hasVoxelLink ? 2u : 1u); }
	};

	// The links of a page in the making.
	struct PageLinks
	{
		std::vector<std::pair<const Link*, uint32_t>> links; // and their first records
		std::unordered_map<uint32_t, uint32_t> names;        // by group, or kUnion and the number of a union
		uint32_t records = 0;

		uint32_t Name(uint32_t group, const Link& link)
		{
			const auto [found, added] = names.try_emplace(group, 0u);
			if (added) {
				found->second = CLodPackLinkName(records + 1u, link.moreTargets, link.hasVoxelLink ? 1u : 0u, link.allTriangles ? 1u : 0u);
				links.emplace_back(&link, records);
				records += link.Records();
			}
			return found->second;
		}

		void Write(std::span<std::byte> page, uint32_t section) const
		{
			for (const auto& [link, first] : links) {
				const auto write = [&](uint32_t at, const Boundary& boundary, const std::vector<uint32_t>& targets) {
					CLodLink record{ .sphere = boundary.sphere, .quadricError = boundary.quadric, .measuredError = boundary.measured, .appearanceError = boundary.appearance };
					record.target = targets.empty() ? 0u : targets.front();
					StoreAt(page, section + size_t{ at } * sizeof(CLodLink), record);
					for (uint32_t more = 1u; more < targets.size(); ++more) {
						StoreAt(page, section + size_t{ at + 1u } * sizeof(CLodLink) + size_t{ more - 1u } * 4u, targets[more]);
					}
				};
				write(first, link->triangle, link->triangleTargets);
				if (link->hasVoxelLink) write(first + link->RecordsOfOne(), link->voxel, link->voxelTargets);
			}
		}
	};

	struct HierarchyPage
	{
		std::vector<uint32_t> nodes; // of the tables, in page order
		std::vector<uint32_t> parentPages; // that hold a parent of its nodes, but itself
	};
	struct ClusterPage
	{
		std::vector<CLodPageRun> runs;
		std::vector<uint32_t> runOfCluster;
		std::vector<int32_t> refinedOfCluster;
		std::vector<uint32_t> groups;
		std::vector<CLodVoxelBoundary> boundaries;
		PageLinks links;
		uint32_t clusterCount = 0;
		bool voxel = false;
		uint32_t base = 0; // branches
		bool whollyBase = false;
	};
	// The part sections of a hierarchy page, but the directory.
	struct HierarchySections
	{
		std::vector<CLodPageNode> nodes;
		std::vector<CLodPageNodeSkinning> skinning;
		std::vector<uint32_t> bones;
		std::vector<CLodVoxelBoundary> boundaries;
		std::vector<CLodPartInstanceRecord> instances;
		std::vector<CLodPortalRecord> portals;
		std::vector<uint32_t> remaps;
		PageLinks links;
		std::vector<uint32_t> portalNumbers;
	};
	struct Place { uint32_t page = kNone, index = 0; };
}

struct PartEncoder::Impl
{
	const ClusterLODPrebuiltData& tables;
	std::span<const std::vector<std::byte>> pages;
	const ReferencedPartSource& source;
	const CLodPartView part;

	PartIndex index;
	ClusterLODGroupParents parents;
	std::vector<uint32_t> baseBranches;
	std::vector<ClusterPage> clusterPages;
	std::vector<uint32_t> firstPageOf; // by group: its first page, or kNone
	std::vector<std::vector<uint32_t>> pagesOf;
	std::vector<HierarchyPage> hierarchy;
	std::vector<HierarchySections> sections;
	std::vector<Place> nodePlaces;
	std::vector<Boundary> boundaries;  // by group: its leaves', in the triangle branch where they differ
	std::vector<uint8_t> hasLeaf, channels;
	std::unordered_map<uint32_t, Link> links; // by the last group of a set
	std::map<std::vector<uint32_t>, std::pair<uint32_t, std::unique_ptr<Link>>> unions; // by the last groups of several sets, with their number
	std::vector<uint32_t> entryOfPage;
	std::vector<uint32_t> hierarchyEntries; // by hierarchy page
	bool rootHasClusters = false;

	Impl(const ClusterLODPrebuiltData& tables, std::span<const std::vector<std::byte>> pages, const ReferencedPartSource& source)
		: tables(tables), pages(pages), source(source), part(tables)
	{
		CheckPartTables(tables, pages.size());
		parents = CollectClusterLODGroupParents(tables.groups, tables.segments);
		baseBranches = ClusterLODBaseBranches(tables.groups, parents, tables.nodes, part.TopNode());
		ReadClusterPages();
		LayOutHierarchy();
		ReadBoundaries();
		AssignEntries();
		CollectDependencies();
		MakeRuns();
		MakeHierarchySections();
		CheckSizes();
	}

	bool IsShadow(uint32_t group) const { return (tables.groups[group].flags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u; }
	bool IsLink(uint32_t group) const { return (tables.groups[group].flags & CLOD_GROUP_FLAG_HAS_PORTALS) != 0u; }

	void ReadClusterPages()
	{
		clusterPages.resize(pages.size());
		for (size_t p = 0; p < pages.size(); ++p) {
			const PageKind kind = GetPageKind(pages[p]);
			if (kind != PageKind::Triangle && kind != PageKind::Voxel) Fail(std::format("page {} has no clusters", p));
			clusterPages[p].voxel = kind == PageKind::Voxel;
			clusterPages[p].clusterCount = LoadAt<uint32_t>(pages[p], 4u);
			if (clusterPages[p].clusterCount == 0u || clusterPages[p].clusterCount > 0xFFFFu) Fail(std::format("page {} has {} clusters", p, clusterPages[p].clusterCount));
			clusterPages[p].runOfCluster.assign(clusterPages[p].clusterCount, kNone);
			clusterPages[p].refinedOfCluster.assign(clusterPages[p].clusterCount, -1);
		}
		firstPageOf.assign(tables.groups.size(), kNone);
		pagesOf.resize(tables.groups.size());
		std::vector<std::vector<uint32_t>> groupOfCluster(pages.size());
		for (size_t p = 0; p < pages.size(); ++p) groupOfCluster[p].assign(clusterPages[p].clusterCount, kNone);
		for (uint32_t g = 0; g < tables.groups.size(); ++g) {
			const ClusterLODGroup& group = tables.groups[g];
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				const ClusterLODGroupSegment& segment = tables.segments[s];
				if (segment.meshletCount == 0u) continue;
				uint32_t p = 0;
				if (!ResolveSegmentMeshPage(part, g, segment, p) || p >= pages.size()) Fail(std::format("group {} has clusters without a page", g));
				ClusterPage& page = clusterPages[p];
				if (uint64_t{ segment.firstMeshletInPage } + segment.meshletCount > page.clusterCount) Fail(std::format("group {} leaves page {}", g, p));
				if (page.voxel != ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u)) Fail(std::format("group {} is not of page {}'s kind", g, p));
				for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
					if (groupOfCluster[p][c] != kNone) Fail(std::format("page {} has a cluster of two groups", p));
					groupOfCluster[p][c] = g;
					page.refinedOfCluster[c] = segment.refinedGroup;
				}
				if (pagesOf[g].empty() || pagesOf[g].back() != p) pagesOf[g].push_back(p);
			}
			if (pagesOf[g].empty()) continue;
			firstPageOf[g] = pagesOf[g].front();
			for (size_t i = 1; i < pagesOf[g].size(); ++i) {
				if (pagesOf[g][i] != pagesOf[g][i - 1u] + 1u) Fail(std::format("group {}'s pages do not follow each other", g));
			}
		}
		for (uint32_t p = 0; p < pages.size(); ++p) {
			ClusterPage& page = clusterPages[p];
			uint32_t last = kNone;
			std::vector<uint32_t> bases;
			for (const uint32_t group : groupOfCluster[p]) {
				if (group == kNone) Fail(std::format("page {} has a cluster of no group", p));
				if (group == last) continue;
				last = group;
				if (std::ranges::contains(page.groups, group)) Fail(std::format("page {} has group {} in two pieces", p, group));
				page.groups.push_back(group);
				page.base |= baseBranches[group];
				bases.push_back(ClusterLODIsWhollyBase(tables.groups[group], baseBranches[group]) ? CLOD_BRANCH_ALL : baseBranches[group]);
			}
			page.whollyBase = bases.front() == CLOD_BRANCH_ALL;
			if (std::ranges::adjacent_find(bases, std::ranges::not_equal_to{}) != bases.end()) Fail(std::format("page {} mixes the base with finer groups", p));
			if (page.groups.size() > CLOD_PAGE_MAX_GROUPS) Fail(std::format("page {} has {} groups", p, page.groups.size()));
			if (page.groups.size() > 1u && std::ranges::any_of(page.groups, [&](uint32_t g) { return pagesOf[g].size() > 1u; })) Fail(std::format("page {} shares a group on several pages", p));
		}
	}

	// Nodes to pages: all in the root page when they fit, in their own order when that is possible. Else pages that each hold whole blocks of
	// siblings, whose parents are in the same page or an earlier one.
	void LayOutHierarchy()
	{
		const std::vector<ClusterLODNode>& nodes = tables.nodes;
		nodePlaces.assign(nodes.size(), {});
		using Block = std::pair<uint32_t, uint32_t>; // first node, count
		std::vector<Block> tops{ { part.TopNode(), 1u } };
		std::vector<uint8_t> seen(nodes.size(), 0u), portalSeen(tables.assemblyInstances.size(), 0u);
		{
			std::vector<uint32_t> stack{ part.TopNode() };
			seen[part.TopNode()] = 1u;
			while (!stack.empty()) {
				const ClusterLODNode& node = nodes[stack.back()];
				stack.pop_back();
				const auto reach = [&](uint32_t child) {
					if (seen[child] != 0u) return false;
					seen[child] = 1u;
					stack.push_back(child);
					return true;
				};
				if (node.range.kind == CLOD_NODE_INTERNAL) {
					for (uint32_t c = 0; c <= node.range.countMinusOne; ++c) if (!reach(node.range.indexOrOffset + c)) Fail("a node has two parents");
				} else if (node.range.kind == CLOD_NODE_PORTAL) {
					if (portalSeen[node.range.indexOrOffset]++ != 0u) Fail("a portal has two nodes");
					const ClusterLODAssemblyInstance& portal = tables.assemblyInstances[node.range.indexOrOffset];
					if ((portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) == 0u && reach(portal.targetNode)) tops.push_back({ portal.targetNode, 1u });
				}
			}
		}
		if (tops.size() > CLOD_PAGE_MAX_NODES) Fail(std::format("{} parts within the part: their top nodes do not fit its root page", tops.size() - 1u));

		const auto linkRecords = [&](uint32_t first, uint32_t count) {
			uint32_t records = 0;
			for (uint32_t n = first; n < first + count; ++n) records += LinkRecordsOf(nodes[n]);
			return records;
		};
		const bool all = std::ranges::all_of(seen, [](uint8_t s) { return s != 0u; });
		if (all && part.TopNode() == 0u && nodes.size() <= CLOD_PAGE_MAX_NODES && linkRecords(0u, static_cast<uint32_t>(nodes.size())) <= kMaxLinkRecords) {
			hierarchy.resize(1u);
			hierarchy[0].nodes.resize(nodes.size());
			std::iota(hierarchy[0].nodes.begin(), hierarchy[0].nodes.end(), 0u);
			for (uint32_t n = 0; n < nodes.size(); ++n) nodePlaces[n] = { 0u, n };
			return;
		}
		std::vector<std::pair<Block, uint32_t>> waiting; // blocks and the page of their parent
		size_t next = 0;
		while (hierarchy.empty() || next < waiting.size()) {
			const uint32_t p = static_cast<uint32_t>(hierarchy.size());
			HierarchyPage& page = hierarchy.emplace_back();
			std::vector<std::pair<Block, uint32_t>> later;
			uint32_t records = 0;
			const auto fits = [&](const Block& block) {
				return page.nodes.size() + block.second <= CLOD_PAGE_MAX_NODES && records + linkRecords(block.first, block.second) <= kMaxLinkRecords;
			};
			const auto place = [&](const Block& block) {
				records += linkRecords(block.first, block.second);
				for (uint32_t n = block.first; n < block.first + block.second; ++n) {
					nodePlaces[n] = { p, static_cast<uint32_t>(page.nodes.size()) };
					page.nodes.push_back(n);
				}
			};
			size_t expanded = 0;
			const auto expand = [&]() {
				for (; expanded < page.nodes.size(); ++expanded) {
					const ClusterLODNode& node = nodes[page.nodes[expanded]];
					if (node.range.kind != CLOD_NODE_INTERNAL) continue;
					const Block children{ node.range.indexOrOffset, node.range.countMinusOne + 1u };
					if (fits(children)) place(children);
					else later.push_back({ children, p });
				}
			};
			if (p == 0u) {
				for (const Block& top : tops) place(top);
				expand();
			} else {
				if (waiting[next].first.second > CLOD_PAGE_MAX_NODES) Fail("a node has more children than a page holds");
				while (next < waiting.size() && fits(waiting[next].first)) {
					place(waiting[next].first);
					page.parentPages.push_back(waiting[next].second);
					++next;
					expand();
				}
				std::ranges::sort(page.parentPages);
				page.parentPages.erase(std::ranges::unique(page.parentPages).begin(), page.parentPages.end());
			}
			waiting.insert(waiting.end(), later.begin(), later.end());
		}
	}

	// The most link records that a node can need: two for a target, and six for what can have several.
	uint32_t LinkRecordsOf(const ClusterLODNode& node) const
	{
		if (node.range.kind == CLOD_NODE_INTERNAL) return 0u;
		if (node.range.kind == CLOD_NODE_PORTAL) return 6u;
		const uint32_t g = node.range.ownerGroupId;
		uint32_t records = SetOf(g).size() > 1u ? 6u : 0u;
		if (const auto [first, last] = LeafSegments(node); last - first > 1u && node.range.kind == CLOD_NODE_SEGMENT_LEAF) records += 6u;
		else if (const int32_t refined = tables.segments[first].refinedGroup; refined >= 0) records += IsLink(static_cast<uint32_t>(refined)) || SetOf(static_cast<uint32_t>(refined)).size() > 1u ? 6u : 2u;
		return records;
	}

	// A leaf's segments: the joined ones, or for voxels all in a row that refine into the same group.
	std::pair<uint32_t, uint32_t> LeafSegments(const ClusterLODNode& node) const
	{
		const uint32_t g = node.range.ownerGroupId;
		const ClusterLODGroup& group = tables.groups[g];
		const bool voxel = node.range.kind == CLOD_NODE_VOXEL_LEAF;
		const uint32_t first = voxel ? group.firstSegment + node.range.indexOrOffset : node.range.indexOrOffset, end = group.firstSegment + group.segmentCount;
		if (first < group.firstSegment || first >= end) Fail(std::format("a leaf of group {} names another's clusters", g));
		uint32_t last = first + 1u;
		if (voxel) while (last < end && tables.segments[last].refinedGroup == tables.segments[first].refinedGroup) ++last;
		else last = first + ClusterLODLeafSegmentCount(node.range);
		if (last > end) Fail(std::format("a leaf of group {} has more segments than the group", g));
		return { first, last };
	}

	void ReadBoundaries()
	{
		boundaries.resize(tables.groups.size());
		hasLeaf.assign(tables.groups.size(), 0u);
		channels.assign(tables.groups.size(), 0u);
		for (const HierarchyPage& page : hierarchy) {
			for (const uint32_t n : page.nodes) {
				const ClusterLODNode& node = tables.nodes[n];
				if (node.range.kind == CLOD_NODE_INTERNAL) continue;
				const uint32_t g = node.range.ownerGroupId;
				const ClusterLODTraversalMetric& metric = node.traversalMetric;
				Boundary boundary{ metric.lodBoundingSphere, metric.maxQuadricError, metric.maxMeasuredGeometricError, metric.maxAppearanceError };
				// A leaf of a group that both branches share has the larger of its two errors.
				if (tables.groups[g].branchGroupId >= 0) boundary.quadric = LeafErrorOfGroupError(tables.groups[g].bounds.error);
				if ((metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) == 0u) boundary.measured = boundary.quadric, boundary.appearance = 0.0f;
				if (hasLeaf[g] != 0u && std::memcmp(&boundary, &boundaries[g], sizeof(boundary)) != 0) Fail(std::format("the leaves of group {} differ in their bounds or errors", g));
				boundaries[g] = boundary;
				hasLeaf[g] = 1u;
				channels[g] = (metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u ? 1u : 0u;
			}
		}
		for (uint32_t g = 0; g < tables.groups.size(); ++g) {
			if (firstPageOf[g] != kNone && hasLeaf[g] == 0u) Fail(std::format("group {} has clusters and no leaf", g));
		}
	}

	Boundary VoxelBoundary(uint32_t group) const
	{
		Boundary boundary = boundaries[group];
		if (const int32_t shadow = tables.groups[group].branchGroupId; shadow >= 0) {
			const clodBounds& bounds = tables.groups[static_cast<size_t>(shadow)].bounds;
			boundary.sphere = { bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius };
			boundary.quadric = LeafErrorOfGroupError(bounds.error);
			if (channels[group] == 0u) boundary.measured = boundary.quadric;
		}
		return boundary;
	}

	void AssignEntries()
	{
		// The base, its first page as the root when the hierarchy fits in beside it; the other pages; the hierarchy's further pages.
		std::vector<uint32_t> order;
		for (uint32_t p = 0; p < clusterPages.size(); ++p) if (clusterPages[p].whollyBase) order.push_back(p);
		const size_t basePages = order.size();
		for (uint32_t p = 0; p < clusterPages.size(); ++p) if (!clusterPages[p].whollyBase) order.push_back(p);
		rootHasClusters = basePages != 0u && RootFits(order.front(), clusterPages.size() + hierarchy.size() - 1u);
		const size_t entries = clusterPages.size() + hierarchy.size() - (rootHasClusters ? 1u : 0u);
		if (entries > CLOD_PART_MAX_ENTRIES) Fail(std::format("{} pages: a part has at most {}", entries, CLOD_PART_MAX_ENTRIES));

		entryOfPage.assign(clusterPages.size(), kNone);
		index.pages.resize(entries);
		index.pageNumbers.assign(entries, PartIndex::kNoPage);
		uint32_t entry = rootHasClusters ? 0u : 1u;
		index.pages[0].kind = CLOD_HIERARCHY_PAGE_MAGIC;
		for (const uint32_t p : order) {
			entryOfPage[p] = entry;
			index.pageNumbers[entry] = p;
			index.pages[entry].kind = clusterPages[p].voxel ? CLOD_VOXEL_PAGE_MAGIC : CLOD_TRIANGLE_PAGE_MAGIC;
			index.pages[entry].flags = BaseFlags(clusterPages[p].base);
			++entry;
		}
		hierarchyEntries.assign(hierarchy.size(), 0u);
		for (size_t h = 1; h < hierarchy.size(); ++h) {
			index.pages[entry].kind = CLOD_HIERARCHY_PAGE_MAGIC;
			hierarchyEntries[h] = entry++;
		}
		for (const std::vector<uint32_t>& of : pagesOf) {
			for (size_t i = 0; of.size() > 1u && i < of.size(); ++i) {
				PartIndexPage& page = index.pages[entryOfPage[of[i]]];
				page.setPlace = Narrow(i, "a page's place in its group");
				page.setCount = Narrow(of.size(), "a group's page count");
			}
		}
		// The way to the base's leaves is part of the base, whatever branch it is of. So is the way to a portal: its part's pages, whose being
		// in is what hides the clusters above, wait for no page of this part.
		std::vector<uint32_t> baseWay(hierarchy.size(), 0u);
		for (size_t h = hierarchy.size(); h-- > 1u;) {
			for (const uint32_t n : hierarchy[h].nodes) {
				const ClusterLODNodeRange& range = tables.nodes[n].range;
				if (range.kind != CLOD_NODE_INTERNAL) baseWay[h] |= baseBranches[range.ownerGroupId];
				if (range.kind == CLOD_NODE_PORTAL) baseWay[h] |= ClusterLODGroupBranches(tables.groups[range.ownerGroupId].flags);
			}
			for (const uint32_t parent : hierarchy[h].parentPages) baseWay[parent] |= baseWay[h]; // earlier pages: still to come
			index.pages[hierarchyEntries[h]].flags = BaseFlags(baseWay[h]);
		}
		index.pages[0].flags = static_cast<uint16_t>((rootHasClusters ? index.pages[0].flags : 0u) | CLOD_PAGE_FLAG_ROOT | CLOD_PAGE_FLAG_BASE_TRIANGLE | CLOD_PAGE_FLAG_BASE_VOXEL);

		uint32_t number = 0;
		bool sameNumbers = true;
		for (const HierarchyPage& page : hierarchy) {
			for (const uint32_t n : page.nodes) {
				sameNumbers &= n == number++;
				index.nodeNumbers.push_back(n);
			}
		}
		if (sameNumbers) index.nodeNumbers.clear();
	}

	static uint16_t BaseFlags(uint32_t branches)
	{
		return static_cast<uint16_t>(((branches & CLOD_BRANCH_TRIANGLE) != 0u ? CLOD_PAGE_FLAG_BASE_TRIANGLE : 0u) | ((branches & CLOD_BRANCH_VOXEL) != 0u ? CLOD_PAGE_FLAG_BASE_VOXEL : 0u));
	}

	// Whether a page of clusters can hold the root page's sections too. An upper bound, since links are not known yet.
	bool RootFits(uint32_t page, size_t entries) const
	{
		uint64_t bytes = pages[page].size() + entries * 4u + size_t{ 8u } * CLOD_PAGE_SECTION_UNIT + ReferenceRows() * sizeof(CLodPartReference);
		uint32_t linkRecords = 0;
		for (const uint32_t n : hierarchy[0].nodes) {
			const ClusterLODNode& node = tables.nodes[n];
			bytes += sizeof(CLodPageNode);
			if (!tables.nodeSkinningInfos.empty()) bytes += sizeof(CLodPageNodeSkinning) + size_t{ tables.nodeSkinningInfos[n].boneCount } * 4u;
			if (node.range.kind == CLOD_NODE_INTERNAL) continue;
			if (tables.groups[node.range.ownerGroupId].branchGroupId >= 0) bytes += sizeof(CLodVoxelBoundary);
			linkRecords += LinkRecordsOf(node);
			if (node.range.kind != CLOD_NODE_PORTAL) continue;
			bytes += sizeof(CLodPortalRecord) + sizeof(CLodPartInstanceRecord);
			const uint32_t transform = tables.assemblyInstances[node.range.indexOrOffset].transformIndex;
			if (transform < tables.assemblyBoneRemaps.size()) bytes += size_t{ tables.assemblyBoneRemaps[transform].remapIndexCount } * 4u;
		}
		// Its clusters' runs and links: the builders leave room for them in a page (PageUnit::partBytes), which is what is compared here.
		size_t slots = 0;
		std::unordered_map<uint32_t, uint32_t> refined; // sets, by their last group, and their most link records
		for (const uint32_t group : clusterPages[page].groups) {
			slots += tables.groups[group].segmentCount * 7u + 1u;
			for (uint32_t s = tables.groups[group].firstSegment; s < tables.groups[group].firstSegment + tables.groups[group].segmentCount; ++s) {
				if (tables.segments[s].refinedGroup < 0) continue;
				const std::vector<uint32_t> set = SetOf(static_cast<uint32_t>(tables.segments[s].refinedGroup));
				refined.emplace(set.back(), set.size() > 1u || IsLink(set.back()) ? 6u : 2u);
			}
		}
		bytes += slots * sizeof(CLodPageRun) + linkRecords * sizeof(CLodLink);
		for (const auto& [group, records] : refined) linkRecords += records;
		return bytes <= CLOD_PAGE_SIZE && linkRecords <= kMaxLinkRecords;
	}

	void CollectDependencies()
	{
		std::vector<std::map<uint32_t, uint32_t>> waits(index.pages.size()); // by entry: the entries it waits for and their branches
		const auto wait = [&](uint32_t entry, uint32_t for_, uint32_t branches) {
			branches &= ~(PartPageBaseBranches(index.pages[entry]) | PartPageBaseBranches(index.pages[for_]));
			entry -= index.pages[entry].setPlace;
			for_ -= index.pages[for_].setPlace;
			if (entry != for_ && branches != 0u) waits[entry][for_] |= branches;
		};
		for (uint32_t g = 0; g < tables.groups.size(); ++g) {
			if (firstPageOf[g] == kNone) continue;
			const uint32_t entry = entryOfPage[firstPageOf[g]], branches = ClusterLODGroupBranches(tables.groups[g].flags);
			const auto waitFor = [&](const ClusterLODGroupRelation& relation, uint32_t branch) {
				if ((branches & branch) == 0u) return;
				for (const uint32_t parent : relation.Of(g)) if (firstPageOf[parent] != kNone) wait(entry, entryOfPage[firstPageOf[parent]], branches & branch);
			};
			if (parents.forked) {
				waitFor(parents.triangle, CLOD_BRANCH_TRIANGLE);
				waitFor(parents.voxel, CLOD_BRANCH_VOXEL);
			} else {
				waitFor(parents.triangle, CLOD_BRANCH_ALL);
			}
		}
		for (uint32_t h = 0; h < hierarchy.size(); ++h) {
			for (const uint32_t parent : hierarchy[h].parentPages) wait(hierarchyEntries[h], hierarchyEntries[parent], CLOD_BRANCH_ALL);
			for (const uint32_t n : hierarchy[h].nodes) {
				const ClusterLODNodeRange& range = tables.nodes[n].range;
				if (range.kind == CLOD_NODE_INTERNAL || firstPageOf[range.ownerGroupId] == kNone) continue;
				wait(entryOfPage[firstPageOf[range.ownerGroupId]], hierarchyEntries[h], ClusterLODGroupBranches(tables.groups[range.ownerGroupId].flags));
			}
		}
		for (size_t entry = 0; entry < waits.size(); ++entry) {
			index.pages[entry].firstDependency = static_cast<uint32_t>(index.dependencies.size());
			index.pages[entry].dependencyCount = Narrow(waits[entry].size(), "a page's dependency count");
			for (const auto& [on, branches] : waits[entry]) index.dependencies.push_back(PackPartDependency(on, branches));
		}
	}

	std::vector<uint32_t> SetOf(uint32_t group) const { return GroupsUsedTogether(tables.groups, group); }

	PartTargets& TargetsOf(uint32_t reference)
	{
		auto& found = targetsOf[reference];
		if (found) return *found;
		if (reference == 0u) {
			std::vector<uint32_t> entries(tables.groups.size(), PartTargets::kNoEntry);
			for (uint32_t g = 0; g < entries.size(); ++g) if (firstPageOf[g] != kNone) entries[g] = entryOfPage[firstPageOf[g]];
			found = std::make_unique<PartTargets>(tables, index, std::move(entries));
			return *found;
		}
		ReferencedPart other;
		if (source) other = source(tables.externalParts[reference - 1u]);
		if (other.tables == nullptr) {
			found = std::make_unique<PartTargets>();
			return *found;
		}
		index.referenceContent[reference - 1u] = other.index->contentHash;
		found = std::make_unique<PartTargets>(*other.tables, *other.index, PartTargets::EntriesOf(*other.tables, *other.index));
		found->owner = other.owner;
		return *found;
	}
	std::map<uint32_t, std::unique_ptr<PartTargets>> targetsOf; // 0: this part, else 1 + the reference
	std::unordered_map<uint32_t, std::vector<uint32_t>> portalsOf; // by link group

	// What must be in before what replaces a set's clusters can show, in one branch.
	std::vector<uint32_t> SetTargets(const std::vector<uint32_t>& set, uint32_t branch, bool& allTriangles)
	{
		std::vector<uint32_t> out;
		const auto add = [&](uint32_t reference, uint32_t entry) {
			const uint32_t word = CLodPackEntryName(entry, reference);
			if (!std::ranges::contains(out, word)) out.push_back(word);
		};
		for (const uint32_t group : set) {
			if (parents.forked && (ClusterLODGroupBranches(tables.groups[group].flags) & branch) == 0u) continue;
			if (!IsLink(group)) {
				if (firstPageOf[group] == kNone) Fail(std::format("clusters refine into group {}, which has none", group));
				const uint32_t entry = entryOfPage[firstPageOf[group]];
				add(0u, (PartPageBaseBranches(index.pages[entry]) & branch) != 0u ? 0u : entry);
				allTriangles &= GroupIsTraced(tables, group);
				continue;
			}
			for (const uint32_t p : portalsOf[group]) {
				const ClusterLODAssemblyInstance& portal = tables.assemblyInstances[p];
				const bool other = (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
				const uint32_t reference = other ? portal.stackDepth + 1u : 0u;
				PartTargets& targets = TargetsOf(reference);
				const PartTargets::Entered entered = targets.Enter(other ? PartTargets::kWholePart : portal.targetNode, tables.portalEntryErrors[p], branch);
				allTriangles &= entered.allTriangles;
				for (const uint32_t entry : entered.entries) add(reference, entry);
				// Portals behind this one, within this part: what they enter must be in too.
				for (const uint32_t behind : entered.linkGroups) {
					for (const uint32_t word : SetTargets({ behind }, branch, allTriangles)) if (!std::ranges::contains(out, word)) out.push_back(word);
				}
			}
		}
		if (out.size() > CLOD_LINK_MAX_TARGETS) Fail(std::format("the clusters that refine into group {} wait for {} pages", set.back(), out.size()));
		return out;
	}

	const Link& LinkTo(uint32_t group)
	{
		const std::vector<uint32_t> set = SetOf(group);
		const uint32_t last = set.back();
		if (const auto found = links.find(last); found != links.end()) return found->second;
		if (hasLeaf[last] == 0u) Fail(std::format("clusters refine into group {}, which nothing leads to", last));
		Link link;
		const uint32_t branches = parents.forked ? ClusterLODGroupBranches(tables.groups[last].flags) : CLOD_BRANCH_ALL;
		bool triangles = true, voxelsTriangles = true;
		link.triangle = boundaries[last];
		link.voxel = VoxelBoundary(last);
		if ((branches & CLOD_BRANCH_TRIANGLE) != 0u) link.triangleTargets = SetTargets(set, CLOD_BRANCH_TRIANGLE, triangles);
		if ((branches & CLOD_BRANCH_VOXEL) != 0u) link.voxelTargets = SetTargets(set, CLOD_BRANCH_VOXEL, voxelsTriangles);
		if (branches == CLOD_BRANCH_VOXEL) {
			link.triangle = link.voxel;
			link.triangleTargets = link.voxelTargets;
			triangles = false;
		}
		link.allTriangles = triangles;
		link.hasVoxelLink = branches == CLOD_BRANCH_ALL && (std::memcmp(&link.triangle, &link.voxel, sizeof(Boundary)) != 0 || link.triangleTargets != link.voxelTargets);
		const size_t targets = std::max<size_t>(1u, std::max(link.triangleTargets.size(), link.hasVoxelLink ? link.voxelTargets.size() : 0u));
		link.moreTargets = static_cast<uint32_t>(targets - 1u);
		return links.emplace(last, std::move(link)).first->second;
	}

	// What a leaf's segments refine into, as a link of the page, or 0: nothing, or not the same things under the same condition, so that
	// each cluster has to be asked.
	uint32_t NameRefined(PageLinks& page, uint32_t first, uint32_t last)
	{
		std::vector<uint32_t> sets;
		for (uint32_t s = first; s < last; ++s) {
			if (tables.segments[s].meshletCount == 0u) continue;
			if (tables.segments[s].refinedGroup < 0) return 0u;
			const uint32_t set = SetOf(static_cast<uint32_t>(tables.segments[s].refinedGroup)).back();
			if (!std::ranges::contains(sets, set)) sets.push_back(set);
		}
		if (sets.empty()) return 0u;
		if (sets.size() == 1u) return page.Name(sets.front(), LinkTo(sets.front()));
		std::ranges::sort(sets);
		auto& [number, link] = unions[sets];
		if (!link) {
			number = static_cast<uint32_t>(unions.size()) - 1u;
			link = std::make_unique<Link>(LinkTo(sets.front()));
			for (const uint32_t set : sets) {
				const Link& of = LinkTo(set);
				if (ClusterLODGroupBranches(tables.groups[set].flags) != ClusterLODGroupBranches(tables.groups[sets.front()].flags) || std::memcmp(&of.triangle, &link->triangle, sizeof(Boundary)) != 0 ||
					std::memcmp(&of.voxel, &link->voxel, sizeof(Boundary)) != 0) {
					link->triangleTargets.assign(CLOD_LINK_MAX_TARGETS + 1u, 0u); // no link
					break;
				}
				const auto add = [](std::vector<uint32_t>& to, const std::vector<uint32_t>& from) {
					for (const uint32_t word : from) if (!std::ranges::contains(to, word)) to.push_back(word);
				};
				add(link->triangleTargets, of.triangleTargets);
				add(link->voxelTargets, of.voxelTargets);
				link->hasVoxelLink |= of.hasVoxelLink;
				link->allTriangles &= of.allTriangles;
			}
			link->moreTargets = static_cast<uint32_t>(std::max(link->triangleTargets.size(), link->hasVoxelLink ? link->voxelTargets.size() : 0u)) - 1u;
		}
		return link->moreTargets < CLOD_LINK_MAX_TARGETS ? page.Name(kUnion | number, *link) : 0u;
	}

	// CLOD_PAGE_NODE_FLAG_* of a leaf's or portal's group.
	uint32_t NodeFlags(uint32_t group, bool portal) const
	{
		const uint32_t branches = parents.forked ? ClusterLODGroupBranches(tables.groups[group].flags) : CLOD_BRANCH_ALL;
		const int32_t above = CoarserGroup(tables.groups, group, CLOD_BRANCH_TRIANGLE);
		uint32_t flags = (tables.groups[group].flags & CLOD_GROUP_FLAG_NO_STAND_IN) != 0u ? CLOD_PAGE_NODE_FLAG_NO_STAND_IN : 0u;
		if ((branches & CLOD_BRANCH_TRIANGLE) != 0u) {
			if (above < 0) flags |= CLOD_PAGE_NODE_FLAG_TOP_TRIANGLE;
			else if (portal && (tables.groups[static_cast<size_t>(above)].flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) flags |= CLOD_PAGE_NODE_FLAG_VOXEL_STAND_IN;
		}
		if ((branches & CLOD_BRANCH_VOXEL) != 0u && CoarserGroup(tables.groups, group, CLOD_BRANCH_VOXEL) < 0) flags |= CLOD_PAGE_NODE_FLAG_TOP_VOXEL;
		// Nothing stands for a coarsest portal, or something that has no pages itself: there is nothing that rays could not draw.
		if (portal ? above < 0 || firstPageOf[static_cast<size_t>(above)] == kNone || GroupIsTraced(tables, static_cast<uint32_t>(above)) : GroupIsTraced(tables, group)) flags |= CLOD_PAGE_NODE_FLAG_TRACED;
		return flags;
	}

	uint32_t Level(uint32_t group) const { return static_cast<uint32_t>(std::max(tables.groups[group].depth, 0)); }

	uint32_t RunFlags(uint32_t group) const
	{
		const uint32_t branches = parents.forked ? ClusterLODGroupBranches(tables.groups[group].flags) : CLOD_BRANCH_ALL;
		return ((branches & CLOD_BRANCH_TRIANGLE) != 0u ? CLOD_RUN_FLAG_BRANCH_TRIANGLE : 0u) | ((branches & CLOD_BRANCH_VOXEL) != 0u ? CLOD_RUN_FLAG_BRANCH_VOXEL : 0u) |
			(channels[group] != 0u ? CLOD_RUN_FLAG_CHANNELS : 0u) | (GroupIsTraced(tables, group) ? CLOD_RUN_FLAG_TRACED : 0u);
	}

	// 1 + the boundary's place among the page's, or 0 for a group that has none of its own in the voxel branch.
	uint32_t NameVoxelBoundary(uint32_t group, std::vector<CLodVoxelBoundary>& of) const
	{
		if (tables.groups[group].branchGroupId < 0) return 0u;
		for (size_t i = 0; i < of.size(); ++i) if (of[i].group == group) return static_cast<uint32_t>(i) + 1u;
		const Boundary boundary = VoxelBoundary(group);
		of.push_back({ .sphere = boundary.sphere, .quadricError = boundary.quadric, .measuredError = boundary.measured, .appearanceError = boundary.appearance, .group = group });
		return static_cast<uint32_t>(of.size());
	}

	void MakeRuns()
	{
		index.referenceContent.assign(tables.externalParts.size(), 0u);
		for (const auto& [group, portal] : part.GroupPortals()) portalsOf[group].push_back(portal);
		for (uint32_t p = 0; p < clusterPages.size(); ++p) {
			ClusterPage& page = clusterPages[p];
			const std::span<const std::byte> bytes = pages[p];
			const uint32_t descriptors = LoadAt<uint32_t>(bytes, 8u);
			std::vector<uint32_t> groupOfCluster(page.clusterCount, 0u);
			for (const uint32_t g : page.groups) {
				for (uint32_t s = tables.groups[g].firstSegment; s < tables.groups[g].firstSegment + tables.groups[g].segmentCount; ++s) {
					uint32_t at = 0;
					const ClusterLODGroupSegment& segment = tables.segments[s];
					if (segment.meshletCount == 0u || !ResolveSegmentMeshPage(part, g, segment, at) || at != p) continue;
					std::fill_n(groupOfCluster.begin() + segment.firstMeshletInPage, segment.meshletCount, g);
				}
			}
			for (uint32_t c = 0; c < page.clusterCount; ++c) {
				const uint32_t g = groupOfCluster[c];
				const uint32_t slot = page.voxel ? tables.groups[g].flags >> CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT
					: LoadAt<uint32_t>(bytes, descriptors + size_t{ c } * sizeof(CLodMeshletDescriptor) + offsetof(CLodMeshletDescriptor, materialSlot));
				if (page.runs.empty() || page.runs.back().group != g || CLodRunMaterialSlot(page.runs.back()) != slot) {
					const Boundary& boundary = boundaries[g];
					page.runs.push_back({ .sphere = boundary.sphere, .quadricError = boundary.quadric, .measuredError = boundary.measured, .appearanceError = boundary.appearance,
						.group = g, .clusters = CLodPackClusterRange(c, 0u),
						.kindSlotAndFlags = CLodPackRunKind(slot, page.voxel ? CLOD_CLUSTER_KIND_VOXEL : CLOD_CLUSTER_KIND_TRIANGLE, RunFlags(g)),
						.voxelBoundary = Narrow(NameVoxelBoundary(g, page.boundaries), "a page's voxel boundary"), .representationError = tables.groups[g].representationError });
				}
				page.runs.back().clusters += 1u << 16u;
				page.runOfCluster[c] = static_cast<uint32_t>(page.runs.size()) - 1u;
				if (page.refinedOfCluster[c] >= 0) {
					const uint32_t refined = static_cast<uint32_t>(page.refinedOfCluster[c]);
					const Link& link = LinkTo(refined);
					page.links.Name(SetOf(refined).back(), link);
				}
			}
		}
	}

	void MakeHierarchySections()
	{
		sections.resize(hierarchy.size());
		std::vector<uint32_t> nodeBranches(tables.nodes.size(), 0u); // of all that is below a node
		const auto readBranches = [&](uint32_t n, const auto& self) -> uint32_t {
			if (nodeBranches[n] != 0u) return nodeBranches[n];
			const ClusterLODNodeRange& range = tables.nodes[n].range;
			if (range.kind != CLOD_NODE_INTERNAL) return nodeBranches[n] = ClusterLODGroupBranches(tables.groups[range.ownerGroupId].flags);
			for (uint32_t c = 0; c <= range.countMinusOne; ++c) nodeBranches[n] |= self(range.indexOrOffset + c, self);
			return nodeBranches[n];
		};
		for (uint32_t n = 0; n < nodeBranches.size(); ++n) readBranches(n, readBranches); // embedded meshes have tops of their own
		bool sameNumbers = true;
		uint32_t number = 0;
		for (size_t h = 0; h < hierarchy.size(); ++h) {
			HierarchySections& out = sections[h];
			std::map<std::pair<uint32_t, uint32_t>, uint32_t> instances; // transform and part
			for (const uint32_t n : hierarchy[h].nodes) {
				const ClusterLODNode& node = tables.nodes[n];
				const ClusterLODTraversalMetric& metric = node.traversalMetric;
				CLodPageNode record{ .cullingSphere = metric.cullingSphere, .lodSphere = metric.lodBoundingSphere, .quadricError = metric.maxQuadricError,
					.measuredError = metric.maxMeasuredGeometricError, .appearanceError = metric.maxAppearanceError };
				const uint32_t hasChannels = (metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u ? 1u : 0u;
				if (!tables.nodeSkinningInfos.empty()) {
					const ClusterLODNodeSkinningInfo& info = tables.nodeSkinningInfos[n];
					if (uint64_t{ info.boneListOffset } + info.boneCount > tables.nodeBoneIndices.size()) Fail("a node's bones are out of range");
					out.skinning.push_back({ .firstBone = info.boneCount != 0u ? static_cast<uint32_t>(out.bones.size()) : 0u, .boneCount = info.boneCount, .flags = info.flags });
					out.bones.insert(out.bones.end(), tables.nodeBoneIndices.begin() + info.boneListOffset, tables.nodeBoneIndices.begin() + info.boneListOffset + info.boneCount);
				}
				if (node.range.kind == CLOD_NODE_INTERNAL) {
					const Place child = nodePlaces[node.range.indexOrOffset];
					if (hasChannels == 0u) record.measuredError = record.quadricError, record.appearanceError = 0.0f;
					record.kindAndFlags = CLodPackNodeKind(CLOD_PAGE_NODE_INTERNAL, nodeBranches[n], hasChannels, node.range.countMinusOne + 1u, 0u, 0u, 0u);
					record.target = CLodPackNodeAddress(child.index + CLOD_PAGE_FIRST_NODE_BLOCK, hierarchyEntries[child.page]);
					out.nodes.push_back(record);
					continue;
				}
				const uint32_t g = node.range.ownerGroupId;
				const uint32_t branches = parents.forked ? ClusterLODGroupBranches(tables.groups[g].flags) : CLOD_BRANCH_ALL;
				record.group = g;
				record.quadricError = boundaries[g].quadric, record.measuredError = boundaries[g].measured, record.appearanceError = boundaries[g].appearance;
				const uint32_t boundary = NameVoxelBoundary(g, out.boundaries);
				const std::vector<uint32_t> set = SetOf(g);
				if (node.range.kind == CLOD_NODE_PORTAL) {
					record.kindAndFlags = CLodPackNodeKind(CLOD_PAGE_NODE_PORTAL, branches, hasChannels, 0u, NodeFlags(g, true), Level(g), boundary);
					record.target = static_cast<uint32_t>(out.portals.size());
					out.portalNumbers.push_back(node.range.indexOrOffset);
					sameNumbers &= node.range.indexOrOffset == number++;
					AddPortal(out, instances, node.range.indexOrOffset, set);
					out.nodes.push_back(record);
					continue;
				}
				const bool voxel = node.range.kind == CLOD_NODE_VOXEL_LEAF;
				const auto [first, last] = LeafSegments(node);
				const uint32_t member = set.size() > 1u ? out.links.Name(set.back(), LinkTo(g)) : 0u;
				record.links = CLodPackNodeLinks(member, NameRefined(out.links, first, last));
				uint32_t count = 0, firstPage = kNone, firstCluster = 0, atPage = 0, atCluster = 0;
				for (uint32_t s = first; s < last; ++s) {
					const ClusterLODGroupSegment& segment = tables.segments[s];
					if (segment.meshletCount == 0u) continue;
					uint32_t p = 0;
					ResolveSegmentMeshPage(part, g, segment, p);
					if (firstPage == kNone) {
						firstPage = atPage = p;
						firstCluster = atCluster = segment.firstMeshletInPage;
					} else if (voxel && atCluster == clusterPages[atPage].clusterCount && p == atPage + 1u) {
						atPage = p;
						atCluster = 0u;
					}
					if (p != atPage || segment.firstMeshletInPage != atCluster) Fail(std::format("the clusters of a leaf of group {} do not follow each other", g));
					atCluster += segment.meshletCount;
					count += segment.meshletCount;
				}
				if (firstPage == kNone) Fail(std::format("a leaf of group {} has no clusters", g));
				record.kindAndFlags = CLodPackNodeKind(voxel ? CLOD_PAGE_NODE_VOXELS : CLOD_PAGE_NODE_TRIANGLES, branches, hasChannels, 0u, NodeFlags(g, false), Level(g), boundary);
				record.target = CLodPackRunAddress(clusterPages[firstPage].runOfCluster[firstCluster], entryOfPage[firstPage]);
				record.clusters = CLodPackClusterRange(firstCluster, count);
				out.nodes.push_back(record);
			}
		}
		if (!sameNumbers) for (const HierarchySections& of : sections) index.portalNumbers.insert(index.portalNumbers.end(), of.portalNumbers.begin(), of.portalNumbers.end());
	}

	void AddPortal(HierarchySections& out, std::map<std::pair<uint32_t, uint32_t>, uint32_t>& instances, uint32_t number, const std::vector<uint32_t>& set)
	{
		const ClusterLODAssemblyInstance& portal = tables.assemblyInstances[number];
		const bool other = (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
		const uint32_t reference = other ? portal.stackDepth + 1u : 0u;
		const auto [instance, added] = instances.try_emplace({ portal.transformIndex, reference }, static_cast<uint32_t>(out.instances.size()));
		if (added) {
			const ClusterLODAssemblyTransform& transform = tables.assemblyTransforms[portal.transformIndex];
			CLodPartInstanceRecord record{ .row0 = transform.row0, .row1 = transform.row1, .row2 = transform.row2, .partName = CLodPackPartInstanceName(reference, 0u) };
			if (portal.transformIndex < tables.assemblyTransformMaterialBases.size()) record.materialBase = tables.assemblyTransformMaterialBases[portal.transformIndex];
			if (portal.transformIndex < tables.assemblyBoneRemaps.size()) {
				const ClusterLODAssemblyBoneRemap& remap = tables.assemblyBoneRemaps[portal.transformIndex];
				record.skinBase = Narrow(remap.skinBase, "a skin base");
				if (remap.remapIndexCount != 0u) {
					if (uint64_t{ remap.remapIndexBase } + remap.remapIndexCount > tables.assemblyBoneRemapIndices.size()) Fail("a bone remap is out of range");
					record.firstBoneRemap = static_cast<uint32_t>(out.remaps.size());
					record.boneRemapCount = Narrow(remap.remapIndexCount, "a bone remap's length");
					const auto from = tables.assemblyBoneRemapIndices.begin() + remap.remapIndexBase;
					out.remaps.insert(out.remaps.end(), from, from + remap.remapIndexCount);
				}
			}
			out.instances.push_back(record);
		}
		const Place target = other ? Place{ 0u, 0u } : nodePlaces[portal.targetNode];
		const uint32_t branches = parents.forked ? ClusterLODGroupBranches(tables.groups[set.front()].flags) : CLOD_BRANCH_ALL;
		const auto sourceEntry = [&](uint32_t branch) {
			const int32_t above = CoarserGroup(tables.groups, set.front(), (branches & branch) != 0u ? branch : branches);
			return above >= 0 && firstPageOf[static_cast<size_t>(above)] != kNone ? static_cast<uint16_t>(entryOfPage[firstPageOf[static_cast<size_t>(above)]]) : uint16_t{ CLOD_PORTAL_SLOT_NONE };
		};
		out.portals.push_back({
			.instance = Narrow(instance->second, "a page's part instance"),
			.link = Narrow(out.links.Name(set.back(), LinkTo(set.back())), "a link's name"),
			.node = CLodPackPortalNode(target.index + CLOD_PAGE_FIRST_NODE_BLOCK, other ? 0u : hierarchyEntries[target.page], portal.flags & ~CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL),
			.sourceEntry = sourceEntry(CLOD_BRANCH_TRIANGLE),
			.voxelSourceEntry = sourceEntry(CLOD_BRANCH_VOXEL),
			.entryError = tables.portalEntryErrors[number] });
	}

	uint32_t ReferenceRows() const { return static_cast<uint32_t>((tables.externalParts.size() + CLOD_PART_REFERENCE_ROWS - 1u) / CLOD_PART_REFERENCE_ROWS) * CLOD_PART_REFERENCE_ROWS; }

	CLodPartSectionsCounts CountsOf(uint32_t entry) const
	{
		CLodPartSectionsCounts counts;
		if (entry == 0u) {
			counts.directoryEntries = static_cast<uint32_t>(index.pages.size());
			counts.references = ReferenceRows();
		}
		size_t boundariesOfPage = 0;
		if (const HierarchySections* of = SectionsOf(entry)) {
			counts.nodes = static_cast<uint32_t>(of->nodes.size());
			counts.skinnedNodes = static_cast<uint32_t>(of->skinning.size());
			counts.nodeBones = static_cast<uint32_t>(of->bones.size());
			counts.instances = static_cast<uint32_t>(of->instances.size());
			counts.portals = static_cast<uint32_t>(of->portals.size());
			counts.boneRemaps = static_cast<uint32_t>(of->remaps.size());
			counts.links = of->links.records;
			boundariesOfPage = of->boundaries.size();
		}
		if (const uint32_t p = index.pageNumbers[entry]; p != PartIndex::kNoPage) {
			counts.runs = static_cast<uint32_t>(clusterPages[p].runs.size());
			counts.links += clusterPages[p].links.records;
			boundariesOfPage += clusterPages[p].boundaries.size();
		}
		counts.voxelBoundaries = static_cast<uint32_t>(boundariesOfPage);
		return counts;
	}

	const HierarchySections* SectionsOf(uint32_t entry) const
	{
		if (entry == 0u) return &sections[0];
		const size_t firstHierarchy = index.pages.size() - (hierarchy.size() - 1u);
		return entry >= firstHierarchy ? &sections[entry - firstHierarchy + 1u] : nullptr;
	}

	void CheckSizes()
	{
		for (uint32_t entry = 0; entry < index.pages.size(); ++entry) {
			const CLodPartSectionsPlan plan = CLodPlanPartSections(CountsOf(entry));
			uint64_t bytes = plan.endBytes;
			if (const uint32_t p = index.pageNumbers[entry]; p != PartIndex::kNoPage) bytes += pages[p].size() - BareStart(p);
			if (bytes > CLOD_PAGE_SIZE) Fail(std::format("entry {} takes {} bytes, more than a page", entry, bytes));
		}
	}

	// Where a builder's page's clusters start: behind the part sections it may still have from an earlier file.
	size_t BareStart(uint32_t page) const
	{
		PartSections old;
		std::string error;
		if (!PartSections::Parse(pages[page], old, &error)) Fail(std::format("page {}: {}", page, error));
		return static_cast<size_t>(old.Plan().endBytes);
	}

	// Moves a cluster section's offset, 0 staying "none".
	static void Shift(std::span<std::byte> page, size_t at, int64_t by)
	{
		if (const uint32_t offset = LoadAt<uint32_t>(page, at); offset != 0u) StoreAt(page, at, static_cast<uint32_t>(offset + by));
	}

	std::vector<std::byte> MakePage(uint32_t entry) const
	{
		const CLodPartSectionsCounts counts = CountsOf(entry);
		const CLodPartSectionsPlan plan = CLodPlanPartSections(counts);
		const uint32_t p = index.pageNumbers[entry];
		const size_t bare = p != PartIndex::kNoPage ? BareStart(p) : 0u;
		std::vector<std::byte> out(static_cast<size_t>(plan.endBytes) + (p != PartIndex::kNoPage ? pages[p].size() - bare : 0u), std::byte{ 0 });
		CLodPartPageHeader header = CLodMakePartSectionsHeader(counts, plan);
		header.vertexFlags = tables.vertexFlags;
		header.entry = static_cast<uint16_t>(entry);
		header.flags = index.pages[entry].flags;
		header.materialSlotCount = Narrow(std::max(tables.materialSlotCount, 1u), "a part's material slot count");
		StoreAt(out, kPartHeaderAt, header);

		const auto store = [&](uint32_t section, const auto& records, size_t first = 0) {
			for (size_t i = 0; i < records.size(); ++i) StoreAt(out, section + (first + i) * sizeof(records[i]), records[i]);
		};
		uint32_t firstLink = 0, firstBoundary = 0;
		if (const HierarchySections* of = SectionsOf(entry)) {
			store(plan.nodes, of->nodes);
			store(plan.nodeSkinning, of->skinning);
			store(plan.nodeBones, of->bones);
			store(plan.voxelBoundaries, of->boundaries);
			store(plan.instances, of->instances);
			store(plan.portals, of->portals);
			store(plan.boneRemaps, of->remaps);
			of->links.Write(out, plan.links);
			firstLink = of->links.records;
			firstBoundary = static_cast<uint32_t>(of->boundaries.size());
		}
		if (p == PartIndex::kNoPage) {
			StoreAt(out, 0u, CLodMakeHierarchyPageHeader({}, {}));
			StoreAt(out, kPartHeaderAt + offsetof(CLodPartPageHeader, contentStamp), PageContentStamp(out));
			return out;
		}

		const ClusterPage& page = clusterPages[p];
		std::vector<CLodPageRun> runs = page.runs;
		for (CLodPageRun& run : runs) if (run.voxelBoundary != 0u) run.voxelBoundary = static_cast<uint16_t>(run.voxelBoundary + firstBoundary);
		store(plan.runs, runs);
		store(plan.voxelBoundaries, page.boundaries, firstBoundary);
		if (page.links.records != 0u) page.links.Write(out, plan.links + firstLink * static_cast<uint32_t>(sizeof(CLodLink)));

		// The clusters as the builder wrote them, moved behind the part sections.
		const int64_t by = static_cast<int64_t>(plan.endBytes) - static_cast<int64_t>(bare);
		std::memcpy(out.data(), pages[p].data(), kPartHeaderAt);
		std::memcpy(out.data() + plan.endBytes, pages[p].data() + bare, pages[p].size() - bare);
		const auto cluster = [&](size_t at, uint32_t c) {
			uint32_t word = LoadAt<uint32_t>(out, at + offsetof(CLodClusterCullHeader, kindFlagsAndBoneCount)) & 0xFFFFu;
			if (page.refinedOfCluster[c] >= 0) {
				const uint32_t name = page.links.names.at(SetOf(static_cast<uint32_t>(page.refinedOfCluster[c])).back());
				word |= CLodPackLinkName(CLodLinkNameIndex({ name }) + firstLink, CLodLinkNameMoreTargets({ name }), CLodLinkNameHasVoxelLink({ name }), CLodLinkNameAllTriangles({ name })) << 16u;
			}
			StoreAt(out, at + offsetof(CLodClusterCullHeader, kindFlagsAndBoneCount), word);
		};
		if (page.voxel) {
			Shift(out, offsetof(CLodVoxelPageHeader, descriptorOffset), by);
			Shift(out, offsetof(CLodVoxelPageHeader, boneIndexStreamOffset), by);
			Shift(out, offsetof(CLodVoxelPageHeader, cubeRecordsOffset), by);
			Shift(out, offsetof(CLodVoxelPageHeader, attributeSamplesOffset), by);
			const CLodVoxelPageHeader moved = LoadAt<CLodVoxelPageHeader>(out, 0u);
			for (uint32_t c = 0; c < page.clusterCount; ++c) {
				const size_t at = moved.descriptorOffset + size_t{ c } * sizeof(CLodVoxelClusterRecord);
				cluster(at, c);
				StoreAt(out, at + offsetof(CLodVoxelClusterRecord, run), static_cast<uint16_t>(page.runOfCluster[c]));
				// The builder may have renamed what the clusters refine into after it wrote the page (a fork's voxel branch).
				const CLodVoxelClusterRecord record = LoadAt<CLodVoxelClusterRecord>(out, at);
				if (record.refinedGroup == page.refinedOfCluster[c]) continue;
				StoreAt(out, at + offsetof(CLodVoxelClusterRecord, refinedGroup), page.refinedOfCluster[c]);
				for (uint32_t cube = record.firstCube; cube < record.firstCube + record.cubeCount; ++cube) {
					const size_t cubeAt = moved.cubeRecordsOffset + size_t{ cube } * sizeof(CLodVoxelCubeRecord) + offsetof(CLodVoxelCubeRecord, refinedGroup);
					if (cubeAt + sizeof(int32_t) > out.size()) Fail(std::format("page {}'s cluster {} has cubes outside it", p, c));
					if (LoadAt<int32_t>(out, cubeAt) == record.refinedGroup) StoreAt(out, cubeAt, page.refinedOfCluster[c]);
				}
			}
		} else {
			for (const size_t field : { offsetof(CLodPageHeader, descriptorOffset), offsetof(CLodPageHeader, boneIndexStreamOffset), offsetof(CLodPageHeader, attributeDescriptorOffset),
				offsetof(CLodPageHeader, positionArrayOffset), offsetof(CLodPageHeader, normalArrayOffset), offsetof(CLodPageHeader, colorArrayOffset), offsetof(CLodPageHeader, jointArrayOffset),
				offsetof(CLodPageHeader, weightArrayOffset), offsetof(CLodPageHeader, attributeBitstreamDirectoryOffset), offsetof(CLodPageHeader, triangleStreamOffset), offsetof(CLodPageHeader, tangentFrameArrayOffset) }) {
				Shift(out, field, by);
			}
			const CLodPageHeader moved = LoadAt<CLodPageHeader>(out, 0u);
			for (uint32_t c = 0; c < page.clusterCount; ++c) {
				const size_t at = moved.descriptorOffset + size_t{ c } * sizeof(CLodMeshletDescriptor);
				cluster(at, c);
				StoreAt(out, at + offsetof(CLodMeshletDescriptor, run), page.runOfCluster[c]);
				if (moved.attributeSetCount == 0u) continue;
				const size_t set0 = moved.attributeDescriptorOffset + size_t{ c } * moved.attributeSetCount * sizeof(CLodMeshletAttributeDescriptor);
				Shift(out, set0 + offsetof(CLodMeshletAttributeDescriptor, uvRemapOffset), by);
				Shift(out, set0 + offsetof(CLodMeshletAttributeDescriptor, normalSpreadOffset), by);
			}
			for (uint32_t set = 0; set < moved.attributeSetCount; ++set) Shift(out, moved.attributeBitstreamDirectoryOffset + size_t{ set } * 4u, by);
		}
		StoreAt(out, kPartHeaderAt + offsetof(CLodPartPageHeader, contentStamp), PageContentStamp(out));
		return out;
	}
};

PartEncoder::PartEncoder() = default;
PartEncoder::~PartEncoder() = default;

std::unique_ptr<PartEncoder> PartEncoder::Create(const ClusterLODPrebuiltData& tables, std::span<const std::vector<std::byte>> pages,
	const ReferencedPartSource& references, std::string& outError)
{
	try {
		std::unique_ptr<PartEncoder> encoder(new PartEncoder());
		encoder->m_impl = std::make_unique<Impl>(tables, pages, references);
		return encoder;
	} catch (const std::exception& e) { // a contradiction, or a value the format has no room for
		outError = e.what();
		return nullptr;
	}
}

uint32_t PartEncoder::EntryCount() const { return static_cast<uint32_t>(m_impl->index.pages.size()); }
const PartIndex& PartEncoder::Index() const { return m_impl->index; }
std::vector<std::byte> PartEncoder::Page(uint32_t entry) const { return m_impl->MakePage(entry); }

uint32_t PageContentStamp(std::span<const std::byte> page)
{
	constexpr size_t kStampAt = kPartHeaderAt + offsetof(CLodPartPageHeader, contentStamp);
	std::array<std::byte, kPartHeaderAt + sizeof(CLodPartPageHeader)> headers{};
	const size_t inHeaders = std::min(page.size(), headers.size());
	std::memcpy(headers.data(), page.data(), inHeaders);
	std::memset(headers.data() + kStampAt, 0, sizeof(uint32_t));
	const uint32_t first = PageChecksum(std::span<const std::byte>(headers).first(inHeaders)), rest = PageChecksum(page.subspan(inHeaders));
	return std::max(std::rotl(first, 7) ^ rest, 1u);
}

}
