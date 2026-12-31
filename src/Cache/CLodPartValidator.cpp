#include <ORGClusterLOD/CLodPartFile.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <map>
#include <unordered_map>

#include <oneapi/tbb/parallel_for.h>

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodPartView.h>

#include "Cache/CLodPartTargets.h"

namespace org::clod::CLodCache {

std::string FindIndexError(const PartIndex& index, size_t tablePages)
{
	const size_t count = index.pages.size();
	if (count == 0u || count > CLOD_PART_MAX_ENTRIES) return std::format("{} pages, of at least 1 and at most {}", count, CLOD_PART_MAX_ENTRIES);
	if (index.pageNumbers.size() != count) return "the page numbers do not match the pages";
	std::vector<uint8_t> seen(tablePages, 0u);
	size_t numbered = 0;
	for (size_t entry = 0; entry < count; ++entry) {
		const PartIndexPage& page = index.pages[entry];
		if (page.kind != CLOD_TRIANGLE_PAGE_MAGIC && page.kind != CLOD_VOXEL_PAGE_MAGIC && page.kind != CLOD_HIERARCHY_PAGE_MAGIC) return std::format("entry {} is of no known kind", entry);
		if (page.bytes < sizeof(CLodPageHeader) + sizeof(CLodPartPageHeader) || page.bytes > CLOD_PAGE_SIZE) return std::format("entry {} has {} bytes", entry, page.bytes);
		if (((page.flags & CLOD_PAGE_FLAG_ROOT) != 0u) != (entry == 0u)) return std::format("entry {}: the root page is the first, and only that", entry);
		if (page.setCount == 0u || page.setPlace >= page.setCount || entry < page.setPlace || entry - page.setPlace + page.setCount > count) return std::format("entry {} is page {} of {} of a group", entry, page.setPlace, page.setCount);
		for (size_t i = 0; page.setPlace == 0u && i < page.setCount; ++i) {
			if (index.pages[entry + i].setPlace != i || index.pages[entry + i].setCount != page.setCount) return std::format("entry {}: a group's pages do not follow each other", entry);
		}
		if (page.setPlace != 0u && index.pages[entry - page.setPlace].setPlace != 0u) return std::format("entry {}: a group's pages do not follow each other", entry);
		if (uint64_t{ page.firstDependency } + page.dependencyCount > index.dependencies.size()) return std::format("entry {}'s dependencies are out of range", entry);
		const uint32_t number = index.pageNumbers[entry];
		if ((number == PartIndex::kNoPage) != (page.kind == CLOD_HIERARCHY_PAGE_MAGIC)) return std::format("entry {}: pages with clusters have a number, and only those", entry);
		if (number == PartIndex::kNoPage) continue;
		if (number >= tablePages || seen[number]++ != 0u) return std::format("entry {}'s number is out of range or taken", entry);
		++numbered;
	}
	if (numbered != tablePages) return std::format("{} of {} pages have an entry", numbered, tablePages);
	for (const uint32_t dependency : index.dependencies) {
		if (PartDependencyEntry(dependency) >= count) return "a dependency is out of range";
		if (PartDependencyBranches(dependency) == 0u || PartDependencyBranches(dependency) > CLOD_BRANCH_ALL) return "a dependency is of no branch";
	}
	return {};
}

namespace {
	constexpr uint32_t kNone = 0xFFFFFFFFu;
	struct Stop {};

	template <typename T>
	bool SameBits(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

	struct Boundary
	{
		DirectX::XMFLOAT4 sphere{};
		float quadric = 0.0f, measured = 0.0f, appearance = 0.0f;
	};
	template <typename Record>
	Boundary BoundaryOf(const Record& record) { return { record.sphere, record.quadricError, record.measuredError, record.appearanceError }; }

	struct Cluster
	{
		uint32_t kind = 0, link = 0, run = 0, slot = 0;
		int32_t refined = -1;
		uint32_t group = kNone;
		uint8_t covered = 0;
	};
	struct Page
	{
		PartSections part;
		PageKind kind = PageKind::Invalid;
		std::vector<Cluster> clusters;
		std::vector<uint8_t> nodeSeen;
		std::vector<uint32_t> groups; // with clusters in it
	};
	struct Leaf
	{
		bool found = false;
		uint32_t branches = 0;
		bool channels = false;
		Boundary own, voxel;
	};

	struct Validator
	{
		const ClusterLODPrebuiltData& tables;
		const PartIndex& index;
		const std::function<std::span<const std::byte>(uint32_t)>& bytesOf;
		const ReferencedPartSource& references;
		const size_t maxFindings;
		std::vector<std::string> findings;

		std::vector<Page> pages;
		std::vector<Leaf> leaves;           // by group
		std::vector<uint32_t> firstEntryOf; // by group, kNone without clusters
		std::vector<uint32_t> clustersOf;   // by group: how many, on all its pages
		std::vector<uint32_t> hierarchyParents; // pairs of a node page and a page that leads to it
		std::vector<std::pair<uint32_t, uint32_t>> leafPages; // a group, and a node page with its leaf
		ClusterLODGroupParents parents;
		std::vector<uint32_t> base;

		template <typename... Args>
		void Report(std::format_string<Args...> text, Args&&... args)
		{
			findings.push_back(std::format(text, std::forward<Args>(args)...));
			if (findings.size() >= maxFindings) throw Stop{};
		}
		// What follows a stage relies on what it checked.
		void EndStage() const
		{
			if (!findings.empty()) throw Stop{};
		}

		void Run()
		{
			if (const std::string error = FindIndexError(index, tables.pageDiskLocators.size()); !error.empty()) Report("index: {}", error);
			EndStage();
			try {
				CheckPartTables(tables, tables.pageDiskLocators.size());
			} catch (const std::exception& e) {
				Report("tables: {}", e.what());
			}
			EndStage();
			parents = CollectClusterLODGroupParents(tables.groups, tables.segments);
			CheckPages();
			EndStage();
			CheckRuns();
			EndStage();
			CheckHierarchy();
			EndStage();
			CheckTables();
			EndStage();
			base = ClusterLODBaseBranches(tables.groups, parents, tables.nodes, CLodPartView(tables).TopNode());
			CheckGroupPages();
			CheckDependencies();
			EndStage();
			CheckLinks();
		}

		// Pages do not depend on each other here, and hashing them is most of the work.
		void CheckPages()
		{
			pages.resize(index.pages.size());
			std::vector<std::vector<std::string>> found(pages.size());
			tbb::parallel_for(size_t{ 0 }, pages.size(), [&](size_t entry) { CheckPage(static_cast<uint32_t>(entry), found[entry]); });
			for (std::vector<std::string>& ofPage : found) for (std::string& finding : ofPage) Report("{}", finding);
		}

		void CheckPage(uint32_t entry, std::vector<std::string>& found)
		{
			const auto note = [&]<typename... Args>(std::format_string<Args...> text, Args&&... args) { found.push_back(std::format(text, std::forward<Args>(args)...)); };
			Page& page = pages[entry];
			const PartIndexPage& place = index.pages[entry];
			const std::span<const std::byte> bytes = bytesOf(entry);
			if (bytes.size() != place.bytes) {
				note("entry {}: {} bytes instead of {}", entry, bytes.size(), place.bytes);
				return;
			}
			if (PageChecksum(bytes) != place.checksum) note("entry {}: its checksum differs", entry);
			page.kind = GetPageKind(bytes);
			std::string error;
			if (LoadMagic(bytes) != place.kind) {
				note("entry {}: not of the kind that the index says", entry);
			} else if (page.kind == PageKind::Triangle) {
				if (TrianglePage triangles; TrianglePage::Parse(bytes, triangles, &error)) {
					page.part = triangles.Part();
					for (uint32_t c = 0; c < triangles.MeshletCount(); ++c) {
						const TriangleMeshlet meshlet = triangles.Meshlet(c);
						const CLodClusterCullHeader cull{ .kindFlagsAndBoneCount = meshlet.descriptor.kindFlagsAndBoneCount };
						page.clusters.push_back({ .kind = CLodClusterCullKind(cull), .link = CLodClusterCullLink(cull), .run = meshlet.descriptor.run, .slot = meshlet.descriptor.materialSlot, .refined = meshlet.refinedGroup });
					}
				}
			} else if (page.kind == PageKind::Voxel) {
				if (VoxelPage voxels; VoxelPage::Parse(bytes, voxels, &error)) {
					page.part = voxels.Part();
					for (uint32_t c = 0; c < voxels.ClusterCount(); ++c) {
						const CLodVoxelClusterRecord cluster = voxels.Cluster(c);
						const CLodClusterCullHeader cull{ .kindFlagsAndBoneCount = cluster.kindFlagsAndBoneCount };
						page.clusters.push_back({ .kind = CLodClusterCullKind(cull), .link = CLodClusterCullLink(cull), .run = cluster.run, .refined = cluster.refinedGroup });
					}
				}
			} else if (PartSections::Parse(bytes, page.part, &error) && page.part.Plan().endBytes != bytes.size()) {
				error = "bytes behind its sections";
			}
			if (!error.empty()) {
				note("entry {}: {}", entry, error);
				return;
			}
			const CLodPartPageHeader& header = page.part.Header();
			if (header.contentStamp != PageContentStamp(bytes)) note("entry {}: its content stamp differs", entry);
			if (header.entry != entry || header.flags != place.flags || header.owner != 0u) note("entry {}: its header is entry {}'s, with flags {:#x} and owner {}", entry, header.entry, header.flags, header.owner);
			if (header.materialSlotCount != std::max(tables.materialSlotCount, 1u) || header.vertexFlags != tables.vertexFlags) note("entry {}: its material slots or vertex flags are not the part's", entry);
			if (header.directoryEntries != (entry == 0u ? pages.size() : 0u)) note("entry {}: a directory of {} pages", entry, header.directoryEntries);
			for (uint32_t i = 0; i < header.directoryEntries; ++i) {
				if (page.part.DirectoryWord(i) != 0u) {
					note("entry {}: its directory is not empty", entry);
					break;
				}
			}
			// Rows of references are counted back from the directory, which is named in blocks of 64 bytes.
			const uint32_t references = page.part.Counts().references;
			if (references % CLOD_PART_REFERENCE_ROWS != 0u || (entry == 0u ? references < tables.externalParts.size() || references >= tables.externalParts.size() + CLOD_PART_REFERENCE_ROWS : references != 0u)) {
				note("entry {}: rows for {} part references, of {}", entry, references, tables.externalParts.size());
			}
			if (page.part.Plan().directory % 64u != 0u || page.part.Plan().instances % 64u != 0u) note("entry {}: its directory or its instances are not on 64 bytes", entry);
			for (uint32_t i = 0; i < references; ++i) {
				if (const CLodPartReference row = page.part.Reference(i); row.part != 0u || row.rootSlot != 0u) {
					note("entry {}: its part references are not empty", entry);
					break;
				}
			}
			if (page.part.Counts().nodes > CLOD_PAGE_MAX_NODES) note("entry {}: {} nodes", entry, page.part.Counts().nodes);
			if (page.kind == PageKind::Hierarchy && (page.part.Counts().runs != 0u || page.part.Counts().nodes == 0u)) note("entry {}: a hierarchy page has nodes and no runs", entry);
			page.nodeSeen.assign(page.part.Counts().nodes, 0u);
		}

		static uint32_t LoadMagic(std::span<const std::byte> bytes)
		{
			uint32_t magic = 0;
			std::memcpy(&magic, bytes.data(), sizeof(magic)); // the index's sizes are at least the headers'
			return magic;
		}

		// 1 + the place of a boundary in the page, 0 for none: whether there is one, and it is the group's.
		bool ReadVoxelBoundary(const Page& page, uint32_t name, uint32_t group, Boundary& out) const
		{
			if (name == 0u) return true;
			if (name > page.part.Counts().voxelBoundaries) return false;
			const CLodVoxelBoundary record = page.part.VoxelBoundary(name - 1u);
			out = BoundaryOf(record);
			return record.group == group;
		}

		void CheckRuns()
		{
			firstEntryOf.assign(tables.groups.size(), kNone);
			clustersOf.assign(tables.groups.size(), 0u);
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				Page& page = pages[entry];
				if (page.kind == PageKind::Hierarchy) continue;
				uint32_t next = 0;
				for (uint32_t r = 0; r < page.part.Counts().runs; ++r) {
					const CLodPageRun run = page.part.Run(r);
					const uint32_t first = CLodRunFirstCluster(run), count = CLodRunClusterCount(run);
					if (first != next || count == 0u || first + count > page.clusters.size()) {
						Report("entry {}: run {} has {} clusters from {}, where {} is next of {}", entry, r, count, first, next, page.clusters.size());
						break;
					}
					next += count;
					if (run.group >= tables.groups.size()) {
						Report("entry {}: run {} is of group {}, of {}", entry, r, run.group, tables.groups.size());
						continue;
					}
					if (page.groups.empty() || page.groups.back() != run.group) {
						if (std::ranges::contains(page.groups, run.group)) Report("entry {}: the clusters of group {} are in two places", entry, run.group);
						page.groups.push_back(run.group);
						if (firstEntryOf[run.group] == kNone) firstEntryOf[run.group] = entry;
					}
					const uint32_t slot = CLodRunMaterialSlot(run);
					if (slot >= std::max(tables.materialSlotCount, 1u)) Report("entry {}: run {} has material slot {}", entry, r, slot);
					clustersOf[run.group] += count;
					for (uint32_t c = first; c < first + count; ++c) {
						Cluster& cluster = page.clusters[c];
						cluster.group = run.group;
						if (cluster.run != r || cluster.kind != CLodRunKind(run) || cluster.kind != (page.kind == PageKind::Voxel ? CLOD_CLUSTER_KIND_VOXEL : CLOD_CLUSTER_KIND_TRIANGLE) ||
							(page.kind == PageKind::Triangle && cluster.slot != slot)) {
							Report("entry {}: cluster {} and its run {} do not agree", entry, c, r);
							break;
						}
					}
				}
				if (next != page.clusters.size() && findings.empty()) Report("entry {}: {} of {} clusters are in a run", entry, next, page.clusters.size());
				if (page.groups.size() > CLOD_PAGE_MAX_GROUPS) Report("entry {}: {} groups", entry, page.groups.size());
			}
		}

		// A node address of the file: whether it names nodes that are there.
		bool NodesAt(uint32_t entry, uint32_t block, uint32_t count) const
		{
			return entry < pages.size() && block >= CLOD_PAGE_FIRST_NODE_BLOCK && uint64_t{ block } - CLOD_PAGE_FIRST_NODE_BLOCK + count <= pages[entry].part.Counts().nodes;
		}

		void CheckHierarchy()
		{
			leaves.resize(tables.groups.size());
			if (!NodesAt(0u, CLOD_PAGE_FIRST_NODE_BLOCK, 1u)) Report("the root page has no nodes");
			EndStage();
			std::vector<std::pair<uint32_t, uint32_t>> stack{ { 0u, 0u } };
			pages[0].nodeSeen[0] = 1u;
			std::vector<std::vector<uint8_t>> portalSeen(pages.size());
			for (size_t p = 0; p < pages.size(); ++p) portalSeen[p].assign(pages[p].part.Counts().portals, 0u);
			while (!stack.empty()) {
				const auto [entry, n] = stack.back();
				stack.pop_back();
				const Page& page = pages[entry];
				const CLodPageNode node = page.part.Node(n);
				const uint32_t kind = CLodPageNodeKind(node);
				if (kind == CLOD_PAGE_NODE_INTERNAL) {
					const uint32_t count = CLodPageNodeChildCount(node), to = CLodNodeAddressEntry({ node.target }), block = CLodNodeAddressBlock({ node.target });
					if (count == 0u || !NodesAt(to, block, count)) {
						Report("entry {}: node {} has {} children in block {} of entry {}", entry, n, count, block, to);
						continue;
					}
					if (to != entry) hierarchyParents.insert(hierarchyParents.end(), { to, entry });
					for (uint32_t child = block - CLOD_PAGE_FIRST_NODE_BLOCK; count > 0u && child < block - CLOD_PAGE_FIRST_NODE_BLOCK + count; ++child) {
						if (pages[to].nodeSeen[child]++ != 0u) Report("entry {}: two ways lead to node {}", to, child);
						else stack.emplace_back(to, child);
					}
					continue;
				}
				if (node.group >= tables.groups.size()) {
					Report("entry {}: node {} is of group {}", entry, n, node.group);
					continue;
				}
				Leaf leaf{ .found = true, .branches = CLodPageNodeBranches(node), .channels = CLodPageNodeHasChannels(node) != 0u,
					.own = { node.lodSphere, node.quadricError, node.measuredError, node.appearanceError } };
				leaf.voxel = leaf.own;
				if (!ReadVoxelBoundary(page, CLodPageNodeVoxelBoundary(node), node.group, leaf.voxel)) Report("entry {}: node {}'s voxel boundary is not its group's", entry, n);
				Leaf& known = leaves[node.group];
				if (known.found && (known.branches != leaf.branches || known.channels != leaf.channels || !SameBits(known.own, leaf.own) || !SameBits(known.voxel, leaf.voxel))) {
					Report("entry {}: node {} differs from another leaf of group {}", entry, n, node.group);
				}
				known = leaf;
				if (kind == CLOD_PAGE_NODE_PORTAL) CheckPortal(entry, n, node, portalSeen[entry], stack);
				else CheckLeaf(entry, n, node);
			}
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				const Page& page = pages[entry];
				if (const auto lost = std::ranges::find(page.nodeSeen, 0u); lost != page.nodeSeen.end()) Report("entry {}: no way leads to node {}", entry, lost - page.nodeSeen.begin());
				if (std::ranges::contains(portalSeen[entry], 0u)) Report("entry {}: a portal has no node", entry);
				const auto uncovered = std::ranges::find_if(page.clusters, [](const Cluster& cluster) { return cluster.covered != 1u; });
				if (uncovered != page.clusters.end()) Report("entry {}: cluster {} is in {} leaves", entry, uncovered - page.clusters.begin(), uncovered->covered);
			}
			EndStage();
			// The runs' copies of their leaves' bounds and errors.
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				const Page& page = pages[entry];
				for (uint32_t r = 0; r < page.part.Counts().runs; ++r) {
					const CLodPageRun run = page.part.Run(r);
					const Leaf& leaf = leaves[run.group];
					Boundary voxel = BoundaryOf(run);
					if (!ReadVoxelBoundary(page, run.voxelBoundary, run.group, voxel)) Report("entry {}: run {}'s voxel boundary is not its group's", entry, r);
					if (!SameBits(BoundaryOf(run), leaf.own) || !SameBits(voxel, leaf.voxel)) Report("entry {}: run {}'s bounds or errors are not its leaf's", entry, r);
					const uint32_t flags = (leaf.branches & CLOD_BRANCH_TRIANGLE ? CLOD_RUN_FLAG_BRANCH_TRIANGLE : 0u) | (leaf.branches & CLOD_BRANCH_VOXEL ? CLOD_RUN_FLAG_BRANCH_VOXEL : 0u) |
						(leaf.channels ? CLOD_RUN_FLAG_CHANNELS : 0u) | (Traced(run.group) ? CLOD_RUN_FLAG_TRACED : 0u);
					if (CLodRunFlags(run) != flags) Report("entry {}: run {}'s flags are not its group's", entry, r);
				}
			}
		}

		// Whether the RT view's culling takes a group (what CLodRtGroupBuildable asks): of the pages' clusters, not of a flag.
		bool Traced(uint32_t group) const
		{
			return firstEntryOf[group] != kNone && pages[firstEntryOf[group]].kind == PageKind::Triangle && clustersOf[group] <= CLOD_MAX_CLUSTERS_PER_GROUP;
		}

		// CLOD_PAGE_NODE_FLAG_* of a leaf or portal, by the tables.
		uint32_t NodeFlags(const CLodPageNode& node) const
		{
			const bool portal = CLodPageNodeKind(node) == CLOD_PAGE_NODE_PORTAL;
			const int32_t above = CoarserGroup(tables.groups, node.group, CLOD_BRANCH_TRIANGLE), voxelAbove = CoarserGroup(tables.groups, node.group, CLOD_BRANCH_VOXEL);
			const bool triangle = (CLodPageNodeBranches(node) & CLOD_BRANCH_TRIANGLE) != 0u, voxel = (CLodPageNodeBranches(node) & CLOD_BRANCH_VOXEL) != 0u;
			const uint32_t source = above >= 0 ? firstEntryOf[static_cast<size_t>(above)] : kNone;
			return ((portal ? source == kNone || Traced(static_cast<uint32_t>(above)) : Traced(node.group)) ? CLOD_PAGE_NODE_FLAG_TRACED : 0u) |
				(portal && triangle && source != kNone && pages[source].kind == PageKind::Voxel ? CLOD_PAGE_NODE_FLAG_VOXEL_STAND_IN : 0u) |
				((tables.groups[node.group].flags & CLOD_GROUP_FLAG_NO_STAND_IN) != 0u ? CLOD_PAGE_NODE_FLAG_NO_STAND_IN : 0u) |
				(triangle && above < 0 ? CLOD_PAGE_NODE_FLAG_TOP_TRIANGLE : 0u) | (voxel && voxelAbove < 0 ? CLOD_PAGE_NODE_FLAG_TOP_VOXEL : 0u);
		}

		void CheckPortal(uint32_t entry, uint32_t n, const CLodPageNode& node, std::vector<uint8_t>& seen, std::vector<std::pair<uint32_t, uint32_t>>& stack)
		{
			const PartSections& part = pages[entry].part;
			if (node.target >= seen.size() || seen[node.target]++ != 0u) return Report("entry {}: node {}'s portal {} is not there or taken", entry, n, node.target);
			const CLodPortalRecord portal = part.Portal(node.target);
			if (portal.instance >= part.Counts().instances) return Report("entry {}: portal {} is into instance {}", entry, node.target, portal.instance);
			const CLodPartInstanceRecord instance = part.Instance(portal.instance);
			const uint32_t reference = CLodPartInstancePart(instance), to = CLodPortalNodeEntry(portal), block = CLodPortalNodeBlock(portal);
			if (uint64_t{ instance.firstBoneRemap } + instance.boneRemapCount > part.Counts().boneRemaps) Report("entry {}: instance {}'s bones are out of range", entry, portal.instance);
			if (reference > tables.externalParts.size()) return Report("entry {}: instance {} is of part reference {}", entry, portal.instance, reference);
			if (reference != 0u) {
				if (to != 0u || block != CLOD_PAGE_FIRST_NODE_BLOCK) Report("entry {}: portal {} does not enter at the other part's top", entry, node.target);
				return;
			}
			if (!NodesAt(to, block, 1u)) return Report("entry {}: portal {} enters at block {} of entry {}", entry, node.target, block, to);
			// The tops of the parts within the part are in the root page, so that a portal never enters nodes that are not in.
			if (to != 0u) Report("entry {}: portal {} enters at entry {}, not at the root page", entry, node.target, to);
			// Several portals can enter at one node.
			if (uint8_t& there = pages[to].nodeSeen[block - CLOD_PAGE_FIRST_NODE_BLOCK]; there == 0u) {
				there = 1u;
				stack.emplace_back(to, block - CLOD_PAGE_FIRST_NODE_BLOCK);
			}
		}

		void CheckLeaf(uint32_t entry, uint32_t n, const CLodPageNode& node)
		{
			const uint32_t first = CLodPageNodeFirstCluster(node), r = CLodRunAddressRun({ node.target });
			uint32_t to = CLodRunAddressEntry({ node.target }), at = first;
			const bool voxel = CLodPageNodeKind(node) == CLOD_PAGE_NODE_VOXELS;
			if (to >= pages.size() || pages[to].kind != (voxel ? PageKind::Voxel : PageKind::Triangle) || first >= pages[to].clusters.size() || pages[to].clusters[first].run != r) {
				return Report("entry {}: node {}'s clusters are not at run {} of entry {}", entry, n, r, to);
			}
			leafPages.emplace_back(node.group, entry);
			if (CLodPageNodeClusterCount(node) == 0u) Report("entry {}: node {} has no clusters", entry, n);
			for (uint32_t c = 0; c < CLodPageNodeClusterCount(node); ++c, ++at) {
				if (at == pages[to].clusters.size() && voxel && index.pages[to].setPlace + 1u < index.pages[to].setCount) {
					++to;
					at = 0u;
				}
				if (at >= pages[to].clusters.size() || pages[to].clusters[at].group != node.group) return Report("entry {}: node {} has clusters that are not its group's", entry, n);
				pages[to].clusters[at].covered = static_cast<uint8_t>(std::min(pages[to].clusters[at].covered + 1u, 255u));
			}
		}

		// The tables are what the pages say.
		void CheckTables()
		{
			std::vector<uint32_t> firstNode(pages.size(), 0u), entriesWithNodes, firstPortal(pages.size(), 0u);
			uint32_t nodes = 0, portals = 0;
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				if (pages[entry].part.Counts().nodes == 0u) continue;
				entriesWithNodes.push_back(entry);
				firstNode[entry] = nodes;
				firstPortal[entry] = portals;
				nodes += pages[entry].part.Counts().nodes;
				portals += pages[entry].part.Counts().portals;
			}
			const auto numbersError = [](const std::vector<uint32_t>& numbers, uint32_t count, size_t tableCount) {
				if (numbers.empty()) return count > tableCount;
				if (numbers.size() != count) return true;
				std::vector<uint8_t> taken(tableCount, 0u);
				return std::ranges::any_of(numbers, [&](uint32_t number) { return number >= tableCount || taken[number]++ != 0u; });
			};
			if (numbersError(index.nodeNumbers, nodes, tables.nodes.size())) Report("the index does not number the {} nodes for the {} of the tables", nodes, tables.nodes.size());
			if (numbersError(index.portalNumbers, portals, tables.assemblyInstances.size())) Report("the index does not number the {} portals for the {} of the tables", portals, tables.assemblyInstances.size());
			EndStage();
			const auto nodeNumber = [&](uint32_t entry, uint32_t n) { return index.nodeNumbers.empty() ? firstNode[entry] + n : index.nodeNumbers[firstNode[entry] + n]; };
			if (nodeNumber(0u, 0u) != CLodPartView(tables).TopNode()) Report("the root page's first node is not the tables' top node");

			// Segments, by where they begin.
			const CLodPartView view(tables);
			std::vector<uint32_t> entryOfPage(tables.pageDiskLocators.size(), 0u);
			for (uint32_t entry = 0; entry < pages.size(); ++entry) if (index.pageNumbers[entry] != PartIndex::kNoPage) entryOfPage[index.pageNumbers[entry]] = entry;
			std::vector<std::pair<uint32_t, uint32_t>> begin(tables.segments.size(), { kNone, 0u }); // entry, cluster
			std::vector<size_t> tabled(pages.size(), 0u);
			for (uint32_t g = 0; g < tables.groups.size(); ++g) {
				const ClusterLODGroup& group = tables.groups[g];
				for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
					const ClusterLODGroupSegment& segment = tables.segments[s];
					if (segment.meshletCount == 0u) continue;
					uint32_t p = 0;
					if (!ResolveSegmentMeshPage(view, g, segment, p) || p >= entryOfPage.size()) {
						Report("the tables have no page for segment {} of group {}", s - group.firstSegment, g);
						continue;
					}
					Page& page = pages[entryOfPage[p]];
					begin[s] = { entryOfPage[p], segment.firstMeshletInPage };
					tabled[entryOfPage[p]] += segment.meshletCount;
					for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
						if (c >= page.clusters.size() || page.clusters[c].group != g || page.clusters[c].refined != segment.refinedGroup) {
							if (c >= page.clusters.size()) Report("entry {}: the tables name cluster {} of group {}, of {}", entryOfPage[p], c, g, page.clusters.size());
							else Report("entry {}: cluster {} is of group {} and refines into {}, the tables say {} and {}", entryOfPage[p], c, page.clusters[c].group, page.clusters[c].refined, g, segment.refinedGroup);
							break;
						}
					}
				}
			}
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				if (tabled[entry] != pages[entry].clusters.size()) Report("entry {}: the tables have {} of its {} clusters", entry, tabled[entry], pages[entry].clusters.size());
				for (uint32_t r = 0; r < pages[entry].part.Counts().runs; ++r) {
					const CLodPageRun run = pages[entry].part.Run(r);
					const ClusterLODGroup& group = tables.groups[run.group];
					if (!SameBits(run.representationError, group.representationError)) Report("entry {}: run {}'s representation error is not its group's", entry, r);
					if (pages[entry].kind == PageKind::Voxel && CLodRunMaterialSlot(run) != group.flags >> CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT) Report("entry {}: run {}'s material slot is not its group's", entry, r);
				}
			}
			EndStage();

			for (const uint32_t entry : entriesWithNodes) {
				const PartSections& part = pages[entry].part;
				for (uint32_t n = 0; n < part.Counts().nodes; ++n) {
					const uint32_t number = nodeNumber(entry, n);
					if (!SameNode(entry, part, n, tables.nodes[number], number, begin, nodeNumber, firstPortal[entry])) Report("entry {}: node {} is not node {} of the tables", entry, n, number);
				}
			}
			for (const uint32_t entry : entriesWithNodes) {
				const PartSections& part = pages[entry].part;
				for (uint32_t p = 0; p < part.Counts().portals; ++p) {
					const uint32_t number = PortalNumber(firstPortal[entry] + p);
					if (!SamePortal(part, part.Portal(p), number, nodeNumber)) Report("entry {}: portal {} is not portal {} of the tables", entry, p, number);
				}
			}
			for (uint32_t g = 0; g < tables.groups.size(); ++g) {
				if (!leaves[g].found) continue;
				const uint32_t branches = parents.forked ? ClusterLODGroupBranches(tables.groups[g].flags) : CLOD_BRANCH_ALL;
				if (leaves[g].branches != branches) Report("group {}'s leaves are of branches {}, the tables say {}", g, leaves[g].branches, branches);
				const clodBounds& bounds = tables.groups[g].bounds;
				const DirectX::XMFLOAT4 sphere{ bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius };
				if (!SameBits(leaves[g].own.sphere, sphere) || !SameBits(leaves[g].own.quadric, LeafErrorOfGroupError(bounds.error))) Report("group {}'s leaves do not have its bounds and error", g);
				if (const int32_t shadow = tables.groups[g].branchGroupId; shadow >= 0) {
					const clodBounds& other = tables.groups[static_cast<size_t>(shadow)].bounds;
					const DirectX::XMFLOAT4 otherSphere{ other.center[0], other.center[1], other.center[2], other.radius };
					if (!SameBits(leaves[g].voxel.sphere, otherSphere) || !SameBits(leaves[g].voxel.quadric, LeafErrorOfGroupError(other.error))) Report("group {}'s leaves do not have its bounds and error in the voxel branch", g);
				} else if (!SameBits(leaves[g].voxel, leaves[g].own)) {
					Report("group {}'s leaves have a voxel boundary, the group has none", g);
				}
			}
		}

		uint32_t PortalNumber(uint32_t at) const { return index.portalNumbers.empty() ? at : index.portalNumbers[at]; }

		template <typename NodeNumber>
		bool SameNode(uint32_t entry, const PartSections& part, uint32_t n, const ClusterLODNode& table, uint32_t number, const std::vector<std::pair<uint32_t, uint32_t>>& begin,
			const NodeNumber& nodeNumber, uint32_t firstPortal) const
		{
			const CLodPageNode node = part.Node(n);
			const ClusterLODTraversalMetric& metric = table.traversalMetric;
			const uint32_t kind = CLodPageNodeKind(node);
			float quadric = node.quadricError;
			// The tables have one error for both branches of a shared group: the larger.
			if (kind != CLOD_PAGE_NODE_INTERNAL) quadric = std::max(quadric, leaves[node.group].voxel.quadric);
			if (!SameBits(node.cullingSphere, metric.cullingSphere) || !SameBits(node.lodSphere, metric.lodBoundingSphere) || !SameBits(quadric, metric.maxQuadricError) ||
				(CLodPageNodeHasChannels(node) != 0u) != ((metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u)) {
				return false;
			}
			// Without channels the pages say what shaders take then: the quadric error, and no appearance error.
			const bool channels = CLodPageNodeHasChannels(node) != 0u;
			if (!SameBits(node.measuredError, channels ? metric.maxMeasuredGeometricError : node.quadricError) || !SameBits(node.appearanceError, channels ? metric.maxAppearanceError : 0.0f)) return false;
			if (tables.nodeSkinningInfos.empty() != (part.Counts().skinnedNodes == 0u)) return false;
			if (!tables.nodeSkinningInfos.empty()) {
				const CLodPageNodeSkinning skinning = part.NodeSkinning(n);
				const ClusterLODNodeSkinningInfo& info = tables.nodeSkinningInfos[number];
				if (skinning.boneCount != info.boneCount || skinning.flags != info.flags || uint64_t{ skinning.firstBone } + skinning.boneCount > part.Counts().nodeBones ||
					uint64_t{ info.boneListOffset } + info.boneCount > tables.nodeBoneIndices.size()) {
					return false;
				}
				for (uint32_t b = 0; b < skinning.boneCount; ++b) if (part.NodeBone(skinning.firstBone + b) != tables.nodeBoneIndices[info.boneListOffset + b]) return false;
			}
			const ClusterLODNodeRange& range = table.range;
			if (kind == CLOD_PAGE_NODE_INTERNAL) {
				if (range.kind != CLOD_NODE_INTERNAL || range.countMinusOne + 1u != CLodPageNodeChildCount(node)) return false;
				const uint32_t to = CLodNodeAddressEntry({ node.target }), first = CLodNodeAddressBlock({ node.target }) - CLOD_PAGE_FIRST_NODE_BLOCK;
				for (uint32_t c = 0; c <= range.countMinusOne; ++c) if (nodeNumber(to, first + c) != range.indexOrOffset + c) return false;
				return true;
			}
			if (range.kind == CLOD_NODE_INTERNAL || range.ownerGroupId != node.group) return false;
			if (kind == CLOD_PAGE_NODE_PORTAL) return range.kind == CLOD_NODE_PORTAL && PortalNumber(firstPortal + node.target) == range.indexOrOffset;
			const ClusterLODGroup& group = tables.groups[node.group];
			const bool voxel = kind == CLOD_PAGE_NODE_VOXELS;
			if (range.kind != (voxel ? CLOD_NODE_VOXEL_LEAF : CLOD_NODE_SEGMENT_LEAF)) return false;
			const uint32_t first = voxel ? group.firstSegment + range.indexOrOffset : range.indexOrOffset, end = group.firstSegment + group.segmentCount;
			if (first < group.firstSegment || first >= end) return false;
			uint32_t last = first + 1u;
			if (voxel) while (last < end && tables.segments[last].refinedGroup == tables.segments[first].refinedGroup) ++last;
			else last = first + ClusterLODLeafSegmentCount(range);
			if (last > end || tables.segments[first].refinedGroup != ClusterLODLeafRefinedGroup(range)) return false;
			uint32_t count = 0;
			for (uint32_t s = first; s < last; ++s) count += tables.segments[s].meshletCount;
			return count == CLodPageNodeClusterCount(node) && begin[first] == std::pair(CLodRunAddressEntry({ node.target }), CLodPageNodeFirstCluster(node));
		}

		template <typename NodeNumber>
		bool SamePortal(const PartSections& part, const CLodPortalRecord& portal, uint32_t number, const NodeNumber& nodeNumber) const
		{
			const ClusterLODAssemblyInstance& table = tables.assemblyInstances[number];
			const ClusterLODAssemblyTransform& transform = tables.assemblyTransforms[table.transformIndex];
			const CLodPartInstanceRecord instance = part.Instance(portal.instance);
			const bool other = (table.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
			if (!SameBits(instance.row0, transform.row0) || !SameBits(instance.row1, transform.row1) || !SameBits(instance.row2, transform.row2) || !SameBits(portal.entryError, tables.portalEntryErrors[number])) return false;
			if (CLodPortalFlags(portal) != (table.flags & ~CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL)) return false;
			if (CLodPartInstancePart(instance) != (other ? table.stackDepth + 1u : 0u)) return false;
			if (!other && nodeNumber(CLodPortalNodeEntry(portal), CLodPortalNodeBlock(portal) - CLOD_PAGE_FIRST_NODE_BLOCK) != table.targetNode) return false;
			if (instance.materialBase != (table.transformIndex < tables.assemblyTransformMaterialBases.size() ? tables.assemblyTransformMaterialBases[table.transformIndex] : 0u)) return false;
			if (table.transformIndex >= tables.assemblyBoneRemaps.size()) return instance.boneRemapCount == 0u && instance.skinBase == 0u;
			const ClusterLODAssemblyBoneRemap& remap = tables.assemblyBoneRemaps[table.transformIndex];
			if (instance.skinBase != remap.skinBase || instance.boneRemapCount != remap.remapIndexCount) return false;
			for (uint32_t b = 0; b < remap.remapIndexCount; ++b) {
				if (uint64_t{ remap.remapIndexBase } + b >= tables.assemblyBoneRemapIndices.size() || part.BoneRemap(instance.firstBoneRemap + b) != tables.assemblyBoneRemapIndices[remap.remapIndexBase + b]) return false;
			}
			return true;
		}

		uint32_t BaseOf(uint32_t entry) const { return PartPageBaseBranches(index.pages[entry]); }
		uint32_t SetFirst(uint32_t entry) const { return entry - index.pages[entry].setPlace; }

		// Which groups share a page.
		void CheckGroupPages()
		{
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				const PartIndexPage& place = index.pages[entry];
				uint32_t branches = 0;
				for (const uint32_t g : pages[entry].groups) {
					branches |= base[g];
					// A page with several groups is of the base for all or for none: else it would keep in, or wait for, what one does not need.
					if (!ClusterLODIsWhollyBase(tables.groups[g], base[g]) && base[g] != BaseOf(entry)) Report("entry {}: group {} is not of the base, its page is", entry, g);
					for (const uint32_t branch : { CLOD_BRANCH_TRIANGLE, CLOD_BRANCH_VOXEL }) {
						if ((ClusterLODGroupBranches(tables.groups[g].flags) & ~BaseOf(entry) & branch) == 0u) continue;
						const ClusterLODGroupRelation& relation = parents.forked && branch == CLOD_BRANCH_VOXEL ? parents.voxel : parents.triangle;
						for (const uint32_t parent : relation.Of(g)) if (std::ranges::contains(pages[entry].groups, parent) && !std::ranges::contains(GroupsUsedTogether(tables.groups, g), parent)) Report("entry {}: holds group {} and its parent {}", entry, g, parent);
					}
				}
				if (entry != 0u && pages[entry].kind != PageKind::Hierarchy && branches != BaseOf(entry)) Report("entry {}: its base flags {:#x} are not its groups'", entry, place.flags);
				if (place.setCount > 1u && (pages[entry].groups.size() != 1u || pages[entry].groups[0] != pages[SetFirst(entry)].groups[0])) Report("entry {}: a page of a group on several pages has others too", entry);
				for (const uint32_t g : pages[entry].groups) if (SetFirst(entry) != firstEntryOf[g]) Report("entry {}: group {} is on several pages that are no set", entry, g);
			}
			if (BaseOf(0u) != CLOD_BRANCH_ALL) Report("the root page is not of the base in both branches");
		}

		void CheckDependencies()
		{
			std::vector<std::map<uint32_t, uint32_t>> on(pages.size());
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				const PartIndexPage& place = index.pages[entry];
				if (place.dependencyCount != 0u && place.setPlace != 0u) Report("entry {}: a later page of a group has dependencies", entry);
				for (uint32_t d = place.firstDependency; d < place.firstDependency + place.dependencyCount; ++d) {
					const uint32_t to = PartDependencyEntry(index.dependencies[d]);
					if (to == entry || (PartDependencyBranches(index.dependencies[d]) & (BaseOf(entry) | BaseOf(to))) != 0u || index.pages[to].setPlace != 0u || on[entry].contains(to)) Report("entry {}: its dependency on entry {} is not to be", entry, to);
					on[entry][to] |= PartDependencyBranches(index.dependencies[d]);
				}
			}
			const auto need = [&](uint32_t entry, uint32_t to, uint32_t branches, const std::string& why) {
				entry = SetFirst(entry);
				to = SetFirst(to);
				branches &= ~BaseOf(to);
				if (entry == to || branches == 0u) return;
				if ((BaseOf(entry) & branches) != 0u) return Report("entry {} is of the base in branches {} and needs entry {} in {}, which is not ({})", entry, BaseOf(entry), to, branches, why);
				const auto found = on[entry].find(to);
				if (found == on[entry].end() || (found->second & branches) != branches) Report("entry {} does not wait for entry {} ({})", entry, to, why);
			};
			for (uint32_t g = 0; g < tables.groups.size(); ++g) {
				if (firstEntryOf[g] == kNone) continue;
				const uint32_t branches = ClusterLODGroupBranches(tables.groups[g].flags);
				const auto needParents = [&](const ClusterLODGroupRelation& relation, uint32_t branch) {
					for (const uint32_t parent : relation.Of(g)) if (firstEntryOf[parent] != kNone) need(firstEntryOf[g], firstEntryOf[parent], branches & branch, std::format("group {} is coarser than group {}", parent, g));
				};
				needParents(parents.triangle, parents.forked ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_ALL);
				if (parents.forked) needParents(parents.voxel, CLOD_BRANCH_VOXEL);
			}
			for (const auto& [group, entry] : leafPages) need(firstEntryOf[group], entry, ClusterLODGroupBranches(tables.groups[group].flags), std::format("a leaf of group {}", group));
			for (size_t i = 0; i < hierarchyParents.size(); i += 2u) need(hierarchyParents[i], hierarchyParents[i + 1u], CLOD_BRANCH_ALL, "the way to its nodes");

			// Free of cycles.
			enum : uint8_t { New, Open, Done };
			std::vector<uint8_t> state(pages.size(), New);
			for (uint32_t start = 0; start < pages.size(); ++start) {
				if (state[start] != New) continue;
				std::vector<std::pair<uint32_t, uint32_t>> stack{ { start, 0u } }; // entry, next dependency
				state[start] = Open;
				while (!stack.empty()) {
					auto& [entry, next] = stack.back();
					if (next == index.pages[entry].dependencyCount) {
						state[entry] = Done;
						stack.pop_back();
						continue;
					}
					const uint32_t to = PartDependencyEntry(index.dependencies[index.pages[entry].firstDependency + next++]);
					if (state[to] == Open) {
						Report("the dependencies of entries {} and {} go in a circle", entry, to);
						return;
					}
					if (state[to] == New) {
						state[to] = Open;
						stack.emplace_back(to, 0u);
					}
				}
			}
		}

		std::map<uint32_t, PartTargets> targetsOf; // 0: this part, else 1 + the reference
		std::unordered_map<uint32_t, std::vector<uint32_t>> portalsOf;
		std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> covered; // by last group of a set and branch: the targets found good

		PartTargets& TargetsOf(uint32_t reference)
		{
			if (const auto found = targetsOf.find(reference); found != targetsOf.end()) return found->second;
			if (reference == 0u) return targetsOf.try_emplace(0u, tables, index, firstEntryOf).first->second;
			ReferencedPart other;
			if (references) other = references(tables.externalParts[reference - 1u]);
			const uint64_t content = index.referenceContent[reference - 1u];
			if (references && content != (other.tables != nullptr ? other.index->contentHash : 0u)) {
				Report("part reference {} ('{}'): {}", reference - 1u, tables.externalParts[reference - 1u].sourceIdentifier,
					other.tables == nullptr ? "it is not there" : content == 0u ? "it was not there when this part was written" : "it was made anew since this part was written");
				other = {};
			}
			PartTargets& targets = other.tables != nullptr ? targetsOf.try_emplace(reference, *other.tables, *other.index, PartTargets::EntriesOf(*other.tables, *other.index)).first->second
				: targetsOf.try_emplace(reference).first->second;
			targets.owner = other.owner;
			known[reference] = other.tables != nullptr ? static_cast<uint32_t>(other.index->pages.size()) : 0u;
			return targets;
		}
		std::map<uint32_t, uint32_t> known; // by reference: its entries, 0 when it is not there

		void CheckLinks()
		{
			if (index.referenceContent.size() != tables.externalParts.size()) Report("the index has the content of {} part references, of {}", index.referenceContent.size(), tables.externalParts.size());
			EndStage();
			for (const auto& [group, portal] : CLodPartView(tables).GroupPortals()) portalsOf[group].push_back(portal);
			for (uint32_t entry = 0; entry < pages.size(); ++entry) {
				const Page& page = pages[entry];
				std::map<uint32_t, std::vector<uint32_t>> names; // to the last groups of the sets
				const auto checkSets = [&](uint32_t name, const std::vector<uint32_t>& sets, std::string_view what, uint32_t at) {
					if ((name == 0u) != sets.empty()) return Report("entry {}: {} {} has {}", entry, what, at, name == 0u ? "no link" : "a link to nothing");
					if (name == 0u) return;
					if (const auto [known, added] = names.try_emplace(name, sets); !added) {
						if (known->second != sets) Report("entry {}: {} {} has another's link", entry, what, at);
						return;
					}
					CheckLink(entry, page, name, sets);
				};
				const auto check = [&](uint32_t name, int64_t refined, std::string_view what, uint32_t at) {
					std::vector<uint32_t> sets;
					if (refined >= 0) sets.push_back(GroupsUsedTogether(tables.groups, static_cast<uint32_t>(refined)).back());
					checkSets(name, sets, what, at);
				};
				for (uint32_t c = 0; c < page.clusters.size(); ++c) check(page.clusters[c].link, page.clusters[c].refined, "cluster", c);
				for (uint32_t n = 0; n < page.part.Counts().nodes; ++n) {
					const CLodPageNode node = page.part.Node(n);
					const uint32_t kind = CLodPageNodeKind(node);
					const bool member = kind != CLOD_PAGE_NODE_INTERNAL && kind != CLOD_PAGE_NODE_PORTAL && GroupsUsedTogether(tables.groups, node.group).size() > 1u;
					check(CLodPageNodeMemberLink(node), member ? int64_t{ node.group } : -1, "node", n);
					const uint32_t refined = CLodPageNodeRefinedLink(node);
					if (kind == CLOD_PAGE_NODE_INTERNAL) {
						if (refined != 0u || CLodPageNodeFlags(node) != 0u || CLodPageNodeLevel(node) != 0u) Report("entry {}: internal node {} has what is a leaf's", entry, n);
						uint32_t below = 0u;
						for (uint32_t c = 0; c < CLodPageNodeChildCount(node); ++c) {
							below |= CLodPageNodeBranches(pages[CLodNodeAddressEntry({ node.target })].part.Node(CLodNodeAddressBlock({ node.target }) - CLOD_PAGE_FIRST_NODE_BLOCK + c));
						}
						if (CLodPageNodeBranches(node) != below) Report("entry {}: internal node {} names branches {}, and {} are below it", entry, n, CLodPageNodeBranches(node), below);
						continue;
					}
					if (CLodPageNodeFlags(node) != NodeFlags(node)) Report("entry {}: node {} has flags {:#x}, not {:#x}", entry, n, CLodPageNodeFlags(node), NodeFlags(node));
					if (CLodPageNodeLevel(node) != static_cast<uint32_t>(std::max(tables.groups[node.group].depth, 0))) Report("entry {}: node {} is of level {}", entry, n, CLodPageNodeLevel(node));
					if (kind != CLOD_PAGE_NODE_PORTAL) {
						bool each = false;
						const std::vector<uint32_t> sets = RefinedSets(node, each);
						// A leaf without a link leaves it to its clusters, which only triangles are asked for.
						if (refined != 0u || (sets.size() == 1u && !each) || (kind == CLOD_PAGE_NODE_VOXELS && !sets.empty())) checkSets(refined, each ? std::vector<uint32_t>{} : sets, "refining node", n);
						continue;
					}
					if (refined != 0u) Report("entry {}: portal node {} refines by its portal's link only", entry, n);
					if ((CLodPageNodeBranches(node) & ~BaseOf(entry)) != 0u) Report("entry {}: holds portal node {} and is not of the base, so what is above can hide without it", entry, n);
					const CLodPortalRecord portal = page.part.Portal(node.target);
					check(portal.link, node.group, "portal", node.target);
					const auto source = [&](uint32_t branch) -> uint32_t {
						const uint32_t branches = CLodPageNodeBranches(node);
						const int32_t above = CoarserGroup(tables.groups, node.group, (branches & branch) != 0u ? branch : branches);
						return above >= 0 && firstEntryOf[static_cast<size_t>(above)] != kNone ? firstEntryOf[static_cast<size_t>(above)] : CLOD_PORTAL_SLOT_NONE;
					};
					if (portal.sourceEntry != source(CLOD_BRANCH_TRIANGLE)) Report("entry {}: portal {}'s source is entry {}", entry, node.target, portal.sourceEntry);
					if (portal.voxelSourceEntry != source(CLOD_BRANCH_VOXEL)) Report("entry {}: portal {}'s source is entry {} in the voxel branch", entry, node.target, portal.voxelSourceEntry);
				}
			}
		}

		// The sets that a leaf's clusters refine into, by their last groups. each: some refine into nothing.
		std::vector<uint32_t> RefinedSets(const CLodPageNode& node, bool& each) const
		{
			std::vector<uint32_t> sets;
			uint32_t to = CLodRunAddressEntry({ node.target }), at = CLodPageNodeFirstCluster(node);
			for (uint32_t c = 0; c < CLodPageNodeClusterCount(node); ++c, ++at) {
				if (at == pages[to].clusters.size()) ++to, at = 0u; // CheckLeaf went the same way
				const int32_t refined = pages[to].clusters[at].refined;
				if (refined < 0) each = true;
				else if (const uint32_t set = GroupsUsedTogether(tables.groups, static_cast<uint32_t>(refined)).back(); !std::ranges::contains(sets, set)) sets.push_back(set);
			}
			std::ranges::sort(sets);
			return sets;
		}

		// sets: what the link stands for, by their last groups. Several have one condition.
		void CheckLink(uint32_t entry, const Page& page, uint32_t name, const std::vector<uint32_t>& sets)
		{
			const uint32_t last = sets.front();
			for (const uint32_t set : sets) {
				if (!SameBits(leaves[set].own, leaves[last].own) || !SameBits(leaves[set].voxel, leaves[last].voxel) || leaves[set].branches != leaves[last].branches) {
					return Report("entry {}: a link is for groups {} and {}, which differ", entry, last, set);
				}
			}
			const uint32_t targets = CLodLinkNameMoreTargets({ name }) + 1u, records = 1u + (targets - 1u + 7u) / 8u;
			const bool both = CLodLinkNameHasVoxelLink({ name }) != 0u;
			const uint32_t first = CLodLinkNameIndex({ name });
			if (first == 0u || first - 1u + records * (both ? 2u : 1u) > page.part.Counts().links) return Report("entry {}: link {} is out of range", entry, first);
			const Leaf& leaf = leaves[last];
			const uint32_t branches = leaf.branches;
			const bool voxelOnly = branches == CLOD_BRANCH_VOXEL;
			const auto one = [&](uint32_t at, const Boundary& boundary) {
				const CLodLink link = page.part.Link(at);
				if (!SameBits(BoundaryOf(link), boundary)) Report("entry {}: link {}'s bounds or errors are not group {}'s leaf's", entry, at + 1u, last);
				std::vector<uint32_t> words{ link.target };
				for (uint32_t t = 0; t + 1u < targets; ++t) words.push_back(page.part.LinkTargets(at + 1u + t / 8u).targets[t % 8u]);
				for (const uint32_t word : words) {
					const uint32_t reference = CLodLinkTargetPart({ .target = word }), to = CLodLinkTargetEntry({ .target = word });
					if (reference > tables.externalParts.size()) return Report("entry {}: link {} names part reference {}", entry, at + 1u, reference);
					if (reference != 0u) TargetsOf(reference);
					const uint32_t count = reference == 0u ? static_cast<uint32_t>(pages.size()) : known[reference];
					if (count != 0u && to >= count) return Report("entry {}: link {} names entry {} of {}", entry, at + 1u, to, count);
				}
				std::ranges::sort(words);
				words.erase(std::ranges::unique(words).begin(), words.end());
				for (const uint32_t set : sets) Covered(entry, at + 1u, set, voxelOnly || at >= first - 1u + records ? CLOD_BRANCH_VOXEL : both || branches == CLOD_BRANCH_TRIANGLE ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_ALL, words);
			};
			one(first - 1u, voxelOnly ? leaf.voxel : leaf.own);
			if (both) one(first - 1u + records, leaf.voxel);
			else if (branches == CLOD_BRANCH_ALL && !SameBits(leaf.own, leaf.voxel)) Report("entry {}: link {} has none for the voxel branch", entry, first);
			if (CLodLinkNameAllTriangles({ name }) != ((branches & CLOD_BRANCH_TRIANGLE) != 0u && std::ranges::all_of(sets, [&](uint32_t set) { return AllTriangles(set); }) ? 1u : 0u)) Report("entry {}: link {} is wrong about its targets' kind", entry, first);
		}

		bool AllTriangles(uint32_t last)
		{
			return std::ranges::all_of(GroupsUsedTogether(tables.groups, last), [&](uint32_t group) {
				if (parents.forked && (ClusterLODGroupBranches(tables.groups[group].flags) & CLOD_BRANCH_TRIANGLE) == 0u) return true;
				if (firstEntryOf[group] != kNone) return Traced(group);
				return std::ranges::all_of(portalsOf[group], [&](uint32_t p) {
					const PartTargets::Entered entered = EnterPortal(p, CLOD_BRANCH_TRIANGLE);
					return entered.allTriangles && std::ranges::all_of(entered.linkGroups, [&](uint32_t behind) { return AllTriangles(behind); });
				});
			});
		}

		PartTargets::Entered EnterPortal(uint32_t p, uint32_t branch)
		{
			const ClusterLODAssemblyInstance& portal = tables.assemblyInstances[p];
			const bool other = (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
			return TargetsOf(other ? portal.stackDepth + 1u : 0u).Enter(other ? PartTargets::kWholePart : portal.targetNode, tables.portalEntryErrors[p], branch);
		}

		// Once a link's targets are in, with all they wait for, whatever replaces its clusters can be drawn. words: sorted.
		void Covered(uint32_t entry, uint32_t link, uint32_t last, uint32_t branches, const std::vector<uint32_t>& words)
		{
			for (const uint32_t branch : { CLOD_BRANCH_TRIANGLE, CLOD_BRANCH_VOXEL }) {
				if ((branches & branch) == 0u) continue;
				auto& good = covered[{ last, branch }];
				if (good == words) continue;
				const std::string missing = FindMissing(last, branch, words);
				if (!missing.empty()) return Report("entry {}: the targets of link {} do not bring in {}", entry, link, missing);
				good = words;
			}
		}

		std::string FindMissing(uint32_t last, uint32_t branch, const std::vector<uint32_t>& words)
		{
			const auto entriesOf = [&](uint32_t reference) {
				std::vector<uint32_t> out;
				for (const uint32_t word : words) if (CLodLinkTargetPart({ .target = word }) == reference) out.push_back(CLodLinkTargetEntry({ .target = word }));
				return out;
			};
			const std::vector<uint32_t> own = entriesOf(0u);
			for (const uint32_t group : GroupsUsedTogether(tables.groups, last)) {
				if (parents.forked && (ClusterLODGroupBranches(tables.groups[group].flags) & branch) == 0u) continue;
				if (firstEntryOf[group] != kNone) {
					if ((BaseOf(firstEntryOf[group]) & branch) == 0u && !std::ranges::contains(TargetsOf(0u).WithDependencies(own, branch), firstEntryOf[group])) return std::format("group {}", group);
					continue;
				}
				for (const uint32_t p : portalsOf[group]) {
					const ClusterLODAssemblyInstance& portal = tables.assemblyInstances[p];
					const bool other = (portal.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u;
					const uint32_t reference = other ? portal.stackDepth + 1u : 0u;
					const std::vector<uint32_t> named = entriesOf(reference);
					// Another part has to be named to be loaded at all; this one's base is in.
					if (other && named.empty()) return std::format("part reference {}", portal.stackDepth);
					if (!TargetsOf(reference).Covers(named, other ? PartTargets::kWholePart : portal.targetNode, tables.portalEntryErrors[p], branch)) return std::format("what portal {} enters", p);
					for (const uint32_t behind : EnterPortal(p, branch).linkGroups) if (std::string missing = FindMissing(behind, branch, words); !missing.empty()) return missing;
				}
			}
			return {};
		}
	};
}

std::vector<std::string> ValidatePart(const ClusterLODPrebuiltData& tables, const PartIndex& index,
	const std::function<std::span<const std::byte>(uint32_t entry)>& page, const ReferencedPartSource& references, size_t maxFindings)
{
	Validator validator{ .tables = tables, .index = index, .bytesOf = page, .references = references, .maxFindings = std::max<size_t>(maxFindings, 1u) };
	try {
		validator.Run();
	} catch (const Stop&) {
	}
	return std::move(validator.findings);
}

}
