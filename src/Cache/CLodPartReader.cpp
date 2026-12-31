#include <ORGClusterLOD/CLodPartFile.h>

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <format>
#include <map>
#include <stdexcept>
#include <string_view>

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>

#include "Cache/CLodPartTargets.h"

namespace org::clod::CLodCache {

namespace {
	constexpr uint32_t kNone = 0xFFFFFFFFu;
	// What of a group's flags the pages do not say: how it was built, and what only the tables' groups need.
	constexpr uint32_t kFlagsOfTheEntry = CLOD_GROUP_SIMPLIFY_METHOD_MASK | CLOD_GROUP_SIMPLIFY_VALIDATION_MASK | CLOD_GROUP_FLAG_SIMPLIFY_REPLACED |
		CLOD_GROUP_FLAG_NO_STAND_IN | CLOD_GROUP_FLAG_USED_WITH_NEXT;

	template <typename... Args>
	void Require(bool holds, std::format_string<Args...> text, Args&&... args)
	{
		if (!holds) throw std::runtime_error(std::format(text, std::forward<Args>(args)...));
	}

	struct Boundary
	{
		DirectX::XMFLOAT4 sphere{};
		float quadric = 0.0f;
	};
	clodBounds BoundsOf(const Boundary& boundary)
	{
		// The coarsest groups' error is finite in the pages (LeafErrorOfGroupError).
		return { { boundary.sphere.x, boundary.sphere.y, boundary.sphere.z }, boundary.sphere.w, boundary.quadric == LeafErrorOfGroupError(FLT_MAX) ? FLT_MAX : boundary.quadric };
	}

	struct Page
	{
		PartSections part;
		bool clusters = false, voxel = false;
		std::vector<int32_t> refined;       // by cluster
		std::vector<uint32_t> segmentOf;    // by cluster, kNone before its group's segments are made
		std::vector<uint8_t> beginsLeaf;
		uint32_t firstNode = 0, firstPortal = 0;
	};
	struct Group
	{
		bool drawn = false, reached = false, voxel = false;
		uint32_t branches = CLOD_BRANCH_ALL, slot = 0;
		Boundary own, other; // other: in the voxel branch
		bool hasOther = false;
		float representationError = 0.0f;
		std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t>>> places; // a page and its clusters there, in the order of the entries
	};

	struct Reader
	{
		const ClusterLODPrebuiltData& entry;
		const PartIndex& index;
		const std::function<std::span<const std::byte>(uint32_t)>& bytesOf;
		ClusterLODPrebuiltData& out;
		std::vector<Page> pages;
		std::vector<Group> groups;

		void Run()
		{
			const std::string error = FindIndexError(index, entry.pageDiskLocators.size());
			Require(error.empty(), "index: {}", error);
			ReadEntry();
			ReadPages();
			ReadLeaves();
			MakeGroups();
			MakeNodes();
			MakePortals();
		}

		// What is in the part's index and header (docs/clod-unified-parts-plan.md, section 4.6) and in no page.
		void ReadEntry()
		{
			out = {};
			out.objectBoundingSphere = entry.objectBoundingSphere;
			out.trianglePageCount = entry.trianglePageCount, out.voxelPageBase = entry.voxelPageBase, out.voxelPageCount = entry.voxelPageCount;
			out.cacheSource = entry.cacheSource;
			out.nodeBoneLimit = entry.nodeBoneLimit;
			out.lodNodeRanges = entry.lodNodeRanges, out.lodLevelRoots = entry.lodLevelRoots;
			out.skeletonSlots = entry.skeletonSlots;
			out.partRecords = entry.partRecords, out.rootPartIndex = entry.rootPartIndex;
			out.maxDepth = entry.maxDepth, out.maxTraversalDepth = entry.maxTraversalDepth;
			out.materialSlotCount = entry.materialSlotCount;
			out.externalParts = entry.externalParts, out.paletteParts = entry.paletteParts;
			out.uvRemapClusters = entry.uvRemapClusters, out.uvRemapBytes = entry.uvRemapBytes;
			out.normalSpreadClusters = entry.normalSpreadClusters, out.normalSpreadBytes = entry.normalSpreadBytes;
			out.vertexFlags = entry.vertexFlags, out.vertexByteSize = entry.vertexByteSize, out.skinningVertexByteSize = entry.skinningVertexByteSize;
			out.pageDiskLocators.resize(entry.pageDiskLocators.size());
			for (size_t e = 0; e < index.pages.size(); ++e) {
				if (index.pageNumbers[e] != PartIndex::kNoPage) out.pageDiskLocators[index.pageNumbers[e]] = { index.pages[e].offset, index.pages[e].bytes, index.pages[e].checksum };
			}
		}

		void ReadPages()
		{
			pages.resize(index.pages.size());
			groups.resize(entry.groups.size());
			uint32_t nodes = 0, portals = 0;
			for (uint32_t e = 0; e < pages.size(); ++e) {
				Page& page = pages[e];
				const std::span<const std::byte> bytes = bytesOf(e);
				Require(bytes.size() == index.pages[e].bytes && PageChecksum(bytes) == index.pages[e].checksum, "page {} is damaged", e);
				std::string error;
				if (const PageKind kind = GetPageKind(bytes); kind == PageKind::Triangle) {
					TrianglePage triangles;
					Require(TrianglePage::Parse(bytes, triangles, &error), "page {}: {}", e, error);
					page.part = triangles.Part();
					page.clusters = true;
					for (uint32_t c = 0; c < triangles.MeshletCount(); ++c) page.refined.push_back(triangles.Meshlet(c).refinedGroup);
				} else if (kind == PageKind::Voxel) {
					VoxelPage voxels;
					Require(VoxelPage::Parse(bytes, voxels, &error), "page {}: {}", e, error);
					page.part = voxels.Part();
					page.clusters = page.voxel = true;
					for (uint32_t c = 0; c < voxels.ClusterCount(); ++c) page.refined.push_back(voxels.Cluster(c).refinedGroup);
				} else {
					Require(PartSections::Parse(bytes, page.part, &error), "page {}: {}", e, error);
				}
				Require(page.clusters == (index.pageNumbers[e] != PartIndex::kNoPage), "page {} is not of the kind that the index says", e);
				page.segmentOf.assign(page.refined.size(), kNone);
				page.beginsLeaf.assign(page.refined.size(), 0u);
				page.firstNode = nodes, page.firstPortal = portals;
				nodes += page.part.Counts().nodes, portals += page.part.Counts().portals;
				for (uint32_t r = 0; r < page.part.Counts().runs; ++r) ReadRun(e, page.part.Run(r));
			}
			Require(index.nodeNumbers.empty() || index.nodeNumbers.size() == nodes, "the index numbers {} nodes of {}", index.nodeNumbers.size(), nodes);
			Require(index.portalNumbers.empty() || index.portalNumbers.size() == portals, "the index numbers {} portals of {}", index.portalNumbers.size(), portals);
		}

		Group& GroupAt(uint32_t e, uint32_t group)
		{
			Require(group < groups.size(), "page {}: group {} of {}", e, group, groups.size());
			return groups[group];
		}

		void ReadBoundary(uint32_t e, uint32_t name, uint32_t group, Group& of) const
		{
			if (name == 0u) return;
			Require(name <= pages[e].part.Counts().voxelBoundaries, "page {} has no voxel boundary {}", e, name);
			const CLodVoxelBoundary boundary = pages[e].part.VoxelBoundary(name - 1u);
			Require(boundary.group == group, "page {}: the voxel boundary of group {} is group {}'s", e, group, boundary.group);
			of.other = { boundary.sphere, boundary.quadricError };
			of.hasOther = true;
		}

		void ReadRun(uint32_t e, const CLodPageRun& run)
		{
			Group& group = GroupAt(e, run.group);
			const uint32_t first = CLodRunFirstCluster(run), count = CLodRunClusterCount(run);
			Require(first + count <= pages[e].refined.size(), "page {}: a run leaves it", e);
			const uint32_t flags = CLodRunFlags(run);
			group.drawn = true;
			group.voxel = CLodRunKind(run) == CLOD_CLUSTER_KIND_VOXEL;
			group.branches = ((flags & CLOD_RUN_FLAG_BRANCH_TRIANGLE) != 0u ? CLOD_BRANCH_TRIANGLE : 0u) | ((flags & CLOD_RUN_FLAG_BRANCH_VOXEL) != 0u ? CLOD_BRANCH_VOXEL : 0u);
			group.slot = group.voxel ? CLodRunMaterialSlot(run) : 0u;
			group.own = { run.sphere, run.quadricError };
			group.representationError = run.representationError;
			ReadBoundary(e, run.voxelBoundary, run.group, group);
			if (!group.places.empty() && group.places.back().first == e) {
				Require(group.places.back().second.first + group.places.back().second.second == first, "page {}: group {} is in two places", e, run.group);
				group.places.back().second.second += count;
			} else {
				group.places.push_back({ e, { first, count } });
			}
		}

		// Where leaves begin divides a group's clusters into segments, besides what they refine into.
		void ReadLeaves()
		{
			for (uint32_t e = 0; e < pages.size(); ++e) {
				for (uint32_t n = 0; n < pages[e].part.Counts().nodes; ++n) {
					const CLodPageNode node = pages[e].part.Node(n);
					if (CLodPageNodeKind(node) == CLOD_PAGE_NODE_INTERNAL) continue;
					Group& group = GroupAt(e, node.group);
					group.reached = true;
					if (CLodPageNodeKind(node) == CLOD_PAGE_NODE_PORTAL) {
						group.branches = CLodPageNodeBranches(node);
						group.own = { node.lodSphere, node.quadricError };
						ReadBoundary(e, CLodPageNodeVoxelBoundary(node), node.group, group);
						continue;
					}
					const uint32_t at = CLodRunAddressEntry({ node.target }), first = CLodPageNodeFirstCluster(node);
					Require(at < pages.size() && first < pages[at].refined.size(), "page {}: a leaf is at cluster {} of page {}", e, first, at);
					pages[at].beginsLeaf[first] = 1u;
				}
			}
		}

		void MakeGroups()
		{
			const bool forked = std::ranges::any_of(groups, [](const Group& group) { return (group.drawn || group.reached) && group.branches != CLOD_BRANCH_ALL; });
			uint32_t shadow = static_cast<uint32_t>(groups.size());
			while (shadow > 0u && !groups[shadow - 1u].drawn && !groups[shadow - 1u].reached) --shadow; // the records of voxel boundaries are behind the groups
			out.groups.resize(groups.size());
			out.groupPageReferenceOffsets.push_back(0u);
			for (uint32_t g = 0; g < groups.size(); ++g) {
				const Group& from = groups[g];
				ClusterLODGroup& group = out.groups[g];
				group.depth = entry.groups[g].depth;
				group.parentGroupId = entry.groups[g].parentGroupId;
				group.maxParentError = entry.groups[g].maxParentError;
				group.firstGroupVertex = entry.groups[g].firstGroupVertex;
				group.groupVertexCount = entry.groups[g].groupVertexCount;
				group.firstMeshlet = entry.groups[g].firstMeshlet;
				if (!from.drawn && !from.reached) {
					out.groupPageReferenceOffsets.push_back(static_cast<uint32_t>(out.groupPageReferences.size()));
					continue;
				}
				if (from.drawn) {
					group.pageMapBase = static_cast<uint32_t>(out.groupPageReferences.size());
					group.firstSegment = static_cast<uint32_t>(out.segments.size());
				}
				group.bounds = BoundsOf(from.own);
				group.representationError = from.representationError;
				group.flags = (entry.groups[g].flags & kFlagsOfTheEntry) | (from.voxel ? CLOD_GROUP_FLAG_IS_VOXEL | (from.slot << CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT) : 0u) |
					(from.drawn ? 0u : CLOD_GROUP_FLAG_HAS_PORTALS);
				if (forked && from.branches != CLOD_BRANCH_ALL) group.flags |= (from.branches & CLOD_BRANCH_TRIANGLE) != 0u ? CLOD_GROUP_FLAG_BRANCH_TRIANGLE : CLOD_GROUP_FLAG_BRANCH_VOXEL;
				for (const auto& [e, clusters] : from.places) {
					const uint32_t slot = static_cast<uint32_t>(out.groupPageReferences.size());
					out.groupPageReferences.push_back(index.pageNumbers[e]);
					Page& page = pages[e];
					for (uint32_t c = clusters.first; c < clusters.first + clusters.second; ++c) {
						if (c == clusters.first || page.beginsLeaf[c] != 0u || page.refined[c] != page.refined[c - 1u]) {
							out.segments.push_back({ page.refined[c], c, 0u, slot });
							if (page.refined[c] < 0) ++group.terminalSegmentCount;
						}
						++out.segments.back().meshletCount;
						page.segmentOf[c] = static_cast<uint32_t>(out.segments.size()) - 1u;
					}
					if (!page.voxel) group.meshletCount += clusters.second; // the tables count triangle clusters
				}
				if (from.drawn) group.segmentCount = static_cast<uint32_t>(out.segments.size()) - group.firstSegment;
				group.pageCount = static_cast<uint32_t>(from.places.size());
				out.groupPageReferenceOffsets.push_back(static_cast<uint32_t>(out.groupPageReferences.size()));
				if (from.hasOther) {
					Require(shadow < groups.size(), "group {} has a voxel boundary too many", g);
					group.branchGroupId = static_cast<int32_t>(shadow);
					out.groups[shadow].bounds = BoundsOf(from.other);
					out.groups[shadow].flags = CLOD_GROUP_FLAG_BRANCH_SHADOW;
					++shadow;
				}
			}
			Require(shadow == groups.size(), "{} groups are in no page", groups.size() - shadow);
		}

		uint32_t NodeNumber(uint32_t e, uint32_t block, uint32_t count) const
		{
			Require(e < pages.size() && block >= CLOD_PAGE_FIRST_NODE_BLOCK && uint64_t{ block } - CLOD_PAGE_FIRST_NODE_BLOCK + count <= pages[e].part.Counts().nodes, "no node at block {} of page {}", block, e);
			const uint32_t at = pages[e].firstNode + block - CLOD_PAGE_FIRST_NODE_BLOCK;
			const uint32_t number = index.nodeNumbers.empty() ? at : index.nodeNumbers[at];
			Require(uint64_t{ number } + count <= entry.nodes.size(), "node {} of {}", number, entry.nodes.size());
			return number;
		}
		uint32_t PortalNumber(uint32_t e, uint32_t portal) const
		{
			Require(portal < pages[e].part.Counts().portals, "page {} has no portal {}", e, portal);
			const uint32_t at = pages[e].firstPortal + portal, number = index.portalNumbers.empty() ? at : index.portalNumbers[at];
			Require(number < entry.assemblyInstances.size(), "portal {} of {}", number, entry.assemblyInstances.size());
			return number;
		}

		void MakeNodes()
		{
			out.nodes.resize(entry.nodes.size());
			const bool skinned = std::ranges::any_of(pages, [](const Page& page) { return page.part.Counts().skinnedNodes != 0u; });
			if (skinned) out.nodeSkinningInfos.resize(entry.nodes.size());
			for (uint32_t e = 0; e < pages.size(); ++e) {
				const PartSections& part = pages[e].part;
				Require(!skinned || part.Counts().skinnedNodes == part.Counts().nodes, "page {}: some of its nodes have bones", e);
				for (uint32_t n = 0; n < part.Counts().nodes; ++n) {
					const CLodPageNode from = part.Node(n);
					const uint32_t number = NodeNumber(e, n + CLOD_PAGE_FIRST_NODE_BLOCK, 1u), kind = CLodPageNodeKind(from);
					ClusterLODNode& node = out.nodes[number];
					node.traversalMetric = { from.cullingSphere, from.lodSphere, from.quadricError, 0.0f, 0.0f, 0u };
					if (CLodPageNodeHasChannels(from) != 0u) {
						node.traversalMetric.maxMeasuredGeometricError = from.measuredError, node.traversalMetric.maxAppearanceError = from.appearanceError;
						node.traversalMetric.channelFlags = CLOD_NODE_CHANNELS_PRESENT;
					}
					if (skinned) {
						const CLodPageNodeSkinning skinning = part.NodeSkinning(n);
						Require(uint64_t{ skinning.firstBone } + skinning.boneCount <= part.Counts().nodeBones, "page {}: node {}'s bones", e, n);
						out.nodeSkinningInfos[number] = { static_cast<uint32_t>(out.nodeBoneIndices.size()), skinning.boneCount, skinning.flags };
						for (uint32_t b = 0; b < skinning.boneCount; ++b) out.nodeBoneIndices.push_back(part.NodeBone(skinning.firstBone + b));
					}
					if (kind == CLOD_PAGE_NODE_INTERNAL) {
						const uint32_t children = CLodPageNodeChildCount(from);
						Require(children != 0u, "page {}: node {} has no children", e, n);
						node.range = { CLOD_NODE_INTERNAL, NodeNumber(CLodNodeAddressEntry({ from.target }), CLodNodeAddressBlock({ from.target }), children), children - 1u, 0u };
						continue;
					}
					const Group& group = groups[from.group];
					if (group.hasOther) node.traversalMetric.maxQuadricError = std::max(from.quadricError, group.other.quadric); // one error for both branches
					if (kind == CLOD_PAGE_NODE_PORTAL) {
						node.range = { CLOD_NODE_PORTAL, PortalNumber(e, from.target), 0u, from.group };
						continue;
					}
					const Page& to = pages[CLodRunAddressEntry({ from.target })];
					const uint32_t first = CLodPageNodeFirstCluster(from), segment = to.segmentOf[first];
					Require(segment != kNone && segment >= out.groups[from.group].firstSegment && segment < out.groups[from.group].firstSegment + out.groups[from.group].segmentCount,
						"page {}: a leaf of group {} has another's clusters", e, from.group);
					uint32_t more = 0;
					if (kind == CLOD_PAGE_NODE_TRIANGLES) {
						Require(first + CLodPageNodeClusterCount(from) <= to.refined.size() && CLodPageNodeClusterCount(from) != 0u, "page {}: a leaf leaves its page", e);
						more = to.segmentOf[first + CLodPageNodeClusterCount(from) - 1u] - segment;
						Require(more < CLOD_LEAF_MAX_SEGMENTS, "page {}: a leaf has {} segments", e, more + 1u);
					}
					node.range = { kind == CLOD_PAGE_NODE_VOXELS ? CLOD_NODE_VOXEL_LEAF : CLOD_NODE_SEGMENT_LEAF, kind == CLOD_PAGE_NODE_VOXELS ? segment - out.groups[from.group].firstSegment : segment,
						static_cast<uint32_t>(out.segments[segment].refinedGroup + 1) | (more << CLOD_LEAF_MORE_SEGMENTS_SHIFT), from.group };
				}
			}
		}

		void MakePortals()
		{
			struct Placed { uint32_t entry = kNone, portal = 0; };
			std::vector<Placed> placed(entry.assemblyInstances.size());
			for (uint32_t e = 0; e < pages.size(); ++e) for (uint32_t p = 0; p < pages[e].part.Counts().portals; ++p) placed[PortalNumber(e, p)] = { e, p };
			if (placed.empty()) return;
			out.assemblyInstances.resize(placed.size());
			out.portalEntryErrors.resize(placed.size());
			std::map<std::pair<uint32_t, uint32_t>, uint32_t> transforms; // by page and instance
			bool remapped = false;
			for (uint32_t number = 0; number < placed.size(); ++number) {
				const uint32_t e = placed[number].entry;
				Require(e != kNone, "portal {} is in no page", number);
				const PartSections& part = pages[e].part;
				const CLodPortalRecord from = part.Portal(placed[number].portal);
				Require(from.instance < part.Counts().instances, "page {}: a portal into instance {}", e, from.instance);
				const CLodPartInstanceRecord instance = part.Instance(from.instance);
				const auto [transform, added] = transforms.try_emplace({ e, from.instance }, static_cast<uint32_t>(out.assemblyTransforms.size()));
				if (added) {
					out.assemblyTransforms.push_back({ instance.row0, instance.row1, instance.row2 });
					out.assemblyTransformMaterialBases.push_back(instance.materialBase);
					Require(uint64_t{ instance.firstBoneRemap } + instance.boneRemapCount <= part.Counts().boneRemaps, "page {}: instance {}'s bones", e, from.instance);
					ClusterLODAssemblyBoneRemap& remap = out.assemblyBoneRemaps.emplace_back();
					remap.skinBase = instance.skinBase;
					remapped |= instance.skinBase != 0u;
					if (instance.boneRemapCount != 0u) {
						remap.remapIndexBase = static_cast<uint32_t>(out.assemblyBoneRemapIndices.size()), remap.remapIndexCount = instance.boneRemapCount;
						for (uint32_t b = 0; b < instance.boneRemapCount; ++b) out.assemblyBoneRemapIndices.push_back(part.BoneRemap(instance.firstBoneRemap + b));
						remapped = true;
					}
				}
				const uint32_t reference = CLodPartInstancePart(instance);
				Require(reference <= entry.externalParts.size(), "page {}: part reference {}", e, reference);
				ClusterLODAssemblyInstance& portal = out.assemblyInstances[number];
				portal.transformIndex = transform->second;
				portal.flags = CLodPortalFlags(from) | (reference != 0u ? CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL : 0u);
				portal.stackDepth = reference != 0u ? reference - 1u : entry.assemblyInstances[number].stackDepth;
				if (reference == 0u) portal.targetNode = NodeNumber(CLodPortalNodeEntry(from), CLodPortalNodeBlock(from), 1u);
				out.portalEntryErrors[number] = from.entryError;
			}
			if (!remapped) out.assemblyBoneRemaps.clear();
		}
	};
}

std::string ReadPart(const ClusterLODPrebuiltData& entry, const PartIndex& index, const std::function<std::span<const std::byte>(uint32_t entry)>& page, ClusterLODPrebuiltData& out)
{
	try {
		Reader{ entry, index, page, out }.Run();
		return {};
	} catch (const std::exception& e) {
		out = {};
		return e.what();
	}
}

namespace {
	// The tables with their segments as pages give them: in the order of their groups, and voxel segments that follow each other in a page and
	// refine into the same group as one where no leaf divides them.
	ClusterLODPrebuiltData SegmentsAsInPages(const ClusterLODPrebuiltData& tables)
	{
		std::vector<uint32_t> numbers(tables.segments.size(), 0u); // new ones
		std::vector<ClusterLODGroupSegment> segments;
		std::vector<ClusterLODGroup> groups = tables.groups;
		std::vector<uint8_t> beginsLeaf(tables.segments.size(), 0u);
		for (const ClusterLODNode& node : tables.nodes) {
			if (node.range.kind != CLOD_NODE_VOXEL_LEAF || node.range.ownerGroupId >= groups.size()) continue;
			const uint32_t segment = groups[node.range.ownerGroupId].firstSegment + node.range.indexOrOffset;
			if (segment < beginsLeaf.size()) beginsLeaf[segment] = 1u;
		}
		for (ClusterLODGroup& group : groups) {
			const uint32_t first = group.firstSegment, count = group.segmentCount;
			if (count == 0u) continue;
			group.firstSegment = static_cast<uint32_t>(segments.size());
			for (uint32_t s = first; s < first + count && s < tables.segments.size(); ++s) {
				const ClusterLODGroupSegment& segment = tables.segments[s];
				ClusterLODGroupSegment* last = segments.size() > group.firstSegment ? &segments.back() : nullptr;
				if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u && last != nullptr && beginsLeaf[s] == 0u && last->refinedGroup == segment.refinedGroup && last->pageIndex == segment.pageIndex &&
					last->firstMeshletInPage + last->meshletCount == segment.firstMeshletInPage) {
					last->meshletCount += segment.meshletCount;
				} else {
					segments.push_back(segment);
				}
				numbers[s] = static_cast<uint32_t>(segments.size()) - 1u;
			}
			group.segmentCount = static_cast<uint32_t>(segments.size()) - group.firstSegment;
			group.terminalSegmentCount = static_cast<uint32_t>(std::count_if(segments.begin() + group.firstSegment, segments.end(), [](const ClusterLODGroupSegment& s) { return s.refinedGroup < 0; }));
		}
		ClusterLODPrebuiltData out = tables;
		for (ClusterLODNode& node : out.nodes) {
			if (node.range.kind == CLOD_NODE_SEGMENT_LEAF && node.range.indexOrOffset < numbers.size()) node.range.indexOrOffset = numbers[node.range.indexOrOffset];
			if (node.range.kind != CLOD_NODE_VOXEL_LEAF || node.range.ownerGroupId >= groups.size()) continue;
			const uint32_t segment = tables.groups[node.range.ownerGroupId].firstSegment + node.range.indexOrOffset;
			if (segment < numbers.size()) node.range.indexOrOffset = numbers[segment] - groups[node.range.ownerGroupId].firstSegment;
		}
		out.groups = std::move(groups);
		out.segments = std::move(segments);
		return out;
	}
}

std::vector<std::string> FindReadDifferences(const ClusterLODPrebuiltData& read, const ClusterLODPrebuiltData& tables)
{
	const ClusterLODPrebuiltData entry = SegmentsAsInPages(tables);
	std::map<std::string_view, size_t> out;
	const auto differ = [&](const char* field, size_t index) { out.try_emplace(field, index); };
	const auto same = [](const auto& a, const auto& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
	if (read.groups.size() != entry.groups.size()) differ("groups", 0u);
	for (size_t g = 0; g < std::min(read.groups.size(), entry.groups.size()); ++g) {
		const ClusterLODGroup &a = read.groups[g], &b = entry.groups[g];
		if (!same(a.bounds, b.bounds)) differ("group.bounds", g);
		if (a.meshletCount != b.meshletCount) differ("group.meshletCount", g);
		if (a.groupVertexCount != b.groupVertexCount) differ("group.groupVertexCount", g);
		if ((b.segmentCount != 0u && a.firstSegment != b.firstSegment) || a.segmentCount != b.segmentCount) differ("group.segments", g);
		if (a.terminalSegmentCount != b.terminalSegmentCount) differ("group.terminalSegmentCount", g);
		if (a.flags != b.flags) differ("group.flags", g);
		if (a.pageMapBase != b.pageMapBase || a.pageCount != b.pageCount) differ("group.pages", g);
		if (!same(a.representationError, b.representationError)) differ("group.representationError", g);
		if (a.branchGroupId != b.branchGroupId) differ("group.branchGroupId", g);
	}
	const auto table = [&](const char* field, const auto& a, const auto& b) {
		if (a.size() != b.size()) return differ(field, std::min(a.size(), b.size()));
		for (size_t i = 0; i < a.size(); ++i) if (!same(a[i], b[i])) return differ(field, i);
	};
	table("segments", read.segments, entry.segments);
	table("groupPageReferences", read.groupPageReferences, entry.groupPageReferences);
	table("groupPageReferenceOffsets", read.groupPageReferenceOffsets, entry.groupPageReferenceOffsets);
	table("pageDiskLocators", read.pageDiskLocators, entry.pageDiskLocators);
	table("nodes", read.nodes, entry.nodes);
	table("portalEntryErrors", read.portalEntryErrors, entry.portalEntryErrors);
	if (read.nodeSkinningInfos.size() != entry.nodeSkinningInfos.size()) differ("node bones", 0u);
	else for (size_t n = 0; n < entry.nodeSkinningInfos.size(); ++n) {
		const ClusterLODNodeSkinningInfo &a = read.nodeSkinningInfos[n], &b = entry.nodeSkinningInfos[n];
		if (a.boneCount != b.boneCount || a.flags != b.flags || !std::equal(read.nodeBoneIndices.begin() + a.boneListOffset, read.nodeBoneIndices.begin() + a.boneListOffset + a.boneCount,
			entry.nodeBoneIndices.begin() + b.boneListOffset)) differ("node bones", n);
	}
	if (read.assemblyInstances.size() != entry.assemblyInstances.size()) differ("portals", 0u);
	else for (size_t p = 0; p < entry.assemblyInstances.size(); ++p) {
		const ClusterLODAssemblyInstance &a = read.assemblyInstances[p], &b = entry.assemblyInstances[p];
		const bool otherFile = (b.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u; // entered at its top, whatever node the tables name
		if ((!otherFile && a.targetNode != b.targetNode) || a.flags != b.flags || a.stackDepth != b.stackDepth) differ("portals", p);
		if (!same(read.assemblyTransforms[a.transformIndex], entry.assemblyTransforms[b.transformIndex])) differ("transforms", p);
		const uint32_t base = b.transformIndex < entry.assemblyTransformMaterialBases.size() ? entry.assemblyTransformMaterialBases[b.transformIndex] : 0u;
		if (read.assemblyTransformMaterialBases[a.transformIndex] != base) differ("material bases", p);
		const ClusterLODAssemblyBoneRemap from = a.transformIndex < read.assemblyBoneRemaps.size() ? read.assemblyBoneRemaps[a.transformIndex] : ClusterLODAssemblyBoneRemap{};
		const ClusterLODAssemblyBoneRemap to = b.transformIndex < entry.assemblyBoneRemaps.size() ? entry.assemblyBoneRemaps[b.transformIndex] : ClusterLODAssemblyBoneRemap{};
		if (from.remapIndexCount != to.remapIndexCount || from.skinBase != to.skinBase || (to.remapIndexCount != 0u && !std::equal(read.assemblyBoneRemapIndices.begin() + from.remapIndexBase,
			read.assemblyBoneRemapIndices.begin() + from.remapIndexBase + from.remapIndexCount, entry.assemblyBoneRemapIndices.begin() + to.remapIndexBase))) differ("bone remaps", p);
	}
	std::vector<std::string> findings;
	for (const auto& [field, at] : out) findings.push_back(std::format("read from its pages, {} differ, first {}", field, at));
	return findings;
}

}
