#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/Runtime/CLodPartPages.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <limits>
#include <span>

#include <spdlog/spdlog.h>

namespace org::clod {

namespace
{
	uint64_t NextAssetId()
	{
		static std::atomic<uint64_t> next{ 1u };
		return next.fetch_add(1u, std::memory_order_relaxed);
	}

	uint32_t ComputeCLodTraversalDepth(const std::vector<ClusterLODNode>& nodes, uint32_t topNodeIndex)
	{
		if (topNodeIndex >= nodes.size()) {
			return 0u;
		}

		std::function<uint32_t(uint32_t)> computeNodeDepth = [&](uint32_t nodeIndex) -> uint32_t {
			if (nodeIndex >= nodes.size()) {
				return 0u;
			}

			const ClusterLODNode& node = nodes[nodeIndex];
			if (node.range.kind != 0u) {
				return 1u;
			}

			const uint32_t childCount = node.range.countMinusOne + 1u;
			uint32_t maxChildDepth = 0u;
			for (uint32_t childIndex = 0; childIndex < childCount; ++childIndex) {
				maxChildDepth = std::max(maxChildDepth, computeNodeDepth(node.range.indexOrOffset + childIndex));
			}

			return 1u + maxChildDepth;
		};

		return computeNodeDepth(topNodeIndex);
	}

	BoundingSphere BuildObjectBoundingSphereFromTopNode(const std::vector<ClusterLODNode>& nodes, uint32_t topNodeIndex)
	{
		BoundingSphere sphere{};
		if (topNodeIndex >= nodes.size()) {
			return sphere;
		}

		const ClusterLODTraversalMetric& metric = nodes[topNodeIndex].traversalMetric;
		sphere.sphere = metric.cullingSphere;
		return sphere;
	}

	ClusterLODRuntimeSummary BuildRuntimeSummary(
		const std::vector<ClusterLODGroup>& groups,
		const std::vector<ClusterLODGroupSegment>& segments,
		const std::vector<ClusterLODGroupChunk>& groupChunks,
		const std::vector<ClusterLODNode>& nodes,
		uint32_t topNode)
	{
		ClusterLODRuntimeSummary summary{};
		summary.groupChunkHints.resize(groups.size());

		if (groups.empty()) {
			return summary;
		}

		for (size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex) {
			const auto& group = groups[groupIndex];
			if (groupIndex < groupChunks.size()) {
				const auto& chunk = groupChunks[groupIndex];
				auto& hint = summary.groupChunkHints[groupIndex];
				hint.groupVertexCount = chunk.groupVertexCount;
				hint.meshletCount = chunk.meshletCount;
				hint.meshletTrianglesByteCount = chunk.meshletTrianglesByteCount;
				hint.segmentCount = group.segmentCount;
				hint.pageCount = group.pageCount;
			}
			else {
				auto& hint = summary.groupChunkHints[groupIndex];
				hint.groupVertexCount = group.groupVertexCount;
				hint.meshletCount = group.meshletCount;
				hint.segmentCount = group.segmentCount;
				hint.pageCount = group.pageCount;
			}
		}

		ClusterLODGroupParents parents = CollectClusterLODGroupParents(groups, segments);
		summary.parents = std::move(parents.triangle);
		summary.voxelParents = std::move(parents.voxel);

		return summary;
	}

	void EnsureRootPartRecord(
		std::vector<ClusterLODPartRecord>& partRecords,
		uint32_t& rootPartIndex,
		uint32_t groupCount,
		uint32_t nodeCount,
		uint32_t transformCount,
		uint32_t instanceCount,
		uint32_t topNode)
	{
		if (partRecords.empty()) {
			ClusterLODPartRecord rootPart{};
			rootPart.groupBase = 0u;
			rootPart.groupCount = groupCount;
			rootPart.nodeBase = 0u;
			rootPart.nodeCount = nodeCount;
			rootPart.transformBase = 0u;
			rootPart.transformCount = transformCount;
			rootPart.instanceBase = 0u;
			rootPart.instanceCount = instanceCount;
			rootPart.topNode = topNode;
			rootPart.flags = CLOD_PART_RECORD_FLAG_ROOT;
			partRecords.push_back(rootPart);
			rootPartIndex = 0u;
			return;
		}

		if (rootPartIndex >= partRecords.size()) {
			rootPartIndex = 0u;
		}
		partRecords[rootPartIndex].flags |= CLOD_PART_RECORD_FLAG_ROOT;
	}
}

CLodMeshAsset::CLodMeshAsset(std::optional<ClusterLODPrebuiltData>&& prebuilt)
	: m_id(NextAssetId())
	, m_prebuilt(std::move(prebuilt))
{
	if (m_prebuilt.has_value()) {
		ApplyPrebuiltData(*m_prebuilt);
	}
}

void CLodMeshAsset::EnsureApplied()
{
	if (m_prebuilt.has_value() && (m_groups.empty() || m_segments.empty() || m_nodes.empty())) {
		ApplyPrebuiltData(m_prebuilt.value());
	}
}

void CLodMeshAsset::ReleasePrebuiltCopyUnlessDiskBacked()
{
	if (!m_prebuilt.has_value()) {
		return;
	}
	const auto& prebuilt = *m_prebuilt;
	const bool needsCloneableDiskMetadata =
		!prebuilt.pageDiskLocators.empty() &&
		!prebuilt.cacheSource.containerFileName.empty();
	if (!needsCloneableDiskMetadata) {
		m_prebuilt.reset();
	}
}

void CLodMeshAsset::ClearCacheBuildChunkData(bool shrinkToFit)
{
	auto clearChunkStorage = [shrinkToFit](auto& chunks) {
		chunks.clear();
		if (shrinkToFit) {
			chunks.shrink_to_fit();
		}
	};

	clearChunkStorage(m_cacheBuildChunkData.groupPageBlobs);
	clearChunkStorage(m_cacheBuildChunkData.meshPageBlobs);
}

void CLodMeshAsset::ReleaseChunkUploadData()
{
	ClearCacheBuildChunkData(true);
}

void CLodMeshAsset::ReleaseHierarchyCpuData()
{
	m_groups.clear();
	m_groups.shrink_to_fit();
	m_segments.clear();
	m_segments.shrink_to_fit();
	m_nodes.clear();
	m_nodes.shrink_to_fit();
	m_nodeSkinningInfos.clear();
	m_nodeSkinningInfos.shrink_to_fit();
	m_nodeBoneIndices.clear();
	m_nodeBoneIndices.shrink_to_fit();
	m_assemblyTransforms.clear();
	m_assemblyTransforms.shrink_to_fit();
	m_assemblyTransformMaterialBases.clear();
	m_assemblyTransformMaterialBases.shrink_to_fit();
	m_assemblyInstances.clear();
	m_assemblyInstances.shrink_to_fit();
	m_portalEntryErrors.clear();
	m_portalEntryErrors.shrink_to_fit();
	m_assemblyBoneRemaps.clear();
	m_assemblyBoneRemaps.shrink_to_fit();
	m_assemblyBoneRemapIndices.clear();
	m_assemblyBoneRemapIndices.shrink_to_fit();
}

CLodMeshAsset::HostBytes CLodMeshAsset::CountHostBytes() const
{
	const auto bytes = [](const auto&... vectors) {
		return (uint64_t{ 0 } + ... + uint64_t{ vectors.capacity() * sizeof(typename std::remove_cvref_t<decltype(vectors)>::value_type) });
	};
	HostBytes result;
	if (m_prebuilt) {
		const ClusterLODPrebuiltData& p = *m_prebuilt;
		result.prebuiltCopy = bytes(p.groups, p.segments, p.segmentBounds, p.groupChunks, p.groupDiskLocators, p.pageDiskLocators, p.groupPageReferences,
			p.groupPageReferenceOffsets, p.nodes, p.nodeSkinningInfos, p.nodeBoneIndices, p.lodNodeRanges, p.lodLevelRoots, p.assemblyTransforms,
			p.assemblyInstances, p.portalEntryErrors, p.assemblyBoneRemaps, p.assemblyBoneRemapIndices, p.partRecords, p.assemblyTransformMaterialBases,
			p.externalParts, p.paletteParts);
	}
	result.total = result.prebuiltCopy + bytes(m_groups, m_segments, m_groupChunks, m_runtimeSummary.groupChunkHints, m_groupDiskLocators,
		m_pageDiskLocators, m_groupPageReferences, m_groupPageReferenceOffsets, m_nodes, m_nodeSkinningInfos, m_nodeBoneIndices, m_lodNodeRanges,
		m_lodLevelRoots, m_assemblyTransforms, m_assemblyTransformMaterialBases, m_materialSlotScales, m_externalParts, m_paletteParts,
		m_assemblyInstances, m_portalEntryErrors, m_assemblyBoneRemaps, m_assemblyBoneRemapIndices, m_partRecords,
		m_runtimeSummary.parents.offsets, m_runtimeSummary.parents.groups, m_runtimeSummary.voxelParents.offsets, m_runtimeSummary.voxelParents.groups);
	if (m_partPages) result.total += bytes(m_partPages->pages, m_partPages->dependencyOffsets, m_partPages->dependencies, m_partPages->dependentOffsets,
		m_partPages->dependents, m_partPages->baseEntries, m_partPages->groupOffsets, m_partPages->groups, m_partPages->entryOfGroup);
	return result;
}

void CLodMeshAsset::ReleaseGroupChunkMetadataCpuData()
{
	m_groupChunks.clear();
	m_groupChunks.shrink_to_fit();
}

ClusterLODGroupParents CollectClusterLODGroupParents(std::span<const ClusterLODGroup> groups, std::span<const ClusterLODGroupSegment> segments)
{
	const uint32_t localGroupCount = static_cast<uint32_t>(groups.size());
	// A forked DAG has parents per branch (CLOD_GROUP_FLAG_BRANCH_*): an edge counts in the branches both ends are in.
	const bool forked = std::any_of(groups.begin(), groups.end(), [](const ClusterLODGroup& group) {
		return (group.flags & CLOD_GROUP_BRANCH_FLAGS) != 0u;
	});
	ClusterLODGroupParents out;
	out.forked = forked;
	// By branch: the triangle one, or all without forks, and the voxel one.
	std::array<std::vector<std::pair<uint32_t, uint32_t>>, 2> parents;
	const auto refines = [&](uint32_t parent, uint32_t group, uint32_t branches) {
		if (parent >= localGroupCount || group >= localGroupCount || parent == group) return;
		branches &= ClusterLODGroupBranches(groups[parent].flags) & ClusterLODGroupBranches(groups[group].flags);
		if (!forked || (branches & CLOD_BRANCH_TRIANGLE) != 0u) parents[0].emplace_back(group, parent);
		if (forked && (branches & CLOD_BRANCH_VOXEL) != 0u) parents[1].emplace_back(group, parent);
	};
	for (uint32_t groupLocalIndex = 0u; groupLocalIndex < localGroupCount; ++groupLocalIndex) {
		const auto& group = groups[groupLocalIndex];
		const uint32_t segEnd = std::min<uint32_t>(group.firstSegment + group.segmentCount, static_cast<uint32_t>(segments.size()));
		for (uint32_t segIndex = group.firstSegment; segIndex < segEnd; ++segIndex) {
			if (segments[segIndex].refinedGroup >= 0) refines(groupLocalIndex, static_cast<uint32_t>(segments[segIndex].refinedGroup), CLOD_BRANCH_ALL);
		}
		// The groups of a set name the one before them (CLOD_GROUP_FLAG_USED_WITH_NEXT): clusters refine into the last only.
		if (group.parentGroupId >= 0) refines(static_cast<uint32_t>(group.parentGroupId), groupLocalIndex, CLOD_BRANCH_ALL);
	}
	if (forked) {
		// Each relation answers for every group: a group in one branch only has the same parents in both.
		for (uint32_t branch = 0u; branch < 2u; ++branch) {
			const uint32_t only = branch == 0u ? CLOD_BRANCH_TRIANGLE : CLOD_BRANCH_VOXEL;
			const size_t count = parents[branch].size();
			for (size_t edge = 0u; edge < count; ++edge) {
				if (ClusterLODGroupBranches(groups[parents[branch][edge].first].flags) == only) parents[1u - branch].push_back(parents[branch][edge]);
			}
		}
		out.voxel = ClusterLODGroupRelation(localGroupCount, std::move(parents[1]));
	}
	out.triangle = ClusterLODGroupRelation(localGroupCount, std::move(parents[0]));
	return out;
}

std::vector<uint32_t> ClusterLODBaseBranches(std::span<const ClusterLODGroup> groups, const ClusterLODGroupParents& groupParents,
	std::span<const ClusterLODNode> nodes, uint32_t topNode)
{
	const uint32_t localGroupCount = static_cast<uint32_t>(groups.size());
	// The coarsest groups of each branch: the groups in it with no parent in it. Shadow records are in no branch.
	const bool forked = groupParents.forked;
	const auto isTop = [&](const ClusterLODGroupRelation& parents, uint32_t group) {
		return parents.Of(ClusterLODFirstUsedWith(groups, group)).empty();
	};
	std::vector<uint32_t> rootBranches(localGroupCount, 0u);
	for (uint32_t groupLocalIndex = 0u; groupLocalIndex < localGroupCount; ++groupLocalIndex) {
		if (!forked) {
			rootBranches[groupLocalIndex] = isTop(groupParents.triangle, groupLocalIndex) ? CLOD_BRANCH_ALL : 0u;
			continue;
		}
		const uint32_t branches = ClusterLODGroupBranches(groups[groupLocalIndex].flags);
		if ((branches & CLOD_BRANCH_TRIANGLE) != 0u && isTop(groupParents.triangle, groupLocalIndex)) {
			rootBranches[groupLocalIndex] |= CLOD_BRANCH_TRIANGLE;
		}
		if ((branches & CLOD_BRANCH_VOXEL) != 0u && isTop(groupParents.voxel, groupLocalIndex)) {
			rootBranches[groupLocalIndex] |= CLOD_BRANCH_VOXEL;
		}
	}
	// Those the draw itself reaches: a part behind a portal (a library part of an assembly, an embedded merged mesh) is not the
	// mesh's base, and is loaded for the groups whose portals enter it.
	std::vector<uint8_t> reached(localGroupCount, nodes.empty() ? 1u : 0u);
	if (!nodes.empty()) {
		std::vector<uint8_t> visited(nodes.size(), 0u);
		std::vector<uint32_t> stack{ topNode };
		while (!stack.empty()) {
			const uint32_t index = stack.back();
			stack.pop_back();
			if (index >= nodes.size() || visited[index]) continue;
			visited[index] = 1u;
			const ClusterLODNode& node = nodes[index];
			if (node.range.kind == CLOD_NODE_INTERNAL) {
				for (uint32_t child = 0u; child <= node.range.countMinusOne; ++child) stack.push_back(node.range.indexOrOffset + child);
			} else if (node.range.ownerGroupId < localGroupCount) {
				reached[node.range.ownerGroupId] = 1u;
			}
		}
	}
	for (uint32_t group = 0u; group < localGroupCount; ++group) {
		// A link group has nothing to load.
		if (reached[group] == 0u || (groups[group].flags & CLOD_GROUP_FLAG_HAS_PORTALS) != 0u) rootBranches[group] = 0u;
	}
	return rootBranches;
}

namespace {
	// CLodMeshAsset::MaterialSlotScales. A transform's part takes the slots from its base up to the next part's base.
	std::vector<float> LargestSlotScales(const std::vector<ClusterLODAssemblyTransform>& transforms, const std::vector<uint32_t>& bases,
		uint32_t slotCount)
	{
		std::vector<float> scales;
		if (slotCount <= 1u) return scales;
		scales.assign(slotCount, 0.0f); // 0: no part starts here
		for (size_t t = 0; t < (std::min)(transforms.size(), bases.size()); ++t) {
			if (bases[t] < slotCount) scales[bases[t]] = (std::max)({ scales[bases[t]], AssemblyTransformMaxScale(transforms[t]), 1.0f });
		}
		float current = 1.0f;
		for (float& scale : scales) {
			if (scale > 0.0f) current = scale;
			scale = current;
		}
		return scales;
	}
}

void CLodMeshAsset::ApplyPrebuiltData(const ClusterLODPrebuiltData& data)
{
	const bool hasDiskBackedStreamingSource = !data.pageDiskLocators.empty() && !data.cacheSource.containerFileName.empty();

	m_groups = data.groups;
	m_segments = data.segments;
	m_groupChunks = data.groupChunks;
	if (hasDiskBackedStreamingSource && m_groupChunks.size() != m_groups.size()) {
		m_groupChunks.assign(m_groups.size(), {});
		for (size_t groupIndex = 0; groupIndex < m_groups.size(); ++groupIndex) {
			m_groupChunks[groupIndex].groupVertexCount = m_groups[groupIndex].groupVertexCount;
			m_groupChunks[groupIndex].meshletCount = m_groups[groupIndex].meshletCount;
		}
	}
	ClearCacheBuildChunkData(false);
	m_groupDiskLocators = data.groupDiskLocators;
	m_pageDiskLocators = data.pageDiskLocators;
	m_partPages = data.partPages;
	m_groupPageReferences = data.groupPageReferences;
	m_groupPageReferenceOffsets = data.groupPageReferenceOffsets;
	m_trianglePageCount = data.trianglePageCount;
	m_voxelPageBase = data.voxelPageBase;
	m_voxelPageCount = data.voxelPageCount;
	m_cacheSource = data.cacheSource;
	m_nodes = data.nodes;
	m_nodeSkinningInfos = data.nodeSkinningInfos;
	m_nodeBoneIndices = data.nodeBoneIndices;
	m_nodeBoneLimit = data.nodeBoneLimit;
	m_vertexFlags = data.vertexFlags;
	m_vertexByteSize = data.vertexByteSize;
	m_skinningVertexByteSize = data.skinningVertexByteSize;
	m_lodNodeRanges = data.lodNodeRanges;
	m_lodLevelRoots = data.lodLevelRoots;
	m_assemblyTransforms = data.assemblyTransforms;
	m_assemblyTransformMaterialBases = data.assemblyTransformMaterialBases;
	m_materialSlotCount = (std::max)(data.materialSlotCount, 1u);
	m_materialSlotScales = LargestSlotScales(m_assemblyTransforms, m_assemblyTransformMaterialBases, m_materialSlotCount);
	m_externalParts = data.externalParts;
	m_paletteParts = data.paletteParts;
	m_assemblyInstances = data.assemblyInstances;
	m_portalEntryErrors = data.portalEntryErrors;
	// Without them (geometry built in memory by other means), the coarsest groups are what a portal enters.
	m_portalEntryErrors.resize(m_assemblyInstances.size(), std::numeric_limits<float>::max());
	m_assemblyBoneRemaps = data.assemblyBoneRemaps;
	m_assemblyBoneRemapIndices = data.assemblyBoneRemapIndices;
	m_partRecords = data.partRecords;
	m_rootPartIndex = data.rootPartIndex;
	m_topNode = 0;
	EnsureRootPartRecord(
		m_partRecords,
		m_rootPartIndex,
		static_cast<uint32_t>(m_groups.size()),
		static_cast<uint32_t>(m_nodes.size()),
		static_cast<uint32_t>(m_assemblyTransforms.size()),
		static_cast<uint32_t>(m_assemblyInstances.size()),
		m_topNode);
	m_runtimeSummary = BuildRuntimeSummary(
		m_groups,
		m_segments,
		m_groupChunks,
		m_nodes,
		m_topNode);
	if (m_prebuilt.has_value()) {
		m_prebuilt->partRecords = m_partRecords;
		m_prebuilt->rootPartIndex = m_rootPartIndex;
	}
	m_objectBounds = data.objectBoundingSphere;
	{
		uint32_t voxelGroupCount = 0;
		for (const ClusterLODGroup& group : m_groups) {
			if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) {
				voxelGroupCount++;
			}
		}
		if (voxelGroupCount != 0u) {
			spdlog::debug(
				"ClusterLOD runtime adoption: groups={} voxel_groups={} nodes={} cache_hash=0x{:016X}",
				m_groups.size(),
				voxelGroupCount,
				m_nodes.size(),
				data.cacheSource.buildConfigHash);
		}
	}

	m_maxDepth = data.maxDepth;
	m_maxTraversalDepth = data.maxTraversalDepth;
	if (m_lodLevelRoots.empty()) {
		m_maxDepth = 0;
		for (const auto& group : m_groups) {
			m_maxDepth = std::max<uint32_t>(m_maxDepth, static_cast<uint32_t>(std::max(group.depth, 0)));
		}
		m_lodLevelRoots.resize(m_maxDepth + 1);
		for (uint32_t depth = 0; depth <= m_maxDepth; ++depth) {
			m_lodLevelRoots[depth] = 1u + depth;
		}
	}
	if (m_lodNodeRanges.empty()) {
		m_lodNodeRanges.resize(m_lodLevelRoots.size());
	}
	if (m_maxTraversalDepth == 0u && !m_nodes.empty()) {
		m_maxTraversalDepth = ComputeCLodTraversalDepth(m_nodes, m_topNode);
	}

	
	if (m_objectBounds.sphere.w <= 0.0f && !m_nodes.empty())
	{
		m_objectBounds = BuildObjectBoundingSphereFromTopNode(m_nodes, m_topNode);
	}
}

void CLodMeshAsset::AdoptDiskStreamingMetadata(const ClusterLODPrebuiltData& data)
{
	if (data.pageDiskLocators.empty() || data.cacheSource.containerFileName.empty()) {
		return;
	}

	m_groupDiskLocators = data.groupDiskLocators;
	m_pageDiskLocators = data.pageDiskLocators;
	m_partPages = data.partPages;
	m_groupPageReferences = data.groupPageReferences;
	m_groupPageReferenceOffsets = data.groupPageReferenceOffsets;
	m_trianglePageCount = data.trianglePageCount;
	m_voxelPageBase = data.voxelPageBase;
	m_voxelPageCount = data.voxelPageCount;
	m_cacheSource = data.cacheSource;
	m_partRecords = data.partRecords;
	m_rootPartIndex = data.rootPartIndex;
	EnsureRootPartRecord(
		m_partRecords,
		m_rootPartIndex,
		static_cast<uint32_t>(m_groups.size()),
		static_cast<uint32_t>(m_nodes.size()),
		static_cast<uint32_t>(m_assemblyTransforms.size()),
		static_cast<uint32_t>(m_assemblyInstances.size()),
		m_topNode);
	if (m_prebuilt.has_value()) {
		m_prebuilt->groupDiskLocators = data.groupDiskLocators;
		m_prebuilt->pageDiskLocators = data.pageDiskLocators;
		m_prebuilt->partPages = data.partPages;
		m_prebuilt->groupPageReferences = data.groupPageReferences;
		m_prebuilt->groupPageReferenceOffsets = data.groupPageReferenceOffsets;
		m_prebuilt->trianglePageCount = data.trianglePageCount;
		m_prebuilt->voxelPageBase = data.voxelPageBase;
		m_prebuilt->voxelPageCount = data.voxelPageCount;
		m_prebuilt->cacheSource = data.cacheSource;
		m_prebuilt->partRecords = m_partRecords;
		m_prebuilt->rootPartIndex = m_rootPartIndex;
	}

	if (m_groupChunks.size() != m_groups.size()) {
		m_groupChunks.assign(m_groups.size(), {});
		for (size_t groupIndex = 0; groupIndex < m_groups.size(); ++groupIndex) {
			m_groupChunks[groupIndex].groupVertexCount = m_groups[groupIndex].groupVertexCount;
			m_groupChunks[groupIndex].meshletCount = m_groups[groupIndex].meshletCount;
		}
	}

	m_runtimeSummary = BuildRuntimeSummary(
		m_groups,
		m_segments,
		m_groupChunks,
		m_nodes,
		m_topNode);

	ClearCacheBuildChunkData(false);
}

CLodPartView CLodMeshAsset::Part() const {
	CLodPartView part;
	part.m_groups = m_groups;
	part.m_segments = m_segments;
	part.m_nodes = m_nodes;
	part.m_nodeSkinningInfos = m_nodeSkinningInfos;
	part.m_nodeBoneIndices = m_nodeBoneIndices;
	part.m_portals = m_assemblyInstances;
	part.m_portalEntryErrors = m_portalEntryErrors;
	part.m_transforms = m_assemblyTransforms;
	part.m_transformMaterialBases = m_assemblyTransformMaterialBases;
	part.m_boneRemaps = m_assemblyBoneRemaps;
	part.m_boneRemapIndices = m_assemblyBoneRemapIndices;
	part.m_levelTopNodes = m_lodLevelRoots;
	part.m_groupPageReferences = m_groupPageReferences;
	part.m_groupPageReferenceOffsets = m_groupPageReferenceOffsets;
	part.m_externalParts = m_externalParts;
	part.m_topNode = m_topNode;
	return part;
}

ClusterLODPrebuiltData CLodMeshAsset::GetPrebuiltData() const
{
	ClusterLODPrebuiltData out = m_prebuilt.value_or(ClusterLODPrebuiltData{});
	if (!m_groups.empty()) {
		out.groups = m_groups;
	}
	if (!m_segments.empty()) {
		out.segments = m_segments;
	}
	out.objectBoundingSphere = m_objectBounds;
	if (!m_groupChunks.empty()) {
		out.groupChunks = m_groupChunks;
	}
	out.groupDiskLocators = m_groupDiskLocators;
	out.pageDiskLocators = m_pageDiskLocators;
	out.partPages = m_partPages;
	out.groupPageReferences = m_groupPageReferences;
	out.groupPageReferenceOffsets = m_groupPageReferenceOffsets;
	out.trianglePageCount = m_trianglePageCount;
	out.voxelPageBase = m_voxelPageBase;
	out.voxelPageCount = m_voxelPageCount;
	out.cacheSource = m_cacheSource;
	if (!m_nodes.empty()) {
		out.nodes = m_nodes;
	}
	if (!m_nodeSkinningInfos.empty()) out.nodeSkinningInfos = m_nodeSkinningInfos;
	if (!m_nodeBoneIndices.empty()) out.nodeBoneIndices = m_nodeBoneIndices;
	out.nodeBoneLimit = m_nodeBoneLimit;
	out.vertexFlags = m_vertexFlags;
	out.vertexByteSize = m_vertexByteSize;
	out.skinningVertexByteSize = m_skinningVertexByteSize;
	if (!m_lodNodeRanges.empty()) {
		out.lodNodeRanges = m_lodNodeRanges;
	}
	if (!m_lodLevelRoots.empty()) {
		out.lodLevelRoots = m_lodLevelRoots;
	}
	if (!m_assemblyTransforms.empty()) {
		out.assemblyTransforms = m_assemblyTransforms;
	}
	out.assemblyTransformMaterialBases = m_assemblyTransformMaterialBases;
	out.materialSlotCount = m_materialSlotCount;
	out.externalParts = m_externalParts;
	out.paletteParts = m_paletteParts;
	if (!m_assemblyInstances.empty()) {
		out.assemblyInstances = m_assemblyInstances;
		out.portalEntryErrors = m_portalEntryErrors;
	}
	if (!m_assemblyBoneRemaps.empty()) {
		out.assemblyBoneRemaps = m_assemblyBoneRemaps;
	}
	if (!m_assemblyBoneRemapIndices.empty()) {
		out.assemblyBoneRemapIndices = m_assemblyBoneRemapIndices;
	}
	if (!m_partRecords.empty()) {
		out.partRecords = m_partRecords;
	}
	out.rootPartIndex = m_rootPartIndex;
	out.maxDepth = m_maxDepth;
	out.maxTraversalDepth = m_maxTraversalDepth;
	return out;
}

ClusterLODCacheBuildPayload CLodMeshAsset::GetCacheBuildPayload() const
{
	ClusterLODCacheBuildPayload payload{};
	payload.groupPageBlobs = &m_cacheBuildChunkData.groupPageBlobs;
	payload.meshPageBlobs = &m_cacheBuildChunkData.meshPageBlobs;
	return payload;
}

ClusterLODCacheBuildOwnedData CLodMeshAsset::GetCacheBuildOwnedData() const
{
	ClusterLODCacheBuildOwnedData owned{};
	owned.groupPageBlobs = m_cacheBuildChunkData.groupPageBlobs;
	owned.meshPageBlobs = m_cacheBuildChunkData.meshPageBlobs;
	return owned;
}

} // namespace org::clod
