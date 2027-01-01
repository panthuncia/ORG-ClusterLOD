#pragma once

#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <meshoptimizer.h>
#include <optional>
#include <span>
#include <vector>
#include <ORGClusterLOD/VoxelGroupBuilder.h>
#include <ORGClusterLOD/clodPageFormat.h>

namespace org::clod::clod_detail {
	constexpr uint32_t CLOD_STREAMING_PAGE_SIZE_BYTES = CLOD_PAGE_SIZE;
	// The most records one refined group's link takes: a triangle and a voxel one, each with its further targets (CLodLinkTargets).
	constexpr uint32_t kMaxLinkRecords = 2u * (1u + (CLOD_LINK_MAX_TARGETS - 1u + 7u) / 8u);
	// What a leaf can add to its page besides its clusters, so that a group's pages leave room for it.
	constexpr CLodPartSectionsCounts LeafPartSections(uint32_t runs, uint32_t segments)
	{
		return { .runs = runs, .links = segments * kMaxLinkRecords };
	}
	constexpr uint32_t CLOD_NATIVE_POSITION_STRIDE_BYTES = CLOD_POSITION_FORMAT_FLOAT3_STRIDE_BYTES;

	inline void AppendBits(std::vector<uint32_t>& words, uint64_t& bitCursor, uint32_t value, uint32_t bitCount)
	{
		if (bitCount == 0)
		{
			return;
		}

		const uint64_t requiredBits = bitCursor + bitCount;
		const size_t requiredWords = static_cast<size_t>((requiredBits + 31ull) / 32ull);
		if (words.size() < requiredWords)
		{
			words.resize(requiredWords, 0u);
		}

		const uint64_t bitOffset = bitCursor & 31ull;
		const uint64_t wordIndex = bitCursor >> 5ull;
		const uint64_t mask = (bitCount >= 32u) ? 0xffffffffull : ((1ull << bitCount) - 1ull);
		const uint64_t clampedValue = static_cast<uint64_t>(value) & mask;
		words[static_cast<size_t>(wordIndex)] |= static_cast<uint32_t>(clampedValue << bitOffset);

		const uint32_t spillBits = static_cast<uint32_t>(bitOffset) + bitCount;
		if (spillBits > 32u)
		{
			if (words.size() <= static_cast<size_t>(wordIndex + 1ull))
			{
				words.resize(static_cast<size_t>(wordIndex + 2ull), 0u);
			}
			words[static_cast<size_t>(wordIndex + 1ull)] |= static_cast<uint32_t>(clampedValue >> (32u - static_cast<uint32_t>(bitOffset)));
		}

		bitCursor += bitCount;
	}

	// What a triangle page being filled holds: the counts its layout depends on, with the storage of the per-set bits.
	struct TrianglePageTotals
	{
		CLodTrianglePageCounts counts;
		std::vector<uint64_t> attributeBitsPerSet;

		CLodTrianglePageCounts Counts() const
		{
			CLodTrianglePageCounts result = counts;
			result.bitsPerSet = attributeBitsPerSet;
			return result;
		}
	};

	// One group's error channels (stage 3, docs/clod-simplification-validation.md), mesh units: what the group's simplified output
	// (the clusters of the segments that refine into it) deviates from the original surface, made monotone through the DAG.
	struct ClusterLODGroupErrorChannels
	{
		float geometric = 0.0f;  // two-sided sampled deviation; FLT_MAX for a terminal group
		float appearance = 0.0f; // sqrt of the integrated squared shading-normal chord (sqrt Q_N)
	};

	struct ClusterLODBuildState
	{
		std::vector<ClusterLODGroup> groups;
		std::vector<ClusterLODGroupSegment> segments;
		std::vector<BoundingSphere> segmentBounds;
		std::vector<ClusterLODGroupChunk> groupChunks;
		std::vector<std::vector<std::vector<std::byte>>> groupPageBlobs;

		// Raw per-group streams kept for voxel fallback candidate construction.
		std::vector<std::vector<std::byte>> groupVertexChunks;
		std::vector<std::vector<std::byte>> groupSkinningChunks;
		std::vector<std::vector<uint32_t>> groupMeshletVertexChunks;
		std::vector<std::vector<meshopt_Meshlet>> groupMeshletChunks;
		std::vector<std::vector<uint8_t>> groupMeshletTriangleChunks;
		std::vector<std::vector<int32_t>> groupMeshletRefinedGroupChunks;
		// Stage 6 texture channel only (lodErrorChannelsTexture): each group vertex's build vertex id, to read its UV set and chart.
		std::vector<std::vector<uint32_t>> groupVertexGlobalIdChunks;

		std::vector<ClusterLODNode> nodes;
		std::vector<uint8_t> traversalGroupMask;
		// A portal: the group it opens from (CLOD_GROUP_FLAG_HAS_PORTALS) and its instance.
		struct Portal { uint32_t group = 0; uint32_t instance = 0; };
		std::vector<Portal> portals;
		uint32_t topNode = 0;
		uint32_t maxDepth = 0;
		uint32_t maxTraversalDepth = 0;
		VoxelGroupMapping voxelGroupMapping;
		std::vector<VoxelGroupPayload> voxelCarryPayloads;

		// A forked DAG (CLOD_GROUP_FLAG_BRANCH_*): the voxel-branch bounds of shared groups whose boundary differs there.
		// BuildClusterLODTraversalHierarchy turns them, and any parent that differs per branch, into shadow records.
		std::vector<clodBounds> forkVoxelBounds;
		std::vector<uint8_t> forkHasVoxelBounds;
		// Per group when ClusterLODBuilderSettings::lodErrorChannels measured them; empty otherwise. The traversal hierarchy
		// writes them into its nodes.
		std::vector<ClusterLODGroupErrorChannels> errorChannels;

		// Stage 6 step 2 (ClusterLODBuilderSettings::lodErrorChannelsTextureRemap): per group, per meshlet of its raw meshlet chunk
		// (the order of its page blobs), the cluster's UV remap block (ClusterLODUvRemap.h), empty for most and when the setting is
		// off. FinalizeMeshWidePagePacking appends them to their clusters' pages and counts what it wrote.
		std::vector<std::vector<std::vector<std::byte>>> meshletUvRemaps;
		uint32_t uvRemapClustersWritten = 0;
		uint64_t uvRemapBytesWritten = 0;
		// Stage 6 step 3 (ClusterLODBuilderSettings::lodNormalSpread): per group, per meshlet of its raw meshlet chunk, the cluster's
		// normal spread block (ClusterLODNormalSpread.h), empty for leaves, flat clusters and when the setting is off.
		// FinalizeMeshWidePagePacking appends them to their clusters' pages after any remap block and counts what it wrote.
		std::vector<std::vector<std::vector<std::byte>>> meshletNormalSpreads;
		uint32_t normalSpreadClustersWritten = 0;
		uint64_t normalSpreadBytesWritten = 0;
	};

	// One group's clusters to pages, for builders that form their own groups (merge hierarchies).
	struct MergeCapturedCluster
	{
		int32_t refinedGroup = -1;
		clodBounds bounds{};
		uint32_t indicesOffset = 0;
		uint32_t indexCount = 0;
		uint32_t vertexCount = 0;
		uint32_t materialSlot = 0;
	};
	struct MergeCapturedGroup
	{
		int depth = 0;
		clodBounds simplified{};
		std::vector<unsigned int> flattenedIndices; // global vertex indices, cluster after cluster
		std::vector<MergeCapturedCluster> clusters;
		bool writeMaterialSlots = false;
	};
	struct MergeGroupOutput
	{
		ClusterLODGroup group{};
		std::vector<ClusterLODGroupSegment> segments;
		std::vector<BoundingSphere> segmentBounds;
		std::vector<std::vector<std::byte>> pageBlobs;
		ClusterLODGroupChunk groupChunk{};
	};
	MergeGroupOutput BuildMergeGroupOutput(
		const MergeCapturedGroup& group,
		uint32_t sourceGroupLocalIndex,
		const std::vector<std::byte>& vertices,
		const std::vector<AttributeSetData>& attributeSets, // by vertex; empty: the vertices' own UV set
		unsigned int vertexFlags,
		size_t vertexStrideBytes,
		std::optional<uint32_t> positionExponent = std::nullopt, // the mesh's, when these vertices are not all of its
		const std::vector<std::byte>* skinningVertices = nullptr, // MergeSkinVertex by vertex; null: no bone moves the group
		uint32_t nodeBoneLimit = CLOD_NODE_BONE_LIMIT_DEFAULT);
	// A vertex as the builder reads bones from it.
	struct MergeSkinVertex
	{
		DirectX::XMFLOAT3 position;
		DirectX::XMFLOAT3 normal;
		ClusterLODMergeInfluences influences;
	};
	static_assert(sizeof(MergeSkinVertex) == 88u);

	// A merge node's voxel children voxelized together (ClusterLODMergeHierarchy.cpp), before it is accepted.
	struct MergeVoxelization
	{
		VoxelGroupPayload payload; // a cell's refinedGroup: which of the groups given to AppendMergeVoxelGroup
		uint32_t cubes = 0;
	};
	// Voxelizations of the same triangles' materials at one width, each thinned alone: a place that several of them keep is drawn for one only, since the
	// others' cells would lie in the same depth. In each cube it is the one that is owed most by its part of the cells there. No place is lost.
	// One can be left without cells.
	void DrawPlacesOnce(std::span<MergeVoxelization* const> materials);
	// Cut into pieces that make at most this many clusters each.
	std::vector<MergeVoxelization> SplitMergeVoxels(MergeVoxelization&& voxels, uint32_t maxClusters, uint32_t nodeBoneLimit);
	struct MergeVoxelCost
	{
		uint32_t clusters = 0;
		uint32_t clustersAtBoneLimit = 0; // ended before another bone
		uint32_t leaves = 0; // one for each group it refines into
		uint64_t bytes = 0;  // of its pages
	};
	MergeVoxelCost MeasureMergeVoxels(const MergeVoxelization& voxels, uint32_t nodeBoneLimit);
	// The material's sampler for vertices that hold its UV set at this byte offset.
	VoxelCoverageMaterialSampler VoxelCoverageSamplerAt(const VoxelCoverageMaterial& material, size_t uvOffset);

	class MergeSkeleton;

	// The triangles to trace, made by the first voxelization of them and used again for other widths.
	struct MergeVoxelCoverage
	{
		VoxelSourceTriangleBVH triangles;
		std::vector<int32_t> refinedGroups;
		std::vector<uint32_t> firstTriangles; // of each placement, or empty
	};
	// Voxelizes triangles (org::clod::VertexLayout: position, normal, then UV set 0) at voxelWidth. False when nothing is
	// covered or the grid would be too large. The same coverage goes with the same triangles, which it points into.
	bool VoxelizeMergeTriangles(
		const std::vector<std::byte>& vertices,
		size_t vertexStrideBytes,
		const std::vector<uint32_t>& indices,
		float voxelWidth,
		uint32_t raysPerCell,
		const std::vector<std::byte>* skinningVertices, // MergeSkinVertex by vertex, or null
		const VoxelCoverageMaterialSampler* coverageMaterialSampler, // or null
		MergeVoxelCoverage& coverage,
		MergeVoxelization& out,
		std::span<const int32_t> refinedGroups = {}, // by triangle; empty: all 0
		const MergeSkeleton* skeleton = nullptr, // of the skinning vertices; null: a cube for each bone
		float boneStray = 0.0f, // ClusterLODMergeSettings::voxelBoneStray
		uint32_t cellsPerCube = 1u); // ClusterLODMergeSettings::voxelCellsPerCube
	// An accepted voxelization as group `groupIndex`, a cell refining into the one of refinedGroups that it names: its packed records go into
	// state's voxel mapping, and the group (CLOD_GROUP_FLAG_IS_VOXEL; bounds, depth and firstSegment are the caller's)
	// with its segments and pages is returned.
	MergeGroupOutput AppendMergeVoxelGroup(ClusterLODBuildState& state, const MergeVoxelization& voxels, uint32_t groupIndex, std::span<const int32_t> refinedGroups,
		uint32_t nodeBoneLimit = CLOD_NODE_BONE_LIMIT_DEFAULT);

	// At most how many bytes of a page that group takes, as its pages are planned (ClusterLODPagePlanner.h); a page's size when it needs several.
	uint64_t MergeVoxelGroupBytes(const MergeVoxelization& voxels, uint32_t nodeBoneLimit);

	// The highest group index a triangle cluster's descriptor can name as its refined group.
	inline constexpr uint32_t kMaxTriangleRefinedGroup = 0xFFFEu;

	// Pages name the groups their clusters refine into, mesh-locally: a page copied into a mesh where its groups start at groupBase
	// must be renamed. Throws for an unreadable page and for a triangle cluster's group past kMaxTriangleRefinedGroup.
	void RebasePageGroups(std::vector<std::byte>& page, uint32_t groupBase);
	// Gives every cluster of a triangle page the material slot. A voxel page has none: its group's flags hold it.
	void SetPageMaterialSlot(std::vector<std::byte>& page, uint32_t slot);

	void FinalizeMeshWidePagePacking(
		ClusterLODBuildState& state,
		std::vector<std::vector<std::byte>>& outMeshPageBlobs,
		std::vector<uint32_t>& outGroupPageReferences,
		std::vector<uint32_t>& outGroupPageReferenceOffsets,
		uint32_t& outTrianglePageCount,
		uint32_t& outVoxelPageBase,
		uint32_t& outVoxelPageCount);
}
