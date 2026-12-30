#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>

// CLod's mesh asset: everything CLod knows about one mesh, on the CPU. It is built from a mesh's ClusterLOD build or cache
// output (ClusterLODPrebuiltData) and holds the hierarchy (groups, segments, nodes), the skinning sidecar, assemblies,
// parts, disk locators and the streaming summary derived from them, plus the mesh's object bounds. It holds nothing of the
// host's: no material, skeleton, UV sets or GPU rows. A host's mesh object keeps one (BasicRenderer: Mesh::GetCLodAsset).
//
// The asset is filled once at import. After its upload, the geometry store releases the CPU copies it no longer needs
// (ReleaseHierarchyCpuData and its siblings); a disk-streamed asset can adopt fresh disk metadata (AdoptDiskStreamingMetadata).
namespace org::clod {

	class CLodMeshAsset {
	public:
		// prebuilt: the mesh's ClusterLOD data. Without it the asset is empty (HasPrebuiltData false).
		explicit CLodMeshAsset(std::optional<ClusterLODPrebuiltData>&& prebuilt);
		CLodMeshAsset(const CLodMeshAsset&) = delete;
		CLodMeshAsset& operator=(const CLodMeshAsset&) = delete;

		// Unique in the process and never given out again, unlike the asset's address: what outlives the asset keys on this.
		uint64_t Id() const { return m_id; }

		bool HasPrebuiltData() const { return m_prebuilt.has_value(); }
		// Applies the kept prebuilt data again when the hierarchy is empty (a mesh made before its data was applied).
		void EnsureApplied();
		// Drops the kept copy of the prebuilt data, unless the asset is disk backed (a disk-backed asset can be cloned from it).
		void ReleasePrebuiltCopyUnlessDiskBacked();

		uint32_t GroupCount() const { return static_cast<uint32_t>(m_runtimeSummary.groupChunkHints.size()); }
		bool IsCLodMesh() const { return GroupCount() > 0u; }

		// How to read the hierarchy (CLodPartView.h). The accessors below that return its vectors are for what uploads or stores them.
		CLodPartView Part() const;

		const std::vector<ClusterLODGroup>& Groups() const { return m_groups; }
		const std::vector<ClusterLODGroupSegment>& Segments() const { return m_segments; }
		const ClusterLODRuntimeSummary& RuntimeSummary() const { return m_runtimeSummary; }
		const std::vector<ClusterLODRuntimeSummary::GroupChunkHint>& GroupChunkHints() const { return m_runtimeSummary.groupChunkHints; }
		const std::vector<ClusterLODGroupDiskLocator>& GroupDiskLocators() const { return m_groupDiskLocators; }
		const std::vector<ClusterLODGroupDiskLocator>& PageDiskLocators() const { return m_pageDiskLocators; }
		// Null without a cache entry.
		const std::shared_ptr<const CLodPartPages>& PartPages() const { return m_partPages; }
		const std::vector<uint32_t>& GroupPageReferences() const { return m_groupPageReferences; }
		const std::vector<uint32_t>& GroupPageReferenceOffsets() const { return m_groupPageReferenceOffsets; }
		const ClusterLODCacheSource& CacheSource() const { return m_cacheSource; }
		// Whether the mesh's cache entry has its pages. An assembly can have none of clusters: all it draws is in the parts it names.
		bool HasDiskStreamingSource() const { return !m_cacheSource.containerFileName.empty() && (!m_pageDiskLocators.empty() || !m_externalParts.empty()); }

		const std::vector<ClusterLODNode>& Nodes() const { return m_nodes; }
		const std::vector<ClusterLODNodeSkinningInfo>& NodeSkinningInfos() const { return m_nodeSkinningInfos; }
		const std::vector<uint32_t>& NodeBoneIndices() const { return m_nodeBoneIndices; }
		uint32_t NodeBoneLimit() const { return m_nodeBoneLimit; }
		const std::vector<ClusterLODNodeRangeAlloc>& LodNodeRanges() const { return m_lodNodeRanges; }
		const std::vector<uint32_t>& LodLevelRoots() const { return m_lodLevelRoots; }
		uint32_t MaxDepth() const { return m_maxDepth; }
		uint32_t MaxTraversalDepth() const { return m_maxTraversalDepth; }
		uint32_t RootNodeIndex() const { return m_topNode; }  // for the hierarchy cut
		uint32_t CoarsestLodRootNodeIndex() const { return m_lodLevelRoots.back(); }  // for DAG traversal

		const std::vector<ClusterLODAssemblyTransform>& AssemblyTransforms() const { return m_assemblyTransforms; }
		const std::vector<uint32_t>& AssemblyTransformMaterialBases() const { return m_assemblyTransformMaterialBases; }
		const std::vector<ClusterLODAssemblyInstance>& AssemblyInstances() const { return m_assemblyInstances; }
		const std::vector<ClusterLODAssemblyBoneRemap>& AssemblyBoneRemaps() const { return m_assemblyBoneRemaps; }
		const std::vector<uint32_t>& AssemblyBoneRemapIndices() const { return m_assemblyBoneRemapIndices; }
		uint32_t MaterialSlotCount() const { return m_materialSlotCount; }
		// Per material slot of a mesh with several, the largest scale its assembly transforms place the slot's clusters with, at least
		// 1 (kept after the upload): how far an offset in a cluster's own space can reach in the mesh's. Empty with one slot.
		const std::vector<float>& MaterialSlotScales() const { return m_materialSlotScales; }
		// What a merged mesh's cache says its portals open and its palette slots take.
		const std::vector<ClusterLODExternalPart>& ExternalParts() const { return m_externalParts; }
		const std::vector<uint32_t>& PaletteParts() const { return m_paletteParts; }
		// The vertex layout its pages hold (ClusterLODPrebuiltData::vertexFlags, vertexByteSize).
		uint32_t VertexFlags() const { return m_vertexFlags; }
		uint32_t VertexByteSize() const { return m_vertexByteSize; }
		// The voxel pages the hierarchy holds: nonzero when it has a voxel representation (kept after the upload).
		uint32_t VoxelPageCount() const { return m_voxelPageCount; }

		// The object-space bounds: the cache's, or the root node's culling sphere when the cache has none.
		const BoundingSphere& ObjectBounds() const { return m_objectBounds; }

		// The asset as ClusterLODPrebuiltData again (the kept copy, overlaid with what the asset still holds).
		ClusterLODPrebuiltData GetPrebuiltData() const;
		ClusterLODCacheBuildPayload GetCacheBuildPayload() const;
		ClusterLODCacheBuildOwnedData GetCacheBuildOwnedData() const;

		// Takes data's disk locators, cache source and part records (a disk-backed rebuild of the same hierarchy).
		void AdoptDiskStreamingMetadata(const ClusterLODPrebuiltData& data);

		// Host memory in the asset's vectors, for diagnostics: what it uses, and how much of that is the kept copy of the prebuilt data.
		struct HostBytes {
			uint64_t total = 0;
			uint64_t prebuiltCopy = 0;
		};
		HostBytes CountHostBytes() const;

		// Called by the geometry store once the data is on the GPU.
		void ReleaseChunkUploadData();
		void ReleaseHierarchyCpuData();
		void ReleaseGroupChunkMetadataCpuData();

	private:
		void ApplyPrebuiltData(const ClusterLODPrebuiltData& data);
		void ClearCacheBuildChunkData(bool shrinkToFit);

		const uint64_t m_id;
		std::vector<ClusterLODGroup> m_groups;
		std::vector<ClusterLODGroupSegment> m_segments;
		std::vector<ClusterLODGroupChunk> m_groupChunks;
		ClusterLODRuntimeSummary m_runtimeSummary;
		struct CacheBuildChunkData {
			std::vector<std::vector<std::vector<std::byte>>> groupPageBlobs;
			std::vector<std::vector<std::byte>> meshPageBlobs;
		} m_cacheBuildChunkData;
		std::vector<ClusterLODGroupDiskLocator> m_groupDiskLocators;
		std::vector<ClusterLODGroupDiskLocator> m_pageDiskLocators;
		std::shared_ptr<const CLodPartPages> m_partPages;
		std::vector<uint32_t> m_groupPageReferences;
		std::vector<uint32_t> m_groupPageReferenceOffsets;
		uint32_t m_trianglePageCount = 0;
		uint32_t m_voxelPageBase = 0;
		uint32_t m_voxelPageCount = 0;
		ClusterLODCacheSource m_cacheSource;

		std::vector<ClusterLODNode> m_nodes;
		std::vector<ClusterLODNodeSkinningInfo> m_nodeSkinningInfos;
		std::vector<uint32_t> m_nodeBoneIndices;
		uint32_t m_vertexFlags = 0; // ClusterLODPrebuiltData::vertexFlags
		uint32_t m_vertexByteSize = 0;
		uint32_t m_skinningVertexByteSize = 0;
		uint32_t m_nodeBoneLimit = CLOD_NODE_BONE_LIMIT_DEFAULT;
		std::vector<ClusterLODNodeRangeAlloc> m_lodNodeRanges;  // per depth
		std::vector<uint32_t> m_lodLevelRoots;                  // node index per depth (== 1+depth)
		std::vector<ClusterLODAssemblyTransform> m_assemblyTransforms;
		std::vector<uint32_t> m_assemblyTransformMaterialBases;
		uint32_t m_materialSlotCount = 1;
		std::vector<float> m_materialSlotScales;
		std::vector<ClusterLODExternalPart> m_externalParts;
		std::vector<uint32_t> m_paletteParts;
		std::vector<ClusterLODAssemblyInstance> m_assemblyInstances;
		std::vector<float> m_portalEntryErrors;
		std::vector<ClusterLODAssemblyBoneRemap> m_assemblyBoneRemaps;
		std::vector<uint32_t> m_assemblyBoneRemapIndices;
		std::vector<ClusterLODPartRecord> m_partRecords;
		uint32_t m_rootPartIndex = 0;
		uint32_t m_topNode = 0;  // always 0
		uint32_t m_maxDepth = 0;
		uint32_t m_maxTraversalDepth = 0;
		BoundingSphere m_objectBounds{};
		std::optional<ClusterLODPrebuiltData> m_prebuilt;
	};

} // namespace org::clod
