#pragma once

#include <cassert>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

// The one way C++ reads a finished part (docs/glossary.md), as shaders/include/clodPartAccess.hlsli is for shaders. What builds,
// stores or uploads the tables works on the tables themselves; everything that reads a part goes through this view, so that its
// data can move into the part's pages without touching the readers (BasicRenderer docs/clod-unified-parts-plan.md, stages 5 to 7).
namespace org::clod {

	// A read-only sequence that gives its elements by value: nothing may keep an element's address, or count on the elements
	// being next to each other in memory.
	template <class T>
	class CLodPartTable {
	public:
		class Iterator {
		public:
			using iterator_concept = std::random_access_iterator_tag;
			using iterator_category = std::input_iterator_tag; // by value, so not a forward iterator in the older sense
			using value_type = T;
			using difference_type = std::ptrdiff_t;
			using pointer = void;
			using reference = T;

			Iterator() = default;
			Iterator(std::span<const T> items, size_t index) : m_items(items), m_index(static_cast<difference_type>(index)) {}

			T operator*() const { return m_items[static_cast<size_t>(m_index)]; }
			T operator[](difference_type n) const { return *(*this + n); }
			Iterator& operator++() { ++m_index; return *this; }
			Iterator operator++(int) { Iterator old = *this; ++m_index; return old; }
			Iterator& operator--() { --m_index; return *this; }
			Iterator operator--(int) { Iterator old = *this; --m_index; return old; }
			Iterator& operator+=(difference_type n) { m_index += n; return *this; }
			Iterator& operator-=(difference_type n) { m_index -= n; return *this; }
			friend Iterator operator+(Iterator it, difference_type n) { return it += n; }
			friend Iterator operator+(difference_type n, Iterator it) { return it += n; }
			friend Iterator operator-(Iterator it, difference_type n) { return it -= n; }
			friend difference_type operator-(const Iterator& a, const Iterator& b) { return a.m_index - b.m_index; }
			friend bool operator==(const Iterator& a, const Iterator& b) { return a.m_index == b.m_index; }
			friend std::strong_ordering operator<=>(const Iterator& a, const Iterator& b) { return a.m_index <=> b.m_index; }

		private:
			std::span<const T> m_items;
			difference_type m_index = 0;
		};

		CLodPartTable() = default;
		explicit CLodPartTable(std::span<const T> items) : m_items(items) {}

		size_t size() const { return m_items.size(); }
		bool empty() const { return m_items.empty(); }
		T operator[](size_t index) const
		{
			assert(index < m_items.size());
			return m_items[index];
		}
		Iterator begin() const { return { m_items, 0u }; }
		Iterator end() const { return { m_items, m_items.size() }; }

	private:
		std::span<const T> m_items;
	};

	// Refers to the data it is made from, which must outlive it.
	class CLodPartView {
	public:
		CLodPartView(const ClusterLODPrebuiltData& data) :
			m_groups(data.groups), m_segments(data.segments), m_segmentBounds(data.segmentBounds), m_nodes(data.nodes),
			m_nodeSkinningInfos(data.nodeSkinningInfos), m_nodeBoneIndices(data.nodeBoneIndices), m_portals(data.assemblyInstances),
			m_portalEntryErrors(data.portalEntryErrors),
			m_transforms(data.assemblyTransforms), m_transformMaterialBases(data.assemblyTransformMaterialBases),
			m_boneRemaps(data.assemblyBoneRemaps), m_boneRemapIndices(data.assemblyBoneRemapIndices), m_levelTopNodes(data.lodLevelRoots),
			m_groupPageReferences(data.groupPageReferences), m_groupPageReferenceOffsets(data.groupPageReferenceOffsets),
			m_externalParts(data.externalParts), m_topNode(data.rootPartIndex < data.partRecords.size() ? data.partRecords[data.rootPartIndex].topNode : 0u)
		{
		}
		CLodPartView(const ClusterLODPrebuiltData&&) = delete;

		// ---- Nodes
		uint32_t TopNode() const { return m_topNode; }
		CLodPartTable<ClusterLODNode> Nodes() const { return CLodPartTable(m_nodes); }
		// The node traversal starts from when it is forced to one level.
		CLodPartTable<uint32_t> LevelTopNodes() const { return CLodPartTable(m_levelTopNodes); }
		// Per node, its place in NodeBoneIndices. Empty for a part without skinning.
		CLodPartTable<ClusterLODNodeSkinningInfo> NodeSkinningInfos() const { return CLodPartTable(m_nodeSkinningInfos); }
		CLodPartTable<uint32_t> NodeBoneIndices() const { return CLodPartTable(m_nodeBoneIndices); }

		// ---- Portals and part instances
		CLodPartTable<ClusterLODAssemblyInstance> Portals() const { return CLodPartTable(m_portals); }
		// Per portal, how far into its part it enters (ClusterLODPrebuiltData::portalEntryErrors).
		CLodPartTable<float> PortalEntryErrors() const { return CLodPartTable(m_portalEntryErrors); }
		// The portals and the groups they open from, in node order: (group, portal).
		std::vector<std::pair<uint32_t, uint32_t>> GroupPortals() const
		{
			std::vector<std::pair<uint32_t, uint32_t>> out;
			if (m_portals.empty()) return out;
			for (const ClusterLODNode& node : m_nodes) {
				if (node.range.kind == CLOD_NODE_PORTAL && node.range.ownerGroupId < m_groups.size() && node.range.indexOrOffset < m_portals.size()) out.emplace_back(node.range.ownerGroupId, node.range.indexOrOffset);
			}
			return out;
		}
		CLodPartTable<ClusterLODAssemblyTransform> Transforms() const { return CLodPartTable(m_transforms); }
		// Per transform, the first palette row of the part it places.
		CLodPartTable<uint32_t> TransformMaterialBases() const { return CLodPartTable(m_transformMaterialBases); }
		CLodPartTable<ClusterLODAssemblyBoneRemap> BoneRemaps() const { return CLodPartTable(m_boneRemaps); }
		CLodPartTable<uint32_t> BoneRemapIndices() const { return CLodPartTable(m_boneRemapIndices); }

		// What a merged part's portals to other parts open.
		std::span<const ClusterLODExternalPart> ExternalParts() const { return m_externalParts; }

		// ---- Groups and their runs (segments)
		CLodPartTable<ClusterLODGroup> Groups() const { return CLodPartTable(m_groups); }
		CLodPartTable<ClusterLODGroupSegment> Segments() const { return CLodPartTable(m_segments); }
		CLodPartTable<BoundingSphere> SegmentBounds() const { return CLodPartTable(m_segmentBounds); }

		// ---- Pages
		// Group g's pages are the references from offset g to offset g + 1, each a page of the part.
		CLodPartTable<uint32_t> GroupPageReferences() const { return CLodPartTable(m_groupPageReferences); }
		CLodPartTable<uint32_t> GroupPageReferenceOffsets() const { return CLodPartTable(m_groupPageReferenceOffsets); }

	private:
		friend class CLodMeshAsset;
		CLodPartView() = default;

		std::span<const ClusterLODGroup> m_groups;
		std::span<const ClusterLODGroupSegment> m_segments;
		std::span<const BoundingSphere> m_segmentBounds;
		std::span<const ClusterLODNode> m_nodes;
		std::span<const ClusterLODNodeSkinningInfo> m_nodeSkinningInfos;
		std::span<const uint32_t> m_nodeBoneIndices;
		std::span<const ClusterLODAssemblyInstance> m_portals;
		std::span<const float> m_portalEntryErrors;
		std::span<const ClusterLODAssemblyTransform> m_transforms;
		std::span<const uint32_t> m_transformMaterialBases;
		std::span<const ClusterLODAssemblyBoneRemap> m_boneRemaps;
		std::span<const uint32_t> m_boneRemapIndices;
		std::span<const uint32_t> m_levelTopNodes;
		std::span<const uint32_t> m_groupPageReferences;
		std::span<const uint32_t> m_groupPageReferenceOffsets;
		std::span<const ClusterLODExternalPart> m_externalParts;
		uint32_t m_topNode = 0;
	};

} // namespace org::clod
