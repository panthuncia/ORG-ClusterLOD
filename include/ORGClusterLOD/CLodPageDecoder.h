#pragma once

// CPU decoding of the streaming pages in a .clodbin container. The encoders are
// ClusterLODClustering.cpp (triangle pages) and ClusterLODVoxelPacking.cpp (voxel pages), and the
// layouts these read are the ones the shaders load in clodStructs.hlsli.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod::CLodCache {

enum class PageKind {
	Invalid,
	Triangle,
	Voxel,
	Hierarchy, // no clusters
};

PageKind GetPageKind(std::span<const std::byte> page);

// A word of a page's normal stream, decoded as the shaders do (OctDecodeNormal): the inverse of what the builder packs.
DirectX::XMFLOAT3 DecodeOctNormalWord(uint32_t word);
// The two axes a tangent's stored angle turns between, from the vertex's decoded normal: the shaders' CLodBuildTangentAngleBasis.
void TangentAngleBasis(DirectX::XMFLOAT3 normal, DirectX::XMFLOAT3& tangent, DirectX::XMFLOAT3& bitangent);

// One contiguous region of a page, named for memory accounting. Sizes include the alignment
// padding that follows the stream, so the streams of a page add up to the page's size.
struct PageStream {
	const char* name = "";
	uint64_t sizeBytes = 0;
};

struct TriangleMeshlet {
	CLodMeshletDescriptor descriptor{};
	uint32_t vertexCount = 0;
	uint32_t triangleCount = 0;
	int32_t refinedGroup = -1;  // -1: terminal, i.e. original geometry
};

// A view of the sections pages of every kind can have (schema "partSections"): the hierarchy, runs and links. The page's bytes must outlive it.
class PartSections {
public:
	// Refuses a page whose part header is not the one its counts give, or that ends before its sections do. What the records name is
	// ValidatePart's to check (CLodPartFile.h).
	static bool Parse(std::span<const std::byte> page, PartSections& out, std::string* outError = nullptr);

	const CLodPartPageHeader& Header() const { return m_header; }
	const CLodPartSectionsCounts& Counts() const { return m_counts; }
	const CLodPartSectionsPlan& Plan() const { return m_plan; }

	// By index within the page's count of them.
	CLodPageNode Node(uint32_t index) const { return Load<CLodPageNode>(m_plan.nodes, index); }
	CLodPageNodeSkinning NodeSkinning(uint32_t index) const { return Load<CLodPageNodeSkinning>(m_plan.nodeSkinning, index); }
	uint32_t NodeBone(uint32_t index) const { return Load<uint32_t>(m_plan.nodeBones, index); }
	CLodVoxelBoundary VoxelBoundary(uint32_t index) const { return Load<CLodVoxelBoundary>(m_plan.voxelBoundaries, index); }
	CLodPartInstanceRecord Instance(uint32_t index) const { return Load<CLodPartInstanceRecord>(m_plan.instances, index); }
	CLodPortalRecord Portal(uint32_t index) const { return Load<CLodPortalRecord>(m_plan.portals, index); }
	uint32_t BoneRemap(uint32_t index) const { return Load<uint32_t>(m_plan.boneRemaps, index); }
	CLodPartReference Reference(uint32_t index) const { return Load<CLodPartReference>(m_plan.references, index); }
	uint32_t DirectoryWord(uint32_t index) const { return Load<uint32_t>(m_plan.directory, index); }
	CLodPageRun Run(uint32_t index) const { return Load<CLodPageRun>(m_plan.runs, index); }
	CLodLink Link(uint32_t index) const { return Load<CLodLink>(m_plan.links, index); }
	CLodLinkTargets LinkTargets(uint32_t index) const { return Load<CLodLinkTargets>(m_plan.links, index); }

private:
	template <typename T>
	T Load(uint32_t section, uint32_t index) const
	{
		T value{};
		std::memcpy(&value, m_page.data() + section + size_t{ index } * sizeof(T), sizeof(T));
		return value;
	}

	std::span<const std::byte> m_page;
	CLodPartPageHeader m_header{};
	CLodPartSectionsCounts m_counts{};
	CLodPartSectionsPlan m_plan{};
};

// A view of a triangle page. The page's bytes must outlive it.
class TrianglePage {
public:
	// Refuses a page whose header is not the one its clusters' counts give (CLodPlanTrianglePage), or with a cluster reaching outside
	// a section, so the accessors below stay in the page.
	static bool Parse(std::span<const std::byte> page, TrianglePage& out, std::string* outError = nullptr);

	const CLodPageHeader& Header() const { return m_header; }
	uint32_t MeshletCount() const { return m_header.meshletCount; }
	TriangleMeshlet Meshlet(uint32_t meshletIndex) const;

	bool HasNormals() const { return (m_header.attributeMask & CLOD_PAGE_ATTRIBUTE_NORMAL) != 0u; }
	DirectX::XMFLOAT3 Position(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const;
	DirectX::XMFLOAT3 Normal(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const;
	bool HasTangentFrames() const { return (m_header.attributeMask & CLOD_PAGE_ATTRIBUTE_TANGENT_FRAME) != 0u; }
	// A vertex's tangent and, in w, the bitangent's sign (1, 0, 0, 0 when the page has none).
	DirectX::XMFLOAT4 Tangent(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const;
	std::array<uint8_t, 3> Triangle(const TriangleMeshlet& meshlet, uint32_t triangleIndex) const;
	uint32_t AttributeSetCount() const { return m_header.attributeSetCount; }
	bool HasColors() const { return (m_header.attributeMask & CLOD_PAGE_ATTRIBUTE_COLOR) != 0u; }
	// A meshlet vertex's value in `attributeSet` (a UV set usually; 0 when the page has fewer sets), as the resolve shaders decode it.
	DirectX::XMFLOAT2 Attribute(uint32_t meshletIndex, const TriangleMeshlet& meshlet, uint32_t attributeSet, uint32_t vertexIndex) const;
	// The component count of a meshlet's `attributeSet` (org::clod::AttributeSetData::components: 1 or 2; 0 when the page has fewer sets).
	uint32_t AttributeComponents(uint32_t meshletIndex, uint32_t attributeSet) const;
	DirectX::XMFLOAT3 Color(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const;
	bool HasSkinning() const { return (m_header.attributeMask & (CLOD_PAGE_ATTRIBUTE_JOINTS | CLOD_PAGE_ATTRIBUTE_WEIGHTS)) == (CLOD_PAGE_ATTRIBUTE_JOINTS | CLOD_PAGE_ATTRIBUTE_WEIGHTS); }
	// A vertex's eight joints, of the page's own skeleton, and their weights (HasSkinning).
	std::pair<std::array<uint32_t, 8>, std::array<float, 8>> Influences(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const;
	// Stage 6 step 2: whether some cluster of the page has a UV remap block, and a cluster's block (ClusterLODUvRemap.h; empty
	// when it has none). Parse validates every block against its cluster.
	bool HasUvRemap() const { return (m_header.attributeMask & CLOD_PAGE_ATTRIBUTE_UV_REMAP) != 0u; }
	std::span<const std::byte> UvRemapBlock(uint32_t meshletIndex) const;
	// Stage 6 step 3: whether some cluster of the page has a normal spread block, and a cluster's block (ClusterLODNormalSpread.h;
	// empty when it has none). Parse validates every block against its cluster.
	bool HasNormalSpread() const { return (m_header.attributeMask & CLOD_PAGE_ATTRIBUTE_NORMAL_SPREAD) != 0u; }
	std::span<const std::byte> NormalSpreadBlock(uint32_t meshletIndex) const;
	// A meshlet vertex's stored normal spread v (ClusterLODNormalSpread.h: the second moment of the source normals about the drawn
	// one), 0 without a block.
	float NormalSpread(uint32_t meshletIndex, uint32_t vertexIndex) const;

	// Whether the page has a host-word array, and a cluster's host word (ClusterLODBuilderSettings::clusterHostWord; `fallback` when
	// the page has no array or the index is out of range). Parse checks the array fits.
	bool HasHostWords() const { return (m_header.attributeMask & CLOD_PAGE_ATTRIBUTE_HOST_WORDS) != 0u; }
	uint32_t HostWord(uint32_t meshletIndex, uint32_t fallback = 0u) const;

	const PartSections& Part() const { return m_part; }

	std::vector<PageStream> Streams() const;

private:
	CLodMeshletAttributeDescriptor AttributeDescriptor(uint32_t meshletIndex, uint32_t attributeSet) const;

	std::span<const std::byte> m_page;
	PartSections m_part;
	CLodPageHeader m_header{};
	CLodTrianglePagePlan m_plan{};
};

// A view of a voxel page. The page's bytes must outlive it.
class VoxelPage {
public:
	static bool Parse(std::span<const std::byte> page, VoxelPage& out, std::string* outError = nullptr);

	const CLodVoxelPageHeader& Header() const { return m_header; }
	uint32_t ClusterCount() const { return m_header.clusterCount; }
	uint32_t CubeCount() const { return m_header.cubeCount; }
	uint32_t AttributeCount() const { return m_attributeCount; }

	CLodVoxelClusterRecord Cluster(uint32_t clusterIndex) const;  // firstCube is page-local
	CLodVoxelCubeRecord Cube(uint32_t cubeIndex) const;           // firstAttribute is page-local
	CLodVoxelAttributeSample Attribute(uint32_t attributeIndex) const;

	const PartSections& Part() const { return m_part; }

	std::vector<PageStream> Streams() const;

private:
	std::span<const std::byte> m_page;
	PartSections m_part;
	CLodVoxelPageHeader m_header{};
	uint32_t m_attributeCount = 0;
};

// The mesh page holding a segment. Segments name a slot in their group's page map, and the group's
// page references translate that slot to an index into pageDiskLocators. Returns false if the
// metadata is inconsistent.
bool ResolveSegmentMeshPage(
	const CLodPartView& part,
	uint32_t groupIndex,
	const ClusterLODGroupSegment& segment,
	uint32_t& outMeshPageIndex);

}
