// Review round 7, 2026-12-26, area clodbuild: a triangle cluster of which some vertices follow a bone and others none must say so.
//
// Its vertices without a weight keep the bind pose, and culling moves its sphere with its bones alone unless the cluster has
// CLOD_CLUSTER_CULL_FLAG_RIGID_COMPONENT (CLodComputeSkinnedMeshletBoundsForPose). The leaf over it must have the static-parts flag.
// CPU only, in memory. Exit code: 0 pass, 1 bug, 2 broken control or setup.

#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include <DirectXMath.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {
using namespace org::clod;
using DirectX::XMFLOAT3;
using DirectX::XMFLOAT4;
using DirectX::XMUINT4;

constexpr int kPass = 0;
constexpr int kBug = 1;
constexpr int kBroken = 2;

int Broken(const char* what)
{
	std::printf("CONTROL FAILED: %s\n", what);
	return kBroken;
}

struct SourceMesh {
	std::vector<std::byte> vertices;
	std::vector<uint32_t> indices;
	uint32_t stride = VertexLayout::VertexSize(kVertexNormals);
};

// A bumpy unit sheet of (cells x cells) quads with +z normals.
SourceMesh MakeSheet(uint32_t cells)
{
	SourceMesh mesh;
	for (uint32_t row = 0; row <= cells; ++row) {
		for (uint32_t column = 0; column <= cells; ++column) {
			const float u = static_cast<float>(column) / static_cast<float>(cells), v = static_cast<float>(row) / static_cast<float>(cells);
			const XMFLOAT3 p{ u, v, 0.08f * std::sin(u * 17.0f) * std::cos(v * 13.0f) + 0.02f * std::sin(u * 51.0f + v * 43.0f) };
			const XMFLOAT3 n{ 0.0f, 0.0f, 1.0f };
			const size_t offset = mesh.vertices.size();
			mesh.vertices.resize(offset + mesh.stride);
			std::memcpy(mesh.vertices.data() + offset + VertexLayout::PositionOffset, &p, sizeof(p));
			std::memcpy(mesh.vertices.data() + offset + VertexLayout::NormalOffset, &n, sizeof(n));
		}
	}
	const uint32_t rowStride = cells + 1u;
	for (uint32_t row = 0; row < cells; ++row) {
		for (uint32_t column = 0; column < cells; ++column) {
			const uint32_t a = row * rowStride + column, b = a + 1u, c = a + rowStride, d = c + 1u;
			mesh.indices.insert(mesh.indices.end(), { a, b, d, a, d, c });
		}
	}
	return mesh;
}

ClusterLODBuilderSettings Settings()
{
	ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
	settings.voxelFork = ClusterLODVoxelForkMode::Off; // triangles only
	settings.coveragePreservationMode = ClusterLODCoveragePreservationMode::PrioritizeEdges;
	return settings;
}

// The page a segment's clusters are in, parsed. False when the tables or the page are inconsistent.
bool SegmentPage(const ClusterLODPrebuildArtifacts& mesh, uint32_t groupIndex, uint32_t segmentIndex, CLodCache::TrianglePage& page)
{
	uint32_t meshPage = 0;
	const ClusterLODGroupSegment& segment = mesh.prebuiltData.segments[segmentIndex];
	return CLodCache::ResolveSegmentMeshPage(mesh.prebuiltData, groupIndex, segment, meshPage) && meshPage < mesh.cacheBuildData.meshPageBlobs.size() &&
		CLodCache::TrianglePage::Parse(mesh.cacheBuildData.meshPageBlobs[meshPage], page) &&
		segment.firstMeshletInPage + segment.meshletCount <= page.MeshletCount();
}

struct Counts {
	uint32_t boned = 0;       // clusters with a bone list
	uint32_t mixed = 0;       // of them, those with a vertex that has no weight
	uint32_t unmarked = 0;    // of those, without the flag
	uint32_t wrong = 0;       // clusters with the flag and no such vertex
	uint32_t unmarkedLeaves = 0; // leaves over a mixed cluster without the static-parts flag
	bool ok = true;
};

// The sheet, skinned to a few bones; the columns from firstStatic on have no weight.
// Skinning vertex: position, normal, joints (2 x uint4), weights (2 x float4).
Counts Count(uint32_t firstStatic)
{
	constexpr uint32_t kCells = 96u;
	constexpr uint32_t kStride = 2u * sizeof(XMFLOAT3) + 2u * sizeof(XMUINT4) + 2u * sizeof(XMFLOAT4);
	const SourceMesh sheet = MakeSheet(kCells);
	std::vector<std::byte> skinning(static_cast<size_t>(kCells + 1u) * (kCells + 1u) * kStride);
	for (uint32_t row = 0; row <= kCells; ++row) {
		for (uint32_t column = 0; column <= kCells; ++column) {
			const size_t vertex = static_cast<size_t>(row) * (kCells + 1u) + column;
			std::byte* at = skinning.data() + vertex * kStride;
			const bool follows = column < firstStatic;
			const XMUINT4 joints[2] = { { follows ? column / 32u : 0u, 0u, 0u, 0u }, { 0u, 0u, 0u, 0u } };
			const XMFLOAT4 weights[2] = { { follows ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
			std::memcpy(at, sheet.vertices.data() + vertex * sheet.stride, 2u * sizeof(XMFLOAT3));
			std::memcpy(at + 2u * sizeof(XMFLOAT3), joints, sizeof(joints));
			std::memcpy(at + 2u * sizeof(XMFLOAT3) + sizeof(joints), weights, sizeof(weights));
		}
	}
	const ClusterLODPrebuildArtifacts mesh = BuildClusterLODArtifactsFromGeometry(
		sheet.vertices, sheet.stride, &skinning, kStride, sheet.indices, {}, kVertexNormals | kVertexSkinned, Settings());
	const ClusterLODPrebuiltData& data = mesh.prebuiltData;
	Counts counts;
	counts.ok = !data.nodes.empty() && data.nodeSkinningInfos.size() == data.nodes.size();
	for (size_t n = 0; counts.ok && n < data.nodes.size(); ++n) {
		const ClusterLODNode& node = data.nodes[n];
		if (node.range.kind != CLOD_NODE_SEGMENT_LEAF) continue;
		CLodCache::TrianglePage page;
		uint32_t meshPage = 0;
		if (node.range.indexOrOffset >= data.segments.size() || !SegmentPage(mesh, node.range.ownerGroupId, node.range.indexOrOffset, page) ||
			!CLodCache::ResolveSegmentMeshPage(data, node.range.ownerGroupId, data.segments[node.range.indexOrOffset], meshPage)) {
			counts.ok = false;
			break;
		}
		const std::vector<std::byte>& bytes = mesh.cacheBuildData.meshPageBlobs[meshPage];
		const ClusterLODGroupSegment& segment = data.segments[node.range.indexOrOffset];
		bool mixedLeaf = false;
		for (uint32_t m = 0; m < segment.meshletCount; ++m) {
			const CLodCache::TriangleMeshlet meshlet = page.Meshlet(segment.firstMeshletInPage + m);
			const bool marked = (CLodClusterCullFlags({ .kindFlagsAndBoneCount = meshlet.descriptor.kindFlagsAndBoneCount }) & CLOD_CLUSTER_CULL_FLAG_RIGID_COMPONENT) != 0u;
			bool unweighted = false;
			for (uint32_t v = 0; v < meshlet.vertexCount; ++v) {
				float weights[8]{};
				const size_t at = page.Header().weightArrayOffset + (static_cast<size_t>(meshlet.descriptor.vertexAttributeOffset) + v) * sizeof(weights);
				if (at + sizeof(weights) > bytes.size()) {
					counts.ok = false;
					return counts;
				}
				std::memcpy(weights, bytes.data() + at, sizeof(weights));
				bool any = false;
				for (const float weight : weights) any = any || weight > 0.0f;
				unweighted = unweighted || !any;
			}
			const bool boned = CLodDescBoneCount(meshlet.descriptor) != 0u;
			const bool mixed = boned && unweighted;
			mixedLeaf = mixedLeaf || mixed;
			counts.boned += boned ? 1u : 0u;
			counts.mixed += mixed ? 1u : 0u;
			counts.unmarked += mixed && !marked ? 1u : 0u;
			counts.wrong += !mixed && marked ? 1u : 0u;
		}
		counts.unmarkedLeaves += mixedLeaf && data.nodeSkinningInfos[n].flags != CLOD_NODE_SKINNING_FLAG_STATIC_PARTS ? 1u : 0u;
	}
	return counts;
}

int Run()
{
	const Counts whole = Count(~0u);
	if (!whole.ok || whole.boned == 0u) return Broken("the skinned sheet has clusters with bones");
	if (whole.mixed != 0u || whole.wrong != 0u) return Broken("with every vertex weighted no cluster is mixed");
	const Counts part = Count(41u);
	if (!part.ok || part.mixed == 0u) return Broken("some cluster lies over the edge of the weighted part");
	std::printf("CONTROL ok (%u of %u clusters with bones have vertices without a weight)\n", part.mixed, part.boned);
	if (part.unmarked != 0u || part.wrong != 0u || part.unmarkedLeaves != 0u) {
		std::printf("BUG clodbuild-F3: expected the %u mixed clusters, and no other, to have the rigid-component flag and their leaves the static-parts "
					"flag; %u clusters lack it, %u have it wrongly, %u leaves lack theirs\n",
			part.mixed, part.unmarked, part.wrong, part.unmarkedLeaves);
		return kBug;
	}
	std::puts("PASS clodbuild-F3");
	return kPass;
}

} // namespace

int main()
{
	int result = kBroken;
	try {
		result = Run();
	} catch (const std::exception& error) {
		std::printf("CONTROL FAILED: unexpected exception: %s\n", error.what());
	}
	std::fflush(stdout);
	return result;
}
