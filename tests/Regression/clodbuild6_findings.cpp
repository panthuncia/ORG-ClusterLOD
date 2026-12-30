// Review round 6 of 2026-12-26, area clodbuild: one check per functional finding
// (build/handoff_2026-12-26_review/round6/clodbuild.md).
//
//   Regression_clodbuild6_findings <finding>
//
// Every check runs a control that works today first. Exit code: 0 pass, 1 the bug is there, 2 a control or the setup failed.
// CPU only, in memory: no cache files. Without a task runner installed, CLod's loops run on the calling thread.

#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include <DirectXMath.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <string_view>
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

// ---------------------------------------------------------------------------------------------------------------------------------
// overflow-nodes: a leaf over a cluster with more bones than the limit must say so (CLOD_NODE_SKINNING_FLAG_OVERFLOW, which culling
// takes as "no bounds"), as the cluster itself does with CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW. With flags 0 and no bones the shaders
// (CLodResolveAnimatedNodeCullSphereForPose) take the node for a static one and cull it by its bind-pose sphere.

struct LeafCheck {
	uint32_t leaves = 0;           // segment leaves
	uint32_t boned = 0;            // of them, flags 0 with a bone list
	uint32_t overflowed = 0;       // of them, over a cluster marked as overflowed
	uint32_t unmarked = 0;         // of those, with flags 0
	uint32_t unmarkedStatic = 0;   // of those, with no bone at all: static to the shaders
	bool ok = true;
};

LeafCheck CheckLeaves(const ClusterLODPrebuildArtifacts& mesh)
{
	LeafCheck check;
	const ClusterLODPrebuiltData& data = mesh.prebuiltData;
	if (data.nodeSkinningInfos.size() != data.nodes.size()) check.ok = false;
	for (size_t n = 0; check.ok && n < data.nodes.size(); ++n) {
		const ClusterLODNode& node = data.nodes[n];
		if (node.range.kind != CLOD_NODE_SEGMENT_LEAF) continue;
		CLodCache::TrianglePage page;
		if (node.range.indexOrOffset >= data.segments.size() || !SegmentPage(mesh, node.range.ownerGroupId, node.range.indexOrOffset, page)) {
			check.ok = false;
			break;
		}
		const ClusterLODGroupSegment& segment = data.segments[node.range.indexOrOffset];
		bool overflow = false;
		for (uint32_t m = 0; m < segment.meshletCount; ++m) {
			const uint32_t word = page.Meshlet(segment.firstMeshletInPage + m).descriptor.kindFlagsAndBoneCount;
			overflow = overflow || (CLodClusterCullFlags({ .kindFlagsAndBoneCount = word }) & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u;
		}
		const ClusterLODNodeSkinningInfo& info = data.nodeSkinningInfos[n];
		++check.leaves;
		check.boned += info.flags == 0u && info.boneCount != 0u ? 1u : 0u;
		if (!overflow) continue;
		++check.overflowed;
		check.unmarked += info.flags == 0u ? 1u : 0u;
		check.unmarkedStatic += info.flags == 0u && info.boneCount == 0u ? 1u : 0u;
	}
	return check;
}

int OverflowNodes()
{
	constexpr uint32_t kCells = 48u;
	const SourceMesh sheet = MakeSheet(kCells);
	// Every vertex follows one bone. Skinning vertex: position, normal, joints (2 x uint4), weights (2 x float4).
	const auto build = [&](const std::function<uint32_t(uint32_t, uint32_t)>& boneOf) {
		constexpr uint32_t kStride = 2u * sizeof(XMFLOAT3) + 2u * sizeof(XMUINT4) + 2u * sizeof(XMFLOAT4);
		std::vector<std::byte> skinning(static_cast<size_t>(kCells + 1u) * (kCells + 1u) * kStride);
		for (uint32_t row = 0; row <= kCells; ++row) {
			for (uint32_t column = 0; column <= kCells; ++column) {
				const size_t vertex = static_cast<size_t>(row) * (kCells + 1u) + column;
				std::byte* at = skinning.data() + vertex * kStride;
				const XMUINT4 joints[2] = { { boneOf(column, row), 0u, 0u, 0u }, { 0u, 0u, 0u, 0u } };
				const XMFLOAT4 weights[2] = { { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
				std::memcpy(at, sheet.vertices.data() + vertex * sheet.stride, 2u * sizeof(XMFLOAT3));
				std::memcpy(at + 2u * sizeof(XMFLOAT3), joints, sizeof(joints));
				std::memcpy(at + 2u * sizeof(XMFLOAT3) + sizeof(joints), weights, sizeof(weights));
			}
		}
		return BuildClusterLODArtifactsFromGeometry(sheet.vertices, sheet.stride, &skinning, kStride, sheet.indices, {}, kVertexNormals | kVertexSkinned, Settings());
	};

	const LeafCheck few = CheckLeaves(build([](uint32_t column, uint32_t) { return column / 8u; }));
	if (!few.ok || few.leaves == 0u) return Broken("the skinned sheet builds with a readable hierarchy");
	if (few.overflowed != 0u || few.boned != few.leaves) return Broken("with seven bones every leaf lists its bones");
	const LeafCheck many = CheckLeaves(build([](uint32_t column, uint32_t row) { return (row % 8u) * 8u + column % 8u; }));
	if (!many.ok || many.overflowed == 0u) return Broken("with 64 bones in every 8x8 patch some clusters overflow the limit");
	std::printf("CONTROL ok (%u leaves with bones; %u of %u leaves over an overflowed cluster)\n", few.leaves, many.overflowed, many.leaves);

	if (many.unmarked != 0u) {
		std::printf("BUG clodbuild-F1: expected all %u leaves over an overflowed cluster to carry the overflow flag, got %u without it, %u of them "
					"with no bones (culled by the bind pose)\n",
			many.overflowed, many.unmarked, many.unmarkedStatic);
		return kBug;
	}
	return kPass;
}

} // namespace

int main(int argc, char** argv)
{
	const std::string_view name = argc == 2 ? argv[1] : "";
	try {
		if (name == "overflow-nodes") return OverflowNodes();
	} catch (const std::exception& error) {
		std::printf("unexpected exception: %s\n", error.what());
		return kBroken;
	}
	std::printf("usage: Regression_clodbuild6_findings overflow-nodes\n");
	return kBroken;
}
