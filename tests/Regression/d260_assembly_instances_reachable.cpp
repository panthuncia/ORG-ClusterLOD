// An assembly's instances have nothing coarser that stands in for them, so no distance may reject them: every node above one needs an error
// that no view finds small enough, as the nodes above a mesh's coarsest groups have. CPU only, in memory. Exit code: 0 pass, 1 bug,
// 2 broken control or setup.

#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>

#include <DirectXMath.h>

#include <algorithm>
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

struct RootCheck {
	uint32_t leaves = 0;     // leaves of groups without a parent
	uint32_t rejectable = 0; // of them, those under a node with an error of an ordinary size
	float smallest = 1.0e30f;
	bool ok = true;
};

// The leaves (segments, or instances) under the node whose group has no parent, with the smallest error on the way down.
void CheckRoots(const ClusterLODPrebuiltData& data, uint32_t nodeIndex, uint32_t kind, float error, uint32_t depth, RootCheck& check)
{
	if (nodeIndex >= data.nodes.size() || depth > 64u) {
		check.ok = false;
		return;
	}
	const ClusterLODNode& node = data.nodes[nodeIndex];
	if (node.range.isGroup == CLOD_NODE_INTERNAL) {
		error = (std::min)(error, node.traversalMetric.maxQuadricError);
		for (uint32_t c = 0; c <= node.range.countMinusOne; ++c) CheckRoots(data, node.range.indexOrOffset + c, kind, error, depth + 1u, check);
		return;
	}
	if (node.range.isGroup != kind) return;
	if (node.range.ownerGroupId >= data.groups.size()) {
		check.ok = false;
		return;
	}
	if (data.groups[node.range.ownerGroupId].parentGroupId >= 0) return;
	++check.leaves;
	check.rejectable += error < 1.0e15f ? 1u : 0u;
	check.smallest = (std::min)(check.smallest, error);
}

int Run()
{
	const SourceMesh sheet = MakeSheet(48u);
	const ClusterLODBuilderSettings settings = Settings();
	const ClusterLODPrebuildArtifacts part =
		BuildClusterLODArtifactsFromGeometry(sheet.vertices, sheet.stride, nullptr, 0u, sheet.indices, {}, kVertexNormals, settings);
	RootCheck alone;
	CheckRoots(part.prebuiltData, 0u, CLOD_NODE_SEGMENT_LEAF, 1.0e30f, 0u, alone);
	if (!alone.ok || alone.leaves == 0u || alone.rejectable != 0u) return Broken("a mesh's coarsest groups are reached at every distance");

	const std::vector<ClusterLODAssemblyPart> parts = { ClusterLODAssemblyPart{
		.artifacts = &part, .coverageVertices = &sheet.vertices, .coverageIndices = &sheet.indices, .coverageVertexSize = sheet.stride } };
	std::vector<ClusterLODAssemblyInstanceSpec> instances(3);
	for (size_t i = 0; i < instances.size(); ++i) instances[i].transform.row0.w = 2.0f * static_cast<float>(i);
	const ClusterLODPrebuildArtifacts assembly = BuildClusterLODAssemblyArtifactsPreservingTriangleOnly(parts, instances, settings, 8u);
	RootCheck placed;
	CheckRoots(assembly.prebuiltData, 0u, CLOD_NODE_INSTANCE_ROOT, 1.0e30f, 0u, placed);
	if (!placed.ok || placed.leaves != instances.size()) return Broken("the assembly's root leads to its three instances");
	std::printf("CONTROL ok\n");
	if (placed.rejectable != 0u) {
		std::printf("BUG d260: expected the instances to be reached at every distance, got %u of %u under a node with error %g\n",
			placed.rejectable, placed.leaves, placed.smallest);
		return kBug;
	}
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
