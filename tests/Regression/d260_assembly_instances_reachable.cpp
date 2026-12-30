// What nothing coarser stands in for must be drawn at every distance: an assembly's coarsest merged groups, and the portals of the placements
// that do not merge. Every node above one needs an error that no view finds small enough, as the nodes above a mesh's coarsest groups have.
// Every placement must be drawn: by a portal, or by merged triangles that are its finest. CPU only, with a cache of its own. Exit code: 0 pass, 1 bug,
// 2 broken control or setup.

#include <ORGClusterLOD/CLodCacheStore.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODMergedMesh.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>

#include <DirectXMath.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>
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
	uint32_t flags = kVertexNormals;
	uint32_t stride = 0;
};

// A bumpy unit sheet of (cells x cells) quads, with +z normals if any.
SourceMesh MakeSheet(uint32_t cells, bool normals)
{
	SourceMesh mesh;
	mesh.flags = normals ? kVertexNormals : 0u;
	mesh.stride = VertexLayout::VertexSize(mesh.flags);
	for (uint32_t row = 0; row <= cells; ++row) {
		for (uint32_t column = 0; column <= cells; ++column) {
			const float u = static_cast<float>(column) / static_cast<float>(cells), v = static_cast<float>(row) / static_cast<float>(cells);
			const XMFLOAT3 p{ u, v, 0.08f * std::sin(u * 17.0f) * std::cos(v * 13.0f) + 0.02f * std::sin(u * 51.0f + v * 43.0f) };
			const XMFLOAT3 n{ 0.0f, 0.0f, 1.0f };
			const size_t offset = mesh.vertices.size();
			mesh.vertices.resize(offset + mesh.stride);
			std::memcpy(mesh.vertices.data() + offset + VertexLayout::PositionOffset, &p, sizeof(p));
			if (normals) std::memcpy(mesh.vertices.data() + offset + VertexLayout::NormalOffset, &n, sizeof(n));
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
	if (node.range.kind == CLOD_NODE_INTERNAL) {
		error = (std::min)(error, node.traversalMetric.maxQuadricError);
		for (uint32_t c = 0; c <= node.range.countMinusOne; ++c) CheckRoots(data, node.range.indexOrOffset + c, kind, error, depth + 1u, check);
		return;
	}
	if (node.range.kind != kind) return;
	if (node.range.ownerGroupId >= data.groups.size()) {
		check.ok = false;
		return;
	}
	if (data.groups[node.range.ownerGroupId].parentGroupId >= 0) return;
	++check.leaves;
	check.rejectable += error < 1.0e15f ? 1u : 0u;
	check.smallest = (std::min)(check.smallest, error);
}

// Three sheets in a row. Those without normals do not merge.
int Run(bool merges)
{
	const SourceMesh sheet = MakeSheet(48u, merges);
	const ClusterLODBuilderSettings settings = Settings();
	const ClusterLODPrebuildArtifacts part =
		BuildClusterLODArtifactsFromGeometry(sheet.vertices, sheet.stride, nullptr, 0u, sheet.indices, {}, sheet.flags, settings);
	RootCheck alone;
	CheckRoots(part.prebuiltData, 0u, CLOD_NODE_SEGMENT_LEAF, 1.0e30f, 0u, alone);
	if (!alone.ok || alone.leaves == 0u || alone.rejectable != 0u) return Broken("a mesh's coarsest groups are reached at every distance");

	const CLodCacheLoader::MeshCacheIdentity identity{ "d260", merges ? "/merges" : "/open", "", false };
	ClusterLODPrebuiltData saved;
	if (!CLodCacheLoader::SavePrebuiltLocked(identity, part.prebuiltData, part.cacheBuildData.AsPayload(), &saved)) return Broken("the part is saved");
	const ClusterLODCacheSource& source = saved.cacheSource;
	const std::array parts{ ClusterLODExternalPart{
		.sourceIdentifier = source.sourceIdentifier, .primPath = source.primPath, .subsetName = source.subsetName, .buildConfigHash = source.buildConfigHash } };
	std::vector<ClusterLODAssemblyInstanceSpec> instances(3);
	for (size_t i = 0; i < instances.size(); ++i) instances[i].transform.row0.w = 2.0f * static_cast<float>(i);
	ClusterLODMergeStats stats;
	const ClusterLODPrebuildArtifacts assembly = BuildClusterLODAssembly(parts, instances, ClusterLODAssemblySettings(), &stats);
	RootCheck merged, placed;
	CheckRoots(assembly.prebuiltData, 0u, CLOD_NODE_SEGMENT_LEAF, 1.0e30f, 0u, merged);
	CheckRoots(assembly.prebuiltData, 0u, CLOD_NODE_PORTAL, 1.0e30f, 0u, placed);
	if (!placed.ok || !merged.ok) return Broken("the assembly's nodes are in range");
	if (merges ? merged.leaves == 0u : placed.leaves != instances.size() || merged.leaves != 0u) return Broken("the root leads to merged clusters, or to the three instances");
	const uint32_t drawn = static_cast<uint32_t>(assembly.prebuiltData.assemblyInstances.size()) + stats.foldedItems;
	std::printf("CONTROL ok (%s: %u merged leaves, %u open instances)\n", merges ? "merging" : "open", merged.leaves, placed.leaves);
	if (drawn != instances.size()) {
		std::printf("BUG d260: expected a portal or merged triangles for each of the %zu instances, got %u\n", instances.size(), drawn);
		return kBug;
	}
	if (placed.rejectable != 0u || merged.rejectable != 0u) {
		std::printf("BUG d260: expected the coarsest to be reached at every distance, got %u of %u instances and %u of %u merged leaves under a node with error %g\n",
			placed.rejectable, placed.leaves, merged.rejectable, merged.leaves, (std::min)(placed.smallest, merged.smallest));
		return kBug;
	}
	return kPass;
}

} // namespace

int main()
{
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const std::filesystem::path root = std::filesystem::temp_directory_path() / ("d260_regression_" + std::to_string(stamp));
	std::error_code ec;
	std::filesystem::create_directories(root, ec);
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	if (!SetCacheRootPath(root)) return Broken("a cache root of its own");
	int result = kBroken;
	try {
		result = Run(true);
		if (result == kPass) result = Run(false);
	} catch (const std::exception& error) {
		std::printf("CONTROL FAILED: unexpected exception: %s\n", error.what());
	}
	std::filesystem::remove_all(root, ec);
	std::fflush(stdout);
	return result;
}
