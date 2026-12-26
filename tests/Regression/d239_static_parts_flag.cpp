// A node of a skinned mesh that lists bones and also holds clusters that follow none must say so: those clusters stay in the bind pose, so
// a sphere around the posed bones alone can miss them. CPU only, in memory. Exit code: 0 pass, 1 bug, 2 broken control or setup.

#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>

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

// CLOD_NODE_SKINNING_FLAG_STATIC_PARTS (clodStructs.hlsli).
constexpr uint32_t kStaticPartsFlag = 1u << 2;

struct NodeCheck {
	uint32_t boned = 0;    // nodes with a bone list
	uint32_t mixed = 0;    // of them, those over a leaf without bones
	uint32_t unmarked = 0; // of those, without the flag
	uint32_t wrong = 0;    // nodes with the flag that hold no such leaf
	bool ok = true;
};

// Whether a leaf under the node holds static clusters: it has neither bones nor a flag, or says so itself.
bool HoldsStaticLeaf(const ClusterLODPrebuiltData& data, uint32_t nodeIndex, NodeCheck& check, uint32_t depth)
{
	if (nodeIndex >= data.nodes.size() || depth > 64u) {
		check.ok = false;
		return false;
	}
	const ClusterLODNode& node = data.nodes[nodeIndex];
	const ClusterLODNodeSkinningInfo& info = data.nodeSkinningInfos[nodeIndex];
	if (node.range.isGroup != CLOD_NODE_INTERNAL) return (info.flags == 0u && info.boneCount == 0u) || info.flags == kStaticPartsFlag;
	bool holds = false;
	for (uint32_t c = 0; c <= node.range.countMinusOne; ++c) holds = HoldsStaticLeaf(data, node.range.indexOrOffset + c, check, depth + 1u) || holds;
	if (info.boneCount == 0u) return holds;
	++check.boned;
	const bool marked = (info.flags & kStaticPartsFlag) != 0u;
	check.mixed += holds ? 1u : 0u;
	check.unmarked += holds && !marked ? 1u : 0u;
	check.wrong += !holds && marked ? 1u : 0u;
	return holds;
}

int Run()
{
	constexpr uint32_t kCells = 192u; // enough for leaves without any bone
	const SourceMesh sheet = MakeSheet(kCells);
	// The columns from firstStatic on have no weight. Skinning vertex: position, normal, joints (2 x uint4), weights (2 x float4).
	const auto check = [&](uint32_t firstStatic) {
		constexpr uint32_t kStride = 2u * sizeof(XMFLOAT3) + 2u * sizeof(XMUINT4) + 2u * sizeof(XMFLOAT4);
		std::vector<std::byte> skinning(static_cast<size_t>(kCells + 1u) * (kCells + 1u) * kStride);
		for (uint32_t row = 0; row <= kCells; ++row) {
			for (uint32_t column = 0; column <= kCells; ++column) {
				const size_t vertex = static_cast<size_t>(row) * (kCells + 1u) + column;
				std::byte* at = skinning.data() + vertex * kStride;
				const bool follows = column < firstStatic;
				const XMUINT4 joints[2] = { { follows ? column / 64u : 0u, 0u, 0u, 0u }, { 0u, 0u, 0u, 0u } };
				const XMFLOAT4 weights[2] = { { follows ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
				std::memcpy(at, sheet.vertices.data() + vertex * sheet.stride, 2u * sizeof(XMFLOAT3));
				std::memcpy(at + 2u * sizeof(XMFLOAT3), joints, sizeof(joints));
				std::memcpy(at + 2u * sizeof(XMFLOAT3) + sizeof(joints), weights, sizeof(weights));
			}
		}
		const ClusterLODPrebuildArtifacts mesh = BuildClusterLODArtifactsFromGeometry(
			sheet.vertices, sheet.stride, &skinning, kStride, sheet.indices, {}, kVertexNormals | kVertexSkinned, Settings());
		NodeCheck result;
		result.ok = !mesh.prebuiltData.nodes.empty() && mesh.prebuiltData.nodeSkinningInfos.size() == mesh.prebuiltData.nodes.size();
		if (result.ok) HoldsStaticLeaf(mesh.prebuiltData, 0u, result, 0u);
		return result;
	};

	const NodeCheck whole = check(kCells + 1u);
	if (!whole.ok || whole.boned == 0u) return Broken("the skinned sheet has inner nodes with bones");
	if (whole.mixed != 0u || whole.wrong != 0u) return Broken("with every vertex weighted no node holds static parts");
	const NodeCheck half = check(kCells / 2u);
	if (!half.ok || half.mixed == 0u) return Broken("with half of the sheet unweighted a node holds both kinds");
	std::printf("CONTROL ok (%u nodes with bones; %u of %u over static clusters)\n", whole.boned, half.mixed, half.boned);
	if (half.unmarked != 0u || half.wrong != 0u) {
		std::printf("BUG d239: expected the %u nodes with bones and static clusters, and no other, to carry the static-parts flag; %u lack it, %u have it "
					"wrongly\n",
			half.mixed, half.unmarked, half.wrong);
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
