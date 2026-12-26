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
		if (node.range.isGroup != CLOD_NODE_SEGMENT_LEAF) continue;
		CLodCache::TrianglePage page;
		if (node.range.indexOrOffset >= data.segments.size() || !SegmentPage(mesh, node.range.ownerGroupId, node.range.indexOrOffset, page)) {
			check.ok = false;
			break;
		}
		const ClusterLODGroupSegment& segment = data.segments[node.range.indexOrOffset];
		bool overflow = false;
		for (uint32_t m = 0; m < segment.meshletCount; ++m) {
			const uint32_t word = page.Meshlet(segment.firstMeshletInPage + m).descriptor.kindFlagsAndBoneCount;
			overflow = overflow || (((word >> 8u) & 0xFFu) & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u;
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

// ---------------------------------------------------------------------------------------------------------------------------------
// assembly-refined-groups: a cluster's page descriptor names the group it refines into, as an index in the mesh. The segment table says
// the same (hierarchy traversal reads that one), and culling tests both, so they must agree. An assembly copies its parts' pages.

struct RefineCheck {
	uint32_t refined = 0;  // clusters whose segment refines into a group
	uint32_t wrong = 0;    // clusters whose descriptor names another group than their segment
	uint32_t dropped = 0;  // of them, those whose descriptor names a group with a larger error: hidden at cuts that must draw them
	bool ok = true;
};

RefineCheck CheckRefinedGroups(const ClusterLODPrebuildArtifacts& mesh, uint32_t groupBegin, uint32_t groupEnd)
{
	RefineCheck check;
	const ClusterLODPrebuiltData& data = mesh.prebuiltData;
	for (uint32_t g = groupBegin; check.ok && g < groupEnd && g < data.groups.size(); ++g) {
		const ClusterLODGroup& group = data.groups[g];
		if ((group.flags & (CLOD_GROUP_FLAG_IS_VOXEL | CLOD_GROUP_FLAG_IS_ASSEMBLY_PROXY)) != 0u) continue;
		for (uint32_t s = 0; check.ok && s < group.segmentCount; ++s) {
			const ClusterLODGroupSegment& segment = data.segments[group.firstSegment + s];
			if (segment.meshletCount == 0u) continue;
			CLodCache::TrianglePage page;
			if (!SegmentPage(mesh, g, group.firstSegment + s, page)) {
				check.ok = false;
				break;
			}
			for (uint32_t m = 0; m < segment.meshletCount; ++m) {
				const int32_t named = page.Meshlet(segment.firstMeshletInPage + m).refinedGroup;
				check.refined += segment.refinedGroup >= 0 ? 1u : 0u;
				if (named == segment.refinedGroup || (named < 0 && segment.refinedGroup < 0)) continue;
				++check.wrong;
				if (named >= 0 && segment.refinedGroup >= 0 && static_cast<size_t>(named) < data.groups.size() &&
					data.groups[static_cast<size_t>(named)].bounds.error > data.groups[static_cast<size_t>(segment.refinedGroup)].bounds.error) {
					++check.dropped;
				}
			}
		}
	}
	return check;
}

int AssemblyRefinedGroups()
{
	const SourceMesh small = MakeSheet(24u), large = MakeSheet(64u);
	const ClusterLODBuilderSettings settings = Settings();
	const auto build = [&](const SourceMesh& mesh) {
		return BuildClusterLODArtifactsFromGeometry(mesh.vertices, mesh.stride, nullptr, 0u, mesh.indices, {}, kVertexNormals, settings);
	};
	const ClusterLODPrebuildArtifacts smallPart = build(small), largePart = build(large);
	const uint32_t smallGroups = static_cast<uint32_t>(smallPart.prebuiltData.groups.size());
	const uint32_t largeGroups = static_cast<uint32_t>(largePart.prebuiltData.groups.size());
	const RefineCheck smallAlone = CheckRefinedGroups(smallPart, 0u, smallGroups), largeAlone = CheckRefinedGroups(largePart, 0u, largeGroups);
	if (!smallAlone.ok || !largeAlone.ok || smallAlone.wrong != 0u || largeAlone.wrong != 0u) return Broken("a mesh's pages and segments agree");
	if (largeAlone.refined == 0u) return Broken("the large sheet has more than one level");

	const auto part = [](const ClusterLODPrebuildArtifacts& artifacts, const SourceMesh& mesh) {
		return ClusterLODAssemblyPart{
			.artifacts = &artifacts, .coverageVertices = &mesh.vertices, .coverageIndices = &mesh.indices, .coverageVertexSize = mesh.stride };
	};
	const std::vector<ClusterLODAssemblyPart> parts = { part(smallPart, small), part(largePart, large) };
	std::vector<ClusterLODAssemblyInstanceSpec> instances(2);
	instances[0].partIndex = 0u;
	instances[1].partIndex = 1u;
	instances[1].transform.row0.w = 2.0f; // beside the first
	const ClusterLODPrebuildArtifacts assembly = BuildClusterLODAssemblyArtifactsPreservingTriangleOnly(parts, instances, settings, 8u);
	// The parts' groups lead the assembly's, in part order.
	const RefineCheck first = CheckRefinedGroups(assembly, 0u, smallGroups);
	const RefineCheck second = CheckRefinedGroups(assembly, smallGroups, smallGroups + largeGroups);
	if (!first.ok || !second.ok || second.refined != largeAlone.refined) return Broken("the assembly holds the second part's clusters");
	if (first.wrong != 0u) return Broken("the first part's pages and segments agree");
	std::printf("CONTROL ok (%u refining clusters in the second part)\n", second.refined);

	if (second.wrong != 0u) {
		std::printf("BUG clodbuild-F2: expected every cluster of the second part to name its segment's refined group, got %u of %u naming a group of "
					"index %u less; %u of them name one with a larger error, which hides them\n",
			second.wrong, second.refined, smallGroups, second.dropped);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// assembly-group-limit: a triangle cluster's descriptor holds a refined group up to index 65,534. A part whose groups would pass that
// must be refused with an error that says so. The part's segment table is edited to name a late group instead of building that many.

int AssemblyGroupLimit()
{
	const SourceMesh sheet = MakeSheet(64u);
	const ClusterLODPrebuildArtifacts valid =
		BuildClusterLODArtifactsFromGeometry(sheet.vertices, sheet.stride, nullptr, 0u, sheet.indices, {}, kVertexNormals, Settings());
	ClusterLODPrebuildArtifacts late = BuildClusterLODArtifactsFromGeometry(sheet.vertices, sheet.stride, nullptr, 0u, sheet.indices, {}, kVertexNormals, Settings());
	bool edited = false;
	for (ClusterLODGroupSegment& segment : late.prebuiltData.segments) {
		if (segment.refinedGroup < 0 || segment.meshletCount == 0u) continue;
		segment.refinedGroup = 65534; // fits alone, not after another part's groups
		edited = true;
		break;
	}
	if (!edited) return Broken("the sheet has more than one level");

	std::vector<ClusterLODAssemblyInstanceSpec> instances(2);
	instances[1].partIndex = 1u;
	const auto build = [&](const ClusterLODPrebuildArtifacts& second) {
		const auto part = [&](const ClusterLODPrebuildArtifacts& artifacts) {
			return ClusterLODAssemblyPart{
				.artifacts = &artifacts, .coverageVertices = &sheet.vertices, .coverageIndices = &sheet.indices, .coverageVertexSize = sheet.stride };
		};
		const std::vector<ClusterLODAssemblyPart> parts = { part(valid), part(second) };
		(void)BuildClusterLODAssemblyArtifactsPreservingTriangleOnly(parts, instances, Settings(), 8u);
	};
	build(valid);
	std::printf("CONTROL ok (two parts within the limit build)\n");
	try {
		build(late);
	} catch (const std::exception& error) {
		if (std::string_view(error.what()).find("too many groups") != std::string_view::npos) return kPass;
		std::printf("BUG clodbuild-F2: expected an error about too many groups, got: %s\n", error.what());
		return kBug;
	}
	std::printf("BUG clodbuild-F2: expected an error about too many groups, got an assembly\n");
	return kBug;
}

} // namespace

int main(int argc, char** argv)
{
	const std::string_view name = argc == 2 ? argv[1] : "";
	try {
		if (name == "overflow-nodes") return OverflowNodes();
		if (name == "assembly-refined-groups") return AssemblyRefinedGroups();
		if (name == "assembly-group-limit") return AssemblyGroupLimit();
	} catch (const std::exception& error) {
		std::printf("unexpected exception: %s\n", error.what());
		return kBroken;
	}
	std::printf("usage: Regression_clodbuild6_findings overflow-nodes|assembly-refined-groups|assembly-group-limit\n");
	return kBroken;
}
