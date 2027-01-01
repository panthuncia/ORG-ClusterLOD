// Review 2026-12-26, round 6, area clodvox: one check per CPU finding (build/handoff_2026-12-26_review/round6/clodvox.md).
//
//   clodvox6_findings <F1|F4|F5|CutOut|PageRoom|Thinning|ClosedWalls|CellLimit|PlacesOnce|CoarseLevels|OldVoxels>
//
// Every check runs a control that works today first. Exit code: 0 pass, 1 the bug is there, 2 a control or the setup failed.
// CPU only, nothing is saved. Without a task runner installed, CLod's loops run on the calling thread.

#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>

#include "Build/ClusterLODBuildState.h"
#include "Build/ClusterLODVoxelPacking.h"

#include <DirectXMath.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <span>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace org::clod;
using DirectX::XMFLOAT2;
using DirectX::XMFLOAT3;

constexpr int kPass = 0;
constexpr int kBug = 1;
constexpr int kBroken = 2;

int Broken(const char* what)
{
	std::printf("CONTROL FAILED: %s\n", what);
	return kBroken;
}

// Interleaved position, normal and texture coordinate.
constexpr uint32_t kFlags = kVertexNormals | kVertexTexcoords;

void AppendVertex(std::vector<std::byte>& vertices, XMFLOAT3 position, XMFLOAT3 normal, XMFLOAT2 uv)
{
	const size_t offset = vertices.size();
	vertices.resize(offset + VertexLayout::VertexSize(kFlags));
	std::byte* vertex = vertices.data() + offset;
	std::memcpy(vertex + VertexLayout::PositionOffset, &position, sizeof(position));
	std::memcpy(vertex + VertexLayout::NormalOffset, &normal, sizeof(normal));
	std::memcpy(vertex + VertexLayout::TexcoordOffset(kFlags), &uv, sizeof(uv));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// F1: a coarser voxel level covers about the area of the level it replaces. The builder keeps about the sum of the cells' traced
// coverage in cells, so occupied cells * width^2 estimates the geometry's projected area, which no level changes.

struct Scatter {
	std::vector<std::byte> vertices;
	std::vector<uint32_t> indices;
};

// Separate square leaves at random places in the unit cube, turned at random.
Scatter MakeLeaves(uint32_t count, float size)
{
	Scatter mesh;
	std::mt19937 random(20261226u);
	const auto unit = [&] { return static_cast<float>(random() >> 8u) / 16777216.0f; };
	for (uint32_t leaf = 0; leaf < count; ++leaf) {
		const XMFLOAT3 c{ unit(), unit(), unit() };
		const float z = 2.0f * unit() - 1.0f, phi = 6.2831853f * unit(), r = std::sqrt(std::max(0.0f, 1.0f - z * z));
		const sggx::Float3 n(r * std::cos(phi), r * std::sin(phi), z);
		sggx::Float3 t, b;
		sggx::BuildFallbackBasis(n, t, b);
		const uint32_t first = leaf * 4u;
		for (uint32_t corner = 0; corner < 4u; ++corner) {
			const float u = (corner & 1u) != 0u ? 1.0f : 0.0f, v = (corner & 2u) != 0u ? 1.0f : 0.0f;
			const sggx::Float3 p = t * ((u - 0.5f) * size) + b * ((v - 0.5f) * size);
			AppendVertex(mesh.vertices, { c.x + p.x, c.y + p.y, c.z + p.z }, { n.x, n.y, n.z }, { u, v });
		}
		mesh.indices.insert(mesh.indices.end(), { first, first + 1u, first + 3u, first, first + 3u, first + 2u });
	}
	return mesh;
}

// Occupied cells times the area of a cell's face; 0 for a group without voxels.
double OccupiedArea(const ClusterLODPrebuildArtifacts& artifacts, uint32_t group)
{
	const VoxelGroupMapping& mapping = artifacts.cacheBuildData.voxelGroupMapping;
	if (group >= mapping.groupToPackedMetadataIndex.size() || mapping.groupToPackedMetadataIndex[group] < 0) return 0.0;
	const VoxelGroupPackedMetadata& metadata = mapping.packedGroupMetadata[static_cast<size_t>(mapping.groupToPackedMetadataIndex[group])];
	uint64_t cells = 0;
	for (uint32_t cube = 0; cube < metadata.cubeCount; ++cube) {
		cells += static_cast<uint64_t>(std::popcount(mapping.packedCubeRecords[static_cast<size_t>(metadata.firstCube) + cube].occupancyMask));
	}
	const double width = metadata.aabbMinAndVoxelWidth.w;
	return static_cast<double>(cells) * width * width;
}

int TailCoverage()
{
	struct Shape {
		uint32_t leaves;
		float size;
	};
	constexpr double kTolerance = 1.3; // each level's estimate is from a few rays a cell; growing by a cell's face would be 2.25
	for (const Shape shape : { Shape{ 4000u, 0.02f }, Shape{ 12000u, 0.015f }, Shape{ 24000u, 0.015f } }) {
		const Scatter mesh = MakeLeaves(shape.leaves, shape.size);
		ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
		settings.coveragePreservationMode = ClusterLODCoveragePreservationMode::Voxel;
		settings.voxelFork = ClusterLODVoxelForkMode::Off;
		settings.doubleSidedVoxelSourceNormals = true;
		settings.voxelRaysPerCell = 16u;
		const auto build = [&](uint32_t tailLevels) {
			settings.voxelTailMaxLevels = tailLevels;
			return BuildClusterLODArtifactsFromGeometry(
				mesh.vertices, VertexLayout::VertexSize(kFlags), nullptr, 0u, mesh.indices, {}, kFlags, settings);
		};
		// The groups past those of a build without tail levels are the tail levels.
		const size_t ordinaryGroups = build(0u).prebuiltData.groups.size();
		const ClusterLODPrebuildArtifacts built = build(4u);
		const auto& groups = built.prebuiltData.groups;

		// Per tail level, over the chains that have it: the area of the level and of the one below.
		double area[5] = {}, areaBelow[5] = {};
		std::vector<uint32_t> level(groups.size(), 0u);
		for (size_t group = ordinaryGroups; group < groups.size(); ++group) {
			if ((groups[group].flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u || groups[group].segmentCount == 0u) continue;
			const int32_t child = built.prebuiltData.segments[groups[group].firstSegment].refinedGroup;
			if (child < 0 || static_cast<size_t>(child) >= group) continue;
			level[group] = level[static_cast<size_t>(child)] + 1u;
			if (level[group] > 4u) continue;
			area[level[group]] += OccupiedArea(built, static_cast<uint32_t>(group));
			areaBelow[level[group]] += OccupiedArea(built, static_cast<uint32_t>(child));
		}
		std::printf("%u leaves: %zu groups, %zu of them tail levels\n", shape.leaves, groups.size(), groups.size() - std::min(groups.size(), ordinaryGroups));
		if (!(areaBelow[1] > 0.0) || !(areaBelow[2] > 0.0)) continue; // too few cells for two tail levels: a larger mesh
		const double first = area[1] / areaBelow[1];
		if (first > kTolerance) {
			std::printf("the first tail level covers %.2f times the level below\n", first);
			return Broken("the first tail level, which is traced, keeps the area");
		}
		std::printf("CONTROL ok (first tail level: %.2f times the area below)\n", first);
		for (uint32_t tail = 2u; tail <= 4u; ++tail) {
			if (!(areaBelow[tail] > 0.0)) continue;
			const double ratio = area[tail] / areaBelow[tail];
			std::printf("tail level %u: %.2f times the area below\n", tail, ratio);
			if (ratio > kTolerance || ratio < 1.0 / kTolerance) {
				std::printf("BUG clodvox-F1: expected tail level %u to cover about the area of the level below (within %.1f times), got %.2f times\n", tail,
					kTolerance, ratio);
				return kBug;
			}
		}
		return kPass;
	}
	return Broken("no mesh gave two tail levels");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// F4: the axial form stored per cell has one axis value and one value for both perpendiculars. A matrix that already has that shape
// is stored exactly. The reference is the matrix itself.
int OblateAxial()
{
	using namespace sggx;
	const auto stored = [](const SymmetricMatrix3& matrix) { return DecodeAxialSGGX(EncodeAxialSGGX(CompressSGGXToAxial(matrix))); };
	const auto error = [](const SymmetricMatrix3& a, const SymmetricMatrix3& b) {
		return std::max({ std::abs(a.xx - b.xx), std::abs(a.yy - b.yy), std::abs(a.zz - b.zz), std::abs(a.xy - b.xy), std::abs(a.xz - b.xz), std::abs(a.yz - b.yz) });
	};
	constexpr float kTolerance = 0.01f;
	const SymmetricMatrix3 flat = BuildSGGXFromNormals({ Float3(0.0f, 0.0f, 1.0f), Float3(0.0f, 0.0f, 1.0f) });
	const SymmetricMatrix3 prolate = SGGXFromAxial({ .axis = Float3(0.6f, 0.0f, 0.8f), .sigmaPerp = 0.2f, .sigmaParallel = 0.45f });
	if (error(stored(flat), flat) > kTolerance) return Broken("one normal is stored as it is");
	if (error(stored(prolate), prolate) > kTolerance) return Broken("a distribution longer along its axis is stored as it is");
	std::printf("CONTROL ok\n");

	// The normals around an upright stem, or of upright blades turned every way: all horizontal.
	std::vector<Float3> around;
	for (int i = 0; i < 64; ++i) {
		const float angle = 6.2831853f * (static_cast<float>(i) + 0.5f) / 64.0f;
		around.emplace_back(std::cos(angle), std::sin(angle), 0.0f);
	}
	const SymmetricMatrix3 stem = BuildSGGXFromNormals(around);
	const SymmetricMatrix3 got = stored(stem);
	if (error(got, stem) > kTolerance) {
		std::printf("BUG clodvox-F4: expected the diagonal (%.3f, %.3f, %.3f) of normals around z, got (%.3f, %.3f, %.3f)\n", stem.xx, stem.yy, stem.zz, got.xx,
			got.yy, got.zz);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// F5: the material sampler is given the surface's own normal, whether or not the surface is double sided. The sampler here turns a
// tangent-space normal into the surface's frame as SARP's grass sampler does (GrassVoxelTextureSampling.h, TransformSampledNormal:
// b = cross(n, t)). The surface is z = const with u along x, so the tangent normal (0.5, 0, 0.866) is that vector in space.
int SamplerNormal()
{
	std::vector<std::byte> vertices;
	for (uint32_t corner = 0; corner < 4u; ++corner) {
		const float u = (corner & 1u) != 0u ? 1.0f : 0.0f, v = (corner & 2u) != 0u ? 1.0f : 0.0f;
		AppendVertex(vertices, { u, v, 0.55f }, { 0.0f, 0.0f, 1.0f }, { u, v });
	}
	const std::vector<uint32_t> indices{ 0u, 1u, 3u, 0u, 3u, 2u };
	constexpr float kTiltX = 0.5f, kTiltZ = 0.8660254f;

	// The x of the cells' mean axis, the axis taken with z up. False when there is no cell.
	const auto axisX = [&](bool doubleSided, float& outX) {
		VoxelSourceTriangleBVH source;
		source.Build(&vertices, VertexLayout::VertexSize(kFlags), &indices, nullptr, 0u, nullptr, doubleSided);
		const VoxelCoverageMaterialSampler sampler = [](const VoxelCoverageHit& hit) {
			const sggx::Float3 n(hit.normal.x, hit.normal.y, hit.normal.z), t(1.0f, 0.0f, 0.0f);
			const sggx::Float3 bent = (t * kTiltX + n * kTiltZ).normalized();
			VoxelCoverageMaterialSample sample{};
			sample.overrideNormal = true;
			sample.normal = { bent.x, bent.y, bent.z };
			return sample;
		};
		VoxelizeTrianglesInput input{};
		input.vertices = &vertices;
		input.vertexStrideBytes = VertexLayout::VertexSize(kFlags);
		input.triangleIndices = &indices;
		input.doubleSidedTriangles = doubleSided;
		input.coverageSourceTriangles = &source;
		input.coverageMaterialSampler = &sampler;
		input.aabbMin = { 0.0f, 0.0f, 0.0f };
		input.aabbMax = { 1.0f, 1.0f, 1.0f };
		input.voxelWidth = 0.25f;
		input.resolution = 4u;
		input.raysPerCell = 32u;
		const VoxelizeTrianglesResult result = VoxelizeTrianglesDetailed(input);
		float sum = 0.0f;
		for (const VoxelCell& cell : result.renderPayload.activeCells) {
			sum += sggx::DecodeOctahedralAxis(cell.sggxAxisAndSigmas.x, cell.sggxAxisAndSigmas.y).x;
		}
		outX = result.renderPayload.activeCells.empty() ? 0.0f : sum / static_cast<float>(result.renderPayload.activeCells.size());
		return !result.renderPayload.activeCells.empty();
	};

	float x = 0.0f;
	if (!axisX(false, x) || std::abs(x - kTiltX) > 0.02f) return Broken("a single-sided surface's cells hold the sampled normal");
	std::printf("CONTROL ok\n");
	if (!axisX(true, x)) return Broken("the double-sided surface has cells");
	if (std::abs(x - kTiltX) > 0.02f) {
		std::printf("BUG clodvox-F5: expected the double-sided cells' axis at x = %.3f (z up), got %.3f\n", kTiltX, x);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// CutOut: half of each leaf is let through by the material sampler, as a cut-out texture's transparent texels are. The voxels cover
// half as much, and the leaves fork into voxels where the same leaves without holes do: a hole is not lost surface.
int CutOutLeaves()
{
	const VoxelCoverageMaterialSampler halfOfEach = [](const VoxelCoverageHit& hit) {
		VoxelCoverageMaterialSample sample{};
		sample.accepted = hit.uv.x < 0.5f;
		return sample;
	};
	struct Case {
		const char* what;
		uint32_t leaves;
		float size;
		float lossLimit;
	};
	// Leaves under a cell's size are no surface to lose. Those near it are: whole ones lose 0.057 here, and 0.078 with their holes
	// counted. Their voxels overlap too much for the area to halve.
	for (const Case& test : { Case{ "small leaves", 6000u, 0.03f, 0.008f }, Case{ "large leaves", 1000u, 0.15f, 0.065f } }) {
		const Scatter mesh = MakeLeaves(test.leaves, test.size);
		ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
		settings.coveragePreservationMode = ClusterLODCoveragePreservationMode::None;
		settings.voxelFork = ClusterLODVoxelForkMode::Forced;
		settings.voxelSurfaceLossLimit = test.lossLimit;
		settings.voxelTailMaxLevels = 0u; // a tail ends at a number of cubes, and cut-out leaves take fewer
		settings.doubleSidedVoxelSourceNormals = true;
		const auto voxelArea = [&](const VoxelCoverageMaterialSampler* sampler, uint32_t& voxelGroups) {
			const ClusterLODPrebuildArtifacts built = BuildClusterLODArtifactsFromGeometry(
				mesh.vertices, VertexLayout::VertexSize(kFlags), nullptr, 0u, mesh.indices, {}, kFlags, settings, sampler);
			double area = 0.0;
			voxelGroups = 0u;
			for (uint32_t group = 0; group < built.prebuiltData.groups.size(); ++group) {
				if ((built.prebuiltData.groups[group].flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u) continue;
				++voxelGroups;
				area += OccupiedArea(built, group);
			}
			return area;
		};
		uint32_t wholeGroups = 0u, cutGroups = 0u;
		const double whole = voxelArea(nullptr, wholeGroups), cut = voxelArea(&halfOfEach, cutGroups);
		std::printf("%s: %u voxel groups whole, %u cut out; area %.3f and %.3f\n", test.what, wholeGroups, cutGroups, whole, cut);
		if (wholeGroups == 0u || !(whole > 0.0)) return Broken("the leaves without holes fork into voxels");
		if (cutGroups != wholeGroups) {
			std::printf("BUG: the cut-out leaves have %u voxel groups, whole ones %u\n", cutGroups, wholeGroups);
			return kBug;
		}
		if (test.size < 0.1f && (cut < 0.35 * whole || cut > 0.65 * whole)) {
			std::printf("BUG: half of each leaf covers %.2f times what whole leaves do\n", cut / whole);
			return kBug;
		}
	}
	return kPass;
}

// The pages that a voxel group is cut into have room for what the page planner adds for one leaf (DescribePageUnit). Cubes of a cell or two
// fill them to the last bytes.
int PageRoom()
{
	uint32_t pages = 0u, nearlyFull = 0u;
	std::mt19937 random(5u);
	for (uint32_t trial = 0u; trial < 24u; ++trial) {
		PackedVoxelGroupBuildResult packed;
		packed.metadata.aabbMinAndVoxelWidth = { 0.0f, 0.0f, 0.0f, 1.0f };
		uint32_t attributes = 0u;
		for (uint32_t c = 0u; c < 12000u; ++c) {
			CLodVoxelCubeRecord cube{};
			cube.cubeCoord = (c % 100u) | (c / 100u % 100u) << 10u | (c / 10000u) << 20u;
			cube.occupancyMask = random() % 4u == 0u ? 3u : 1u;
			cube.dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
			cube.refinedGroup = 0;
			cube.firstAttribute = attributes;
			attributes += CountVoxelAttributeSamples(cube.occupancyMask);
			packed.cubeRecords.push_back(cube);
		}
		packed.attributeSamples.resize(attributes);
		BuildVoxelClustersFromCubes(packed, 100u + trial);
		std::vector<ClusterLODGroupSegment> segments;
		std::vector<BoundingSphere> bounds;
		SplitVoxelClustersIntoPageSegments(packed, segments, bounds, 64u);
		size_t cluster = 0u;
		for (const ClusterLODGroupSegment& segment : segments) {
			CLodVoxelPageCounts counts{ .clusters = segment.meshletCount };
			for (uint32_t i = 0u; i < segment.meshletCount; ++i, ++cluster) {
				const CLodVoxelClusterRecord& record = packed.clusterRecords[cluster];
				counts.cubes += record.cubeCount;
				for (uint32_t c = record.firstCube; c < record.firstCube + record.cubeCount; ++c) counts.attributes += CountVoxelAttributeSamples(packed.cubeRecords[c].occupancyMask);
			}
			const uint64_t bytes = CLodPlanVoxelPage(counts).totalBytes + sizeof(CLodPageRun) + clod_detail::kMaxLinkRecords * sizeof(CLodLink) + CLOD_PAGE_SECTION_UNIT;
			++pages;
			nearlyFull += bytes + 64u > CLOD_PAGE_SIZE ? 1u : 0u;
			if (bytes > CLOD_PAGE_SIZE) {
				std::printf("BUG: a leaf's clusters take %llu bytes, over a page's %llu\n", static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(CLOD_PAGE_SIZE));
				return kBug;
			}
		}
	}
	std::printf("%u pages, %u of them nearly full\n", pages, nearlyFull);
	return nearlyFull > 20u ? kPass : Broken("pages that are nearly full");
}

// The thinning of voxel levels (ThinByCubes, docs/clod-unified-parts-plan.md "One thinning for all voxel levels").
int Thinning()
{
	const auto cubesOf = [](const std::vector<VoxelCell>& cells) {
		std::map<std::array<uint32_t, 4>, uint32_t> cubes; // cells, by refined group and place
		for (const VoxelCell& cell : cells) ++cubes[{ static_cast<uint32_t>(cell.refinedGroup), cell.x / 4u, cell.y / 4u, cell.z / 4u }];
		return cubes;
	};
	const auto block = [](std::vector<VoxelCell>& cells, int32_t group, std::array<uint32_t, 3> at, uint32_t count, float opacity) {
		for (uint32_t c = 0u; c < count; ++c) {
			VoxelCell cell{};
			cell.x = at[0] + (c * 7u) % 16u, cell.y = at[1] + c / 16u % 16u, cell.z = at[2] + c / 256u;
			cell.opacity = opacity;
			cell.refinedGroup = group;
			cell.dominantBoneIndex = c % 3u;
			cells.push_back(cell);
		}
	};
	// Groups that cover 3.3 cells each: each draws 3 itself, in one cube. So does one that covers 2, and one that covers hardly anything draws a cell.
	std::vector<VoxelCell> cells;
	for (uint32_t g = 0u; g < 40u; ++g) block(cells, static_cast<int32_t>(g), { g % 8u * 32u, g / 8u * 32u, 0u }, 33u, 0.1f);
	block(cells, 40, { 0u, 0u, 64u }, 20u, 0.1f);
	block(cells, 41, { 64u, 0u, 64u }, 3u, 0.05f);
	const size_t before = cells.size();
	const uint32_t removed = ThinByCubes(cells, 4u, false);
	std::map<int32_t, uint32_t> drawn;
	for (const VoxelCell& cell : cells) ++drawn[cell.refinedGroup];
	for (int32_t g = 0; g < 42; ++g) {
		const uint32_t expected = g < 40 ? 3u : g == 40 ? 2u : 1u;
		if (drawn[g] == expected) continue;
		std::printf("BUG: refined group %d draws %u cells for %u\n", g, drawn[g], expected);
		return kBug;
	}
	if (removed + cells.size() != before) return Broken("the number of cells removed");
	if (cubesOf(cells).size() != 42u) {
		std::printf("BUG: %zu cubes for 42 groups of a few cells\n", cubesOf(cells).size());
		return kBug;
	}
	// A wide field: as many cells as are covered, in cubes of four, though a cube's cells have three bones and the cube is one.
	cells.clear();
	block(cells, 0, { 0u, 0u, 0u }, 4096u, 0.05f);
	ThinByCubes(cells, 4u, false);
	const size_t cubes = cubesOf(cells).size();
	std::printf("field: %zu cells in %zu cubes\n", cells.size(), cubes);
	if (cells.size() < 203u || cells.size() > 207u || cubes * 4u > cells.size() + 8u) return kBug;

	// The levels of a mesh: a post that stands between the lines of the grid is drawn in its every row, and leaves in few cubes.
	const auto voxelize = [](const std::vector<std::byte>& vertices, const std::vector<uint32_t>& indices, float width, uint32_t resolution, uint32_t cellsPerCube) {
		VoxelSourceTriangleBVH source;
		source.Build(&vertices, VertexLayout::VertexSize(kFlags), &indices, nullptr, 0u, nullptr, true);
		VoxelizeTrianglesInput input{};
		input.vertices = &vertices;
		input.vertexStrideBytes = VertexLayout::VertexSize(kFlags);
		input.triangleIndices = &indices;
		input.doubleSidedTriangles = true;
		input.coverageSourceTriangles = &source;
		input.aabbMin = { 0.0f, 0.0f, 0.0f };
		input.aabbMax = { width * static_cast<float>(resolution), width * static_cast<float>(resolution), width * static_cast<float>(resolution) };
		input.voxelWidth = width;
		input.resolution = resolution;
		input.raysPerCell = 64u;
		if (cellsPerCube != 0u) input.cellsPerCube = cellsPerCube;
		return VoxelizeTrianglesDetailed(input);
	};
	uint32_t rows = 0u, open = 0u;
	for (const float middle : { 0.95f, 1.0f, 1.05f, 1.12f }) {
		std::vector<std::byte> vertices;
		std::vector<uint32_t> indices;
		constexpr float kHalf = 0.08f, kHeight = 3.2f; // thinner ones may lose a row: no two cells beside each other fill it
		for (uint32_t side = 0u; side < 4u; ++side) {
			const float x = side == 0u ? 1.0f : side == 2u ? -1.0f : 0.0f, z = side == 1u ? 1.0f : side == 3u ? -1.0f : 0.0f;
			for (const uint32_t corner : { 0u, 1u, 2u, 1u, 3u, 2u }) {
				const float along = (corner & 1u) != 0u ? 1.0f : -1.0f;
				indices.push_back(static_cast<uint32_t>(indices.size()));
				AppendVertex(vertices, { middle + kHalf * (x + along * z), (corner & 2u) != 0u ? kHeight : 0.0f, middle + kHalf * (z - along * x) }, { x, 0.0f, z }, { 0.0f, 0.0f });
			}
		}
		const VoxelizeTrianglesResult post = voxelize(vertices, indices, 0.1f, 32u, 0u);
		std::set<uint32_t> levels;
		for (const VoxelCell& cell : post.renderPayload.activeCells) levels.insert(cell.y);
		rows += 30u;
		for (uint32_t y = 1u; y < 31u; ++y) open += levels.contains(y) ? 0u : 1u;
	}
	std::printf("posts: %u of %u rows not drawn\n", open, rows);
	if (open != 0u) return kBug;
	const Scatter leaves = MakeLeaves(6000u, 0.01f);
	std::array<size_t, 2> drawnCells{}, drawnCubes{};
	for (const uint32_t most : { 0u, 1u }) { // the default, and a cube for any cell
		const VoxelizeTrianglesResult level = voxelize(leaves.vertices, leaves.indices, 1.0f / 32.0f, 32u, most);
		drawnCells[most] = level.renderPayload.activeCells.size(), drawnCubes[most] = cubesOf(level.renderPayload.activeCells).size();
		if (level.prunedCellCount != level.sourcePayload.activeCells.size() - drawnCells[most]) return Broken("prunedCellCount");
	}
	std::printf("leaves: %zu cells in %zu cubes, %zu in %zu with a cube for any cell\n", drawnCells[0], drawnCubes[0], drawnCells[1], drawnCubes[1]);
	if (drawnCells[1] < 100u) return Broken("enough leaves");
	return static_cast<double>(drawnCubes[0]) < 0.75 * static_cast<double>(drawnCubes[1]) ? kPass : kBug;
}

// What a surface hides along an axis is asked of the rays along that axis (CloseSurfaces), so it is closed whichever way it faces, with the 8 rays that
// levels are built with: 4 of them go along x, and 2 along y and z.
int ClosedWalls()
{
	constexpr uint32_t kSize = 32u;
	using Point = std::array<float, 3>;
	struct Mesh {
		std::vector<std::byte> vertices;
		std::vector<uint32_t> indices;
		void Quad(const Point& corner, const Point& u, const Point& v, const Point& normal)
		{
			for (const uint32_t at : { 0u, 1u, 2u, 1u, 3u, 2u }) {
				Point p = corner;
				for (uint32_t axis = 0u; axis < 3u; ++axis) p[axis] += ((at & 1u) != 0u ? u[axis] : 0.0f) + ((at & 2u) != 0u ? v[axis] : 0.0f);
				indices.push_back(static_cast<uint32_t>(indices.size()));
				AppendVertex(vertices, { p[0], p[1], p[2] }, { normal[0], normal[1], normal[2] }, { 0.0f, 0.0f });
			}
		}
	};
	const auto cellsOf = [](const Mesh& mesh, uint32_t rays) { // a cell is 1 wide
		VoxelSourceTriangleBVH source;
		source.Build(&mesh.vertices, VertexLayout::VertexSize(kFlags), &mesh.indices, nullptr, 0u, nullptr, true);
		VoxelizeTrianglesInput input{};
		input.vertices = &mesh.vertices;
		input.vertexStrideBytes = VertexLayout::VertexSize(kFlags);
		input.triangleIndices = &mesh.indices;
		input.doubleSidedTriangles = true;
		input.coverageSourceTriangles = &source;
		input.aabbMax = { kSize, kSize, kSize };
		input.voxelWidth = 1.0f;
		input.resolution = kSize;
		input.raysPerCell = rays;
		return VoxelizeTrianglesDetailed(input).renderPayload.activeCells;
	};
	struct Open { uint32_t rows = 0u, pairs = 0u; };
	const auto openRows = [](const std::vector<VoxelCell>& cells, uint32_t along) { // of 400 in the middle of a wall; and pairs of them side by side
		std::set<std::pair<uint32_t, uint32_t>> drawn;
		for (const VoxelCell& cell : cells) {
			const std::array<uint32_t, 3> p{ cell.x, cell.y, cell.z };
			drawn.emplace(p[(along + 1u) % 3u], p[(along + 2u) % 3u]);
		}
		Open open;
		for (uint32_t row = 6u; row < 26u; ++row) for (uint32_t column = 6u; column < 26u; ++column) {
			if (drawn.contains({ row, column })) continue;
			++open.rows;
			open.pairs += (drawn.contains({ row + 1u, column }) ? 0u : 1u) + (drawn.contains({ row, column + 1u }) ? 0u : 1u);
		}
		return open;
	};
	// Walls that face an axis, either way, wherever the grid cuts them: no row is open.
	for (uint32_t way = 0u; way < 6u; ++way) {
		const uint32_t axis = way / 2u;
		for (const float at : { 16.02f, 16.4f, 16.7f, 16.98f }) {
			Point corner{ 3.3f, 3.3f, 3.3f }, u{}, v{}, normal{};
			corner[axis] = at, normal[axis] = way % 2u == 0u ? 1.0f : -1.0f;
			u[(axis + 1u + way % 2u) % 3u] = 25.4f, v[(axis + 2u - way % 2u) % 3u] = 25.4f;
			Mesh wall;
			wall.Quad(corner, u, v, normal);
			if (const uint32_t open = openRows(cellsOf(wall, 8u), axis).rows; open != 0u) {
				std::printf("BUG: a wall at %.2f that faces %c%c has %u of 400 rows open\n", at, way % 2u == 0u ? '+' : '-', "xyz"[axis], open);
				return kBug;
			}
		}
	}
	// A trunk of 7 cells along each axis: looked at from 16 directions, nothing is seen through its middle.
	for (uint32_t up = 0u; up < 3u; ++up) {
		const uint32_t a = (up + 1u) % 3u, b = (up + 2u) % 3u;
		constexpr uint32_t kSides = 24u;
		constexpr float kRadius = 3.5f, kMiddle = 16.3f, kTurn = 6.28318531f;
		Mesh trunk;
		for (uint32_t side = 0u; side < kSides; ++side) {
			const float from = kTurn * static_cast<float>(side) / kSides, to = kTurn * static_cast<float>(side + 1u) / kSides, between = 0.5f * (from + to);
			Point corner{}, u{}, v{}, normal{};
			corner[a] = kMiddle + kRadius * std::cos(from), corner[b] = kMiddle + kRadius * std::sin(from);
			u[a] = kRadius * (std::cos(to) - std::cos(from)), u[b] = kRadius * (std::sin(to) - std::sin(from));
			v[up] = kSize, normal[a] = std::cos(between), normal[b] = std::sin(between);
			trunk.Quad(corner, u, v, normal);
		}
		std::vector<std::vector<std::array<float, 2>>> levels(kSize);
		for (const VoxelCell& cell : cellsOf(trunk, 8u)) {
			const std::array<uint32_t, 3> p{ cell.x, cell.y, cell.z };
			levels[p[up]].push_back({ static_cast<float>(p[a]) + 0.5f - kMiddle, static_cast<float>(p[b]) + 0.5f - kMiddle });
		}
		float worst = 0.0f, sum = 0.0f;
		for (uint32_t direction = 0u; direction < 16u; ++direction) {
			const float turn = kTurn * static_cast<float>(direction) / 16.0f, c = std::cos(turn), s = std::sin(turn);
			const float reach = 0.5f * (std::abs(c) + std::abs(s)); // of a cell, across the sight
			uint32_t open = 0u, sights = 0u;
			for (uint32_t level = 1u; level + 1u < kSize; ++level) for (float across = -2.5f; across <= 2.5f; across += 0.25f) {
				++sights;
				open += std::ranges::any_of(levels[level], [&](const std::array<float, 2>& cell) { return std::abs(cell[1] * c - cell[0] * s - across) <= reach; }) ? 0u : 1u;
			}
			const float share = 100.0f * static_cast<float>(open) / static_cast<float>(sights);
			worst = std::max(worst, share), sum += share;
		}
		std::printf("a trunk along %c: %.1f%% see-through from 16 directions, %.1f%% from the worst\n", "xyz"[up], sum / 16.0f, worst);
		if (worst > 5.0f) return kBug;
	}
	// A wall between two axes crosses two cells of a row, and what each hides is taken to lie anywhere in the row: together they seem to let some through. So
	// one of two rows beside each other is closed, and the other may stay open. A few rays miss some of that.
	uint32_t pairs = 0u, rows = 0u, most = 0u;
	for (uint32_t way = 0u; way < 3u; ++way) {
		const uint32_t a = way, b = (way + 1u) % 3u, c = (way + 2u) % 3u;
		for (const float at : { 0.02f, 0.4f, 0.7f }) {
			Point corner{}, u{}, v{}, normal{};
			corner[a] = 3.3f + at, corner[b] = 3.3f, corner[c] = 3.3f;
			u[a] = u[b] = 25.0f, v[c] = 25.4f, normal[a] = 0.7071f, normal[b] = -0.7071f;
			Mesh wall;
			wall.Quad(corner, u, v, normal);
			for (const uint32_t rays : { 8u, 384u }) {
				const std::vector<VoxelCell> cells = cellsOf(wall, rays);
				for (const uint32_t along : { a, b }) {
					const Open open = openRows(cells, along);
					if (rays == 384u) pairs += open.pairs;
					else rows += open.rows, most = std::max(most, open.pairs);
				}
			}
		}
	}
	std::printf("walls between two axes: %u of 7200 rows open with 8 rays, at most %u pairs side by side in 400 rows, and %u with 384 rays\n", rows, most, pairs);
	if (pairs != 0u || most > 10u) return kBug;
	return kPass;
}

// A level may have so many cells, and those that only close a surface do not count: unless they take cubes, or more than half the limit on top.
int CellLimit()
{
	const auto thinned = [](std::vector<VoxelCell> cells, VoxelsDue& due) {
		due = CountVoxelsDue(cells);
		ThinByCubes(cells, 4u, false);
		return cells;
	};
	const auto sheet = [](uint32_t size, uint32_t apart, const auto& coverage) {
		std::vector<VoxelCell> cells;
		for (uint32_t x = 0u; x < size; ++x) for (uint32_t z = 0u; z < size; ++z) {
			VoxelCell cell{};
			cell.x = x * apart, cell.z = z * apart, cell.refinedGroup = 0, cell.opacity = coverage(x, z);
			cells.push_back(cell);
		}
		return cells;
	};
	VoxelsDue due;
	// Every cell of it hides more than half: all stay, and its coverage asks for two in three.
	const std::vector<VoxelCell> wall = thinned(sheet(40u, 1u, [](uint32_t x, uint32_t) { return x % 4u == 0u ? 0.9f : 0.6f; }), due);
	std::printf("wall: %zu cells in place of %u, limit %u\n", wall.size(), due.cells, due.cells);
	if (wall.size() <= due.cells) return Broken("a wall keeps more than its coverage");
	if (!VoxelsFit(wall, due, static_cast<float>(due.cells))) return kBug; // what closes it counts
	if (VoxelsFit(wall, due, static_cast<float>(due.cells) - 1.0f)) return kBug; // what is due does
	// All surface, each cell just over a half: twice what is due.
	const std::vector<VoxelCell> all = thinned(sheet(40u, 1u, [](uint32_t, uint32_t) { return 0.5f; }), due);
	std::printf("all surface: %zu cells in place of %u\n", all.size(), due.cells);
	if (all.size() != 1600u || due.cells != 800u) return Broken("every cell of it stays");
	if (VoxelsFit(all, due, 801.0f) || !VoxelsFit(all, due, 1100.0f)) return kBug;
	// Cells far from each other: every one is a cube, and only the half of them is due.
	const std::vector<VoxelCell> apart = thinned(sheet(40u, 8u, [](uint32_t, uint32_t) { return 0.7f; }), due);
	std::printf("apart: %zu cells and cubes in place of %u and %u\n", apart.size(), due.cells, due.cubes);
	if (apart.size() != 1600u || due.cubes >= 1200u) return Broken("cubes of one cell each");
	return VoxelsFit(apart, due, 1300.0f) ? kBug : kPass;
}

// Materials voxelized apart, each on a grid of its own: what they draw together has no place twice and loses none, and each keeps its part.
int PlacesOnce()
{
	constexpr float kWidth = 0.1f;
	constexpr std::array<std::array<uint32_t, 3>, 3> kFirst{ { { 5u, 2u, 0u }, { 0u, 0u, 3u }, { 2u, 1u, 1u } } }; // of each grid, in cells of the lattice they share
	constexpr std::array<float, 3> kChance{ 0.6f, 0.3f, 0.1f };
	using Place = std::array<uint32_t, 4>; // the refined group, and where
	std::mt19937 random(5u);
	std::uniform_real_distribution<float> chance(0.0f, 1.0f);
	std::array<clod_detail::MergeVoxelization, 3> materials;
	for (size_t m = 0u; m < materials.size(); ++m) {
		VoxelGroupPayload& payload = materials[m].payload;
		payload.voxelWidth = kWidth, payload.resolution = 48u;
		payload.aabbMin = { kWidth * (static_cast<float>(kFirst[m][0]) - 20.0f), kWidth * (static_cast<float>(kFirst[m][1]) - 20.0f), kWidth * (static_cast<float>(kFirst[m][2]) - 20.0f) };
		for (uint32_t x = 8u; x < 40u; ++x) for (uint32_t y = 8u; y < 40u; ++y) for (uint32_t z = 8u; z < 40u; ++z) {
			if (chance(random) >= kChance[m]) continue;
			VoxelCell cell{};
			cell.x = x - kFirst[m][0], cell.y = y - kFirst[m][1], cell.z = z - kFirst[m][2];
			cell.refinedGroup = y < 24u ? 3 : 7, cell.opacity = 0.4f;
			payload.activeCells.push_back(cell);
		}
	}
	const auto placesOf = [&](const clod_detail::MergeVoxelization& of, size_t m) {
		std::vector<Place> places;
		for (const VoxelCell& cell : of.payload.activeCells) places.push_back({ static_cast<uint32_t>(cell.refinedGroup), cell.x + kFirst[m][0], cell.y + kFirst[m][1], cell.z + kFirst[m][2] });
		return places;
	};
	// What each is due of every group: in a cube, its part of the cells there.
	std::set<Place> before;
	std::map<Place, std::pair<std::set<Place>, std::array<double, 3>>> cubes;
	for (size_t m = 0u; m < materials.size(); ++m) {
		for (const Place& at : placesOf(materials[m], m)) {
			auto& [places, cells] = cubes[{ at[0], at[1] / 4u, at[2] / 4u, at[3] / 4u }];
			before.insert(at), places.insert(at), cells[m] += 1.0;
		}
	}
	std::map<uint32_t, std::array<double, 3>> due;
	for (const auto& [cube, of] : cubes) {
		const double all = of.second[0] + of.second[1] + of.second[2];
		for (size_t m = 0u; m < 3u; ++m) due[cube[0]][m] += of.second[m] / all * static_cast<double>(of.first.size());
	}
	std::array<clod_detail::MergeVoxelization*, 3> together{ &materials[0], &materials[1], &materials[2] };
	const size_t alone = materials[0].payload.activeCells.size();
	clod_detail::DrawPlacesOnce(std::span(together).first(1u));
	if (materials[0].payload.activeCells.size() != alone) return Broken("one material alone keeps its cells");
	clod_detail::DrawPlacesOnce(together);

	std::set<Place> after;
	size_t cells = 0u;
	std::map<uint32_t, std::array<double, 3>> kept;
	bool counted = true;
	for (size_t m = 0u; m < materials.size(); ++m) {
		std::set<Place> own;
		for (const Place& at : placesOf(materials[m], m)) after.insert(at), ++cells, kept[at[0]][m] += 1.0, own.insert({ at[0], (at[1] - kFirst[m][0]) / 4u, (at[2] - kFirst[m][1]) / 4u, (at[3] - kFirst[m][2]) / 4u });
		counted &= materials[m].cubes == own.size();
	}
	double most = 0.0;
	for (const auto& [group, of] : due) for (size_t m = 0u; m < 3u; ++m) most = (std::max)(most, std::abs(of[m] - kept[group][m]));
	std::printf("%zu places, %zu after, %zu cells; at most %.1f cells from what one is due\n", before.size(), after.size(), cells, most);
	return after == before && cells == after.size() && most <= 4.0 && counted ? kPass : kBug;
}

// The coarsest levels draw a cluster for each material whatever their cubes, and next to those a fall of the cubes to a fifth hardly shows. They are made
// all the same, since what is far away, or casts a coarse shadow, draws them instead of many more cubes; but none for a few cubes.
int CoarseLevels()
{
	constexpr uint32_t kItems = 96u, kMaterials = 4u;
	std::mt19937 random(3u);
	std::uniform_real_distribution<float> chance(-1.0f, 1.0f);
	std::vector<ClusterLODMergeGeometry> geometries(kMaterials);
	for (ClusterLODMergeGeometry& clump : geometries) {
		clump.error = 0.01f;
		for (uint32_t leaf = 0u; leaf < 200u; ++leaf) {
			const DirectX::XMVECTOR at = DirectX::XMVectorSet(chance(random), chance(random), chance(random), 0.0f);
			const DirectX::XMVECTOR u = DirectX::XMVector3Normalize(DirectX::XMVectorSet(chance(random), chance(random), chance(random), 0.0f));
			const DirectX::XMVECTOR n = DirectX::XMVector3Normalize(DirectX::XMVector3Cross(u, DirectX::XMVectorSet(chance(random), chance(random), chance(random), 0.0f)));
			const DirectX::XMVECTOR v = DirectX::XMVector3Cross(n, u);
			const auto base = static_cast<uint32_t>(clump.positions.size());
			for (const auto& [a, b] : { std::pair{ -0.1f, -0.1f }, std::pair{ 0.1f, -0.1f }, std::pair{ 0.1f, 0.1f }, std::pair{ -0.1f, 0.1f } }) {
				DirectX::XMStoreFloat3(&clump.positions.emplace_back(), DirectX::XMVectorAdd(at, DirectX::XMVectorAdd(DirectX::XMVectorScale(u, a), DirectX::XMVectorScale(v, b))));
				DirectX::XMStoreFloat3(&clump.normals.emplace_back(), n);
				clump.uvs.push_back({ a, b });
			}
			clump.indices.insert(clump.indices.end(), { base, base + 1u, base + 2u, base, base + 2u, base + 3u });
		}
	}
	std::vector<ClusterLODMergeItem> items(kItems);
	for (uint32_t i = 0u; i < kItems; ++i) {
		ClusterLODMergeItem& item = items[i];
		item.geometry = item.voxelGeometry = item.materialBase = i % kMaterials;
		item.partLodSphere = { 0.0f, 0.0f, 0.0f, 2.0f };
		DirectX::XMStoreFloat4x4(&item.partToHierarchy, DirectX::XMMatrixTranslation(4.0f * chance(random), 12.0f * chance(random), 4.0f * chance(random)));
	}
	ClusterLODMergeSettings settings;
	settings.assembly = true;
	settings.materialSlotCount = kMaterials;
	settings.voxelMergeBytes = 60.0f;
	std::vector<ClusterLODMergeVoxelLevel> levels;
	settings.voxelLevels = &levels;
	ClusterLODMergeStats stats{};
	(void)BuildClusterLODMergeHierarchy(geometries, items, settings, &stats);
	std::ranges::sort(levels, {}, &ClusterLODMergeVoxelLevel::width);
	const ClusterLODMergeVoxelLevel* last = nullptr;
	uint32_t after = 0u;
	bool ok = true;
	for (const ClusterLODMergeVoxelLevel& level : levels) {
		if (level.nodes == 0u) continue;
		std::printf("width %.3f: %u nodes, %llu cubes in %u clusters\n", level.width, level.nodes, static_cast<unsigned long long>(level.cubes), level.clusters);
		if (last != nullptr && last->nodes == 1u) {
			++after;
			// Two steps at most between levels, which quarters the cubes of a surface; and each saves cubes or a cluster.
			ok &= last->cubes < 64u || level.width < 2.1f * last->width;
			ok &= level.clusters < last->clusters || level.cubes + 16u <= last->cubes;
		}
		last = &level;
	}
	if (after < 2u) return Broken("levels above the first node over all");
	return ok && last->cubes < 64u ? kPass : kBug;
}

// An entry of a builder that thinned voxels in another way is a miss, one without voxels is not.
int OldVoxels()
{
	CLodCache::CacheData entry;
	entry.prebuiltData.groups.resize(2u);
	const auto outdated = [&](uint32_t revision, uint32_t flags) {
		entry.builderRevision = revision;
		entry.prebuiltData.groups[1].flags = flags;
		return CLodCache::OutdatedByBuilder(entry);
	};
	if (outdated(13u, 0u)) return Broken("an entry without voxels stays");
	if (outdated(CLodCache::kBuilderRevision, CLOD_GROUP_FLAG_IS_VOXEL)) return Broken("today's entry stays");
	return outdated(13u, CLOD_GROUP_FLAG_IS_VOXEL) && outdated(14u, CLOD_GROUP_FLAG_IS_VOXEL) ? kPass : kBug;
}
}

int main(int argc, char** argv)
{
	struct Finding {
		const char* name;
		int (*run)();
	};
	constexpr Finding kFindings[] = {
		{ "F1", &TailCoverage },
		{ "F4", &OblateAxial },
		{ "F5", &SamplerNormal },
		{ "CutOut", &CutOutLeaves },
		{ "PageRoom", &PageRoom },
		{ "Thinning", &Thinning },
		{ "ClosedWalls", &ClosedWalls },
		{ "CellLimit", &CellLimit },
		{ "PlacesOnce", &PlacesOnce },
		{ "CoarseLevels", &CoarseLevels },
		{ "OldVoxels", &OldVoxels },
	};
	const std::string name = argc == 2 ? argv[1] : "";
	const auto finding = std::find_if(std::begin(kFindings), std::end(kFindings), [&](const Finding& f) { return name == f.name; });
	if (finding == std::end(kFindings)) {
		std::printf("usage: clodvox6_findings <F1|F4|F5|CutOut|PageRoom|Thinning|ClosedWalls|CellLimit|PlacesOnce|CoarseLevels|OldVoxels>\n");
		return kBroken;
	}

	// A cache root of this run's own, as in tests/Regression/clodbuild6_findings.cpp.
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	const fs::path root = fs::temp_directory_path() / ("clodvox_review6_" + name + "_" + std::to_string(stamp));
	std::error_code ec;
	fs::create_directories(root, ec);
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	if (!SetCacheRootPath(root)) {
		std::printf("the cache root was already chosen\n");
		return kBroken;
	}

	int result = kBroken;
	try {
		result = finding->run();
	} catch (const std::exception& error) {
		std::printf("unexpected exception: %s\n", error.what());
	}
	fs::remove_all(root, ec);
	return result;
}
