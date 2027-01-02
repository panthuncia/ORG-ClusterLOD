// Review 2026-12-26, round 6, area clodvox: one check per CPU finding (build/handoff_2026-12-26_review/round6/clodvox.md).
//
//   clodvox6_findings <F1|F4|F5|CutOut|PageRoom|Thinning|ClosedWalls|LooseLeaves|CutOutWall|Placed|Threads|CellLimit|PlacesOnce|CoarseLevels|NoneMissed|OldVoxels>
//
// Every check runs a control that works today first. Exit code: 0 pass, 1 the bug is there, 2 a control or the setup failed.
// CPU only, nothing is saved. Without a task runner installed, CLod's loops run on the calling thread.

#include <ORGClusterLOD/CLodBuildHost.h>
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
#include <atomic>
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
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <thread>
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
	for (const Shape shape : { Shape{ 60000u, 0.01f }, Shape{ 120000u, 0.01f } }) {
		const Scatter mesh = MakeLeaves(shape.leaves, shape.size);
		ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
		settings.coveragePreservationMode = ClusterLODCoveragePreservationMode::Voxel;
		settings.voxelFork = ClusterLODVoxelForkMode::Off;
		settings.doubleSidedVoxelSourceNormals = true;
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
// F5: the material sampler is given the surface's own normal, from whichever side a ray comes. The sampler here turns a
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
	const auto axisX = [&](float& outX) {
		VoxelSourceTriangleBVH source;
		source.Build(&vertices, VertexLayout::VertexSize(kFlags), &indices);
		const VoxelCoverageMaterialSampler sampler = [](const VoxelCoverageHit& hit) {
			const sggx::Float3 n(hit.normal.x, hit.normal.y, hit.normal.z), t(1.0f, 0.0f, 0.0f);
			const sggx::Float3 bent = (t * kTiltX + n * kTiltZ).normalized();
			VoxelCoverageMaterialSample sample{};
			sample.overrideNormal = true;
			sample.normal = { bent.x, bent.y, bent.z };
			return sample;
		};
		VoxelizeTrianglesInput input{};
		input.source = &source;
		input.coverageMaterialSampler = &sampler;
		input.aabbMin = { 0.0f, 0.0f, 0.0f };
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
	if (!axisX(x)) return Broken("the surface has cells");
	if (std::abs(x - kTiltX) > 0.02f) {
		std::printf("BUG clodvox-F5: expected the cells' axis at x = %.3f (z up), got %.3f\n", kTiltX, x);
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

// ---------------------------------------------------------------------------------------------------------------------------------
// The thinning of voxel levels (docs/clod-voxel-rays.md in BasicRenderer): the cells of a level, as the builder makes them of triangles.
constexpr float kTurn = 6.28318531f;
struct Mesh {
	std::vector<std::byte> vertices;
	std::vector<uint32_t> indices;
	void Quad(const sggx::Float3& corner, const sggx::Float3& u, const sggx::Float3& v)
	{
		const sggx::Float3 normal = u.cross(v).normalized();
		for (const uint32_t at : { 0u, 1u, 2u, 1u, 3u, 2u }) {
			const float s = (at & 1u) != 0u ? 1.0f : 0.0f, t = (at & 2u) != 0u ? 1.0f : 0.0f;
			const sggx::Float3 p = corner + u * s + v * t;
			indices.push_back(static_cast<uint32_t>(indices.size()));
			AppendVertex(vertices, { p.x, p.y, p.z }, { normal.x, normal.y, normal.z }, { s, t });
		}
	}
	// Around an axis through `middle`, both ways by half the length.
	void Post(const sggx::Float3& middle, const sggx::Float3& axis, float radius, float length, uint32_t sides)
	{
		sggx::Float3 a, b;
		sggx::BuildFallbackBasis(axis, a, b);
		for (uint32_t side = 0u; side < sides; ++side) {
			const float from = kTurn * static_cast<float>(side) / static_cast<float>(sides), to = kTurn * static_cast<float>(side + 1u) / static_cast<float>(sides);
			const sggx::Float3 p = a * (radius * std::cos(from)) + b * (radius * std::sin(from)), q = a * (radius * std::cos(to)) + b * (radius * std::sin(to));
			Quad(middle + p - axis * (0.5f * length), q - p, axis * length);
		}
	}
};

// A cell is 1 wide.
VoxelizeTrianglesResult LevelOf(const Mesh& mesh, uint32_t size, const VoxelCoverageMaterialSampler* sampler = nullptr, bool thin = true)
{
	VoxelSourceTriangleBVH source;
	source.Build(&mesh.vertices, VertexLayout::VertexSize(kFlags), &mesh.indices);
	VoxelizeTrianglesInput input{};
	input.source = &source;
	input.coverageMaterialSampler = sampler;
	input.voxelWidth = 1.0f;
	input.resolution = size;
	input.thin = thin;
	return VoxelizeTrianglesDetailed(input);
}

// The drawn cells as solid boxes.
struct Boxes {
	uint32_t size;
	std::vector<uint8_t> drawn;
	Boxes(const std::vector<VoxelCell>& cells, uint32_t size) : size(size), drawn(size_t{ size } * size * size)
	{
		for (const VoxelCell& cell : cells) drawn[(size_t{ cell.x } * size + cell.y) * size + cell.z] = 1u;
	}
	bool Blocks(const sggx::Float3& from, const sggx::Float3& along, float length) const
	{
		for (float t = 0.0f; t < length; t += 0.04f) {
			const sggx::Float3 p = from + along * t;
			if (p.x < 0.0f || p.y < 0.0f || p.z < 0.0f) continue;
			const auto x = static_cast<uint32_t>(p.x), y = static_cast<uint32_t>(p.y), z = static_cast<uint32_t>(p.z);
			if (x < size && y < size && z < size && drawn[(size_t{ x } * size + y) * size + z] != 0u) return true;
		}
		return false;
	}
};

struct Chance {
	std::mt19937 state{ 11u };
	float operator()(float least, float most) { return least + (most - least) * static_cast<float>(state() >> 8u) * 0x1p-24f; }
	sggx::Float3 Direction()
	{
		const float z = (*this)(-1.0f, 1.0f), turn = (*this)(0.0f, kTurn), r = std::sqrt((std::max)(0.0f, 1.0f - z * z));
		return { r * std::cos(turn), r * std::sin(turn), z };
	}
};

int Thinning()
{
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
	// A cell for each 1.5 that are covered, for every group on its own; one that covers hardly anything draws a cell.
	std::vector<VoxelCell> cells;
	for (uint32_t g = 0u; g < 40u; ++g) block(cells, static_cast<int32_t>(g), { 0u, 0u, 0u }, 256u, 0.3f); // all in one place
	block(cells, 40, { 64u, 0u, 64u }, 3u, 0.05f);
	const size_t before = cells.size();
	const uint32_t removed = ThinByCubes(cells, 0u, false);
	std::map<int32_t, uint32_t> drawn;
	for (const VoxelCell& cell : cells) ++drawn[cell.refinedGroup];
	for (int32_t g = 0; g < 41; ++g) {
		if (g < 40 ? drawn[g] >= 50u && drawn[g] <= 52u : drawn[g] == 1u) continue;
		std::printf("BUG: refined group %d draws %u cells\n", g, drawn[g]);
		return kBug;
	}
	if (removed + cells.size() != before) return Broken("the number of cells removed");
	// Few cells far apart come together in fewer cubes, and none is missing farther than a cube from where it is due.
	cells.clear();
	Chance chance;
	std::map<std::array<uint32_t, 3>, double> due;
	for (uint32_t c = 0u; c < 6000u; ++c) {
		VoxelCell cell{};
		cell.x = static_cast<uint32_t>(chance(0.0f, 64.0f)), cell.y = static_cast<uint32_t>(chance(0.0f, 64.0f)), cell.z = static_cast<uint32_t>(chance(0.0f, 8.0f));
		cell.opacity = cell.x < 32u ? 0.2f : 0.1f, cell.refinedGroup = 0;
		cells.push_back(cell);
		due[{ cell.x / 4u, cell.y / 4u, cell.z / 4u }] += cell.opacity / 1.5;
	}
	double all = 0.0, worst = 0.0;
	for (const auto& [at, of] : due) all += of;
	ThinByCubes(cells, 0u, false);
	std::map<std::array<uint32_t, 3>, double> has;
	for (const VoxelCell& cell : cells) has[{ cell.x / 4u, cell.y / 4u, cell.z / 4u }] += 1.0;
	const size_t cubes = has.size();
	const auto within = [](const std::map<std::array<uint32_t, 3>, double>& of, uint32_t x, uint32_t y, uint32_t reach) { // columns of two cubes
		double sum = 0.0;
		for (const auto& [at, is] : of) sum += at[0] + reach >= x && at[0] <= x + reach && at[1] + reach >= y && at[1] <= y + reach ? is : 0.0;
		return sum;
	};
	for (uint32_t x = 0u; x < 16u; ++x) for (uint32_t y = 0u; y < 16u; ++y) for (uint32_t reach = 1u; reach < 4u; ++reach) {
		const double here = within(has, x, y, reach);
		worst = (std::max)({ worst, here - within(due, x, y, reach + 1u), within(due, x, y, reach - 1u) - here });
	}
	std::printf("field: %zu cells for %.0f, in %zu of %zu cubes; %.1f of a place are farther than a cube from it\n", cells.size(), all, cubes, due.size(), worst);
	if (std::abs(static_cast<double>(cells.size()) - all) > 0.06 * all || static_cast<double>(cubes) > 0.75 * static_cast<double>(cells.size()) || worst > 1.5) return kBug;

	// What fills the half of one row and the half of the next closes the strip between them: a cell for each of its places, though they cover hardly anything.
	for (uint32_t axis = 0u; axis < 3u; ++axis) for (const bool isAlongU : { true, false }) {
		constexpr uint32_t kLength = 32u;
		std::vector<VoxelCell> halves;
		for (uint32_t k = 0u; k < kLength; ++k) for (const bool isNext : { false, true }) {
			std::array<uint32_t, 3> at{};
			at[axis] = 5u;
			at[(axis + (isAlongU ? 1u : 2u)) % 3u] = isNext ? 10u : 9u;
			at[(axis + (isAlongU ? 2u : 1u)) % 3u] = 2u * k; // the next place is too far to help
			VoxelCell& cell = halves.emplace_back();
			cell.x = at[0], cell.y = at[1], cell.z = at[2];
			cell.opacity = 0.001f;
			cell.met[axis] = (isAlongU ? 0x3333u : 0x00FFu) << (isNext ? 0u : isAlongU ? 2u : 8u);
		}
		ThinByCubes(halves, 4u, false);
		if (halves.size() == kLength) continue;
		std::printf("BUG: %zu cells for %u places that are blocked between two rows\n", halves.size(), kLength);
		return kBug;
	}

	// A post that stands between the lines of the grid is drawn in its every row.
	uint32_t rows = 0u, open = 0u;
	for (const float middle : { 9.5f, 10.0f, 10.5f, 11.2f }) for (const float half : { 0.8f, 1.1f }) {
		Mesh post;
		post.Post({ middle, 16.0f, middle }, { 0.0f, 1.0f, 0.0f }, half * 1.4142f, 32.0f, 4u);
		std::set<uint32_t> levels;
		for (const VoxelCell& cell : LevelOf(post, 32u).renderPayload.activeCells) levels.insert(cell.y);
		for (uint32_t y = 1u; y < 31u; ++y) ++rows, open += levels.contains(y) ? 0u : 1u;
	}
	std::printf("posts: %u of %u rows not drawn\n", open, rows);
	return open == 0u ? kPass : kBug;
}

// What a surface hides is hidden by its level, whichever way it faces and wherever the grid cuts it.
int ClosedWalls()
{
	constexpr uint32_t kSize = 32u;
	// Walls that face an axis: no row is open.
	for (uint32_t axis = 0u; axis < 3u; ++axis) for (const float at : { 16.0f, 16.02f, 16.4f, 16.7f, 16.98f }) {
		const auto placed = [&](float a, float b, float c) {
			std::array<float, 3> p{};
			p[axis] = a, p[(axis + 1u) % 3u] = b, p[(axis + 2u) % 3u] = c;
			return sggx::Float3(p[0], p[1], p[2]);
		};
		Mesh wall;
		wall.Quad(placed(at, 3.3f, 3.3f), placed(0.0f, 25.4f, 0.0f), placed(0.0f, 0.0f, 25.4f));
		std::set<std::pair<uint32_t, uint32_t>> drawn;
		const VoxelizeTrianglesResult level = LevelOf(wall, kSize);
		for (const VoxelCell& cell : level.renderPayload.activeCells) {
			const std::array<uint32_t, 3> p{ cell.x, cell.y, cell.z };
			drawn.emplace(p[(axis + 1u) % 3u], p[(axis + 2u) % 3u]);
		}
		uint32_t open = 0u;
		for (uint32_t row = 6u; row < 26u; ++row) for (uint32_t column = 6u; column < 26u; ++column) open += drawn.contains({ row, column }) ? 0u : 1u;
		if (open == 0u && drawn.size() == level.renderPayload.activeCells.size()) continue;
		std::printf("BUG: a wall at %.2f across %c has %u of 400 rows open, and %zu cells in %zu rows\n", at, "xyz"[axis], open, level.renderPayload.activeCells.size(), drawn.size());
		return kBug;
	}
	// Walls at any angle and place, and seen from any side but along them.
	Chance chance;
	uint32_t open = 0u, sights = 0u;
	float most = 0.0f;
	double cells = 0.0;
	constexpr uint32_t kWalls = 40u;
	for (uint32_t w = 0u; w < kWalls; ++w) {
		const sggx::Float3 normal = chance.Direction(), middle(16.0f + chance(0.0f, 1.0f), 16.0f + chance(0.0f, 1.0f), 16.0f + chance(0.0f, 1.0f));
		sggx::Float3 u, v;
		sggx::BuildFallbackBasis(normal, u, v);
		Mesh wall;
		wall.Quad(middle - u * 10.0f - v * 10.0f, u * 20.0f, v * 20.0f);
		const VoxelizeTrianglesResult level = LevelOf(wall, kSize);
		cells += static_cast<double>(level.renderPayload.activeCells.size()) / 400.0;
		const Boxes boxes(level.renderPayload.activeCells, kSize);
		uint32_t here = 0u;
		constexpr uint32_t kSights = 1000u;
		for (uint32_t k = 0u; k < kSights; ++k) {
			sggx::Float3 along = chance.Direction();
			while (std::abs(along.dot(normal)) < 0.4f) along = chance.Direction();
			here += boxes.Blocks(middle + u * chance(-5.0f, 5.0f) + v * chance(-5.0f, 5.0f) - along * 4.0f, along, 8.0f) ? 0u : 1u;
		}
		open += here, sights += kSights;
		most = (std::max)(most, 100.0f * static_cast<float>(here) / kSights);
	}
	std::printf("walls at any angle: %.2f%% open, %.1f%% of the worst, %.2f cells a square\n", 100.0f * static_cast<float>(open) / static_cast<float>(sights), most, cells / kWalls);
	if (open * 50u > sights || most > 6.0f || cells / kWalls > 1.5) return kBug;
	// Trunks that stand any way: from 16 directions, nothing is seen through the middle.
	for (uint32_t way = 0u; way < 6u; ++way) {
		const sggx::Float3 axis = way < 3u ? sggx::Float3(way == 0u ? 1.0f : 0.0f, way == 1u ? 1.0f : 0.0f, way == 2u ? 1.0f : 0.0f) : chance.Direction();
		sggx::Float3 a, b;
		sggx::BuildFallbackBasis(axis, a, b);
		const sggx::Float3 middle(16.3f, 16.3f, 16.3f);
		Mesh trunk;
		trunk.Post(middle, axis, 3.5f, 64.0f, 24u);
		const Boxes boxes(LevelOf(trunk, kSize).renderPayload.activeCells, kSize);
		uint32_t seen = 0u, worst = 0u;
		constexpr uint32_t kSights = 500u;
		for (uint32_t direction = 0u; direction < 16u; ++direction) {
			const float turn = kTurn * static_cast<float>(direction) / 16.0f;
			const sggx::Float3 along = a * std::cos(turn) + b * std::sin(turn), across = axis.cross(along);
			uint32_t here = 0u;
			for (uint32_t k = 0u; k < kSights; ++k) here += boxes.Blocks(middle + across * chance(-2.5f, 2.5f) + axis * chance(-10.0f, 10.0f) - along * 6.0f, along, 12.0f) ? 0u : 1u;
			seen += here, worst = (std::max)(worst, here);
		}
		std::printf("a trunk: %.2f%% see-through from 16 directions, %.1f%% from the worst\n", 100.0 * seen / (16.0 * kSights), 100.0 * worst / kSights);
		if (100u * worst > 2u * kSights) return kBug;
	}
	return kPass;
}

// Leaves that hang apart are no wall, however many: together their voxels cover as much as they do, from every side.
int LooseLeaves()
{
	constexpr uint32_t kSize = 32u;
	for (const float density : { 0.01f, 0.05f, 0.15f, 0.4f }) { // squares of leaf in a cell
		Chance chance;
		Mesh leaves;
		constexpr float kLeaf = 0.6f;
		const auto count = static_cast<uint32_t>(density * 24.0f * 24.0f * 24.0f / (kLeaf * kLeaf));
		for (uint32_t leaf = 0u; leaf < count; ++leaf) {
			sggx::Float3 u, v;
			sggx::BuildFallbackBasis(chance.Direction(), u, v);
			leaves.Quad({ chance(4.0f, 28.0f), chance(4.0f, 28.0f), chance(4.0f, 28.0f) }, u * kLeaf, v * kLeaf);
		}
		VoxelSourceTriangleBVH source;
		source.Build(&leaves.vertices, VertexLayout::VertexSize(kFlags), &leaves.indices);
		const VoxelizeTrianglesResult level = LevelOf(leaves, kSize);
		const Boxes boxes(level.renderPayload.activeCells, kSize);
		double ofLeaves = 0.0, ofVoxels = 0.0;
		std::vector<VoxelRayHit> hits;
		for (uint32_t k = 0u; k < 8000u; ++k) {
			const sggx::Float3 along = chance.Direction(), from = sggx::Float3(chance(8.0f, 24.0f), chance(8.0f, 24.0f), chance(8.0f, 24.0f)) - along * 24.0f;
			hits.clear();
			source.AlongRay({ from.x, from.y, from.z }, { along.x, along.y, along.z }, 48.0f, hits);
			ofLeaves += hits.empty() ? 0.0 : 1.0, ofVoxels += boxes.Blocks(from, along, 48.0f) ? 1.0 : 0.0;
		}
		// By how much light they take away: it adds up where what is covered does not.
		const double ratio = std::log1p(-ofVoxels / 8000.0) / std::log1p(-ofLeaves / 8000.0);
		const auto voxels = static_cast<double>(level.renderPayload.activeCells.size());
		std::printf("%.2f squares of leaf a cell: %zu voxels for %.0f squares; they block %.3f and the leaves %.3f, %.2f times as dense\n", density, level.renderPayload.activeCells.size(),
			density * 24.0 * 24.0 * 24.0, ofVoxels / 8000.0, ofLeaves / 8000.0, ratio);
		// A leaf covers half its area on average and a voxel one and a half squares. The sparsest leaves are few for rays.
		if (std::abs(voxels / (density * 24.0 * 24.0 * 24.0 / 3.0) - 1.0) > 0.15 || (density > 0.02f && (ratio < 0.8 || ratio > 1.25))) return kBug;
	}
	return kPass;
}

// Where a material cuts a wall out, its level is open; where it does not, closed. Holes smaller than a cell make it no wall, but something that covers half.
int CutOutWall()
{
	constexpr uint32_t kSize = 32u;
	Mesh wall;
	wall.Quad({ 16.4f, 0.0f, 0.0f }, { 0.0f, 32.0f, 0.0f }, { 0.0f, 0.0f, 32.0f });
	const VoxelCoverageMaterialSampler stripes = [](const VoxelCoverageHit& hit) { return VoxelCoverageMaterialSample{ .accepted = std::fmod(hit.position.y, 16.0f) < 8.0f }; };
	const VoxelCoverageMaterialSampler mesh = [](const VoxelCoverageHit& hit) { return VoxelCoverageMaterialSample{ .accepted = std::fmod(hit.position.y * 2.0f, 1.0f) < 0.5f }; };
	uint32_t wrong = 0u, solid = 0u;
	for (const VoxelCell& cell : LevelOf(wall, kSize, &stripes).renderPayload.activeCells) ++(cell.y % 16u < 8u ? solid : wrong);
	const size_t screen = LevelOf(wall, kSize, &mesh).renderPayload.activeCells.size();
	std::printf("stripes: %u cells for 512, %u where it is cut out; a fine screen that covers half: %zu cells\n", solid, wrong, screen);
	return wrong == 0u && solid == 512u && screen < 320u ? kPass : kBug;
}

// A mesh that is placed many times gives the cells of its copies: turned, stretched, mirrored, each with its refined group and bones.
int Placed()
{
	constexpr uint32_t kSize = 48u;
	const Scatter leaves = MakeLeaves(500u, 0.1f);
	Mesh post;
	post.Post({ 0.5f, 0.5f, 0.5f }, { 0.0f, 0.0f, 1.0f }, 0.15f, 1.0f, 12u);
	std::array<VoxelSourceTriangleBVH, 2> meshes;
	meshes[0].Build(&leaves.vertices, VertexLayout::VertexSize(kFlags), &leaves.indices);
	meshes[1].Build(&post.vertices, VertexLayout::VertexSize(kFlags), &post.indices);
	Chance chance;
	std::vector<VoxelSourcePlacement> placements;
	Mesh copies;
	std::vector<int32_t> groups;
	for (uint32_t i = 0u; i < 12u; ++i) {
		using namespace DirectX;
		const sggx::Float3 axis = chance.Direction();
		const XMMATRIX m = XMMatrixScaling(chance(8.0f, 16.0f), chance(8.0f, 16.0f), chance(8.0f, 16.0f) * (i % 3u == 0u ? -1.0f : 1.0f)) *
			XMMatrixRotationAxis(XMVectorSet(axis.x, axis.y, axis.z, 0.0f), chance(0.0f, kTurn)) * XMMatrixTranslation(chance(16.0f, 32.0f), chance(16.0f, 32.0f), chance(16.0f, 32.0f));
		XMFLOAT4X4 f;
		XMStoreFloat4x4(&f, m);
		ClusterLODAssemblyTransform t{};
		t.row0 = { f._11, f._21, f._31, f._41 }, t.row1 = { f._12, f._22, f._32, f._42 }, t.row2 = { f._13, f._23, f._33, f._43 };
		const std::vector<std::byte>& vertices = i % 2u == 0u ? leaves.vertices : post.vertices;
		const std::vector<uint32_t>& indices = i % 2u == 0u ? leaves.indices : post.indices;
		const auto base = static_cast<uint32_t>(copies.vertices.size() / VertexLayout::VertexSize(kFlags));
		const XMMATRIX ofNormals = XMMatrixTranspose(XMMatrixInverse(nullptr, m));
		for (size_t v = 0; v < vertices.size() / VertexLayout::VertexSize(kFlags); ++v) {
			const std::byte* from = vertices.data() + v * VertexLayout::VertexSize(kFlags);
			XMFLOAT3 p, n;
			XMFLOAT2 uv;
			std::memcpy(&p, from + VertexLayout::PositionOffset, sizeof(p));
			std::memcpy(&n, from + VertexLayout::NormalOffset, sizeof(n));
			std::memcpy(&uv, from + VertexLayout::TexcoordOffset(kFlags), sizeof(uv));
			XMStoreFloat3(&p, XMVector3TransformCoord(XMLoadFloat3(&p), m));
			XMStoreFloat3(&n, XMVector3Normalize(XMVector3TransformNormal(XMLoadFloat3(&n), ofNormals)));
			AppendVertex(copies.vertices, p, n, uv);
		}
		for (const uint32_t index : indices) copies.indices.push_back(base + index);
		groups.insert(groups.end(), indices.size() / 3u, static_cast<int32_t>(i % 5u));
		placements.push_back({ .mesh = &meshes[i % 2u], .toSource = t, .group = static_cast<int32_t>(i % 5u) });
	}
	VoxelSourceTriangleBVH placed, copied;
	placed.Build(std::move(placements));
	copied.Build(&copies.vertices, VertexLayout::VertexSize(kFlags), &copies.indices, nullptr, 0u, &groups);
	const auto cellsOf = [](const VoxelSourceTriangleBVH& source) {
		VoxelizeTrianglesInput input{};
		input.source = &source;
		input.voxelWidth = 1.0f;
		input.resolution = kSize;
		input.thin = false;
		std::map<std::array<uint32_t, 4>, VoxelCell> cells;
		for (const VoxelCell& cell : VoxelizeTrianglesDetailed(input).renderPayload.activeCells) cells[{ static_cast<uint32_t>(cell.refinedGroup), cell.x, cell.y, cell.z }] = cell;
		return cells;
	};
	const auto cells = cellsOf(placed), others = cellsOf(copied);
	uint32_t differ = 0u, turned = 0u;
	for (const auto& [at, cell] : others) {
		const auto found = cells.find(at);
		if (found == cells.end() || found->second.met != cell.met) {
			++differ;
			continue;
		}
		const auto a = sggx::DecodeAxialSGGX(cell.sggxAxisAndSigmas), b = sggx::DecodeAxialSGGX(found->second.sggxAxisAndSigmas);
		turned += std::abs(a.xx - b.xx) + std::abs(a.yy - b.yy) + std::abs(a.zz - b.zz) + std::abs(a.xy - b.xy) > 0.1f ? 1u : 0u;
	}
	std::printf("%zu cells of placements, %zu of copies; %u differ, %u by their normals alone\n", cells.size(), others.size(), differ, turned);
	if (others.size() < 3000u) return Broken("enough cells");
	// A ray may pass the edge of a triangle on either side.
	return differ * 200u < others.size() && turned * 200u < others.size() && cells.size() < others.size() + others.size() / 200u ? kPass : kBug;
}

// The same cells on any number of threads.
int Threads()
{
	struct Runner final : ITaskRunner {
		uint32_t threads = 1u;
		void ParallelFor(std::string_view, size_t count, const std::function<void(size_t)>& body) override
		{
			std::atomic<size_t> next{ 0u };
			std::vector<std::thread> others;
			const auto all = static_cast<uint32_t>((std::min)(size_t{ threads }, count));
			std::atomic<uint32_t> here{ 0u };
			const auto work = [&] {
				for (++here; here < all;) std::this_thread::yield(); // or the first one is done before the others are there
				for (size_t i; (i = next++) < count; std::this_thread::yield()) body(i);
			};
			for (uint32_t t = 1u; t < all; ++t) others.emplace_back(work);
			work();
			for (std::thread& other : others) other.join();
		}
	} runner;
	Chance chance;
	Mesh mesh;
	mesh.Post({ 32.3f, 32.0f, 32.3f }, { 0.0f, 1.0f, 0.0f }, 9.5f, 64.0f, 24u);
	for (uint32_t leaf = 0u; leaf < 60000u; ++leaf) {
		sggx::Float3 u, v;
		sggx::BuildFallbackBasis(chance.Direction(), u, v);
		mesh.Quad({ chance(1.0f, 63.0f), chance(1.0f, 63.0f), chance(1.0f, 63.0f) }, u, v);
	}
	std::vector<std::array<uint32_t, 5>> first;
	bool same = true;
	for (const uint32_t threads : { 0u, 1u, 3u, 8u, 8u, 8u, 8u }) { // 0: none installed; more than once, as threads do not always meet
		runner.threads = threads;
		SetTaskRunner(threads == 0u ? nullptr : &runner);
		std::vector<std::array<uint32_t, 5>> cells;
		for (const VoxelCell& cell : LevelOf(mesh, 64u).renderPayload.activeCells) cells.push_back({ cell.x, cell.y, cell.z, std::bit_cast<uint32_t>(cell.opacity), std::bit_cast<uint32_t>(cell.uv.x) });
		if (first.empty()) first = cells;
		same &= cells == first;
	}
	SetTaskRunner(nullptr);
	std::printf("%zu cells, %s on any number of threads\n", first.size(), same ? "the same" : "NOT the same");
	if (first.size() < 1000u) return Broken("enough cells");
	return same ? kPass : kBug;
}

// A level may have so many cells, and those that only close a surface do not count: unless they take cubes, or more than half the limit on top.
int CellLimit()
{
	// A sheet across y whose cells block every ray along it, and so much along the others that the coverage is as given.
	const auto thinned = [](uint32_t size, uint32_t apart, float coverage, VoxelsDue& due) {
		std::vector<VoxelCell> cells;
		for (uint32_t x = 0u; x < size; ++x) for (uint32_t z = 0u; z < size; ++z) {
			VoxelCell cell{};
			cell.x = x * apart, cell.z = z * apart, cell.refinedGroup = 0, cell.opacity = coverage;
			cell.met[1] = 0xFFFFu;
			cells.push_back(cell);
		}
		due = CountVoxelsDue(cells);
		ThinByCubes(cells, 4u, false);
		return cells;
	};
	VoxelsDue due;
	const std::vector<VoxelCell> wall = thinned(40u, 1u, 0.7f, due);
	std::printf("wall: %zu cells in place of %u\n", wall.size(), due.cells);
	if (wall.size() != 1600u || due.cells < 740u || due.cells > 750u) return Broken("a wall stays whole, and is due less");
	if (VoxelsFit(wall, due, static_cast<float>(due.cells) - 1.0f)) return kBug; // what is due counts
	if (VoxelsFit(wall, due, 1000.0f) || !VoxelsFit(wall, due, 1100.0f)) return kBug;
	// Cells far from each other: every one is a cube, and only the half of them is due.
	const std::vector<VoxelCell> apart = thinned(40u, 8u, 0.7f, due);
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

// No merge that pays is passed over. Once one node stands for all, the next widths are traced here as well, all of it at each, and what the builder made has to
// be what pays by that. The builder looks at coarser voxels first to save rays, which at last are larger than the whole: of those it must not conclude anything.
int NoneMissed()
{
	constexpr uint32_t kItems = 12u, kMaterials = 4u;
	uint32_t made = 0u, refused = 0u, wrong = 0u, scenes = 0u;
	for (uint32_t seed = 1u; seed <= 6u; ++seed) {
		std::mt19937 random(seed);
		std::uniform_real_distribution<float> chance(-1.0f, 1.0f);
		std::vector<ClusterLODMergeGeometry> geometries(kMaterials);
		for (ClusterLODMergeGeometry& clump : geometries) {
			clump.error = 0.05f;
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
		std::array<std::vector<std::byte>, kMaterials> vertices;
		std::array<std::vector<uint32_t>, kMaterials> indices;
		for (uint32_t i = 0u; i < kItems; ++i) {
			const uint32_t material = i % kMaterials;
			ClusterLODMergeItem& item = items[i];
			item.geometry = item.voxelGeometry = item.materialBase = material;
			item.partLodSphere = { 0.0f, 0.0f, 0.0f, 2.0f };
			const DirectX::XMMATRIX to = DirectX::XMMatrixTranslation(2.0f * chance(random), 4.0f * chance(random), 2.0f * chance(random));
			DirectX::XMStoreFloat4x4(&item.partToHierarchy, to);
			const auto base = static_cast<uint32_t>(vertices[material].size() / sizeof(DirectX::XMFLOAT3));
			for (const DirectX::XMFLOAT3& position : geometries[material].positions) {
				DirectX::XMFLOAT3 at;
				DirectX::XMStoreFloat3(&at, DirectX::XMVector3TransformCoord(DirectX::XMLoadFloat3(&position), to));
				const auto bytes = std::as_bytes(std::span(&at, 1u));
				vertices[material].insert(vertices[material].end(), bytes.begin(), bytes.end());
			}
			for (const uint32_t index : geometries[material].indices) indices[material].push_back(base + index);
		}
		std::array<VoxelSourceTriangleBVH, kMaterials> triangles;
		for (uint32_t m = 0u; m < kMaterials; ++m) {
			triangles[m].Build(&vertices[m], sizeof(DirectX::XMFLOAT3), &indices[m]);
			if (!triangles[m].IsValid()) return Broken("rays for the triangles of a material");
		}
		ClusterLODMergeSettings settings;
		settings.assembly = true;
		settings.materialSlotCount = kMaterials;
		settings.voxelMergeBytes = 1e6f; // only what is drawn decides
		std::vector<ClusterLODMergeVoxelLevel> levels;
		settings.voxelLevels = &levels;
		ClusterLODMergeStats stats{};
		(void)BuildClusterLODMergeHierarchy(geometries, items, settings, &stats);
		std::ranges::sort(levels, {}, &ClusterLODMergeVoxelLevel::width);

		struct Drawn
		{
			double cubes = 0.0, clusters = 0.0;
		};
		const auto trace = [&](float width) {
			std::array<clod_detail::MergeVoxelization, kMaterials> voxels;
			std::vector<clod_detail::MergeVoxelization*> together;
			for (uint32_t m = 0u; m < kMaterials; ++m) {
				if (clod_detail::VoxelizeMergeTriangles(triangles[m], width, settings.voxelRaysPerCell, nullptr, voxels[m])) together.push_back(&voxels[m]);
			}
			clod_detail::DrawPlacesOnce(together);
			Drawn drawn;
			for (clod_detail::MergeVoxelization* const of : together) {
				if (of->cubes == 0u) continue;
				drawn.cubes += of->cubes;
				drawn.clusters += clod_detail::MeasureMergeVoxels(*of, settings.nodeBoneLimit).clusters;
			}
			return drawn;
		};
		// VoxelMergePays for a node over one other: each material is a cluster and a leaf here.
		const auto pays = [&](const Drawn& child, const Drawn& node) {
			const double fewer = child.clusters - node.clusters;
			const double gone = (std::max)(fewer, 0.0) * (settings.voxelClusterCost + settings.voxelLeafCost), more = (std::max)(-fewer, 0.0) * (settings.voxelClusterCost + settings.voxelLeafCost);
			const double before = child.cubes + gone, after = node.cubes + more;
			return after * settings.voxelMergeGain <= before && before - after >= (settings.voxelMergeGain - 1.0) * settings.voxelClusterCost;
		};
		Drawn top;
		for (const ClusterLODMergeVoxelLevel& level : levels) {
			if (top.cubes > 0.0) {
				const Drawn now = trace(level.width);
				const bool right = now.cubes > 0.0 && pays(top, now);
				(right ? made : refused) += 1u;
				if (right != (level.nodes == 1u)) {
					++wrong;
					std::printf("seed %u, width %.3f: %.0f cubes in %.0f clusters over %.0f in %.0f %s, but the builder %s\n", seed, level.width, now.cubes, now.clusters, top.cubes, top.clusters,
						right ? "pay" : "do not pay", level.nodes == 1u ? "made them" : "did not make them");
				}
			}
			// From where a material is a cluster, its leaves are as many.
			if (level.nodes == 1u && (top.cubes > 0.0 || (level.entities == level.regions || level.regions == 1u)) && level.clusters <= kMaterials) {
				if (top.cubes == 0.0) ++scenes;
				top = { static_cast<double>(level.cubes), static_cast<double>(level.clusters) };
			}
		}
	}
	std::printf("%u scenes, %u widths that pay, %u that do not, %u wrong\n", scenes, made, refused, wrong);
	if (scenes < 6u || made < 12u || refused < 12u) return Broken("nodes over all of each scene");
	return wrong == 0u ? kPass : kBug;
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
		{ "LooseLeaves", &LooseLeaves },
		{ "CutOutWall", &CutOutWall },
		{ "Placed", &Placed },
		{ "Threads", &Threads },
		{ "CellLimit", &CellLimit },
		{ "PlacesOnce", &PlacesOnce },
		{ "CoarseLevels", &CoarseLevels },
		{ "NoneMissed", &NoneMissed },
		{ "OldVoxels", &OldVoxels },
	};
	const std::string name = argc == 2 ? argv[1] : "";
	const auto finding = std::find_if(std::begin(kFindings), std::end(kFindings), [&](const Finding& f) { return name == f.name; });
	if (finding == std::end(kFindings)) {
		std::printf("usage: clodvox6_findings <F1|F4|F5|CutOut|PageRoom|Thinning|ClosedWalls|LooseLeaves|CutOutWall|Placed|Threads|CellLimit|PlacesOnce|CoarseLevels|NoneMissed|OldVoxels>\n");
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
