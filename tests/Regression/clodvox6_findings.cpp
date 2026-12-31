// Review 2026-12-26, round 6, area clodvox: one check per CPU finding (build/handoff_2026-12-26_review/round6/clodvox.md).
//
//   clodvox6_findings <F1|F4|F5|CutOut|PageRoom>
//
// Every check runs a control that works today first. Exit code: 0 pass, 1 the bug is there, 2 a control or the setup failed.
// CPU only, nothing is saved. Without a task runner installed, CLod's loops run on the calling thread.

#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>

#include "Build/ClusterLODBuildState.h"
#include "Build/ClusterLODVoxelPacking.h"

#include <DirectXMath.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iterator>
#include <random>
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
// F1: a coarser voxel level covers about the area of the level it replaces. The builder keeps ceil(sum of the cells' traced
// coverage) cells, so occupied cells * width^2 estimates the geometry's projected area, which no level changes.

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
	};
	const std::string name = argc == 2 ? argv[1] : "";
	const auto finding = std::find_if(std::begin(kFindings), std::end(kFindings), [&](const Finding& f) { return name == f.name; });
	if (finding == std::end(kFindings)) {
		std::printf("usage: clodvox6_findings <F1|F4|F5|CutOut|PageRoom>\n");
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
