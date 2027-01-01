#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include "Build/ClusterLODVoxelPacking.h"
#include "Build/ClusterLODPagePackingTelemetry.h"
#include "Build/ClusterLODBuildState.h"
#include "Build/ClusterLODVoxelFallback.h"
#include "Build/ClusterLODHierarchy.h"
#include "Build/ClusterLODMergeSkinning.h"
#include "Build/ClusterLODSkinningSidecar.h"

#include <limits>
#include <tuple>
#include <set>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <span>
#include <utility>
#include <bit>
#include <cmath>
#include <array>
#include <functional>
#include <cstring>
#include <iterator>
#include <mutex>
#include <atomic>
#include <cassert>
#include <stdexcept>
#include <numeric>
#include <optional>
#include <span>
#include <chrono>
#include <string>
#include <format>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/CLodBuildHost.h>
#include <condition_variable>
#include <exception>
#include <memory>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>
#include <meshoptimizer.h>

#include <ORGClusterLOD/clodPageFormat.h>

#include "Build/ClusterLODBuildState.h"
#include "Build/ClusterLODVoxelFallback.h"
#include "Build/ClusterLODHierarchy.h"
#include "Build/ClusterLODSkinningSidecar.h"

namespace org::clod {

using namespace clod_detail;

namespace clod_detail
{
	VoxelCoverageMaterialSampler VoxelCoverageSamplerAt(const VoxelCoverageMaterial& material, size_t uvOffset)
	{
		return [sampler = material.sampler, keep = material.voxelsKeepUvSet, uvOffset](const VoxelCoverageHit& hit) {
			VoxelCoverageHit moved = hit;
			moved.uv = {};
			for (uint32_t corner = 0; corner < 3u; ++corner)
			{
				DirectX::XMFLOAT2& uv = moved.triangleUvs[corner];
				std::memcpy(&uv, hit.vertices[corner] + uvOffset, sizeof(uv));
				moved.uv.x += uv.x * hit.barycentrics[corner];
				moved.uv.y += uv.y * hit.barycentrics[corner];
			}
			VoxelCoverageMaterialSample sample = sampler(moved);
			if (keep)
			{
				sample.overrideUv = true;
				sample.uv = moved.uv;
			}
			return sample;
		};
	}

	// Gives the cells of each cube its heaviest bone, those that this moves too far their own heaviest, and so on; then the cubes of a block of 4 x 4 x 4
	// the same way, so that a cluster has few bones to list. ClusterLODMergeSettings::voxelBoneStray.
	static void ShareBones(VoxelGroupPayload& payload, const MergeSkeleton& skeleton, float boneStray)
	{
		std::vector<uint32_t> own;
		for (const VoxelCell& cell : payload.activeCells) own.push_back(cell.dominantBoneIndex);
		const auto joint = [](uint32_t bone) { return bone == CLOD_VOXEL_STATIC_BONE_INDEX ? MergeSkeleton::kNoJoint : CLodJointNameJoint({ bone }); };
		const float width = payload.voxelWidth;
		const auto strays = [&](uint32_t c, uint32_t bone) {
			if (own[c] == bone) return false;
			const VoxelCell& cell = payload.activeCells[c];
			const DirectX::XMFLOAT3 center(payload.aabbMin.x + (static_cast<float>(cell.x) + 0.5f) * width,
				payload.aabbMin.y + (static_cast<float>(cell.y) + 0.5f) * width, payload.aabbMin.z + (static_cast<float>(cell.z) + 0.5f) * width);
			return skeleton.Stray(center, joint(own[c]), joint(bone)) > boneStray * width;
		};
		// Cells that follow one bone together: one each at first, then those of a cube.
		std::vector<std::vector<uint32_t>> units(payload.activeCells.size());
		for (uint32_t c = 0; c < units.size(); ++c) units[c] = { c };
		for (const uint32_t side : { 4u, 16u })
		{
			std::map<std::array<uint32_t, 4>, std::vector<std::vector<uint32_t>>> blocks; // by refined group and place
			for (std::vector<uint32_t>& unit : units)
			{
				const VoxelCell& cell = payload.activeCells[unit.front()];
				blocks[{ static_cast<uint32_t>(cell.refinedGroup), cell.x / side, cell.y / side, cell.z / side }].push_back(std::move(unit));
			}
			units.clear();
			for (auto& [place, left] : blocks)
			{
				while (!left.empty())
				{
					std::map<uint32_t, float> weights;
					for (const std::vector<uint32_t>& unit : left) for (const uint32_t c : unit) weights[payload.activeCells[c].dominantBoneIndex] += payload.activeCells[c].opacity;
					const uint32_t bone = std::ranges::max_element(weights, {}, [](const auto& entry) { return entry.second; })->first;
					std::map<std::array<uint32_t, 3>, std::vector<uint32_t>> cubes; // what follows it now
					std::erase_if(left, [&](const std::vector<uint32_t>& unit) {
						const VoxelCell& first = payload.activeCells[unit.front()];
						if (first.dominantBoneIndex != bone && std::ranges::any_of(unit, [&](uint32_t c) { return strays(c, bone); })) return false;
						std::vector<uint32_t>& cube = cubes[{ first.x / 4u, first.y / 4u, first.z / 4u }];
						cube.insert(cube.end(), unit.begin(), unit.end());
						return true;
					});
					for (auto& [at, cells] : cubes)
					{
						for (const uint32_t c : cells) payload.activeCells[c].dominantBoneIndex = bone;
						units.push_back(std::move(cells));
					}
				}
			}
		}
	}

	static uint32_t CountMergeCubes(const VoxelGroupPayload& payload)
	{
		std::set<std::tuple<int32_t, uint32_t, uint32_t, uint32_t, uint32_t>> cubes;
		for (const VoxelCell& cell : payload.activeCells) cubes.emplace(cell.refinedGroup, cell.x / 4u, cell.y / 4u, cell.z / 4u, cell.dominantBoneIndex);
		return static_cast<uint32_t>(cubes.size());
	}

	void DrawPlacesOnce(std::span<MergeVoxelization* const> materials)
	{
		ZoneScopedN("ClusterLODUtilities::DrawPlacesOnce");
		if (materials.size() < 2u) return;
		// Each has a grid of its own on the lattice they share. Its first cell, counted from the lowest one of them all.
		std::vector<std::array<uint32_t, 3>> first(materials.size());
		for (uint32_t axis = 0; axis < 3u; ++axis)
		{
			const auto origin = [&](const MergeVoxelization* of) {
				const DirectX::XMFLOAT3& at = of->payload.aabbMin;
				return std::llround((axis == 0u ? at.x : axis == 1u ? at.y : at.z) / of->payload.voxelWidth);
			};
			long long lowest = std::numeric_limits<long long>::max();
			for (const MergeVoxelization* of : materials) lowest = std::min(lowest, origin(of));
			for (size_t m = 0; m < materials.size(); ++m) first[m][axis] = static_cast<uint32_t>(origin(materials[m]) - lowest);
		}
		// By refined group, which is replaced alone, and cube: who keeps each of its places.
		using Place = std::array<uint32_t, 3>;
		std::map<std::pair<int32_t, Place>, std::map<Place, std::vector<uint32_t>>> cubes;
		for (uint32_t m = 0; m < materials.size(); ++m)
		{
			for (const VoxelCell& cell : materials[m]->payload.activeCells)
			{
				const Place at{ cell.x + first[m][0], cell.y + first[m][1], cell.z + first[m][2] };
				cubes[{ cell.refinedGroup, { at[0] / 4u, at[1] / 4u, at[2] / 4u } }][at].push_back(m);
			}
		}
		// Each is owed as many places of a cube as its cells are of all the cells there.
		constexpr double kMostCarried = 4.0;
		std::vector<std::set<std::pair<int32_t, Place>>> loses(materials.size());
		std::vector<double> owed(materials.size());
		const std::pair<int32_t, Place>* before = nullptr;
		for (const auto& [cube, places] : cubes)
		{
			if (before != nullptr && before->first != cube.first) std::ranges::fill(owed, 0.0);
			before = &cube;
			size_t cells = 0;
			for (const auto& [at, keepers] : places) cells += keepers.size();
			const double share = static_cast<double>(places.size()) / static_cast<double>(cells);
			for (const auto& [at, keepers] : places) for (const uint32_t m : keepers) owed[m] += share;
			for (const auto& [at, keepers] : places) if (keepers.size() == 1u) owed[keepers.front()] -= 1.0;
			for (const auto& [at, keepers] : places)
			{
				if (keepers.size() == 1u) continue;
				const uint32_t gets = *std::ranges::max_element(keepers, {}, [&](uint32_t m) { return owed[m]; });
				owed[gets] -= 1.0;
				for (const uint32_t m : keepers) if (m != gets) loses[m].insert({ cube.first, at });
			}
			for (double& of : owed) of = std::clamp(of, -kMostCarried, kMostCarried);
		}
		for (uint32_t m = 0; m < materials.size(); ++m)
		{
			if (loses[m].empty()) continue;
			std::erase_if(materials[m]->payload.activeCells, [&](const VoxelCell& cell) {
				return loses[m].contains({ cell.refinedGroup, { cell.x + first[m][0], cell.y + first[m][1], cell.z + first[m][2] } });
			});
			materials[m]->cubes = CountMergeCubes(materials[m]->payload);
		}
	}

	bool VoxelizeMergeTriangles(
		const std::vector<std::byte>& vertices,
		size_t vertexStrideBytes,
		const std::vector<uint32_t>& indices,
		float voxelWidth,
		uint32_t raysPerCell,
		const std::vector<std::byte>* skinningVertices,
		const VoxelCoverageMaterialSampler* coverageMaterialSampler,
		MergeVoxelCoverage& coverage,
		MergeVoxelization& out,
		std::span<const int32_t> refinedGroups,
		const MergeSkeleton* skeleton,
		float boneStray,
		uint32_t cellsPerCube)
	{
		ZoneScopedN("ClusterLODUtilities::VoxelizeMergeTriangles");
		out = {};
		const size_t vertexCount = vertexStrideBytes != 0u ? vertices.size() / vertexStrideBytes : 0u;
		if (vertexCount == 0u || indices.empty() || !(voxelWidth > 0.0f) || !std::isfinite(voxelWidth))
		{
			return false;
		}
		DirectX::XMFLOAT3 aabbMin(std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max());
		DirectX::XMFLOAT3 aabbMax(std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest());
		for (const uint32_t index : indices)
		{
			if (index >= vertexCount) return false;
			const DirectX::XMFLOAT3 position = ReadGroupVertexPosition(vertices, vertexStrideBytes, index);
			aabbMin = DirectX::XMFLOAT3(std::min(aabbMin.x, position.x), std::min(aabbMin.y, position.y), std::min(aabbMin.z, position.z));
			aabbMax = DirectX::XMFLOAT3(std::max(aabbMax.x, position.x), std::max(aabbMax.y, position.y), std::max(aabbMax.z, position.z));
		}
		// A cubic grid of whole cubes on the lattice of this width through the origin, so that the cubes of all nodes and materials line up.
		// Runtime cube placement needs one scalar width.
		const float cubeWidth = 4.0f * voxelWidth;
		const auto onLattice = [&](float p) { return std::floor(p / cubeWidth) * cubeWidth; };
		const DirectX::XMFLOAT3 gridMin(onLattice(aabbMin.x), onLattice(aabbMin.y), onLattice(aabbMin.z));
		const float longest = std::max({ aabbMax.x - gridMin.x, aabbMax.y - gridMin.y, aabbMax.z - gridMin.z });
		if (longest / voxelWidth > static_cast<float>(CLOD_VOXEL_MAX_GRID_RESOLUTION - 4u))
		{
			return false;
		}
		const uint32_t resolution = 4u * (static_cast<uint32_t>(std::floor(longest / cubeWidth)) + 1u);
		const float extent = static_cast<float>(resolution) * voxelWidth;
		const DirectX::XMFLOAT3 gridMax(gridMin.x + extent, gridMin.y + extent, gridMin.z + extent);

		// AppendMergeVoxelGroup names the real refined groups.
		if (coverage.refinedGroups.empty())
		{
			if (refinedGroups.empty()) coverage.refinedGroups.assign(indices.size() / 3u, 0);
			else coverage.refinedGroups.assign(refinedGroups.begin(), refinedGroups.end());
			coverage.triangles.Build(&vertices, vertexStrideBytes, &indices, skinningVertices, skinningVertices ? sizeof(MergeSkinVertex) : 0u, &coverage.refinedGroups, true,
				true, coverage.firstTriangles);
		}
		VoxelizeTrianglesInput input{};
		input.vertices = &vertices;
		input.vertexStrideBytes = vertexStrideBytes;
		input.triangleIndices = &indices;
		input.triangleRefinedGroupIds = &coverage.refinedGroups;
		input.skinningVertices = skinningVertices;
		input.skinningVertexStrideBytes = skinningVertices ? sizeof(MergeSkinVertex) : 0u;
		input.doubleSidedTriangles = true;
		input.coverageSourceTriangles = coverage.triangles.IsValid() ? &coverage.triangles : nullptr;
		input.coverageMaterialSampler = coverageMaterialSampler;
		input.aabbMin = gridMin;
		input.aabbMax = gridMax;
		input.voxelWidth = voxelWidth;
		input.resolution = resolution;
		input.raysPerCell = std::max(1u, raysPerCell);
		input.emitSourcePayload = false;
		input.cellsPerCube = 0u; // thinned below, when the cubes have their bones
		VoxelizeTrianglesResult result = VoxelizeTrianglesDetailed(input);
		if (result.renderPayload.activeCells.empty())
		{
			return false;
		}
		if (skeleton != nullptr && boneStray > 0.0f) ShareBones(result.renderPayload, *skeleton, boneStray);
		ThinByCubes(result.renderPayload.activeCells, cellsPerCube, true);
		out.cubes = CountMergeCubes(result.renderPayload);
		out.payload = std::move(result.renderPayload);
		return out.cubes != 0u;
	}

	static PackedVoxelGroupBuildResult PackMergeCubes(const MergeVoxelization& voxels, uint32_t nodeBoneLimit, uint32_t firstCube = 0u, uint32_t firstAttribute = 0u)
	{
		PackVoxelGroupInput packInput{};
		packInput.payload = &voxels.payload;
		packInput.voxelError = ComputeVoxelRepresentationError(voxels.payload.voxelWidth);
		packInput.dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
		packInput.cubePerBone = true;
		packInput.cubesAlongCurve = true;
		packInput.firstCube = firstCube;
		packInput.firstAttribute = firstAttribute;
		PackedVoxelGroupBuildResult packed = PackVoxelGroupToCubes(packInput);
		BuildVoxelClustersFromCubes(packed, CLOD_VOXEL_MAX_CUBES_PER_CLUSTER, std::clamp(nodeBoneLimit, 1u, CLOD_NODE_BONE_LIMIT_HARD_MAX));
		return packed;
	}

	std::vector<MergeVoxelization> SplitMergeVoxels(MergeVoxelization&& voxels, uint32_t maxClusters, uint32_t nodeBoneLimit)
	{
		std::vector<MergeVoxelization> pieces;
		const PackedVoxelGroupBuildResult packed = PackMergeCubes(voxels, nodeBoneLimit);
		const size_t clusters = packed.clusterRecords.size();
		if (clusters <= maxClusters)
		{
			pieces.push_back(std::move(voxels));
			return pieces;
		}
		// Whole clusters stay together, so a cube's cells do too.
		const size_t count = (clusters + maxClusters - 1u) / maxClusters;
		std::map<std::tuple<int32_t, uint32_t, uint32_t>, size_t> pieceOf; // by a cube's refined group, place and bone
		for (size_t c = 0; c < clusters; ++c)
		{
			const CLodVoxelClusterRecord& cluster = packed.clusterRecords[c];
			for (uint32_t i = cluster.firstCube; i < cluster.firstCube + cluster.cubeCount; ++i)
			{
				const CLodVoxelCubeRecord& cube = packed.cubeRecords[i];
				pieceOf[{ cube.refinedGroup, cube.cubeCoord, cube.dominantBoneIndex }] = c * count / clusters;
			}
		}
		pieces.resize(count);
		for (MergeVoxelization& piece : pieces)
		{
			piece.payload.resolution = voxels.payload.resolution;
			piece.payload.aabbMin = voxels.payload.aabbMin;
			piece.payload.aabbMax = voxels.payload.aabbMax;
			piece.payload.voxelWidth = voxels.payload.voxelWidth;
			piece.payload.uvDensity = voxels.payload.uvDensity;
		}
		for (const VoxelCell& cell : voxels.payload.activeCells)
		{
			const uint32_t place = (cell.x / 4u) | ((cell.y / 4u) << 10u) | ((cell.z / 4u) << 20u);
			pieces[pieceOf.at({ cell.refinedGroup, place, cell.dominantBoneIndex })].payload.activeCells.push_back(cell);
		}
		for (const auto& [cube, piece] : pieceOf) ++pieces[piece].cubes;
		return pieces;
	}

	// The voxelization as a group's cubes, clusters, segments and pages, with the packed records numbered from the given ones on.
	static PackedVoxelGroupBuildResult PackMergeVoxels(const MergeVoxelization& voxels, std::span<const int32_t> refinedGroups, uint32_t nodeBoneLimit,
		uint32_t firstCluster, uint32_t firstCube, uint32_t firstAttribute, MergeGroupOutput& out)
	{
		const float voxelError = ComputeVoxelRepresentationError(voxels.payload.voxelWidth);
		PackedVoxelGroupBuildResult packed = PackMergeCubes(voxels, nodeBoneLimit, firstCube, firstAttribute);
		packed.metadata.firstCluster = firstCluster;
		for (CLodVoxelCubeRecord& cube : packed.cubeRecords) cube.refinedGroup = refinedGroups[static_cast<size_t>(cube.refinedGroup)];
		for (CLodVoxelClusterRecord& cluster : packed.clusterRecords) cluster.refinedGroup = refinedGroups[static_cast<size_t>(cluster.refinedGroup)];

		SplitVoxelClustersIntoPageSegments(packed, out.segments, out.segmentBounds, nodeBoneLimit);
		out.pageBlobs = BuildVoxelGroupPageBlobs(
			out.segments, packed.clusterRecords, packed.cubeRecords, packed.attributeSamples, firstAttribute, nodeBoneLimit);
		out.group.flags = CLOD_GROUP_FLAG_IS_VOXEL;
		out.group.segmentCount = static_cast<uint32_t>(out.segments.size());
		out.group.pageCount = static_cast<uint32_t>(out.pageBlobs.size());
		out.group.representationError = voxelError;
		for (const ClusterLODGroupSegment& segment : out.segments)
		{
			out.group.terminalSegmentCount += segment.refinedGroup < 0 ? 1u : 0u;
		}
		return packed;
	}

	// Packed with the refined groups under the names they have in the cells.
	static PackedVoxelGroupBuildResult PackMergeVoxelsAlone(const MergeVoxelization& voxels, uint32_t nodeBoneLimit, MergeGroupOutput& out)
	{
		std::vector<int32_t> refinedGroups{ 0 };
		for (const VoxelCell& cell : voxels.payload.activeCells)
		{
			while (cell.refinedGroup >= static_cast<int32_t>(refinedGroups.size())) refinedGroups.push_back(static_cast<int32_t>(refinedGroups.size()));
		}
		return PackMergeVoxels(voxels, refinedGroups, nodeBoneLimit, 0u, 0u, 0u, out);
	}

	MergeVoxelCost MeasureMergeVoxels(const MergeVoxelization& voxels, uint32_t nodeBoneLimit)
	{
		MergeGroupOutput out{};
		MergeVoxelCost cost;
		const PackedVoxelGroupBuildResult packed = PackMergeVoxelsAlone(voxels, nodeBoneLimit, out);
		const std::vector<CLodVoxelClusterRecord>& clusters = packed.clusterRecords;
		const auto bones = [&](const CLodVoxelClusterRecord& cluster) {
			std::set<uint32_t> named;
			for (uint32_t c = 0; c < cluster.cubeCount; ++c) named.insert(packed.cubeRecords[cluster.firstCube + c].dominantBoneIndex);
			named.erase(CLOD_VOXEL_STATIC_BONE_INDEX);
			return named.size();
		};
		cost.clusters = static_cast<uint32_t>(clusters.size());
		for (size_t c = 0; c + 1u < clusters.size(); ++c)
		{
			cost.clustersAtBoneLimit += clusters[c].refinedGroup == clusters[c + 1u].refinedGroup && clusters[c].cubeCount < CLOD_VOXEL_MAX_CUBES_PER_CLUSTER && bones(clusters[c]) >= nodeBoneLimit ? 1u : 0u;
		}
		std::set<int32_t> refined;
		for (const ClusterLODGroupSegment& segment : out.segments) refined.insert(segment.refinedGroup);
		cost.leaves = static_cast<uint32_t>(refined.size());
		for (const auto& page : out.pageBlobs) cost.bytes += page.size();
		return cost;
	}

	uint64_t MergeVoxelGroupBytes(const MergeVoxelization& voxels, uint32_t nodeBoneLimit)
	{
		MergeGroupOutput out{};
		(void)PackMergeVoxelsAlone(voxels, nodeBoneLimit, out);
		if (out.pageBlobs.size() != 1u) return CLOD_PAGE_SIZE;
		return out.pageBlobs[0].size() + out.segments.size() * size_t{ sizeof(CLodPageRun) + kMaxLinkRecords * sizeof(CLodLink) + CLOD_PAGE_SECTION_UNIT };
	}

	MergeGroupOutput AppendMergeVoxelGroup(ClusterLODBuildState& state, const MergeVoxelization& voxels, uint32_t groupIndex, std::span<const int32_t> refinedGroups, uint32_t nodeBoneLimit)
	{
		ZoneScopedN("ClusterLODUtilities::AppendMergeVoxelGroup");
		VoxelGroupMapping& mapping = state.voxelGroupMapping;
		MergeGroupOutput out{};
		const PackedVoxelGroupBuildResult packed = PackMergeVoxels(voxels, refinedGroups, nodeBoneLimit, static_cast<uint32_t>(mapping.packedClusterRecords.size()),
			static_cast<uint32_t>(mapping.packedCubeRecords.size()), static_cast<uint32_t>(mapping.packedAttributeSamples.size()), out);

		const uint32_t metadataIndex = static_cast<uint32_t>(mapping.packedGroupMetadata.size());
		mapping.packedGroupMetadata.push_back(packed.metadata);
		mapping.packedClusterRecords.insert(mapping.packedClusterRecords.end(), packed.clusterRecords.begin(), packed.clusterRecords.end());
		mapping.packedCubeRecords.insert(mapping.packedCubeRecords.end(), packed.cubeRecords.begin(), packed.cubeRecords.end());
		mapping.packedAttributeSamples.insert(mapping.packedAttributeSamples.end(), packed.attributeSamples.begin(), packed.attributeSamples.end());
		mapping.groupToPayloadIndex.resize(std::max<size_t>(mapping.groupToPayloadIndex.size(), groupIndex + 1u), -1);
		mapping.groupToPackedMetadataIndex.resize(std::max<size_t>(mapping.groupToPackedMetadataIndex.size(), groupIndex + 1u), -1);
		mapping.groupToPackedMetadataIndex[groupIndex] = static_cast<int32_t>(metadataIndex);
		return out;
	}
}

ClusterLODPrebuildArtifacts BuildVoxelOnlyClusterLODArtifactsFromGeometry(
	const std::vector<std::byte>& vertices,
	unsigned int vertexSize,
	const std::vector<uint32_t>& indices,
	const ClusterLODBuilderSettings& settings,
	uint32_t maxCubesPerCluster)
{
	return BuildVoxelOnlyClusterLODArtifactsFromGeometry(
		vertices,
		vertexSize,
		indices,
		settings,
		std::nullopt,
		maxCubesPerCluster);
}

ClusterLODPrebuildArtifacts BuildVoxelOnlyClusterLODArtifactsFromPayload(
	const VoxelGroupPayload& payload,
	const ClusterLODBuilderSettings& settings,
	uint32_t maxCubesPerCluster)
{
	ZoneScopedN("ClusterLODUtilities::BuildVoxelOnlyClusterLODArtifactsFromPayload");
	CLodCache::ThrowIfCacheOnly("BuildVoxelOnlyClusterLODArtifactsFromPayload");
	ClusterLODPrebuildArtifacts artifacts{};
	if (payload.activeCells.empty() || payload.resolution == 0u || !(payload.voxelWidth > 0.0f))
	{
		return artifacts;
	}

	const float voxelRepresentationError = ComputeVoxelRepresentationError(payload.voxelWidth);
	PackVoxelGroupInput packInput{};
	packInput.payload = &payload;
	packInput.voxelError = voxelRepresentationError;
	packInput.opacityThreshold = settings.voxelFallbackOpacityThreshold;
	packInput.dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
	PackedVoxelGroupBuildResult packed = PackVoxelGroupToCubes(packInput);
	BuildVoxelClustersFromCubes(packed, std::max(1u, maxCubesPerCluster));
	TracyPlot("CLOD.VoxelOnly.PayloadCells", static_cast<int64_t>(payload.activeCells.size()));
	if (packed.cubeRecords.empty() || packed.clusterRecords.empty())
	{
		return artifacts;
	}

	std::vector<ClusterLODGroupSegment> voxelSegments;
	std::vector<BoundingSphere> voxelSegmentBounds;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyPayload::BuildVoxelPages");
		SplitVoxelClustersIntoPageSegments(packed, voxelSegments, voxelSegmentBounds, settings.nodeBoneLimit);
	}
	std::vector<std::vector<std::byte>> voxelPageBlobs;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyPayload::BuildVoxelPageBlobs");
		voxelPageBlobs = BuildVoxelGroupPageBlobs(
			voxelSegments,
			packed.clusterRecords,
			packed.cubeRecords,
			packed.attributeSamples,
			0u,
			settings.nodeBoneLimit);
	}
	if (voxelSegments.empty() || voxelPageBlobs.empty())
	{
		return artifacts;
	}

	ClusterLODBuildState state{};
	ClusterLODGroup group{};
	const DirectX::XMFLOAT3 payloadMin = payload.aabbMin;
	const DirectX::XMFLOAT3 payloadMax = payload.aabbMax;
	const float centerX = 0.5f * (payloadMin.x + payloadMax.x);
	const float centerY = 0.5f * (payloadMin.y + payloadMax.y);
	const float centerZ = 0.5f * (payloadMin.z + payloadMax.z);
	const float dx = payloadMax.x - centerX;
	const float dy = payloadMax.y - centerY;
	const float dz = payloadMax.z - centerZ;
	group.bounds.center[0] = centerX;
	group.bounds.center[1] = centerY;
	group.bounds.center[2] = centerZ;
	group.bounds.radius = std::sqrt(dx * dx + dy * dy + dz * dz);
	group.bounds.error = std::numeric_limits<float>::max();
	group.depth = 0;
	group.firstSegment = 0u;
	group.segmentCount = static_cast<uint32_t>(voxelSegments.size());
	group.terminalSegmentCount = group.segmentCount;
	group.flags = CLOD_GROUP_FLAG_IS_VOXEL;
	group.pageCount = static_cast<uint32_t>(voxelPageBlobs.size());
	group.representationError = voxelRepresentationError;

	state.groups.push_back(group);
	state.segments = std::move(voxelSegments);
	state.segmentBounds = std::move(voxelSegmentBounds);
	state.groupChunks.resize(1);
	state.groupPageBlobs.resize(1);
	state.groupPageBlobs[0] = std::move(voxelPageBlobs);
	state.voxelGroupMapping.groupToPayloadIndex = { 0 };
	state.voxelGroupMapping.groupToPackedMetadataIndex = { 0 };
	state.voxelGroupMapping.payloads.push_back(payload);
	state.voxelGroupMapping.packedGroupMetadata.push_back(packed.metadata);
	state.voxelGroupMapping.packedClusterRecords = std::move(packed.clusterRecords);
	state.voxelGroupMapping.packedCubeRecords = std::move(packed.cubeRecords);
	state.voxelGroupMapping.packedAttributeSamples = std::move(packed.attributeSamples);

	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyPayload::BuildTraversalHierarchy");
		BuildClusterLODTraversalHierarchy(state, /*preferredNodeWidth=*/8u);
	}
	std::vector<ClusterLODNodeSkinningInfo> nodeSkinningInfos;
	std::vector<uint32_t> nodeBoneIndices;
	BuildNodeSkinningSidecar(state, settings.nodeBoneLimit, nodeSkinningInfos, nodeBoneIndices);

	std::vector<std::vector<std::byte>> meshPageBlobs;
	std::vector<uint32_t> groupPageReferences;
	std::vector<uint32_t> groupPageReferenceOffsets;
	uint32_t trianglePageCount = 0u;
	uint32_t voxelPageBase = 0u;
	uint32_t voxelPageCount = 0u;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyPayload::FinalizeMeshWidePagePacking");
		FinalizeMeshWidePagePacking(
			state,
			meshPageBlobs,
			groupPageReferences,
			groupPageReferenceOffsets,
			trianglePageCount,
			voxelPageBase,
			voxelPageCount);
	}

	artifacts.prebuiltData.groups = std::move(state.groups);
	artifacts.prebuiltData.segments = std::move(state.segments);
	artifacts.prebuiltData.segmentBounds = std::move(state.segmentBounds);
	artifacts.prebuiltData.objectBoundingSphere = BuildObjectBoundingSphereFromTopNode(state.nodes, state.topNode);
	artifacts.prebuiltData.groupChunks = std::move(state.groupChunks);
	artifacts.prebuiltData.groupPageReferences = std::move(groupPageReferences);
	artifacts.prebuiltData.groupPageReferenceOffsets = std::move(groupPageReferenceOffsets);
	artifacts.prebuiltData.trianglePageCount = trianglePageCount;
	artifacts.prebuiltData.voxelPageBase = voxelPageBase;
	artifacts.prebuiltData.voxelPageCount = voxelPageCount;
	artifacts.prebuiltData.nodes = std::move(state.nodes);
	artifacts.prebuiltData.nodeSkinningInfos = std::move(nodeSkinningInfos);
	artifacts.prebuiltData.nodeBoneIndices = std::move(nodeBoneIndices);
	artifacts.prebuiltData.nodeBoneLimit = std::clamp(settings.nodeBoneLimit, 1u, CLOD_NODE_BONE_LIMIT_HARD_MAX);
	artifacts.prebuiltData.maxDepth = state.maxDepth;
	artifacts.prebuiltData.maxTraversalDepth = state.maxTraversalDepth;
	AssignSingleRootPartRecord(artifacts.prebuiltData, state.topNode);
	artifacts.cacheBuildData.groupPageBlobs = std::move(state.groupPageBlobs);
	artifacts.cacheBuildData.voxelGroupMapping = std::move(state.voxelGroupMapping);
	artifacts.cacheBuildData.meshPageBlobs = std::move(meshPageBlobs);
	std::string representationError;
	if (!ValidateClusterLODPageRepresentations(
		artifacts.prebuiltData,
		&artifacts.cacheBuildData.meshPageBlobs,
		&representationError))
	{
		spdlog::error("ClusterLOD voxel page-representation validation failed: {}", representationError);
		throw std::runtime_error("ClusterLOD voxel page-representation validation failed: " + representationError);
	}
	EmitClusterLODPagePackingTelemetry(
		"voxel_payload",
		artifacts.prebuiltData,
		artifacts.cacheBuildData.meshPageBlobs);

	return artifacts;
}

ClusterLODPrebuildArtifacts BuildVoxelOnlyClusterLODArtifactsFromGeometry(
	const std::vector<std::byte>& vertices,
	unsigned int vertexSize,
	const std::vector<uint32_t>& indices,
	const ClusterLODBuilderSettings& settings,
	const std::optional<ClusterLODVoxelGridOverride>& gridOverride,
	uint32_t maxCubesPerCluster)
{
	ZoneScopedN("ClusterLODUtilities::BuildVoxelOnlyClusterLODArtifactsFromGeometry");
	CLodCache::ThrowIfCacheOnly("BuildVoxelOnlyClusterLODArtifactsFromGeometry");
	ClusterLODPrebuildArtifacts artifacts{};
	const size_t vertexStrideBytes = vertexSize;
	const size_t vertexCount = vertexStrideBytes != 0u ? vertices.size() / vertexStrideBytes : 0u;
	TracyPlot("CLOD.VoxelOnly.Vertices", static_cast<int64_t>(vertexCount));
	TracyPlot("CLOD.VoxelOnly.Triangles", static_cast<int64_t>(indices.size() / 3u));
	if (vertexCount == 0u || vertexStrideBytes < sizeof(float) * 3u || indices.empty() || (indices.size() % 3u) != 0u)
	{
		return artifacts;
	}

	DirectX::XMFLOAT3 aabbMin(
		std::numeric_limits<float>::max(),
		std::numeric_limits<float>::max(),
		std::numeric_limits<float>::max());
	DirectX::XMFLOAT3 aabbMax(
		std::numeric_limits<float>::lowest(),
		std::numeric_limits<float>::lowest(),
		std::numeric_limits<float>::lowest());

	for (uint32_t index : indices)
	{
		if (index >= vertexCount)
		{
			continue;
		}

		const DirectX::XMFLOAT3 position = ReadGroupVertexPosition(vertices, vertexStrideBytes, index);
		aabbMin.x = std::min(aabbMin.x, position.x);
		aabbMin.y = std::min(aabbMin.y, position.y);
		aabbMin.z = std::min(aabbMin.z, position.z);
		aabbMax.x = std::max(aabbMax.x, position.x);
		aabbMax.y = std::max(aabbMax.y, position.y);
		aabbMax.z = std::max(aabbMax.z, position.z);
	}

	const float extentX = aabbMax.x - aabbMin.x;
	const float extentY = aabbMax.y - aabbMin.y;
	const float extentZ = aabbMax.z - aabbMin.z;
	const float longestExtent = std::max({ extentX, extentY, extentZ });
	if (!std::isfinite(longestExtent) || longestExtent <= 1.0e-8f)
	{
		return artifacts;
	}

	const uint32_t resolution = std::max(
		2u,
		std::max(settings.voxelMinResolution, settings.voxelGridBaseResolution));
	float voxelWidth = longestExtent / static_cast<float>(resolution);
	if (gridOverride)
	{
		const auto& grid = *gridOverride;
		if (grid.resolution < 2u ||
			!(grid.voxelWidth > 0.0f) ||
			!std::isfinite(grid.voxelWidth) ||
			grid.aabbMax.x <= grid.aabbMin.x ||
			grid.aabbMax.y <= grid.aabbMin.y ||
			grid.aabbMax.z <= grid.aabbMin.z)
		{
			return artifacts;
		}

		aabbMin = grid.aabbMin;
		aabbMax = grid.aabbMax;
		voxelWidth = grid.voxelWidth;
	}
	else
	{
		const float minVoxelizationThickness = std::max(longestExtent * 1.0e-4f, 1.0e-5f);
		auto padDegenerateAxis = [minVoxelizationThickness](float& minValue, float& maxValue)
		{
			if (maxValue - minValue > minVoxelizationThickness)
			{
				return;
			}

			const float center = 0.5f * (minValue + maxValue);
			minValue = center - 0.5f * minVoxelizationThickness;
			maxValue = center + 0.5f * minVoxelizationThickness;
		};
		padDegenerateAxis(aabbMin.x, aabbMax.x);
		padDegenerateAxis(aabbMin.y, aabbMax.y);
		padDegenerateAxis(aabbMin.z, aabbMax.z);

		auto expandAxisToExtent = [](float& minValue, float& maxValue, float targetExtent)
		{
			const float currentExtent = maxValue - minValue;
			if (currentExtent >= targetExtent)
			{
				return;
			}

			const float center = 0.5f * (minValue + maxValue);
			minValue = center - 0.5f * targetExtent;
			maxValue = center + 0.5f * targetExtent;
		};
		expandAxisToExtent(aabbMin.x, aabbMax.x, longestExtent);
		expandAxisToExtent(aabbMin.y, aabbMax.y, longestExtent);
		expandAxisToExtent(aabbMin.z, aabbMax.z, longestExtent);
	}
	if (!(voxelWidth > 0.0f) || !std::isfinite(voxelWidth))
	{
		return artifacts;
	}
	const uint32_t voxelResolution = gridOverride ? gridOverride->resolution : resolution;

	VoxelSourceTriangleBVH coverageSourceTriangles;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::BuildCoverageBVH");
		coverageSourceTriangles.Build(
			&vertices,
			vertexStrideBytes,
			&indices,
			nullptr,
			0u,
			nullptr,
			settings.doubleSidedVoxelSourceNormals);
	}

	VoxelizeTrianglesInput voxelInput{};
	voxelInput.vertices = &vertices;
	voxelInput.vertexStrideBytes = vertexStrideBytes;
	voxelInput.triangleIndices = &indices;
	voxelInput.doubleSidedTriangles = settings.doubleSidedVoxelSourceNormals;
	voxelInput.coverageSourceTriangles = coverageSourceTriangles.IsValid() ? &coverageSourceTriangles : nullptr;
	voxelInput.aabbMin = aabbMin;
	voxelInput.aabbMax = aabbMax;
	voxelInput.voxelWidth = voxelWidth;
	voxelInput.resolution = voxelResolution;
	voxelInput.raysPerCell = settings.voxelRaysPerCell;
	voxelInput.emitSourcePayload = false;
	VoxelizeTrianglesResult voxelResult;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::Voxelize");
		voxelResult = VoxelizeTrianglesDetailed(voxelInput);
	}
	if (voxelResult.renderPayload.activeCells.empty())
	{
		return artifacts;
	}

	const float voxelRepresentationError = ComputeVoxelRepresentationError(voxelWidth);
	PackVoxelGroupInput packInput{};
	packInput.payload = &voxelResult.renderPayload;
	packInput.voxelError = voxelRepresentationError;
	packInput.opacityThreshold = settings.voxelFallbackOpacityThreshold;
	packInput.dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
	PackedVoxelGroupBuildResult packed;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::PackAndCluster");
		packed = PackVoxelGroupToCubes(packInput);
		BuildVoxelClustersFromCubes(packed, std::max(1u, maxCubesPerCluster));
	}
	if (packed.cubeRecords.empty() || packed.clusterRecords.empty())
	{
		return artifacts;
	}

	std::vector<ClusterLODGroupSegment> voxelSegments;
	std::vector<BoundingSphere> voxelSegmentBounds;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::SplitVoxelPageSegments");
		SplitVoxelClustersIntoPageSegments(packed, voxelSegments, voxelSegmentBounds, settings.nodeBoneLimit);
	}
	std::vector<std::vector<std::byte>> voxelPageBlobs;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::BuildVoxelPageBlobs");
		voxelPageBlobs = BuildVoxelGroupPageBlobs(
			voxelSegments,
			packed.clusterRecords,
			packed.cubeRecords,
			packed.attributeSamples,
			0u,
			settings.nodeBoneLimit);
	}
	if (voxelSegments.empty() || voxelPageBlobs.empty())
	{
		return artifacts;
	}

	ClusterLODBuildState state{};
	ClusterLODGroup group{};
	const DirectX::XMFLOAT3 payloadMin = voxelResult.renderPayload.aabbMin;
	const DirectX::XMFLOAT3 payloadMax = voxelResult.renderPayload.aabbMax;
	const float centerX = 0.5f * (payloadMin.x + payloadMax.x);
	const float centerY = 0.5f * (payloadMin.y + payloadMax.y);
	const float centerZ = 0.5f * (payloadMin.z + payloadMax.z);
	const float dx = payloadMax.x - centerX;
	const float dy = payloadMax.y - centerY;
	const float dz = payloadMax.z - centerZ;
	group.bounds.center[0] = centerX;
	group.bounds.center[1] = centerY;
	group.bounds.center[2] = centerZ;
	group.bounds.radius = std::sqrt(dx * dx + dy * dy + dz * dz);
	group.bounds.error = std::numeric_limits<float>::max();
	group.depth = 0;
	group.firstSegment = 0u;
	group.segmentCount = static_cast<uint32_t>(voxelSegments.size());
	group.terminalSegmentCount = group.segmentCount;
	group.flags = CLOD_GROUP_FLAG_IS_VOXEL;
	group.pageCount = static_cast<uint32_t>(voxelPageBlobs.size());
	group.representationError = voxelRepresentationError;

	state.groups.push_back(group);
	state.segments = std::move(voxelSegments);
	state.segmentBounds = std::move(voxelSegmentBounds);
	state.groupChunks.resize(1);
	state.groupPageBlobs.resize(1);
	state.groupPageBlobs[0] = std::move(voxelPageBlobs);
	state.voxelGroupMapping.groupToPayloadIndex = { 0 };
	state.voxelGroupMapping.groupToPackedMetadataIndex = { 0 };
	state.voxelGroupMapping.payloads.push_back(std::move(voxelResult.renderPayload));
	state.voxelGroupMapping.packedGroupMetadata.push_back(packed.metadata);
	state.voxelGroupMapping.packedClusterRecords = std::move(packed.clusterRecords);
	state.voxelGroupMapping.packedCubeRecords = std::move(packed.cubeRecords);
	state.voxelGroupMapping.packedAttributeSamples = std::move(packed.attributeSamples);

	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::BuildTraversalHierarchy");
		BuildClusterLODTraversalHierarchy(state, /*preferredNodeWidth=*/8u);
	}
	std::vector<ClusterLODNodeSkinningInfo> nodeSkinningInfos;
	std::vector<uint32_t> nodeBoneIndices;
	BuildNodeSkinningSidecar(state, settings.nodeBoneLimit, nodeSkinningInfos, nodeBoneIndices);

	std::vector<std::vector<std::byte>> meshPageBlobs;
	std::vector<uint32_t> groupPageReferences;
	std::vector<uint32_t> groupPageReferenceOffsets;
	uint32_t trianglePageCount = 0u;
	uint32_t voxelPageBase = 0u;
	uint32_t voxelPageCount = 0u;
	{
		ZoneScopedN("ClusterLODUtilities::VoxelOnlyGeometry::FinalizeMeshWidePagePacking");
		FinalizeMeshWidePagePacking(
			state,
			meshPageBlobs,
			groupPageReferences,
			groupPageReferenceOffsets,
			trianglePageCount,
			voxelPageBase,
			voxelPageCount);
	}

	artifacts.prebuiltData.groups = std::move(state.groups);
	artifacts.prebuiltData.segments = std::move(state.segments);
	artifacts.prebuiltData.segmentBounds = std::move(state.segmentBounds);
	artifacts.prebuiltData.objectBoundingSphere = BuildObjectBoundingSphereFromTopNode(state.nodes, state.topNode);
	artifacts.prebuiltData.groupChunks = std::move(state.groupChunks);
	artifacts.prebuiltData.groupPageReferences = std::move(groupPageReferences);
	artifacts.prebuiltData.groupPageReferenceOffsets = std::move(groupPageReferenceOffsets);
	artifacts.prebuiltData.trianglePageCount = trianglePageCount;
	artifacts.prebuiltData.voxelPageBase = voxelPageBase;
	artifacts.prebuiltData.voxelPageCount = voxelPageCount;
	artifacts.prebuiltData.nodes = std::move(state.nodes);
	artifacts.prebuiltData.nodeSkinningInfos = std::move(nodeSkinningInfos);
	artifacts.prebuiltData.nodeBoneIndices = std::move(nodeBoneIndices);
	artifacts.prebuiltData.nodeBoneLimit = std::clamp(settings.nodeBoneLimit, 1u, CLOD_NODE_BONE_LIMIT_HARD_MAX);
	artifacts.prebuiltData.maxDepth = state.maxDepth;
	artifacts.prebuiltData.maxTraversalDepth = state.maxTraversalDepth;
	AssignSingleRootPartRecord(artifacts.prebuiltData, state.topNode);
	artifacts.cacheBuildData.groupPageBlobs = std::move(state.groupPageBlobs);
	artifacts.cacheBuildData.voxelGroupMapping = std::move(state.voxelGroupMapping);
	artifacts.cacheBuildData.meshPageBlobs = std::move(meshPageBlobs);
	std::string representationError;
	if (!ValidateClusterLODPageRepresentations(
		artifacts.prebuiltData,
		&artifacts.cacheBuildData.meshPageBlobs,
		&representationError))
	{
		spdlog::error("ClusterLOD voxel-only page-representation validation failed: {}", representationError);
		throw std::runtime_error("ClusterLOD voxel-only page-representation validation failed: " + representationError);
	}
	EmitClusterLODPagePackingTelemetry(
		"voxel_geometry",
		artifacts.prebuiltData,
		artifacts.cacheBuildData.meshPageBlobs);

	return artifacts;
}

} // namespace org::clod
