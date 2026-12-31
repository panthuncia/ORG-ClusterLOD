#include "Core/VoxelFill.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace org::clod::eval {

std::vector<VoxelLevelFill> MeasureVoxelFill(const CachedMesh& mesh, uint32_t threadCount)
{
	const CLodPartView view = mesh.Part();
	std::map<uint32_t, VoxelLevelFill> levels;
	std::map<uint32_t, std::set<int32_t>> refined;
	// The widest voxels of each level: the grid that overlap is counted in.
	std::map<uint32_t, float> widest;
	for (uint32_t g = 0; g < view.Groups().size(); ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		uint32_t meshPage = 0;
		CLodCache::VoxelPage page;
		if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u || group.segmentCount == 0u || !CLodCache::ResolveSegmentMeshPage(mesh.Prebuilt(), g, view.Segments()[group.firstSegment], meshPage) ||
			!CLodCache::VoxelPage::Parse(mesh.Page(meshPage), page)) continue;
		float& width = widest[static_cast<uint32_t>(std::max(group.depth, 0))];
		width = std::max(width, page.Cluster(view.Segments()[group.firstSegment].firstMeshletInPage).aabbMinAndVoxelWidth.w);
	}
	std::map<uint32_t, std::unordered_set<uint64_t>> covered;
	std::mutex mutex;
	std::atomic<uint32_t> next{ 0u };
	const auto work = [&] {
		for (uint32_t g = next++; g < view.Groups().size(); g = next++) {
			const ClusterLODGroup group = view.Groups()[g];
			if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u) continue;
			VoxelLevelFill row;
			row.groups = 1u;
			row.error = group.bounds.error;
			std::unordered_map<uint64_t, uint64_t> places; // by bone and place
			std::unordered_map<uint32_t, uint64_t> cells;
			std::set<int32_t> children;
			int32_t last = -2;
			const float grid = widest[static_cast<uint32_t>(std::max(group.depth, 0))];
			std::unordered_set<uint64_t> groupCovers, runCovers;
			const auto endRun = [&] {
				row.covered += runCovers.size();
				groupCovers.merge(runCovers);
				runCovers.clear();
			};
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				const ClusterLODGroupSegment segment = view.Segments()[s];
				uint32_t meshPage = 0;
				CLodCache::VoxelPage page;
				if (segment.meshletCount == 0u || !CLodCache::ResolveSegmentMeshPage(mesh.Prebuilt(), g, segment, meshPage) ||
					!CLodCache::VoxelPage::Parse(mesh.Page(meshPage), page)) continue;
				if (segment.refinedGroup != last) ++row.runs, endRun();
				last = segment.refinedGroup;
				if (last >= 0) children.insert(last);
				row.clusters += segment.meshletCount;
				for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
					const CLodVoxelClusterRecord cluster = page.Cluster(c);
					row.width = cluster.aabbMinAndVoxelWidth.w;
					row.cubes += cluster.cubeCount;
					for (uint32_t i = 0; i < cluster.cubeCount; ++i) {
						const CLodVoxelCubeRecord cube = page.Cube(cluster.firstCube + i);
						places[static_cast<uint64_t>(cube.dominantBoneIndex) << 32u | cube.cubeCoord] |= cube.occupancyMask;
						cells[cube.cubeCoord] |= cube.occupancyMask;
						row.voxels += static_cast<uint32_t>(std::popcount(cube.occupancyMask));
						const DirectX::XMFLOAT4 origin = cluster.aabbMinAndVoxelWidth;
						for (uint64_t mask = cube.occupancyMask; mask != 0u; mask &= mask - 1u) {
							const uint32_t cell = static_cast<uint32_t>(std::countr_zero(mask));
							const auto place = [&](float from, uint32_t cubeAt, uint32_t cellAt) {
								return static_cast<uint64_t>(static_cast<int64_t>(std::floor((from + (static_cast<float>((cubeAt & 0x3FFu) * 4u + (cellAt & 3u)) + 0.5f) * origin.w) / grid)) + (1 << 20)) & 0x1FFFFFu;
							};
							runCovers.insert(place(origin.x, cube.cubeCoord, cell) | place(origin.y, cube.cubeCoord >> 10u, cell >> 2u) << 21u | place(origin.z, cube.cubeCoord >> 20u, cell >> 4u) << 42u);
						}
					}
				}
			}
			endRun();
			row.fewest = (row.cubes + CLOD_VOXEL_MAX_CUBES_PER_CLUSTER - 1u) / CLOD_VOXEL_MAX_CUBES_PER_CLUSTER;
			row.places = cells.size();
			row.placesByBone = places.size();
			for (const auto& [place, mask] : cells) row.cells += static_cast<uint32_t>(std::popcount(mask));
			row.parentPairs = children.size();
			const std::scoped_lock lock(mutex);
			VoxelLevelFill& sum = levels[static_cast<uint32_t>(std::max(group.depth, 0))];
			sum.groups += row.groups, sum.runs += row.runs, sum.clusters += row.clusters, sum.fewest += row.fewest, sum.cubes += row.cubes;
			sum.places += row.places, sum.placesByBone += row.placesByBone, sum.voxels += row.voxels, sum.cells += row.cells;
			sum.parentPairs += row.parentPairs, sum.width += row.width, sum.error += row.error;
			sum.covered += row.covered;
			refined[static_cast<uint32_t>(std::max(group.depth, 0))].merge(children);
			covered[static_cast<uint32_t>(std::max(group.depth, 0))].merge(groupCovers);
		}
	};
	{
		std::vector<std::jthread> threads;
		for (uint32_t t = 0; t < std::max(threadCount, 1u); ++t) threads.emplace_back(work);
	}
	std::vector<VoxelLevelFill> out;
	for (auto& [depth, row] : levels) {
		row.depth = depth;
		row.refinedGroups = refined[depth].size();
		row.coveredOnce = covered[depth].size();
		row.width /= static_cast<double>(row.groups), row.error /= static_cast<double>(row.groups);
		out.push_back(row);
	}
	return out;
}

std::string FormatVoxelFill(const CachedMesh& mesh, const std::vector<VoxelLevelFill>& levels)
{
	const CLodPartView view = mesh.Part();
	uint64_t inner = 0, voxelLeaves = 0, otherLeaves = 0, portals = 0;
	for (const ClusterLODNode& node : view.Nodes()) {
		switch (node.range.kind) {
		case CLOD_NODE_INTERNAL: ++inner; break;
		case CLOD_NODE_PORTAL: ++portals; break;
		default: ++((view.Groups()[node.range.ownerGroupId].flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u ? voxelLeaves : otherLeaves);
		}
	}
	std::string text = std::format("{} {}\n  nodes: inner {} voxel leaves {} triangle leaves {} portals {}\n", mesh.Name(), mesh.MetadataPath().parent_path().filename().string(), inner, voxelLeaves, otherLeaves, portals);
	text += "  level groups    runs clusters  fewest    cubes | cubes/cluster clusters/run runs/group cubes/run voxels/cube | cubes/place by bone voxels/cell overlap | refined parents each  width   error\n";
	for (const VoxelLevelFill& row : levels) {
		const auto over = [](uint64_t a, uint64_t b) { return static_cast<double>(a) / static_cast<double>(std::max<uint64_t>(b, 1u)); };
		text += std::format("  {:5} {:6} {:7} {:8} {:7} {:8} | {:13.1f} {:12.2f} {:10.2f} {:9.1f} {:11.2f} | {:11.2f} {:7.2f} {:11.2f} {:7.2f} | {:7} {:12.2f} {:6.3g} {:7.3g}\n", row.depth, row.groups, row.runs, row.clusters,
			row.fewest, row.cubes, over(row.cubes, row.clusters), over(row.clusters, row.runs), over(row.runs, row.groups), over(row.cubes, row.runs), over(row.voxels, row.cubes),
			over(row.cubes, row.places), over(row.cubes, row.placesByBone), over(row.voxels, row.cells), over(row.covered, row.coveredOnce), row.refinedGroups, over(row.parentPairs, row.refinedGroups), row.width, row.error);
	}
	return text;
}

}
