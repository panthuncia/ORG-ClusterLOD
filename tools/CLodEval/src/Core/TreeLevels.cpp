#include "Core/TreeLevels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>
#include <tuple>

namespace org::clod::eval {

DrawnVoxels CubesOf(std::vector<LevelCell> cells, const TreeLevel& level, bool byBone, bool byMaterial)
{
	DrawnVoxels to;
	const auto key = [&](const LevelCell& c) { return std::tuple(byMaterial ? c.slot : 0u, c.z >> 2, c.y >> 2, c.x >> 2, byBone ? c.bone : 0u); };
	std::ranges::sort(cells, {}, [&](const LevelCell& c) { return std::tuple(key(c), c.z, c.y, c.x); });
	const std::array<DirectX::XMFLOAT3, 3> identity{ DirectX::XMFLOAT3(1, 0, 0), DirectX::XMFLOAT3(0, 1, 0), DirectX::XMFLOAT3(0, 0, 1) };
	const DirectX::XMFLOAT3 o = level.origin;
	const float w = level.width;
	for (size_t i = 0; i < cells.size(); ++i) {
		const LevelCell& c = cells[i];
		const bool cluster = i == 0u || std::get<0>(key(c)) != std::get<0>(key(cells[i - 1u])), cube = i == 0u || key(c) != key(cells[i - 1u]);
		if (!cube && std::tuple(c.x, c.y, c.z) == std::tuple(cells[i - 1u].x, cells[i - 1u].y, cells[i - 1u].z)) continue; // of another bone or material
		if (cluster) to.clusters.push_back({ .toWorld = identity, .toLocal = identity, .halfWidth = 0.5f * w, .width = w });
		const auto at = [&](float from, uint32_t cell, float add) { return from + (static_cast<float>(cell) + add) * w; };
		if (cube) {
			to.cubes.push_back({ { 1e30f, 1e30f, 1e30f }, { -1e30f, -1e30f, -1e30f }, static_cast<uint32_t>(to.clusters.size() - 1u), static_cast<uint32_t>(to.centers.size()) });
			++to.clusters.back().cubes;
		}
		DrawnVoxelCube& box = to.cubes.back();
		box.low = { std::min(box.low.x, at(o.x, c.x, 0.0f)), std::min(box.low.y, at(o.y, c.y, 0.0f)), std::min(box.low.z, at(o.z, c.z, 0.0f)) };
		box.high = { std::max(box.high.x, at(o.x, c.x, 1.0f)), std::max(box.high.y, at(o.y, c.y, 1.0f)), std::max(box.high.z, at(o.z, c.z, 1.0f)) };
		to.centers.push_back({ at(o.x, c.x, 0.5f), at(o.y, c.y, 0.5f), at(o.z, c.z, 0.5f) });
		to.clusterOf.push_back(static_cast<uint32_t>(to.clusters.size() - 1u)), to.bones.push_back(c.bone);
	}
	return to;
}
uint64_t FullClusters(const DrawnVoxels& voxels)
{
	uint64_t n = 0;
	for (const DrawnVoxelCluster& c : voxels.clusters) n += (c.cubes + CLOD_VOXEL_MAX_CUBES_PER_CLUSTER - 1u) / CLOD_VOXEL_MAX_CUBES_PER_CLUSTER;
	return n;
}

std::map<float, TreeLevel> ReadTreeLevels(const std::string& path)
{
	std::map<float, TreeLevel> levels;
	std::ifstream file(path, std::ios::binary);
	if (!file) throw std::runtime_error("cannot read " + path);
	struct Head { uint32_t kind, slot; float width, x, y, z; uint32_t count; } head;
	struct Cell { uint32_t x, y, z, bone; float opacity; };
	while (file.read(reinterpret_cast<char*>(&head), sizeof(head))) {
		std::vector<Cell> cells(head.count);
		file.read(reinterpret_cast<char*>(cells.data()), static_cast<std::streamsize>(cells.size() * sizeof(Cell)));
		if (cells.empty()) continue;
		TreeLevel& level = levels[head.width];
		level.width = head.width, level.origin = { head.x, head.y, head.z };
		for (const Cell& c : cells) (head.kind == 0u ? level.byMaterial : level.together).push_back({ c.x, c.y, c.z, c.bone, c.opacity, head.slot });
	}
	return levels;
}

std::vector<LevelCell> Thinned(const TreeLevel& level, Thinning how, double share)
{
	struct Unit { std::tuple<uint32_t, uint32_t, uint32_t> block, cube; uint32_t slot = 0, bone = 0; double filled = 0.0; };
	const std::vector<LevelCell>& cells = level.byMaterial;
	std::vector<LevelCell> out;
	if (how == Thinning::LowCells) {
		std::vector<LevelCell> sorted = cells;
		std::ranges::sort(sorted, [](const LevelCell& a, const LevelCell& b) { return std::tuple(-a.opacity, a.z, a.y, a.x, a.slot) < std::tuple(-b.opacity, b.z, b.y, b.x, b.slot); });
		sorted.resize(static_cast<size_t>(share * static_cast<double>(sorted.size())));
		return sorted;
	}
	using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
	const auto cubeOf = [](const LevelCell& c) { return Key(c.x >> 2, c.y >> 2, c.z >> 2, c.slot, c.bone); };
	std::map<Key, double> filled;
	for (const LevelCell& c : cells) filled[cubeOf(c)] += c.opacity;
	std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::vector<std::pair<double, Key>>> blocks;
	for (const auto& [key, sum] : filled) blocks[how == Thinning::WholeCubes ? std::tuple(0u, 0u, 0u) : std::tuple(std::get<0>(key) >> 2, std::get<1>(key) >> 2, std::get<2>(key) >> 2)].push_back({ -sum, key });
	std::set<Key> kept;
	double owed = 0.5;
	for (auto& [block, cubes] : blocks) {
		std::ranges::sort(cubes);
		owed += share * static_cast<double>(cubes.size());
		for (const auto& [sum, key] : cubes) {
			if (owed < 1.0) break;
			owed -= 1.0;
			kept.insert(key);
		}
	}
	for (const LevelCell& c : cells) if (kept.contains(cubeOf(c))) out.push_back(c);
	return out;
}

std::vector<LevelCell> ThinnedByCubes(const std::vector<LevelCell>& cells, uint32_t q, double scale)
{
	std::map<uint64_t, std::vector<LevelCell>> cubes;
	for (const LevelCell& c : cells) {
		uint64_t key = 0;
		for (uint32_t bit = 0; bit < 12u; ++bit) key |= uint64_t{ c.x >> 2 >> bit & 1u } << (3u * bit + 2u) | uint64_t{ c.y >> 2 >> bit & 1u } << (3u * bit + 1u) | uint64_t{ c.z >> 2 >> bit & 1u } << (3u * bit);
		cubes[key].push_back(c);
	}
	std::vector<LevelCell> out;
	double due = 0.0;
	for (auto& [key, cube] : cubes) {
		for (const LevelCell& c : cube) due += scale * std::clamp(static_cast<double>(c.opacity), 0.0, 1.0);
		if (due < static_cast<double>(q)) continue;
		std::ranges::sort(cube, [](const LevelCell& a, const LevelCell& b) { return std::tuple(-a.opacity, a.z, a.y, a.x) < std::tuple(-b.opacity, b.z, b.y, b.x); });
		const size_t take = std::min(cube.size(), static_cast<size_t>(due));
		out.insert(out.end(), cube.begin(), cube.begin() + static_cast<ptrdiff_t>(take));
		due -= static_cast<double>(take);
	}
	return out;
}

}
