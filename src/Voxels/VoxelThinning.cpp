#include <ORGClusterLOD/VoxelGroupBuilder.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>

#include <tracy/Tracy.hpp>

namespace org::clod {

namespace
{
	// Bits of three coordinates of up to 10 bits, one after another.
	uint32_t AlongCurve(uint32_t x, uint32_t y, uint32_t z)
	{
		uint32_t key = 0;
		for (uint32_t bit = 0; bit < 10u; ++bit) key |= (x >> bit & 1u) << (3u * bit + 2u) | (y >> bit & 1u) << (3u * bit + 1u) | (z >> bit & 1u) << (3u * bit);
		return key;
	}

	// A number for each cell of a grid, 0 where none was set.
	class SparseCells
	{
	public:
		float& operator[](const std::array<uint32_t, 3>& at)
		{
			const auto [found, added] = m_blocks.try_emplace(Block(at), static_cast<uint32_t>(m_values.size()));
			if (added) m_values.emplace_back();
			return m_values[found->second][Place(at)];
		}
		// Coordinates before 0 wrap to ones that no grid has.
		float Get(const std::array<uint32_t, 3>& at) const
		{
			const auto found = m_blocks.find(Block(at));
			return found == m_blocks.end() ? 0.0f : m_values[found->second][Place(at)];
		}

	private:
		static uint64_t Block(const std::array<uint32_t, 3>& at) { return uint64_t{ at[0] / 4u & 0xFFFFFu } << 40u | uint64_t{ at[1] / 4u & 0xFFFFFu } << 20u | (at[2] / 4u & 0xFFFFFu); }
		static size_t Place(const std::array<uint32_t, 3>& at) { return at[0] % 4u * 16u + at[1] % 4u * 4u + at[2] % 4u; }
		std::unordered_map<uint64_t, uint32_t> m_blocks;
		std::vector<std::array<float, 64>> m_values;
	};

	// Which cells close a surface. A cell that hides at least half of what is behind it does. So does one of two neighbouring rows of cells, seen along
	// an axis, that together hide as much as a whole cell: what is a cell wide or more hides that much wherever the grid cuts it. What a cell hides along an
	// axis is asked of the rays along it alone: a wall hides all that is behind it, but is missed by the rays beside it. cubes: cells by cube, the
	// order of choice, so that a surface is closed in few cubes.
	std::vector<uint8_t> CloseSurfaces(const std::vector<VoxelCell>& cells, std::span<const std::vector<uint32_t>* const> cubes)
	{
		constexpr uint32_t kDepth = 2u; // a row reaches this far before and behind a cell
		using Place = std::array<uint32_t, 3>;
		const auto placeOf = [&](uint32_t c) { return Place{ cells[c].x, cells[c].y, cells[c].z }; };
		std::array<SparseCells, 3> open; // what passes a cell along each axis, less one
		SparseCells closed;              // whether a cell stays
		std::vector<uint8_t> stays(cells.size(), 0u);
		for (uint32_t c = 0; c < cells.size(); ++c)
		{
			const float coverage = std::clamp(cells[c].opacity, 0.0f, 1.0f);
			const std::array<float, 3> along{ cells[c].hides.x, cells[c].hides.y, cells[c].hides.z };
			for (uint32_t axis = 0; axis < 3u; ++axis)
			{
				float& passes = open[axis][placeOf(c)];
				passes = (1.0f + passes) * (1.0f - (along[axis] < 0.0f ? coverage : std::min(along[axis], 1.0f))) - 1.0f;
			}
			if (coverage >= 0.5f) stays[c] = 1u, closed[placeOf(c)] = 1.0f;
		}
		const auto hides = [&](Place at, uint32_t axis) {
			float passes = 1.0f;
			at[axis] -= kDepth;
			for (uint32_t d = 0; d <= 2u * kDepth; ++d, ++at[axis]) passes *= 1.0f + open[axis].Get(at);
			return 1.0f - passes;
		};
		const auto isClosed = [&](Place at, uint32_t axis) {
			at[axis] -= kDepth;
			for (uint32_t d = 0; d <= 2u * kDepth; ++d, ++at[axis]) if (closed.Get(at) != 0.0f) return true;
			return false;
		};
		const auto closes = [&](const Place& at) {
			for (uint32_t axis = 0; axis < 3u; ++axis)
			{
				if (isClosed(at, axis)) continue;
				const float own = hides(at, axis);
				for (const uint32_t across : { (axis + 1u) % 3u, (axis + 2u) % 3u })
				{
					for (const uint32_t side : { UINT32_MAX, 1u })
					{
						Place beside = at;
						beside[across] += side;
						if (own + hides(beside, axis) >= 1.0f && !isClosed(beside, axis)) return true;
					}
				}
			}
			return false;
		};
		std::vector<uint32_t> fullest;
		for (const std::vector<uint32_t>* cube : cubes)
		{
			fullest = *cube;
			std::ranges::stable_sort(fullest, std::greater{}, [&](uint32_t c) { return cells[c].opacity; });
			for (const uint32_t c : fullest) if (stays[c] == 0u && closes(placeOf(c))) stays[c] = 1u, closed[placeOf(c)] = 1.0f;
		}
		return stays;
	}
}

uint32_t ThinByCubes(std::vector<VoxelCell>& cells, uint32_t cellsPerCube, bool cubePerBone)
{
	ZoneScopedN("VoxelThinning::ThinByCubes");
	using Cube = std::tuple<int32_t, uint32_t, uint32_t>;
	std::map<Cube, std::vector<uint32_t>> cubes; // cells, by refined group, place and bone
	for (uint32_t c = 0; c < cells.size(); ++c)
	{
		const VoxelCell& cell = cells[c];
		cubes[{ cell.refinedGroup, AlongCurve(cell.x / 4u, cell.y / 4u, cell.z / 4u), cubePerBone ? cell.dominantBoneIndex : 0u }].push_back(c);
	}
	const auto coverage = [&](uint32_t c) { return static_cast<double>(std::clamp(cells[c].opacity, 0.0f, 1.0f)); };
	const auto coverageOf = [&](const std::vector<uint32_t>& of) {
		double covered = 0.0;
		for (const uint32_t c : of) covered += coverage(c);
		return covered;
	};
	std::vector<std::pair<double, const std::vector<uint32_t>*>> byCoverage;
	for (const auto& [cube, of] : cubes) byCoverage.emplace_back(coverageOf(of), &of);
	std::ranges::stable_sort(byCoverage, std::greater{}, [](const auto& cube) { return cube.first; });
	std::vector<const std::vector<uint32_t>*> order;
	for (const auto& [covered, of] : byCoverage) order.push_back(of);
	const std::vector<uint8_t> stays = CloseSurfaces(cells, order);

	std::vector<VoxelCell> kept;
	// Takes that many of a cube's cells, evenly by coverage: the fullest ones would be the inner ones.
	const auto take = [&](std::vector<uint32_t>& of, size_t count) {
		std::ranges::sort(of, {}, [&](uint32_t c) { return AlongCurve(cells[c].x % 4u, cells[c].y % 4u, cells[c].z % 4u); });
		const double step = coverageOf(of) / static_cast<double>(count);
		double passed = 0.0;
		std::vector<uint32_t> left;
		for (size_t i = 0, taken = 0; i < of.size(); ++i)
		{
			passed += coverage(of[i]);
			// The last ones when no more than what is still to take are left.
			if (taken == count || (passed < (static_cast<double>(taken) + 0.5) * step && of.size() - i > count - taken))
			{
				left.push_back(of[i]);
				continue;
			}
			kept.push_back(cells[of[i]]);
			++taken;
		}
		of = std::move(left);
	};
	for (auto first = cubes.begin(); first != cubes.end();)
	{
		// A refined group is replaced alone, so what it is due is drawn in it.
		const int32_t refinedGroup = std::get<0>(first->first);
		const size_t keptBefore = kept.size();
		double due = 0.0;
		auto last = first;
		for (; last != cubes.end() && std::get<0>(last->first) == refinedGroup; ++last)
		{
			std::vector<uint32_t>& of = last->second;
			due += coverageOf(of);
			const auto open = std::ranges::stable_partition(of, [&](uint32_t c) { return stays[c] != 0u; });
			for (auto c = of.begin(); c != open.begin(); ++c) kept.push_back(cells[*c]), due -= 1.0;
			due = std::max(due, 0.0); // what closing a surface took too much is not taken from the cubes after it
			const bool drawn = open.begin() != of.begin();
			of.erase(of.begin(), open.begin());
			if (due < (drawn ? 1.0 : static_cast<double>(std::max(cellsPerCube, 1u))) || of.empty()) continue;
			const size_t count = std::min(of.size(), static_cast<size_t>(due));
			due -= static_cast<double>(count);
			take(of, count);
		}
		// What is still due goes where most is left, and no group is without a cell.
		auto rest = static_cast<size_t>(std::llround(due));
		if (kept.size() == keptBefore) rest = std::max<size_t>(rest, 1u);
		while (rest != 0u)
		{
			std::vector<uint32_t>* most = nullptr;
			double left = -1.0;
			for (auto cube = first; cube != last; ++cube)
			{
				if (cube->second.empty()) continue;
				if (const double covered = coverageOf(cube->second); covered > left) left = covered, most = &cube->second;
			}
			if (most == nullptr) break;
			const size_t count = std::min(rest, most->size());
			take(*most, count);
			rest -= count;
		}
		first = last;
	}
	const auto removed = static_cast<uint32_t>(cells.size() - kept.size());
	cells = std::move(kept);
	return removed;
}

static uint32_t CountCubes(const std::vector<VoxelCell>& cells)
{
	std::set<std::tuple<int32_t, uint32_t, uint32_t, uint32_t>> cubes;
	for (const VoxelCell& cell : cells) cubes.emplace(cell.refinedGroup, cell.x / 4u, cell.y / 4u, cell.z / 4u);
	return static_cast<uint32_t>(cubes.size());
}

VoxelsDue CountVoxelsDue(const std::vector<VoxelCell>& cells)
{
	ZoneScopedN("VoxelThinning::CountVoxelsDue");
	// The cube first, then the place in it: a curve of single cells would need more bits.
	using Key = std::tuple<int32_t, uint32_t, uint32_t>;
	std::vector<std::pair<Key, float>> order;
	order.reserve(cells.size());
	for (const VoxelCell& cell : cells)
	{
		order.push_back({ { cell.refinedGroup, AlongCurve(cell.x / 4u, cell.y / 4u, cell.z / 4u), AlongCurve(cell.x % 4u, cell.y % 4u, cell.z % 4u) },
			std::clamp(cell.opacity, 0.0f, 1.0f) });
	}
	std::ranges::sort(order, {}, [](const auto& cell) { return cell.first; });
	VoxelsDue due;
	for (size_t c = 0; c < order.size();)
	{
		const int32_t group = std::get<0>(order[c].first);
		double covered = 0.0;
		uint32_t taken = 0, lastCube = 0;
		bool any = false;
		for (; c < order.size() && std::get<0>(order[c].first) == group; ++c)
		{
			covered += order[c].second;
			// One for each whole cell of coverage, where the half of it is passed.
			if (covered < static_cast<double>(taken) + 0.5) continue;
			++taken;
			const uint32_t cube = std::get<1>(order[c].first);
			if (!any || cube != lastCube) ++due.cubes;
			any = true;
			lastCube = cube;
		}
		due.cells += static_cast<uint32_t>(std::ceil(covered));
	}
	return due;
}

bool VoxelsFit(const std::vector<VoxelCell>& thinned, const VoxelsDue& due, float mostCells)
{
	constexpr float kMostToClose = 1.5f;
	const auto cells = static_cast<float>(thinned.size());
	return cells <= mostCells || (static_cast<float>(due.cells) <= mostCells && cells <= kMostToClose * mostCells && CountCubes(thinned) <= due.cubes);
}

}
