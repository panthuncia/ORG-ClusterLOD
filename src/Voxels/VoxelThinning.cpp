#include <ORGClusterLOD/CLodBuildHost.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <functional>
#include <numeric>
#include <queue>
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

	// What a cube that stands for something loose covers, in squares of its face, on average over all directions: a quarter of its surface.
	constexpr double kSquaresOfACube = 1.5;

	// Which cells close a surface. Between two cells that stay, no stretch of a row is left where the source blocks every ray of the row; nor of a strip as
	// wide as a row that lies half in one and half in the next, since the grid may cut a surface anywhere. That is asked of the source and not
	// of how much its cells cover: a wall blocks all rays at once, and loose things do so only over a long way.
	// The cells that close the most stretches stay first, those of the fullest cubes first among equals.
	// cubeRank: by cell, its cube's place among them all by coverage.
	std::vector<uint8_t> CloseSurfaces(const std::vector<VoxelCell>& cells, std::span<const uint32_t> cubeRank, uint32_t raysAcross)
	{
		ZoneScopedN("VoxelThinning::CloseSurfaces");
		std::vector<uint8_t> stays(cells.size(), 0u);
		if (raysAcross == 0u || cells.empty()) return stays;
		// Cells of several refined groups can share a place. The fullest stands for them.
		struct Place
		{
			std::array<uint32_t, 3> at{};
			std::array<uint64_t, 3> met{};
			uint32_t cell = 0;
		};
		// Indices in the low half of each, by their three coordinates of up to 10 bits.
		const auto sorted = [](size_t count, const auto& at) {
			std::vector<uint64_t> order(count);
			for (uint32_t i = 0; i < count; ++i)
			{
				const std::array<uint32_t, 3> key = at(i);
				order[i] = uint64_t{ key[0] << 20u | key[1] << 10u | key[2] } << 32u | i;
			}
			std::ranges::sort(order);
			return order;
		};
		std::vector<Place> places;
		{
			places.reserve(cells.size());
			for (const uint64_t of : sorted(cells.size(), [&](uint32_t c) { return std::array{ cells[c].x, cells[c].y, cells[c].z }; }))
			{
				const auto c = static_cast<uint32_t>(of);
				const std::array<uint32_t, 3> at{ cells[c].x, cells[c].y, cells[c].z };
				if (places.empty() || places.back().at != at) places.push_back({ .at = at, .cell = c });
				else if (cells[c].opacity > cells[places.back().cell].opacity) places.back().cell = c;
				for (uint32_t axis = 0; axis < 3u; ++axis) places.back().met[axis] |= cells[c].met[axis];
			}
		}
		const uint32_t rays = raysAcross * raysAcross;
		const uint64_t all = rays >= 64u ? ~uint64_t{ 0 } : (uint64_t{ 1 } << rays) - 1u;
		std::array<uint64_t, 2> low{}; // the rays in the half of a face that the row before it along u, or v, touches
		for (uint32_t ray = 0; ray < rays; ++ray)
		{
			if (ray % raysAcross < raysAcross / 2u) low[0] |= uint64_t{ 1 } << ray;
			if (ray / raysAcross < raysAcross / 2u) low[1] |= uint64_t{ 1 } << ray;
		}
		// A strip is a row, or the upper half of one and the lower half of the next.
		struct Entry // a place in a row; rows lie one after another in memory, as they are walked
		{
			uint64_t met = 0;
			uint32_t depth = 0, place = 0;
			bool isClosed = false;
		};
		struct Row
		{
			std::array<uint32_t, 2> at{};
			uint32_t first = 0, end = 0;
		};
		constexpr uint32_t kNone = UINT32_MAX;
		struct Direction
		{
			std::vector<Entry> entries;
			std::vector<Row> rows;
			std::vector<std::array<uint32_t, 2>> next, before; // by row, the ones beside it along u and v
			std::vector<std::array<uint8_t, 3>> mayClose;      // by row, for itself and its strips with the next ones: whether a stretch is blocked
			std::vector<uint32_t> entryOf, rowOf;              // by place
		};
		std::array<Direction, 3> directions;
		org::clod::ParallelFor("VoxelThinning::Rows", 3u, [&](size_t axis) {
			const size_t u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
			Direction& d = directions[axis];
			d.entries.reserve(places.size());
			d.entryOf.resize(places.size());
			d.rowOf.resize(places.size());
			for (const uint64_t of : sorted(places.size(), [&, u, v, axis](uint32_t p) { return std::array{ places[p].at[u], places[p].at[v], places[p].at[axis] }; }))
			{
				const auto p = static_cast<uint32_t>(of);
				const std::array<uint32_t, 2> at{ places[p].at[u], places[p].at[v] };
				const auto entry = static_cast<uint32_t>(d.entries.size());
				if (d.rows.empty() || d.rows.back().at != at) d.rows.push_back({ at, entry, entry });
				++d.rows.back().end;
				d.entryOf[p] = entry;
				d.rowOf[p] = static_cast<uint32_t>(d.rows.size() - 1u);
				d.entries.push_back({ places[p].met[axis], places[p].at[axis], p });
			}
			d.next.assign(d.rows.size(), { kNone, kNone });
			d.before = d.next;
			d.mayClose.resize(d.rows.size());
			for (uint32_t row = 0; row < d.rows.size(); ++row) for (const size_t across : { size_t{ 0 }, size_t{ 1 } })
			{
				std::array<uint32_t, 2> beside = d.rows[row].at;
				++beside[across];
				const auto next = std::ranges::lower_bound(d.rows, beside, {}, &Row::at);
				if (next == d.rows.end() || next->at != beside) continue;
				d.next[row][across] = static_cast<uint32_t>(next - d.rows.begin());
				d.before[d.next[row][across]][across] = row;
			}
		});
		// The rays of a strip that are its row's and its other row's. strip 0 is the row alone, 1 and 2 are with the next one along u and v.
		const auto raysOf = [&](uint32_t strip) { return strip == 0u ? std::array{ all, uint64_t{ 0 } } : std::array{ all & ~low[strip - 1u], low[strip - 1u] }; };
		// Goes along two rows, from entries a and b, by step, up to a closed place. Returns the rays that are blocked and the places that block some.
		const auto walk = [](const Direction& d, const Row& rowA, int64_t a, const Row* rowB, int64_t b, const std::array<uint64_t, 2>& rays, int step, std::vector<uint32_t>& stretch) {
			uint64_t met = 0u;
			stretch.clear();
			const int64_t endA = step > 0 ? rowA.end : int64_t{ rowA.first } - 1, endB = rowB == nullptr ? b : step > 0 ? rowB->end : int64_t{ rowB->first } - 1;
			const auto enter = [&](const Entry& entry, uint64_t of) {
				const uint64_t here = entry.met & of;
				if (here == 0u) return;
				met |= here;
				stretch.push_back(entry.place);
			};
			while (a != endA || b != endB)
			{
				const int64_t ahead = a == endA ? -1 : b == endB ? 1 : (int64_t{ d.entries[b].depth } - int64_t{ d.entries[a].depth }) * step;
				if ((ahead >= 0 && d.entries[a].isClosed) || (ahead <= 0 && d.entries[b].isClosed)) break;
				if (ahead >= 0) enter(d.entries[a], rays[0]), a += step;
				if (ahead <= 0) enter(d.entries[b], rays[1]), b += step;
			}
			return met;
		};
		std::vector<uint8_t> count(places.size(), 0u); // the blocked stretches that a place is in
		for (Direction& d : directions)
		{
			constexpr size_t kRowsAtOnce = 256u;
			org::clod::ParallelFor("VoxelThinning::Strips", (d.rows.size() + kRowsAtOnce - 1u) / kRowsAtOnce, [&](size_t batch) {
				std::vector<uint32_t> stretch;
				for (size_t row = batch * kRowsAtOnce; row < std::min(d.rows.size(), (batch + 1u) * kRowsAtOnce); ++row) for (uint32_t strip = 0; strip < 3u; ++strip)
				{
					const uint32_t beside = strip == 0u ? kNone : d.next[row][strip - 1u];
					if (strip != 0u && beside == kNone) continue;
					const Row* other = strip == 0u ? nullptr : &d.rows[beside];
					if (walk(d, d.rows[row], d.rows[row].first, other, other != nullptr ? other->first : 0, raysOf(strip), 1, stretch) != all) continue;
					d.mayClose[row][strip] = 1u;
					for (const uint32_t p : stretch) std::atomic_ref(count[p]).fetch_add(1u, std::memory_order_relaxed);
				}
			});
		}
		// The place in the most stretches first, then the one in the fullest cube. Counts only fall, so a place waits in the list of its count
		// until that one's turn, and moves on if it has fallen since.
		std::vector<uint32_t> up, down;
		const auto close = [&](uint32_t place) {
			stays[places[place].cell] = 1u;
			for (Direction& d : directions)
			{
				const int64_t own = d.entryOf[place];
				const uint32_t row = d.rowOf[place], depth = d.entries[own].depth;
				d.entries[own].isClosed = true;
				// What is blocked on both sides of the place, of what was blocked as one.
				const auto divide = [&](uint32_t stripRow, uint32_t strip) {
					if (stripRow == kNone || d.mayClose[stripRow][strip] == 0u) return;
					const std::array<uint64_t, 2> rays = raysOf(strip);
					const bool isFirst = stripRow == row;
					const uint32_t beside = strip == 0u ? kNone : isFirst ? d.next[row][strip - 1u] : stripRow;
					const Row* other = beside == kNone ? nullptr : &d.rows[beside];
					int64_t from = 0, to = 0; // in the other row, the ones before and after this depth
					const Entry* level = nullptr;
					if (other != nullptr)
					{
						to = std::lower_bound(d.entries.begin() + other->first, d.entries.begin() + other->end, depth, [](const Entry& entry, uint32_t at) { return entry.depth < at; }) - d.entries.begin();
						from = to - 1;
						if (to != other->end && d.entries[to].depth == depth) level = &d.entries[to++];
						if (level != nullptr && level->isClosed) return; // divided here already
					}
					const std::array<uint64_t, 2> mine{ rays[isFirst ? 0u : 1u], rays[isFirst ? 1u : 0u] };
					const uint64_t above = walk(d, d.rows[row], own + 1, other, to, mine, 1, up), below = walk(d, d.rows[row], own - 1, other, from, mine, -1, down);
					const uint64_t besideIt = level != nullptr ? level->met & mine[1] : 0u;
					if ((above | below | besideIt | (d.entries[own].met & mine[0])) != all) return;
					if (above != all) for (const uint32_t p : up) --count[p];
					if (below != all) for (const uint32_t p : down) --count[p];
					if (besideIt != 0u) --count[level->place];
				};
				divide(row, 0u);
				for (uint32_t across = 0; across < 2u; ++across)
				{
					if (d.next[row][across] != kNone) divide(row, across + 1u);
					divide(d.before[row][across], across + 1u);
				}
			}
		};
		std::array<std::vector<uint32_t>, 16> byCount; // three rows and twelve strips at most
		for (uint32_t p = 0; p < places.size(); ++p) if (count[p] != 0u) byCount[count[p]].push_back(p);
		for (uint32_t most = static_cast<uint32_t>(byCount.size()) - 1u; most > 0u; --most)
		{
			std::ranges::sort(byCount[most], {}, [&](uint32_t p) { return std::pair(cubeRank[places[p].cell], p); });
			for (const uint32_t p : byCount[most])
			{
				if (count[p] == most) close(p);
				else if (count[p] != 0u) byCount[count[p]].push_back(p);
			}
		}
		return stays;
	}
}

namespace
{
	// The cells of a refined group in one cube, for one bone if cubes are drawn for one.
	struct Cube
	{
		std::array<uint32_t, 3> at{};
		std::vector<uint32_t> cells; // that are not drawn, along the curve
		double covers = 0.0;         // all its cells together
		double misses = 0.0;         // of what it is due, in cells
		double around = 0.0;         // what it and the cubes around it miss
		uint32_t changes = 0;
	};

	// Draws what cubes miss, in cells, until no place misses half a one. Each time, the cube around which most is missing draws
	// all of that which its cells can, and what its surroundings miss falls alike. So no area is drawn farther than a cube from where it
	// is due, and sparse cells still come together in few cubes. Surroundings weigh by a tent: half
	// for each axis along which a cube is the next one.
	void DrawAround(std::vector<Cube>& cubes, const std::vector<VoxelCell>& cells, std::vector<uint32_t>& drawn)
	{
		const auto coverage = [&](uint32_t c) { return static_cast<double>(std::clamp(cells[c].opacity, 0.0f, 1.0f)); };
		const auto name = [](uint32_t x, uint32_t y, uint32_t z) { return uint64_t{ x } << 42u | uint64_t{ y } << 21u | z; };
		std::unordered_map<uint64_t, std::vector<uint32_t>> byPlace;
		for (uint32_t k = 0; k < cubes.size(); ++k) byPlace[name(cubes[k].at[0] + 1u, cubes[k].at[1] + 1u, cubes[k].at[2] + 1u)].push_back(k);
		std::vector<std::pair<uint32_t, float>> beside; // the cubes around each one and their weights, one cube's after the other's
		std::vector<size_t> firstBeside{ 0u };
		for (const Cube& cube : cubes)
		{
			for (uint32_t k = 0; k < 27u; ++k)
			{
				const std::array<uint32_t, 3> step{ k % 3u, k / 3u % 3u, k / 9u };
				const auto there = byPlace.find(name(cube.at[0] + step[0], cube.at[1] + step[1], cube.at[2] + step[2]));
				if (there == byPlace.end()) continue;
				const float weight = (step[0] == 1u ? 1.0f : 0.5f) * (step[1] == 1u ? 1.0f : 0.5f) * (step[2] == 1u ? 1.0f : 0.5f);
				for (const uint32_t other : there->second) beside.push_back({ other, weight });
			}
			firstBeside.push_back(beside.size());
		}
		const auto eachAround = [&](uint32_t cube, const auto& visit) {
			for (size_t i = firstBeside[cube]; i < firstBeside[cube + 1u]; ++i) visit(beside[i].first, static_cast<double>(beside[i].second));
		};
		// Draws that many of a cube's cells, evenly by coverage: the fullest ones would be the inner ones.
		const auto draw = [&](std::vector<uint32_t>& of, size_t count) {
			double all = 0.0, passed = 0.0;
			for (const uint32_t c : of) all += coverage(c);
			const double step = all / static_cast<double>(count);
			std::vector<uint32_t> left;
			for (size_t i = 0, taken = 0; i < of.size(); ++i)
			{
				passed += coverage(of[i]);
				// The last ones when no more than what is still to take are left.
				const bool isNext = taken != count && (passed >= (static_cast<double>(taken) + 0.5) * step || of.size() - i <= count - taken);
				(isNext ? drawn : left).push_back(of[i]);
				taken += isNext ? 1u : 0u;
			}
			of = std::move(left);
		};
		for (uint32_t k = 0; k < cubes.size(); ++k) eachAround(k, [&](uint32_t other, double weight) { cubes[k].around += weight * cubes[other].misses; });
		struct Entry
		{
			double around = 0.0;
			uint32_t cube = 0, changes = 0;
			bool operator<(const Entry& other) const { return std::pair(around, other.cube) < std::pair(other.around, cube); }
		};
		std::priority_queue<Entry> most;
		for (uint32_t k = 0; k < cubes.size(); ++k) most.push({ cubes[k].around, k, 0u });
		std::vector<uint32_t> changed;
		while (!most.empty() && most.top().around >= 0.5)
		{
			const Entry next = most.top();
			most.pop();
			Cube& cube = cubes[next.cube];
			if (next.changes != cube.changes || cube.cells.empty()) continue;
			const size_t count = std::min(cube.cells.size(), static_cast<size_t>(std::llround(next.around)));
			draw(cube.cells, count);
			const double share = static_cast<double>(count) / next.around; // over one where it is rounded up: then places miss less than nothing
			changed.clear();
			eachAround(next.cube, [&](uint32_t other, double weight) {
				const double less = weight * share * cubes[other].misses;
				if (less == 0.0) return;
				cubes[other].misses -= less;
				eachAround(other, [&](uint32_t sees, double by) {
					cubes[sees].around -= by * less;
					changed.push_back(sees);
				});
			});
			std::ranges::sort(changed);
			changed.erase(std::ranges::unique(changed).begin(), changed.end());
			for (const uint32_t k : changed) most.push({ cubes[k].around, k, ++cubes[k].changes });
		}
	}

	// Draws what the cubes of a refined group miss, each place as near as it can: sparse things miss less than half a cell around every cube, so what is left
	// then is drawn in cubes twice as wide, and so on up to the whole group. The cubes lie along the curve.
	void DrawWhatIsMissing(std::vector<Cube>& cubes, const std::vector<VoxelCell>& cells, std::vector<uint32_t>& drawn)
	{
		if (drawn.empty()) // no group is without a cell
		{
			double all = 0.0;
			for (const Cube& cube : cubes) all += cube.misses;
			if (all < 0.5) std::ranges::max_element(cubes, {}, &Cube::covers)->misses += 1.0 - all;
		}
		while (true)
		{
			DrawAround(cubes, cells, drawn);
			if (cubes.size() == 1u) return;
			std::vector<Cube> wider;
			for (Cube& cube : cubes)
			{
				const std::array<uint32_t, 3> at{ cube.at[0] / 2u, cube.at[1] / 2u, cube.at[2] / 2u };
				if (wider.empty() || wider.back().at != at) wider.push_back({ .at = at });
				wider.back().cells.insert(wider.back().cells.end(), cube.cells.begin(), cube.cells.end());
				wider.back().misses += cube.misses;
			}
			cubes = std::move(wider);
		}
	}
}

// Which cells are drawn is measured and not guessed: docs/clod-voxel-rays.md in BasicRenderer has the rule, its constants and its known limits.
uint32_t ThinByCubes(std::vector<VoxelCell>& cells, uint32_t raysAcross, bool cubePerBone)
{
	ZoneScopedN("VoxelThinning::ThinByCubes");
	using Key = std::tuple<int32_t, uint32_t, uint32_t, uint32_t, uint32_t>; // refined group, cube, bone, place in the cube, cell
	std::vector<Key> order(cells.size());
	for (uint32_t c = 0; c < cells.size(); ++c)
	{
		const VoxelCell& cell = cells[c];
		order[c] = { cell.refinedGroup, AlongCurve(cell.x / 4u, cell.y / 4u, cell.z / 4u), cubePerBone ? cell.dominantBoneIndex : 0u, AlongCurve(cell.x % 4u, cell.y % 4u, cell.z % 4u), c };
	}
	std::ranges::sort(order);
	std::vector<std::vector<Cube>> groups;
	for (size_t i = 0; i < order.size(); ++i)
	{
		const auto cubeOf = [&](size_t at) { return std::tuple(std::get<0>(order[at]), std::get<1>(order[at]), std::get<2>(order[at])); };
		if (i == 0u || std::get<0>(order[i]) != std::get<0>(order[i - 1u])) groups.emplace_back();
		const VoxelCell& cell = cells[std::get<4>(order[i])];
		if (i == 0u || cubeOf(i) != cubeOf(i - 1u)) groups.back().push_back({ .at = { cell.x / 4u, cell.y / 4u, cell.z / 4u } });
		groups.back().back().cells.push_back(std::get<4>(order[i]));
		groups.back().back().covers += std::clamp(cell.opacity, 0.0f, 1.0f);
	}
	std::vector<const Cube*> fullest;
	for (const std::vector<Cube>& cubes : groups) for (const Cube& cube : cubes) fullest.push_back(&cube);
	std::ranges::stable_sort(fullest, std::greater{}, &Cube::covers);
	std::vector<uint32_t> cubeRank(cells.size());
	for (uint32_t rank = 0; rank < fullest.size(); ++rank) for (const uint32_t c : fullest[rank]->cells) cubeRank[c] = rank;
	const std::vector<uint8_t> stays = CloseSurfaces(cells, cubeRank, raysAcross);

	// A refined group is replaced alone, so what it is due is drawn in it.
	std::vector<std::vector<uint32_t>> drawn(groups.size());
	org::clod::ParallelFor("VoxelThinning::Groups", groups.size(), [&](size_t g) {
		for (Cube& cube : groups[g])
		{
			const auto open = std::ranges::stable_partition(cube.cells, [&](uint32_t c) { return stays[c] != 0u; });
			drawn[g].insert(drawn[g].end(), cube.cells.begin(), open.begin());
			// What closing a surface takes too much is not taken from the cubes around it.
			cube.misses = std::max(0.0, cube.covers / kSquaresOfACube - static_cast<double>(open.begin() - cube.cells.begin()));
			cube.cells.erase(cube.cells.begin(), open.begin());
		}
		DrawWhatIsMissing(groups[g], cells, drawn[g]);
	});
	std::vector<VoxelCell> kept;
	for (const std::vector<uint32_t>& of : drawn) for (const uint32_t c : of) kept.push_back(cells[c]);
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
			covered += order[c].second / kSquaresOfACube;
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
