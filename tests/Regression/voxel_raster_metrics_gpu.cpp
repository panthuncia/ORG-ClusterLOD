// The voxel raster's metrics (clodVoxelRasterMetrics.h) against cubes that can be counted by hand: a cube, two behind each other, one behind
// triangles, one behind an earlier phase's voxels, one off the screen, one between the pixels, one whose rays all miss, and a large one. The
// camera looks along parallel rays with 10 pixels to a unit, so every number below follows from the cubes' sizes. Then the sums that
// CLodVoxelRasterMetrics.cpp checks, and mistakes planted in the shader, each of which must show.
// Runs on WARP only, as voxel_raster_guard_gpu.cpp. Returns 0 pass, 1 bug, 2 setup.
#include <cstdlib>
#include <exception>
#include <map>

#include <nlohmann/json.hpp>

#include <ORGClusterLOD/Runtime/CLodVoxelRasterMetrics.h>

#include "voxel_raster_scene.h"

namespace {

using namespace limits_test;
using namespace voxel_raster_test;
using Json = nlohmann::json;

constexpr uint64_t kAll = ~uint64_t{ 0 };
constexpr uint64_t kLayer = 0xFFFF; // the farthest 16 cells: a cell's number is x + 4 y + 16 z, and the camera looks down the z axis
uint64_t Cell(uint32_t x, uint32_t y, uint32_t z) { return uint64_t{ 1 } << (x + 4u * y + 16u * z); }

// A cube at a place in cubes, with its cells and their bounds.
void Add(std::vector<uint32_t>& slab, std::array<uint32_t, 3> place, uint64_t cells) {
	std::array<uint32_t, 3> low{ 3, 3, 3 }, high{};
	for (uint32_t i = 0; i < 64; ++i)
		if (cells >> i & 1u)
			for (uint32_t a = 0; a < 3; ++a) {
				const uint32_t at = i >> 2u * a & 3u;
				low[a] = std::min(low[a], at);
				high[a] = std::max(high[a], at);
			}
	const uint32_t bounds = low[0] | low[1] << 2 | low[2] << 4 | high[0] << 6 | high[1] << 8 | high[2] << 10;
	slab.insert(slab.end(), { place[0] | place[1] << 10 | place[2] << 20, 0u, static_cast<uint32_t>(cells), static_cast<uint32_t>(cells >> 32), 0u, 0u, 0u, bounds });
}

struct Case {
	const char* name;
	Scenario scene;
	std::map<std::string, uint64_t> expected; // by JSON pointer under camera/phase1
	bool sums = true; // whether all sums hold: not with pixels of an earlier phase, which the first phase never has
};

std::vector<Case> Cases() {
	std::vector<Case> cases;
	const auto add = [&](const char* name, float cellPixels, std::initializer_list<std::pair<std::array<uint32_t, 3>, uint64_t>> cubes, std::map<std::string, uint64_t> expected) -> Case& {
		Scenario scene{ .bone = Move(0, 0, -100), .width = cellPixels / 10.0f, .cubes = static_cast<uint32_t>(cubes.size()), .parallel = true };
		for (const auto& [place, cells] : cubes) Add(scene.slab, place, cells);
		return cases.emplace_back(name, scene, std::move(expected));
	};
	// 16 x 16 pixels, each ray ends in the first cell.
	add("a cube", 4, { { { 0, 0, 0 }, kAll } },
		{ { "cubes", 1 }, { "cells", 64 }, { "cubes_direct", 0 }, { "box_pixels", 256 }, { "covered_pixels", 256 }, { "final_pixels", 256 }, { "picture_pixels", 256 },
			{ "pixel_tests", 256 }, { "tests_behind", 0 }, { "rays", 256 }, { "rays_traced", 256 }, { "rays_missed", 0 }, { "cell_steps", 256 }, { "writes", 256 },
			{ "nearest_at_the_time", 256 }, { "clusters", 1 }, { "cubes_by_fate/visible", 1 }, { "clusters_by_fate/visible", 1 }, { "rays_by_cell_steps/1", 256 },
			{ "by_cell_pixels/4-8/cubes", 1 }, { "by_cell_size/1~14-1~12/final_pixels", 256 } });
	// The far layer and one cell of the near one: 16 rays end in that cell, the other 240 go through three empty ones first.
	add("a cube to look through", 4, { { { 0, 0, 0 }, kLayer | Cell(1, 2, 3) } },
		{ { "cells", 17 }, { "final_pixels", 256 }, { "rays", 256 }, { "cell_steps", 16 + 240 * 4 }, { "rays_by_cell_steps/1", 16 }, { "rays_by_cell_steps/4", 240 } });
	// Two cells in opposite corners: the box has 256 pixels and the cells 32. A ray that misses leaves after all four layers.
	add("a cube with two cells", 4, { { { 0, 0, 0 }, Cell(0, 0, 0) | Cell(3, 3, 3) } },
		{ { "box_pixels", 256 }, { "covered_pixels", 32 }, { "final_pixels", 32 }, { "rays", 256 }, { "rays_missed", 224 }, { "writes", 32 }, { "cell_steps", 16 + 240 * 4 } });
	// A cell a pixel: each is a ray against that cell. The cells come far ones first, so nothing is behind yet.
	add("a cube drawn cell by cell", 1, { { { 0, 0, 0 }, kAll } },
		{ { "cubes_direct", 1 }, { "cubes_behind", 0 }, { "cube_test_reads", 1 }, { "pixel_tests", 64 }, { "tests_behind", 0 }, { "rays", 64 }, { "rays_traced", 0 },
			{ "cell_steps", 64 }, { "writes", 64 }, { "box_pixels", 16 }, { "covered_pixels", 16 }, { "final_pixels", 16 }, { "picture_pixels", 16 } });
	// Which of the two is drawn first is open, what the picture shows is not.
	add("two cubes behind each other", 4, { { { 0, 0, 0 }, kAll }, { { 0, 0, 1 }, kAll } },
		{ { "cubes", 2 }, { "box_pixels", 512 }, { "covered_pixels", 512 }, { "final_pixels", 256 }, { "picture_pixels", 256 }, { "pixel_tests", 512 }, { "cubes_by_fate/visible", 1 },
			{ "cubes_by_fate/behind_same_phase", 1 }, { "clusters", 1 }, { "clusters_by_fate/visible", 1 } });
	add("two cubes side by side", 4, { { { 0, 0, 0 }, kAll }, { { 1, 0, 0 }, kAll } }, { { "final_pixels", 512 }, { "writes", 512 }, { "cubes_by_fate/visible", 2 } });
	add("a cube behind triangles", 4, { { { 0, 0, 0 }, kAll } },
		{ { "pixel_tests", 256 }, { "tests_behind", 256 }, { "rays", 0 }, { "writes", 0 }, { "covered_pixels", 256 }, { "final_pixels", 0 }, { "picture_pixels", 0 },
			{ "cubes_by_fate/behind_before", 1 }, { "clusters_by_fate/behind_before", 1 } }).scene.trianglesBefore = true;
	add("a small cube behind triangles", 1, { { { 0, 0, 0 }, kAll } },
		{ { "cubes_direct", 1 }, { "cubes_behind", 1 }, { "cube_test_reads", 0 }, { "pixel_tests", 16 }, { "tests_behind", 16 }, { "rays", 0 }, { "cubes_by_fate/behind_before", 1 } })
		.scene.trianglesBefore = true;
	// 16 columns of pixels over the cube's 8 right ones and 8 beside it.
	Case& before = add("a cube half behind earlier voxels", 4, { { { 0, 0, 0 }, kAll } },
		{ { "tests_behind", 128 }, { "rays", 128 }, { "final_pixels", 128 }, { "picture_pixels", 128 + 16 * 400 }, { "cubes_by_fate/visible", 1 } });
	before.scene.drawnBefore = 16;
	before.sums = false;
	add("a cube off the screen", 4, { { { 100, 0, 0 }, kAll } },
		{ { "cubes", 1 }, { "cells", 64 }, { "box_pixels", 0 }, { "pixel_tests", 0 }, { "picture_pixels", 0 }, { "cubes_by_fate/off_screen", 1 }, { "clusters_by_fate/off_screen", 1 } });
	// 0.4 pixels wide around a corner of four pixels.
	add("a cube between the pixels", 0.1f, { { { 0, 0, 0 }, kAll } },
		{ { "box_pixels", 0 }, { "pixel_tests", 0 }, { "cubes_by_fate/between_pixels", 1 }, { "by_cell_pixels/<0.5/cubes", 1 } });
	// 2.4 pixels wide: the four pixels' centers lie half a pixel from its middle, in the second and third cells. Those are empty.
	add("a cube that all rays miss", 0.6f, { { { 0, 0, 0 }, Cell(0, 0, 0) | Cell(3, 3, 3) } },
		{ { "box_pixels", 4 }, { "covered_pixels", 0 }, { "writes", 0 }, { "cubes_by_fate/rays_missed", 1 }, { "clusters_by_fate/rays_missed", 1 } });
	// 320 x 320 pixels: cut into tiles, and not looked at afterwards.
	add("a large cube", 80, { { { 0, 0, 0 }, kAll } },
		{ { "cubes", 1 }, { "pixel_tests", 102400 }, { "rays", 102400 }, { "writes", 102400 }, { "picture_pixels", 102400 }, { "final_pixels", 0 }, { "cubes_by_fate/large", 1 } });
	// 80 x 80 pixels: the whole wave traces it.
	add("a cube for the whole wave", 20, { { { 0, 0, 0 }, kAll }, { { 0, 0, 1 }, kAll } },
		{ { "pixel_tests", 12800 }, { "box_pixels", 12800 }, { "final_pixels", 6400 }, { "picture_pixels", 6400 }, { "cubes_by_fate/visible", 1 },
			{ "cubes_by_fate/behind_same_phase", 1 }, { "by_cell_pixels/>=8/final_pixels", 6400 } });
	// Cubes of both kinds, for the sums.
	Case& many = add("128 cubes in 3 clusters", 1, {}, { { "cubes", 384 }, { "clusters", 3 } });
	for (uint32_t i = 0; i < 128; ++i) Add(many.scene.slab, { i * 7u % 11u, i * 5u % 13u, i % 9u }, kAll / 0xFFu * (i + 1u));
	many.scene.cubes = 128;
	many.scene.clusters = 3;
	return cases;
}

// The lanes' share: two cubes drawn cell by cell, 64 pixels and one, by two of the 32 lanes.
int LaneShare(Raster& raster) {
	Scenario scene{ .bone = Move(0, 0, -100), .width = 0.1f, .cubes = 2, .parallel = true };
	Add(scene.slab, { 0, 0, 0 }, kAll);
	Add(scene.slab, { 1, 0, 0 }, Cell(0, 0, 0));
	const Json json = Json::parse(org::clod::CLodVoxelRasterMetricsToJson(raster.Run(scene).metrics));
	const double share = json["camera"]["phase1"]["ratios"].value("lanes_at_work_share", 0.0), expected = 65.0 / (32.0 * 64.0);
	if (std::abs(share - expected) < 1e-9) return 0;
	std::printf("  lanes at work: %g, expected %g\n", share, expected);
	return 1;
}

// Clusters in the same place have the same depth, and which of them a pixel gets depends on the order: then only the depths count.
bool SamePicture(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, bool owners) {
	if (owners) return a == b;
	for (size_t i = 1; i < a.size(); i += 2)
		if (a[i] >> 1 != b[i] >> 1) return false;
	return a.size() == b.size();
}

// How many of the cases and sums fail.
int Failures(Raster& raster, const std::vector<Case>& cases, bool print) {
	int failures = 0;
	for (const Case& test : cases) {
		const Json json = Json::parse(org::clod::CLodVoxelRasterMetricsToJson(raster.Run(test.scene).metrics));
		const Json& phase = json["camera"]["phase1"];
		for (const auto& [name, value] : test.expected) {
			const Json::json_pointer at("/" + name);
			const uint64_t got = phase.contains(at) ? phase[at].get<uint64_t>() : ~uint64_t{ 0 };
			if (got == value) continue;
			if (print) std::printf("  %s: %s is %lld, expected %llu\n", test.name, name.c_str(), static_cast<long long>(got), static_cast<unsigned long long>(value));
			++failures;
		}
		if (test.sums == json["checks"].empty()) continue;
		if (print) std::printf("  %s: sums: %s\n", test.name, json["checks"].dump().substr(0, 600).c_str());
		++failures;
	}
	return failures;
}

int Run() {
	Gpu gpu;
	bool isWarp = false;
	slab_gpu_test::TestDevice(isWarp);
	Require(isWarp, "the device is not WARP");
	const std::string source = ReadText(VOXEL_RASTER_SHADER);
	const std::vector<Case> cases = Cases();
	int bugs = 0;
	{
		Raster raster(gpu, source, false, false, true), plain(gpu, source, false, false);
		bugs += Failures(raster, cases, true) + LaneShare(raster);
		for (const Case& test : cases)
			if (const auto with = raster.Run(test.scene).image, without = plain.Run(test.scene).image; !SamePicture(with, without, test.scene.clusters == 1u)) {
				std::printf("  %s: the metrics change the picture\n", test.name);
				++bugs;
			}
		std::printf("%zu cases, %d failures\n", cases.size(), bugs);
	}
	{
		// A shadow: a cube of 16 x 16 texels in a page that takes it, and one in a page that does not.
		Raster shadow(gpu, source, true, false, true);
		for (const bool taken : { true, false }) {
			const float texel = 200.0f / 16384.0f, x = (128.0f * (taken ? 1.0f : 0.0f) + 64.0f) * texel - 100.0f, y = 100.0f - 64.0f * texel;
			const Json json = Json::parse(org::clod::CLodVoxelRasterMetricsToJson(shadow.Run({ .bone = Move(x, y, -50), .width = 4.0f * texel }).metrics));
			const Json& phase = json["shadow"]["phase1"];
			const uint64_t pixels = taken ? 256u : 0u;
			if (phase["final_pixels"] != pixels || phase["writes"] != pixels || phase["cubes_by_fate"][taken ? "visible" : "no_page"] != 1u || !json["checks"].empty()) {
				std::printf("  shadow, page %s: final %s, writes %s, fates %s, sums %s\n", taken ? "drawn" : "not drawn", phase["final_pixels"].dump().c_str(),
					phase["writes"].dump().c_str(), phase["cubes_by_fate"].dump().c_str(), json["checks"].dump().substr(0, 400).c_str());
				++bugs;
			}
		}
	}

	const auto withFiles = [&] {
		std::string text = source;
		for (const char* file : { "clodVoxelRasterMetrics.hlsli", "clodVoxelRasterExamine.hlsli" })
			Replace(text, std::string("#include \"CLodShaders/include/") + file + "\"", ReadText((std::string(CLOD_SHADER_INCLUDE_DIR) + file).c_str()));
		return text;
	};
	const struct {
		const char *name, *from, *to;
	} mistakes[] = {
		{ "every covered pixel is final", "found.final += mine ? 1u : 0u;", "found.final += 1u;" },
		{ "the picture counts triangles too", "&& CLodVisibleClusterIsVoxel(CLodLoadVisibleClusterPacked(visibleClusters, owner)))\n        {\n            InterlockedAdd", ")\n        {\n            InterlockedAdd" },
		{ "voxels from before count as this phase's", "owner >= firstCluster", "owner < firstCluster" },
		{ "steps of a traced ray are not counted", "VoxelMetricAdd(CLOD_VM_CELL_STEPS, steps);", "" },
		{ "a large cube's pixels go to each lane's bin", "g_voxelMetricBins = ownerBins;\n            VoxelRasterCountFound", "VoxelRasterCountFound" },
		{ "a cube off the screen counts as between the pixels", "return !somewhere && inside ?", "return somewhere || inside ?" },
		{ "misses are not counted", "case WG_COUNTER_VOXEL_RASTER_DDA_MISSES: VoxelMetricAdd(CLOD_VM_RAYS_MISSED, value); break;", "" },
	};
	for (const auto& [name, from, to] : mistakes) {
		std::string text = withFiles();
		Replace(text, from, to);
		Raster raster(gpu, text, false, false, true);
		const int found = Failures(raster, cases, false);
		std::printf("planted: %s: %d failures\n", name, found);
		if (found == 0) {
			std::printf("BUG the cases do not notice it\n");
			++bugs;
		}
	}
	if (!bugs) std::puts("PASS");
	return bugs ? 1 : 0;
}

} // namespace

int main() {
	_putenv_s("BR_GPU_TESTS_WARP", "1");
	int result = 2;
	try {
		result = Run();
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
