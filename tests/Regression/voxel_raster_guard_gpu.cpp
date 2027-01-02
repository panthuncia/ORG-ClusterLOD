// The voxel raster (shaders/voxelSoftwareRaster.hlsl) with cubes that cover much of the screen, and with bad data. The kernels are the
// production file's own text over a small scene: one page, one camera, and a bone matrix that moves the cubes.
//
//   A large cube is cut into tiles that groups of a second dispatch draw. Every pixel must be what one group gives that traces all of
//   the cube: the same shader with CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS at a whole view. In a view, and in the pages of a shadow.
//   A bone matrix that is not a number, is infinite or too large for a float's range: no pixel is traced, and the cube is counted.
//   A matrix that is large but usable, a view that does not exist and pages of random bits: no group traces more than its share.
//   More tiles than the list holds: the dispatch stays within the list, and the cubes that lost pixels are counted.
//
// A traced pixel is one that VOXEL_RASTER_QUEUED_PIXELS counts. argv[1]: another voxelSoftwareRaster.hlsl. One from before the tiles
// traces everything in the first dispatch.
// Runs on WARP only (the test sets BR_GPU_TESTS_WARP). Returns 0 pass, 1 bug, 2 broken control or setup.
#include <chrono>
#include <cstdlib>
#include <exception>
#include <limits>
#include <random>

#include "voxel_raster_scene.h"

namespace {

using namespace limits_test;
using namespace voxel_raster_test;

void Print(const char* name, const Result& r) {
	std::printf("%-34s traced %8llu + %8llu in %5u tiles, drawn %7u, rejected %u, split %u, cut %u, %.0f ms\n", name, static_cast<unsigned long long>(r.traced),
		static_cast<unsigned long long>(r.tracedInTiles), r.tileGroups, r.Drawn(), r.rejected, r.split, r.cut, r.milliseconds);
}

int Run(const std::string& path) {
	Gpu gpu;
	bool isWarp = false;
	slab_gpu_test::TestDevice(isWarp);
	Require(isWarp, "the device is not WARP");

	const std::string source = ReadText(path.c_str());
	Raster view(gpu, source, false, false), whole(gpu, source, false, true);
	int bugs = 0;
	const auto same = [&](const char* name, Raster& raster, Raster& reference, const Scenario& test, bool large, uint64_t most) {
		const Result got = raster.Run(test), expected = reference.Run(test);
		Print(name, got);
		if (expected.Drawn() == 0u) throw std::runtime_error(std::string(name) + ": the reference drew nothing");
		if (got.image != expected.image) {
			std::printf("BUG %s: the picture is not that of a cube traced as a whole (%u pixels, expected %u)\n", name, got.Drawn(), expected.Drawn());
			++bugs;
		}
		if (raster.Tiled() && ((got.split != 0u) != large || got.rejected != 0u || got.cut != 0u)) {
			std::printf("BUG %s: expected the cube %s, none rejected and none cut\n", name, large ? "in tiles" : "whole");
			++bugs;
		}
		if (got.traced > most) {
			std::printf("BUG %s: a group traced %llu pixels, expected at most %llu\n", name, static_cast<unsigned long long>(got.traced), static_cast<unsigned long long>(most));
			++bugs;
		}
	};
	same("far cube", view, whole, { .bone = Move(0, 0, -100) }, false, kMostTraced);
	same("cube of 100 pixels", view, whole, { .bone = Move(3, 1, -16) }, false, kMostTraced);
	same("near cube", view, whole, { .bone = Move(3, 1, -7) }, true, 0);
	same("near cube past the edge", view, whole, { .bone = Move(-5, 3, -7) }, true, 0);
	same("cube around the camera", view, whole, { .bone = Move(0.3f, 0.2f, 0.1f) }, true, 0);
	same("8 cubes around the camera", view, whole, { .bone = Move(0.3f, 0.2f, 0.1f), .cubes = 8 }, true, 0);
	{
		Raster shadow(gpu, source, true, false), shadowWhole(gpu, source, true, true);
		const float at = (1024.0f / 16384.0f * 2.0f - 1.0f) * 100.0f;
		same("shadow in one page", shadow, shadowWhole, { .bone = Move(at, -at, -50), .width = 0.2f }, false, kMostTraced);
		same("shadow over 14 x 14 pages", shadow, shadowWhole, { .bone = Move(at, -at, -50), .width = 5.0f }, true, 0);
	}

	const float nan = std::numeric_limits<float>::quiet_NaN(), infinite = std::numeric_limits<float>::infinity();
	Matrix oneNan = Move(0, 0, -100), infinitePlace = Move(0, 0, -100), infiniteSide = Move(0, 0, -100);
	oneNan[5] = nan;
	infinitePlace[14] = -infinite;
	infiniteSide[12] = infinite;
	const struct {
		const char* name;
		Matrix bone;
	} bad[] = { { "every element NaN", All(nan) }, { "one NaN", oneNan }, { "every element infinite", All(infinite) }, { "infinitely far", infinitePlace },
		{ "infinitely far aside", infiniteSide }, { "scale 1e30", Move(0, 0, -100, 1e30f) }, { "every element 1e30", All(1e30f) }, { "scale 1e15", Move(0, 0, -100, 1e15f) } };
	for (const auto& [name, bone] : bad)
		for (const uint32_t cubes : { 1u, 128u }) {
			const Result got = view.Run({ .bone = bone, .cubes = cubes });
			Print((std::string(name) + (cubes == 1u ? "" : ", 128 cubes")).c_str(), got);
			if (got.traced + got.tracedInTiles != 0u || got.Drawn() != 0u) {
				std::printf("BUG %s: expected no traced pixel\n", name);
				++bugs;
			} else if (view.Tiled() && got.rejected != (std::isinf(bone[12] + bone[14]) && bone[0] == 1.0f ? 0u : cubes)) { // infinitely far with a size is out of sight
				std::printf("BUG %s: expected %u rejected cubes, got %u\n", name, cubes, got.rejected);
				++bugs;
			} else if (view.Tiled() && (got.recorded != got.rejected || (got.rejected != 0u && std::bit_cast<uint32_t>(got.recordedBone) != std::bit_cast<uint32_t>(bone[0])))) {
				std::printf("BUG %s: of %u rejected cubes %u were recorded, the first with a matrix that begins with %g\n", name, got.rejected, got.recorded, got.recordedBone);
				++bugs;
			}
		}
	same("scale 1e6", view, whole, { .bone = Move(0, 0, -100, 1e6f) }, true, 0);

	const auto bounded = [&](const char* name, const Scenario& test) {
		const Result got = view.Run(test);
		Print(name, got);
		if (got.traced > kMostTraced || got.tracedInTiles > uint64_t{ got.tileGroups } * 65536u) {
			std::printf("BUG %s: a group traced more than %u pixels\n", name, kMostTraced);
			++bugs;
		}
	};
	bounded("a view that does not exist", { .bone = Move(0, 0, -5), .cubes = 128, .view = 0x12345u });
	std::mt19937 random(7);
	for (uint32_t i = 0; i < 6; ++i) {
		Scenario test{ .bone = Move(-2000, -2000, -4100), .cubes = 0xFFFFFFF0u }; // the grid of 4096 cells lies before the camera
		test.slab.resize(128u * 8u);
		for (auto& word : test.slab) word = random();
		if (i % 2u) test.width = std::bit_cast<float>(random());
		bounded("page of random bits", test);
	}

	if (view.Tiled()) {
		const Result got = view.Run({ .bone = Move(0.3f, 0.2f, 0.1f), .cubes = 128, .clusters = 64, .draw = false });
		Print("8192 cubes around the camera", got);
		const uint32_t wanted = 64u * 128u * 6u; // 3 x 2 tiles each
		if (wanted <= kTileCapacity) throw std::runtime_error("the list of tiles does not overflow");
		if (got.tileGroups != kTileCapacity || got.split != 64u * 128u || got.cut < (wanted - kTileCapacity) / 6u || got.cut > (wanted - kTileCapacity) / 6u + 2u || got.traced != 0u) {
			std::printf("BUG overflow: expected %u tiles and about %u cut cubes\n", kTileCapacity, (wanted - kTileCapacity) / 6u);
			++bugs;
		}
	}
	if (!bugs) std::puts("PASS");
	return bugs ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
	_putenv_s("BR_GPU_TESTS_WARP", "1");
	int result = 2;
	try {
		result = Run(argc > 1 ? argv[1] : VOXEL_RASTER_SHADER);
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
