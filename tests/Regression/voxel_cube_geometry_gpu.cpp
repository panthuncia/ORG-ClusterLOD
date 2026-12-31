// The geometry the voxel raster and the resolve share (shaders/include/clodVoxelRasterCube.hlsli): a cube's rectangle of pixels, and a
// pixel's ray through its cells. Random cubes in random views, against a reference in double precision that tests every occupied cell.
//
//   the rectangle holds every pixel whose ray hits a cell, also far from the view axis;
//   the trace hits where the reference hits, at its depth, and the cell it names is occupied and is the one the ray enters there;
//   the cube's near depth is not behind a hit;
//   a cube small enough for it, drawn cell by cell, gives each pixel the depth of the trace: no pixel more, none less;
//   in perspective and orthographic views, with a jittered projection and camera axes that are not quite of unit length.
//
// Rays that pass a cell's edge by less than a hundredth of a cell may go either way.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <random>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

constexpr uint32_t kCases = 768, kSize = 64, kPixels = kSize * kSize;
constexpr uint32_t kInputWords = 48, kOutputWords = 7u + 3u * kPixels; // rectangle, near depth, whether cell by cell and the tests that took, then depth, cell and
                                                                                  // the depth cell by cell per pixel
constexpr double kEdge = 0.01; // cells
constexpr double kNone = std::numeric_limits<double>::infinity();

const char* const kKernel = R"(
float3 TestFloat3(StructuredBuffer<uint> input, uint at) { return asfloat(uint3(input[at], input[at + 1u], input[at + 2u])); }
float4 TestFloat4(StructuredBuffer<uint> input, uint at) { return asfloat(uint4(input[at], input[at + 1u], input[at + 2u], input[at + 3u])); }

[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint> input = ResourceDescriptorHeap[TEST_INPUT];
    RWStructuredBuffer<uint> output = ResourceDescriptorHeap[TEST_OUTPUT];
    const uint at = id.x * TEST_INPUT_WORDS;
    const uint to = id.x * TEST_OUTPUT_WORDS;
    const row_major float4x4 viewInverse = float4x4(
        float4(TestFloat3(input, at), 0.0f), float4(TestFloat3(input, at + 3u), 0.0f), float4(TestFloat3(input, at + 6u), 0.0f), float4(0.0f, 0.0f, 0.0f, 1.0f));
    const row_major float4x4 projectionInverse = float4x4(
        TestFloat4(input, at + 9u), TestFloat4(input, at + 13u), TestFloat4(input, at + 17u), TestFloat4(input, at + 21u));
    VoxelRasterCells cells;
    cells.corner = TestFloat3(input, at + 25u);
    cells.edges = float3x3(TestFloat3(input, at + 28u), TestFloat3(input, at + 31u), TestFloat3(input, at + 34u));
    const uint2 mask = uint2(input[at + 37u], input[at + 38u]);
    const uint bounds = input[at + 39u];
    const bool parallel = input[at + 40u] != 0u;
    const int2 window = int2(input[at + 41u], input[at + 42u]); // the pixels looked at, in a target of the size after it
    const uint targetSize = input[at + 43u];

    const VoxelRasterCube cube = VoxelRasterViewCube(VoxelRasterTransformCells(cells, VoxelRasterWorldToView(viewInverse), 0.0f));
    const VoxelRasterScreen screen = VoxelRasterBuildScreen(projectionInverse, parallel, targetSize.xx, window, window + int(TEST_SIZE) - 1);
    int2 low;
    int2 high;
    float nearDepth;
    const bool covers = VoxelRasterCubePixels(
        screen, cube, float3(VoxelRasterBoundsMin(bounds)), float3(VoxelRasterBoundsEnd(bounds)), low, high, nearDepth);
    output[to] = covers ? uint(low.x - window.x) : 1u;
    output[to + 1u] = covers ? uint(low.y - window.y) : 1u;
    output[to + 2u] = covers ? uint(high.x - window.x) : 0u;
    output[to + 3u] = covers ? uint(high.y - window.y) : 0u;
    output[to + 4u] = asuint(nearDepth);
    const VoxelRasterCubeRays rays = VoxelRasterBuildCubeRays(cube);
    [loop]
    for (uint i = 0u; i < TEST_SIZE * TEST_SIZE; ++i)
    {
        float3 origin;
        float3 direction;
        VoxelRasterPixelRay(screen, rays, uint2(window) + uint2(i % TEST_SIZE, i / TEST_SIZE), origin, direction);
        uint cell;
        output[to + 7u + 3u * i] = asuint(VoxelRasterFirstCell(origin, direction, mask, bounds, cell));
        output[to + 8u + 3u * i] = cell;
        output[to + 9u + 3u * i] = 0x7F800000u;
    }
    VoxelRasterCellPlaces places;
    const bool direct = VoxelRasterPlaceCells(screen, cube, places);
    uint tests = 0u;
    [loop]
    for (uint cellIndex = 0u; cellIndex < 64u && direct && covers; ++cellIndex)
    {
        if ((((cellIndex < 32u ? mask.x : mask.y) >> (cellIndex & 31u)) & 1u) == 0u)
        {
            continue;
        }
        const float3 cellAt = float3(cellIndex & 3u, (cellIndex >> 2u) & 3u, cellIndex >> 4u);
        int2 first;
        int2 last;
        VoxelRasterCellPixels(places, cellAt, low, high, first, last);
        [loop]
        for (int y = first.y; y <= min(last.y, first.y + int(TEST_SIZE)); ++y)
        {
            [loop]
            for (int x = first.x; x <= min(last.x, first.x + int(TEST_SIZE)); ++x)
            {
                float3 origin;
                float3 direction;
                VoxelRasterPixelRay(screen, rays, uint2(x, y), origin, direction);
                const float depth = VoxelRasterEnterCell(origin, direction, cellAt + 0.5f);
                const uint at_ = to + 9u + 3u * (uint(y - window.y) * TEST_SIZE + uint(x - window.x));
                ++tests;
                if (depth > 0.0f)
                {
                    output[at_] = min(output[at_], asuint(depth));
                }
            }
        }
    }
    output[to + 5u] = direct ? 1u : 0u;
    output[to + 6u] = tests;
}
)";

struct Vec {
	double x = 0, y = 0, z = 0;
};
Vec operator+(Vec a, Vec b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
Vec operator-(Vec a, Vec b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
Vec operator*(Vec a, double s) { return { a.x * s, a.y * s, a.z * s }; }
double Dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec Cross(Vec a, Vec b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
Vec Unit(Vec a) { return a * (1.0 / std::sqrt(Dot(a, a))); }

struct Case {
	std::array<float, 40> f{}; // the input's floats, in its order
	uint32_t maskLow = 0, maskHigh = 0, bounds = 0;
	bool parallel = false;
	uint32_t window[2]{}, size = kSize;
	Vec At(size_t i) const { return { f[i], f[i + 1], f[i + 2] }; }
};

Case Make(std::mt19937& random, uint32_t index) {
	const auto between = [&](double a, double b) { return a + (b - a) * (random() / 4294967296.0); };
	const auto axes = [&](Vec& a, Vec& b, Vec& c) {
		a = Unit({ between(-1, 1), between(-1, 1), between(-1, 1) + 0.01 });
		b = Unit(Cross(a, { between(-1, 1), between(-1, 1) + 0.01, between(-1, 1) }));
		c = Cross(a, b);
	};
	Case test;
	test.parallel = index % 2 == 1;
	const bool wide = index % 4 >= 2;
	const bool distant = index % 3 == 2; // the widths that are drawn cell by cell, and in a wide view of many pixels
	Vec right, up, back, x, y, z;
	axes(right, up, back);
	up = up * between(0.998, 1.002);
	const double cell = between(0.02, 30.0), cellPixels = distant ? between(0.3, 2.5) : between(0.5, 10.0);
	double distance = cell * between(50.0, 3000.0), half = 32.0 * cell / cellPixels;
	if (!test.parallel) {
		if (wide && distant) {
			half = 1.2, test.size = 4096, distance = cell / cellPixels * test.size / (2.0 * half);
			for (uint32_t& at : test.window) at = random() % (test.size - kSize);
		}
		else if (wide) distance = half, half = 1.0; // a view of 90 degrees, the cube near its edge
		else half /= distance;
	}
	distance = std::max(distance, 5.0 * cell);
	// The window's middle and half its width, as shares of half the view.
	const double middleX = (test.window[0] + kSize * 0.5) / test.size * 2.0 - 1.0, middleY = 1.0 - (test.window[1] + kSize * 0.5) / test.size * 2.0;
	const double share = double(kSize) / test.size;
	const double jitterX = between(-1, 1) / test.size * half, jitterY = between(-1, 1) / test.size * half;
	const float inverse[16] = { static_cast<float>(half), 0, 0, 0, 0, static_cast<float>(half), 0, 0, 0, 0, test.parallel ? -1.0e5f : 0.0f,
		test.parallel ? 0.0f : 10.0f, static_cast<float>(jitterX), static_cast<float>(jitterY), test.parallel ? -0.1f : -1.0f, test.parallel ? 1.0f : 0.0f };
	axes(x, y, z);
	x = x * cell, y = y * (cell * between(0.8, 1.2)), z = z * (index % 8 < 2 ? -cell : cell);
	const double spread = half * (test.parallel ? 1.0 : distance);
	const Vec middle = right * ((middleX + between(-1, 1) * share) * spread) + up * ((middleY + between(-1, 1) * share) * spread) - back * distance;
	const Vec corner = middle - (x + y + z) * 2.0;
	const auto put = [&](size_t at, Vec v) { test.f[at] = static_cast<float>(v.x), test.f[at + 1] = static_cast<float>(v.y), test.f[at + 2] = static_cast<float>(v.z); };
	put(0, right), put(3, up), put(6, back), put(25, corner), put(28, x), put(31, y), put(34, z);
	std::copy(std::begin(inverse), std::end(inverse), test.f.begin() + 9);
	do {
		test.maskLow = random() & random(), test.maskHigh = random() & random();
		if (index % 3 == 0) test.maskLow &= random() & random(), test.maskHigh &= random() & random();
	} while ((test.maskLow | test.maskHigh) == 0u);
	uint32_t low[3] = { 3, 3, 3 }, high[3] = { 0, 0, 0 };
	for (uint32_t i = 0; i < 64; ++i) {
		if (((i < 32 ? test.maskLow : test.maskHigh) >> (i % 32) & 1u) == 0u) continue;
		const uint32_t at[3] = { i & 3u, i >> 2 & 3u, i >> 4 };
		for (int k = 0; k < 3; ++k) low[k] = std::min(low[k], at[k]), high[k] = std::max(high[k], at[k]);
	}
	test.bounds = low[0] | low[1] << 2 | low[2] << 4 | high[0] << 6 | high[1] << 8 | high[2] << 10;
	return test;
}

// Where the pixel's ray enters a cell grown by margin on each side, in depth; kNone when it passes by.
struct Ray {
	std::array<double, 3> origin{}, direction{}; // cell coordinates, per unit of depth
	double Enter(uint32_t cell, double margin) const {
		const double at[3] = { double(cell & 3u), double(cell >> 2 & 3u), double(cell >> 4) };
		double enter = 0.0, leave = kNone;
		for (int k = 0; k < 3; ++k) {
			const double a = (at[k] - margin - origin[k]) / direction[k], b = (at[k] + 1.0 + margin - origin[k]) / direction[k];
			enter = std::max(enter, std::min(a, b)), leave = std::min(leave, std::max(a, b));
		}
		return enter < leave ? enter : kNone;
	}
};

Ray PixelRay(const Case& test, uint32_t pixelX, uint32_t pixelY) {
	const double x = (test.window[0] + pixelX + 0.5) / test.size * 2.0 - 1.0, y = 1.0 - (test.window[1] + pixelY + 0.5) / test.size * 2.0;
	std::array<double, 4> clip{};
	for (int k = 0; k < 4; ++k) clip[k] = x * test.f[9 + k] + y * test.f[13 + k] + test.f[17 + k] + test.f[21 + k];
	const Vec right = test.At(0), up = test.At(3), back = test.At(6);
	Vec origin{}, direction = back * -1.0;
	if (test.parallel) origin = right * (clip[0] / clip[3]) + up * (clip[1] / clip[3]);
	else direction = right * (clip[0] / -clip[2]) + up * (clip[1] / -clip[2]) - back;
	const Vec edges[3] = { test.At(28), test.At(31), test.At(34) }, relative = origin - test.At(25);
	const double volume = Dot(edges[0], Cross(edges[1], edges[2]));
	Ray ray;
	for (int k = 0; k < 3; ++k) {
		const Vec across = Cross(edges[(k + 1) % 3], edges[(k + 2) % 3]) * (1.0 / volume);
		ray.origin[k] = Dot(relative, across), ray.direction[k] = Dot(direction, across);
	}
	return ray;
}

int Run() {
	std::string cube = ReadText(VOXEL_RASTER_CUBE);
	const std::string include = "#include \"CLodShaders/include/clodStructs.hlsli\"";
	Require(cube.find(include) != std::string::npos, "the cube's header does not include clodStructs.hlsli");
	cube.replace(cube.find(include), include.size(), vsm_review::Block(ReadText(CLOD_STRUCTS), "struct ClusterLODAssemblyTransform"));
	const std::string text = "#define TEST_OUTPUT " + std::to_string(Gpu::Uav(0)) + "u\n#define TEST_INPUT " + std::to_string(Gpu::Srv(1)) +
		"u\n#define TEST_INPUT_WORDS " + std::to_string(kInputWords) + "u\n#define TEST_OUTPUT_WORDS " + std::to_string(kOutputWords) + "u\n#define TEST_SIZE " +
		std::to_string(kSize) + "u\n" + cube + kKernel;
	std::mt19937 random(20261231u);
	std::vector<Case> tests;
	std::vector<uint32_t> input(kCases * kInputWords);
	for (uint32_t i = 0; i < kCases; ++i) {
		tests.push_back(Make(random, i));
		const Case& test = tests.back();
		uint32_t* words = &input[i * kInputWords];
		for (size_t k = 0; k < 37; ++k) words[k] = std::bit_cast<uint32_t>(test.f[k]);
		words[37] = test.maskLow, words[38] = test.maskHigh, words[39] = test.bounds, words[40] = test.parallel ? 1u : 0u, words[41] = test.window[0], words[42] = test.window[1], words[43] = test.size;
	}
	Gpu gpu;
	const auto pipeline = gpu.Compile("VoxelCubeGeometry", "CSMain", text, {});
	gpu.MakeWords(0, kCases * kOutputWords);
	gpu.MakeWords(1, kCases * kInputWords);
	gpu.Write(1, input);
	gpu.Run(pipeline.Get(), {}, { kCases, 1u, 1u });
	const auto output = gpu.Read(0);

	uint32_t direct = 0, directTests = 0, directHits = 0, directEdges = 0, directMissed = 0, directInvented = 0, directDepth = 0, directDiffers = 0;
	uint32_t hits[2]{}, passes[2]{}, edges = 0, outside = 0, missed = 0, invented = 0, wrongCell = 0, wrongDepth = 0, behind = 0;
	for (uint32_t i = 0; i < kCases; ++i) {
		const Case& test = tests[i];
		const uint32_t* words = &output[i * kOutputWords];
		const double nearDepth = std::bit_cast<float>(words[4]);
		const bool cellByCell = words[5] != 0u;
		direct += cellByCell, directTests += words[6];
		for (uint32_t p = 0; p < kPixels; ++p) {
			const uint32_t x = p % kSize, y = p / kSize;
			const bool inside = x >= words[0] && y >= words[1] && x <= words[2] && y <= words[3];
			const Ray ray = PixelRay(test, x, y);
			double sure = kNone, possible = kNone; // the first cell entered, shrunk and grown
			for (uint32_t cell = 0; cell < 64; ++cell) {
				if (((cell < 32 ? test.maskLow : test.maskHigh) >> (cell % 32) & 1u) == 0u) continue;
				sure = std::min(sure, ray.Enter(cell, -kEdge)), possible = std::min(possible, ray.Enter(cell, kEdge));
			}
			// Half a cell along the ray, in depth: a cell's edge moves a grazing ray's entry by far more than the edge.
			const double speed = std::sqrt(ray.direction[0] * ray.direction[0] + ray.direction[1] * ray.direction[1] + ray.direction[2] * ray.direction[2]);
			const double tolerance = 0.05 / speed;
			const double depth = std::bit_cast<float>(words[7 + 3 * p]);
			const uint32_t cell = words[8 + 3 * p];
			const bool hit = depth > 0.0;
			if (cellByCell) {
				const double own = std::bit_cast<float>(words[9 + 3 * p]);
				const bool ownHit = own != kNone;
				directHits += ownHit;
				directDiffers += ownHit != hit || (hit && std::abs(own - depth) > tolerance);
				if (sure != kNone) directMissed += !ownHit, directDepth += ownHit && own > sure + tolerance;
				else if (possible == kNone) directInvented += ownHit;
				else ++directEdges;
				directDepth += ownHit && possible != kNone && own < possible - tolerance;
			}
			if (sure != kNone) {
				++hits[test.parallel];
				outside += !inside, missed += !hit;
				wrongDepth += hit && depth > sure + tolerance;
			} else if (possible == kNone) {
				passes[test.parallel] += inside;
				invented += hit;
			} else ++edges;
			if (hit && possible != kNone) {
				const bool occupied = cell < 64 && ((cell < 32 ? test.maskLow : test.maskHigh) >> (cell % 32) & 1u) != 0u;
				const double enter = occupied ? ray.Enter(cell, kEdge) : kNone;
				wrongCell += enter == kNone;
				wrongDepth += enter != kNone && (depth < enter - tolerance || depth < possible - tolerance);
				behind += inside && nearDepth > depth + tolerance;
			}
		}
	}
	std::printf("perspective: %u hits, %u misses in the rectangles; orthographic: %u and %u; %u at an edge\n", hits[0], passes[0], hits[1], passes[1], edges);
	std::printf("cell by cell: %u cubes, %u tests, %u hits, %u pixels at an edge; %u pixels are not as the trace has them\n", direct, directTests, directHits, directEdges, directDiffers);
	if (direct < 200u || directHits < 5000u || directDiffers > directHits / 200u) {
		std::puts("BUG: cubes drawn cell by cell are too few or differ from the trace");
		return 1;
	}
	if (directMissed + directInvented + directDepth != 0u) {
		std::printf("BUG, cell by cell: %u hits missed, %u invented, %u at a wrong depth\n", directMissed, directInvented, directDepth);
		return 1;
	}
	if (hits[0] < 5000u || hits[1] < 5000u || passes[0] < 2000u || passes[1] < 2000u || edges > (hits[0] + hits[1]) / 5u) {
		std::puts("CONTROL broken: the cases do not hold enough hits and misses");
		return 2;
	}
	if (outside + missed + invented + wrongCell + wrongDepth + behind != 0u) {
		std::printf("BUG: %u hits outside the rectangle, %u hits not traced, %u traced past the cells, %u in a wrong cell, %u at a wrong depth, "
					"%u before the cube's near depth\n",
			outside, missed, invented, wrongCell, wrongDepth, behind);
		return 1;
	}
	std::puts("ok");
	return 0;
}

} // namespace

int main() {
	try {
		return Run();
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
