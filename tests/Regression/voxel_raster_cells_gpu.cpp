// Cubes drawn cell by cell (VoxelRasterDrawCells, voxelSoftwareRaster.hlsl): the cells of 32 cubes are dealt out over 32 lanes, 32 cells at a
// time. No cell may be lost or drawn twice, wherever a cube's cells begin and end in that row. The reference is the same shader with every cube
// traced (CLOD_VOXEL_RASTER_DIRECT_CELL_PIXELS 0), which deals nothing out.
// The cubes lie side by side, a cube seen by rays along its z axis: where a cell is a pixel wide each cell is tested once, so the tests count the
// cells, those behind others too. Then mistakes planted in the shader, each of which must show.
// WARP's waves are too small for the shader, so the test's own functions stand for the wave operations, and a fault DXC makes with the real ones does
// not show in the pictures. One did happen: WaveActiveBallot(a && b) became a branch on a with a ballot on each side, and lanes without cells counted
// only each other. So the kernel is compiled with its wave operations too, and must have as many as its text.
// Runs on WARP only, as voxel_raster_guard_gpu.cpp. Returns 0 pass, 1 bug, 2 setup.
#include <cstdlib>
#include <exception>
#include <random>

#include "voxel_raster_scene.h"

namespace {

using namespace limits_test;
using namespace voxel_raster_test;

struct Case {
	const char* name;
	Scenario scene;
	uint64_t tested; // pixels compared with the depth; 0: not known by hand, only the picture counts
};

// The lowest `count` cells of a cube, or with `spread` cells from all over it.
uint64_t Cells(uint32_t count, bool spread = false) {
	uint64_t cells = 0;
	for (uint32_t i = 0; i < count; ++i) cells |= uint64_t{ 1 } << (spread ? i * 37u % 64u : i);
	return cells;
}

// Cubes of this many cells each, side by side; 0 stands for a cube off the screen.
Case Row(const char* name, const std::vector<uint32_t>& counts, float cellPixels = 1.0f, bool spread = true) {
	Case row{ name, { .bone = Move(-20, -12, -100), .width = cellPixels / 10.0f, .cubes = static_cast<uint32_t>(counts.size()), .parallel = true }, 0 };
	uint32_t place = 0;
	for (const uint32_t count : counts) {
		if (count == 0u) Add(row.scene.slab, { 900, 0, 0 }, ~uint64_t{ 0 });
		else Add(row.scene.slab, { place % 32u * 2u, place / 32u * 2u, 0 }, Cells(count, spread));
		++place;
		row.tested += cellPixels == 1.0f ? count : 0u;
	}
	return row;
}

std::vector<Case> Cases() {
	std::vector<Case> cases;
	cases.push_back(Row("one cell", { 1 }));
	cases.push_back(Row("a whole cube", { 64 }));
	cases.push_back(Row("32 cells exactly", { 20, 12 }));
	cases.push_back(Row("31 cells, then a cube", { 31, 5 }));
	cases.push_back(Row("32 cells, then a cube", { 32, 5 }));
	cases.push_back(Row("33 cells, then a cube", { 33, 5 }));
	cases.push_back(Row("a cell each", std::vector<uint32_t>(32, 1)));
	cases.push_back(Row("33 cubes", std::vector<uint32_t>(33, 3)));
	cases.push_back(Row("128 whole cubes", std::vector<uint32_t>(128, 64))); // the most cells there can be: 2048 in each 32 cubes
	{
		std::vector<uint32_t> counts(96, 0u); // 32 cubes without a cell to draw between two that have some
		for (uint32_t i = 0; i < 32; ++i) counts[i] = counts[64 + i] = 1u + i % 5u;
		cases.push_back(Row("32 cubes off the screen", counts));
		counts.assign(32, 0u);
		cases.push_back(Row("no cube on the screen", counts));
		counts[7] = 9u;
		counts[31] = 40u;
		cases.push_back(Row("two cubes among others off the screen", counts));
	}
	{
		// Just under the 4 pixels a cell that are drawn this way: 2 x 2 pixels for most of its cells, and a pixel or two for each other cube.
		std::vector<uint32_t> counts(32, 1u);
		counts[13] = 64u;
		cases.push_back(Row("the cube with the most pixels among small ones", counts, 1.9f));
		cases.push_back(Row("128 cubes with the most pixels", std::vector<uint32_t>(128, 64), 1.9f));
	}
	std::mt19937 random(11);
	for (const char* name : { "random cells 1", "random cells 2", "random cells 3" }) {
		std::vector<uint32_t> counts(128);
		for (uint32_t& count : counts) count = random() % 3u == 0u ? 0u : 1u + random() % (random() % 8u == 0u ? 64u : 8u);
		cases.push_back(Row(name, counts));
	}
	cases.push_back(Row("behind triangles", std::vector<uint32_t>(40, 64)));
	cases.back().scene.trianglesBefore = true;
	cases.back().tested = 40u * 16u; // the rectangle of each cube, and none of its cells
	return cases;
}

// The same cubes, and the same depths but for the rounding of a traced ray, which adds its steps up: 16 of a float's last places at 100 units are
// a thousandth of a cell.
bool SamePicture(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
	for (size_t i = 0; i < a.size(); i += 2) {
		if (a[i] != b[i] || (a[i + 1] ^ b[i + 1]) & 1u) return false; // the cluster and the cube: 33 bits
		const uint32_t low = std::min(a[i + 1], b[i + 1]) >> 1, high = std::max(a[i + 1], b[i + 1]) >> 1; // a depth's bits without the last
		if (high - low > 8u) return false;
	}
	return a.size() == b.size();
}

struct Expected {
	std::vector<uint32_t> image;
	uint32_t drawn;
};

int Failures(Raster& raster, const std::vector<Case>& cases, const std::vector<Expected>& expected, bool print) {
	int failures = 0;
	for (size_t i = 0; i < cases.size(); ++i) {
		const Result got = raster.Run(cases[i].scene);
		const bool picture = SamePicture(got.image, expected[i].image), tests = cases[i].tested == 0u || got.tested == cases[i].tested;
		if (print) std::printf("%-48s %6u pixels, %6llu tests%s%s\n", cases[i].name, got.Drawn(), static_cast<unsigned long long>(got.tested), picture ? "" : "  BUG the picture is not that of traced cubes",
			tests ? "" : "  BUG a cell is lost or drawn twice");
		failures += !picture || !tests;
	}
	return failures;
}

// Calls of a wave operation that DXC left in the camera's kernel.
uint32_t WaveCalls(const std::string& source, const std::string& operation) {
	const auto dxil = Gpu::CompileDxil("VoxelRasterCellsWave", "VoxelRasterCS", Raster::Kernels(source, false, false, false, true), Raster::Includes());
	const auto create = reinterpret_cast<DxcCreateInstanceProc>(GetProcAddress(LoadLibraryW(L"dxcompiler.dll"), "DxcCreateInstance"));
	ComPtr<IDxcCompiler3> compiler;
	ComPtr<IDxcResult> result;
	ComPtr<IDxcBlobUtf8> text;
	const DxcBuffer buffer{ dxil.data(), dxil.size(), 0 };
	Require(create && SUCCEEDED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))) && SUCCEEDED(compiler->Disassemble(&buffer, IID_PPV_ARGS(&result))) &&
			SUCCEEDED(result->GetOutput(DXC_OUT_DISASSEMBLY, IID_PPV_ARGS(&text), nullptr)), "the kernel could not be disassembled");
	const std::string code(text->GetStringPointer(), text->GetStringLength()), call = "call %dx.types.fouri32 @dx.op." + operation + "(", plain = "call i32 @dx.op." + operation + ".i32(";
	uint32_t count = 0;
	for (const std::string& name : { call, plain })
		for (size_t at = 0; (at = code.find(name, at)) != std::string::npos; ++at) ++count;
	return count;
}

// The cubes that are drawn, those that started before, the large ones; the one list of starts.
bool WavesKept(const std::string& source, bool print) {
	const uint32_t ballots = WaveCalls(source, "waveActiveBallot"), starts = WaveCalls(source, "waveActiveBit");
	if (print) std::printf("wave operations after DXC: %u ballots, expected 3; %u or, expected 1\n", ballots, starts);
	return ballots == 3u && starts == 1u;
}

int Run() {
	Gpu gpu;
	bool isWarp = false;
	slab_gpu_test::TestDevice(isWarp);
	Require(isWarp, "the device is not WARP");
	const std::string source = ReadText(VOXEL_RASTER_SHADER);
	const std::vector<Case> cases = Cases();
	std::vector<Expected> expected;
	{
		Raster traced(gpu, "#define CLOD_VOXEL_RASTER_DIRECT_CELL_PIXELS 0.0f\n" + source, false, false);
		for (const Case& test : cases) {
			const Result result = traced.Run(test.scene);
			expected.push_back({ result.image, result.Drawn() });
		}
	}
	Require(expected[1].drawn == 16u && expected[8].drawn == 128u * 16u && expected[10].drawn == 0u, "the reference did not draw its cubes");
	int bugs = 0;
	{
		Raster raster(gpu, source, false, false);
		bugs += Failures(raster, cases, expected, true);
	}
	if (!WavesKept(source, true)) {
		std::printf("BUG DXC took a wave operation apart\n");
		++bugs;
	}
	{
		std::string text = source;
		// As it was written first: two operations with the same condition.
		Replace(text, "WaveActiveBallot(start < base)", "WaveActiveBallot(cellCount != 0u && firstCell < base)");
		Replace(text, "WaveActiveBitOr(select(start - base < 32u, 1u << ((start - base) & 31u), 0u))",
			"WaveActiveBitOr(cellCount != 0u && firstCell - base < 32u ? 1u << ((firstCell - base) & 31u) : 0u)");
		const bool kept = WavesKept(text, true);
		std::printf("planted: a ballot with &&: %s\n", kept ? "BUG not noticed" : "noticed");
		bugs += kept ? 1 : 0;
	}
	const struct {
		const char *name, *from, *to;
	} mistakes[] = {
		{ "a cube that starts at a border counts twice", "start < base)", "start <= base)" },
		{ "a cube that starts at the last place is lost", "start - base < 32u", "start - base < 31u" },
		{ "the last cells are lost when they do not fill the wave", "base < total; base", "base + 32u <= total; base" },
		{ "a full row is cut", "base < total; base", "base < min(total, 2016u); base" },
		{ "cubes without cells count as started", "select(cellCount != 0u, firstCell, 0xFFFFFFFFu)", "firstCell" },
		{ "lanes past the last cell draw", "base + lane < total ? high.y : low.y - 1", "high.y" },
		{ "a lane takes the cube after its own", "(started - 1u) & 31u", "min(started, countbits(drawn) - 1u) & 31u" },
		{ "the upper cells are counted from the first", "VoxelRasterNthSetBit(ownerCells.y, n - lowerCells)", "VoxelRasterNthSetBit(ownerCells.y, n & 31u)" },
		{ "the cube's number is the lane's", "cubeOffset - lane + owner, visibilityBuffer", "cubeOffset, visibilityBuffer" },
	};
	for (const auto& [name, from, to] : mistakes) {
		std::string text = source;
		Replace(text, from, to);
		Raster raster(gpu, text, false, false);
		const int found = Failures(raster, cases, expected, false);
		std::printf("planted: %s: %d of %zu cases fail\n", name, found, cases.size());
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
