// Instances that culling did not walk take their BLAS from the first of their mesh that selected the same coarsest level
// (rayTracingSceneBuild.hlsl CLodRtAddCoarseConsumersCS, computeCulling.hlsl CLodRtTakeCoarseCutWithoutTraversal). Whole draws do, and
// what portals place: each gets a TLAS row of its own, with its draw, its transform and its part's material count, and a key that the
// next frame's reset finds. None is made where the first selected nothing, and none past the rows there are.
// Compiles the functions' own text, cut from the production files. WARP with BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime
// directory (dxcompiler.dll). Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;

constexpr uint32_t kDraw = 0xFFFFFFFFu; // the transform of a whole draw
constexpr uint32_t kDrawKeys = 8u, kKeys = 8u + 31u;

// Buffers: 0 counters, 1 draw table, 2 coarse cut, 3 instance list, 4 instance rows, 5 instance BLAS.
constexpr char kResources[] = R"(
#undef CLOD_RT_SCENE_COUNTERS_UAV
#define CLOD_RT_SCENE_COUNTERS_UAV 1
#undef CLOD_RT_SCENE_DRAW_TABLE_UAV
#define CLOD_RT_SCENE_DRAW_TABLE_UAV 3
#undef CLOD_RT_SCENE_COARSE_CUT_UAV
#define CLOD_RT_SCENE_COARSE_CUT_UAV 5
#undef CLOD_RT_SCENE_INSTANCE_LIST_UAV
#define CLOD_RT_SCENE_INSTANCE_LIST_UAV 7
#undef CLOD_RT_SCENE_INSTANCE_ROWS_UAV
#define CLOD_RT_SCENE_INSTANCE_ROWS_UAV 9
#undef CLOD_RT_SCENE_INSTANCE_BLAS_UAV
#define CLOD_RT_SCENE_INSTANCE_BLAS_UAV 11
#undef CLOD_RT_SCENE_DRAW_KEYS
#define CLOD_RT_SCENE_DRAW_KEYS 8u
#undef CLOD_RT_SCENE_DRAW_TABLE_ENTRIES
#define CLOD_RT_SCENE_DRAW_TABLE_ENTRIES 39u
#undef CLOD_RT_SCENE_INSTANCE_CAPACITY
#define CLOD_RT_SCENE_INSTANCE_CAPACITY UintRootConstant0
#define CLOD_ASSEMBLY_TRANSFORM_SENTINEL 0xFFFFFFFFu
#define CLOD_RT_DRAW_ENTRY_BYTES 16u
#define CLOD_RT_INVALID_KEY 0xFFFFFFFFu
#define CLOD_RT_PLACEMENT_PROBES 64u
)";

// The walked instances, as Count and Allocate leave them: a row each, whose number is in its key's entry.
constexpr char kWalked[] = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
    RWStructuredBuffer<uint4> instanceRows = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_ROWS_UAV];
    static const uint3 walked[WALKED] = { LIST }; // draw, transform, materials
    for (uint i = 0u; i < WALKED; ++i) {
        const uint key = CLodRtInstanceKey(walked[i].x, walked[i].y, true);
        drawTable.Store(key * CLOD_RT_DRAW_ENTRY_BYTES, i + 1u);
        instanceList[i] = key;
        instanceRows[i] = uint4(walked[i], 0u);
    }
    counters.Store(CLOD_RT_COUNTER_INSTANCES * 4u, WALKED);
}
)";

constexpr char kAdd[] = R"(
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) { CLodRtAddCoarseConsumersCS(id); }
)";

struct Walked {
	uint32_t draw, transform, materials;
};
const std::vector<Walked> kWalkedInstances = { { 5, 99, 1 }, { 5, 100, 3 }, { 2, kDraw, 2 } };

struct Record {
	uint32_t draw, transform, mesh;
	int provider; // its row; -1 for what gets none
};
const std::vector<Record> kRecords = {
	{ 5, 100, 1, -1 }, // The first of its part, which is walked.
	{ 5, 102, 1, 1 }, { 6, 100, 1, 1 }, // Another place in the draw, and the same place in another draw.
	{ 2, kDraw, 2, -1 }, { 3, kDraw, 2, 2 },
	{ 4, 100, 2, 2 }, // A placement takes from a draw.
	{ 7, 200, 3, -1 }, { 7, 201, 3, -1 }, // The first selected nothing: its pages have no CLAS yet.
};

int Run(Gpu& gpu, const std::string& common, uint32_t capacity) {
	gpu.MakeWords(0, CLOD_RT_COUNTER_FRAME_WORDS, 0u);
	gpu.MakeWords(1, kKeys * 4u + (kKeys - kDrawKeys) * 2u, 0u);
	gpu.MakeWords(2, CLOD_RT_COARSE_BUFFER_BYTES / 4u, 0u);
	gpu.MakeWords(3, 64u, 1u);
	gpu.MakeWords(4, 64u * 4u, 4u);
	gpu.MakeWords(5, 64u, 1u);

	std::vector<uint32_t> coarse((CLOD_RT_COARSE_RECORDS_OFFSET + kRecords.size() * CLOD_RT_COARSE_RECORD_BYTES) / 4u);
	coarse[0] = static_cast<uint32_t>(kRecords.size());
	for (uint32_t i = 0u; i < kRecords.size(); ++i) {
		const Record& r = kRecords[i];
		uint32_t& first = coarse[CLOD_RT_COARSE_MESH_TABLE_OFFSET / 4u + r.mesh];
		if (first == 0u) first = i + 1u;
		uint32_t* words = coarse.data() + (CLOD_RT_COARSE_RECORDS_OFFSET + i * CLOD_RT_COARSE_RECORD_BYTES) / 4u;
		words[0] = r.draw, words[1] = r.transform, words[2] = r.mesh;
	}
	gpu.Write(2, coarse);

	std::string list;
	for (const Walked& w : kWalkedInstances) {
		list += "uint3(" + std::to_string(w.draw) + "u, " + std::to_string(w.transform) + "u, " + std::to_string(w.materials) + "u), ";
	}
	const uint32_t walked = static_cast<uint32_t>(kWalkedInstances.size());
	const std::string defines = "#define WALKED " + std::to_string(walked) + "\n#define LIST " + list.substr(0, list.size() - 2) + "\n";
	const auto setup = gpu.Compile("clodrt_coarse_instances walked", "CSMain", defines + common + kWalked, {});
	const auto add = gpu.Compile("clodrt_coarse_instances add", "CSMain", common + kAdd, {});
	gpu.Run(setup.Get(), { capacity }, { 1u, 1u, 1u });
	gpu.Run(add.Get(), { capacity }, { 1u, 1u, 1u });

	const auto counters = gpu.Read(0), table = gpu.Read(1), keys = gpu.Read(3), rows = gpu.Read(4), blas = gpu.Read(5);
	std::set<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>> expected, found; // draw, transform, materials, BLAS
	for (const Record& r : kRecords) {
		if (r.provider >= 0) {
			expected.emplace(r.draw, r.transform, kWalkedInstances[r.provider].materials, CLOD_RT_INSTANCE_BLAS_VIA_ROW | static_cast<uint32_t>(r.provider));
		}
	}
	int bugs = 0;
	const auto bug = [&](const char* what, uint32_t a, uint32_t b) { std::printf("BUG with room for %u: %s (%u, %u)\n", capacity, what, a, b), ++bugs; };
	const uint32_t wanted = walked + static_cast<uint32_t>(expected.size()), made = wanted < capacity ? wanted : capacity;
	if (counters[CLOD_RT_COUNTER_INSTANCES] != wanted) bug("rows counted", counters[CLOD_RT_COUNTER_INSTANCES], wanted);
	if (counters[CLOD_RT_COUNTER_COARSE_CONSUMERS] != made - walked) bug("instances that were not walked", counters[CLOD_RT_COUNTER_COARSE_CONSUMERS], made - walked);
	if (counters[CLOD_RT_COUNTER_DROPPED_INSTANCES] != wanted - made) bug("instances dropped", counters[CLOD_RT_COUNTER_DROPPED_INSTANCES], wanted - made);
	std::set<uint32_t> distinct;
	for (uint32_t row = 0u; row < made; ++row) {
		if (!distinct.insert(keys[row]).second || keys[row] >= kKeys) bug("a row has no key of its own", row, keys[row]);
		const uint32_t draw = rows[row * 4u], transform = rows[row * 4u + 1u];
		if (transform == kDraw ? keys[row] != draw : keys[row] < kDrawKeys) bug("a row's key is of another kind", row, keys[row]);
		if (transform != kDraw && keys[row] >= kDrawKeys && keys[row] < kKeys) { // what the reset frees
			const uint32_t owner = kKeys * 4u + (keys[row] - kDrawKeys) * 2u;
			if (table[owner] != transform || table[owner + 1u] != draw + 1u) bug("a row's key belongs to another", row, keys[row]);
		}
		if (row >= walked && !expected.contains({ draw, transform, rows[row * 4u + 2u], blas[row] })) bug("a row that nobody asked for", draw, transform);
		if (row >= walked) found.emplace(draw, transform, rows[row * 4u + 2u], blas[row]);
	}
	if (found.size() != made - walked) bug("different rows", static_cast<uint32_t>(found.size()), made - walked);
	for (uint32_t row = made; row < 64u; ++row) {
		if (keys[row] != 0u || rows[row * 4u] != 0u) bug("a row past the last", row, keys[row]);
	}
	return bugs != 0 ? 1 : 0;
}

} // namespace

int main() {
	try {
		const std::string scene = ReadText(CLOD_RT_SCENE_BUILD);
		std::string common = ReadText(CLOD_RT_CONSTANTS) + kResources;
		for (const char* function : { "uint CLodRtPlacementMix(", "uint CLodRtPlacementOwnersBase(", "uint CLodRtInstanceKey(", "void CLodRtAddCoarseConsumersCS(" })
			common += vsm_review::Block(scene, function);
		Gpu gpu;
		const int all = Run(gpu, common, 64u), some = Run(gpu, common, 5u);
		if (all != 0 || some != 0) return 1;
		std::printf("ok\n");
		return 0;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
