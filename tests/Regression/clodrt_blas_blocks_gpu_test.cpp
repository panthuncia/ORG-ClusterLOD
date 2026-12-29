// The BLAS cache's blocks while the memory under them comes and goes in slabs (rayTracingSceneBuild.hlsl, "The BLAS cache"): each class's
// free list must hold every block nobody uses of the slabs that are the class's, and no other, and an entry in a slab that closed must go.
// Compiles the functions' own text, cut from the production files. WARP with BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime
// directory (dxcompiler.dll). Returns 0 pass, 1 bug, 2 broken setup.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;

enum Buffer : uint32_t { Ctrl, Entries, Index, Lists, Table, Blocks };
constexpr uint32_t kEntries = 1024u, kFrame = 1000u, kKeep = 8u, kEntryWords = CLOD_RT_BC_ENTRY_BYTES / 4u;
constexpr uint32_t kRing = CLOD_RT_BC_CLASSES * CLOD_RT_BC_LIST_BLOCKS;
// Blocks in a slab, per class: full words, a part of one, one block for a run of slabs, more than the marks have room for would be a bug.
constexpr uint32_t kClassBlocks[] = { 1024u, 100u, 33u, 1u };

constexpr char kBind[] = R"(
#undef CLOD_RT_BC_CTRL_UAV
#define CLOD_RT_BC_CTRL_UAV 1
#undef CLOD_RT_BC_ENTRIES_UAV
#define CLOD_RT_BC_ENTRIES_UAV 3
#undef CLOD_RT_BC_INDEX_UAV
#define CLOD_RT_BC_INDEX_UAV 5
#undef CLOD_RT_BC_RINGS_UAV
#define CLOD_RT_BC_RINGS_UAV 7
#undef CLOD_RT_BC_SLAB_TABLE_UAV
#define CLOD_RT_BC_SLAB_TABLE_UAV 9
#undef CLOD_RT_BC_BLOCKS_UAV
#define CLOD_RT_BC_BLOCKS_UAV 11
#undef CLOD_RT_BC_ENTRY_CAPACITY
#define CLOD_RT_BC_ENTRY_CAPACITY 1024u
#undef CLOD_RT_BC_ENTRY_RING_OFFSET
#define CLOD_RT_BC_ENTRY_RING_OFFSET (CLOD_RT_BC_CLASSES * CLOD_RT_BC_LIST_BLOCKS)
#undef CLOD_RT_BC_FRAME
#define CLOD_RT_BC_FRAME 1000u
#undef CLOD_RT_BC_KEEP_FRAMES
#define CLOD_RT_BC_KEEP_FRAMES 8u
uint4 CLodRtBcClass(uint index) { const uint blocks[] = { 1024u, 100u, 33u, 1u }; return uint4(1024u, blocks[index], 0u, 0u); }
)";

int g_bugs = 0;
void Expect(bool ok, const char* what, uint32_t got, uint32_t expected) {
	if (ok) return;
	std::printf("BUG: %s: %u, expected %u\n", what, got, expected);
	++g_bugs;
}

void Run(Gpu& gpu, const char* name, const char* threads, const char* call, uint32_t groups) {
	static const std::string text = [] {
		const std::string scene = ReadText(CLOD_RT_SCENE_BUILD);
		std::string all = ReadText(CLOD_RT_CONSTANTS) + kBind;
		for (const char* function : { "uint CLodRtMix(", "uint CLodRtBcSlabWord(", "void CLodRtBcBeginCS(", "void CLodRtBcIndexCS(", "void CLodRtBcFreeCS(", "bool CLodRtBcTakeBlock(" })
			all += vsm_review::Block(scene, function) + "\n";
		return all;
	}();
	const auto pipeline = gpu.Compile(std::string("clodrt_") + name, "CSMain", text + "[numthreads(" + threads
		+ ", 1, 1)]\nvoid CSMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID) { " + call + " }\n", {});
	gpu.Run(pipeline.Get(), {}, { groups, 1u, 1u });
}

void Test(Gpu& gpu) {
	// Slabs 0 and 5 are class 0's, 1 class 1's, 2 class 2's, 3 class 3's. 4 closed: its entries say class 1. 6 went from class 0 to 2.
	std::vector<uint32_t> table(CLOD_RT_SLAB_TABLE_WORDS);
	table[CLOD_RT_SLAB_TICK] = 77u;
	const std::vector<uint32_t> classPlusOne = { 1u, 2u, 3u, 4u, 0u, 1u, 3u };
	for (uint32_t slab = 0; slab < classPlusOne.size(); ++slab) table[CLOD_RT_SLAB_BLAS_CLASSES + slab] = classPlusOne[slab];
	const uint32_t entryClass[] = { 0u, 1u, 2u, 3u, 1u, 0u, 0u };

	std::mt19937 random(5);
	std::vector<uint32_t> entries(size_t{ kEntries } * kEntryWords);
	std::set<uint32_t> used; // slab << 16 | block
	std::vector<uint32_t> live(CLOD_RT_SLABS_MAX);
	std::vector<bool> stays(kEntries);
	uint32_t gone = 0u, blockless = 0u, here = 0u;
	for (uint32_t entry = 0; entry < kEntries; ++entry) {
		if (random() % 3u == 0u) continue; // A free entry.
		uint32_t* words = entries.data() + size_t{ entry } * kEntryWords;
		words[0] = entry + 1u;
		words[1] = 7u;
		words[7] = 1u;
		const uint32_t slab = random() % 7u, cls = entryClass[slab], block = random() % kClassBlocks[cls];
		const uint32_t idle = random() % 14u;
		words[4] = cls;
		words[6] = kFrame - idle;
		if (random() % 20u == 0u) { // Found no block last frame.
			words[5] = 0xFFFFFFFFu;
			words[6] = kFrame - kKeep - 1u;
			++blockless;
			++gone;
			continue;
		}
		const uint32_t place = slab << 16u | block;
		const bool keeps = idle <= kKeep && classPlusOne[slab] == cls + 1u;
		words[5] = place;
		if (keeps && !used.insert(place).second) {
			std::fill_n(words, kEntryWords, 0u); // Another has it.
			continue;
		}
		stays[entry] = keeps;
		keeps ? ++here : ++gone;
		if (keeps) ++live[slab];
	}
	Expect(gone > 100u && here > 100u && blockless != 0u, "the test's own entries", gone, here);

	std::vector<uint32_t> ctrl(CLOD_RT_BC_CTRL_BYTES / 4u, 9u); // Last frame's.
	ctrl[CLOD_RT_BC_ENTRY_HEAD] = 40u;
	ctrl[CLOD_RT_BC_ENTRY_TAIL] = 50u;
	gpu.Write(Ctrl, ctrl);
	gpu.Write(Entries, entries);
	gpu.Write(Index, std::vector<uint32_t>(kEntries * 2u));
	gpu.Write(Blocks, std::vector<uint32_t>(CLOD_RT_SLABS_MAX * CLOD_RT_BC_SLAB_BLOCK_WORDS));
	gpu.Write(Table, table);
	Run(gpu, "bc_begin", "1", "CLodRtBcBeginCS();", 1u);
	Run(gpu, "bc_index", "64", "CLodRtBcIndexCS(id);", kEntries / 64u);
	Run(gpu, "bc_free", "CLOD_RT_BC_SLAB_BLOCK_WORDS", "CLodRtBcFreeCS(id, group, thread);", CLOD_RT_SLABS_MAX);

	ctrl = gpu.Read(Ctrl);
	const auto after = gpu.Read(Entries);
	const auto lists = gpu.Read(Lists);
	Expect(ctrl[CLOD_RT_BC_SLAB_TICK] == 77u, "the table's tick", ctrl[CLOD_RT_BC_SLAB_TICK], 77u);
	Expect(ctrl[CLOD_RT_BC_LIVE] == here, "entries that stay", ctrl[CLOD_RT_BC_LIVE], here);
	Expect(ctrl[CLOD_RT_BC_EVICTED] == gone, "entries that go", ctrl[CLOD_RT_BC_EVICTED], gone);
	Expect(ctrl[CLOD_RT_BC_ENTRY_TAIL] == 50u + gone, "the entries' ring", ctrl[CLOD_RT_BC_ENTRY_TAIL], 50u + gone);
	for (uint32_t entry = 0; entry < kEntries; ++entry) {
		const bool alive = after[size_t{ entry } * kEntryWords + 7u] != 0u;
		if (alive != stays[entry]) { Expect(false, "an entry", alive, stays[entry]); break; }
	}
	for (uint32_t slab = 0; slab < CLOD_RT_SLABS_MAX; ++slab) Expect(ctrl[CLOD_RT_BC_SLAB_LIVE + slab] == live[slab], "a slab's used blocks", ctrl[CLOD_RT_BC_SLAB_LIVE + slab], live[slab]);
	for (uint32_t cls = 0; cls < 4u; ++cls) {
		std::vector<uint32_t> expected;
		for (uint32_t slab = 0; slab < classPlusOne.size(); ++slab) {
			if (classPlusOne[slab] != cls + 1u) continue;
			for (uint32_t block = 0; block < kClassBlocks[cls]; ++block)
				if (!used.contains(slab << 16u | block)) expected.push_back(slab << 16u | block);
		}
		Expect(ctrl[cls * 2u] == 0u, "blocks taken before the first is", ctrl[cls * 2u], 0u);
		Expect(ctrl[cls * 2u + 1u] == expected.size(), "a class's free blocks", ctrl[cls * 2u + 1u], static_cast<uint32_t>(expected.size()));
		std::vector<uint32_t> list(lists.begin() + cls * CLOD_RT_BC_LIST_BLOCKS, lists.begin() + cls * CLOD_RT_BC_LIST_BLOCKS + expected.size());
		std::ranges::sort(list);
		Expect(list == expected, "a class's list is its free blocks", cls, cls);
	}

	// 128 BLASes ask class 1, which has fewer.
	gpu.Write(Blocks, std::vector<uint32_t>(CLOD_RT_SLABS_MAX * CLOD_RT_BC_SLAB_BLOCK_WORDS));
	const uint32_t had = ctrl[3];
	Run(gpu, "bc_take", "64", "uint block; RWStructuredBuffer<uint> taken = ResourceDescriptorHeap[CLOD_RT_BC_BLOCKS_UAV]; if (CLodRtBcTakeBlock(1u, block)) taken[id.x] = block + 1u;", 2u);
	auto taken = gpu.Read(Blocks);
	std::erase(taken, 0u);
	const uint32_t got = static_cast<uint32_t>(taken.size());
	std::ranges::sort(taken);
	Expect(got == had && had < 128u, "blocks taken", got, had);
	Expect(std::ranges::adjacent_find(taken) == taken.end(), "nobody shares a block", 0u, 0u);
	Expect(gpu.Read(Ctrl)[2] == 128u, "blocks asked for", gpu.Read(Ctrl)[2], 128u);
}

} // namespace

int main() {
	try {
		Gpu gpu;
		gpu.MakeWords(Ctrl, CLOD_RT_BC_CTRL_BYTES / 4u, 0u);
		gpu.MakeWords(Entries, kEntries * kEntryWords, 0u);
		gpu.MakeWords(Index, kEntries * 2u);
		gpu.MakeWords(Lists, kRing + kEntries);
		gpu.MakeWords(Table, CLOD_RT_SLAB_TABLE_WORDS, 0u);
		gpu.MakeWords(Blocks, CLOD_RT_SLABS_MAX * CLOD_RT_BC_SLAB_BLOCK_WORDS);
		Test(gpu);
		if (g_bugs == 0) std::printf("ok\n");
		return g_bugs == 0 ? 0 : 1;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
