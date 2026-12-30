// The CLAS cache's pages while the memory under them comes and goes in slabs (rayTracingSceneBuild.hlsl, clodRayTracingSetupRootConstants.h
// "The slab table"): the free page list must hold every page that may be given out and no other, above all none without memory, and
// Evict must empty closing slabs without letting go of what the frame uses. Evict also has to list a used run that was built without its
// micromaps until it has them: a run listed once, when they came in, lost them for good if that frame had no room for the rebuild.
// Compiles the functions' own text, cut from the production files. WARP with BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime
// directory (dxcompiler.dll). Returns 0 pass, 1 bug, 2 broken setup.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <string>
#include <vector>

#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;

enum Buffer : uint32_t { Ctrl, Entries, PageNext, PageRefs, Queues, Table, Rebuilds, OmmTable, OmmUsed, OmmWanted, Rows };
constexpr uint32_t kPagesPerSlab = 128u, kSlabs = 6u, kPages = kPagesPerSlab * kSlabs, kFirstPage = 100u;
constexpr uint32_t kFrame = 1000u, kProtected = 3u, kEntries = 1024u, kKeepAge = 300u, kIdleFrames = 600u;
constexpr uint32_t kStates[kSlabs] = { CLOD_RT_SLAB_KEPT, CLOD_RT_SLAB_OPEN, CLOD_RT_SLAB_CLOSING, CLOD_RT_SLAB_NONE, CLOD_RT_SLAB_OPEN, CLOD_RT_SLAB_CLOSING };

// The constants, by the slot number each name has in the header.
constexpr char kBind[] = R"(
#undef CLOD_RT_CACHE_CTRL_UAV
#define CLOD_RT_CACHE_CTRL_UAV 1
#undef CLOD_RT_CACHE_ENTRIES_UAV
#define CLOD_RT_CACHE_ENTRIES_UAV 3
#undef CLOD_RT_CACHE_PAGE_NEXT_UAV
#define CLOD_RT_CACHE_PAGE_NEXT_UAV 5
#undef CLOD_RT_CACHE_PAGE_REFS_UAV
#define CLOD_RT_CACHE_PAGE_REFS_UAV 7
#undef CLOD_RT_CACHE_QUEUES_UAV
#define CLOD_RT_CACHE_QUEUES_UAV 9
#undef CLOD_RT_CACHE_SLAB_TABLE_UAV
#define CLOD_RT_CACHE_SLAB_TABLE_UAV 11
#undef CLOD_RT_CACHE_OMM_REBUILD_UAV
#define CLOD_RT_CACHE_OMM_REBUILD_UAV 13
#undef CLOD_RT_CACHE_OMM_TABLE_UAV
#define CLOD_RT_CACHE_OMM_TABLE_UAV 15
#undef CLOD_RT_CACHE_OMM_USED_UAV
#define CLOD_RT_CACHE_OMM_USED_UAV 17
#undef CLOD_RT_CACHE_OMM_WANTED_UAV
#define CLOD_RT_CACHE_OMM_WANTED_UAV 19
#undef CLOD_RT_CACHE_RUN_ROWS_UAV
#define CLOD_RT_CACHE_RUN_ROWS_UAV 21
#undef CLOD_RT_CACHE_OMM_ACTIVE
#define CLOD_RT_CACHE_OMM_ACTIVE 1u
#undef CLOD_RT_CACHE_OMM_RETIRE_WINDOW
#define CLOD_RT_CACHE_OMM_RETIRE_WINDOW 0u
#undef CLOD_RT_CACHE_OMM_REBUILD_CAPACITY
#define CLOD_RT_CACHE_OMM_REBUILD_CAPACITY 256u
#undef CLOD_RT_CACHE_PAGE_COUNT
#define CLOD_RT_CACHE_PAGE_COUNT 768u
#undef CLOD_RT_CACHE_CHUNK_COUNT
#define CLOD_RT_CACHE_CHUNK_COUNT 4096u
#undef CLOD_RT_CACHE_ENTRY_COUNT
#define CLOD_RT_CACHE_ENTRY_COUNT 1024u
#undef CLOD_RT_CACHE_PROTECTED_FRAMES
#define CLOD_RT_CACHE_PROTECTED_FRAMES 3u
#undef CLOD_RT_CACHE_MAX_KEEP_AGE
#define CLOD_RT_CACHE_MAX_KEEP_AGE 300u
#undef CLOD_RT_CACHE_WATERMARK_PAGES
#define CLOD_RT_CACHE_WATERMARK_PAGES 0u
#undef CLOD_RT_CACHE_BUDGET
#define CLOD_RT_CACHE_BUDGET 64u
uint CLodPageNamePart(uint name) { return name >> 15u; }
uint CLodPageNameEntry(uint name) { return name & 0x7FFFu; }
)";
static_assert(kPages == 768u && kEntries == 1024u);

int g_bugs = 0;
void Expect(bool ok, const char* what, uint32_t got, uint32_t expected) {
	if (ok) return;
	std::printf("BUG: %s: %u, expected %u\n", what, got, expected);
	++g_bugs;
}

struct Kernels {
	Gpu gpu;
	std::string text;
	Kernels() {
		const std::string scene = ReadText(CLOD_RT_SCENE_BUILD);
		text = ReadText(CLOD_RT_CONSTANTS) + kBind;
		const std::string cache = ReadText(CLOD_RT_CACHE_INCLUDE);
		for (const char* function : { "uint CLodRtRunRowOffset(", "uint CLodRtRunRowHash(", "uint CLodRtFindRunRow(" }) text += vsm_review::Block(cache, function) + "\n";
		for (const char* function : { "uint CLodRtCacheFrame(", "void CLodRtCacheCount(", "uint CLodRtSlabWord(", "uint CLodRtPageSlabState(", "uint CLodRtQueueCount(",
				 "uint CLodRtQueueBase(", "uint CLodRtQueuePushPlaces(", "void CLodRtQueueWrite(", "uint CLodRtQueueAvailable(", "void CLodRtCacheFreeEntry(",
				 "bool CLodRtPageFree(", "void CLodRtCacheCountPagesCS(", "void CLodRtCachePlacePagesCS(", "void CLodRtCacheListPagesCS(", "uint CLodRtOmmHash(", "uint CLodRtOmmLookup(",
				 "uint CLodRtCacheRequestMicromaps(", "uint CLodRtCacheAwaitedMicromaps(", "void CLodRtListRebuild(",
				 "bool CLodRtEntryDrains(", "void CLodRtCacheEvictCS(" })
			text += vsm_review::Block(scene, function) + "\n";
	}
	void Run(const char* pass, uint32_t threads) {
		const bool single = std::string(pass) == "CLodRtCachePlacePagesCS";
		const std::string body = text + "[numthreads(" + (single ? "1" : "64") + ", 1, 1)]\nvoid CSMain(uint3 id : SV_DispatchThreadID) { " + pass + (single ? "();" : "(id);") + " }\n";
		const auto pipeline = gpu.Compile(std::string("clodrt_") + pass, "CSMain", body, {});
		gpu.Run(pipeline.Get(), {}, { single ? 1u : threads / 64u, 1u, 1u });
	}
};

std::vector<uint32_t> SlabTable(uint32_t flags) {
	std::vector<uint32_t> table(CLOD_RT_SLAB_TABLE_WORDS);
	table[CLOD_RT_SLAB_TICK] = 77u;
	table[CLOD_RT_SLAB_FLAGS] = flags;
	table[CLOD_RT_SLAB_CLAS_PAGES] = kPagesPerSlab;
	table[CLOD_RT_SLAB_CLAS_COUNT] = kSlabs;
	table[CLOD_RT_SLAB_CLAS_FIRST_PAGE] = kFirstPage;
	table[CLOD_RT_SLAB_IDLE_FRAMES] = kIdleFrames;
	for (uint32_t slab = 0; slab < kSlabs; ++slab) table[CLOD_RT_SLAB_CLAS_STATES + slab] = kStates[slab];
	return table;
}

std::vector<uint32_t> Control() {
	std::vector<uint32_t> ctrl(CLOD_RT_CTRL_WORDS);
	ctrl[CLOD_RT_CTRL_FRAME] = kFrame;
	ctrl[CLOD_RT_CTRL_KEEP_AGE] = kKeepAge;
	ctrl[CLOD_RT_CTRL_PAGE_HEAD] = 5u; // Last frame's, which the list starts over.
	for (uint32_t q = 1; q < 3; ++q)
		for (uint32_t h = 0; h < CLOD_RT_CACHE_HISTORY; ++h) ctrl[CLOD_RT_CTRL_TAIL_HISTORY + h * 3u + q] = 1000u;
	ctrl[CLOD_RT_CTRL_CHUNK_TAIL] = ctrl[CLOD_RT_CTRL_ENTRY_TAIL] = 1000u;
	return ctrl;
}

void FreePages(Kernels& k) {
	std::mt19937 random(3);
	std::vector<uint32_t> refs(kPages), next(kPages);
	std::vector<uint32_t> expected, live(kSlabs);
	for (uint32_t page = 0; page < kPages; ++page) {
		refs[page] = random() % 3u == 0u ? 1u + random() % 3u : 0u;
		next[page] = random() % 2u ? kFrame - random() % 6u : random() % kPages; // The frame it was freed, or a page its run went on with long ago.
		const uint32_t state = kStates[page / kPagesPerSlab];
		if (page < kFirstPage || state == CLOD_RT_SLAB_NONE) continue;
		if (refs[page]) ++live[page / kPagesPerSlab];
		else if (state != CLOD_RT_SLAB_CLOSING && kFrame - next[page] >= kProtected) expected.push_back(page);
	}
	k.gpu.Write(Ctrl, Control());
	k.gpu.Write(PageRefs, refs);
	k.gpu.Write(PageNext, next);
	k.gpu.Write(Table, SlabTable(CLOD_RT_SLAB_FLAG_DRAINING));
	for (const char* pass : { "CLodRtCacheCountPagesCS", "CLodRtCachePlacePagesCS", "CLodRtCacheListPagesCS" }) k.Run(pass, kPages);
	const auto ctrl = k.gpu.Read(Ctrl);
	auto list = k.gpu.Read(Queues);
	Expect(ctrl[CLOD_RT_CTRL_PAGE_HEAD] == 0u, "the page list's head", ctrl[CLOD_RT_CTRL_PAGE_HEAD], 0u);
	Expect(ctrl[CLOD_RT_CTRL_PAGE_TAIL] == expected.size(), "free pages", ctrl[CLOD_RT_CTRL_PAGE_TAIL], static_cast<uint32_t>(expected.size()));
	Expect(ctrl[CLOD_RT_CTRL_SLAB_TICK] == 77u, "the table's tick", ctrl[CLOD_RT_CTRL_SLAB_TICK], 77u);
	for (uint32_t slab = 0; slab < kSlabs; ++slab) Expect(ctrl[CLOD_RT_CTRL_SLAB_LIVE + slab] == live[slab], "a slab's used pages", ctrl[CLOD_RT_CTRL_SLAB_LIVE + slab], live[slab]);
	list.resize(expected.size());
	Expect(std::ranges::is_sorted(list, {}, [](uint32_t page) { return page / kPagesPerSlab; }), "the list goes slab by slab", 0u, 1u);
	std::ranges::sort(list);
	Expect(list == expected, "the list is the free pages", 0u, 1u);
}

struct Entry {
	uint32_t id, idle, flags, firstPage, secondPage; // secondPage 0: none
	uint32_t identity = 0, ommSlotPlusOne = 0;
	bool replaced = false; // its page has other content, or another place, by now
};

// The part of an entry's page, the page's place in it, and the key of the entry's run.
uint32_t PartOf(uint32_t id) { return id + 101u; }
uint32_t EntryOf(uint32_t id) { return id % 7u + 1u; }
uint32_t KeyOf(uint32_t id) { return (PartOf(id) << 15u | EntryOf(id)) + 1u; }

// As the shader's CLodRtRunRowHash.
uint32_t RowOf(uint32_t name, uint32_t group) {
	uint32_t key = name * 0x9E3779B1u ^ group;
	key = (key ^ (key >> 16u)) * 0x85EBCA6Bu;
	key = (key ^ (key >> 13u)) * 0xC2B2AE35u;
	return (key ^ (key >> 16u)) & (CLOD_RT_RUN_ROWS - 1u);
}

// Returns the pages' users after Evict, and leaves the rest in the buffers.
void Evict(Kernels& k, const std::vector<Entry>& list, uint32_t flags) {
	std::vector<uint32_t> entries(kEntries * CLOD_RT_CACHE_ENTRY_BYTES / 4u), refs(kPages), next(kPages);
	constexpr uint32_t kRowWords = CLOD_RT_RUN_ROW_BYTES / 4u;
	static_assert(kFrame % 2u == 0u); // The frame's half of the rows is the first.
	std::vector<uint32_t> rows(2u * CLOD_RT_RUN_ROWS * kRowWords);
	for (const Entry& e : list) {
		uint32_t* words = entries.data() + size_t{ e.id } * (CLOD_RT_CACHE_ENTRY_BYTES / 4u);
		words[0] = KeyOf(e.id);
		if (e.idle == 0u) { // The list needed its run: found it current, or asked for another in its place.
			uint32_t row = RowOf(KeyOf(e.id), 1u);
			while (rows[size_t{ row } * kRowWords] != 0u) row = (row + 1u) & (CLOD_RT_RUN_ROWS - 1u);
			uint32_t* r = rows.data() + size_t{ row } * kRowWords;
			r[0] = KeyOf(e.id);
			r[1] = 1u;
			r[CLOD_RT_RUN_ROW_ENTRY_OFFSET / 4u] = e.id + 1u;
			r[CLOD_RT_RUN_ROW_MARK_OFFSET / 4u] = e.replaced ? kFrame | CLOD_RT_CACHE_REQUESTED : kFrame;
		}
		words[CLOD_RT_CACHE_ENTRY_OMM_OFFSET / 4u] = e.ommSlotPlusOne;
		words[CLOD_RT_CACHE_ENTRY_IDENTITY_OFFSET / 4u] = e.identity;
		words[1] = e.secondPage ? 2u : 1u;
		words[2] = e.firstPage;
		words[4] = 1u;
		words[CLOD_RT_CACHE_ENTRY_STAMP_OFFSET / 4u] = 9u;
		words[CLOD_RT_CACHE_ENTRY_USED_OFFSET / 4u] = kFrame - e.idle;
		words[CLOD_RT_CACHE_ENTRY_FLAGS_OFFSET / 4u] = e.flags;
		words[CLOD_RT_CACHE_ENTRY_GROUP_OFFSET / 4u] = 1u;
		++refs[e.firstPage];
		if (e.secondPage) next[e.firstPage] = e.secondPage, ++refs[e.secondPage];
	}
	k.gpu.Write(Ctrl, Control());
	k.gpu.Write(Entries, entries);
	k.gpu.Write(PageRefs, refs);
	k.gpu.Write(PageNext, next);
	k.gpu.Write(Rows, rows);
	k.gpu.Write(Table, SlabTable(flags));
	k.gpu.Write(Rebuilds, std::vector<uint32_t>((1u + 256u) * 4u));
	k.Run("CLodRtCacheEvictCS", kEntries);
}

void Eviction(Kernels& k) {
	constexpr uint32_t kOpen = kPagesPerSlab + 1u, kOpen2 = kPagesPerSlab * 4u + 7u, kClosing = kPagesPerSlab * 2u + 3u, kClosing2 = kPagesPerSlab * 5u + 1u;
	// The frame's turn is for entries 512 to 575: frame 1000 & 15 is 8, times 64.
	const std::vector<Entry> list = {
		{ 512, 700, 0, kOpen, 0 }, { 513, 590, CLOD_RT_CACHE_ENTRY_FLAG_BASE, kOpen + 1u, 0 }, { 514, 100, 0, kOpen + 2u, 0 }, { 0, 700, 0, kOpen + 3u, 0 },
		{ 1, 0, 0, kClosing, 0 }, { 2, 0, 0, kOpen2, kClosing2 }, { 3, 40, 0, kClosing + 1u, 0 }, { 4, 10, 0, kClosing + 2u, 0 }, { 5, 0, 0, kOpen2 + 1u, 0 },
		{ 6, 0, 0, kClosing + 3u, 0 }, { 515, 5, 0, kOpen + 2u, 0 },
	};
	const auto alive = [&](uint32_t id) { return k.gpu.Read(Entries)[size_t{ id } * (CLOD_RT_CACHE_ENTRY_BYTES / 4u)] != 0u; };
	const auto check = [&](const char* what, uint32_t id, bool stays) { Expect(alive(id) == stays, what, alive(id), stays); };

	Evict(k, list, 0u);
	check("idle past the idle time, its turn", 512, false);
	check("a base idle for a little less", 513, true);
	check("idle for less", 514, true);
	check("idle past the idle time, not its turn", 0, true);
	check("in a closing slab, which only the flag makes one", 3, true);
	Expect(k.gpu.Read(Ctrl)[CLOD_RT_CTRL_IDLE_PAGES] == 4u, "idle pages counted", k.gpu.Read(Ctrl)[CLOD_RT_CTRL_IDLE_PAGES], 4u);
	Expect(k.gpu.Read(PageNext)[kOpen] == kFrame, "a freed page's frame", k.gpu.Read(PageNext)[kOpen], kFrame);
	Expect(k.gpu.Read(PageRefs)[kOpen + 2u] == 2u, "a shared page's users", k.gpu.Read(PageRefs)[kOpen + 2u], 2u);

	Evict(k, list, CLOD_RT_SLAB_FLAG_DRAINING);
	check("idle past the idle time while draining", 0, false);
	check("in a closing slab, used", 1, true);
	check("in a closing slab, idle", 3, false);
	check("in a closing slab, idle for a moment", 4, true);
	auto rebuilds = k.gpu.Read(Rebuilds);
	Expect(rebuilds[0] == 3u, "runs to build again", rebuilds[0], 3u);
	std::vector<uint32_t> runs = { rebuilds[4], rebuilds[8], rebuilds[12] };
	std::ranges::sort(runs);
	Expect(runs == std::vector<uint32_t>{ KeyOf(1u), KeyOf(2u), KeyOf(6u) }, "the runs in closing slabs", runs[0], KeyOf(1u));
	Expect(rebuilds[9] == 1u && rebuilds[10] == 9u && rebuilds[11] == CLOD_RT_REBUILD_DRAIN, "what such a run's row says", rebuilds[11], CLOD_RT_REBUILD_DRAIN);

	std::vector<Entry> many;
	for (uint32_t i = 0; i < 100u; ++i) many.push_back({ i, 0, 0, kClosing + i, 0 });
	Evict(k, many, CLOD_RT_SLAB_FLAG_DRAINING);
	rebuilds = k.gpu.Read(Rebuilds);
	Expect(rebuilds[0] == CLOD_RT_REBUILD_DRAINS_PER_FRAME, "a frame's share of a closing slab", rebuilds[0], CLOD_RT_REBUILD_DRAINS_PER_FRAME);
	check("the rest waits where it is", 99, true);

	// Short of memory: a quarter of the idle time.
	Evict(k, { { 512, 160, 0, kOpen, 0 }, { 513, 140, 0, kOpen + 1u, 0 } }, CLOD_RT_SLAB_FLAG_SHORT);
	check("idle for a quarter of the idle time, short of memory", 512, false);
	check("idle for less than that", 513, true);
}

// As the shader's CLodRtOmmHash.
uint32_t OmmSlot(uint32_t part, uint32_t group, uint32_t stamp, uint32_t identity) {
	uint32_t h = part * 0x9E3779B1u;
	h = (h ^ (h >> 15u) ^ group) * 0x85EBCA6Bu;
	h = (h ^ (h >> 13u) ^ stamp) * 0xC2B2AE35u;
	h = (h ^ (h >> 16u) ^ identity) * 0x9E3779B1u;
	return (h ^ (h >> 15u)) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u);
}

// A used run that waits for its micromaps is listed at every turn until it has them, whatever became of the list before.
void Awaiting(Kernels& k) {
	constexpr uint32_t kOpen = kPagesPerSlab + 1u, kClosing = kPagesPerSlab * 2u + 3u, kMaterial = 0xA0000005u;
	std::vector<uint32_t> table(size_t{ CLOD_RT_OMM_TABLE_ENTRIES } * 8u);
	const auto insert = [&](uint32_t id, uint32_t indexUnit) {
		const uint32_t part = PartOf(id), slot = OmmSlot(part + 1u, 0u, 9u, kMaterial);
		const uint32_t words[] = { part + 1u, 0u, 9u, kMaterial, indexUnit, indexUnit };
		std::ranges::copy(words, table.begin() + size_t{ slot } * 8u);
		return slot + 1u;
	};
	const uint32_t loaded = insert(512u, 40u), drained = insert(518u, 80u);
	insert(514u, CLOD_RT_OMM_NONE);
	insert(0u, 120u);
	insert(517u, 160u);
	k.gpu.Write(OmmTable, table);
	Evict(k, {
		{ 512, 0, 0, kOpen, 0, kMaterial }, // Loaded.
		{ 513, 0, 0, kOpen + 1u, 0, kMaterial }, // Not loaded: the CPU has to hear of it again.
		{ 514, 0, 0, kOpen + 2u, 0, kMaterial }, // None were baked.
		{ 515, 0, 0, kOpen + 3u, 0, kMaterial, 5u }, // Has them.
		{ 516, 0, 0, kOpen + 4u, 0, kMaterial, 0u, true }, // Its page holds something else now.
		{ 517, 1, 0, kOpen + 5u, 0, kMaterial }, // Not used this frame.
		{ 518, 0, 0, kClosing, 0, kMaterial }, // Loaded, and in a closing slab: one rebuild does both.
		{ 519, 0, 0, kOpen + 6u, 0 }, // Asks for none.
		{ 0, 0, 0, kOpen + 7u, 0, kMaterial }, // Not its turn.
	}, CLOD_RT_SLAB_FLAG_DRAINING);
	for (const char* when : { "at first", "again, after a frame without room" }) {
		const auto rebuilds = k.gpu.Read(Rebuilds);
		std::printf("awaiting, %s\n", when);
		Expect(rebuilds[0] == 2u, "runs to build with their micromaps", rebuilds[0], 2u);
		const uint32_t first = rebuilds[4] == KeyOf(512u) ? 4u : 8u, other = 12u - first;
		Expect(rebuilds[first] == KeyOf(512u) && rebuilds[first + 1u] == 1u && rebuilds[first + 2u] == 9u, "the run whose micromaps are in", rebuilds[first], KeyOf(512u));
		Expect(rebuilds[first + 3u] == loaded, "its table slot", rebuilds[first + 3u], loaded);
		Expect(rebuilds[other] == KeyOf(518u) && rebuilds[other + 3u] == (CLOD_RT_REBUILD_DRAIN | drained), "the same, leaving a closing slab", rebuilds[other + 3u], CLOD_RT_REBUILD_DRAIN | drained);
		const auto wanted = k.gpu.Read(OmmWanted);
		Expect(k.gpu.Read(Ctrl)[CLOD_RT_CTRL_OMM_WANTED] == 1u, "micromaps asked for", k.gpu.Read(Ctrl)[CLOD_RT_CTRL_OMM_WANTED], 1u);
		Expect(wanted[0] == PartOf(513u) + 1u && wanted[3] == kMaterial && wanted[4] == EntryOf(513u), "whose", wanted[0], PartOf(513u) + 1u);
		const uint32_t identity = k.gpu.Read(Entries)[size_t{ 514u } * (CLOD_RT_CACHE_ENTRY_BYTES / 4u) + CLOD_RT_CACHE_ENTRY_IDENTITY_OFFSET / 4u];
		Expect(identity == 0u, "a run waits no longer for what was never baked", identity, 0u);
		// Nothing was built: the frame ends, which empties the list, and the entries are as they were.
		k.gpu.Write(Ctrl, Control());
		k.gpu.Write(Rebuilds, std::vector<uint32_t>((1u + 256u) * 4u));
		k.Run("CLodRtCacheEvictCS", kEntries);
	}
}

} // namespace

int main() {
	try {
		Kernels k;
		k.gpu.MakeWords(Ctrl, CLOD_RT_CTRL_WORDS, 0u);
		k.gpu.MakeWords(Entries, kEntries * CLOD_RT_CACHE_ENTRY_BYTES / 4u, 0u);
		k.gpu.MakeWords(PageNext, kPages);
		k.gpu.MakeWords(PageRefs, kPages);
		k.gpu.MakeWords(Queues, kPages + 4096u + kEntries, 0u);
		k.gpu.MakeWords(Table, CLOD_RT_SLAB_TABLE_WORDS, 0u);
		k.gpu.MakeWords(Rebuilds, (1u + 256u) * 4u, 0u);
		k.gpu.MakeWords(OmmTable, CLOD_RT_OMM_TABLE_ENTRIES * 8u, 4u);
		k.gpu.MakeWords(OmmUsed, CLOD_RT_OMM_TABLE_ENTRIES);
		k.gpu.MakeWords(OmmWanted, 64u * 8u, 4u);
		k.gpu.MakeWords(Rows, 2u * CLOD_RT_RUN_ROWS * CLOD_RT_RUN_ROW_BYTES / 4u, 0u);
		FreePages(k);
		Eviction(k);
		Awaiting(k);
		if (g_bugs == 0) std::printf("ok\n");
		return g_bugs == 0 ? 0 : 1;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
