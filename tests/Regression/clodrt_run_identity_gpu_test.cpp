// Two things the ray tracing view must tell apart.
//   CLAS reuse: the cache finds a listed cluster's CLAS by its page and group, and uses it only while the page holds what it was built
//   from (rayTracingSceneBuild.hlsl CLodRtRecordDemand, clodRayTracingCache.hlsli). A page that took other content at the same
//   address must not get the CLAS of what it held before.
//   Visibility records: CLOD_RT_VIS_KEY (clodRayTracingSetupRootConstants.h) must differ for every (draw, transform, CLAS ID)
//   the system can make, and never be the hash table's empty 0.
// The first compiles the functions' own text, cut from the production files, over made-up pages and entries. WARP with
// BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime directory (dxcompiler.dll).
// Returns 0 pass, 1 bug, 2 broken control or setup.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <vector>

#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;

// Buffers: 0 the table of runs, 1 the entries, 2 the demand bitset, 3 the control words, 4 the pages, 5 the results.
constexpr char kResources[] = R"(
#undef CLOD_RT_SCENE_RUN_ROWS_UAV
#define CLOD_RT_SCENE_RUN_ROWS_UAV 1
#undef CLOD_RT_CACHE_RUN_ROWS_UAV
#define CLOD_RT_CACHE_RUN_ROWS_UAV 1
#undef CLOD_RT_SCENE_CACHE_ENTRIES_UAV
#define CLOD_RT_SCENE_CACHE_ENTRIES_UAV 3
#undef CLOD_RT_CACHE_ENTRIES_UAV
#define CLOD_RT_CACHE_ENTRIES_UAV 3
#undef CLOD_RT_CACHE_ENTRY_COUNT
#define CLOD_RT_CACHE_ENTRY_COUNT 5u
#undef CLOD_RT_SCENE_DEMAND_UAV
#define CLOD_RT_SCENE_DEMAND_UAV 5
#undef CLOD_RT_SCENE_CACHE_CTRL_UAV
#define CLOD_RT_SCENE_CACHE_CTRL_UAV 7
#undef CLOD_RT_CACHE_CTRL_UAV
#define CLOD_RT_CACHE_CTRL_UAV 7
static const uint CLOD_PAGE_NONE = 0u;
static const uint CLOD_TRIANGLE_PAGE_MAGIC = 77u;
// A page, by address: [magic, clusters, content stamp, name]. Groups of four clusters, each two runs, as with two material slots.
struct CLodPageHeader { uint formatAndKind, meshletCount, descriptorOffset; };
struct CLodPartPageHeader { uint contentStamp, runCount, runsOffset, owner, entry; };
uint CLodPageName(uint partIndex, uint entry) { return entry | (partIndex << 15u); }
struct CLodMeshletDescriptor { uint run, sourceGroupLocalIndex, materialSlot; };
struct CLodPageRun { uint group, clusters; };
uint CLodRunFirstCluster(CLodPageRun run) { return run.clusters & 0xFFFFu; }
uint CLodRunClusterCount(CLodPageRun run) { return run.clusters >> 16u; }
uint4 TestPage(uint page) { StructuredBuffer<uint4> pages = ResourceDescriptorHeap[8]; return pages[page]; }
uint CLodPageDescriptorIndex(uint page) { return page; }
uint CLodPageByteOffset(uint page) { return 0u; }
uint CLodVisibleClusterPage(uint4 packed) { return packed.x; }
uint CLodVisibleClusterLocalMeshletIndex(uint4 packed) { return packed.y; }
CLodPageHeader LoadPageHeader(uint slab, uint offset) { const uint4 p = TestPage(slab); CLodPageHeader h = { p.x, p.y, 64u }; return h; }
CLodPartPageHeader CLodLoadPartPageHeader(uint slab, uint offset) { const uint4 p = TestPage(slab); CLodPartPageHeader h = { p.z, p.y / 2u, 0u, p.w >> 15u, p.w & 0x7FFFu }; return h; }
CLodMeshletDescriptor LoadMeshletDescriptor(uint slab, uint offset, uint descriptors, uint meshlet) { CLodMeshletDescriptor d = { meshlet / 2u, meshlet / 4u, (meshlet / 2u) & 1u }; return d; }
CLodPageRun CLodLoadPageRun(uint slab, uint offset, uint runs, uint run) { CLodPageRun r = { run / 2u, run * 2u | (2u << 16u) }; return r; }
uint CLodRtClusterOmmIdentity(uint draw, uint transformIndex, uint materialSlot) { return draw; } // The test's draw is its material.
)";

constexpr char kEntry[] = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint4> results = ResourceDescriptorHeap[11];
    RWByteAddressBuffer rows = ResourceDescriptorHeap[1];
    RWByteAddressBuffer entries = ResourceDescriptorHeap[3];
    const uint frame = CLodRtCacheFrame();
    for (uint e = 0u; e < 5u; ++e) CLodRtCacheIndexCS(uint3(e, 0u, 0u));
    static const uint3 list[CLUSTERS] = { LIST }; // page, cluster, draw
    uint row[CLUSTERS];
    for (uint c = 0u; c < CLUSTERS; ++c) row[c] = CLodRtRecordDemand(uint4(list[c].xy, 0u, 0u), list[c].z, 0u);
    for (uint i = 0u; i < CLUSTERS; ++i) {
        uint built = 0u;
        const uint slot = CLodRtCacheFindSlot(rows, entries, frame, row[i], list[i].y, built);
        const uint offset = CLodRtRunRowOffset(frame, row[i]);
        const bool known = row[i] != CLOD_RT_CACHE_INVALID;
        results[i] = uint4(slot, built, known ? rows.Load(offset + CLOD_RT_RUN_ROW_MARK_OFFSET) : 0u, known ? rows.Load(offset + CLOD_RT_RUN_ROW_IDENTITY_OFFSET) : 0u);
    }
    // Built for this frame only: the moved run's third cluster.
    rows.Store(CLodRtRunRowOffset(frame, row[MOVED]) + CLOD_RT_RUN_ROW_TRANSIENT_OFFSET, CLOD_RT_TRANSIENT_DIRECT | 1000u);
    uint built = 0u;
    results[CLUSTERS] = uint4(CLodRtCacheFindSlot(rows, entries, frame, row[MOVED], 2u, built), built, 0u, 0u);
    results[CLUSTERS].z = CLodRtFindRunRow(rows, frame - 1u, uint2(FIRST_KEY, 2u)); // Last frame's table knows nothing of this one's.
    results[CLUSTERS].w = CLodRtFindRunRow(rows, frame, uint2(FIRST_KEY, 2u)) == row[0] ? 1u : 0u;
}
)";

int Runs() {
	const std::string cache = ReadText(CLOD_RT_CACHE_INCLUDE), scene = ReadText(CLOD_RT_SCENE_BUILD);
	std::string kernel = ReadText(CLOD_RT_CONSTANTS) + kResources;
	for (const char* function : { "uint CLodRtRunRowOffset(", "uint CLodRtRunRowHash(", "uint CLodRtFindRunRow(", "uint CLodRtClaimRunRow(",
			 "bool CLodRtRowEntry(", "uint CLodRtCacheEntryId(", "uint CLodRtCacheFindSlot(" })
		kernel += vsm_review::Block(cache, function);
	for (const char* function : { "uint CLodRtCacheFrame(", "void CLodRtCacheIndexCS(", "uint CLodRtSceneFrame(", "uint CLodRtRecordDemand(" })
		kernel += vsm_review::Block(scene, function);
	kernel += kEntry;

	constexpr uint32_t kFrame = 20u, kInvalid = CLOD_RT_CACHE_INVALID, kRequested = kFrame | CLOD_RT_CACHE_REQUESTED;
	constexpr uint32_t kEntryWords = CLOD_RT_CACHE_ENTRY_BYTES / 4u;
	std::vector<uint32_t> entries(5u * kEntryWords);
	const auto entry = [&](uint32_t index, uint32_t name, uint32_t address, uint32_t group, uint32_t stamp, uint32_t chunk, uint32_t built) {
		uint32_t* e = entries.data() + size_t{ index } * kEntryWords;
		e[0] = name + 1u;
		e[CLOD_RT_CACHE_ENTRY_PAGE_OFFSET / 4u] = address;
		e[CLOD_RT_CACHE_ENTRY_GROUP_OFFSET / 4u] = group + 1u;
		e[CLOD_RT_CACHE_ENTRY_CHUNKS_OFFSET / 4u] = chunk;
		e[CLOD_RT_CACHE_ENTRY_BUILT_OFFSET / 4u] = built;
		e[CLOD_RT_CACHE_ENTRY_STAMP_OFFSET / 4u] = stamp;
		e[CLOD_RT_CACHE_ENTRY_CLUSTERS_OFFSET / 4u] = group * 4u | 4u << 16u;
		e[CLOD_RT_CACHE_ENTRY_USED_OFFSET / 4u] = 12u;
	};
	constexpr uint32_t kPart = 1u << 15u; // Names: a part's pages.
	entry(0, 3 * kPart + 2, 5, 1, 100, 7, 15); // Still what the page holds.
	entry(1, 3 * kPart + 4, 6, 0, 200, 8, 16); // The page took other content since.
	entry(3, 4 * kPart + 2, 8, 0, 300, 9, 17); // The page is at 9 now, and hits decode what the CLAS says: 8.
	entry(4, 5 * kPart + 2, 11, 0, 500, 10, 18); // A page that isn't listed.
	std::vector<uint32_t> pages(16u * 4u);
	const auto page = [&](uint32_t index, uint32_t name, uint32_t magic, uint32_t stamp) {
		pages[index * 4u] = magic;
		pages[index * 4u + 1u] = 16u;
		pages[index * 4u + 2u] = stamp;
		pages[index * 4u + 3u] = name;
	};
	page(5, 3 * kPart + 2, 77, 100);
	page(6, 3 * kPart + 4, 77, 201);
	page(7, 3 * kPart + 5, 78, 400); // Voxels.
	page(9, 4 * kPart + 2, 77, 300);
	page(10, 6 * kPart + 2, 77, 100); // The first page's content, in another part.
	std::vector<uint32_t> ctrl(CLOD_RT_CTRL_WORDS);
	ctrl[CLOD_RT_CTRL_FRAME] = kFrame;

	struct Expected {
		const char* what;
		uint32_t page, cluster, draw;
		uint32_t slot, built, mark, identity;
	};
	constexpr uint32_t kIds = CLOD_RT_CACHE_CHUNK_IDS;
	const std::vector<Expected> expected = {
		{ "a cached run's last cluster", 5, 7, 1, 7 * kIds + 3, 15, kFrame, 0 },
		{ "a cached run's first cluster", 5, 4, 1, 7 * kIds, 15, kFrame, 0 },
		{ "a run beside it, not cached", 5, 0, 2, kInvalid, 0, kRequested, 2 },
		{ "the run that ends the page", 5, 15, 1, kInvalid, 0, kRequested, 1 },
		{ "a page with other content than its CLAS", 6, 1, 0, kInvalid, 0, kRequested, 0 },
		{ "content that moved", 9, 0, 3, kInvalid, 0, kRequested, 9 },
		{ "the same with another material", 9, 1, 9, kInvalid, 0, kRequested, 9 },
		{ "the same with a third", 9, 1, 5, kInvalid, 0, kRequested, 9 },
		{ "the same content in another part", 10, 7, 1, kInvalid, 0, kRequested, 1 },
		{ "a cluster the page does not have", 5, 99, 1, kInvalid, 0, 0, 0 },
		{ "a voxel page", 7, 0, 1, kInvalid, 0, 0, 0 },
		{ "no page", 0, 0, 1, kInvalid, 0, 0, 0 },
	};
	std::string list;
	for (const Expected& e : expected) list += "uint3(" + std::to_string(e.page) + "u, " + std::to_string(e.cluster) + "u, " + std::to_string(e.draw) + "u), ";
	const uint32_t count = static_cast<uint32_t>(expected.size());
	kernel = "#define CLUSTERS " + std::to_string(count) + "\n#define MOVED 5\n#define FIRST_KEY " + std::to_string(3u * kPart + 3u) + "u\n#define LIST " + list.substr(0, list.size() - 2) + "\n" + kernel;

	Gpu gpu;
	gpu.MakeWords(0, 2u * CLOD_RT_RUN_ROWS * CLOD_RT_RUN_ROW_BYTES / 4u, 0u);
	gpu.MakeWords(1, static_cast<uint32_t>(entries.size()), 0u);
	gpu.MakeWords(2, CLOD_RT_DEMAND_BYTES / 4u, 0u);
	gpu.MakeWords(3, CLOD_RT_CTRL_WORDS, 0u);
	gpu.MakeWords(4, static_cast<uint32_t>(pages.size()), 4u);
	gpu.MakeWords(5, (count + 1u) * 4u, 4u);
	gpu.Write(1, entries);
	gpu.Write(3, ctrl);
	gpu.Write(4, pages);
	const auto pipeline = gpu.Compile("clodrt_run_identity", "CSMain", kernel, {});
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto r = gpu.Read(5);

	int bugs = 0;
	for (uint32_t i = 0; i < count; ++i) {
		const Expected& e = expected[i];
		if (r[i * 4] != e.slot || r[i * 4 + 1] != e.built || r[i * 4 + 2] != e.mark || r[i * 4 + 3] != e.identity) {
			std::printf("BUG: %s: CLAS %#x built %u mark %#x material %u, expected %#x %u %#x %u\n", e.what, r[i * 4], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3],
				e.slot, e.built, e.mark, e.identity);
			++bugs;
		}
	}
	if (r[count * 4] != 1002u || r[count * 4 + 1] != 0u) std::printf("BUG: a run built for one frame: CLAS %u built %u\n", r[count * 4], r[count * 4 + 1]), ++bugs;
	if (r[count * 4 + 2] != kInvalid) std::printf("BUG: the last frame's table has a run of this frame's\n"), ++bugs;
	if (r[count * 4 + 3] != 1u) std::printf("BUG: a run is not found where it was put\n"), ++bugs;

	// The five runs without current CLAS are asked for once each; the entries of listed pages are in use, the one of another page isn't.
	const auto demand = gpu.Read(2);
	uint32_t asked = 0u;
	for (uint32_t word = CLOD_RT_DEMAND_BITS_OFFSET / 4u; word < CLOD_RT_DEMAND_BYTES / 4u; ++word) asked += std::popcount(demand[word]);
	if (asked != 5u) std::printf("BUG: %u runs asked for, expected 5\n", asked), ++bugs;
	const auto after = gpu.Read(1);
	const auto used = [&](uint32_t index) { return after[size_t{ index } * kEntryWords + CLOD_RT_CACHE_ENTRY_USED_OFFSET / 4u]; };
	if (used(0) != kFrame || used(4) != 12u) std::printf("BUG: entries last used in %u and %u, expected %u and 12\n", used(0), used(4), kFrame), ++bugs;
	return bugs != 0 ? 1 : 0;
}

int Keys() {
	const uint64_t draws[] = { 0u, 1u, 1u << 20u, (1u << CLOD_RT_VIS_KEY_DRAW_BITS) - 1u };
	const uint32_t transforms[] = { 0u, 1u, 1u << 20u, 0xFFFFFFFFu };
	// The last IDs: the cache's 2^21, and the transient arenas after them.
	const uint32_t slots[] = { 0u, 1u, 1u << 19u, 1u << 20u, (1u << 20u) + 1u, (1u << 21u) - 1u, 1u << 21u, (1u << CLOD_RT_VIS_KEY_SLOT_BITS) - 2u };
	std::set<uint64_t> keys;
	for (const uint64_t draw : draws) {
		for (const uint32_t transform : transforms) {
			for (const uint32_t slot : slots) {
				const uint64_t key = CLOD_RT_VIS_KEY(draw, transform, slot);
				if (key == 0u || !keys.insert(key).second) {
					std::printf("BUG: draw %llu, transform %u, CLAS %u has no key of its own\n", static_cast<unsigned long long>(draw), transform, slot);
					return 1;
				}
			}
		}
	}
	return 0;
}

} // namespace

int main() {
	try {
		const int keys = Keys();
		const int runs = Runs();
		if (keys != 0 || runs != 0) return 1;
		std::printf("ok\n");
		return 0;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
