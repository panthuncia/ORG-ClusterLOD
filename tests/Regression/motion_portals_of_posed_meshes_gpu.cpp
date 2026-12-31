// When culling goes through a portal of a posed mesh into the part behind it. Where merged clusters stand for the part, their error decides
// for both: they are drawn exactly where it closes the portal, so an open one draws the part twice. Where none do, the portal is open at any
// distance, as its bounds do not know where the pose has put the part.
//   Controls: a mesh at rest, whose errors alone decide, and a forced level, which opens all.
// The kernel is production text: clodPageWalk.hlsli's CLodWalkOpenPortal over a page that holds one portal.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

struct Case {
	const char* name;
	uint32_t posed, forced, isNear, merged; // isNear: the merged clusters' error is too large
	uint32_t open;
	bool control;
};
constexpr Case kCases[] = {
	{ "at rest, merged, near", 0u, 0u, 1u, 1u, 1u, true },
	{ "at rest, merged, far", 0u, 0u, 0u, 1u, 0u, true },
	{ "forced level, merged, far", 0u, 1u, 0u, 1u, 1u, true },
	{ "posed, merged, near", 1u, 0u, 1u, 1u, 1u, true },
	{ "posed, not merged, far", 1u, 0u, 0u, 0u, 1u, true },
	{ "posed, merged, far", 1u, 0u, 0u, 1u, 0u, false },
};
constexpr uint32_t kCaseCount = static_cast<uint32_t>(std::size(kCases));

const char* const kStubs = R"(
static const uint CLOD_PORTAL_SLOT_NONE = 65535u, CLOD_PAGE_NODE_FLAG_VOXEL_STAND_IN = 1u, CLOD_PAGE_NODE_FLAG_TRACED = 2u;
static const uint CLOD_PAGE_SECTION_UNIT = 1u, CLOD_PORTAL_STRIDE = 1u, CLOD_PART_INSTANCE_STRIDE = 1u, CLOD_PART_INSTANCE_RECORD_PART_NAME_BYTE_OFFSET = 0u;
static const uint CLOD_PAGE_NONE = 0xFFFFFFFFu, CLOD_WALK_ROUNDS = 2u;
#define CLOD_WALK_LOOP [loop]
#define CLOD_VIEW_BRANCH_VOXEL 0
struct CLodPageNode { uint target; };
struct CLodPartPageHeader { uint portalsOffset, instancesOffset; };
struct CLodWalkPage { uint directory, owner; };
struct CLodWalkView { bool above; bool merged; };
struct CLodWalkFor { bool raster, rays; };
struct CLodWalkErrors { float error; };
struct CLodWalkMissing { uint pad; };
struct CLodWalkLink { bool allTriangles; };
struct CLodPortalRecord { uint link, sourceEntry, voxelSourceEntry, instance; };
struct Slab { uint Load(uint at) { return 0u; } };
static bool g_merged;
CLodWalkFor CLodWalkForOf(bool raster, bool rays) { CLodWalkFor r = { raster, rays }; return r; }
bool CLodWalkForAny(CLodWalkFor x) { return x.raster || x.rays; }
CLodWalkFor CLodWalkPurposes() { return CLodWalkForOf(true, true); }
CLodWalkFor CLodWalkInBranches(CLodPageNode node, CLodWalkFor asked) { return asked; }
uint CLodPageNodeFlags(CLodPageNode node) { return CLOD_PAGE_NODE_FLAG_TRACED; }
CLodWalkErrors CLodWalkNodeErrors(CLodPageNode n, uint name, CLodPartPageHeader h, CLodWalkView v, CLodWalkFor asked, out float3 c, out float r)
{ c = 0.0f; r = 1.0f; return (CLodWalkErrors)0; }
CLodWalkFor CLodWalkAbove(CLodWalkErrors errors, CLodWalkView view, CLodWalkFor asked) { return CLodWalkForOf(view.above, view.above); }
uint CLodPageByteOffset(uint name) { return 0u; }
CLodPortalRecord CLodPortalRecord_Load(Slab slab, uint at)
{ const uint source = g_merged ? 1u : CLOD_PORTAL_SLOT_NONE; CLodPortalRecord r = { 0u, source, source, 0u }; return r; }
float CLodWalkPriority(CLodWalkErrors errors) { return 1.0f; }
bool CLodWalkLinksDiffer(uint link) { return false; }
CLodWalkFor CLodWalkRound(uint round, bool apart, CLodWalkFor wanted) { return CLodWalkForOf(round == 0u && wanted.raster, round == 0u && wanted.rays); }
CLodWalkLink CLodWalkLinkOf(uint link, bool forRaster) { CLodWalkLink r = { true }; return r; }
bool CLodWalkAsks(CLodWalkFor x) { return x.raster; }
bool CLodWalkKeeps(CLodWalkFor x) { return false; }
bool CLodLinkUsable(CLodWalkPage p, CLodWalkLink l, CLodWalkView v, float priority, bool asks, bool keeps, inout CLodWalkMissing m) { return true; }
bool CLodEntryUsable(uint d, uint o, uint e, CLodWalkView v, float priority, bool asks, bool keeps, inout CLodWalkMissing m) { return true; }
void CLodWalkNoteMissing(CLodPageNode n, bool leaf, CLodWalkMissing m, float3 c, float r, float priority, CLodWalkView v) {}
void CLodMarkPageUsed(uint name) {}
void CLodNoteVirtualShadowWorkDropped(uint n) {}
uint CLodEnterReference(uint directory, uint part) { return 0u; }
uint CLodPortalNodeEntry(CLodPortalRecord r) { return 0u; }
uint CLodPortalNodeBlock(CLodPortalRecord r) { return 0u; }
uint CLodPageInPart(uint directory, uint entry) { return 0u; }
uint CLodNodeName(uint page, uint block) { return 0u; }
uint CLodInstanceName(uint node, uint offset, uint instance) { return 0u; }
)";

const char* const kMain = R"(
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint4> cases = ResourceDescriptorHeap[0];
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[3];
    const uint4 c = cases[id.x];
    CLodWalkView view = { c.z != 0u, c.w != 0u };
    g_merged = view.merged;
    const CLodWalkPortal portal = OPEN((CLodPageNode)0, 0u, (CLodPartPageHeader)0, (CLodWalkPage)0, c.x != 0u, c.y != 0u, view);
    results[id.x] = (portal.openFor.raster ? 1u : 0u) | (portal.openFor.rays ? 2u : 0u);
}
)";

std::string Kernel() {
	const std::string walk = ReadText(PAGE_WALK);
	const auto withoutSlab = [](std::string text) {
		const std::string load = vsm_review::Line(text, "ByteAddressBuffer slab =");
		text.replace(text.find(load), load.size(), "Slab slab;\n");
		return text;
	};
	const std::string open = vsm_review::Block(walk, "uint CLodWalkRasterSource(") +
		withoutSlab(vsm_review::Block(walk, "CLodWalkFor CLodWalkPortalWanted(")) +
		withoutSlab(vsm_review::Block(walk, "CLodWalkPortal CLodWalkOpenPortal("));
	const bool apart = open.find("bool posed, bool forcedLevel") != std::string::npos; // before, the caller joined the two
	return kStubs + vsm_review::Block(walk, "struct CLodWalkPortal") + open +
		(apart ? "#define OPEN(n, name, h, p, posed, forced, v) CLodWalkOpenPortal(n, name, h, p, posed, forced, v)\n"
			   : "#define OPEN(n, name, h, p, posed, forced, v) CLodWalkOpenPortal(n, name, h, p, posed || forced, v)\n") + kMain;
}

int Run() {
	Gpu gpu;
	gpu.MakeWords(0, kCaseCount * 4u, 4u);
	gpu.MakeWords(1, kCaseCount);
	std::vector<uint32_t> cases;
	for (const Case& test : kCases) cases.insert(cases.end(), { test.posed, test.forced, test.isNear, test.merged });
	gpu.Write(0, cases);
	const auto pipeline = gpu.Compile("motion_portals_of_posed_meshes", "CSMain", Kernel(), {});
	gpu.Run(pipeline.Get(), {}, { kCaseCount, 1u, 1u });
	const std::vector<uint32_t> results = gpu.Read(1);
	bool controls = true, posed = true;
	for (uint32_t i = 0; i < kCaseCount; ++i) {
		const uint32_t expected = kCases[i].open != 0u ? 3u : 0u; // for raster and for rays
		if (results[i] == expected) continue;
		std::printf("%s: expected %u, got %u (1 raster, 2 rays)\n", kCases[i].name, expected, results[i]);
		(kCases[i].control ? controls : posed) = false;
	}
	if (!controls) {
		std::printf("CONTROL broken\n");
		return 2;
	}
	std::printf(posed ? "PASS\n" : "BUG motion-portals: a posed part is drawn beside the merged clusters that stand for it\n");
	return posed ? 0 : 1;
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
