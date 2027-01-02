// The clusters of deferred voxel leaves: listed a record each (ExpandPureComputeVoxelLeavesCS) and taken a thread each
// (PureComputeSkinnedVoxelClustersCS), against one thread that walks each leaf (CLodAppendVoxelRasterWorkForLeaf, which work graphs use).
// Both must hand on the same clusters, once each, with the same draw, placement, page and material slot.
// The kernels and what they share are production text, cut at run time, over pages of a test's own.
// Scenes: leaves of no cluster, of one, of as many as a group has threads and one more or fewer, of several pages; a leaf with a page that
// is not in, or is no voxel page; no leaf at all; more clusters than the list holds, which has to be counted.
// Controls: what the walk hands on is what the scene was made of, and faults in the splitting are noticed.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <random>
#include <string>

#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>

#include "clodculling_shader_text.h"
#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

enum Buffer : uint32_t { kLeaves, kLeafCount, kClusters, kClusterCount, kNodes, kPages, kDrawn, kNoted };
constexpr uint32_t kPageRows = 32768, kClustersPerPage = 64;
constexpr uint32_t kListCapacity = CLOD_LIST_CAPACITY_UNIT; // the shortest there is

const char* const kScene = R"(
#define WGTelemetryAdd(counter, value)
#define CLOD_WG_ENABLE_VOXEL_OUTPUT 1
#define CLOD_PC_VOXEL_LEAF_ONLY 1
#define CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW 0
#define CLOD_PC_REPLAYS_VOXEL_CLUSTERS 1
static const uint CLOD_PAGE_NONE = 0u;
static const uint CLOD_VOXEL_PAGE_MAGIC = 7u;
static const uint CLOD_WALK_NODE_MASK = 0x0FFFFFFFu;
struct TestNode { uint target; uint clusters; uint directory; };
struct TestPage { uint isIn; uint formatAndKind; uint clusterCount; uint slot; };
typedef TestNode CLodPageNode;
struct CLodRunAddress { uint word; };
struct CLodVoxelPageHeader { uint formatAndKind; uint clusterCount; };
struct CLodPartPageHeader { uint runsOffset; };
struct CLodPageRun { uint slot; };
struct TraverseNodeRecord { uint drawRecordIndex; uint viewId; uint nodeIdPacked; uint assemblyTransformIndex; };
struct ClodDrawRecord { uint instanceTransformIndex; };
struct CLodMeshMetadata { uint vertexFlags; };
struct ClodCamera { uint view; };
uint CLodRunAddressEntry(CLodRunAddress a) { return a.word >> 16u; }
uint CLodRunAddressRun(CLodRunAddress a) { return a.word & 0xFFFFu; }
uint CLodPageNodeFirstCluster(CLodPageNode n) { return n.clusters & 0xFFFFu; }
uint CLodPageNodeClusterCount(CLodPageNode n) { return n.clusters >> 16u; }
CLodPageNode CLodLoadPageNode(uint name) { StructuredBuffer<TestNode> nodes = ResourceDescriptorHeap[8]; return nodes[name]; }
TestPage PageAt(uint address) { StructuredBuffer<TestPage> pages = ResourceDescriptorHeap[10]; return pages[address]; }
uint CLodPageDescriptorIndex(uint address) { return 0u; }
uint CLodPageByteOffset(uint address) { return address; }
uint CLodPageInPart(uint directory, uint entry) { return PageAt(directory + entry).isIn != 0u ? directory + entry : CLOD_PAGE_NONE; }
CLodPartPageHeader CLodLoadPartPageHeader(uint slab, uint offset) { const CLodPartPageHeader h = { offset }; return h; }
uint CLodEnterPageOwner(uint name, CLodPartPageHeader header) { return CLodLoadPageNode(name).directory; }
CLodVoxelPageHeader CLodLoadVoxelPageHeader(uint slab, uint offset)
{
    const TestPage page = PageAt(offset);
    const CLodVoxelPageHeader h = { page.formatAndKind, page.clusterCount };
    return h;
}
CLodPageRun CLodLoadPageRun(uint slab, uint offset, uint runs, uint run) { const CLodPageRun r = { PageAt(offset).slot + run }; return r; }
uint CLodRunMaterialSlot(CLodPageRun run) { return run.slot; }
ClodDrawRecord ClodHostLoadDrawRecord(uint draw) { const ClodDrawRecord r = { draw }; return r; }
uint ClodLoadMeshMetadataIndex(ClodDrawRecord r) { return 0u; }
CLodMeshMetadata CLodLoadMeshMetadata(uint index) { return (CLodMeshMetadata)0; }
row_major matrix ClodComposeAssemblyModel(uint draw, uint placement) { return (float4x4)0; }
float MaxAxisScale_RowVector(row_major matrix m) { return 1.0f; }
StructuredBuffer<ClodCamera> ClodHostCameras() { StructuredBuffer<ClodCamera> cameras = ResourceDescriptorHeap[2]; return cameras; }
uint OrgDispatchLinearThread(uint2 thread, uint threads) { return thread.x; }
void CLodNoteTraversalDropped(uint count) { RWStructuredBuffer<uint> noted = ResourceDescriptorHeap[15]; InterlockedAdd(noted[0], count); }
void CLodNoteVirtualShadowWorkDropped(uint count) { RWStructuredBuffer<uint> noted = ResourceDescriptorHeap[15]; InterlockedAdd(noted[1], count); }

// Whose cluster it is, and how often it came.
void CLodAppendVoxelRasterClusterWork(CLodMeshMetadata metadata, uint draw, uint placement, uint view, uint page, CLodVoxelPageHeader header,
    uint firstCluster, uint clusterCount, uint materialSlot, float4x4 model, float scale, ClodCamera camera, bool dirty)
{
    RWStructuredBuffer<uint2> drawn = ResourceDescriptorHeap[13];
    for (uint i = 0u; i < clusterCount; ++i)
    {
        const uint at = page * 64u + firstCluster + i;
        InterlockedAdd(drawn[at].x, 1u);
        InterlockedAdd(drawn[at].y, draw * 1000003u + view * 7919u + placement * 31u + materialSlot + (header.clusterCount << 20u));
    }
}
)";

const char* const kOneThreadALeaf = R"(
[numthreads(64, 1, 1)]
void WalkLeavesCS(const uint3 dispatchThreadID : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeTraverseNodeRecord> leaves = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> count = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
    if (dispatchThreadID.x >= count[0]) return;
    const TraverseNodeRecord rec = UnpackPureComputeTraverseNodeRecord(leaves[dispatchThreadID.x]);
    const CLodPageNode node = CLodLoadPageNode(rec.nodeIdPacked & CLOD_WALK_NODE_MASK);
    CLodAppendVoxelRasterWorkForLeaf((CLodMeshMetadata)0, rec.drawRecordIndex, rec.assemblyTransformIndex, rec.viewId, node, node.directory,
        (float4x4)0, 1.0f, (ClodCamera)0, false);
}
)";

struct Fault {
	const char* name;
	const char* text; // there exactly once
	const char* fault;
};
constexpr Fault kFaults[] = {
	{ "a leaf's last cluster is lost", "output < written; ++i, ++output", "output + 1u < written; ++i, ++output" },
	{ "what is beyond one group's threads is lost", "for (uint i = 0u; i < page.count && output < written", "for (uint i = 0u; i < page.count && output < min(written, 64u)" },
	{ "leaves of one wave share places", "WaveReadLaneFirst(base) + waveOffset", "WaveReadLaneFirst(base)" },
	{ "the next page starts where the first did", "    walk.first = 0u;\n", "" },
	{ "the next page is the same", "    ++walk.entry;\n", "" },
	{ "places of missing clusters keep what was there", "    for (; output < written; ++output) {", "    for (; false; ++output) {" },
	{ "what the list has no place for is not counted", "    CLodNoteTraversalDropped(wanted - written);\n", "" },
	{ "a full list is written past its end", "min(wanted, capacity - min(base, capacity))", "min(wanted, capacity)" },
	{ "the last cluster of the list is not taken", "index >= min(voxelClusterCount[0], CLodListCapacity(CLOD_LIST_RUNS))",
		"index + 1u >= min(voxelClusterCount[0], CLodListCapacity(CLOD_LIST_RUNS))" },
	{ "a record of no cluster is taken", "if (UnpackClusterCount(rec.clusterIndexAndCount) == 0u)", "if (false)" },
};

std::string Text(const std::string& path) {
	std::string text = ReadText(path.c_str());
	std::erase(text, '\r');
	return text;
}

std::string Kernels(const Fault* fault) {
	const std::string folder = std::string(CLOD_SHADERS) + "/";
	const std::string work = Text(folder + "include/clodVoxelRasterWork.hlsli"), culling = Text(folder + "computeCulling.hlsl");
	const std::string records = Text(folder + "include/clodCullingRecords.hlsli");
	std::string constants = Text(CLOD_PC_ROOT_CONSTANTS);
	constants.erase(constants.find("#pragma once"), 12u);
	std::string text = constants + kScene;
	text += vsm_review::Block(records, "struct CLodClusterRunRecord") + "\n";
	for (const char* name : { "uint PackClusterIndexAndCount(", "uint UnpackClusterFirstIndex(", "uint UnpackClusterCount(" }) text += vsm_review::Block(records, name) + "\n";
	for (const char* name : { "struct PureComputeTraverseNodeRecord", "struct PureComputeClusterRunRecord", "TraverseNodeRecord UnpackPureComputeTraverseNodeRecord(",
			 "CLodClusterRunRecord UnpackPureComputeClusterRunRecord(", "uint CLodListCapacity(" }) {
		text += vsm_review::Block(culling, name) + "\n";
	}
	text += Between(work, "struct CLodVoxelLeafWalk", "#endif\n");
	text += EntryPoint(culling, "ExpandPureComputeVoxelLeavesCS") + "\n" + EntryPoint(culling, "PureComputeSkinnedVoxelClustersCS") + "\n" + kOneThreadALeaf;
	if (fault != nullptr) {
		const size_t at = text.find(fault->text);
		Require(at != std::string::npos && text.find(fault->text, at + 1u) == std::string::npos, std::string("not there once: ") + fault->text);
		text.replace(at, std::string(fault->text).size(), fault->fault);
	}
	return text;
}

struct Scene {
	std::vector<uint32_t> leaves, nodes, pages = std::vector<uint32_t>(4u, 0u); // page 0 is none
	uint32_t count = 0, clusters = 0, reached = 0; // reached: clusters in front of a page that is missing

	// A leaf of `wanted` clusters, from cluster `first` of a page of `perPage`. broken: this page of it is not in (1) or no voxel page (2).
	void Leaf(uint32_t wanted, uint32_t first, uint32_t perPage, uint32_t slot, uint32_t broken = 0u, uint32_t brokenPage = 0u) {
		const uint32_t directory = static_cast<uint32_t>(pages.size() / 4u), run = count % 5u;
		pages.insert(pages.end(), { 0u, 0u, 0u, 0u }); // entry 0
		nodes.insert(nodes.end(), { 1u << 16u | run, wanted << 16u | first, directory });
		uint32_t left = wanted, at = first, page = 0u;
		bool whole = true;
		do {
			const bool bad = broken != 0u && page == brokenPage;
			pages.insert(pages.end(), { bad && broken == 1u ? 0u : 1u, bad ? 9u : 7u, perPage, slot + page * 100u });
			const uint32_t here = std::min(left, perPage - at);
			whole = whole && !bad;
			reached += whole ? here : 0u;
			left -= here, at = 0u, ++page;
		} while (left != 0u);
		leaves.insert(leaves.end(), { (count * 37u & 0x3FFFFFu) | (count % 3u) << 22u, count | 0x30000000u, count * 11u }); // with a walk's marks
		++count, clusters += wanted;
	}
};

struct Result {
	std::vector<uint32_t> drawn;
	uint32_t listed = 0, dropped = 0, missing = 0;
};

struct Programs {
	ComPtr<ID3D12PipelineState> expand, take, walk;
};

Result RunScene(Gpu& gpu, const Programs& programs, const Scene& scene, bool split) {
	std::array<uint32_t, kRootConstants> constants{};
	constants[20] = Gpu::Srv(kLeaves), constants[21] = Gpu::Srv(kLeafCount), constants[24] = Gpu::Uav(kClusters), constants[25] = Gpu::Uav(kClusterCount);
	for (uint32_t list = 0u; list < CLOD_LIST_KINDS; ++list) constants[46] |= 1u << list * CLOD_LIST_CAPACITY_BITS;
	gpu.Write(kLeafCount, { scene.count });
	gpu.Write(kClusterCount, { 0u });
	gpu.Write(kNoted, { 0u, 0u });
	gpu.Write(kDrawn, std::vector<uint32_t>(kPageRows * kClustersPerPage * 2u, 0u));
	// What an earlier list left: clusters that are none of these leaves'.
	std::vector<uint32_t> stale(kListCapacity * 5u);
	for (uint32_t i = 0u; i < kListCapacity; ++i) stale[i * 5u + 2u] = 1u << 16u, stale[i * 5u + 3u] = kPageRows - 1u;
	gpu.Write(kClusters, stale);
	if (scene.count != 0u) {
		gpu.Write(kLeaves, scene.leaves);
		gpu.Write(kNodes, scene.nodes);
		gpu.Write(kPages, scene.pages);
	}
	const Groups leafGroups{ (scene.count + 63u) / 64u, 1u, 1u };
	Result result;
	if (!split) gpu.Run(programs.walk.Get(), constants, leafGroups);
	else {
		gpu.Run(programs.expand.Get(), constants, leafGroups);
		result.listed = gpu.Read(kClusterCount)[0];
		constants[20] = Gpu::Srv(kClusters), constants[21] = Gpu::Srv(kClusterCount);
		gpu.Run(programs.take.Get(), constants, { (std::min(result.listed, kListCapacity) + 63u) / 64u, 1u, 1u }); // as BuildPureComputeDispatchArgsCS
	}
	const auto noted = gpu.Read(kNoted);
	result.dropped = noted[0], result.missing = noted[1];
	result.drawn = gpu.Read(kDrawn);
	return result;
}

std::string Check(Gpu& gpu, const Programs& programs, const Scene& scene) {
	const Result one = RunScene(gpu, programs, scene, false), split = RunScene(gpu, programs, scene, true);
	uint32_t total = 0u, splitTotal = 0u;
	for (size_t i = 0; i < one.drawn.size(); i += 2u) total += one.drawn[i], splitTotal += split.drawn[i];
	Require(total == scene.reached, "the walk hands on " + std::to_string(total) + " clusters of " + std::to_string(scene.reached));
	if (split.listed != scene.clusters) return "lists " + std::to_string(split.listed) + " clusters of " + std::to_string(scene.clusters);
	const uint32_t room = std::min(scene.clusters, kListCapacity);
	if (split.dropped != scene.clusters - room) return "says that " + std::to_string(split.dropped) + " found no place, of " + std::to_string(scene.clusters - room);
	if (split.missing != one.missing) return "says that " + std::to_string(split.missing) + " leaves are not whole, of " + std::to_string(one.missing);
	if (room == scene.clusters) return split.drawn == one.drawn ? "" : "other clusters: " + std::to_string(splitTotal) + " against " + std::to_string(total);
	for (size_t i = 0; i < one.drawn.size(); i += 2u) {
		if (split.drawn[i] != 0u && (split.drawn[i] != one.drawn[i] || split.drawn[i + 1u] != one.drawn[i + 1u])) return "a full list has a cluster that is none, or twice";
	}
	return splitTotal == room ? "" : "a full list hands on " + std::to_string(splitTotal) + " clusters of " + std::to_string(room);
}

std::vector<std::pair<const char*, Scene>> Scenes() {
	std::vector<std::pair<const char*, Scene>> scenes(7);
	scenes[0].first = "edges";
	for (const uint32_t clusters : { 0u, 1u, 2u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u, 168u }) {
		for (const uint32_t perPage : { 13u, 64u }) {
			for (const uint32_t first : { 0u, 5u }) scenes[0].second.Leaf(clusters, first, perPage, 3u);
		}
	}
	scenes[1].first = "many";
	std::mt19937 random(7u);
	for (uint32_t i = 0u; i < 1000u; ++i) {
		const uint32_t perPage = 1u + random() % 64u, clusters = random() % (i % 50u == 0u ? 169u : 20u), first = random() % perPage;
		scenes[1].second.Leaf(clusters, first, perPage, i % 50u);
	}
	scenes[2].first = "broken pages";
	for (uint32_t i = 0u; i < 100u; ++i) scenes[2].second.Leaf(20u + i % 30u, i % 10u, 10u, i, 1u + i % 2u, i % 3u);
	scenes[3].first = "no leaf";
	scenes[4].first = "one cluster";
	scenes[4].second.Leaf(1u, 63u, 64u, 9u);
	scenes[5].first = "a full list";
	for (uint32_t i = 0u; i < 600u; ++i) scenes[5].second.Leaf(100u + i % 69u, 0u, 64u, i % 7u);
	scenes[6].first = "a list that is just full";
	for (uint32_t i = 0u; i < 512u; ++i) scenes[6].second.Leaf(128u, 0u, 64u, i % 7u);
	return scenes;
}

int Run() {
	Gpu gpu;
	gpu.MakeWords(kLeaves, 2048u * 3u, 3u);
	gpu.MakeWords(kLeafCount, 1u);
	gpu.MakeWords(kClusters, kListCapacity * 5u, 5u);
	gpu.MakeWords(kClusterCount, 1u);
	gpu.MakeWords(kNodes, 2048u * 3u, 3u);
	gpu.MakeWords(kPages, kPageRows * 4u, 4u);
	gpu.MakeWords(kDrawn, kPageRows * kClustersPerPage * 2u, 2u);
	gpu.MakeWords(kNoted, 2u);
	const auto programs = [&](const Fault* fault) {
		const std::string text = Kernels(fault);
		return Programs{ gpu.Compile("clod_voxel_expand", "ExpandPureComputeVoxelLeavesCS", text, {}), gpu.Compile("clod_voxel_take", "PureComputeSkinnedVoxelClustersCS", text, {}),
			gpu.Compile("clod_voxel_walk", "WalkLeavesCS", text, {}) };
	};
	const auto scenes = Scenes();
	const Programs asTheyAre = programs(nullptr);
	for (const auto& [name, scene] : scenes) {
		Require(scene.pages.size() / 4u < kPageRows && scene.count <= 2048u, "the scene is too large");
		if (const std::string difference = Check(gpu, asTheyAre, scene); !difference.empty()) {
			std::printf("BUG %s: %s\n", name, difference.c_str());
			return 1;
		}
		std::printf("ok %s: %u leaves, %u clusters\n", name, scene.count, scene.clusters);
	}
	for (const Fault& fault : kFaults) {
		const Programs faulty = programs(&fault);
		std::string seen;
		for (const auto& [name, scene] : scenes) {
			try {
				if (const std::string difference = Check(gpu, faulty, scene); !difference.empty()) seen = std::string(name) + ": " + difference;
			} catch (const std::exception& e) { // in what both share
				seen = std::string(name) + ": " + e.what();
			}
			if (!seen.empty()) break;
		}
		std::printf("%s: %s%s%s\n", seen.empty() ? "CONTROL broken, NOT NOTICED" : "noticed", fault.name, seen.empty() ? "" : " -> ", seen.c_str());
		if (seen.empty()) return 2;
	}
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
