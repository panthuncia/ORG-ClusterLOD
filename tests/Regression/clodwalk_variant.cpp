// One compile of the culling walk's shaders as C++ (clodwalk_hlsl_to_cpp.cpp), with the kernels run in the order that
// ComputeCullingCommands.cpp records them in. CLODWALK_NAME names it, CLODWALK_TEXT is the shaders' text, CLODWALK_FAULT the fault in it;
// the CLOD_* defines are the variant's, as ComputeCullingPass::DeclarePrograms gives them.
#include <stdexcept>

#include "clodwalk_world.h"

#define CLOD_ROOT_CONSTANT_SLOTS_H // the slots are the macros below
#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodWorkGraphRootConstants.h>

#ifndef CLODWALK_FAULT
#define CLODWALK_FAULT 0
#endif
#ifndef CLOD_RT_VIEW
#define CLOD_RT_VIEW 0
#endif
#ifndef CLOD_UNIFIED_RT
#define CLOD_UNIFIED_RT 0
#endif
#ifndef CLOD_ROUTES
#define CLOD_ROUTES 0
#endif
#define CLOD_LATE_LIST CLOD_ROUTES
#ifndef CLOD_RT_VIEW_STREAMS
#define CLOD_RT_VIEW_STREAMS 0
#endif
#define CLOD_COMPUTE_INCLUDE_ONLY 1
#define CLOD_RT_VIEW_PATH_TRACED 0
#define CLOD_SKIP_RT_COVERED 0
#define CLOD_FORCE_VIEW_BRANCH 0
#define CLOD_WG_ENABLE_SW_CLASSIFICATION 1
#define CLOD_WG_ENABLE_SW_NODE_OUTPUT 0
#define CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW 0

#define UintRootConstant0 g_root[0]
#define UintRootConstant1 g_root[1]
#define UintRootConstant2 g_root[2]
#define UintRootConstant3 g_root[3]
#define UintRootConstant4 g_root[4]
#define UintRootConstant5 g_root[5]
#define UintRootConstant6 g_root[6]
#define UintRootConstant7 g_root[7]
#define UintRootConstant8 g_root[8]
#define UintRootConstant9 g_root[9]
#define UintRootConstant10 g_root[10]
#define UintRootConstant11 g_root[11]
#define UintRootConstant20 g_root[20]
#define UintRootConstant21 g_root[21]
#define UintRootConstant22 g_root[22]
#define UintRootConstant23 g_root[23]
#define UintRootConstant24 g_root[24]
#define UintRootConstant25 g_root[25]
#define UintRootConstant26 g_root[26]
#define UintRootConstant27 g_root[27]
#define UintRootConstant28 g_root[28]
#define UintRootConstant29 g_root[29]
#define UintRootConstant33 g_root[33]
#define UintRootConstant34 g_root[34]
#define UintRootConstant41 g_root[41]
#define UintRootConstant42 g_root[42]
#define UintRootConstant46 g_root[46]
#define UintRootConstant47 g_root[47]

namespace CLODWALK_NAME {

namespace CLod {
enum : uint {
	Frame = clodwalk_test::kFrame,
	MeshMetadata = clodwalk_test::kMetadata,
	CutGroups = clodwalk_test::kCutGroups,
	RootPages = clodwalk_test::kRootPages,
	StreamingRuntimeState = clodwalk_test::kRuntimeState,
	StreamingUsedPageBits = clodwalk_test::kUsedPages,
	StreamingLoadRequests = clodwalk_test::kRequests,
	StreamingLoadRequestKeys = clodwalk_test::kRequestKeys,
	StreamingLoadCounter = clodwalk_test::kRequestCounter,
};
}
static uint ResourceDescriptorIndex(uint name) { return name; }

static clodwalk_test::World* g_world = nullptr;
static clodwalk_test::Lists* g_lists = nullptr;
static uint g_root[48] = {};
struct Thread { // what the stubs of the scene know about who asks
	bool objects = false;
	uint draw = 0, placement = 0;
};
static Thread g_thread;
struct DescriptorHeap {
	HlslHeapEntry operator[](uint i) const { return { i == 0u || i >= clodwalk_test::kHeapSize ? nullptr : &g_world->heap[i] }; }
};
static const DescriptorHeap ResourceDescriptorHeap;

#include CLODWALK_TEXT

using namespace clodwalk_test;

template <class Kernel> static void Threads(uint count, uint group, Kernel&& kernel)
{
	const uint threads = (count + group - 1u) / group * group;
	for (uint i = 0u; i < threads; ++i) {
		g_clodRasterDone = g_clodRaysDone = false;
		g_thread = {};
		kernel(i);
	}
}

static uint& Count(uint counter) { return g_world->heap[counter][0]; }
static uint Listed(uint counter) { return min(Count(counter), g_world->capacity); }

static void Shared(bool phase2)
{
	std::fill(std::begin(g_root), std::end(g_root), 0u);
	CLOD_WG_FLAGS = CLOD_WG_FLAG_OCCLUSION_ENABLED | (phase2 ? CLOD_WG_FLAG_PHASE2 : 0u) | (CLOD_RT_VIEW ? CLOD_WG_FLAG_DISABLE_FRUSTUM_CULLING : 0u);
	if (CLOD_RT_VIEW) CLOD_WG_FLAGS &= ~CLOD_WG_FLAG_OCCLUSION_ENABLED;
	if (CLOD_UNIFIED_RT && g_world->raysKeepPages) CLOD_WG_FLAGS |= CLOD_WG_FLAG_RAYS_KEEP_PAGES;
	CLOD_WG_VISIBLE_CLUSTERS_CAPACITY = g_world->capacity;
	const uint units = g_world->capacity / CLOD_LIST_CAPACITY_UNIT;
	CLOD_PC_LIST_CAPACITIES = units | units << CLOD_LIST_CAPACITY_BITS | units << 2u * CLOD_LIST_CAPACITY_BITS | 1u << CLOD_LIST_VOXEL_LEAVES * CLOD_LIST_CAPACITY_BITS;
	CLOD_WG_FORCED_LEVEL = g_world->forcedLevel;
	CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX = kReplay;
	CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX = kReplayState;
	CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX = kDepths;
	CLOD_WG_RT_COARSE_CUT_DESCRIPTOR_INDEX = kCoarseCut;
	CLOD_PC_PHASE2_EXPANSION_FACTOR = g_world->expansion;
}

static void Expand(uint nodes, uint nodeCount, uint nextNodes, uint nextNodeCount, uint leaves, uint leafCount, bool phase2)
{
	Shared(phase2);
	CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX = nodes;
	CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX = nodeCount;
	CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX = nextNodes;
	CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX = nextNodeCount;
	CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX = kRuns;
	CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX = kRunCount;
	CLOD_PC_LEAF_OUTPUT_DESCRIPTOR_INDEX = leaves;
	CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX = leafCount;
	CLOD_PC_VOXEL_LEAF_OUTPUT_DESCRIPTOR_INDEX = kVoxelLeaves;
	CLOD_PC_VOXEL_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX = kVoxelLeafCount;
	g_lists->nodes += Listed(nodeCount);
	Threads(Listed(nodeCount), 64u, [](uint i) { PureComputeTraverseFrontierCS({ i, 0u, 0u }); });
}

static void CullRuns(bool phase2)
{
	Shared(phase2);
	CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX = kRuns;
	CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX = kRunCount;
	const uint perGroup = 64u / g_world->expansion;
	for (uint group = 0u; group * perGroup < Listed(kRunCount); ++group) {
		Threads(64u, 64u, [&](uint i) { PureComputeDenseClusterWorkCS({ group, 0u, 0u }, i); });
	}
}

static void NoteUnfinished(uint nodeCount, bool phase2)
{
	Shared(phase2);
	CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX = nodeCount;
	NotePureComputeUnfinishedCS();
}

// The voxel leaves that were set aside for their own kernel, as the leaves they are.
static void TakeDeferredVoxels()
{
	const StructuredBuffer<PureComputeTraverseNodeRecord> leaves = ResourceDescriptorHeap[kVoxelLeaves];
	for (uint i = 0u; i < min(Count(kVoxelLeafCount), CLodListCapacity(CLOD_LIST_VOXEL_LEAVES)); ++i) {
		const TraverseNodeRecord rec = UnpackPureComputeTraverseNodeRecord(leaves[i]);
		const uint name = rec.nodeIdPacked & CLOD_WALK_NODE_MASK;
		const uint directory = CLodEnterPageOwner(name, CLodLoadPartPageHeader(CLodPageDescriptorIndex(name), CLodPageByteOffset(name)));
		g_lists->voxels.push_back({ rec.drawRecordIndex, rec.assemblyTransformIndex, rec.viewId, directory, CLodLoadPageNode(name).group });
	}
	Count(kVoxelLeafCount) = 0u;
}

static void CullObjects(uint draws, uint count)
{
	Shared(false);
	CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_COUNT = count;
	CLOD_PC_OBJECT_CULL_ACTIVE_DRAW_SET_SRV_INDEX = draws;
	CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_SRV_INDEX = kGenerations;
	CLOD_PC_OBJECT_CULL_VISIBILITY_GENERATION_COUNT = static_cast<uint>(g_world->draws.size());
	CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX = kNodesA;
	CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX = kNodeCountA;
	Threads(count, 64u, [](uint i) {
		g_thread.objects = true;
		PureComputeObjectCullCS({ i, 0u, 0u });
	});
}

// ComputeCullingRecorder::Traverse and CullSkinnedVoxelLeaves.
static void Traverse(bool phase2)
{
	uint nodes = kNodesA, nodeCount = kNodeCountA, nextNodes = kNodesB, nextNodeCount = kNodeCountB;
	Count(kLeafCount) = Count(kRunCount) = 0u;
	for (uint level = 0u; level < g_world->levels; ++level) {
		if (!phase2 && Count(nodeCount) != 0u) g_lists->levelsWalked = level + 1u;
		Count(nextNodeCount) = 0u;
		Expand(nodes, nodeCount, nextNodes, nextNodeCount, kLeaves, kLeafCount, phase2);
		std::swap(nodes, nextNodes);
		std::swap(nodeCount, nextNodeCount);
	}
	NoteUnfinished(nodeCount, phase2);
	// The leaf kernel is this one without the rest (CLOD_PC_LEAF_ONLY).
	Expand(kLeaves, kLeafCount, kNone, kNone, kNone, kNone, phase2);
	CullRuns(phase2);
	TakeDeferredVoxels();
}

static void Phase1(World& world, Lists& lists)
{
	g_world = &world;
	g_lists = &lists;
	for (const uint counter : { kNodeCountA, kNodeCountB, kLeafCount, kRunCount, kVoxelLeafCount, kRequestCounter }) Count(counter) = 0u;
	for (const uint buffer : { kReplayState, kUsedPages }) std::fill(world.heap[buffer].begin(), world.heap[buffer].end(), 0u);
	std::fill_n(world.heap[kCoarseCut].begin(), CLOD_RT_COARSE_RECORDS_OFFSET / 4u, 0u);

	CullObjects(kDraws, world.rasterDraws);
	CullObjects(kLateDraws, world.lateDraws);
	Traverse(false);

	const std::vector<uint>& replay = world.heap[kReplay];
	for (uint i = 0u; i < world.heap[kReplayState][0]; ++i) {
		const uint* row = replay.data() + i * CLOD_NODE_REPLAY_STRIDE_BYTES / 4u;
		lists.replayed.push_back({ 0u, row[0], row[1], row[2], row[3] });
	}
	for (uint i = 0u; i < world.heap[kReplayState][1]; ++i) {
		const uint* row = replay.data() + (CLOD_REPLAY_MESHLET_REGION_OFFSET + i * CLOD_MESHLET_REPLAY_STRIDE_BYTES) / 4u;
		lists.replayed.push_back({ 1u + row[1], row[0], row[2] ^ row[3] << 20u, row[4], row[5] });
	}
	const auto record = [&](uint i) { return world.heap[kCoarseCut].data() + (CLOD_RT_COARSE_RECORDS_OFFSET + i * CLOD_RT_COARSE_RECORD_BYTES) / 4u; };
	for (uint i = 0u; i < world.heap[kCoarseCut][0]; ++i) {
		const uint* taker = record(i);
		if (taker[2] >= CLOD_RT_COARSE_TABLE_ENTRIES) continue; // no room: walked
		const uint* entry = world.heap[kCoarseCut].data() + (CLOD_RT_COARSE_TABLE_OFFSET + taker[2] * CLOD_RT_COARSE_TABLE_ENTRY_BYTES) / 4u;
		const uint first = entry[CLOD_RT_COARSE_TABLE_FIRST_OFFSET / 4u];
		if (first != i) lists.coarse.push_back({ taker[0], taker[1], record(first)[0], record(first)[1], entry[0] & ((1u << CLOD_RT_COARSE_KEY_PART_BITS) - 1u) });
	}
}

static void Phase2(World& world, Lists& lists)
{
	g_world = &world;
	g_lists = &lists;
	// SeedFromOcclusionReplay.
	const uint replayedNodes = world.heap[kReplayState][0], replayedClusters = world.heap[kReplayState][1];
	Count(kNodeCountA) = Count(kRunCount) = Count(kLeafCount) = 0u;
	Shared(true);
	CLOD_PC_FRONTIER_OUTPUT_DESCRIPTOR_INDEX = kNodesA;
	CLOD_PC_FRONTIER_OUTPUT_COUNT_DESCRIPTOR_INDEX = kNodeCountA;
	Threads(min(replayedNodes, world.capacity), 64u, [](uint i) { SeedPureComputeReplayNodesCS({ i, 0u, 0u }); });
	Shared(true);
	CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX = kRuns;
	CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX = kRunCount;
	CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX = kLeafCount; // of voxel clusters, none here: clodcull_voxel_cluster_occlusion_gpu.cpp has them
	Threads(min(replayedClusters, world.capacity), 32u, [](uint i) { SeedPureComputeReplayClustersCS({ i, 0u, 0u }); });
	CullRuns(true);

	Traverse(true);
}

static void Finish(World& world, Lists& lists)
{
	const StructuredBuffer<CLodStreamingRequest> requests = ResourceDescriptorHeap[kRequests];
	lists.requests.clear();
	for (uint i = 0u; i < Count(kRequestCounter); ++i) lists.requests.push_back({ requests[i].page, requests[i].drawRecordIndex, requests[i].viewId, 0u, 0u });
	lists.used = world.heap[kUsedPages];
	lists.dropped = world.heap[kReplayState][2] + world.heap[kReplayState][3];
}

static const struct Registration {
	Registration()
	{
		Walks().push_back({ CLODWALK_LABEL, CLODWALK_FAULT, [](World& world, Lists& lists) { Phase1(world, lists); Finish(world, lists); },
			[](World& world, Lists& lists) { Phase2(world, lists); Finish(world, lists); } });
	}
} kRegistration;

} // namespace CLODWALK_NAME
