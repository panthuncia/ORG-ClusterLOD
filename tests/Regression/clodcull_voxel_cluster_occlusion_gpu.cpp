// The occlusion test of each voxel cluster in a camera's culling (CLOD_VOXEL_CLUSTER_OCCLUSION), over both phases of a frame: phase 1 against
// the last frame's depth, seen with its matrices, and phase 2, for what phase 1 put off, against this frame's.
// The kernels are production text, cut at run time: CLodAppendVoxelRasterClusterWork with and without the live bounds (the kernel of deforming
// clusters, and the walk, which rigid ones are drawn in), the replay list, its dispatch arguments, its seeding. The depth texture is a
// stand-in, as is the kernel that takes the replayed triangle clusters. The dispatches are in the order of ComputeCullingCommands.cpp.
// The oracle is on the CPU: points on the sphere that a cluster's cubes are in, grown by what its material may displace them, against the
// pictures' pixels. A cluster with such a point in front of this frame's picture has to be drawn; one that is behind all pixels of its
// rectangle, when that is small enough to be read pixel by pixel, must not be. Both hold for phase 1 with the last frame's picture.
// Clusters are drawn once at most, each as the one it is, and no replayed triangle cluster is lost, also when the replay list is full.
// Planted faults have to be noticed. WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>
#include <map>
#include <random>
#include <string>

#include "clodculling_shader_text.h"
#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

enum RootConstant : uint32_t {
	UintRootConstant0, UintRootConstant1, UintRootConstant2, UintRootConstant3, UintRootConstant4, UintRootConstant5, UintRootConstant6, UintRootConstant8 = 8,
	UintRootConstant9, UintRootConstant11 = 11, UintRootConstant20 = 20, UintRootConstant21, UintRootConstant22, UintRootConstant23, UintRootConstant24,
	UintRootConstant25, UintRootConstant26, UintRootConstant29 = 29, UintRootConstant42 = 42, UintRootConstant46 = 46
};
#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>

namespace {

using namespace limits_test;

enum Buffer : uint32_t {
	kReplay, kState, kRuns, kRunCount, kVoxelCount, kArgs, kDemand, kClusters, kCameras, kPyramids, kDepths, kQueues, kRigid, kRigidCount, kSkinned, kSkinnedCount,
	kVisible, kVisibleTransforms, kVisibleCount1, kVisibleCount2, kDraws, kTriangles, kBuffers
};
static_assert(kBuffers <= Gpu::kMaxBuffers);
// As in clodWorkGraphRootConstants.h, which cannot be included beside the names above; Kernels() checks them.
enum Flag : uint32_t { kOcclusion = 1u << 1, kPhase2 = 1u << 3 };
enum WorkGraphConstant : uint32_t { kCVisible = 2, kCVisibleCount = 3, kCBaseCount = 4, kCReplay = 5, kCState = 6, kCDepths = 8, kCFlags = 9, kCCapacity = 11, kCTransforms = 29 };

constexpr uint32_t kSize = 256, kMips = 9, kPyramidWords = 87381, kListCapacity = CLOD_LIST_CAPACITY_UNIT, kMaxClusters = 80000, kReplayOffset = 64, kClusterWords = 12;
constexpr uint32_t kDrawCount = 40, kViews = 2, kView = 1, kCameraWords = 70, kStaleWord = 0xDEADBEEFu;

const char* const kScene = R"(
#define WGTelemetryAdd(counter, value)
#define CLOD_WG_ENABLE_VOXEL_OUTPUT 1
#define CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW 0
#define CLOD_PC_VOXEL_LEAF_ONLY 1
#define CLOD_WG_VOXEL_RASTER_QUEUE_DESCRIPTOR_BUFFER_ID 22
#define ResourceDescriptorIndex(name) name
static const uint CLOD_REPLAY_MESHLET_REGION_OFFSET = 64u;
static const uint CLOD_MESHLET_REPLAY_STRIDE_BYTES = 24u;
static const uint CLOD_NODE_REPLAY_CAPACITY = 1024u;
static const uint CLOD_VOXEL_MAX_CUBES_PER_CLUSTER = 128u;
static const uint CLOD_CLUSTER_CULL_FLAG_ANIMATED = 1u;
static const uint CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW = 2u;
static const uint CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX = 0u;
struct ClodCamera
{
    row_major float4x4 view; row_major float4x4 projection; row_major float4x4 prevView; row_major float4x4 prevUnjitteredProjection;
    uint isOrtho; uint depthResX; uint depthResY; uint numDepthMips; float2 UVScaleToNextPowerOf2;
};
struct ClodBoundingSphere { float4 sphere; };
struct TestDraw { float3 place; float scale; float displacementBound; uint skinningSlot; };
struct ClodMeshTemplate { uint skinningInstanceSlot; float displacementBound; };
struct ClodDrawRecord { uint instanceTransformIndex; };
struct CLodMeshMetadata { uint vertexFlags; };
struct CLodVoxelPageHeader { uint descriptorOffset; uint boneIndexStreamOffset; };
struct CLodPagePlace { uint slabDescriptorIndex; uint slabByteOffset; };
struct CLodVoxelClusterRecord { float4 bounds; float4 live; uint cubes; uint flags; uint bones; uint pad; };
struct CLodClusterCullHeader { float4 bounds; uint primitiveCountAndRefinedGroup; uint bonesAndSkeletonSlot; uint kindFlagsAndBoneCount; };
struct CLodMeshletDescriptor { float4 bounds; uint bonesAndSkeletonSlot; uint kindFlagsAndBoneCount; };
struct CLodPageHeader { uint boneIndexStreamOffset; };
TestDraw DrawAt(uint draw) { StructuredBuffer<TestDraw> draws = ResourceDescriptorHeap[40]; return draws[draw]; }
ClodMeshTemplate ClodLoadMeshTemplateForDraw(uint draw) { const ClodMeshTemplate t = { DrawAt(draw).skinningSlot, DrawAt(draw).displacementBound }; return t; }
ClodDrawRecord ClodHostLoadDrawRecord(uint draw) { const ClodDrawRecord r = { draw }; return r; }
uint ClodLoadMeshMetadataIndex(ClodDrawRecord r) { return 0u; }
CLodMeshMetadata CLodLoadMeshMetadata(uint index) { return (CLodMeshMetadata)0; }
row_major matrix ClodComposeAssemblyModel(uint draw, uint placement)
{
    const TestDraw d = DrawAt(draw);
    return float4x4(d.scale, 0, 0, 0, 0, d.scale, 0, 0, 0, 0, d.scale, 0, d.place, 1);
}
float MaxAxisScale_RowVector(row_major matrix m) { return m[0].x; }
StructuredBuffer<ClodCamera> ClodHostCameras() { StructuredBuffer<ClodCamera> cameras = ResourceDescriptorHeap[16]; return cameras; }
bool CLodTemplateHasPalette(ClodMeshTemplate t) { return true; }
uint CLodAssemblyMaterialBase(uint placement) { return placement * 1000u; }
uint CLodClusterSkinningRow(uint draw, uint slot, uint placement, uint skeleton) { return slot; }
uint CLodVoxelClusterSkeletonSlot(CLodVoxelClusterRecord cluster) { return 0u; }
uint CLodClusterSkinningRowInBatch(uint first, uint draw, uint slot, uint placement, uint skeleton) { return slot; }
bool ClodHostIsValidSkinningSlot(uint slot) { return slot != 0xFFFFFFFFu; }
uint CLodPageDescriptorIndex(uint address) { return 0u; }
uint CLodPageByteOffset(uint address) { return address; }
CLodPagePlace CLodPagePlaceOf(uint address) { const CLodPagePlace p = { 0u, address }; return p; }
CLodVoxelPageHeader CLodLoadVoxelPageHeader(uint slab, uint offset) { const CLodVoxelPageHeader h = { 1u, offset }; return h; }
CLodVoxelClusterRecord CLodLoadVoxelClusterFromPage(uint slab, uint page, uint descriptors, uint index)
{
    StructuredBuffer<CLodVoxelClusterRecord> clusters = ResourceDescriptorHeap[14];
    return clusters[(page - 1u) * 64u + index];
}
CLodClusterCullHeader CLodVoxelCullHeader(CLodVoxelClusterRecord c)
{
    const CLodClusterCullHeader h = { c.bounds, c.cubes, asuint(c.live.x), c.flags | c.bones << 8u };
    return h;
}
uint CLodClusterCullFlags(CLodClusterCullHeader h) { return h.kindFlagsAndBoneCount & 0xFFu; }
uint CLodClusterCullBoneCount(CLodClusterCullHeader h) { return h.kindFlagsAndBoneCount >> 8u; }
// The cubes of a deforming cluster are aside of where they were built.
ClodBoundingSphere CLodComputeSkinnedMeshletBounds(CLodMeshletDescriptor d, CLodPageHeader h, uint slab, uint page, uint row, uint placement)
{
    const ClodBoundingSphere s = { float4(d.bounds.x + asfloat(d.bonesAndSkeletonSlot), d.bounds.y, d.bounds.z, d.bounds.w * 1.001f) };
    return s;
}
bool CLodWorkGraphFrustumCullingEnabled() { return true; }
bool SphereOutsideFrustumViewSpace(float3 center, float radius, ClodCamera camera) { return center.z > radius; }
void CLodNoteVirtualShadowWorkDropped(uint count) { RWStructuredBuffer<uint> noted = ResourceDescriptorHeap[13]; InterlockedAdd(noted[60], count); }
void CLodCountListedCluster(uint kind, bool listed, float4 bounds, float3 place) {}
static const uint CLOD_LISTED_VOXEL_CLUSTERS = 0u;
uint CLodVisibleClusterMarkVoxelPayload(uint p) { return p; }
uint CLodBuildVisibleClusterVsmPayloadFromClipmapIndex(uint c) { return c; }
uint CLodVisibleClusterMarkDynamicShadowPayload(uint p) { return p; }
void CLodStoreVisibleClusterWithVsmPayloadGloballyCoherent(globallycoherent RWByteAddressBuffer visible, uint at, uint view, uint draw, uint cluster,
    uint page, uint payload)
{
    visible.Store4(at * 16u, uint4(view, draw, cluster, page));
}
// The farthest depth of each texel of a level, as words. Index 100: the last frame's. 101: this frame's.
struct TestPyramid
{
    uint index;
    float Load(int3 p)
    {
        StructuredBuffer<float> texels = ResourceDescriptorHeap[18];
        uint first = 0u;
        for (int level = 0; level < p.z; ++level) first += (256u >> level) * (256u >> level);
        return texels[(index - 100u) * 87381u + first + uint(p.y) * (256u >> p.z) + uint(p.x)];
    }
};
)";

const char* const kStandIns = R"(
// As the walk draws the rigid clusters of a leaf: some of a page at once.
[numthreads(64, 1, 1)]
void WalkCS(const uint3 thread : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeClusterRunRecord> runs = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> count = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
    if (thread.x >= count[0]) return;
    const CLodClusterRunRecord rec = UnpackPureComputeClusterRunRecord(runs[thread.x]);
    const row_major matrix model = ClodComposeAssemblyModel(rec.drawRecordIndex, rec.assemblyTransformIndex);
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    CLodAppendVoxelRasterClusterWork((CLodMeshMetadata)0, rec.drawRecordIndex, rec.assemblyTransformIndex, rec.viewId, rec.pageAddress,
        CLodLoadVoxelPageHeader(0u, rec.pageAddress), UnpackClusterFirstIndex(rec.clusterIndexAndCount), UnpackClusterCount(rec.clusterIndexAndCount),
        rec.directory, model, MaxAxisScale_RowVector(model), cameras[rec.viewId], false);
}

// In place of PureComputeDenseClusterWorkCS: which triangle clusters came, and how many records that are none.
[numthreads(64, 1, 1)]
void TrianglesCS(const uint3 thread : SV_DispatchThreadID)
{
    StructuredBuffer<PureComputeClusterRunRecord> runs = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> count = ResourceDescriptorHeap[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> came = ResourceDescriptorHeap[43];
    if (thread.x >= count[0]) return;
    const CLodClusterRunRecord rec = UnpackPureComputeClusterRunRecord(runs[thread.x]);
    const uint name = rec.pageAddress - 0x01000000u;
    const bool triangles = name < 2000u && rec.directory == name * 3u && rec.clusterIndexAndCount == (1u << 16u | name) && rec.viewId == 1u &&
        rec.drawRecordIndex == name + 7u && rec.assemblyTransformIndex == name * 5u;
    InterlockedAdd(came[triangles ? name : 2000u], 1u);
}
)";

// The kernels that a fault's text is in: those are built again.
enum Kernel : uint32_t { kTake, kWalk, kSeed, kReplayArgs, kArgsOfList, kTake3, kKernels };
constexpr const char* kEntries[kKernels] = { "PureComputeSkinnedVoxelClustersCS", "WalkCS", "SeedPureComputeReplayClustersCS", "BuildPureComputeReplayDispatchArgsCS",
	"BuildPureComputeDispatchArgsCS", "TrianglesCS" };

struct Fault {
	const char* name;
	const char* text; // there exactly once
	const char* fault;
	uint32_t kernels;
};
constexpr uint32_t kTests = 1u << kTake | 1u << kWalk;
constexpr Fault kFaults[] = {
	{ "what phase 1 finds hidden is not replayed", "ReplayTryAppendVoxelCluster(\n                    drawRecordIndex, viewId, materialSlot, pageLocalClusterIndex, voxelPageAddress, assemblyTransformIndex)", "true", kTests },
	{ "phase 1 sees the last frame's depth with this frame's view", "row_major matrix depthView = camera.prevView;", "row_major matrix depthView = camera.view;", kTests },
	{ "phase 1 sees the last frame's depth with this frame's projection", "depthProjection = camera.prevUnjitteredProjection;", "depthProjection = camera.projection;", kTests },
	{ "phase 2 sees with the last frame's matrices", "    if (CLodWorkGraphIsPhase2())\n    {\n        depthView", "    if (false)\n    {\n        depthView", kTests },
	{ "the reach of the displacement is left out", " + voxelInstanceData.displacementBound * lodUniformScale))", "))", kTests },
	{ "the reach is not scaled", "voxelInstanceData.displacementBound * lodUniformScale))", "voxelInstanceData.displacementBound))", kTests },
	{ "the bounds are where the cubes were built", "evaluatedClusterBounds = liveBounds;", "", kTests },
	{ "clusters without live bounds are tested", "if (hasConservativeClusterBounds &&\n            CLodVoxelClusterOccluded", "if (CLodVoxelClusterOccluded", kTests },
	{ "a full replay list loses clusters", "        InterlockedAdd(replayState[0].meshletDropped, 1u);\n        return false;", "        InterlockedAdd(replayState[0].meshletDropped, 1u);\n        return true;", kTests },
	{ "more is replayed than phase 2 takes", "#define CLOD_CLUSTER_REPLAY_CAPACITY min(CLOD_MESHLET_REPLAY_CAPACITY, CLodListCapacity(CLOD_LIST_RUNS))", "#define CLOD_CLUSTER_REPLAY_CAPACITY CLOD_MESHLET_REPLAY_CAPACITY", kTests },
	{ "the record does not say that it is of voxels", "PackClusterIndexAndCount(pageLocalClusterIndex, 1u) | CLOD_REPLAYED_VOXEL_CLUSTER", "PackClusterIndexAndCount(pageLocalClusterIndex, 1u)", kTests },
	{ "the triangle kernel gets the voxel records", "(record.clusterIndexAndCount & CLOD_REPLAYED_VOXEL_CLUSTER) != 0u ? 1u : 0u", "0u", 1u << kSeed },
	{ "the voxel records are placed one too far", "CLodListCapacity(CLOD_LIST_RUNS) - 1u - (voxelBase + voxelsBefore)", "CLodListCapacity(CLOD_LIST_RUNS) - (voxelBase + voxelsBefore)", 1u << kSeed },
	{ "waves of the seeding share places", "voxelBase = WaveReadLaneFirst(voxelBase);", "voxelBase = 0u;", 1u << kSeed },
	{ "phase 2 takes the voxels from the front", "CLOD_PC_VOXEL_CLUSTERS_FROM_END != 0u ? CLodListCapacity(CLOD_LIST_RUNS) - 1u - index : index", "index", 1u << kTake },
	{ "not all texels are read", "min(count.x * count.y, maxTexels * maxTexels)", "min(count.x * count.y, 8u)", kTests },
	{ "the host does not hear how long the list should be", "CLodNoteListWanted(CLOD_LIST_RUNS, min(rawCount, CLOD_MESHLET_REPLAY_CAPACITY), true);", "", 1u << kReplayArgs },
	{ "clusters that were drawn are reported as lost", "CLodNoteListWanted(CLOD_LIST_RUNS, min(rawCount, CLOD_MESHLET_REPLAY_CAPACITY), true);", "CLodNoteListWanted(CLOD_LIST_RUNS, min(rawCount, CLOD_MESHLET_REPLAY_CAPACITY), false);", 1u << kReplayArgs },
};

void Replace(std::string& text, const std::string& from, const std::string& to) {
	const size_t at = text.find(from);
	Require(at != std::string::npos && text.find(from, at + 1u) == std::string::npos, "not there once: " + from);
	text.replace(at, from.size(), to);
}

std::string Header(const char* path) {
	std::string text = ReadText(path);
	for (const std::string drop : { "#pragma once", "#include \"clodRayTracingSetupRootConstants.h\"" }) {
		if (const size_t at = text.find(drop); at != std::string::npos) text.erase(at, text.find('\n', at) - at);
	}
	return text;
}

std::string Kernels(uint32_t span, const Fault* fault) {
	const std::string folder = std::string(CLOD_SHADERS) + "/";
	const std::string work = ReadText((folder + "include/clodVoxelRasterWork.hlsli").c_str()), culling = ReadText((folder + "computeCulling.hlsl").c_str());
	const std::string records = ReadText((folder + "include/clodCullingRecords.hlsli").c_str()), config = ReadText((folder + "include/clodCullingConfig.hlsli").c_str());
	const std::string structs = ReadText(CLOD_STRUCTS);
	std::string text = "#define CLOD_VOXEL_CLUSTER_OCCLUSION " + std::to_string(span) + "\n" + Header(CLOD_PC_ROOT_CONSTANTS) + Header(CLOD_WG_ROOT_CONSTANTS) + kScene;
	text += "static const uint CLOD_MESHLET_REPLAY_CAPACITY = 1572864u;\n";
	for (const char* name : { "struct CLodReplayBufferState", "struct CLodViewDepthSRVIndex", "struct CLodVoxelRasterQueueDescriptors", "struct CLodVoxelRasterWork\n" }) {
		text += vsm_review::Block(structs, name) + "\n";
	}
	for (const char* name : { "bool CLodWorkGraphOcclusionEnabled(", "bool CLodWorkGraphIsPhase2(" }) text += vsm_review::Block(config, name) + "\n";
	text += vsm_review::Line(culling, "uint CLodListCapacity(uint list);") + vsm_review::Line(culling, "#define CLOD_CLUSTER_REPLAY_CAPACITY");
	text += vsm_review::Line(culling, "#define CLOD_PC_REPLAYS_VOXEL_CLUSTERS");
	text += vsm_review::Block(records, "struct CLodClusterRunRecord") + "\n" + vsm_review::Line(records, "#define CLOD_REPLAYED_VOXEL_CLUSTER");
	for (const char* name : { "uint PackClusterIndexAndCount(", "uint UnpackClusterFirstIndex(", "uint UnpackClusterCount(", "bool ReplayTryAppendVoxelCluster(" }) {
		text += vsm_review::Block(records, name) + "\n";
	}
	for (const char* name : { "struct PureComputeTraverseNodeRecord", "struct PureComputeClusterRunRecord", "PureComputeClusterRunRecord PackPureComputeClusterRunRecord(",
			 "CLodClusterRunRecord UnpackPureComputeClusterRunRecord(" }) {
		text += vsm_review::Block(culling, name) + "\n";
	}
	const std::string dispatch = ReadText(ORG_DISPATCH);
	text += Between(dispatch, "#define ORG_DISPATCH_MAX_GROUPS", "#endif");
	text += "uint CLodListCapacity(uint list)\n" + culling.substr(culling.find('{', culling.find("uint CLodListCapacity(uint list)\n{")),
		culling.find('}', culling.find("uint CLodListCapacity(uint list)\n{")) + 2u - culling.find('{', culling.find("uint CLodListCapacity(uint list)\n{")));
	text += vsm_review::Block(culling, "void CLodNoteListWanted(") + "\n" + vsm_review::Block(culling, "uint3 PureComputeDispatchGroups(") + "\n";
	text += vsm_review::Block(ReadText(SPHERE_EXTENTS), "float4 sphere_screen_extents(") + "\n" + vsm_review::Block(ReadText(OCCLUSION_CULLING), "bool CLodSphereOccludedBySpan(") + "\n";
	text += Between(work, "#if CLOD_VOXEL_CLUSTER_OCCLUSION && !CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW\n// Whether", "void CLodAppendVoxelRasterClusterWork(");
	text += vsm_review::Block(work, "void CLodAppendVoxelRasterClusterWork(") + "\n";
	for (const Kernel kernel : { kTake, kSeed, kReplayArgs, kArgsOfList }) text += EntryPoint(culling, kEntries[kernel]) + "\n";
	text += kStandIns;
	Replace(text, "Texture2D<float> depth = ResourceDescriptorHeap[depthMapDescriptorIndex];", "TestPyramid depth = { depthMapDescriptorIndex };");
	Replace(text, "ResourceDescriptorIndex(CLod::StreamingLoadCounter)", "13");
	for (const char* there : { "#define CLOD_WG_FLAG_OCCLUSION_ENABLED (1u << 1)", "#define CLOD_WG_FLAG_PHASE2 (1u << 3)",
			 "#define CLOD_WG_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX UintRootConstant2\n", "#define CLOD_WG_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX UintRootConstant3\n",
			 "#define CLOD_WG_HW_WRITE_BASE_COUNTER_DESCRIPTOR_INDEX UintRootConstant4\n", "#define CLOD_WG_OCCLUSION_REPLAY_BUFFER_DESCRIPTOR_INDEX UintRootConstant5\n",
			 "#define CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX UintRootConstant6\n", "#define CLOD_WG_VIEW_DEPTH_SRV_INDICES_DESCRIPTOR_INDEX UintRootConstant8\n",
			 "#define CLOD_WG_FLAGS UintRootConstant9\n", "#define CLOD_WG_VISIBLE_CLUSTERS_CAPACITY UintRootConstant11\n",
			 "#define CLOD_WG_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX UintRootConstant29\n" }) {
		Require(text.find(there) != std::string::npos, std::string("a root constant or flag moved: ") + there);
	}
	if (fault != nullptr) Replace(text, fault->text, fault->fault);
	return text;
}

struct Picture { // depth a pixel
	std::vector<float> depth = std::vector<float>(kSize * kSize, 1000.0f);

	void Wall(int x0, int y0, int x1, int y1, float z) {
		for (int y = std::max(y0, 0); y < std::min(y1, int(kSize)); ++y) {
			for (int x = std::max(x0, 0); x < std::min(x1, int(kSize)); ++x) depth[y * kSize + x] = std::min(depth[y * kSize + x], z);
		}
	}
	void AppendPyramid(std::vector<uint32_t>& words) const {
		std::vector<float> level = depth;
		for (uint32_t size = kSize;; size /= 2u) {
			for (const float d : level) words.push_back(std::bit_cast<uint32_t>(d));
			if (size == 1u) return;
			std::vector<float> next(size / 2u * (size / 2u), 0.0f);
			for (uint32_t i = 0u; i < size * size; ++i) next[i / size / 2u * (size / 2u) + i % size / 2u] = std::max(next[i / size / 2u * (size / 2u) + i % size / 2u], level[i]);
			level = std::move(next);
		}
	}
};

struct Cluster {
	float x = 0, y = 0, z = 0, radius = 1; // where it was built, of its draw
	float aside = 0; // where its bones put it
	bool deforms = false, unbounded = false; // unbounded: more bones than the limit
	uint32_t draw = 0;
};

struct Draw {
	float x = 0, y = 0, z = 0, scale = 1, displacement = 0;
};

struct Scene {
	Picture last, now; // now: what phase 1 drew
	std::vector<Cluster> clusters;
	std::vector<Draw> draws;
	uint32_t triangles = 0;
	bool walked = false; // by the walk, which has no live bounds, not by the kernel of deforming clusters
};

// The last frame: the camera was elsewhere and its field was wider.
constexpr float kLastX = 1.5f, kLastY = -0.5f, kLastZ = -1.0f, kLastScale = 0.75f;
struct Seen {
	double x = 0, y = 0, z = 0, radius = 0, scale = 1; // view space, and the projection's scale
};
Seen See(const Scene& scene, const Cluster& c, bool lastFrame) {
	const Draw& d = scene.draws[c.draw];
	Seen s{ (double(c.x) + (c.deforms ? c.aside : 0.0f)) * d.scale + d.x, double(c.y) * d.scale + d.y, double(c.z) * d.scale + d.z, (double(c.radius) + d.displacement) * d.scale, 1.0 };
	if (lastFrame) s.x += kLastX, s.y += kLastY, s.z += kLastZ, s.scale = kLastScale;
	return s;
}

// A point of the sphere is in front of the picture.
bool InFront(const Picture& picture, const Seen& s) {
	constexpr int kPoints = 400;
	for (int i = 0; i < kPoints; ++i) {
		const double z = 1.0 - 2.0 * (i + 0.5) / kPoints, r = std::sqrt(1.0 - z * z), turn = 2.399963229728653 * i;
		const double px = s.x + s.radius * 0.999 * r * std::cos(turn), py = s.y + s.radius * 0.999 * r * std::sin(turn), depth = -(s.z + s.radius * 0.999 * z);
		if (depth <= 0.01) continue;
		const double u = (px / depth * s.scale + 1.0) * 0.5 * kSize, v = (1.0 - py / depth * s.scale) * 0.5 * kSize;
		if (u < 0.0 || v < 0.0 || u >= kSize || v >= kSize) continue;
		if (picture.depth[size_t(v) * kSize + size_t(u)] > depth * 1.0001) return true;
	}
	return false;
}

// Its rectangle is small enough for the test to read every pixel, and all of them are in front of the sphere.
bool Behind(const Picture& picture, const Seen& s, double span) {
	const double depth = -s.z, nearest = depth - s.radius;
	if (nearest <= 0.0) return false;
	const auto ends = [&](double c, double& low, double& high) {
		const double tangent = std::sqrt(c * c + (depth - s.radius) * (depth + s.radius));
		low = (c * tangent - depth * s.radius) / (depth * tangent + c * s.radius) * s.scale, high = (c * tangent + depth * s.radius) / (depth * tangent - c * s.radius) * s.scale;
	};
	double left, right, bottom, top;
	ends(s.x, left, right), ends(s.y, bottom, top);
	const auto pixel = [](double ndc) { return std::clamp((ndc + 1.0) * 0.5, 0.0, 1.0) * kSize; };
	const double u0 = pixel(left), u1 = pixel(right), v0 = pixel(-top), v1 = pixel(-bottom);
	if (std::max(u1 - u0, v1 - v0) > span - 0.01) return false;
	const auto texel = [](double p) { return std::clamp(int(std::floor(p)), 0, int(kSize) - 1); };
	for (int y = texel(v0 - 0.01); y <= texel(v1 + 0.01); ++y) {
		for (int x = texel(u0 - 0.01); x <= texel(u1 + 0.01); ++x) {
			if (picture.depth[size_t(y) * kSize + x] >= nearest * 0.9999) return false;
		}
	}
	return true;
}

using Programs = std::array<ComPtr<ID3D12PipelineState>, kKernels>;
struct Totals {
	uint32_t hiddenFirst = 0, drawnFirst = 0, drawnSecond = 0, never = 0;
};

uint32_t Word(float f) { return std::bit_cast<uint32_t>(f); }

std::string RunFrame(Gpu& gpu, const Programs& programs, const Scene& scene, uint32_t span, Totals& totals) {
	const uint32_t count = static_cast<uint32_t>(scene.clusters.size());
	Require(count <= kMaxClusters && scene.draws.size() == kDrawCount && scene.triangles <= 2000u, "the scene is too large");
	std::vector<uint32_t> words;
	for (const Cluster& c : scene.clusters) {
		// `live` holds where the bones put it: CLodVoxelCullHeader hands it to the bounds' stand-in.
		words.insert(words.end(), { Word(c.x), Word(c.y), Word(c.z), Word(c.radius), Word(c.aside), 0u, 0u, 0u, 100u, (c.deforms ? 1u : 0u) | (c.unbounded ? 2u : 0u),
			c.deforms && !c.unbounded ? 3u : 0u, 0u });
	}
	if (count != 0u) gpu.Write(kClusters, words);
	words.clear();
	for (const Draw& d : scene.draws) words.insert(words.end(), { Word(d.x), Word(d.y), Word(d.z), Word(d.scale), Word(d.displacement), 5u });
	gpu.Write(kDraws, words);
	words.clear();
	scene.last.AppendPyramid(words), scene.now.AppendPyramid(words);
	gpu.Write(kPyramids, words);
	// The first view is another one's: everything read through it goes wrong.
	words.assign(kViews * kCameraWords, 0u);
	const auto matrix = [&](uint32_t at, const std::array<float, 16>& m) { for (uint32_t i = 0u; i < 16u; ++i) words[kView * kCameraWords + at + i] = Word(m[i]); };
	matrix(0u, { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 });
	matrix(16u, { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0.1f, 0 });
	matrix(32u, { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, kLastX, kLastY, kLastZ, 1 });
	matrix(48u, { kLastScale, 0, 0, 0, 0, kLastScale, 0, 0, 0, 0, 0, -1, 0, 0, 0.1f, 0 });
	const std::array<uint32_t, 6> rest{ 0u, kSize, kSize, kMips, Word(1.0f), Word(1.0f) };
	std::copy(rest.begin(), rest.end(), words.begin() + kView * kCameraWords + 64u);
	gpu.Write(kCameras, words);

	words.clear();
	for (uint32_t i = 0u; i < scene.triangles; ++i) words.insert(words.end(), { i + 7u, kView, i * 3u, 1u << 16u | i, 0x01000000u + i, i * 5u });
	words.insert(words.begin(), kReplayOffset / 4u, 0u);
	gpu.Write(kReplay, words);
	gpu.Write(kState, { 0u, scene.triangles, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u });
	gpu.Write(kQueues, { Gpu::Uav(kRigid), Gpu::Uav(kRigidCount), Gpu::Uav(kSkinned), Gpu::Uav(kSkinnedCount) });
	gpu.Write(kDemand, std::vector<uint32_t>(64u, 0u));
	gpu.Write(kTriangles, std::vector<uint32_t>(2001u, 0u));
	for (const uint32_t counter : { kVisibleCount1, kVisibleCount2, kVoxelCount }) gpu.Write(counter, { 0u });

	std::array<uint32_t, kRootConstants> shared{};
	shared[kCVisible] = Gpu::Uav(kVisible), shared[kCBaseCount] = Gpu::Srv(kVisibleCount1), shared[kCReplay] = Gpu::Uav(kReplay), shared[kCState] = Gpu::Uav(kState);
	shared[kCDepths] = Gpu::Srv(kDepths), shared[kCCapacity] = 4u * kMaxClusters, shared[kCTransforms] = Gpu::Uav(kVisibleTransforms);
	for (uint32_t list = 0u; list < CLOD_LIST_KINDS; ++list) shared[CLOD_PC_LIST_CAPACITIES] |= 1u << list * CLOD_LIST_CAPACITY_BITS;
	const auto groups = [&] { const auto a = gpu.Read(kArgs); return Groups{ a[0], a[1], a[2] }; };
	const auto argsOf = [&](uint32_t counter) { // ComputeCullingRecorder::BuildDispatchArgs, for a voxel cluster a thread
		auto c = shared;
		c[CLOD_PC_DISPATCH_COUNTER_DESCRIPTOR_INDEX] = Gpu::Srv(counter), c[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX] = Gpu::Uav(kArgs);
		c[CLOD_PC_DISPATCH_THREADS_PER_GROUP] = 64u, c[CLOD_PC_DISPATCH_COUNT_LIMIT] = kListCapacity, c[CLOD_PC_DISPATCH_LIST] = CLOD_LIST_KINDS;
		gpu.Run(programs[kArgsOfList].Get(), c, { 1u, 1u, 1u });
		return groups();
	};
	const auto takes = [&](Kernel kernel, uint32_t counter, bool fromEnd, const Groups& how) {
		auto c = shared;
		c[CLOD_PC_FRONTIER_INPUT_DESCRIPTOR_INDEX] = Gpu::Srv(kRuns), c[CLOD_PC_FRONTIER_INPUT_COUNT_DESCRIPTOR_INDEX] = Gpu::Srv(counter);
		c[CLOD_PC_VOXEL_CLUSTERS_FROM_END] = fromEnd ? 1u : 0u;
		if (how.x != 0u) gpu.Run(programs[kernel].Get(), c, how);
	};
	// Whom a phase drew. phase: its bit in `drawn`.
	std::vector<uint8_t> drawn(count, 0u);
	const auto collect = [&](uint32_t first, uint32_t number, uint32_t phase) -> std::string {
		if (number == 0u) return "";
		const auto visible = gpu.Read(kVisible), transforms = gpu.Read(kVisibleTransforms), rigid = gpu.Read(kRigid), skinned = gpu.Read(kSkinned);
		std::vector<uint8_t> queued(number, 0u);
		const uint32_t rigidCount = gpu.Read(kRigidCount)[0], skinnedCount = gpu.Read(kSkinnedCount)[0];
		if (rigidCount + skinnedCount != number) return "the queues have " + std::to_string(rigidCount + skinnedCount) + " clusters of " + std::to_string(number);
		for (uint32_t i = 0u; i < number; ++i) {
			const bool ofRigid = i < rigidCount;
			const uint32_t at = ofRigid ? rigid[i] : skinned[i - rigidCount];
			if (at < first || at >= first + number || queued[at - first]++ != 0u) return "a queue has an entry twice, or one of no cluster";
			const uint32_t view = visible[at * 4u], draw = visible[at * 4u + 1u], page = visible[at * 4u + 3u], name = (page - 1u) * 64u + visible[at * 4u + 2u];
			if (name >= count) return "a cluster is drawn that is none";
			const Cluster& c = scene.clusters[name];
			if (view != kView || draw != c.draw || ofRigid == c.deforms) return "a cluster is drawn for another view or draw, or from the wrong queue";
			const uint32_t placement = name / 64u % 9u;
			if (transforms[at * 2u] != placement || transforms[at * 2u + 1u] != placement * 1000u + name / 64u % 50u) return "a cluster is drawn with another placement or material";
			if (drawn[name] != 0u) return "a cluster is drawn twice";
			drawn[name] = static_cast<uint8_t>(phase);
		}
		return "";
	};
	const auto startPhase = [&](uint32_t phase, uint32_t visibleCounter) {
		shared[kCFlags] = kOcclusion | (phase == 2u ? kPhase2 : 0u), shared[kCVisibleCount] = Gpu::Uav(visibleCounter);
		gpu.Write(kDepths, { 0u, 0u, 0u, 0u, 0u, 99u + phase, 0u, 0u });
		for (const uint32_t counter : { kRigidCount, kSkinnedCount, kRunCount, kVoxelCount }) gpu.Write(counter, { 0u });
	};

	startPhase(1u, kVisibleCount1);
	for (uint32_t done = 0u; done < count;) { // as many lists as it takes
		words.clear();
		const uint32_t run = scene.walked ? 64u : 1u;
		uint32_t listed = 0u;
		for (; done < count && listed < kListCapacity; done += run, ++listed) {
			const uint32_t page = done / 64u, here = std::min(run, count - done);
			words.insert(words.end(), { scene.clusters[done].draw | kView << 22u, page % 50u, here << 16u | done % 64u, page + 1u, page % 9u });
		}
		gpu.Write(kRuns, words);
		gpu.Write(kRunCount, { listed });
		takes(scene.walked ? kWalk : kTake, kRunCount, false, argsOf(kRunCount));
	}
	const uint32_t first = gpu.Read(kVisibleCount1)[0];
	if (const std::string wrong = collect(0u, first, 1u); !wrong.empty()) return "phase 1: " + wrong;
	const uint32_t wanted = gpu.Read(kState)[1];
	if (wanted != scene.triangles + count - first && span != 0u && wanted <= kListCapacity) return "phase 1 neither draws nor puts off some clusters";

	// What an earlier list left: nobody's.
	startPhase(2u, kVisibleCount2);
	gpu.Write(kRuns, std::vector<uint32_t>(kListCapacity * 5u, kStaleWord));
	auto args = shared;
	args[CLOD_PC_DISPATCH_ARGS_DESCRIPTOR_INDEX] = Gpu::Uav(kArgs), args[CLOD_PC_DISPATCH_THREADS_PER_GROUP] = 32u, args[CLOD_PC_REPLAY_SOURCE_INDEX] = 1u;
	gpu.Run(programs[kReplayArgs].Get(), args, { 1u, 1u, 1u });
	auto seed = shared;
	seed[CLOD_PC_CLUSTER_OUTPUT_DESCRIPTOR_INDEX] = Gpu::Uav(kRuns), seed[CLOD_PC_CLUSTER_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Gpu::Uav(kRunCount);
	seed[CLOD_PC_LEAF_OUTPUT_COUNT_DESCRIPTOR_INDEX] = Gpu::Uav(kVoxelCount);
	if (const Groups how = groups(); how.x != 0u) gpu.Run(programs[kSeed].Get(), seed, how);
	takes(kTake3, kRunCount, false, argsOf(kRunCount));
	takes(kTake, kVoxelCount, true, argsOf(kVoxelCount));
	const uint32_t second = gpu.Read(kVisibleCount2)[0];
	if (const std::string wrong = collect(first, second, 2u); !wrong.empty()) return "phase 2: " + wrong;

	const auto came = gpu.Read(kTriangles);
	if (came[2000] != 0u) return std::to_string(came[2000]) + " records that are no triangle clusters are among those";
	for (uint32_t i = 0u; i < 2000u; ++i) if (came[i] != (i < scene.triangles ? 1u : 0u)) return "a replayed triangle cluster is lost, or comes twice";
	const auto demand = gpu.Read(kDemand);
	if (demand[CLOD_LIST_DEMAND_FIRST + CLOD_LIST_RUNS] < wanted) return "the list wanted " + std::to_string(wanted) + " places, and the host hears of " + std::to_string(demand[CLOD_LIST_DEMAND_FIRST + CLOD_LIST_RUNS]);
	if (demand[CLOD_LIST_DEMAND_FIRST + CLOD_LIST_DROPPED] != 0u) return "the host hears of clusters that are missing";

	const bool full = wanted > kListCapacity;
	for (uint32_t i = 0u; i < count; ++i) {
		const Cluster& c = scene.clusters[i];
		const Seen now = See(scene, c, false), before = See(scene, c, true);
		const bool tested = span != 0u && !c.unbounded && !(scene.walked && c.deforms);
		if (!tested && drawn[i] != 1u) return "a cluster that must not be tested is not drawn in phase 1";
		if (!tested) continue;
		const std::string who = "cluster " + std::to_string(i) + (c.deforms ? ", deforming," : ", rigid,");
		if (drawn[i] == 0u && InFront(scene.now, now)) return who + " is visible and not drawn";
		if (drawn[i] != 1u && InFront(scene.last, before)) return who + " is in front of the last frame's depth and put off";
		const bool behindBefore = Behind(scene.last, before, span), behindNow = Behind(scene.now, now, span);
		if (!full && behindBefore && drawn[i] == 1u) return who + " is behind the last frame's depth and not put off";
		if (!full && behindBefore && behindNow && drawn[i] != 0u) return who + " is behind both depths and drawn";
		totals.hiddenFirst += behindBefore, totals.drawnFirst += drawn[i] == 1u, totals.drawnSecond += drawn[i] == 2u, totals.never += drawn[i] == 0u;
	}
	return "";
}

// Clusters all over the view, before and behind walls that stand elsewhere in the last frame.
Scene Random(uint32_t seed, uint32_t count, uint32_t triangles, bool walked) {
	std::mt19937 random(seed);
	const auto in = [&](float a, float b) { return a + (b - a) * static_cast<float>(random() % 65536u) / 65536.0f; };
	Scene scene;
	scene.triangles = triangles, scene.walked = walked;
	for (Picture* picture : { &scene.last, &scene.now }) {
		for (uint32_t i = 0u; i < 14u; ++i) {
			const int x = int(random() % kSize) - 40, y = int(random() % kSize) - 40;
			picture->Wall(x, y, x + 30 + int(random() % 90u), y + 30 + int(random() % 90u), in(6.0f, 25.0f));
		}
	}
	for (uint32_t i = 0u; i < kDrawCount; ++i) {
		scene.draws.push_back({ in(-3.0f, 3.0f), in(-3.0f, 3.0f), in(-2.0f, 0.0f), i % 3u == 0u ? 2.0f : 0.5f + static_cast<float>(i % 3u) * 0.5f, i % 4u == 1u ? in(0.3f, 1.2f) : 0.0f });
	}
	for (uint32_t i = 0u; i < count; ++i) {
		Cluster c;
		c.draw = i / 64u % kDrawCount;
		const Draw& d = scene.draws[c.draw];
		const float depth = in(4.0f, 40.0f);
		c.x = in(-1.0f, 1.0f) * depth / d.scale, c.y = in(-1.0f, 1.0f) * depth / d.scale, c.z = -depth / d.scale;
		c.radius = in(0.02f, 0.06f) * depth / d.scale * (i % 7u == 0u ? 5.0f : 1.0f);
		c.deforms = random() % 2u != 0u, c.unbounded = c.deforms && random() % 20u == 0u;
		c.aside = in(0.5f, 2.0f) * (random() % 2u != 0u ? 1.0f : -1.0f);
		scene.clusters.push_back(c);
	}
	return scene;
}

// All are behind a wall of the last frame, and in this one there is none, or the same.
Scene Uncovered(uint32_t count, uint32_t triangles, bool covered, bool walked) {
	Scene scene = Random(3u, count, triangles, walked);
	scene.last = {}, scene.now = {};
	scene.last.Wall(0, 0, kSize, kSize, 0.5f);
	if (covered) scene.now.Wall(0, 0, kSize, kSize, 0.5f);
	for (Cluster& c : scene.clusters) c.deforms = c.deforms && !walked, c.unbounded = c.unbounded && !walked, c.radius = std::min(c.radius, 1.0f);
	return scene;
}

std::vector<std::pair<const char*, Scene>> Scenes() {
	std::vector<std::pair<const char*, Scene>> scenes;
	scenes.emplace_back("deforming and rigid clusters in a list", Random(1u, 6000u, 700u, false));
	scenes.emplace_back("clusters of the walk", Random(2u, 6000u, 0u, true));
	scenes.emplace_back("a full replay list", Uncovered(70000u, 1000u, false, false));
	scenes.emplace_back("a full replay list from the walk", Uncovered(66000u, 10u, false, true));
	scenes.emplace_back("all hidden in both", Uncovered(1000u, 33u, true, false));
	scenes.emplace_back("triangles only", Random(4u, 0u, 1999u, false));
	scenes.emplace_back("nothing", Random(5u, 0u, 0u, false));
	return scenes;
}

int Run() {
	Gpu gpu;
	gpu.MakeWords(kReplay, kReplayOffset / 4u + (kMaxClusters + 2000u) * 6u, 0u);
	gpu.MakeWords(kState, 10u, 10u);
	gpu.MakeWords(kRuns, kListCapacity * 5u, 5u);
	for (const uint32_t counter : { kRunCount, kVoxelCount, kRigidCount, kSkinnedCount, kVisibleCount1, kVisibleCount2 }) gpu.MakeWords(counter, 1u);
	gpu.MakeWords(kArgs, 3u, 3u);
	gpu.MakeWords(kDemand, 64u);
	gpu.MakeWords(kClusters, kMaxClusters * kClusterWords, kClusterWords);
	gpu.MakeWords(kCameras, kViews * kCameraWords, kCameraWords);
	gpu.MakeWords(kPyramids, 2u * kPyramidWords);
	gpu.MakeWords(kDepths, kViews * 4u, 4u);
	gpu.MakeWords(kQueues, 4u, 4u);
	for (const uint32_t queue : { kRigid, kSkinned }) gpu.MakeWords(queue, kMaxClusters);
	gpu.MakeWords(kVisible, 2u * kMaxClusters * 4u, 0u);
	gpu.MakeWords(kVisibleTransforms, 2u * kMaxClusters * 2u, 2u);
	gpu.MakeWords(kDraws, kDrawCount * 6u, 6u);
	gpu.MakeWords(kTriangles, 2001u);

	const auto programs = [&](uint32_t span, const Fault* fault, Programs made) {
		const std::string text = Kernels(span, fault);
		for (uint32_t kernel = 0u; kernel < kKernels; ++kernel) {
			if (fault != nullptr && (fault->kernels >> kernel & 1u) == 0u) continue;
			const std::string live = std::string("#define CLOD_VOXEL_CLUSTER_LIVE_BOUNDS ") + (kernel == kWalk ? "0\n" : "1\n");
			made[kernel] = gpu.Compile("clod_voxel_cluster_occlusion", kEntries[kernel], live + text, {});
		}
		return made;
	};
	const auto scenes = Scenes();
	Programs asTheyAre;
	for (const uint32_t span : { 0u, 4u, 16u }) {
		asTheyAre = programs(span, nullptr, {});
		for (const auto& [name, scene] : scenes) {
			Totals totals;
			if (const std::string wrong = RunFrame(gpu, asTheyAre, scene, span, totals); !wrong.empty()) {
				std::printf("BUG with %u texels, %s: %s\n", span, name, wrong.c_str());
				return 1;
			}
			std::printf("ok with %u texels, %s: %zu clusters; of the tested, %u surely behind the last depth, drawn in phase 1 %u, in phase 2 %u, never %u\n", span, name,
				scene.clusters.size(), totals.hiddenFirst, totals.drawnFirst, totals.drawnSecond, totals.never);
			const bool random = scene.clusters.size() == 6000u;
			if (span != 0u && random && (totals.hiddenFirst < (span == 4u ? 5u : 200u) || totals.drawnFirst < 500u || totals.drawnSecond < 100u || totals.never < 100u)) {
				std::printf("CONTROL broken: too few clusters of a kind\n");
				return 2;
			}
		}
	}
	for (const Fault& fault : kFaults) {
		const Programs faulty = programs(16u, &fault, asTheyAre);
		std::string seen;
		for (const auto& [name, scene] : scenes) {
			Totals totals;
			if (const std::string wrong = RunFrame(gpu, faulty, scene, 16u, totals); !wrong.empty()) seen = std::string(name) + ": " + wrong;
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
