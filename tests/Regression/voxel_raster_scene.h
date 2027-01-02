#pragma once

// The voxel raster's kernels (shaders/voxelSoftwareRaster.hlsl, the production file's own text) over a small scene: one page, one camera, and a
// bone matrix that moves the cubes. For voxel_raster_guard_gpu.cpp and voxel_raster_metrics_gpu.cpp.
//
// WARP's waves have 4 lanes and the shader asks for 32, so the group's 32 threads stand for the wave here, with group barriers in place of the
// wave operations.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodVoxelRasterMetrics.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace voxel_raster_test {

using namespace limits_test;

inline constexpr uint32_t kWidth = 640, kHeight = 400, kShadowPages = 16, kShadowTexels = kShadowPages * 128u;
inline constexpr uint32_t kTileCapacity = 32768; // CLOD_VOXEL_RASTER_TILE_CAPACITY
inline constexpr uint32_t kMostTraced = 128u * 16384u; // a group: 128 cubes of CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS
// The cells on a cube's outside: a camera in the middle sees them from within.
inline constexpr std::array<uint32_t, 2> kHollow = [] {
	std::array<uint32_t, 2> mask{};
	for (uint32_t cell = 0; cell < 64; ++cell)
		if ((cell & 3u) % 3u == 0u || (cell >> 2 & 3u) % 3u == 0u || (cell >> 4) % 3u == 0u) mask[cell / 32] |= 1u << cell % 32;
	return mask;
}();
inline constexpr uint32_t kTested = 115, kQueued = 116, kCounters = 512;
enum Buffer : uint32_t { Work, WorkCount, Args, Clusters, Transforms, Views, Slab, Tiles, Counters, Guard, Visibility, Scene, Pages, Atlas };

// What the shader takes of the host's and the module's headers, over the test's buffers.
inline const char* const kStubs = R"(
struct TestDraw { uint instanceTransformIndex; };
struct TestInstance { row_major float4x4 model; };
struct TestMesh { uint skinningInstanceSlot; };
struct ClodSkinningInfo { uint first; };
struct TestPage { uint slabDescriptorIndex; uint slabByteOffset; };
struct TestCamera { float4 positionWorldSpace; row_major float4x4 viewInverse; row_major float4x4 projectionInverse; uint isOrtho; };
uint TestScene(uint at) { StructuredBuffer<uint> scene = ResourceDescriptorHeap[TEST_SCENE]; return scene[at]; }
float4 TestRow(uint at) { return asfloat(uint4(TestScene(at), TestScene(at + 1u), TestScene(at + 2u), TestScene(at + 3u))); }
uint4 CLodLoadVisibleClusterPacked(ByteAddressBuffer clusters, uint index) { return clusters.Load4(index * 16u); }
uint CLodVisibleClusterViewID(uint4 cluster) { return cluster.x; }
uint CLodVisibleClusterInstanceID(uint4 cluster) { return cluster.y; }
uint CLodVisibleClusterPage(uint4 cluster) { return cluster.z; }
bool CLodVisibleClusterIsVoxel(uint4 cluster) { return cluster.z == 0u; } // the test's one page; another number for a cluster of triangles
uint CLodVisibleClusterLocalMeshletIndex(uint4 cluster) { return cluster.w; }
bool CLodVisibleClusterUsesDynamicShadowLayer(uint4 cluster) { return false; }
TestPage TestPagePlaceOf(uint page) { TestPage place; place.slabDescriptorIndex = TEST_SLAB; place.slabByteOffset = 0u; return place; }
CLodVoxelPageHeader TestPageHeader(uint slab, uint at) { return (CLodVoxelPageHeader)0; }
CLodVoxelClusterRecord TestCluster(uint slab, uint at, uint descriptors, uint index)
{
    CLodVoxelClusterRecord cluster = (CLodVoxelClusterRecord)0;
    cluster.aabbMinAndVoxelWidth = TestRow(16u);
    cluster.firstCube = TestScene(20u);
    cluster.cubeCount = TestScene(21u);
    return cluster;
}
// A view past the table reads zeros, as its rows do.
TestCamera ClodLoadCullingCamera(uint view)
{
    TestCamera camera = (TestCamera)0;
    if (view == 0u)
    {
        camera.viewInverse = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
        camera.projectionInverse = float4x4(TestRow(24u), TestRow(28u), TestRow(32u), TestRow(36u));
        camera.isOrtho = TestScene(40u);
    }
    return camera;
}
TestDraw ClodHostLoadDrawRecord(uint index) { TestDraw draw; draw.instanceTransformIndex = index; return draw; }
TestInstance ClodHostLoadInstanceTransform(uint index) { TestInstance instance; instance.model = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1); return instance; }
ClusterLODAssemblyTransform LoadAssemblyTransformOrIdentity(uint index)
{
    ClusterLODAssemblyTransform transform;
    transform.row0 = float4(1, 0, 0, 0);
    transform.row1 = float4(0, 1, 0, 0);
    transform.row2 = float4(0, 0, 1, 0);
    return transform;
}
TestMesh ClodLoadMeshTemplateForDraw(uint draw) { return (TestMesh)0; }
uint CLodClusterSkinningRow(uint draw, uint slot, uint assembly, uint skeleton) { return 0u; }
#define CLodVoxelClusterSkeletonSlot(cluster) 0u
bool ClodHostIsValidSkinningSlot(uint slot) { return true; }
ClodSkinningInfo ClodHostLoadSkinningInfo(uint slot) { return (ClodSkinningInfo)0; }
uint ClodHostSkinBoneIndex(ClodSkinningInfo info, uint joint) { return joint; }
#define ClodHostSkinBoneCount(info) 1u
#define ClodHostSkinMatrixOffset(info) 0u
#define ClodHostSkinPrevMatrixOffset(info) 0u
CLodAssemblyPlacement CLodLoadAssemblyPlacement(uint index) { return (CLodAssemblyPlacement)0; }
uint CLodLoadAssemblyBoneRemapIndex(uint index) { return 0u; }
uint CLodJointOfName(uint name) { return 0u; }
row_major float4x4 ClodHostLoadSkinMatrix(ClodSkinningInfo info, uint joint) { return float4x4(TestRow(0u), TestRow(4u), TestRow(8u), TestRow(12u)); }
)";

// A wave of 32 lanes out of a group of 32 threads. Every thread must come to each call, as every lane must in the shader.
inline const char* const kWave = R"(
static uint g_testLane;
groupshared uint4 g_testValue;
uint TestBallot(bool taken)
{
    GroupMemoryBarrierWithGroupSync();
    if (g_testLane == 0u) g_testValue = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (taken) InterlockedOr(g_testValue.x, 1u << g_testLane);
    GroupMemoryBarrierWithGroupSync();
    const uint all = g_testValue.x;
    GroupMemoryBarrierWithGroupSync();
    return all;
}
// Each lane can ask for another one.
groupshared uint4 g_testLanes[32];
uint4 TestReadBits(uint4 value, uint lane)
{
    GroupMemoryBarrierWithGroupSync();
    g_testLanes[g_testLane] = value;
    GroupMemoryBarrierWithGroupSync();
    const uint4 read = g_testLanes[lane & 31u];
    GroupMemoryBarrierWithGroupSync();
    return read;
}
uint TestPrefixSum(uint value)
{
    GroupMemoryBarrierWithGroupSync();
    g_testLanes[g_testLane].x = value;
    GroupMemoryBarrierWithGroupSync();
    uint sum = 0u;
    for (uint i = 0u; i < g_testLane; ++i) sum += g_testLanes[i].x;
    GroupMemoryBarrierWithGroupSync();
    return sum;
}
uint TestOr(uint value)
{
    GroupMemoryBarrierWithGroupSync();
    if (g_testLane == 0u) g_testValue = 0u;
    GroupMemoryBarrierWithGroupSync();
    InterlockedOr(g_testValue.x, value);
    GroupMemoryBarrierWithGroupSync();
    const uint all = g_testValue.x;
    GroupMemoryBarrierWithGroupSync();
    return all;
}
uint TestReadLane(uint value, uint lane) { return TestReadBits(value, lane).x; }
int TestReadLane(int value, uint lane) { return asint(TestReadBits(asuint(value), lane).x); }
bool TestReadLane(bool value, uint lane) { return TestReadBits(value ? 1u : 0u, lane).x != 0u; }
uint2 TestReadLane(uint2 value, uint lane) { return TestReadBits(uint4(value, 0u, 0u), lane).xy; }
int2 TestReadLane(int2 value, uint lane) { return asint(TestReadBits(uint4(asuint(value), 0u, 0u), lane).xy); }
uint TestSum(uint value)
{
    GroupMemoryBarrierWithGroupSync();
    if (g_testLane == 0u) g_testValue = 0u;
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(g_testValue.x, value);
    InterlockedMax(g_testValue.y, value);
    GroupMemoryBarrierWithGroupSync();
    const uint sum = g_testValue.x;
    GroupMemoryBarrierWithGroupSync();
    return sum;
}
uint TestMax(uint value)
{
    TestSum(value);
    return g_testValue.y;
}
float2 TestReadLane(float2 value, uint lane) { return asfloat(TestReadBits(uint4(asuint(value), 0u, 0u), lane).xy); }
float3 TestReadLane(float3 value, uint lane) { return asfloat(TestReadBits(uint4(asuint(value), 0u), lane).xyz); }
)";

inline const char* const kShadowStubs = R"(
#define TEST_NO_SLICES 0u
bool TestSlice(uint view, out VsmClipmapInfo slice)
{
    slice = (VsmClipmapInfo)0;
    slice.flags = kVsmClipmapValidFlag;
    slice.depthRange = 1000.0f;
    return view == 0u;
}
)";

inline void Replace(std::string& text, const std::string& from, const std::string& to, bool required = true) {
	size_t at = text.find(from);
	Require(at != std::string::npos || !required, "the shader has no \"" + from + "\"");
	for (; at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
}

using Matrix = std::array<float, 16>;
inline Matrix Move(float x, float y, float z, float scale = 1.0f) { return { scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, x, y, z, 1 }; }
inline Matrix All(float value) {
	Matrix m;
	m.fill(value);
	return m;
}

struct Result {
	std::vector<uint32_t> image;
	uint64_t traced = 0, tracedInTiles = 0, tested = 0; // tested: pixels compared with the depth, of all dispatches
	uint32_t tileGroups = 0, rejected = 0, cut = 0, split = 0, recorded = 0;
	float recordedBone = 0; // the first recorded cube's matrix, its first element
	double milliseconds = 0;
	uint32_t wordsPerPixel = 1;
	std::vector<uint32_t> metrics; // the CLOD_VM_WORDS words, of a raster with metrics
	uint32_t Drawn() const { return static_cast<uint32_t>(std::ranges::count_if(image, [](uint32_t word) { return word != ~0u; })) / wordsPerPixel; }
};

struct Scenario {
	Matrix bone = Move(0, 0, 0);
	float width = 1.0f; // of a cell: a cube is four wide, around the origin of its bone
	uint32_t cubes = 1, clusters = 1, view = 0;
	std::vector<uint32_t> slab; // instead of whole cubes
	bool parallel = false; // the camera: 64 units across the view and 40 up, so 10 pixels a unit
	uint32_t drawnBefore = 0; // the picture has pixels of this many first clusters, at depth 1, when the raster begins: a column of pixels each
	bool trianglesBefore = false; // the whole picture is at depth 1 and a cluster of triangles has it
	bool draw = true; // false: the first dispatch only, and the arguments of the second
};

// A cube at a place in cubes, with its cells and their bounds.
inline void Add(std::vector<uint32_t>& slab, std::array<uint32_t, 3> place, uint64_t cells) {
	std::array<uint32_t, 3> low{ 3, 3, 3 }, high{};
	for (uint32_t i = 0; i < 64; ++i)
		if (cells >> i & 1u)
			for (uint32_t a = 0; a < 3; ++a) {
				const uint32_t at = i >> 2u * a & 3u;
				low[a] = std::min(low[a], at);
				high[a] = std::max(high[a], at);
			}
	const uint32_t bounds = low[0] | low[1] << 2 | low[2] << 4 | high[0] << 6 | high[1] << 8 | high[2] << 10;
	slab.insert(slab.end(), { place[0] | place[1] << 10 | place[2] << 20, 0u, static_cast<uint32_t>(cells), static_cast<uint32_t>(cells >> 32), 0u, 0u, 0u, bounds });
}

class Raster {
public:
	// The shader's text over the test's buffers. waves: with its wave operations as they are, to look at what DXC makes of them; it runs on no WARP.
	static std::string Kernels(const std::string& source, bool shadow, bool whole, bool metrics, bool waves = false) {
		std::string text = source;
		// The metrics' own files, where the raster includes them. A test may have put its own text in their place.
		for (const char* file : { "clodVoxelRasterMetrics.hlsli", "clodVoxelRasterExamine.hlsli" })
			if (metrics) Replace(text, std::string("#include \"CLodShaders/include/") + file + "\"", ReadText((std::string(CLOD_SHADER_INCLUDE_DIR) + file).c_str()), false);
		for (size_t at = 0; (at = text.find("#include", at)) != std::string::npos;) text.erase(at, text.find('\n', at) - at);
		Replace(text, "\r", "", false);
		// The images are buffers: WARP may have no 64-bit atomics on textures.
		Replace(text, "RWTexture2D<uint64_t>", "RWStructuredBuffer<uint64_t>");
		Replace(text, "visibilityBuffer[pixel]", "visibilityBuffer[pixel.x + pixel.y * TEST_WIDTH]");
		Replace(text, "visibilityBuffer.GetDimensions(targetDims.x, targetDims.y);", "targetDims = uint2(TEST_WIDTH, TEST_HEIGHT);");
		Replace(text, "RWTexture2DArray<uint>", "RWStructuredBuffer<uint>");
		Replace(text, "RWTexture2D<uint>", "RWStructuredBuffer<uint>");
		Replace(text, "pageTable[pageCoords]", "pageTable[pageCoords.x + pageCoords.y * 128u]");
		Replace(text, "pageTable[uint3(page, clipmapInfo.pageTableLayer)]", "pageTable[page.x + page.y * 128u]");
		Replace(text, "virtualTexelCoords, physicalPages)", "virtualTexelCoords, TEST_SHADOW_PAGES)");
		Replace(text, "physicalPages[atlasPixel]", "physicalPages[atlasPixel.x + atlasPixel.y * TEST_SHADOW_PAGES * 128u]");
		Replace(text, "VsmTryGetClipmapInfoForView(viewId, viewSlices, clipmapInfos, clipmapInfo)", "TestSlice(viewId, clipmapInfo)");
		Replace(text, "= VsmSlicesBuffer();", "= ResourceDescriptorHeap[TEST_SCENE];");
		Replace(text, "= VsmViewSlicesBuffer();", "= ResourceDescriptorHeap[TEST_SCENE];");
		Replace(text, "ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::StreamingLoadCounter)]", "ResourceDescriptorHeap[TEST_GUARD]", false);
		if (waves) Replace(text, "const uint lane = WaveGetLaneIndex();", "const uint lane = WaveGetLaneIndex();\n    g_testLane = lane;");
		else UseGroupForWave(text, metrics);
		Replace(text, "const CLodPagePlace page", "const TestPage page");
		Replace(text, "CLodPagePlaceOf(", "TestPagePlaceOf(");
		Replace(text, "CLodLoadVoxelPageHeader(", "TestPageHeader(");
		Replace(text, "CLodLoadVoxelClusterFromPage(", "TestCluster(");
		Replace(text, "const ClodCullingCamera camera", "const TestCamera camera");
		std::string head = "#define ResourceDescriptorIndex(name) 0u\n#define CLOD_VOXEL_RASTER_TELEMETRY 1\n#define PSO_SKINNED " + std::string(shadow ? "0" : "1") +
			"\n#define CLOD_VOXEL_RASTER_WORK_STRIDE 4\n#define CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW " + (shadow ? "1" : "0") +
			"\n#define TEST_WIDTH " + std::to_string(kWidth) + "u\n#define TEST_HEIGHT " + std::to_string(kHeight) + "u\n#define TEST_SHADOW_PAGES " +
			std::to_string(kShadowPages) + "u\n#define TEST_SCENE " + std::to_string(Gpu::Srv(Scene)) + "u\n#define TEST_SLAB " + std::to_string(Gpu::Srv(Slab)) +
			"u\n#define TEST_GUARD " + std::to_string(Gpu::Uav(Guard)) + "u\n";
		if (whole) head += "#define CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS 33554432u\n";
		const std::string includes = std::string("#include \"CLodShaders/include/clodStructs.hlsli\"\n#include \"CLodShaders/include/visibilityPacking.hlsli\"\n#include \"CLodShaders/include/clodVisKeySpace.hlsli\"\n#include \"clodVoxelRasterMetrics.h\"\n") +
			"#include \"VsmShaders/vsmClipmap.hlsli\"\n#include \"VsmShaders/vsmDepth.hlsli\"\n#include \"ORGModuleServices/Modules/orgDispatch.hlsli\"\n"
			"#include \"clodRasterizationRootConstants.h\"\n#include \"clodPureComputeCullingRootConstants.h\"\n#include \"CLodShaders/include/clodVoxelRasterCube.hlsli\"\n" +
			vsm_review::Block(ReadText(CLOD_RASTER_TYPES), "struct ClodViewRasterInfo");
		return head + includes + kStubs + kWave + (shadow ? kShadowStubs : "") + text;
	}

	static std::vector<std::wstring> Includes() { return { CLOD_ROOT_CONSTANTS_DIR, STAGED_SHADERS_DIR, std::wstring(STAGED_SHADERS_DIR) + L"/VsmShaders" }; }

	static void UseGroupForWave(std::string& text, bool metrics) {
		Replace(text, "[WaveSize(32)]", "");
		Replace(text, "const uint lane = WaveGetLaneIndex();", "const uint lane = g_testLane;");
		Replace(text, "uint3 groupThreadID : SV_GroupThreadID)\n{\n", "uint3 groupThreadID : SV_GroupThreadID)\n{\n    g_testLane = groupThreadID.x;\n");
		for (size_t at = 0; (at = text.find("WaveActiveBallot(", at)) != std::string::npos;) {
			const size_t end = text.find(").x;", at);
			Require(end != std::string::npos, "a ballot is not read as one word");
			text.erase(end + 1, 2);
			text.replace(at, 17, "TestBallot(");
		}
		Replace(text, "WaveReadLaneAt(", "TestReadLane(");
		// A shadow has none of these; neither does a raster from before the cells were dealt out.
		Replace(text, "WaveActiveSum(", "TestSum(", false);
		Replace(text, "WavePrefixSum(", "TestPrefixSum(", false);
		Replace(text, "WaveActiveBitOr(", "TestOr(", false);
		if (metrics) {
			Replace(text, "WaveActiveMax(", "TestMax(");
			Replace(text, "WaveIsFirstLane()", "(g_testLane == 0u)");
			Replace(text, "visibilityBuffer[pixel.xy]", "visibilityBuffer[pixel.x + pixel.y * TEST_WIDTH]");
			Replace(text, "visibilityBuffer.GetDimensions(size.x, size.y);", "size = uint2(TEST_WIDTH, TEST_HEIGHT);");
		}
		for (const char* other : { "WaveActive", "WaveRead", "WavePrefix", "WaveGet" }) Require(text.find(other) == std::string::npos, std::string("the test does not know ") + other);
	}

	Raster(Gpu& gpu, const std::string& source, bool shadow, bool whole, bool metrics = false) : m_gpu(gpu), m_shadow(shadow), m_metrics(metrics), m_tiled(source.find("VoxelRasterBuildTileArgsCS") != std::string::npos) {
		const std::string text = Kernels(source, shadow, whole, metrics);
		const auto compile = [&](const std::string& entry, const std::string& defines) {
			// Compile keeps one name for the entry; the others keep theirs.
			return m_gpu.Compile("VoxelRasterGuard" + entry + (shadow ? "S" : "V") + (whole ? "W" : "") + (metrics ? "M" : "") + (defines.empty() ? "" : defines.find("METRICS 2") != std::string::npos ? "X" : "T"), entry,
				defines + text, Includes());
		};
		m_buildArgs = compile("VoxelRasterBuildDispatchArgsCS", "");
		const std::string counting = metrics ? "#define CLOD_VOXEL_RASTER_METRICS 1\n" : "", examining = "#define CLOD_VOXEL_RASTER_METRICS 2\n";
		m_raster = compile("VoxelRasterCS", counting);
		if (m_tiled) {
			m_buildTileArgs = compile("VoxelRasterBuildTileArgsCS", "");
			m_tiles = compile("VoxelRasterCS", counting + "#define CLOD_VOXEL_RASTER_TILES 1\n");
		}
		if (metrics) {
			m_examine = compile("VoxelRasterCS", examining);
			if (!shadow) {
				m_pictureArgs = compile("VoxelRasterPictureArgsCS", examining);
				m_picture = compile("VoxelRasterPictureCS", examining);
			}
		}
	}

	bool Tiled() const { return m_tiled; }

	Result Run(const Scenario& test) {
		std::vector<uint32_t> scene(41);
		const auto put = [&](size_t at, std::initializer_list<float> values) { for (float v : values) scene[at++] = std::bit_cast<uint32_t>(v); };
		for (size_t i = 0; i < 16; ++i) scene[i] = std::bit_cast<uint32_t>(test.bone[i]);
		// A shadow's cluster has no bone: the matrix's place moves the cluster.
		const float at[3] = { m_shadow ? test.bone[12] : 0.0f, m_shadow ? test.bone[13] : 0.0f, m_shadow ? test.bone[14] : 0.0f };
		put(16, { at[0] - 2.0f * test.width, at[1] - 2.0f * test.width, at[2] - 2.0f * test.width, test.width });
		scene[21] = test.cubes;
		// Perspective: half a unit to the top of the view at depth 1. A shadow: 100 units to each side.
		if (m_shadow) put(24, { 100, 0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 });
		else if (test.parallel) put(24, { 32, 0, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 });
		else put(24, { 0.5f * kWidth / kHeight, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1 });
		scene[40] = m_shadow || test.parallel ? 1u : 0u;

		std::vector<uint32_t> slab = test.slab, clusters, work, transforms(2u * (test.drawnBefore + test.clusters + 1u));
		if (slab.empty())
			for (uint32_t cube = 0; cube < test.cubes; ++cube) slab.insert(slab.end(), { 0u, 0u, kHollow[0], kHollow[1], 0u, 0u, 0u, 0xFC0u });
		for (uint32_t i = 0; i < test.drawnBefore + test.clusters; ++i) {
			clusters.insert(clusters.end(), { test.view, 0u, 0u, 0u });
			if (i >= test.drawnBefore) work.push_back(i);
		}
		clusters.insert(clusters.end(), { test.view, 0u, 1u, 0u }); // of triangles
		const auto fill = [&](uint32_t buffer, const std::vector<uint32_t>& words, uint32_t stride) {
			m_gpu.MakeWords(buffer, static_cast<uint32_t>(words.size()), stride);
			m_gpu.Write(buffer, words);
		};
		fill(Work, work, 1);
		fill(WorkCount, { test.clusters }, 1);
		fill(Args, { 0, 0, 0 }, 3);
		fill(Clusters, clusters, 0);
		fill(Transforms, transforms, 2);
		const uint32_t side = m_shadow ? 16384u : 0u;
		fill(Views, { Gpu::Uav(Visibility), 0, 0, 0, 0, m_shadow ? side : kWidth, m_shadow ? side : kHeight, 0, 0, 0, 0, 0 }, 12);
		fill(Slab, slab, 0);
		fill(Tiles, std::vector<uint32_t>(4u * (1u + kTileCapacity), 0xCDCDCDCDu), 4);
		fill(Counters, std::vector<uint32_t>(kCounters), 1);
		fill(Guard, std::vector<uint32_t>(CLOD_STREAMING_COUNTER_WORDS + (m_metrics ? CLOD_VM_WORDS : 0u)), 1);
		fill(Scene, scene, 1);
		if (m_shadow) {
			// The pages of the first 16 x 16, but for some that take nothing.
			std::vector<uint32_t> pages(128u * 128u);
			for (uint32_t y = 0; y < kShadowPages; ++y)
				for (uint32_t x = 0; x < kShadowPages; ++x)
					if ((x * 5u + y * 3u) % 7u != 0u) pages[x + y * 128u] = (x + y * kShadowPages) | kDrawnPage;
			fill(Pages, pages, 1);
			fill(Atlas, std::vector<uint32_t>(size_t{ kShadowTexels } * kShadowTexels, ~0u), 1);
		} else {
			std::vector<uint32_t> picture(2u * kWidth * kHeight, ~0u);
			const auto take = [&](uint32_t pixel, uint32_t cluster) { // PackVisKey at depth 1
				picture[2u * pixel] = cluster << 7;
				picture[2u * pixel + 1u] = std::bit_cast<uint32_t>(1.0f) >> 1 << 1;
			};
			if (test.trianglesBefore)
				for (uint32_t pixel = 0; pixel < kWidth * kHeight; ++pixel) take(pixel, test.drawnBefore + test.clusters);
			for (uint32_t i = 0; i < test.drawnBefore; ++i)
				for (uint32_t y = 0; y < kHeight; ++y) take(y * kWidth + kWidth / 2u + i, i);
			fill(Visibility, picture, 2);
		}

		std::array<uint32_t, kRootConstants> constants{};
		constants[1] = Gpu::Uav(Pages); // clodRasterizationRootConstants.h
		constants[3] = constants[25] = Gpu::Uav(Atlas);
		constants[10] = Gpu::Srv(Views);
		constants[14] = Gpu::Srv(Work);
		constants[15] = Gpu::Srv(WorkCount);
		constants[16] = Gpu::Uav(Args);
		constants[17] = test.clusters;
		constants[18] = Gpu::Srv(Clusters);
		constants[19] = Gpu::Uav(Tiles);
		constants[20] = Gpu::Uav(Counters);
		constants[21] = Gpu::Srv(Transforms);
		const auto groups = [&] {
			const auto args = m_gpu.Read(Args);
			return Groups{ args[0], args[1], args[2] };
		};
		Result result;
		const auto start = std::chrono::steady_clock::now();
		m_gpu.Run(m_buildArgs.Get(), constants, { 1, 1, 1 });
		m_gpu.Run(m_raster.Get(), constants, groups());
		result.traced = m_gpu.Read(Counters)[kQueued];
		if (m_tiled) {
			m_gpu.Run(m_buildTileArgs.Get(), constants, { 1, 1, 1 });
			result.tileGroups = groups().x;
			if (test.draw && result.tileGroups != 0) m_gpu.Run(m_tiles.Get(), constants, groups());
			result.tracedInTiles = m_gpu.Read(Counters)[kQueued] - result.traced;
			const auto guard = m_gpu.Read(Guard);
			const uint32_t* words = guard.data() + CLOD_VOXEL_GUARD_FIRST;
			result.rejected = words[CLOD_VOXEL_GUARD_REJECTED];
			result.cut = words[CLOD_VOXEL_GUARD_CUT];
			result.split = words[CLOD_VOXEL_GUARD_SPLIT];
			result.recorded = words[CLOD_VOXEL_GUARD_RECORDED];
			result.recordedBone = std::bit_cast<float>(words[CLOD_VOXEL_GUARD_RECORDED + 1u + 17u]);
		}
		result.tested = m_gpu.Read(Counters)[kTested];
		if (m_metrics) {
			m_gpu.Run(m_buildArgs.Get(), constants, { 1, 1, 1 });
			m_gpu.Run(m_examine.Get(), constants, groups());
			if (!m_shadow) {
				m_gpu.Run(m_pictureArgs.Get(), constants, { 1, 1, 1 });
				m_gpu.Run(m_picture.Get(), constants, groups());
			}
			result.metrics = m_gpu.Read(Guard);
			result.metrics.erase(result.metrics.begin(), result.metrics.begin() + CLOD_STREAMING_COUNTER_WORDS);
		}
		result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		result.wordsPerPixel = m_shadow ? 1u : 2u;
		result.image = m_gpu.Read(m_shadow ? Atlas : Visibility);
		return result;
	}

private:
	static constexpr uint32_t kDrawnPage = 0xC4000000u; // kVsmAllocatedMask, kVsmDirtyMask, kVsmAdmittedThisFrameMask
	Gpu& m_gpu;
	bool m_shadow, m_metrics, m_tiled;
	ComPtr<ID3D12PipelineState> m_buildArgs, m_raster, m_buildTileArgs, m_tiles, m_examine, m_pictureArgs, m_picture;
};

} // namespace voxel_raster_test
