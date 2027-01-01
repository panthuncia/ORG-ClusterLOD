// The voxel raster (shaders/voxelSoftwareRaster.hlsl) with cubes that cover much of the screen, and with bad data. The kernels are the
// production file's own text over a small scene: one page, one camera, and a bone matrix that moves the cubes.
//
//   A large cube is cut into tiles that groups of a second dispatch draw. Every pixel must be what one group gives that traces all of
//   the cube: the same shader with CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS at a whole view. In a view, and in the pages of a shadow.
//   A bone matrix that is not a number, is infinite or too large for a float's range: no pixel is traced, and the cube is counted.
//   A matrix that is large but usable, a view that does not exist and pages of random bits: no group traces more than its share.
//   More tiles than the list holds: the dispatch stays within the list, and the cubes that lost pixels are counted.
//
// A traced pixel is one that VOXEL_RASTER_QUEUED_PIXELS counts. argv[1]: another voxelSoftwareRaster.hlsl. One from before the tiles
// traces everything in the first dispatch.
// Runs on WARP only (the test sets BR_GPU_TESTS_WARP). WARP's waves have 4 lanes and the shader asks for 32, so the group's 32 threads
// stand for the wave here, with group barriers in place of the wave operations. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <random>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

constexpr uint32_t kWidth = 640, kHeight = 400, kShadowPages = 16, kShadowTexels = kShadowPages * 128u;
constexpr uint32_t kTileCapacity = 32768; // CLOD_VOXEL_RASTER_TILE_CAPACITY
constexpr uint32_t kMostTraced = 128u * 16384u; // a group: 128 cubes of CLOD_VOXEL_RASTER_MAX_CUBE_PIXELS
// The cells on a cube's outside: a camera in the middle sees them from within.
constexpr std::array<uint32_t, 2> kHollow = [] {
	std::array<uint32_t, 2> mask{};
	for (uint32_t cell = 0; cell < 64; ++cell)
		if ((cell & 3u) % 3u == 0u || (cell >> 2 & 3u) % 3u == 0u || (cell >> 4) % 3u == 0u) mask[cell / 32] |= 1u << cell % 32;
	return mask;
}();
constexpr uint32_t kQueued = 116, kCounters = 512;
enum Buffer : uint32_t { Work, WorkCount, Args, Clusters, Transforms, Views, Slab, Tiles, Counters, Guard, Visibility, Scene, Pages, Atlas };

// What the shader takes of the host's and the module's headers, over the test's buffers.
const char* const kStubs = R"(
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
const char* const kWave = R"(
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
uint4 TestReadBits(uint4 value, uint lane)
{
    GroupMemoryBarrierWithGroupSync();
    if (g_testLane == lane) g_testValue = value;
    GroupMemoryBarrierWithGroupSync();
    const uint4 read = g_testValue;
    GroupMemoryBarrierWithGroupSync();
    return read;
}
uint TestReadLane(uint value, uint lane) { return TestReadBits(value, lane).x; }
int TestReadLane(int value, uint lane) { return asint(TestReadBits(asuint(value), lane).x); }
bool TestReadLane(bool value, uint lane) { return TestReadBits(value ? 1u : 0u, lane).x != 0u; }
uint2 TestReadLane(uint2 value, uint lane) { return TestReadBits(uint4(value, 0u, 0u), lane).xy; }
int2 TestReadLane(int2 value, uint lane) { return asint(TestReadBits(uint4(asuint(value), 0u, 0u), lane).xy); }
float3 TestReadLane(float3 value, uint lane) { return asfloat(TestReadBits(uint4(asuint(value), 0u), lane).xyz); }
)";

const char* const kShadowStubs = R"(
#define TEST_NO_SLICES 0u
bool TestSlice(uint view, out VsmClipmapInfo slice)
{
    slice = (VsmClipmapInfo)0;
    slice.flags = kVsmClipmapValidFlag;
    slice.depthRange = 1000.0f;
    return view == 0u;
}
)";

void Replace(std::string& text, const std::string& from, const std::string& to, bool required = true) {
	size_t at = text.find(from);
	Require(at != std::string::npos || !required, "the shader has no \"" + from + "\"");
	for (; at != std::string::npos; at = text.find(from, at + to.size())) text.replace(at, from.size(), to);
}

using Matrix = std::array<float, 16>;
Matrix Move(float x, float y, float z, float scale = 1.0f) { return { scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, x, y, z, 1 }; }
Matrix All(float value) {
	Matrix m;
	m.fill(value);
	return m;
}

struct Result {
	std::vector<uint32_t> image;
	uint64_t traced = 0, tracedInTiles = 0;
	uint32_t tileGroups = 0, rejected = 0, cut = 0, split = 0, recorded = 0;
	float recordedBone = 0; // the first recorded cube's matrix, its first element
	double milliseconds = 0;
	uint32_t wordsPerPixel = 1;
	uint32_t Drawn() const { return static_cast<uint32_t>(std::ranges::count_if(image, [](uint32_t word) { return word != ~0u; })) / wordsPerPixel; }
};

struct Scenario {
	Matrix bone = Move(0, 0, 0);
	float width = 1.0f; // of a cell: a cube is four wide, around the origin of its bone
	uint32_t cubes = 1, clusters = 1, view = 0;
	std::vector<uint32_t> slab; // instead of whole cubes
	bool draw = true; // false: the first dispatch only, and the arguments of the second
};

class Raster {
public:
	Raster(Gpu& gpu, const std::string& source, bool shadow, bool whole) : m_gpu(gpu), m_shadow(shadow), m_tiled(source.find("VoxelRasterBuildTileArgsCS") != std::string::npos) {
		std::string text = source;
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
		for (const char* other : { "WaveActive", "WaveRead", "WavePrefix", "WaveGet" }) Require(text.find(other) == std::string::npos, std::string("the test does not know ") + other);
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
		const std::string includes = std::string("#include \"CLodShaders/include/clodStructs.hlsli\"\n#include \"CLodShaders/include/visibilityPacking.hlsli\"\n") +
			"#include \"VsmShaders/vsmClipmap.hlsli\"\n#include \"VsmShaders/vsmDepth.hlsli\"\n#include \"ORGModuleServices/Modules/orgDispatch.hlsli\"\n"
			"#include \"clodRasterizationRootConstants.h\"\n#include \"clodPureComputeCullingRootConstants.h\"\n#include \"CLodShaders/include/clodVoxelRasterCube.hlsli\"\n" +
			vsm_review::Block(ReadText(CLOD_RASTER_TYPES), "struct ClodViewRasterInfo");
		const auto compile = [&](const std::string& entry, const std::string& defines) {
			// Compile keeps one name for the entry; the others keep theirs.
			return m_gpu.Compile("VoxelRasterGuard" + entry + (shadow ? "S" : "V") + (whole ? "W" : "") + (defines.empty() ? "" : "T"), entry,
				defines + head + includes + kStubs + kWave + (shadow ? kShadowStubs : "") + text,
				{ CLOD_ROOT_CONSTANTS_DIR, STAGED_SHADERS_DIR, std::wstring(STAGED_SHADERS_DIR) + L"/VsmShaders" });
		};
		m_buildArgs = compile("VoxelRasterBuildDispatchArgsCS", "");
		m_raster = compile("VoxelRasterCS", "");
		if (m_tiled) {
			m_buildTileArgs = compile("VoxelRasterBuildTileArgsCS", "");
			m_tiles = compile("VoxelRasterCS", "#define CLOD_VOXEL_RASTER_TILES 1\n");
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
		else put(24, { 0.5f * kWidth / kHeight, 0, 0, 0, 0, 0.5f, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1 });
		scene[40] = m_shadow ? 1u : 0u;

		std::vector<uint32_t> slab = test.slab, clusters, work, transforms(2u * test.clusters);
		if (slab.empty())
			for (uint32_t cube = 0; cube < test.cubes; ++cube) slab.insert(slab.end(), { 0u, 0u, kHollow[0], kHollow[1], 0u, 0u, 0u, 0xFC0u });
		for (uint32_t i = 0; i < test.clusters; ++i) {
			clusters.insert(clusters.end(), { test.view, 0u, 0u, 0u });
			work.push_back(i);
		}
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
		fill(Guard, std::vector<uint32_t>(97), 1); // CLOD_STREAMING_COUNTER_WORDS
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
			fill(Visibility, std::vector<uint32_t>(2u * kWidth * kHeight, ~0u), 2);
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
			result.rejected = guard[13]; // CLOD_VOXEL_GUARD_FIRST
			result.cut = guard[14];
			result.split = guard[15];
			result.recorded = guard[16]; // CLOD_VOXEL_GUARD_RECORDED
			result.recordedBone = std::bit_cast<float>(guard[17 + 17]);
		}
		result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		result.wordsPerPixel = m_shadow ? 1u : 2u;
		result.image = m_gpu.Read(m_shadow ? Atlas : Visibility);
		return result;
	}

private:
	static constexpr uint32_t kDrawnPage = 0xC4000000u; // kVsmAllocatedMask, kVsmDirtyMask, kVsmAdmittedThisFrameMask
	Gpu& m_gpu;
	bool m_shadow, m_tiled;
	ComPtr<ID3D12PipelineState> m_buildArgs, m_raster, m_buildTileArgs, m_tiles;
};

void Print(const char* name, const Result& r) {
	std::printf("%-34s traced %8llu + %8llu in %5u tiles, drawn %7u, rejected %u, split %u, cut %u, %.0f ms\n", name, static_cast<unsigned long long>(r.traced),
		static_cast<unsigned long long>(r.tracedInTiles), r.tileGroups, r.Drawn(), r.rejected, r.split, r.cut, r.milliseconds);
}

int Run(const std::string& path) {
	Gpu gpu;
	bool isWarp = false;
	slab_gpu_test::TestDevice(isWarp);
	Require(isWarp, "the device is not WARP");

	const std::string source = ReadText(path.c_str());
	Raster view(gpu, source, false, false), whole(gpu, source, false, true);
	int bugs = 0;
	const auto same = [&](const char* name, Raster& raster, Raster& reference, const Scenario& test, bool large, uint64_t most) {
		const Result got = raster.Run(test), expected = reference.Run(test);
		Print(name, got);
		if (expected.Drawn() == 0u) throw std::runtime_error(std::string(name) + ": the reference drew nothing");
		if (got.image != expected.image) {
			std::printf("BUG %s: the picture is not that of a cube traced as a whole (%u pixels, expected %u)\n", name, got.Drawn(), expected.Drawn());
			++bugs;
		}
		if (raster.Tiled() && ((got.split != 0u) != large || got.rejected != 0u || got.cut != 0u)) {
			std::printf("BUG %s: expected the cube %s, none rejected and none cut\n", name, large ? "in tiles" : "whole");
			++bugs;
		}
		if (got.traced > most) {
			std::printf("BUG %s: a group traced %llu pixels, expected at most %llu\n", name, static_cast<unsigned long long>(got.traced), static_cast<unsigned long long>(most));
			++bugs;
		}
	};
	same("far cube", view, whole, { .bone = Move(0, 0, -100) }, false, kMostTraced);
	same("cube of 100 pixels", view, whole, { .bone = Move(3, 1, -16) }, false, kMostTraced);
	same("near cube", view, whole, { .bone = Move(3, 1, -7) }, true, 0);
	same("near cube past the edge", view, whole, { .bone = Move(-5, 3, -7) }, true, 0);
	same("cube around the camera", view, whole, { .bone = Move(0.3f, 0.2f, 0.1f) }, true, 0);
	same("8 cubes around the camera", view, whole, { .bone = Move(0.3f, 0.2f, 0.1f), .cubes = 8 }, true, 0);
	{
		Raster shadow(gpu, source, true, false), shadowWhole(gpu, source, true, true);
		const float at = (1024.0f / 16384.0f * 2.0f - 1.0f) * 100.0f;
		same("shadow in one page", shadow, shadowWhole, { .bone = Move(at, -at, -50), .width = 0.2f }, false, kMostTraced);
		same("shadow over 14 x 14 pages", shadow, shadowWhole, { .bone = Move(at, -at, -50), .width = 5.0f }, true, 0);
	}

	const float nan = std::numeric_limits<float>::quiet_NaN(), infinite = std::numeric_limits<float>::infinity();
	Matrix oneNan = Move(0, 0, -100), infinitePlace = Move(0, 0, -100), infiniteSide = Move(0, 0, -100);
	oneNan[5] = nan;
	infinitePlace[14] = -infinite;
	infiniteSide[12] = infinite;
	const struct {
		const char* name;
		Matrix bone;
	} bad[] = { { "every element NaN", All(nan) }, { "one NaN", oneNan }, { "every element infinite", All(infinite) }, { "infinitely far", infinitePlace },
		{ "infinitely far aside", infiniteSide }, { "scale 1e30", Move(0, 0, -100, 1e30f) }, { "every element 1e30", All(1e30f) }, { "scale 1e15", Move(0, 0, -100, 1e15f) } };
	for (const auto& [name, bone] : bad)
		for (const uint32_t cubes : { 1u, 128u }) {
			const Result got = view.Run({ .bone = bone, .cubes = cubes });
			Print((std::string(name) + (cubes == 1u ? "" : ", 128 cubes")).c_str(), got);
			if (got.traced + got.tracedInTiles != 0u || got.Drawn() != 0u) {
				std::printf("BUG %s: expected no traced pixel\n", name);
				++bugs;
			} else if (view.Tiled() && got.rejected != (std::isinf(bone[12] + bone[14]) && bone[0] == 1.0f ? 0u : cubes)) { // infinitely far with a size is out of sight
				std::printf("BUG %s: expected %u rejected cubes, got %u\n", name, cubes, got.rejected);
				++bugs;
			} else if (view.Tiled() && (got.recorded != got.rejected || (got.rejected != 0u && std::bit_cast<uint32_t>(got.recordedBone) != std::bit_cast<uint32_t>(bone[0])))) {
				std::printf("BUG %s: of %u rejected cubes %u were recorded, the first with a matrix that begins with %g\n", name, got.rejected, got.recorded, got.recordedBone);
				++bugs;
			}
		}
	same("scale 1e6", view, whole, { .bone = Move(0, 0, -100, 1e6f) }, true, 0);

	const auto bounded = [&](const char* name, const Scenario& test) {
		const Result got = view.Run(test);
		Print(name, got);
		if (got.traced > kMostTraced || got.tracedInTiles > uint64_t{ got.tileGroups } * 65536u) {
			std::printf("BUG %s: a group traced more than %u pixels\n", name, kMostTraced);
			++bugs;
		}
	};
	bounded("a view that does not exist", { .bone = Move(0, 0, -5), .cubes = 128, .view = 0x12345u });
	std::mt19937 random(7);
	for (uint32_t i = 0; i < 6; ++i) {
		Scenario test{ .bone = Move(-2000, -2000, -4100), .cubes = 0xFFFFFFF0u }; // the grid of 4096 cells lies before the camera
		test.slab.resize(128u * 8u);
		for (auto& word : test.slab) word = random();
		if (i % 2u) test.width = std::bit_cast<float>(random());
		bounded("page of random bits", test);
	}

	if (view.Tiled()) {
		const Result got = view.Run({ .bone = Move(0.3f, 0.2f, 0.1f), .cubes = 128, .clusters = 64, .draw = false });
		Print("8192 cubes around the camera", got);
		const uint32_t wanted = 64u * 128u * 6u; // 3 x 2 tiles each
		if (wanted <= kTileCapacity) throw std::runtime_error("the list of tiles does not overflow");
		if (got.tileGroups != kTileCapacity || got.split != 64u * 128u || got.cut < (wanted - kTileCapacity) / 6u || got.cut > (wanted - kTileCapacity) / 6u + 2u || got.traced != 0u) {
			std::printf("BUG overflow: expected %u tiles and about %u cut cubes\n", kTileCapacity, (wanted - kTileCapacity) / 6u);
			++bugs;
		}
	}
	if (!bugs) std::puts("PASS");
	return bugs ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
	_putenv_s("BR_GPU_TESTS_WARP", "1");
	int result = 2;
	try {
		result = Run(argc > 1 ? argv[1] : VOXEL_RASTER_SHADER);
	} catch (const std::exception& e) {
		std::printf("setup threw: %s\n", e.what());
	}
	std::fflush(stdout);
	return result;
}
