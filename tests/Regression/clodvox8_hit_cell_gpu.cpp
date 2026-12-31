// The cell of a voxel cube that a pixel is shaded with is the occupied cell its ray stops in. ClodFetchVoxel used to work it out again
// from the hit's position: far from the camera that rounds across the face the ray entered by, into a cell that holds nothing. Such a
// pixel takes the texture's corner and the object's up axis, and shrubs with a black background became black clumps.
//
// The kernel is the lines of ClodFetchVoxel from the ray in the cube to the cell's attributes, for random cubes and rays: 4096 at 10 m
// and at 340 m each (70 units a metre). No hit may read an empty cell. The control works the cell out from the position, at both distances:
// it has to go wrong at the far one, or the test sees nothing.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;
using vsm_review::Block;

std::string Between(const std::string& text, const std::string& first, const std::string& end) {
	const size_t from = text.find(first);
	const size_t to = from == std::string::npos ? from : text.find(end, from);
	if (to == std::string::npos) {
		throw std::runtime_error("ClodFetchVoxel has no lines from \"" + first + "\" to \"" + end + "\"");
	}
	return text.substr(from, to - from);
}

const char* const kBefore = R"(
struct TestCube { uint2 occupancyMask; };

// False when the ray misses. objectHit is where it stops, cellUsed the cell whose attributes the pixel gets.
bool TestHitCell(float3 rayOriginObject, float3 rayDirObject, float3 cubeMinObject, float voxelWidth, TestCube cube, float4x4 previousSkinMatrix,
    float4x4 localToWorld, out float3 objectHit, out uint cellUsed)
{
    objectHit = 0.0f.xxx;
    cellUsed = 0u;
)";

const char* const kAfter = R"(
    objectHit = objectPosition;
    cellUsed = cellIndex;
    return true;
}

uint TestNext(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float3 TestPoint(inout uint state)
{
    const uint x = TestNext(state), y = TestNext(state), z = TestNext(state);
    return float3(x >> 8u, y >> 8u, z >> 8u) / 16777216.0f;
}

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[TEST_RESULTS]; // per distance: hits, empty cells, the control's empty cells
    const float4x4 identity = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    const float voxelWidth = 28.0f;
    for (uint far = 0u; far < 2u; ++far)
    {
        uint state = id.x * 7919u + far * 104729u + 1u;
        TestCube cube;
        cube.occupancyMask = uint2(TestNext(state) & TestNext(state), TestNext(state) & TestNext(state));
        const float3 cubeMin = TestPoint(state) * 120.0f - 60.0f;
        const float3 direction = normalize(TestPoint(state) - 0.5f + float3(1.0e-3f, 0.0f, 0.0f));
        const float3 aim = cubeMin + TestPoint(state) * (4.0f * voxelWidth);
        const float3 origin = aim - direction * (far != 0u ? 23800.0f : 700.0f);
        float3 hit;
        uint used;
        if (!TestHitCell(origin, normalize(aim - origin), cubeMin, voxelWidth, cube, identity, identity, hit, used))
        {
            continue;
        }
        const int3 cell = clamp(int3(floor((hit - cubeMin) / voxelWidth)), int3(0, 0, 0), int3(3, 3, 3));
        const uint again = (uint)cell.x | ((uint)cell.y << 2u) | ((uint)cell.z << 4u);
        InterlockedAdd(results[far * 3u], 1u);
        InterlockedAdd(results[far * 3u + 1u], ResolveVoxelMaskTest(cube.occupancyMask, used) ? 0u : 1u);
        InterlockedAdd(results[far * 3u + 2u], ResolveVoxelMaskTest(cube.occupancyMask, again) ? 0u : 1u);
    }
}
)";

int Run() {
	const std::string voxel = ReadText(CLOD_FETCH_VOXEL), fetch = ReadText(CLOD_FETCH);
	std::string text = "#define TEST_RESULTS " + std::to_string(Gpu::Uav(0)) + "u\n";
	for (const char* head : { "bool ResolveVoxelMaskTest(", "bool ResolveRayBoxIntersect(", "bool ResolveRaycastVoxelCubeDDA(" }) {
		text += Block(voxel, head);
	}
	text += kBefore + Between(fetch, "    const float3 rayOriginCube = ", "    CLodVoxelAttributeSample attributeSample = ") + kAfter;
	Gpu gpu;
	const auto pipeline = gpu.Compile("ClodVoxelHitCell", "CSMain", text, {});
	gpu.MakeWords(0, 8u);
	gpu.Run(pipeline.Get(), {}, { 64u, 1u, 1u });
	const auto results = gpu.Read(0);
	for (size_t i = 0; i < 2; ++i) {
		std::printf("%s: %u hits, %u read an empty cell, %u would by the position\n", i ? "340 m" : "10 m", results[i * 3], results[i * 3 + 1], results[i * 3 + 2]);
	}
	if (results[0] < 1000u || results[3] < 1000u || results[5] * 10u < results[3]) {
		std::printf("CONTROL broken: too few hits, or the position finds the cell at 340 m too\n");
		return 2;
	}
	if (results[1] != 0u || results[4] != 0u) {
		std::printf("BUG: a voxel pixel is shaded with a cell that holds nothing\n");
		return 1;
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
