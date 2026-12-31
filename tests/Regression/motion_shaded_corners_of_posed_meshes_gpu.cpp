// The deferred materials load a triangle's corners again and find the pixel's place in it. A cluster with bones was drawn posed, so its corners
// have to be posed as well, by the page's own word: no material program says so. At rest the pixel would lie elsewhere in the triangle,
// or beside it, and a tree in the wind is shaded with other places of its texture.
//   Controls: a page without joints keeps its stored corners, and rays, which meet stored geometry, take them in any page.
// The kernel is production text: clodFetch.hlsli's loader and the lines that say which variants pose.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <ORGClusterLOD/Generated/CLodPageLayout.h>

#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;
using namespace org::clod;

// Every vertex is stored at its index; the pose adds 10, the pose before 20.
const char* const kStubs = R"(
struct MeshletResolveData { uint pageAttributeMask; };
float3 DecodeMeshletPosition(uint i, MeshletResolveData md) { return float3(i, 0.0f, 0.0f); }
float3 DecodeCompressedNormal(uint i, MeshletResolveData md) { return float3(0.0f, 0.0f, 1.0f); }
float4 DecodeCompressedTangentFrame(uint i, float3 n, MeshletResolveData md) { return float4(1.0f, 0.0f, 0.0f, 1.0f); }
float4 DecodeCompressedColor(uint i, MeshletResolveData md) { return 1.0f.xxxx; }
void ApplyPreviousClodSkinningToPosition(uint i, MeshletResolveData md, uint t, inout float3 p) { p.x += 20.0f; }
void ApplyClodSkinningToFrame(uint i, MeshletResolveData md, uint t, inout float3 p, inout float3 n, inout float4 tangent) { p.x += 10.0f; }
)";

const char* const kMain = R"(
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[3];
    const MeshletResolveData md = { id.x != 0u ? CLOD_PAGE_ATTRIBUTE_JOINTS : 0u };
    const ClodResolvedTriangle tri = CLodResolveLoadTriangle(uint3(1u, 2u, 3u), md, 0u);
    const uint3 corners = uint3(tri.p0.x, tri.p1.x, tri.p2.x), previous = uint3(tri.previousP0.x, tri.previousP1.x, tri.previousP2.x);
    results[id.x * 2u + 0u] = corners.x | (corners.y << 8u) | (corners.z << 16u);
    results[id.x * 2u + 1u] = previous.x | (previous.y << 8u) | (previous.z << 16u);
}
)";

std::string Kernel(const char* variant) {
	const std::string fetch = ReadText(FETCH);
	std::string text = std::string(variant) + "static const uint CLOD_PAGE_ATTRIBUTE_JOINTS = " + std::to_string(CLOD_PAGE_ATTRIBUTE_JOINTS) +
		"u;\nstatic const uint CLOD_PAGE_ATTRIBUTE_COLOR = " + std::to_string(CLOD_PAGE_ATTRIBUTE_COLOR) + "u;\n";
	if (const size_t poses = fetch.find("#define CLOD_FETCH_POSES 0"); poses != std::string::npos) {
		const size_t begin = fetch.rfind("#if ", poses), end = fetch.find("#endif", poses);
		text += fetch.substr(begin, end - begin) + "#endif\n";
	}
	return text + vsm_review::Block(fetch, "struct ClodResolvedTriangle") + kStubs + vsm_review::Block(fetch, "ClodResolvedTriangle CLodResolveLoadTriangle(") + kMain;
}

constexpr uint32_t Corners(uint32_t offset) { return (1u + offset) | ((2u + offset) << 8u) | ((3u + offset) << 16u); }

bool Expect(const char* name, const std::vector<uint32_t>& got, uint32_t page, uint32_t corners, uint32_t previous) {
	if (got[page * 2u] == corners && got[page * 2u + 1u] == previous) return true;
	std::printf("%s: corners %06x, before %06x; expected %06x and %06x\n", name, got[page * 2u], got[page * 2u + 1u], corners, previous);
	return false;
}

std::vector<uint32_t> Load(Gpu& gpu, const char* name, const char* variant) {
	const auto pipeline = gpu.Compile(name, "CSMain", Kernel(variant), {});
	gpu.Run(pipeline.Get(), {}, { 2u, 1u, 1u });
	return gpu.Read(1);
}

int Run() {
	Gpu gpu;
	gpu.MakeWords(0, 4u, 2u);
	gpu.MakeWords(1, 4u);
	const std::vector<uint32_t> deferred = Load(gpu, "motion_shaded_deferred", "");
	const std::vector<uint32_t> ray = Load(gpu, "motion_shaded_ray", "#define CLOD_RESOLVE_RAY_HIT 1\n");
	bool controls = Expect("page without joints", deferred, 0u, Corners(0u), Corners(0u));
	controls &= Expect("ray, page with joints", ray, 1u, Corners(0u), Corners(0u));
	if (!controls) {
		std::printf("CONTROL broken\n");
		return 2;
	}
	const bool posed = Expect("page with joints", deferred, 1u, Corners(10u), Corners(20u));
	std::printf(posed ? "PASS\n" : "BUG motion-shading: a posed cluster is shaded with the corners it has at rest\n");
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
