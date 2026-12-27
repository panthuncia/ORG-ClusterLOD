// clodcull-F4. The occlusion tests against a displaced surface that shows past an occluder. A wall 5 away covers the left half of a
// 256 x 256 view with a 90 degree field. A cluster 10 away lies just behind the wall's edge; its material displaces it by up to 1, which
// takes it past the edge, where nothing is in front of it. No test may reject it.
// The kernels are production text: the test of ClusterCullBody (clodcull8_cluster_occlusion.h), the draw test of the object and node levels
// (CLodDrawSphereOccluded) and the depth tests of clodOcclusionCulling.hlsli. Only the depth texture is a stand-in, with the farthest
// depth of each mip texel.
// Controls: the displaced point is in view and in front of the depth there; the same cluster without displacement is behind the wall and
// rejected, in both phases.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <bit>
#include <cstdio>
#include <exception>

#include "clodcull8_cluster_occlusion.h"
#include "clodculling_shader_text.h"

namespace {

using namespace clodcull_test;

const char* const kDepth = R"(
static const float4 kBoundsSphere = float4(-0.3f, 0.0f, -10.0f, 0.2f);
static const float kPosedRadius = 0.2f;
static const float kDisplacementBound = 1.0f;
struct TestDepth
{
    float Load(int3 p) { return ((p.x + 1) << p.z) > 128 ? 1000.0f : 5.0f; }
};
)";

const char* const kEntry = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[3];
    results[0] = Survives(0u, false);
    results[1] = Survives(0u, true);
    results[2] = Survives(3u, false);
    results[3] = Survives(3u, true);
    StructuredBuffer<ClodCamera> cameras = ResourceDescriptorHeap[0];
    const float4 clip = mul(float4(kBoundsSphere.xyz + float3(kDisplacementBound, 0.0f, 0.0f), 1.0f), cameras[0].projection);
    const int2 pixel = int2((clip.xy / clip.w * float2(0.5f, -0.5f) + 0.5f) * 256.0f);
    TestDepth depth;
    results[4] = all(pixel >= 0) && all(pixel < 256) && clip.w < depth.Load(int3(pixel, 0)) ? 1u : 0u;
    results[5] = 1u;
    results[6] = 0u;
#if DRAW_TEST
    ClodMeshTemplate displaced = { 3u, kDisplacementBound };
    ClodMeshTemplate plain = { 0u, 0.0f };
    results[5] = CLodDrawSphereOccluded(displaced, cameras[0], kBoundsSphere.xyz, kBoundsSphere.w, 1.0f, 1u, cameras[0].projection) ? 0u : 1u;
    results[6] = CLodDrawSphereOccluded(plain, cameras[0], kBoundsSphere.xyz, kBoundsSphere.w, 1.0f, 1u, cameras[0].projection) ? 0u : 1u;
#endif
}
)";

int Run() {
	const std::string culling = clodcull_test::CullingText();
	std::string depthTests = ReadText(OCCLUSION_CULLING);
	const std::string texture = "Texture2D<float> depthBuffer = ResourceDescriptorHeap[depthMapDescriptorIndex];";
	for (size_t at; (at = depthTests.find(texture)) != std::string::npos;) depthTests.replace(at, texture.size(), "TestDepth depthBuffer;");
	const std::string head = "void OcclusionCullingPerspectiveTexture2D(";
	std::string before = kDepth + vsm_review::Block(ReadText(SPHERE_EXTENTS), "float4 sphere_screen_extents(");
	size_t overloads = 0;
	for (size_t at = depthTests.find(head); at != std::string::npos; at = depthTests.find(head, at + 1), ++overloads) {
		before += vsm_review::Block(depthTests.substr(at), head);
	}
	Require(overloads != 0, "the shader has no sphere depth test");

	// Absent before the object and node tests took displacement into account.
	const std::string drawTest = "bool CLodDrawSphereOccluded(";
	const bool hasDrawTest = culling.find(drawTest) != std::string::npos;
	std::string text = std::string("#define DRAW_TEST ") + (hasDrawTest ? "1\n" : "0\n") + ClusterOcclusion(culling, before);
	if (hasDrawTest) text += vsm_review::Block(culling, drawTest);
	text += kEntry;

	Gpu gpu;
	constexpr uint32_t kCameraWords = 53; // ClodCamera of clodcull8_cluster_occlusion.h
	gpu.MakeWords(0, kCameraWords, kCameraWords);
	gpu.MakeWords(1, 7);
	// x' = x, y' = y, w = -z for the projection and the previous one; 256 x 256 with 9 mips, not padded.
	std::vector<uint32_t> camera(kCameraWords, 0u);
	for (const uint32_t matrix : { 0u, 32u }) {
		camera[matrix + 0] = camera[matrix + 5] = std::bit_cast<uint32_t>(1.0f);
		camera[matrix + 11] = std::bit_cast<uint32_t>(-1.0f);
	}
	camera[48] = camera[49] = 256u;
	camera[50] = 9u;
	camera[51] = camera[52] = std::bit_cast<uint32_t>(1.0f);
	gpu.Write(0, camera);
	const auto pipeline = gpu.Compile("clodcull_displaced_occlusion", "CSMain", text, {});
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto kept = gpu.Read(1);

	if (kept[4] != 1u || kept[0] != 0u || kept[1] != 0u || kept[6] != 0u) {
		std::printf("CONTROL broken: displaced point visible %u (expected 1); without displacement the cluster was kept %u %u and the draw %u "
					"(expected 0 0 0)\n",
			kept[4], kept[0], kept[1], kept[6]);
		return 2;
	}
	std::printf("CONTROL ok: the displaced point is visible, and without displacement the cluster is behind the wall\n");
	if (kept[2] != 1u || kept[3] != 1u || kept[5] != 1u) {
		std::printf("BUG clodcull-F4: expected the displaced cluster to be kept in phases 1 and 2 and its draw too (1 1 1), got %u %u %u\n", kept[2],
			kept[3], kept[5]);
		return 1;
	}
	std::printf("ok\n");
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
