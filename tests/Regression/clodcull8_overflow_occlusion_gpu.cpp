// clodcull-F2. The occlusion test of ClusterCullBody (clodClusterCull.hlsli, both culling backends) for a skinned cluster with more bones
// than the limit. Such a cluster has no posed bounds, only its bind pose's sphere, so no test may reject it by that sphere (the frustum
// test beside it does not).
// The kernel is the production text of the test (clodcull8_cluster_occlusion.h). The depth test is a stand-in that hides exactly the bind
// pose's sphere.
// Controls: a rigid cluster at that sphere is hidden, a skinned one with posed bounds is not; in both phases.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdio>
#include <exception>

#include "clodcull8_cluster_occlusion.h"
#include "clodculling_shader_text.h"

namespace {

using namespace clodcull_test;

const char* const kDepthTest = R"(
static const float4 kBoundsSphere = float4(0.0f, 0.0f, -10.0f, 1.0f);
static const float kPosedRadius = 2.0f;
static const float kDisplacementBound = 0.0f;
void OcclusionCullingPerspectiveTexture2D(out bool culled, uint2 depthRes, uint mips, float2 uvScale, float4x4 projection, float3 center,
    float depth, float radius, uint depthMap)
{
    culled = radius == kBoundsSphere.w;
}
)";

const char* const kEntry = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[3];
    for (uint kind = 0u; kind < 3u; ++kind)
    {
        results[kind] = Survives(kind, false);
        results[3u + kind] = Survives(kind, true);
    }
}
)";

int Run() {
	Gpu gpu;
	gpu.MakeWords(0, 53, 53); // one camera, unread
	gpu.MakeWords(1, 6);
	const auto pipeline = gpu.Compile("clodcull_overflow_occlusion", "CSMain", ClusterOcclusion(clodcull_test::CullingText(), kDepthTest) + kEntry, {});
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto survives = gpu.Read(1);

	if (survives[0] != 0u || survives[3] != 0u || survives[1] != 1u || survives[4] != 1u) {
		std::printf("CONTROL broken: hidden rigid cluster kept %u %u (expected 0 0), visible skinned cluster kept %u %u (expected 1 1)\n",
			survives[0], survives[3], survives[1], survives[4]);
		return 2;
	}
	std::printf("CONTROL ok: the hidden rigid cluster is culled, the skinned one with posed bounds is kept\n");
	if (survives[2] != 1u || survives[5] != 1u) {
		std::printf("BUG clodcull-F2: expected a cluster over the bone limit to be kept in phases 1 and 2 (1 1), got %u %u\n", survives[2], survives[5]);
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
