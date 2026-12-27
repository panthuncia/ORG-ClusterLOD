// The frustum tests against a displaced surface that reaches into the view from outside it. The view has a 90 degree field; a sphere 10
// away lies past its right plane, and its material displaces the surface by up to 1 object unit, which takes it into the view. No test may
// reject it.
// The kernels are production text of the culling shaders: the test of ClusterCullBody, the node test (CLodNodeBoundsOutsideFrustum, for
// a resolved sphere and for the bind pose of an animated node) and the object test (CLodDrawSphereOutsideFrustum).
// Cases: past the plane by less than the displacement, the same with a model scale of 2 (which scales the displacement), and past it by
// more.
// Controls: the displaced points of the first two cases are in the view; every undisplaced sphere is rejected, and so is every sphere of
// the last case, displaced or not.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdio>
#include <exception>
#include <string>

#include "limits_args_kernel.h"
#include "clodculling_shader_text.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

const char* const kTypes = R"(
struct TestPlane { float4 plane; };
struct ClodCamera { row_major float4x4 view; TestPlane clippingPlanes[6]; };
struct ClodBoundingSphere { float4 sphere; };
struct ClodMeshTemplate { uint materialSlotBase; float displacementBound; };
struct TestCluster { uint viewId; };
bool CLodWorkGraphFrustumCullingEnabled() { return true; }
)";

const char* const kClusterHead = R"(
bool ClusterKept(ClodCamera camera, float3 meshletCenterViewSpace, float meshletRadiusWorld, float cullUniformScale,
    bool meshletNeedsReyesDisplacement, float displacementBound)
{
    ClodCamera frustumCameras[1] = { camera };
    const TestCluster b = { 0u };
    const bool replaySource = false;
    const uint meshletBoundsClassification = CLOD_MESHLET_BOUNDS_STATIC;
    bool survives = true;
)";

// Per case: object, node, node with a live bound, cluster; undisplaced, then displaced. Then whether the displaced point is in the view.
const char* const kEntry = R"(
static const float kBound = 1.0f;
static const float kRadius = 0.2f;

[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[3];
    const float4x4 identity = float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);
    const float h = sqrt(0.5f);
    ClodCamera camera;
    camera.view = identity;
    camera.clippingPlanes[0].plane = float4(h, 0.0f, -h, 0.0f);
    camera.clippingPlanes[1].plane = float4(-h, 0.0f, -h, 0.0f);
    camera.clippingPlanes[2].plane = float4(0.0f, h, -h, 0.0f);
    camera.clippingPlanes[3].plane = float4(0.0f, -h, -h, 0.0f);
    camera.clippingPlanes[4].plane = float4(0.0f, 0.0f, -1.0f, -0.1f);
    camera.clippingPlanes[5].plane = float4(0.0f, 0.0f, 1.0f, 1000.0f);

    const float centers[3] = { 10.8f, 12.5f, 14.0f };
    const float scales[3] = { 1.0f, 2.0f, 1.0f };
    for (uint i = 0u; i < 3u; ++i)
    {
        const float scale = scales[i];
        const float3 center = float3(centers[i], 0.0f, -10.0f);
        const float4x4 model = float4x4(scale,0,0,0, 0,scale,0,0, 0,0,scale,0, 0,0,0,1);
        const float4 objectSphere = float4(center / scale, kRadius);
        ClodBoundingSphere sphere = { objectSphere };
        ClodBoundingSphere away = { objectSphere + float4(100.0f, 0.0f, 0.0f, 0.0f) };
        for (uint displaced = 0u; displaced < 2u; ++displaced)
        {
            const float bound = displaced != 0u ? kBound : 0.0f;
            const uint base = i * 8u + displaced * 4u;
#if DRAW_TEST
            const ClodMeshTemplate mesh = { 0u, bound };
            results[base + 0u] = CLodDrawSphereOutsideFrustum(mesh, camera, center, kRadius * scale, scale) ? 0u : 1u;
#else
            results[base + 0u] = SphereOutsideFrustumViewSpace(center, kRadius * scale, camera) ? 0u : 1u;
#endif
#if NODE_BOUND
#define NODE_ARGUMENTS bound, camera
#else
#define NODE_ARGUMENTS camera
#endif
            results[base + 1u] = CLodNodeBoundsOutsideFrustum(
                CLOD_NODE_CULL_STATIC_BIND_POSE, objectSphere, sphere, model, scale, NODE_ARGUMENTS) ? 0u : 1u;
            results[base + 2u] = CLodNodeBoundsOutsideFrustum(
                CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS, objectSphere, away, model, scale, NODE_ARGUMENTS) ? 0u : 1u;
            // The draw's bound is there for a cluster that is not displaced too: it must not count.
            results[base + 3u] = ClusterKept(camera, center, kRadius * scale, scale, displaced != 0u, kBound) ? 1u : 0u;
        }
        const float3 displacedPoint = center + float3(-h, 0.0f, -h) * kBound * scale;
        results[24u + i] = SphereOutsideFrustumViewSpace(displacedPoint, 0.0f, camera) ? 0u : 1u;
    }
}
)";

std::string Kernel(const std::string& culling) {
	std::string text;
	for (const char* name : { "STATIC", "SKINNED_INVALID_SLOT_FALLBACK", "SKINNED_NO_VALID_BONE_FALLBACK" }) {
		text += vsm_review::Line(culling, std::string("static const uint CLOD_MESHLET_BOUNDS_") + name + " =");
	}
	for (const char* name : { "STATIC_BIND_POSE", "EXPLICIT_LIVE_BOUNDS", "OVERFLOW_FALLBACK", "ASSEMBLY_FALLBACK", "INVALID_FALLBACK" }) {
		text += vsm_review::Line(culling, std::string("static const uint CLOD_NODE_CULL_") + name + " =");
	}
	text += kTypes;
	text += vsm_review::Block(culling, "bool SphereOutsideFrustumViewSpace(float3 viewSpaceCenter, float radius, ClodCamera camera)");
	text += vsm_review::Block(culling, "float3 ToViewSpace(");

	// Neither knew displacement before the templates carried its bound.
	const std::string node = vsm_review::Block(culling, "bool CLodNodeBoundsOutsideFrustum(");
	const std::string draw = "bool CLodDrawSphereOutsideFrustum(";
	const bool hasDraw = culling.find(draw) != std::string::npos;
	text += std::string("#define NODE_BOUND ") + (node.find("float displacementBound,") != std::string::npos ? "1\n" : "0\n");
	text += std::string("#define DRAW_TEST ") + (hasDraw ? "1\n" : "0\n");
	text += node + "\n";
	if (hasDraw) text += vsm_review::Block(culling, draw) + "\n";

	text += kClusterHead;
	const std::string reach = "const float meshletDisplacement =";
	if (culling.find(reach) != std::string::npos) text += "    " + vsm_review::Line(culling, reach);
	text += "    survives =\n" + Between(culling, "!CLodWorkGraphFrustumCullingEnabled() ||", "if (!survives) {") + "\n    return survives;\n}\n";
	return text + kEntry;
}

int Run() {
	Gpu gpu;
	gpu.MakeWords(1, 27);
	const auto pipeline = gpu.Compile("clodcull_displaced_frustum", "CSMain", Kernel(clodcull_test::CullingText()), {});
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto kept = gpu.Read(1);

	const char* const cases[] = { "near the plane", "near the plane, scaled", "far from the plane" };
	const char* const tests[] = { "object", "node", "node with a live bound", "cluster" };
	bool broken = kept[24] != 1u || kept[25] != 1u || kept[26] != 0u;
	if (broken) std::printf("CONTROL broken: displaced points in the view %u %u %u (expected 1 1 0)\n", kept[24], kept[25], kept[26]);
	bool bug = false;
	for (uint32_t i = 0; i < 3; ++i) {
		for (uint32_t test = 0; test < 4; ++test) {
			const uint32_t plain = kept[i * 8 + test], displaced = kept[i * 8 + 4 + test];
			if (plain != 0u || (i == 2 && displaced != 0u)) {
				std::printf("CONTROL broken: %s, %s: kept %u undisplaced and %u displaced\n", cases[i], tests[test], plain, displaced);
				broken = true;
			} else if (i != 2 && displaced != 1u) {
				std::printf("BUG: %s, %s: a displaced surface that reaches into the view was rejected\n", cases[i], tests[test]);
				bug = true;
			}
		}
	}
	if (broken) return 2;
	std::printf("CONTROL ok: undisplaced and distant spheres are rejected, and the displaced points are in the view\n");
	if (bug) return 1;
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
