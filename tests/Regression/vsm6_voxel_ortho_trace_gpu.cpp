// vsm-1: the voxel raster's pixel trace in an orthographic view (every sun clip). voxelSoftwareRaster.hlsl sends all rays from
// the camera's position, which is right for a perspective view only: in an orthographic view a pixel's ray starts at the pixel's
// own point of the near plane and all rays are parallel.
//
// The kernel is the file's own setup and trace (VoxelRasterBuildRigidSetup, VoxelRasterBuildRayProjectionSetup,
// VoxelRasterRayOriginCubeFromCoord, VoxelRasterTracePixel), called as VoxelRasterRasterizeClusterDirect calls them, for one
// full cube of 4 x 4 x 4 voxels 10 units wide. The view is at (0, 0, 5000) and looks down -z; the cube's top face is at z = 20.
// Expected, from the projection's geometry: the pixel the cube's centre projects to hits the top face, at depth 4980.
//   control 1: perspective view, cube off the axis.  control 2: orthographic view, cube on the axis.
//   control 3: orthographic view, a pixel far from the cube misses.  bug: orthographic view, cube off the axis.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;
using vsm_review::Block;
using vsm_review::Line;

const char* const kKernel = R"(
static const float kEye = 5000.0f;
static const float kNear = 10.0f;
static const float kFar = 10000.0f;
static const float kHalfWidth = 1000.0f;
static const uint kResolution = 16384u;

ClodCullingCamera TestCamera(bool ortho)
{
    ClodCullingCamera camera = (ClodCullingCamera)0;
    camera.positionWorldSpace = float4(0.0f, 0.0f, kEye, 1.0f);
    camera.isOrtho = ortho ? 1u : 0u;
    camera.projX = ortho ? 1.0f / kHalfWidth : 1.0f;
    camera.projY = camera.projX;
    camera.zNear = kNear;
    camera.viewportWidth = float(kResolution);
    camera.viewportHeight = float(kResolution);
    camera.viewRightWorld = float4(1.0f, 0.0f, 0.0f, 0.0f);
    camera.viewUpWorld = float4(0.0f, 1.0f, 0.0f, 0.0f);
    camera.viewForwardWorld = float4(0.0f, 0.0f, -1.0f, 0.0f);
    camera.viewZ = float4(0.0f, 0.0f, 1.0f, -kEye);
    camera.viewInverse = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, kEye, 1);
    // Row vectors. Orthographic: near at 0, far at 1 (XMMatrixOrthographicOffCenterRH). Perspective: near at 1, far at 0.
    const float m22 = kNear / (kFar - kNear);
    const float m32 = kNear * kFar / (kFar - kNear);
    if (ortho)
    {
        camera.projectionInverse = float4x4(kHalfWidth, 0, 0, 0, 0, kHalfWidth, 0, 0, 0, 0, kNear - kFar, 0, 0, 0, -kNear, 1);
    }
    else
    {
        camera.projectionInverse = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.0f / m32, 0, 0, -1, m22 / m32);
    }
    return camera;
}

// The trace result and the depth's bits.
uint2 TestTrace(bool ortho, float2 cubeCentre, float2 aimedAt)
{
    const float voxelWidth = 10.0f;
    const ClodCullingCamera camera = TestCamera(ortho);
    ClodInstanceTransform objectData = (ClodInstanceTransform)0;
    const float4x4 identity = float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    objectData.model = identity;
    objectData.prevModel = identity;
    objectData.modelInverse = identity;

    VoxelRasterVoxelSetup voxelSetup;
    voxelSetup.aabbMin = float3(cubeCentre - 2.0f * voxelWidth, -2.0f * voxelWidth);
    voxelSetup.cubeObjectWidth = voxelWidth * 4.0f;
    voxelSetup.invVoxelWidth = rcp(voxelWidth);

    const float topDepth = kEye - 2.0f * voxelWidth;
    const float2 ndc = ortho ? aimedAt / kHalfWidth : aimedAt / topDepth;
    const uint2 pixel = uint2(float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f) * float(kResolution));

    const VoxelRasterRigidSetup rigidSetup = VoxelRasterBuildRigidSetup(voxelWidth, objectData, camera);
    const VoxelRasterRayProjectionSetup projectionSetup = VoxelRasterBuildRayProjectionSetup(camera.projectionInverse);
    const float3 rayOriginCube = VoxelRasterRayOriginCubeFromCoord(0u, rigidSetup.cameraOriginLocal, voxelSetup);
    float linearDepth = 0.0f;
    const uint result = VoxelRasterTracePixel(pixel, (1.0f / float(kResolution)).xx, projectionSetup, rigidSetup.viewToLocalX,
        rigidSetup.viewToLocalY, rigidSetup.viewToLocalZ, rayOriginCube, voxelWidth, uint2(0xFFFFFFFFu, 0xFFFFFFFFu),
        rigidSetup.rayOriginViewZ, rigidSetup.localViewZ.xyz, linearDepth);
    return uint2(result, asuint(linearDepth));
}

[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint2> results = ResourceDescriptorHeap[TEST_RESULTS];
    results[0] = TestTrace(false, float2(500.0f, 300.0f), float2(500.0f, 300.0f));
    results[1] = TestTrace(true, float2(0.0f, 0.0f), float2(0.0f, 0.0f));
    results[2] = TestTrace(true, float2(0.0f, 0.0f), float2(-700.0f, 600.0f));
    results[3] = TestTrace(true, float2(500.0f, 300.0f), float2(500.0f, 300.0f));
}
)";

int Run() {
	const std::string raster = ReadText(VOXEL_RASTER_SHADER);
	std::string text = ReadText(CLOD_SCENE_TYPES);
	text += "\n#define CLOD_MAX_DDA_STEPS 16u\n#define PSO_SKINNED 0\n#define CLOD_VOXEL_RASTER_FAST_SPHERE_PROJECT 0\n";
	text += "#define TEST_RESULTS " + std::to_string(Gpu::Uav(0)) + "u\n";
	text += Block(ReadText(CLOD_STRUCTS), "uint3 CLodVoxelDecodeCubeCoord(");
	for (const char* name : { "HIT", "DDA_MISS", "NON_POSITIVE_DEPTH" }) {
		text += Line(raster, std::string("static const uint VOXEL_RASTER_TRACE_") + name + " ");
	}
	for (const char* head : { "bool VoxelMaskTest(", "bool RaycastVoxelCubeDDA(", "struct VoxelRasterVoxelSetup",
			 "struct VoxelRasterRayProjectionSetup", "float3 VoxelRasterRayOriginCubeFromCoord(", "struct VoxelRasterRigidSetup",
			 "float4 VoxelRasterViewToLocalX(", "float4 VoxelRasterViewToLocalY(", "float4 VoxelRasterViewToLocalZ(", "float3 VoxelRasterTransformViewVectorToLocal(",
			 "VoxelRasterRayProjectionSetup VoxelRasterBuildRayProjectionSetup(", "uint VoxelRasterTracePixel(",
			 "VoxelRasterRigidSetup VoxelRasterBuildRigidSetup(" }) {
		text += Block(raster, head);
	}
	Gpu gpu;
	const auto pipeline = gpu.Compile("Review6VsmVoxelOrthoTrace", "CSMain", text + kKernel, {});
	gpu.MakeWords(0, 8u, 2u);
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto results = gpu.Read(0);

	constexpr float kDepth = 4980.0f;
	const auto hits = [&](size_t i) { return results[2 * i] == 0u && std::fabs(std::bit_cast<float>(results[2 * i + 1]) - kDepth) < 1.0f; };
	const auto depth = [&](size_t i) { return std::bit_cast<float>(results[2 * i + 1]); };
	if (!hits(0) || !hits(1) || results[4] != 1u) {
		std::printf("CONTROL broken: perspective result %u depth %.2f, centred orthographic result %u depth %.2f (expected 0 and %.2f), "
					"empty pixel result %u (expected 1)\n",
			results[0], depth(0), results[2], depth(1), kDepth, results[4]);
		return 2;
	}
	std::printf("CONTROL ok: the perspective view and the centred orthographic cube hit at %.2f and %.2f\n", depth(0), depth(1));
	if (!hits(3)) {
		std::printf("BUG vsm-1: expected the pixel over the cube at (500, 300) of an orthographic view to hit (result 0) at depth %.2f, "
					"got result %u, depth %.2f\n",
			kDepth, results[6], depth(3));
		return 1;
	}
	std::printf("vsm-1 ok\n");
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
