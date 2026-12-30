#pragma once
// The occlusion test of ClusterCullBody (clodClusterCull.hlsli), cut at run time, with stand-ins for what it reads from the scene.
// Shared by the clodcull_*_occlusion_gpu.cpp tests. Each supplies the depth test (OcclusionCullingPerspectiveTexture2D), the cluster's
// sphere and the material's displacement bound.
#include <string>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace clodcull_test {

using namespace limits_test;

inline const char* const kTypes = R"(
struct ClodCamera
{
    row_major float4x4 projection; row_major float4x4 prevView; row_major float4x4 prevUnjitteredProjection;
    uint depthResX; uint depthResY; uint numDepthMips; float2 UVScaleToNextPowerOf2;
};
struct ClodBoundingSphere { float4 sphere; };
struct ClodMeshTemplate { uint materialSlotBase; float displacementBound; };
struct TestCluster { uint viewId; uint drawRecordIndex; uint assemblyTransformIndex; uint directory; uint pageAddress; };
struct TestHeader { float4 bounds; };
struct TestDescriptor { float4 bounds; uint boneCount; };
struct TestDrawRecord { uint instanceTransformIndex; };
#define ClodHostCameras() ResourceDescriptorHeap[0]
#define WGTelemetryAdd(counter, value)
#define CLOD_WALK_RAYS_DONE 0x80000000u
static const bool g_clodRaysDone = false;
static bool g_depthIsCurrent = false;
bool CLodOcclusionDepthIsCurrent() { return g_depthIsCurrent; }
)";

// `kBoundsSphere`, `kPosedRadius` and `kDisplacementBound` are the test's. Kinds: 0 rigid, 1 skinned with posed bounds, 2 skinned over the
// bone limit, 3 rigid and displaced.
inline const char* const kScene = R"(
bool CLodWorkGraphOcclusionEnabled() { return true; }
TestDrawRecord ClodHostLoadDrawRecord(uint index) { TestDrawRecord record = { index }; return record; }
ClodMeshTemplate ClodLoadMeshTemplateForDraw(uint index) { ClodMeshTemplate mesh = { index, index == 3u ? kDisplacementBound : 0.0f }; return mesh; }
// Read before the templates carried the bound.
float CLodDisplacementBound(ClodMeshTemplate mesh) { return mesh.displacementBound; }
float4x4 ClodComposeAssemblyPrevModel(uint instance, uint assembly) { return float4x4(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1); }
float MaxAxisScale_RowVector(float4x4 m) { return 1.0f; }
float3 ToViewSpace(float3 position, float4x4 model, float4x4 view) { return position; }
void ReplayTryAppendMeshlet(uint a, uint b, uint c, uint d, uint e, uint f) {}
ClodBoundingSphere CLodComputePreviousMeshletBounds(TestDescriptor desc, uint pageHeader, uint slab, uint offset, uint slot,
    uint assembly)
{
    ClodBoundingSphere bounds = { desc.bounds };
    if (desc.boneCount != 0u) bounds.sphere.w = kPosedRadius;
    return bounds;
}

uint Survives(uint kind, bool depthIsCurrent)
{
    g_depthIsCurrent = depthIsCurrent;
    const bool skinnedMesh = kind == 1u || kind == 2u;
    const uint meshletBoundsClassification = kind == 1u ? CLOD_MESHLET_BOUNDS_SKINNED_LIVE
        : kind == 2u ? CLOD_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACK : CLOD_MESHLET_BOUNDS_STATIC;
    const bool meshletNeedsReyesDisplacement = kind == 3u;
    TestCluster b = { 0u, kind, 0u, 0u, 1u };
    TestHeader clusterCullHeader = { kBoundsSphere };
    TestDescriptor desc = { kBoundsSphere, kind == 1u ? 4u : 0u };
    const float3 meshletCenterViewSpace = kBoundsSphere.xyz;
    const float meshletRadiusWorld = kind == 1u ? kPosedRadius : kBoundsSphere.w;
    const float cullUniformScale = 1.0f;
    const uint depthMapDescriptorIndex = 1u;
    const uint2 depthRes = uint2(256u, 256u);
    const uint numDepthMips = 9u;
    const float2 hzbUVScale = float2(1.0f, 1.0f);
    const uint pageHeader = 0u, pageSlabDesc = 0u, pageSlabOff = 0u, meshVertexFlags = 0u, skinningInstanceSlot = 0u;
    const uint clodMeshMetadata = 0u, localMeshlet = 0u;
    bool survives = true;
)";

// The text from `first` up to the end of the conditional block that it is in, with the blocks inside it.
inline std::string RestOfBlock(const std::string& source, const std::string& first) {
	const size_t begin = source.find(first);
	Require(begin != std::string::npos, "the shader has no \"" + first + "\"");
	int depth = 0;
	for (size_t at = begin; at < source.size(); at = source.find('\n', at) + 1) {
		const size_t text = source.find_first_not_of(" \t", at);
		if (text != std::string::npos && source.compare(text, 3, "#if") == 0) ++depth;
		if (text != std::string::npos && source.compare(text, 6, "#endif") == 0 && depth-- == 0) return source.substr(begin, at - begin);
		if (source.find('\n', at) == std::string::npos) break;
	}
	throw std::runtime_error("the block of \"" + first + "\" does not end");
}

// The classes, the types, `before` (the test's constants and depth test) and the kernel up to its results.
inline std::string ClusterOcclusion(const std::string& culling, const std::string& before) {
	std::string text;
	for (const char* name : { "STATIC", "SKINNED_LIVE", "SKINNED_INVALID_SLOT_FALLBACK", "SKINNED_NO_VALID_BONE_FALLBACK" }) {
		text += vsm_review::Line(culling, std::string("static const uint CLOD_MESHLET_BOUNDS_") + name + " =");
	}
	// Absent before clusters without posed bounds were exempted.
	const std::string holdsPose = "bool CLodMeshletBoundsHoldPose(";
	if (culling.find(holdsPose) != std::string::npos) text += vsm_review::Block(culling, holdsPose);
	text += kTypes + before + kScene;
	// The displacement the cluster's tests share. Absent while each read its own.
	const std::string reach = "const float meshletDisplacement =";
	if (culling.find(reach) != std::string::npos) {
		text += "    const float displacementBound = ClodLoadMeshTemplateForDraw(kind).displacementBound;\n    " + vsm_review::Line(culling, reach);
	}
	text += RestOfBlock(culling, "if (survives && CLodWorkGraphOcclusionEnabled()");
	return text + "\n    return survives ? 1u : 0u;\n}\n";
}

} // namespace clodcull_test
