// Which clusters of a skinned mesh rays draw, and which raster keeps when rays draw the rest. An asset is one mesh for all its parts, so
// one part that plays an animation must not take the still ones out of the path traced picture, nor out of the rays beside raster.
//   A mesh with clips: the path tracer draws all of it, as nothing else would. Beside raster, rays draw its clusters without bones and
//   raster the others, each cluster once.
//   A mesh with trees in the wind beside a skeleton with clips: raster keeps the clusters that the clips pose, rays draw the trees.
//   Controls: a rigid mesh and one in the wind are drawn by rays, a mesh posed from outside by raster alone.
// The kernel is production text: clodRayTracingCoverage.hlsli's functions and the per-cluster test of clodClusterCull.hlsli.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <ORGClusterLOD/CLodVertexFormat.h>

#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "clodculling_shader_text.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

constexpr uint32_t kSkinned = org::clod::kVertexSkinned, kClips = kSkinned | org::clod::kVertexPosedByClips;

struct Case {
	const char* name;
	uint32_t vertexFlags, animated, leavesRest; // leavesRest: of the cluster's skeleton
	uint32_t pathTraced, traced, rastered; // the last two of the view with rays beside raster
	bool control;
};
constexpr Case kCases[] = {
	{ "rigid mesh", 0u, 0u, 0u, 1u, 1u, 0u, true },
	{ "tree in the wind, cluster with bones", kSkinned | org::clod::kVertexTracedAtRest, 1u, 0u, 1u, 1u, 0u, true },
	{ "mesh posed from outside, cluster with bones", kSkinned, 1u, 1u, 0u, 0u, 1u, true },
	{ "mesh posed from outside, cluster without", kSkinned, 0u, 0u, 0u, 0u, 1u, true },
	{ "mesh with clips, cluster without bones", kClips, 0u, 0u, 1u, 1u, 0u, false },
	{ "mesh with clips, cluster with bones", kClips, 1u, 1u, 1u, 0u, 1u, false },
	{ "mesh with clips and trees, cluster of a tree", kClips, 1u, 0u, 1u, 1u, 0u, false },
};
constexpr uint32_t kCaseCount = static_cast<uint32_t>(std::size(kCases));

const char* const kScene = R"(
struct CLodMeshMetadata { uint vertexFlags; };
struct ClodMeshTemplate { uint pad; };
bool CLodTemplateHasPalette(ClodMeshTemplate mesh) { return false; }
uint CLodTemplateDisplacementMaterial(ClodMeshTemplate mesh) { return 0u; }
bool ClodHostHasMeaningfulDisplacement(uint material) { return false; }
bool ClodHostSkinningRowLeavesRest(uint row) { return row != 0u; }
)";

const char* const kMain = R"(
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint3> cases = ResourceDescriptorHeap[0];
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[3];
    const CLodMeshMetadata metadata = { cases[id.x].x };
    const ClodMeshTemplate mesh = (ClodMeshTemplate)0;
    const bool covered = CLodDrawIsRayTracingCovered(mesh, metadata);
    const bool keeps = RasterKeeps(cases[id.x].x, cases[id.x].y != 0u, cases[id.x].z);
    results[id.x * 3u + 0u] = CLodDrawIsPathTraced(metadata) ? 1u : 0u;
    results[id.x * 3u + 1u] = covered && !keeps ? 1u : 0u;
    // Raster leaves a covered draw out whole unless it is mixed.
    results[id.x * 3u + 2u] = !covered || (CLodDrawMixesRayTracingCoverage(mesh, metadata) && keeps) ? 1u : 0u;
}
)";

std::string Kernel() {
	const std::string culling = clodcull_test::CullingText(), coverage = ReadText(COVERAGE);
	std::string text = ReadText(VERTEX_FLAGS) + kScene;
	const bool perCluster = coverage.find("bool CLodMeshPosedByClips(") != std::string::npos;
	for (const char* head : { "bool CLodMeshAssemblyTraceable(", "bool CLodMeshPoseTraceable(", "bool CLodMeshPosedByClips(", "bool CLodClusterPosedByClips(",
			 "bool CLodDrawIsRayTracingCovered(", "bool CLodDrawMixesRayTracingCoverage(", "bool CLodDrawIsPathTraced(" }) {
		// Before clusters were told apart by their bones there was no such test.
		if (!perCluster && (std::string(head).find("Clips") != std::string::npos || std::string(head).find("Mixes") != std::string::npos)) continue;
		text += vsm_review::Block(coverage, head);
	}
	if (!perCluster) text += "bool CLodDrawMixesRayTracingCoverage(ClodMeshTemplate mesh, CLodMeshMetadata metadata) { return false; }\n";
	text += "bool RasterKeeps(uint meshVertexFlags, bool animatedCluster, uint clusterSkinningRow)\n{\n    const bool clusterDisplaces = false;\n";
	text += perCluster ? vsm_review::Line(culling, "const bool rasterKeeps =") : "    const bool rasterKeeps = clusterDisplaces;\n";
	return text + "    return rasterKeeps;\n}\n" + kMain;
}

int Run() {
	Gpu gpu;
	gpu.MakeWords(0, kCaseCount * 3u, 3u);
	gpu.MakeWords(1, kCaseCount * 3u);
	std::vector<uint32_t> cases;
	for (const Case& test : kCases) cases.insert(cases.end(), { test.vertexFlags, test.animated, test.leavesRest });
	gpu.Write(0, cases);
	const auto pipeline = gpu.Compile("motion_rays_of_posed_meshes", "CSMain", Kernel(), {});
	gpu.Run(pipeline.Get(), {}, { kCaseCount, 1u, 1u });
	const std::vector<uint32_t> results = gpu.Read(1);
	bool controls = true, clips = true;
	for (uint32_t i = 0; i < kCaseCount; ++i) {
		const Case& test = kCases[i];
		const uint32_t* const got = results.data() + size_t{ i } * 3u;
		if (got[0] == test.pathTraced && got[1] == test.traced && got[2] == test.rastered) continue;
		std::printf("%s: expected path traced %u, by rays beside raster %u, by raster %u; got %u, %u, %u\n", test.name, test.pathTraced, test.traced,
			test.rastered, got[0], got[1], got[2]);
		(test.control ? controls : clips) = false;
	}
	if (!controls) {
		std::printf("CONTROL broken\n");
		return 2;
	}
	std::printf(clips ? "PASS\n" : "BUG motion-rays: a mesh that plays an animation is missing from a picture, or drawn twice\n");
	return clips ? 0 : 1;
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
