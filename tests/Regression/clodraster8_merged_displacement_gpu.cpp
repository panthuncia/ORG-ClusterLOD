// clodraster-F3. Merged roots (one draw, a material per cluster) of which some materials displace: one root whose first material is flat
// and later ones displace, and the reverse. Each cluster has to be displaced, and left to raster by ray tracing, as its own material says,
// and the root's culling bound has to hold the largest displacement among its materials.
// The kernel is production text: the material of reyesClassify.hlsl, the per-cluster test of clodClusterCull.hlsli,
// CLodDrawIsRayTracingCovered and the palette helpers. Stand-ins: a slot's raster material is the slot, and a table
// gives its displacement. Behind each palette is the record the host keeps for the root's bound (MeshManager::AcquireMaterialPaletteRows).
// Controls: an ordinary flat and an ordinary displaced mesh, and a merged root without displacement.
// With BrPaletteDisplacement.h, the choice of that bound is checked too (CPU).
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "clodculling_shader_text.h"
#include "vsm6_shader_text.h"
#if __has_include("Integrations/Materials/Programs/BrPaletteDisplacement.h")
#include "Integrations/Materials/Programs/BrPaletteDisplacement.h"
#define HAS_PALETTE_DISPLACEMENT 1
#endif

namespace {

using namespace limits_test;

struct Case {
	const char* name;
	uint32_t mesh, paletteIndex; // of kMeshes below
	float displacement;			 // the cluster's own material's
	float bound;				 // the largest among the mesh's
	bool control;
};

constexpr Case kCases[] = {
	{ "ordinary flat mesh", 0, 0, 0.0f, 0.0f, true },
	{ "ordinary displaced mesh", 1, 0, 0.5f, 0.5f, true },
	{ "flat root, cluster 0", 4, 0, 0.0f, 0.0f, true },
	{ "flat root, cluster 1", 4, 1, 0.0f, 0.0f, true },
	{ "root with a flat first material, flat cluster", 2, 0, 0.0f, 2.0f, false },
	{ "root with a flat first material, displaced cluster", 2, 1, 0.5f, 2.0f, false },
	{ "root with a flat first material, most displaced cluster", 2, 2, 2.0f, 2.0f, false },
	{ "root with a displaced first material, displaced cluster", 3, 0, 0.5f, 2.0f, false },
	{ "root with a displaced first material, most displaced cluster", 3, 1, 2.0f, 2.0f, false },
	{ "root with a displaced first material, flat cluster", 3, 2, 0.0f, 2.0f, false },
};
constexpr uint32_t kCaseCount = static_cast<uint32_t>(std::size(kCases));

const char* const kScene = R"(
struct CLodMeshMetadata { uint vertexFlags; };
struct ClodHostDisplacementMaterial { float magnitude; };
#define VERTEX_SKINNED 1u
#define CLOD_REYES_CLASSIFY_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX 0
// Slots: a flat and a displaced mesh, then three roots' palettes, each with its bound's record behind it.
static const float kDisplacement[14] = { 0.0f, 0.5f,  0.0f, 0.5f, 2.0f, 2.0f,  0.5f, 2.0f, 0.0f, 2.0f,  0.0f, 0.0f, 0.0f, 0.0f };
static const uint2 kMeshes[5] = { uint2(0u, 1u), uint2(1u, 1u), uint2(2u, 3u), uint2(6u, 3u), uint2(10u, 2u) }; // slot base and count
ClodMeshTemplate ClodLoadMeshTemplateForDraw(uint draw)
{
    ClodMeshTemplate mesh = (ClodMeshTemplate)0;
    mesh.materialSlotBase = kMeshes[draw].x;
    mesh.materialSlotCount = kMeshes[draw].y;
    return mesh;
}
CLodMeshMetadata CLodLoadDrawMeshMetadataForDraw(uint draw) { return (CLodMeshMetadata)0; }
uint ClodLoadMeshMetadataIndexForDraw(uint draw) { return 0u; }
bool CLodMeshPoseTraceable(CLodMeshMetadata metadata) { return true; }
bool CLodMeshAssemblyTraceable(CLodMeshMetadata metadata) { return true; }
uint ClodHostRasterMaterial(uint slot) { return slot; }
ClodHostDisplacementMaterial ClodHostLoadDisplacementMaterial(uint material)
{
    ClodHostDisplacementMaterial displacement = { kDisplacement[material] };
    return displacement;
}
bool ClodHostDisplacementEnabled(ClodHostDisplacementMaterial material) { return material.magnitude > 0.0f; }
float ClodHostDisplacementMagnitude(ClodHostDisplacementMaterial material) { return material.magnitude; }
bool ClodHostHasMeaningfulDisplacement(uint material) { return kDisplacement[material] > 0.0f; }
)";

// Result words per case: the displacement classify gives the cluster, whether it calls it displaced, the draw's bound, whether culling
// sends it to Reyes, whether rays draw it.
constexpr uint32_t kWords = 5;

std::string Kernel() {
	const std::string culling = clodcull_test::CullingText();
	const std::string types = ReadText(SCENE_TYPES);
	const std::string palette = ReadText(MATERIAL_PALETTE);
	const std::string drawMesh = ReadText(DRAW_MESH);

	std::string text = vsm_review::Block(types, "struct ClodBoundingSphere") + vsm_review::Block(types, "struct ClodMeshTemplate") + kScene;
	text += vsm_review::Block(palette, "bool CLodTemplateHasPalette(") + vsm_review::Block(palette, "uint CLodResolveMaterialSlot(");
	// The first is the code's before clusters had their own displacement, the others today's.
	for (const char* head : { "uint CLodTemplateMeshRasterMaterial(", "uint CLodTemplateDisplacementMaterial(", "uint CLodClusterRasterMaterial(" }) {
		if (drawMesh.find(head) != std::string::npos) text += vsm_review::Block(drawMesh, head);
	}
	// Culling reads the bound from the template, where the host puts the one of this record (BrTemplateDisplacement.h). It read the
	// record itself before.
	const std::string bound = "float CLodDisplacementBound(";
	text += culling.find(bound) != std::string::npos
		? vsm_review::Block(culling, bound)
		: bound + "ClodMeshTemplate meshTemplate)\n{\n"
				  "    return ClodHostDisplacementMagnitude(ClodHostLoadDisplacementMaterial(CLodTemplateDisplacementMaterial(meshTemplate)));\n}\n";
	text += vsm_review::Block(ReadText(COVERAGE), "bool CLodDrawIsRayTracingCovered(");

	text += "CLodMeshMetadata CLodLoadMeshMetadata(uint index)\n{\n"
			"    StructuredBuffer<CLodMeshMetadata> rows = ResourceDescriptorHeap[2];\n    return rows[index];\n}\n"
			"void Classify(uint instanceID, uint clusterIndex, out float displacement, out bool displaced)\n{\n    " +
		Between(ReadText(REYES_CLASSIFY), "const ClodMeshTemplate meshInstance =", "bool fullyBeyondReyesCutoff") +
		"    displacement = ClodHostDisplacementMagnitude(ClodHostLoadDisplacementMaterial(materialIndex));\n"
		"    displaced = hasMeaningfulDisplacement && displacementEnabled;\n}\n";

	const std::string clusterTest = "if (reyesDisplacementCandidate)";
	text += "struct TestRecord { uint drawRecordIndex; };\n"
			"bool CulledToReyes(TestRecord b, uint clusterPaletteIndex)\n{\n"
			"    const ClodMeshTemplate instanceData = ClodLoadMeshTemplateForDraw(b.drawRecordIndex);\n"
			"    bool reyesDisplacementCandidate;\n    " +
		vsm_review::Line(culling, "reyesDisplacementCandidate = ClodHostHasMeaningfulDisplacement(") +
		"    bool meshletNeedsReyesDisplacement = reyesDisplacementCandidate;\n";
	if (culling.find(clusterTest) != std::string::npos) {
		text += "    if (CLodTemplateHasPalette(instanceData))\n    {\n" + vsm_review::Block(culling, clusterTest) + "    }\n";
	}
	text += "    return meshletNeedsReyesDisplacement;\n}\n";

	// Rays draw a covered draw's clusters, but for the displaced ones where culling tells them apart.
	text += std::string("#define CLUSTER_COVERAGE ") + (culling.find("survives && !clusterDisplaces") != std::string::npos ? "1\n" : "0\n");
	text += R"(
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    StructuredBuffer<uint2> sideBand = ResourceDescriptorHeap[0];
    StructuredBuffer<uint> meshes = ResourceDescriptorHeap[4];
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[7];
    const uint mesh = meshes[id.x];
    float displacement;
    bool displaced;
    Classify(mesh, id.x, displacement, displaced);
    const TestRecord record = { mesh };
    const bool toReyes = CulledToReyes(record, sideBand[id.x].y);
    const ClodMeshTemplate meshTemplate = ClodLoadMeshTemplateForDraw(mesh);
    bool traced = CLodDrawIsRayTracingCovered(meshTemplate, (CLodMeshMetadata)0);
#if CLUSTER_COVERAGE
    traced = traced && !toReyes;
#endif
    results[id.x * 5u + 0u] = asuint(displacement);
    results[id.x * 5u + 1u] = displaced ? 1u : 0u;
    results[id.x * 5u + 2u] = asuint(CLodDisplacementBound(meshTemplate));
    results[id.x * 5u + 3u] = toReyes ? 1u : 0u;
    results[id.x * 5u + 4u] = traced ? 1u : 0u;
}
)";
	return text;
}

#ifdef HAS_PALETTE_DISPLACEMENT
struct Entry {
	uint32_t displacementCase = 0;
	uint32_t instanceRow = 0;
	float bound = 0.0f;
};

// The bound the host publishes for a root: the largest scaled one of its live rows, in whatever order they come.
bool PaletteBounds() {
	using namespace br::render;
	const std::vector<Entry> entries = { {}, { 1, 10, 0.5f }, { 2, 20, 0.4f }, { 0, 30, 9.0f } }; // row 3 does not displace
	bool ok = true;
	const auto expect = [&](const char* what, const PaletteRowScales& rows, uint32_t instanceRow, float bound) {
		const Entry got = LargestDisplacement(std::span<const Entry>(entries), CanonicalPaletteRowScales(rows));
		if (got.instanceRow == instanceRow && std::abs(got.bound - bound) < 1e-5f) return;
		std::printf("%s: expected row %u with bound %.3f, got %u with %.3f\n", what, instanceRow, bound, got.instanceRow, got.bound);
		ok = false;
	};
	expect("largest first", { { 1, 1.0f }, { 2, 1.0f } }, 10, 0.5f);
	expect("largest last", { { 2, 1.0f }, { 1, 1.0f } }, 10, 0.5f);
	expect("scaled", { { 1, 1.0f }, { 2, 1.9f } }, 20, 0.8f); // 1.9 rounds up to 2
	expect("the row's largest scale", { { 1, 3.0f }, { 1, 1.0f } }, 10, 1.5f);
	expect("shrunk part", { { 1, 0.25f } }, 10, 0.5f);
	expect("no live row", { { 0, 1.0f }, { 3, 1.0f }, { 99, 1.0f } }, 0, 0.0f);
	if (CanonicalPaletteRowScales({ { 2, 1.9f }, { 1, 1.0f } }) != CanonicalPaletteRowScales({ { 1, 0.5f }, { 2, 2.0f }, { 2, 1.0f } })) {
		std::printf("equal sets of rows do not share a key\n");
		ok = false;
	}
	return ok;
}
#endif

int Run() {
	Gpu gpu;
	gpu.MakeWords(0, kCaseCount * 2u, 2u); // the visible clusters' side band
	gpu.MakeWords(1, 1);				   // mesh metadata
	gpu.MakeWords(2, kCaseCount);		   // each case's mesh
	gpu.MakeWords(3, kCaseCount * kWords);
	std::vector<uint32_t> sideBand, meshes;
	for (const Case& test : kCases) {
		sideBand.insert(sideBand.end(), { 0u, test.paletteIndex });
		meshes.push_back(test.mesh);
	}
	gpu.Write(0, sideBand);
	gpu.Write(1, { 0u });
	gpu.Write(2, meshes);
	const auto pipeline = gpu.Compile("clodraster_merged_displacement", "CSMain", Kernel(), {});
	gpu.Run(pipeline.Get(), {}, { kCaseCount, 1u, 1u });
	const std::vector<uint32_t> results = gpu.Read(3);

	bool controls = true, roots = true;
	for (uint32_t i = 0; i < kCaseCount; ++i) {
		const Case& test = kCases[i];
		const uint32_t* const got = results.data() + size_t{ i } * kWords;
		const float displacement = std::bit_cast<float>(got[0]), bound = std::bit_cast<float>(got[2]);
		const uint32_t displaced = test.displacement > 0.0f ? 1u : 0u;
		if (displacement == test.displacement && got[1] == displaced && bound == test.bound && got[3] == displaced && got[4] == 1u - displaced) continue;
		std::printf("%s: expected displacement %.2f, bound %.2f, to Reyes %u, traced %u; got %.2f, %.2f, %u (classify %u), %u\n", test.name,
			test.displacement, test.bound, displaced, 1u - displaced, displacement, bound, got[3], got[1], got[4]);
		(test.control ? controls : roots) = false;
	}
	if (!controls) {
		std::printf("CONTROL broken: a mesh whose clusters all agree is wrong\n");
		return 2;
	}
	std::printf("CONTROL ok: ordinary meshes and a flat root get their own material's displacement\n");
	if (!roots) {
		std::printf("BUG clodraster-F3: a merged root's first material decides the displacement of all its clusters\n");
		return 1;
	}
#ifdef HAS_PALETTE_DISPLACEMENT
	if (!PaletteBounds()) {
		std::printf("BUG clodraster-F3: a root's published bound is not the largest of its materials'\n");
		return 1;
	}
#endif
	std::printf("PASS\n");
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
