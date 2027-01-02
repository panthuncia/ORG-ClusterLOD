// The lengths of culling's lists (CLodListDemand.h): never shorter than the visible list, grown from what a frame wanted, never past the
// limit, and packed as computeCulling.hlsl reads them. CPU only. Returns 0 pass, 1 bug.
#include <array>
#include <cstdint>
#include <cstdio>

#include <ORGClusterLOD/Runtime/CLodListDemand.h>

using namespace org::clod;

int main() {
	int failures = 0;
	const auto expect = [&](bool held, const char* what) {
		if (!held) { std::printf("FAILED: %s\n", what); ++failures; }
	};
	constexpr uint32_t kUnit = CLOD_LIST_CAPACITY_UNIT;
	constexpr uint32_t kVisible = 10u * kUnit + 1u;
	std::array<uint32_t, CLOD_LIST_DEMAND_WORDS> words{};
	auto& leaves = words[CLOD_LIST_VIEW_CAMERA * CLOD_LIST_DEMAND_STRIDE + CLOD_LIST_LEAVES];

	leaves = 40u * kUnit;
	CLodObserveListDemand(words);
	expect(CLodListCapacityRevision() == 0u, "a list no graph has does not grow");

	const CLodListCapacities first = CLodListCapacitiesFor(CLOD_LIST_VIEW_CAMERA, kVisible);
	for (uint32_t list = 0u; list < CLOD_LIST_KINDS; ++list)
		expect(first.of[list] == (list == CLOD_LIST_VOXEL_LEAVES ? 1u : 11u) * kUnit, "a list holds the visible list, in whole units; that of voxel leaves one unit");

	leaves = 11u * kUnit;
	CLodObserveListDemand(words);
	expect(CLodListCapacityRevision() == 0u, "a list that just holds a frame stays");

	leaves = 20u * kUnit;
	CLodObserveListDemand(words);
	expect(CLodListCapacityRevision() == 1u, "a list that was too short asks for a graph");
	const CLodListCapacities grown = CLodListCapacitiesFor(CLOD_LIST_VIEW_CAMERA, kVisible);
	expect(grown.of[CLOD_LIST_LEAVES] == 30u * kUnit, "it grows to what was wanted and half again");
	expect(grown.of[CLOD_LIST_NODES] == 11u * kUnit && grown.of[CLOD_LIST_RUNS] == 11u * kUnit, "the other lists stay");
	expect(CLodListCapacitiesFor(CLOD_LIST_VIEW_SHADOW, kVisible).of[CLOD_LIST_LEAVES] == 11u * kUnit, "the other views stay");
	const auto unpacked = [&](uint32_t list) { return ((grown.Packed() >> (list * CLOD_LIST_CAPACITY_BITS)) & ((1u << CLOD_LIST_CAPACITY_BITS) - 1u)) * kUnit; };
	for (uint32_t list = 0u; list < CLOD_LIST_KINDS; ++list) expect(unpacked(list) == grown.of[list], "the shader reads the same length");

	auto& voxelLeaves = words[CLOD_LIST_VIEW_SHADOW * CLOD_LIST_DEMAND_STRIDE + CLOD_LIST_VOXEL_LEAVES];
	voxelLeaves = kUnit;
	CLodObserveListDemand(words);
	expect(CLodListCapacityRevision() == 1u, "a list of voxel leaves that is just full stays");
	voxelLeaves = kUnit + 1u;
	CLodObserveListDemand(words);
	expect(CLodListCapacityRevision() == 2u && CLodListCapacitiesFor(CLOD_LIST_VIEW_SHADOW, kVisible).of[CLOD_LIST_VOXEL_LEAVES] == 2u * kUnit,
		"the list of voxel leaves grows like the others");

	leaves = 0xFFFFFFFFu;
	CLodObserveListDemand(words);
	expect(CLodListCapacitiesFor(CLOD_LIST_VIEW_CAMERA, kVisible).of[CLOD_LIST_LEAVES] == kCLodListLimit, "it ends at the limit");
	const uint64_t atLimit = CLodListCapacityRevision();
	CLodObserveListDemand(words);
	expect(CLodListCapacityRevision() == atLimit, "at the limit no more graphs are asked for");

	std::printf("%d failures\n", failures);
	return failures ? 1 : 0;
}
