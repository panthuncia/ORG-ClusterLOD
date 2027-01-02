#pragma once

#include <array>
#include <cstdint>
#include <span>

#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>

namespace org::clod {

// How long compute culling's lists of nodes, leaves, cluster runs and deforming voxel leaves are (computeCulling.hlsl). What finds no place
// in one is missing on the screen, and that is near things first: they are deepest in the hierarchies, so they are listed last. Only a voxel
// leaf without a place is drawn all the same, without the tests by its bones.
//
// The GPU counts what each frame wanted, and the streaming readback brings it. A list that was too short grows to that and half again, up
// to kCLodListLimit, and goes back when a quarter was enough for 10 seconds. It is never shorter than the visible list, that
// of voxel leaves than one unit. A new length is
// used from the next graph build: the host asks for one when the revision changes.
struct CLodListCapacities {
    std::array<uint32_t, CLOD_LIST_KINDS> of{}; // by CLOD_LIST_NODES, _LEAVES, _RUNS, _VOXEL_LEAVES: whole CLOD_LIST_CAPACITY_UNITs

    [[nodiscard]] constexpr uint32_t Packed() const
    {
        uint32_t packed = 0u;
        for (uint32_t list = 0u; list < CLOD_LIST_KINDS; ++list) packed |= (of[list] / CLOD_LIST_CAPACITY_UNIT) << (list * CLOD_LIST_CAPACITY_BITS);
        return packed;
    }
};

inline constexpr uint32_t kCLodListLimit = 255u * CLOD_LIST_CAPACITY_UNIT; // 16.7 million: 192 MiB of nodes or leaves, 320 of runs

// For a graph build: the lengths for a CLOD_LIST_VIEW_*, of at least visibleClusters each.
CLodListCapacities CLodListCapacitiesFor(uint32_t view, uint32_t visibleClusters);

// The CLOD_LIST_DEMAND_WORDS words of a frame, from the streaming service's thread.
void CLodObserveListDemand(std::span<const uint32_t> words);

// Changes when the lists of the next graph build are of another length. Any thread.
uint64_t CLodListCapacityRevision();

} // namespace org::clod
