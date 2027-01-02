#include <ORGClusterLOD/Runtime/CLodListDemand.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>

#include <spdlog/spdlog.h>

#include <ORGModuleServices/ElasticCapacity.h>

namespace org::clod {

namespace {

constexpr uint32_t kUnit = CLOD_LIST_CAPACITY_UNIT;
constexpr uint32_t kHeadroomPercent = 50u;
constexpr auto kShrink = org::services::ShrinkPolicy::WhenBelow(25u, std::chrono::seconds(10), 60u);

static_assert(kCLodListLimit / kUnit < (1u << CLOD_LIST_CAPACITY_BITS));

constexpr uint32_t WholeUnits(uint64_t entries)
{
    return static_cast<uint32_t>(std::min<uint64_t>((entries + kUnit - 1u) / kUnit * kUnit, kCLodListLimit));
}

struct List {
    uint32_t least = 0u; // 0: no graph has it yet
    org::services::ElasticCapacity<uint32_t> capacity;
    bool atLimit = false; // said so
};

std::mutex g_mutex;
std::array<std::array<List, CLOD_LIST_KINDS>, CLOD_LIST_VIEWS> g_lists;
std::atomic<uint64_t> g_revision{0u};

constexpr std::array<const char*, CLOD_LIST_VIEWS> kViewNames{"camera", "shadow", "ray tracing"};
constexpr std::array<const char*, CLOD_LIST_KINDS> kListNames{"nodes", "leaves", "cluster runs", "deforming voxel leaves"};

// What a list that is too short does to the picture.
constexpr const char* Without(uint32_t kind)
{
    return kind == CLOD_LIST_VOXEL_LEAVES ? "The rest are drawn without the tests by their bones" : "Geometry is missing, near things first";
}

}

CLodListCapacities CLodListCapacitiesFor(uint32_t view, uint32_t visibleClusters)
{
    std::scoped_lock lock(g_mutex);
    CLodListCapacities result;
    for (uint32_t kind = 0u; kind < CLOD_LIST_KINDS; ++kind) {
        List& list = g_lists[view][kind];
        // A leaf of voxels has many clusters, so their list starts short.
        list.least = kind == CLOD_LIST_VOXEL_LEAVES ? kUnit : WholeUnits(std::max(visibleClusters, 1u));
        list.capacity.value = std::max(list.capacity.value, list.least);
        result.of[kind] = list.capacity.value;
    }
    return result;
}

void CLodObserveListDemand(std::span<const uint32_t> words)
{
    if (words.size() < CLOD_LIST_DEMAND_WORDS) return;
    std::scoped_lock lock(g_mutex);
    bool changed = false;
    for (uint32_t view = 0u; view < CLOD_LIST_VIEWS; ++view) {
        const uint32_t dropped = words[view * CLOD_LIST_DEMAND_STRIDE + CLOD_LIST_DROPPED];
        for (uint32_t kind = 0u; kind < CLOD_LIST_KINDS; ++kind) {
            List& list = g_lists[view][kind];
            if (list.least == 0u) continue;
            const uint32_t wanted = words[view * CLOD_LIST_DEMAND_STRIDE + kind];
            const uint32_t before = list.capacity.value;
            if (wanted > before && before >= kCLodListLimit) {
                if (!list.atLimit) {
                    spdlog::warn("CLod culling: the {} view wants {} {}, more than the limit of {}. {} ({} entries missing in that frame).",
                        kViewNames[view], wanted, kListNames[kind], kCLodListLimit, Without(kind), dropped);
                }
                list.atLimit = true;
                continue;
            }
            // No need past the limit is asked for, and the headroom's end is cut to it.
            uint64_t held = before;
            const bool moved = org::services::FitCapacity(held, list.capacity.window, std::min(wanted, kCLodListLimit),
                org::services::GrowthPolicy::Headroom(kHeadroomPercent, list.least), kShrink);
            const uint32_t after = std::max(WholeUnits(held), list.least);
            if (!moved || after == before) continue;
            list.capacity.value = after;
            changed = true;
            if (after > before) {
                spdlog::warn("CLod culling: the {} view wants {} {} and has places for {}. {} until the next graph build ({} entries missing in that frame), which has {}.",
                    kViewNames[view], wanted, kListNames[kind], before, Without(kind), dropped, after);
            } else {
                spdlog::info("CLod culling: the {} view's list of {} goes back from {} to {} places.", kViewNames[view], kListNames[kind], before, after);
                list.atLimit = false;
            }
        }
    }
    if (changed) g_revision.fetch_add(1u, std::memory_order_acq_rel);
}

uint64_t CLodListCapacityRevision()
{
    return g_revision.load(std::memory_order_acquire);
}

} // namespace org::clod
