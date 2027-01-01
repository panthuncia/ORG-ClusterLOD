#include <ORGClusterLOD/Runtime/CLodVoxelRasterGuard.h>

#include <chrono>
#include <mutex>
#include <optional>

#include <spdlog/spdlog.h>

#include <ORGClusterLOD/RootConstants/clodRasterizationRootConstants.h>

namespace org::clod {

namespace {

constexpr auto kWarnEvery = std::chrono::seconds(10);

std::mutex g_mutex;
CLodVoxelRasterGuardCounts g_totals, g_reported;
std::optional<std::chrono::steady_clock::time_point> g_warned;

}

void CLodObserveVoxelRasterGuard(std::span<const uint32_t> words)
{
    if (words.size() < CLOD_VOXEL_GUARD_WORDS) return;
    std::scoped_lock lock(g_mutex);
    if (g_totals.split == 0u && words[CLOD_VOXEL_GUARD_SPLIT] != 0u) {
        spdlog::info("CLod voxel raster: the first frame with cubes drawn in tiles, {} of them", words[CLOD_VOXEL_GUARD_SPLIT]);
    }
    g_totals.rejected += words[CLOD_VOXEL_GUARD_REJECTED];
    g_totals.cut += words[CLOD_VOXEL_GUARD_CUT];
    g_totals.split += words[CLOD_VOXEL_GUARD_SPLIT];
    const uint64_t rejected = g_totals.rejected - g_reported.rejected, cut = g_totals.cut - g_reported.cut;
    const auto now = std::chrono::steady_clock::now();
    if ((rejected == 0u && cut == 0u) || (g_warned && now - *g_warned < kWarnEvery)) return;
    g_warned = now;
    g_reported = g_totals;
    if (rejected != 0u) {
        spdlog::warn("CLod voxel raster: {} cubes were not drawn, for their place is not a number, is infinite or has no volume. A bone matrix, a transform or a page is bad.",
            rejected);
    }
    if (cut != 0u) {
        spdlog::warn("CLod voxel raster: {} cubes lost pixels, for a pass had more than {} tiles of large cubes. Many cubes are around the camera, or their data is bad.",
            cut, CLOD_VOXEL_RASTER_TILE_CAPACITY);
    }
}

CLodVoxelRasterGuardCounts CLodVoxelRasterGuardTotals()
{
    std::scoped_lock lock(g_mutex);
    return g_totals;
}

} // namespace org::clod
