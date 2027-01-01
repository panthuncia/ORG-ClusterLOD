#include <ORGClusterLOD/Runtime/CLodVoxelRasterGuard.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>

#include <spdlog/spdlog.h>

#include <ORGClusterLOD/RootConstants/clodRasterizationRootConstants.h>

namespace org::clod {

namespace {

constexpr auto kWarnEvery = std::chrono::seconds(10);

std::mutex g_mutex;
CLodVoxelRasterGuardCounts g_totals, g_reported;
std::optional<std::chrono::steady_clock::time_point> g_warned;

// One rejected cube as VoxelRasterRecordRejected (voxelSoftwareRaster.hlsl) wrote it.
std::string DescribeRejected(std::span<const uint32_t> w)
{
    const auto real = [&](size_t word) { return std::bit_cast<float>(w[word]); };
    std::string text = fmt::format("cluster {} cube {} view {} record {} assembly {}; page slab {} offset {} meshlet {} cubes {} width {}; model {} {}; bone name {} row {}",
        w[0], w[1] & 0xFFu, w[1] >> 8u, w[2], w[3], w[4], w[5], w[6] & 0xFFFFu, w[6] >> 16u, real(7), real(8), real(9), w[10], w[11]);
    if (w[14] != 0u) {
        text += fmt::format(" joint {} bone {} of {} matrices at {}, before at {}: {} {} {}", w[12], w[13], w[14], w[15], w[16], real(17), real(18), real(19));
    }
    return text;
}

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
        const uint32_t recorded = std::min(words[CLOD_VOXEL_GUARD_RECORDED], CLOD_VOXEL_GUARD_RECORDS);
        for (uint32_t i = 0; i < recorded; ++i) {
            spdlog::warn("CLod voxel raster: not drawn in this frame, {} of {}: {}", i + 1u, words[CLOD_VOXEL_GUARD_RECORDED],
                DescribeRejected(words.subspan(CLOD_VOXEL_GUARD_RECORDED + 1u + i * CLOD_VOXEL_GUARD_RECORD_WORDS, CLOD_VOXEL_GUARD_RECORD_WORDS)));
        }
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
