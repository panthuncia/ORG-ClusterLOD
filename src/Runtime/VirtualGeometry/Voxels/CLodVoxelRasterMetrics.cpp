#include <ORGClusterLOD/Runtime/CLodVoxelRasterMetrics.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace org::clod {

namespace {

using Json = nlohmann::ordered_json;
using Counters = std::array<uint64_t, CLOD_VM_COUNTERS>;

// By CLOD_VM_*, and the fates by CLOD_VM_FATE_*.
constexpr std::array<std::string_view, CLOD_VM_CUBE_FATES> kCounters{"cubes", "cells", "cubes_direct", "cubes_behind", "cube_test_reads", "pixel_tests", "tests_behind",
    "rays", "rays_traced", "rays_missed", "cell_steps", "writes", "nearest_at_the_time", "box_pixels", "covered_pixels", "final_pixels"};
constexpr std::array<std::string_view, CLOD_VM_FATES> kFates{"visible", "behind_same_phase", "behind_before", "rays_missed", "between_pixels", "no_page", "off_screen", "empty",
    "large"};
constexpr std::array<std::string_view, CLOD_VM_WIDTH_BINS> kWidths{"<0.5", "0.5-1", "1-2", "2-4", "4-8", ">=8"};
constexpr std::array<std::string_view, CLOD_VM_SIZE_BINS> kSizes{"<1/64", "1/64-1/32", "1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2", "1/2-1", ">=1"};

struct Block {
    std::array<Counters, CLOD_VM_BINS> bins{};
    Counters all{};
    std::array<uint64_t, CLOD_VM_STEP_BINS> steps{};
    uint64_t picture = 0, lanePixels = 0, lanePlaces = 0;
    bool ran = false;
};

Block ReadBlock(std::span<const uint32_t> words)
{
    Block block;
    for (size_t bin = 0; bin < CLOD_VM_BINS; ++bin) {
        for (size_t i = 0; i < CLOD_VM_COUNTERS; ++i) {
            block.bins[bin][i] = words[bin * CLOD_VM_COUNTERS + i];
            if (bin < CLOD_VM_WIDTH_BINS) block.all[i] += block.bins[bin][i];
        }
    }
    for (size_t i = 0; i < CLOD_VM_STEP_BINS; ++i) block.steps[i] = words[CLOD_VM_STEPS + i];
    block.picture = words[CLOD_VM_PICTURE];
    block.lanePixels = words[CLOD_VM_LANE_PIXELS];
    block.lanePlaces = words[CLOD_VM_LANE_PLACES];
    block.ran = block.picture != 0u || words[CLOD_VM_FIRST_CLUSTER] != 0u;
    return block;
}

Block Sum(const Block& a, const Block& b)
{
    Block sum = a;
    for (size_t bin = 0; bin < CLOD_VM_BINS; ++bin)
        for (size_t i = 0; i < CLOD_VM_COUNTERS; ++i) sum.bins[bin][i] += b.bins[bin][i];
    for (size_t i = 0; i < CLOD_VM_COUNTERS; ++i) sum.all[i] += b.all[i];
    for (size_t i = 0; i < CLOD_VM_STEP_BINS; ++i) sum.steps[i] += b.steps[i];
    sum.lanePixels += b.lanePixels;
    sum.lanePlaces += b.lanePlaces;
    // The second phase's picture has the pixels of both.
    sum.picture = b.ran ? b.picture : a.picture;
    return sum;
}

uint64_t Clusters(const Counters& c)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < CLOD_VM_FATES; ++i) sum += c[CLOD_VM_CLUSTER_FATES + i];
    return sum;
}

Json Describe(const Counters& c, uint64_t finalPixels)
{
    Json json;
    for (size_t i = 0; i < kCounters.size(); ++i) json[kCounters[i]] = c[i];
    json["clusters"] = Clusters(c);
    Json cubeFates, clusterFates;
    for (size_t i = 0; i < kFates.size(); ++i) {
        cubeFates[kFates[i]] = c[CLOD_VM_CUBE_FATES + i];
        clusterFates[kFates[i]] = c[CLOD_VM_CLUSTER_FATES + i];
    }
    json["cubes_by_fate"] = std::move(cubeFates);
    json["clusters_by_fate"] = std::move(clusterFates);
    // A ratio of nothing is absent.
    Json ratios = Json::object();
    const auto ratio = [&](const char* name, uint64_t a, uint64_t b) {
        if (b != 0u) ratios[name] = static_cast<double>(a) / static_cast<double>(b);
    };
    ratio("rays_per_final_pixel", c[CLOD_VM_RAYS], finalPixels);
    ratio("cell_steps_per_ray", c[CLOD_VM_CELL_STEPS], c[CLOD_VM_RAYS]);
    ratio("pixel_tests_per_final_pixel", c[CLOD_VM_PIXEL_TESTS], finalPixels);
    ratio("writes_per_final_pixel", c[CLOD_VM_WRITES], finalPixels);
    ratio("covered_per_final_pixel", c[CLOD_VM_COVERED_PIXELS], finalPixels);
    ratio("box_per_covered_pixel", c[CLOD_VM_BOX_PIXELS], c[CLOD_VM_COVERED_PIXELS]);
    ratio("cells_per_cube", c[CLOD_VM_CELLS], c[CLOD_VM_CUBES]);
    ratio("cubes_per_cluster", c[CLOD_VM_CUBES], Clusters(c));
    ratio("final_pixels_per_cube", finalPixels, c[CLOD_VM_CUBES]);
    ratio("tests_behind_share", c[CLOD_VM_TESTS_BEHIND], c[CLOD_VM_PIXEL_TESTS]);
    ratio("rays_missed_share", c[CLOD_VM_RAYS_MISSED], c[CLOD_VM_RAYS]);
    ratio("visible_cubes_share", c[CLOD_VM_CUBE_FATES + CLOD_VM_FATE_VISIBLE], c[CLOD_VM_CUBES]);
    ratio("visible_clusters_share", c[CLOD_VM_CLUSTER_FATES + CLOD_VM_FATE_VISIBLE], Clusters(c));
    ratio("cubes_passed_share", c[CLOD_VM_CUBES_DIRECT] - std::min(c[CLOD_VM_CUBES_DIRECT], c[CLOD_VM_CUBES_BEHIND]), c[CLOD_VM_CUBES_DIRECT]);
    json["ratios"] = std::move(ratios);
    return json;
}

Json Describe(const Block& block, uint64_t finalPixels)
{
    Json json = Describe(block.all, finalPixels);
    json["final_pixels"] = finalPixels;
    if (block.lanePlaces != 0u) json["ratios"]["lanes_at_work_share"] = static_cast<double>(block.lanePixels) / static_cast<double>(block.lanePlaces);
    json["picture_pixels"] = block.picture;
    json["rays_by_cell_steps"] = block.steps;
    Json widths, sizes;
    for (size_t i = 0; i < CLOD_VM_BINS; ++i) {
        const Counters& c = block.bins[i];
        if (c[CLOD_VM_CUBES] == 0u && Clusters(c) == 0u) continue;
        if (i < CLOD_VM_WIDTH_BINS) widths[kWidths[i]] = Describe(c, c[CLOD_VM_FINAL_PIXELS]);
        else sizes[kSizes[i - CLOD_VM_WIDTH_BINS]] = Describe(c, c[CLOD_VM_FINAL_PIXELS]);
    }
    json["by_cell_pixels"] = std::move(widths);
    json["by_cell_size"] = std::move(sizes);
    return json;
}

// The sums that must hold in a phase.
void Check(const Block& block, const std::string& where, bool camera, bool firstPhase, Json& failed)
{
    const auto equal = [&](const char* name, uint64_t a, uint64_t b) {
        if (a != b) failed.push_back(where + ": " + name + ": " + std::to_string(a) + " is not " + std::to_string(b));
    };
    for (size_t i = 0; i < CLOD_VM_COUNTERS; ++i) {
        uint64_t sizes = 0;
        for (size_t bin = CLOD_VM_WIDTH_BINS; bin < CLOD_VM_BINS; ++bin) sizes += block.bins[bin][i];
        equal("a counter over the cells' pixels and over their sizes", block.all[i], sizes);
    }
    const auto& c = block.all;
    uint64_t cubes = 0, steps = 0, weighted = 0;
    for (size_t i = 0; i < CLOD_VM_FATES; ++i) cubes += c[CLOD_VM_CUBE_FATES + i];
    for (size_t i = 0; i < CLOD_VM_STEP_BINS; ++i) {
        steps += block.steps[i];
        weighted += i * block.steps[i];
    }
    equal("cubes drawn and cubes by fate", c[CLOD_VM_CUBES], cubes);
    equal("rays, and those that missed and those written", c[CLOD_VM_RAYS], c[CLOD_VM_RAYS_MISSED] + c[CLOD_VM_WRITES]);
    equal("traced rays and traced rays by steps", c[CLOD_VM_RAYS_TRACED], steps);
    equal("cells visited, and by steps", c[CLOD_VM_CELL_STEPS], weighted + c[CLOD_VM_RAYS] - c[CLOD_VM_RAYS_TRACED]);
    if (!camera) return;
    equal("pixel tests, and those behind and the rays", c[CLOD_VM_PIXEL_TESTS], c[CLOD_VM_TESTS_BEHIND] + c[CLOD_VM_RAYS]);
    // Large cubes are drawn and not looked at afterwards. The second phase's picture has the first one's pixels too.
    if (firstPhase && c[CLOD_VM_CUBE_FATES + CLOD_VM_FATE_LARGE] == 0u) equal("pixels found for the cubes and voxel pixels of the picture", c[CLOD_VM_FINAL_PIXELS], block.picture);
}

Json ToJson(std::span<const uint32_t> words)
{
    Json json = Json::object(), failed = Json::array();
    if (words.size() < CLOD_VM_WORDS) return json;
    const auto block = [&](uint32_t index) { return ReadBlock(words.subspan(index * CLOD_VM_BLOCK_WORDS, CLOD_VM_BLOCK_WORDS)); };
    for (uint32_t view = 0; view < 2; ++view) {
        const bool camera = view == 0;
        const std::string name = camera ? "camera" : "shadow";
        const Block first = block(2u * view), second = block(2u * view + 1u), both = Sum(first, second);
        // A shadow's page keeps a depth and no owner, so there is no picture to count: the texels whose depth is the cube's.
        const auto pixels = [&](const Block& b) { return camera ? b.picture : b.all[CLOD_VM_FINAL_PIXELS]; };
        Json views = {{"frame", Describe(both, pixels(both))}, {"phase1", Describe(first, first.all[CLOD_VM_FINAL_PIXELS])}};
        if (second.ran) views["phase2"] = Describe(second, second.all[CLOD_VM_FINAL_PIXELS]);
        json[name] = std::move(views);
        Check(first, name + " phase 1", camera, true, failed);
        Check(second, name + " phase 2", camera, false, failed);
    }
    json["checks"] = std::move(failed);
    return json;
}

std::mutex g_mutex;
std::vector<uint32_t> g_words;
uint64_t g_frames = 0;

}

bool CLodVoxelRasterMetricsWanted()
{
    static const bool wanted = [] {
        const char* value = std::getenv("ORGCLOD_VOXEL_METRICS");
        return value && std::string_view(value) == "1";
    }();
    return wanted;
}

void CLodObserveVoxelRasterMetrics(std::span<const uint32_t> words)
{
    if (words.size() < CLOD_VM_WORDS) return;
    std::scoped_lock lock(g_mutex);
    g_words.assign(words.begin(), words.begin() + CLOD_VM_WORDS);
    ++g_frames;
}

std::string CLodVoxelRasterMetricsToJson(std::span<const uint32_t> words)
{
    return ToJson(words).dump();
}

std::string CLodVoxelRasterMetricsJson()
{
    std::vector<uint32_t> words;
    uint64_t frames = 0;
    {
        std::scoped_lock lock(g_mutex);
        words = g_words;
        frames = g_frames;
    }
    Json json = ToJson(words);
    json["wanted"] = CLodVoxelRasterMetricsWanted();
    json["frames"] = frames;
    return json.dump();
}

} // namespace org::clod
