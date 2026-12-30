#include "VirtualGeometry/Culling/CLodWalkComparison.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#include <spdlog/spdlog.h>

#include <ORGModuleServices/Modules/ModuleHost.h>
#include <ORGModuleServices/Modules/ReadbackService.h>
#include <ORGClusterLOD/RootConstants/clodWalkCompareRootConstants.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Resources/Buffers/Buffer.h"

namespace org::clod {

namespace {

constexpr uint64_t kUpdatesBetweenResults = 120u;

std::shared_ptr<org::Buffer> Named(std::shared_ptr<org::Buffer> buffer, const std::string& name)
{
    buffer->SetName(name);
    org::memory::SetResourceUsageHint(*buffer, "Cluster LOD walk comparison");
    return buffer;
}

}

CLodWalkMode RequestedCLodWalkMode()
{
    static const CLodWalkMode mode = [] {
        const char* value = std::getenv("ORGCLOD_WALK");
        const std::string_view name = value ? value : "";
        if (name == "tables") return CLodWalkMode::Tables;
        if (name == "alternate") return CLodWalkMode::Alternate;
        if (name == "compare") return CLodWalkMode::Compare;
        if (name == "split") return CLodWalkMode::Split;
        if (!name.empty() && name != "pages") spdlog::error("ORGCLOD_WALK={}: not a walk; pages, tables, alternate, compare or split", name);
        return CLodWalkMode::Pages;
    }();
    return mode;
}

CLodWalkReplay CreateCLodWalkReplay(const std::string& name)
{
    return { Named(CreateAliasedUnmaterializedRawBuffer(CLodReplayBufferSizeBytes, true, false, true), name + " Compared Walk Replay"),
        Named(CreateAliasedUnmaterializedStructuredBuffer(1u, sizeof(CLodReplayBufferState), true, false, false, false),
            name + " Compared Walk Replay State") };
}

struct CLodWalkComparison::Seen {
    std::atomic<bool> pending{ false };
    uint32_t details = 0;
};

CLodWalkComparison::CLodWalkComparison(std::string pass)
    : m_pass(std::move(pass))
    , m_table(Named(CreateAliasedUnmaterializedStructuredBuffer(CLOD_WALK_COMPARE_SLOTS, sizeof(uint32_t), true, false, false, true),
          m_pass + " Walk Comparison Table"))
    , m_samples(Named(CreateAliasedUnmaterializedStructuredBuffer(CLOD_WALK_COMPARE_SLOTS * 2u, 4u * sizeof(uint32_t), true, false, false, true),
          m_pass + " Walk Comparison Samples"))
    , m_result(Named(CreateAliasedUnmaterializedStructuredBuffer(CLOD_WALK_COMPARE_RESULT_WORDS, sizeof(uint32_t), true, false, false, false),
          m_pass + " Walk Comparison Result"))
    , m_seen(std::make_shared<Seen>())
{
}

void CLodWalkComparison::Update()
{
    if (++m_updates % kUpdatesBetweenResults != 0u || m_seen->pending.load()) return;
    org::modules::IModuleHost* host = CLodModuleHost();
    auto* readback = host ? host->GetService<org::modules::IReadbackService>() : nullptr;
    if (!readback) {
        spdlog::error("CLod walk comparison '{}': the host has no readbacks", m_pass);
        return;
    }
    m_seen->pending = true;
    const bool asked = readback->RequestAfterGraph(m_result.get(), {}, [pass = m_pass, seen = m_seen](org::modules::ReadbackResult&& result) {
        seen->pending = false;
        std::vector<uint32_t> words(CLOD_WALK_COMPARE_RESULT_WORDS);
        if (result.data.size() < words.size() * sizeof(uint32_t)) return;
        std::memcpy(words.data(), result.data.data(), words.size() * sizeof(uint32_t));
        const auto count = [&](uint32_t kind, uint32_t side) { return words[CLOD_WALK_COMPARE_RESULT_COUNTS + kind * 2u + side]; };
        spdlog::info("CLod walk comparison '{}': {} runs, {} differ in {} slots; clusters first/second: hardware {}/{} software {}/{} voxel {}/{} rays {}/{}",
            pass, words[CLOD_WALK_COMPARE_RESULT_RUNS], words[CLOD_WALK_COMPARE_RESULT_DIFFERENT_RUNS],
            words[CLOD_WALK_COMPARE_RESULT_DIFFERENT_SLOTS], count(0, 0), count(0, 1), count(1, 0), count(1, 1), count(2, 0), count(2, 1),
            count(3, 0), count(3, 1));
        // The newest few of a ring.
        const uint32_t details = words[CLOD_WALK_COMPARE_RESULT_DETAILS], first = details - std::min({ details - seen->details, 10u });
        for (seen->details = first; seen->details != details; ++seen->details) {
            const uint32_t* detail = words.data() + CLOD_WALK_COMPARE_RESULT_FIRST_DETAIL + seen->details % CLOD_WALK_COMPARE_MAX_DETAILS * CLOD_WALK_COMPARE_DETAIL_WORDS;
            const auto cluster = [](const uint32_t* w) {
                return fmt::format("draw {} view {} kind {} page {:#x} cluster {} material {} transform {:#x}", w[0] >> 10u, w[0] & 0x3FFu, w[1] >> 28u,
                    w[1] & 0xFFFFFu, w[2] & 0x3FFFu, w[2] >> 14u, w[3]);
            };
            spdlog::warn("CLod walk comparison '{}': run {} left {}; first: {}; second: {}; part {} root page {:#x}", pass, detail[0],
                static_cast<int32_t>(detail[1]), cluster(detail + 2), cluster(detail + 6), detail[10], detail[11]);
        }
    });
    if (!asked) m_seen->pending = false;
}

} // namespace org::clod
