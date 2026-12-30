#pragma once

// Which hierarchy walk pure-compute culling runs, and the debug comparison of two of them by their cluster lists
// (shaders/clodWalkCompare.hlsl). Both are here until the walk over the tables goes (BasicRenderer docs/clod-unified-parts-plan.md, stage 7).

#include <cstdint>
#include <memory>
#include <string>

namespace org { class Buffer; }

namespace org::clod {

// ORGCLOD_WALK: pages (the default), tables, alternate, compare or split.
enum class CLodWalkMode : uint8_t {
    Pages,     // nodes, links and runs from the pages themselves
    Tables,    // from the tables
    Alternate, // one, then the other, for a number of frames each: their stages have names of their own, to time both in one launch
    Compare,   // both in every frame, the tables' first; the lists of the walk over pages are drawn
    Split,     // the walk over pages twice, the second time with rays and raster apart from the top: the rays' lists must be equal
};

CLodWalkMode RequestedCLodWalkMode();

inline constexpr uint64_t kCLodWalkAlternateFrames = 64u;

// What the first of two compared walks keeps from phase 1 for phase 2, in place of the buffers of the walk that is drawn.
struct CLodWalkReplay {
    std::shared_ptr<org::Buffer> replay, state;
};
CLodWalkReplay CreateCLodWalkReplay(const std::string& name);

// One pass's comparison.
class CLodWalkComparison {
public:
    explicit CLodWalkComparison(std::string pass);

    const std::shared_ptr<org::Buffer>& Table() const { return m_table; }     // what is left over, by hash
    const std::shared_ptr<org::Buffer>& Samples() const { return m_samples; } // a cluster of either side, by hash
    const std::shared_ptr<org::Buffer>& Result() const { return m_result; }

    // Asks for the result now and then, and logs it. Once a frame.
    void Update();

private:
    struct Seen;
    std::string m_pass;
    std::shared_ptr<org::Buffer> m_table, m_samples, m_result;
    std::shared_ptr<Seen> m_seen;
    uint64_t m_updates = 0;
};

} // namespace org::clod
