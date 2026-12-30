#pragma once

#include <array>
#include <cstddef>
#include <memory>

#include "Resources/Buffers/Buffer.h"

namespace org::clod {

// What the streaming readback copies each frame. Each source has a buffer of its own in every staging slot.
enum class CLodReadback : size_t {
    RequestCount,          // 1 uint32
    Requests,              // CLodStreamingRequest
    UseReport,             // clodUsedPagesRootConstants.h
    SourceMismatchCount,   // 2 uint32: mismatches, clusters checked
    SourceMismatchDetails, // CLodSourceGroupMismatchDetail
    ShadowDependencyCount, // 1 uint32
    ShadowDependencies,    // org::vsm::VsmPredictedPage
    Count,
};

// By CLodReadback. Null: this graph, or this build, has no such buffer.
using CLodReadbackBuffers = std::array<std::shared_ptr<org::Buffer>, static_cast<size_t>(CLodReadback::Count)>;

} // namespace org::clod
