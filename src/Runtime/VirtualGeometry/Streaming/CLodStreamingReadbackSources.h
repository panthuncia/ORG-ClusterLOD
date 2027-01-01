#pragma once

#include <array>
#include <cstddef>
#include <memory>

#include "Resources/Buffers/Buffer.h"

namespace org::clod {

// What the streaming readback copies each frame. Each source has a buffer of its own in every staging slot.
enum class CLodReadback : size_t {
    RequestCount,          // 1 uint32, then what culling's lists were asked to take (CLOD_LIST_DEMAND_FIRST) and the voxel raster's guard (CLOD_VOXEL_GUARD_FIRST)
    Requests,              // CLodStreamingRequest
    UseReport,             // clodUsedPagesRootConstants.h
    ShadowDependencyCount, // 1 uint32
    ShadowDependencies,    // org::vsm::VsmPredictedPage
    Count,
};

// By CLodReadback. Null: this graph, or this build, has no such buffer.
using CLodReadbackBuffers = std::array<std::shared_ptr<org::Buffer>, static_cast<size_t>(CLodReadback::Count)>;

} // namespace org::clod
