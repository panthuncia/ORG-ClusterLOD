#pragma once

#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <string_view>

namespace org::clod {

void EmitClusterLODPagePackingTelemetry(
    std::string_view buildKind,
    const ClusterLODPrebuiltData& data,
    const std::vector<std::vector<std::byte>>& pageBlobs);

} // namespace org::clod
