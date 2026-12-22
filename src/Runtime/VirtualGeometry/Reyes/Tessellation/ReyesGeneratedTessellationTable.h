#pragma once

#include <cstdint>

#include <ORGClusterLOD/Runtime/ReyesTessellationTable.h>

namespace org::clod {

ReyesTessellationTableData BuildGeneratedReyesTessellationTableData(uint32_t maxEdgeSegments, uint32_t lookupSize);

} // namespace org::clod