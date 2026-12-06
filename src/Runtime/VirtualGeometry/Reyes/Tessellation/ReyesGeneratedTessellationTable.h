#pragma once

#include <cstdint>

#include <CLod/Runtime/ReyesTessellationTable.h>

ReyesTessellationTableData BuildGeneratedReyesTessellationTableData(uint32_t maxEdgeSegments, uint32_t lookupSize);