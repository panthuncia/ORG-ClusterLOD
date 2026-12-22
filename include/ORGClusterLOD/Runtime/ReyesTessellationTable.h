#pragma once

#include <cstdint>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodCommon.h>

namespace org::clod {

struct ReyesTessellationTableData
{
    std::vector<uint32_t> vertices;
    std::vector<uint32_t> triangles;
    std::vector<CLodReyesTessTableConfigEntry> configs;
};

const ReyesTessellationTableData& GetReyesTessellationTableData();

} // namespace org::clod