#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/Runtime/CLodGeometryTypes.h>

namespace org::clod {

	// A cache entry with a certain content, as a key. Empty when the content is not known.
	std::string CLodEntryKey(const ClusterLODCacheSource& source);

	void AppendGlobalRanges(std::vector<CLodActiveGroupRange>& out, std::span<const ClusterLODRuntimeSummary::GroupRange> localRanges,
		uint32_t groupsBase, uint32_t groupCount);

} // namespace org::clod
