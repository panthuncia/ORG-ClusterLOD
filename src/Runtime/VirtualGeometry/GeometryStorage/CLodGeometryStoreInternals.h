#pragma once

#include <string>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod {

	// A cache entry with a certain content, as a key. Empty when the content is not known.
	std::string CLodEntryKey(const ClusterLODCacheSource& source);

} // namespace org::clod
