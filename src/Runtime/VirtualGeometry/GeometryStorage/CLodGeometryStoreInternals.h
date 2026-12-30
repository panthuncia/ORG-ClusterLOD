#pragma once

#include <string>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/Runtime/CLodSceneLayouts.h>

namespace org::clod {

	// A cache entry with a certain content, as a key. Empty when the content is not known.
	std::string CLodEntryKey(const ClusterLODCacheSource& source);
	// Forgets the telemetry's name of a mesh that the store registered for itself.
	void ForgetPartSource(const CLodMeshMetadata& row);

} // namespace org::clod
