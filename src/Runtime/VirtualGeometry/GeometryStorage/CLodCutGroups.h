#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>

namespace org::clod {

// What it takes to know which cut of a part an instance selects for rays, without walking it (computeCulling.hlsl
// CLodRtTakeCutWithoutTraversal): the groups of the triangles' branch, sorted by error, with the bounds and errors that the walk reads.
struct CutGroups {
	static constexpr size_t kMost = 8191u; // CLOD_RT_COARSE_KEY_GROUP_BITS

	std::array<float, 4> sphere{}; // around all of them
	std::vector<CLodCutGroup> groups; // none: every instance has to be walked
	bool partial = false; // groups are left out, all with errors up to that of the first here

	// opensParts: instances of the part open portals. What those place has transforms below the instance's own, so another cannot take it
	// over: only cuts without an open portal are shared.
	static CutGroups Of(const CLodPartView& part, bool opensParts);
};

}
