#include "VirtualGeometry/GeometryStorage/CLodCutGroups.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include "Cache/CLodPartTargets.h"

namespace org::clod {

CutGroups CutGroups::Of(const CLodPartView& part, bool opensParts)
{
	CutGroups cut;
	const auto& groups = part.Groups();
	float low[3] = { FLT_MAX, FLT_MAX, FLT_MAX }, high[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
	float portalError = -1.0f; // none is open where this is not above the threshold
	bool portalsFound = false, alwaysOpen = false;
	for (const ClusterLODGroup& group : groups) {
		if ((ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_TRIANGLE) == 0u) continue;
		CLodCutGroup& row = cut.groups.emplace_back();
		std::copy_n(group.bounds.center, 3, row.sphere);
		row.sphere[3] = group.bounds.radius;
		row.error = CLodCache::LeafErrorOfGroupError(group.bounds.error);
		for (int axis = 0; axis < 3; ++axis) low[axis] = (std::min)(low[axis], row.sphere[axis]), high[axis] = (std::max)(high[axis], row.sphere[axis]);
		if ((group.flags & CLOD_GROUP_FLAG_HAS_PORTALS) == 0u) continue;
		portalsFound = true;
		portalError = (std::max)(portalError, row.error);
		// Rays take a portal at any distance where nothing that they draw stands for it.
		alwaysOpen = alwaysOpen || group.parentGroupId < 0 || groups[static_cast<size_t>(group.parentGroupId)].pageCount == 0u ||
			(groups[static_cast<size_t>(group.parentGroupId)].flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
	}
	if (cut.groups.empty()) return cut;
	for (int axis = 0; axis < 3; ++axis) cut.sphere[axis] = (low[axis] + high[axis]) * 0.5f;
	for (const CLodCutGroup& row : cut.groups) {
		const float x = row.sphere[0] - cut.sphere[0], y = row.sphere[1] - cut.sphere[1], z = row.sphere[2] - cut.sphere[2];
		cut.sphere[3] = (std::max)(cut.sphere[3], std::sqrt(x * x + y * y + z * z) + row.sphere[3]);
	}
	if (alwaysOpen || (opensParts && !portalsFound)) {
		cut.groups.clear();
		return cut;
	}
	std::ranges::stable_sort(cut.groups, {}, &CLodCutGroup::error);
	size_t leftOut = cut.groups.size() > kMost ? cut.groups.size() - kMost : 0u;
	if (portalsFound) {
		const size_t last = static_cast<size_t>(std::ranges::upper_bound(cut.groups, portalError, {}, &CLodCutGroup::error) - cut.groups.begin()) - 1u;
		leftOut = (std::max)(leftOut, last);
	}
	cut.partial = leftOut != 0u || portalsFound;
	cut.groups.erase(cut.groups.begin(), cut.groups.begin() + static_cast<ptrdiff_t>(leftOut));
	return cut;
}

}
