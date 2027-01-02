#pragma once
// Faults that clodwalk_combined_test.cpp puts into the combined walk's shaders, one at a time, and has to notice.
#include <iterator>

namespace clodwalk_test {

struct Fault {
	const char* name;
	const char* file; // in CLod's shader folder
	const char* text; // there exactly once
	const char* fault;
	bool cuts = false; // noticed by instances that share a cut, not by the two walks
};

inline constexpr Fault kFaults[] = {
	{ "raster is done stops rays", "include/clodPageWalk.hlsli", "(goesOn.rays ? 0u : CLOD_WALK_RAYS_DONE)",
		"(goesOn.rays && goesOn.raster ? 0u : CLOD_WALK_RAYS_DONE)" },
	{ "rays are done stops raster", "include/clodPageWalk.hlsli", "(goesOn.raster ? 0u : CLOD_WALK_RASTER_DONE)",
		"(goesOn.raster && goesOn.rays ? 0u : CLOD_WALK_RASTER_DONE)" },
	{ "raster goes on below an occluded node", "computeCulling.hlsl",
		"        walkedFor.raster = false;\n        if (!walkedFor.rays) {\n            return;\n        }\n    }\n\n    const uint childCount",
		"        if (!walkedFor.rays) {\n            return;\n        }\n    }\n\n    const uint childCount" },
	{ "an occluded node that rays need is not replayed", "computeCulling.hlsl", "    if (occlusionCulled && !replaySource) {\n        occlusionCulled = ReplayTryAppendNode(",
		"    if (occlusionCulled && !replaySource && !walkedFor.rays) {\n        occlusionCulled = ReplayTryAppendNode(" },
	{ "an occluded object that rays need is not replayed", "computeCulling.hlsl",
		"        occlusionCulled = ReplayTryAppendNode(\n            drawRecordIndex,\n            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX,",
		"        if (!CLodWalkPurposes().rays) occlusionCulled = ReplayTryAppendNode(\n            drawRecordIndex,\n            CLOD_PC_OBJECT_CULL_VIEW_DATA_INDEX," },
	{ "rays hide behind a link with voxels", "include/clodPageWalk.hlsli", "        now.rays = now.rays && link.allTriangles;\n", "" },
	{ "rays ask for pages", "include/clodTraversal.hlsli", "#if !CLOD_RT_VIEW\n    return wanted.raster;", "#if !CLOD_RT_VIEW\n    return wanted.raster || wanted.rays;" },
	{ "rays follow raster's link", "include/clodPageWalk.hlsli", "    if (forRaster && CLodLinkNameHasVoxelLink(parts) != 0u)",
		"    if (CLodLinkNameHasVoxelLink(parts) != 0u)" },
	{ "rays give way by raster's bounds", "include/clodPageWalk.hlsli", "        CLodPageNode bounds = node;\n        if (now.raster)",
		"        CLodPageNode bounds = node;\n        if (true)" },
	{ "portals behind voxels are closed to rays far away", "include/clodPageWalk.hlsli", "|| voxelsStandIn || above.rays)",
		"|| above.rays)" },
	{ "what raster alone would list is left out", "include/clodPageWalk.hlsli", "    return wanted;\n}\n\nCLodWalkPortal CLodWalkOpenPortal(",
		"    return CLodWalkForOf(wanted.raster && wanted.rays, wanted.rays);\n}\n\nCLodWalkPortal CLodWalkOpenPortal(" },
	{ "raster loses what rays take a shortcut for", "computeCulling.hlsl", "        if (CLOD_RT_VIEW || g_clodRasterDone) {", "        if (true) {" },
	{ "an object off screen is lost to rays", "computeCulling.hlsl", "        culled = !CLodWalkPurposes().rays;", "        culled = true;" },
	{ "raster goes on below a node off screen", "computeCulling.hlsl", "                childFor.raster = false;\n", "" },
	{ "rays draw what no CLAS is built of", "include/clodPageWalk.hlsli",
		"    draws.rays = draws.rays && (CLodPageNodeFlags(node) & CLOD_PAGE_NODE_FLAG_TRACED) != 0u;\n", "" },
	{ "rays lose what raster has a link of its own for", "include/clodPageWalk.hlsli",
		"    return CLodWalkForOf(false, asked.rays && apart && asked.raster);", "    return CLodWalkForOf(false, false);" },
	{ "rays draw displaced clusters", "include/clodClusterCull.hlsli", "!g_clodRaysDone && !rasterKeeps);", "!g_clodRaysDone);" },
	{ "raster draws the clusters of rays", "include/clodClusterCull.hlsli", "CLodWalkForOf(survives && !g_clodRasterDone,", "CLodWalkForOf(survives," },
	{ "voxels are drawn where raster is done", "computeCulling.hlsl", "            if (!leaf.drawsFor.raster)\n", "            if (false)\n" },
	{ "rays keep nothing", "include/clodTraversal.hlsli", "(CLOD_WG_FLAGS & CLOD_WG_FLAG_RAYS_KEEP_PAGES) != 0u", "false" },
	{ "a leaf's page is kept for raster alone", "include/clodPageWalk.hlsli", "CLodWalkAsks(draws), CLodWalkKeeps(draws), missing);",
		"CLodWalkAsks(draws), draws.raster, missing);" },
	{ "a portal's page is kept for raster alone", "include/clodPageWalk.hlsli", "    if (CLodWalkKeeps(portal.openFor))", "    if (portal.openFor.raster)" },
	{ "clusters that do not write depth stay in raster's list", "include/clodClusterCull.hlsli", "                if (lateCluster) {", "                if (false) {" },
	{ "clusters that do not write depth are in both lists", "include/clodClusterCull.hlsli", "                    lateEmit = survives;\n#endif\n                    survives = false;",
		"                    lateEmit = survives;\n#endif" },
	{ "every cluster of a mesh is late", "include/clodClusterCull.hlsli", "                if (lateCluster) {", "                if (g_world->draws[b.drawRecordIndex].late != 0u) {" },
	{ "raster loses the placements that rays take a shortcut for", "computeCulling.hlsl", "                if (!portal.openFor.raster) {", "                if (true) {" },
	{ "placements share clusters that raster keeps of some", "computeCulling.hlsl",
		"            && !CLodDrawMixesRayTracingCoverage(instanceData, clodMeshMetadata)", "" },
	{ "levels that are missing are not reported", "computeCulling.hlsl", "    CLodNoteTraversalDropped(nodeCounter[0]);\n", "" },
	{ "groups between the limits count as below", "computeCulling.hlsl", "error <= allBelow) {",
		"error <= allAbove) {", true },
	{ "groups between the limits are not asked", "computeCulling.hlsl", "const bool wanted = errorOverDistance > threshold;\n        if (wanted &&",
		"const bool wanted = true;\n        if (errorOverDistance > threshold &&", true },
	{ "instances with other groups share", "computeCulling.hlsl", "unwanted |= 1u << (at - first - 1u);",
		"unwanted |= 0u;", true },
	{ "the limits leave out the scale", "computeCulling.hlsl", "const float allBelow = threshold * least / scale * ",
		"const float allBelow = threshold * least * ", true },
	{ "instances that are drawn out askew share", "computeCulling.hlsl", "const float askew = max(reach - scale, 0.0f)",
		"const float askew = 0.0f", true },
	{ "nobody is walked for the others", "computeCulling.hlsl", "            found = true;\n            break;",
		"            found = taken = true;\n            break;", true },
	{ "parts share with each other", "computeCulling.hlsl", "CLOD_RT_COARSE_KEY_PART_BITS) | part;",
		"CLOD_RT_COARSE_KEY_PART_BITS);", true },
	{ "groups that are left out are taken for below", "computeCulling.hlsl", "if (from == 0u && (metadata.cutGroupCount",
		"if (false && (metadata.cutGroupCount", true },
	{ "a part across the view's edge counts as within", "include/clodTraversal.hlsli", "    if (allInside) {\n        most",
		"    if (!allOutside) {\n        most", true },
	{ "a node is outside where what is below is within", "include/clodTraversal.hlsli", "    return max(1.5f * projection, sqrt(1.0f + projection * projection));",
		"    return 1.5f * projection;", true },
};

} // namespace clodwalk_test
