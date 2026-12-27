#pragma once
// The culling shaders' text: workGraphCulling.hlsl and the headers it shares with computeCulling.hlsl, as one string to cut
// functions from. CLOD_SHADERS is CLod's shader folder.
#include <string>

#include "limits_args_kernel.h"

namespace clodcull_test {

inline std::string CullingText() {
	const std::string folder = std::string(CLOD_SHADERS) + "/";
	std::string text;
	for (const char* name : { "include/clodCullingConfig.hlsli", "include/clodCullingTelemetry.hlsli", "include/clodCullingRecords.hlsli",
			 "include/clodCullingShadows.hlsli", "include/clodCullingBounds.hlsli", "include/clodTraversal.hlsli",
			 "include/clodVoxelRasterWork.hlsli", "include/clodClusterCull.hlsli", "workGraphCulling.hlsl" }) {
		text += limits_test::ReadText((folder + name).c_str()) + "\n";
	}
	return text;
}

} // namespace clodcull_test
