#pragma once

#include <filesystem>

#include "Process.h"

namespace org::clod::eval {

// The host's tools take their cache root and per-asset settings file from environment variables, which the host names when it
// builds CLodEval (CLOD_EVAL_CACHE_ROOT_VARIABLE, CLOD_EVAL_ASSET_SETTINGS_VARIABLE in the CMakeLists.txt).

// Gives a child process both.
void SetHostPaths(ProcessRequest& request, const std::filesystem::path& cacheRoot, const std::filesystem::path& assetSettings);

// CLodEval's own process follows the same variables (the cache pack is found under the cache root).
void InstallHostPaths();

} // namespace org::clod::eval
