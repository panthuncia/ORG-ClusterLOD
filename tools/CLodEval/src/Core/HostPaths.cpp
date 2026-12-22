#include "HostPaths.h"

#include <cstdlib>

#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>

namespace org::clod::eval {

namespace {
	std::filesystem::path EnvironmentPath(const char* name)
	{
		const char* value = std::getenv(name);
		return value ? std::filesystem::path(value) : std::filesystem::path();
	}
}

void SetHostPaths(ProcessRequest& request, const std::filesystem::path& cacheRoot, const std::filesystem::path& assetSettings)
{
	request.environment[CLOD_EVAL_CACHE_ROOT_VARIABLE] = cacheRoot.string();
	request.environment[CLOD_EVAL_ASSET_SETTINGS_VARIABLE] = assetSettings.string();
}

void InstallHostPaths()
{
	SetCacheRootProvider([] { return EnvironmentPath(CLOD_EVAL_CACHE_ROOT_VARIABLE); });
	SetAssetSettingsPathProvider([] { return EnvironmentPath(CLOD_EVAL_ASSET_SETTINGS_VARIABLE); });
}

} // namespace org::clod::eval
