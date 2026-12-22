#pragma once

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

#include <cstdint>
#include <filesystem>
#include <string_view>

namespace org::clod {

ClusterLODBuilderSettings GetDefaultBuilderSettings(std::string_view assetIdentifier = {});
uint64_t GetCLodAssetSettingsConfigHash();
uint64_t GetCLodAssetSettingsHash(std::string_view assetIdentifier);
// The host's per-asset settings file; an empty path means it names none, and CLod looks for config/asset_settings.json or
// asset_settings.json in the working directory and those above it. CLod calls it once, when the settings are first needed, so a
// host may install it from a static initializer.
using AssetSettingsPathProvider = std::filesystem::path (*)();
void SetAssetSettingsPathProvider(AssetSettingsPathProvider provider) noexcept;

} // namespace org::clod
