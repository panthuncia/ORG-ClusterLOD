#pragma once

// The cache root CLod reads and writes under, and the string and path helpers its cache code uses. The root is process-wide: a
// host that keeps its own caches beside CLod's uses this root for them too (BasicRenderer does, through
// BasicRenderer/Assets/CachePaths.h).

#include <filesystem>
#include <string>
#include <string_view>

namespace org::clod {

std::string ws2s(const std::wstring_view& wstr);
std::wstring s2ws(const std::string_view& str);
// The process's cache root: the one SetCacheRootPath chose, else the one the host's provider names, else <exe>/cache.
std::filesystem::path GetCacheRootPath();
// Where the host keeps its caches (from its own environment or configuration); an empty path means no preference. CLod calls it
// once, when the root is first used and SetCacheRootPath chose none, so a host may install it from a static initializer.
using CacheRootProvider = std::filesystem::path (*)();
void SetCacheRootProvider(CacheRootProvider provider) noexcept;
// Chooses the process's cache root. The root is resolved once, on first use: before that this always succeeds; after, it succeeds
// only if root is the root already in use.
bool SetCacheRootPath(const std::filesystem::path& root);
// A scene cache kept apart from the cache root (a scene manifest's, opened once the root was already in use): the CLod
// data of the scene with this source identifier is read and written under root instead.
void SetSceneCacheRoot(const std::string& sourceIdentifier, const std::filesystem::path& root);
// The root SetSceneCacheRoot gave the scene, or the cache root.
std::filesystem::path GetSceneCacheRoot(const std::string& sourceIdentifier);
// Construct a cache path without touching the filesystem. Use this for reads
// where the cache directory must already exist.
std::wstring BuildCacheFilePath(const std::wstring& fileName, const std::wstring& directory);
// The same, creating the directory first.
std::wstring GetCacheFilePath(const std::wstring& fileName, const std::wstring& directory);
// The same under another root.
std::wstring BuildCacheFilePathUnder(const std::filesystem::path& root, const std::wstring& fileName, const std::wstring& directory);
std::wstring GetCacheFilePathUnder(const std::filesystem::path& root, const std::wstring& fileName, const std::wstring& directory);

} // namespace org::clod
