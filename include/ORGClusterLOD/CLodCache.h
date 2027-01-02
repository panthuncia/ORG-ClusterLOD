#pragma once

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ORGClusterLOD/CLodPartFile.h>
#include <ORGClusterLOD/CLodPartIndex.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod::CLodCache {

class MappedContainerLease {
public:
	~MappedContainerLease();
	uint32_t GetPageCount() const;
	bool GetBlob(
		uint64_t offset,
		uint32_t size,
		std::span<const std::byte>& outBlob) const;
	bool WarmBlob(uint64_t offset, uint32_t size) const;
	bool WarmBlobs(
		std::span<const uint64_t> offsets,
		std::span<const uint32_t> sizes) const;

private:
	struct Impl;
	explicit MappedContainerLease(std::shared_ptr<const Impl> impl);
	std::shared_ptr<const Impl> m_impl;
	friend bool AcquireMappedContainer(
		const std::wstring&,
		uint32_t,
		std::shared_ptr<const MappedContainerLease>&);
};

// The lease gives the file's bytes as they are: who draws or decodes a page checks it with PageIsIntact.
bool AcquireMappedContainer(
	const std::wstring& containerPath,
	uint32_t expectedPageCount,
	std::shared_ptr<const MappedContainerLease>& outLease);

// The hash of a page's bytes and size that its locator stores.
uint32_t PageChecksum(std::span<const std::byte> page);
// Whether the bytes read at a page's locator are the ones the cache wrote. The LoadMeshPagesSelective functions check their pages.
bool PageIsIntact(const ClusterLODGroupDiskLocator& locator, std::span<const std::byte> page);

// 84: one metadata layout for every mesh. The appearance block counts (UV remap and normal spread blocks in the triangle pages,
// ClusterLODPrebuiltData::uvRemapClusters/normalSpreadClusters) are always written, zero for a mesh without them, and the remap
// blocks have one layout (clod_uv_remap::kVersion).
// 85: meshlet descriptor word 15 is always the material slot (0 for a mesh without slots), and host words
// (ClusterLODBuilderSettings::clusterHostWord) moved to a per-page array after the core descriptors (CLOD_PAGE_ATTRIBUTE_HOST_WORDS),
// which shifts every later stream of such a page. This binary reads only this version: older caches are rejected and rebuilt.
// 86: the metadata stores the vertex format the mesh was built from (ClusterLODPrebuiltData::vertexFlags).
// 87: page locators carry their page's checksum, and node skinning infos say when a node has static parts beside its bones
// (CLOD_NODE_SKINNING_FLAG_STATIC_PARTS). An assembly's instances without a coarser stand-in have the largest error, as any root.
// 88: a part's pages hold its hierarchy, runs and links beside its clusters, and the metadata has the part's index (CLodPartIndex.h) in
// place of the page locators, which are filled from it. External parts can carry their material.
// 89: nodes link to what replaces their clusters and say what rays can draw, portals name what stands for them in each branch, and a root
// page has room for the part's references in front of its directory (CLodPartReference).
// 91: a hierarchy's internal nodes say of which branches anything is below them, which the walk asks first.
inline constexpr uint32_t kSchemaVersion = 91;

// Bump when the builder's output changes for the same settings and page layout, and say in OutdatedByBuilder (CLodCache.cpp) which
// older entries that concerns: those are rebuilt, the others stay in use. Not part of an entry's key.
// 10: at most eight groups in a page, the base in pages of its own, and pages that wait for each other in no circle.
// 11: the voxel clusters of a part with two branches name the voxel version of what they refine into.
// 12: groups that replace the same clusters share a page where they fit, and nodes are made so that no cluster waits for more pages than a
// link names.
// 13: voxels of placed parts merge by regions, one bone a cube, thinned by cubes.
// 14: every voxel level is thinned by cubes and closes surfaces.
// 15: whether a surface is closed along an axis is asked of the rays along that axis.
// 16: rays that whole rows of cells share decide which voxels are drawn; placed parts are traced whole.
inline constexpr uint32_t kBuilderRevision = 16;

struct CacheKey {
	std::string sourceIdentifier;
	std::string primPath;
	std::string subsetName;
};

struct CacheData {
	uint32_t schemaVersion = kSchemaVersion;
	uint64_t buildConfigHash = 0;
	uint32_t builderRevision = kBuilderRevision; // the builder that wrote the entry
	ClusterLODPrebuiltData prebuiltData;
	PartIndex partIndex;
};

// Whether an older builder wrote the entry and today's would write another: such an entry is a miss.
bool OutdatedByBuilder(const CacheData& data);

struct CacheLookup {
	CacheKey key;
	uint64_t buildConfigHash = 0;
	std::wstring metadataFileName;
	std::wstring metadataPath;
	std::wstring containerFileName;
	std::wstring containerPath;
};

struct LoadedGroupPayload {
	std::optional<ClusterLODGroupChunk> groupChunkMetadata;
	std::vector<std::vector<std::byte>> pageBlobs;
};

struct PagePayloadLayoutMetadata {
	std::optional<ClusterLODGroupChunk> groupChunkMetadata;
	std::vector<uint32_t> pageBlobSizes;
	std::vector<uint64_t> pageBlobOffsets;

	bool IsValid() const {
		return pageBlobSizes.size() == pageBlobOffsets.size();
	}

	void Clear() {
		groupChunkMetadata.reset();
		pageBlobSizes.clear();
		pageBlobOffsets.clear();
	}
};

using GroupPayloadLayoutMetadata = PagePayloadLayoutMetadata;

std::wstring ResolveContainerPath(const ClusterLODCacheSource& cacheSource);

// What a cache entry's validity depends on besides its key: the builder, the page layout and the settings an asset builds with when
// its host passes GetDefaultBuilderSettings(assetIdentifier).
uint64_t ComputeBuildConfigHash(std::string_view assetIdentifier = {});
// For a host that builds an asset with other settings: a hash of them for MeshCacheIdentity::builderSettings (0 when they build what
// the defaults do), so entries built with different settings are different entries. The host word callback cannot be hashed.
uint64_t BuilderSettingsCacheKey(ClusterLODBuilderSettings settings, std::string_view assetIdentifier);
CacheLookup BuildCacheLookup(const CacheKey& key, uint64_t buildConfigHash);
std::wstring BuildCacheFileName(const CacheKey& key, uint64_t buildConfigHash);
std::wstring GetCacheFilePathForSource(const std::wstring& fileName, const std::string& sourceIdentifier);
// Where an entry's metadata is within a cache tree (relative to the cache root, as "clod\..."), for tools that open a
// tree other than this process's cache root.
std::filesystem::path RelativeMetadataPath(const CacheKey& key, uint64_t buildConfigHash);

std::optional<CacheData> TryLoad(const CacheKey& key, uint64_t expectedBuildConfigHash);
// The entry that a host's own cache names (ClusterLODPrebuiltData::cacheSource), so that it stores the name and no copy of the entry. Does
// not keep it in memory: it is the caller's. Nothing when the entry is gone, is from another build or was marked damaged.
std::optional<ClusterLODPrebuiltData> TryLoadReferenced(const ClusterLODCacheSource& source);
// Whether the file with an entry's pages is there and long enough for all of them. The entry's metadata does not tell: it is a file of its own.
bool HasWholeContainer(const ClusterLODPrebuiltData& entry);
// Empty when the cache has every part that the mesh's portals open (externalParts) as it was when the mesh was built; otherwise which is
// missing, damaged or was built again with other content. Reads the parts' metadata and the size of
// their containers.
std::string FindMissingReferencedPart(const ClusterLODPrebuiltData& mesh);
// A finished part as tools and builders read it: from its file's pages (ReadPart), not from the tables that the renderer uploads.
class OpenedPart {
public:
	const ClusterLODPrebuiltData& Tables() const { return m_tables; }
	const PartIndex& Index() const { return m_index; }
	uint64_t ContentHash() const { return m_index.contentHash; } // of its pages
	// A page by its number in the tables. Empty for one that is not there.
	std::span<const std::byte> Page(uint32_t page) const;

private:
	OpenedPart() = default;
	friend std::shared_ptr<const OpenedPart> OpenPart(const ClusterLODCacheSource&, std::string*);
	ClusterLODPrebuiltData m_tables;
	PartIndex m_index;
	std::shared_ptr<const MappedContainerLease> m_container;
};
// Null, with the reason, when the entry or its pages cannot be read.
std::shared_ptr<const OpenedPart> OpenPart(const ClusterLODCacheSource& source, std::string* outError = nullptr);
// Deletes an entry's files, forgets its metadata in memory, and stops the cache pack serving it. False, with both files
// kept, when its metadata could not be deleted.
bool Remove(const CacheKey& key, uint64_t buildConfigHash);

// An entry with a page that does not match its checksum is built again instead of being refused for good. Whoever finds the page calls
// MarkDamaged with its entry and the locator it read by, which notes the entry in cache/clod/damaged_entries.txt. From the next process on TryLoad
// misses it, loose or packed, until Save has replaced it: the process that found it goes on with the entry's other pages, whose
// container it has mapped. Merged meshes are the exception: TryLoad still gives them, because only the preprocessor can build them,
// and it asks IsMarkedDamaged. Does nothing in cache-only mode, nor when the entry on disk has another locator for the page (the
// caller holds an older build's).
void MarkDamaged(const ClusterLODCacheSource& cacheSource, uint32_t entry, const ClusterLODGroupDiskLocator& locator);
// Whether an earlier process marked the entry and nothing replaced it since. For a host cache that keeps an entry's metadata itself,
// and so does not ask TryLoad. Always false in cache-only mode.
bool IsMarkedDamaged(const ClusterLODCacheSource& cacheSource);

// Merged meshes (docs/merge_hierarchies.md): CLod meshes whose part portals open parts other meshes hold, named by a
// host asset key and kept together in cache/clod/merged. Their metadata carries the parts (externalParts) and palette.
inline constexpr std::string_view kMergedMeshPrimPath = "/MergedMesh";
CacheKey MergedMeshCacheKey(std::string_view assetKey);
uint64_t MergedMeshBuildConfigHash(std::string_view assetKey);
std::optional<CacheData> TryLoadMergedMesh(std::string_view assetKey);
// Replaces whatever an earlier build saved under the key.
bool SaveMergedMesh(std::string_view assetKey, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload);
// Remove, for a merged mesh.
bool RemoveMergedMesh(std::string_view assetKey);
// The asset keys of the merged meshes on disk (loose or in the pack) whose keys start with the prefix, sorted.
std::vector<std::string> ListMergedMeshes(std::string_view assetKeyPrefix);

// Materials that part references name (ClusterLODExternalPart::material), as their host encodes them, in cache/clod/materials: each is stored
// once, under the hash of its bytes, however many references name it.
// What this process has read from the cache so far. An entry that memory still had is not a read; one that the pack holds is.
struct ReadCounts {
	uint64_t entries = 0;           // metadata of meshes, merged ones not counted
	uint64_t mergedMeshes = 0;
	uint64_t materials = 0;
	uint64_t containers = 0;        // page files opened, each once
	uint64_t containerReopens = 0;
};
ReadCounts GetReadCounts();

// The name of an encoded material (0 for none). Keeps an entry that is already there and whole, and replaces a damaged one. nullopt when it
// could not be written.
std::optional<uint64_t> SaveMaterial(std::span<const std::byte> encoded);
// Nothing when the entry is missing or its bytes are not the ones it was named for: only what saves merged meshes can write it again.
std::vector<std::byte> TryLoadMaterial(uint64_t material);
// Deletes the materials that no current merged mesh names. Not while another thread or process saves merged meshes. Returns how many.
size_t RemoveUnusedMaterials();

// Whether a .clodmeta file is what TryLoad would read for its own key today: the current schema, a builder revision that still
// holds for it, and the build config
// hash ComputeBuildConfigHash gives its source now (which its file name also encodes). False for older builds left
// behind by a schema or settings change, and for anything unreadable. Reads the pack, when this process reads it, or
// the loose file.
bool IsCurrentMetadataFile(const std::filesystem::path& metadataPath);
// The same for a metadata file's bytes held elsewhere (the cache pack), named fileName.
bool IsCurrentMetadata(std::span<const std::byte> fileBytes, const std::wstring& fileName);
// Changes whenever IsCurrentMetadataFile could judge any file differently: the schema, the build settings and the asset
// settings document. A caller may keep verdicts for unchanged files under it.
uint64_t CurrentSettingsFingerprint();
// Never replaces an entry that loads (false). Replaces one that does not, except in cache-only mode.
bool Save(const CacheKey& key, const CacheData& data);
bool Save(const CacheKey& key, uint64_t buildConfigHash, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload);
bool Save(const CacheKey& key, uint64_t buildConfigHash, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload, ClusterLODPrebuiltData* outSavedPrebuiltData);
bool LoadGroupPayload(const CacheData& cacheData, uint32_t groupLocalIndex, LoadedGroupPayload& outPayload);

bool LoadMeshPagesSelective(std::ifstream& file,
	std::span<const ClusterLODGroupDiskLocator> pageLocators,
	uint32_t firstPage,
	uint32_t pageCount,
	const std::vector<bool>& pageNeedsFetch,
	LoadedGroupPayload& outPayload);

bool LoadMeshPagesSelective(std::ifstream& file,
	std::span<const ClusterLODGroupDiskLocator> pageLocators,
	std::span<const uint32_t> meshPageIndices,
	const std::vector<bool>& pageNeedsFetch,
	LoadedGroupPayload& outPayload);

bool LoadMeshPagesSelectiveMapped(
	const std::wstring& containerPath,
	std::span<const ClusterLODGroupDiskLocator> pageLocators,
	uint32_t firstPage,
	uint32_t pageCount,
	const std::vector<bool>& pageNeedsFetch,
	LoadedGroupPayload& outPayload);

bool LoadMeshPagesSelectiveMapped(
	const std::wstring& containerPath,
	std::span<const ClusterLODGroupDiskLocator> pageLocators,
	std::span<const uint32_t> meshPageIndices,
	const std::vector<bool>& pageNeedsFetch,
	LoadedGroupPayload& outPayload);

bool GetMeshPagePayloadLayout(std::span<const ClusterLODGroupDiskLocator> pageLocators,
	uint32_t firstPage,
	uint32_t pageCount,
	PagePayloadLayoutMetadata& outLayout);

bool GetMeshPagePayloadLayout(std::span<const ClusterLODGroupDiskLocator> pageLocators,
	std::span<const uint32_t> meshPageIndices,
	PagePayloadLayoutMetadata& outLayout);

// Open a container file and validate its header.  Returns true on success.
// The caller keeps the ifstream around for repeated mesh-page interval loads.
// The container's page count from its header, read from the cache pack when it holds the container. OpenContainerFile
// reads only the loose file: once the pack build deletes loose files, use this or the mapped readers instead.
bool ReadContainerPageCount(const ClusterLODCacheSource& cacheSource, uint32_t& outPageCount);
// The hash of a container's pages, from the cache pack or the loose file. 0 when it is missing or another build's.
uint64_t ReadContainerContentHash(const std::filesystem::path& containerPath);
bool OpenContainerFile(const ClusterLODCacheSource& cacheSource,
	std::ifstream& outFile,
	uint32_t& outPageCount);
bool OpenContainerFile(const std::filesystem::path& containerPath,
	std::ifstream& outFile,
	uint32_t& outPageCount);

// Opening a cache by file, for tools that inspect a cache without knowing its key or build hash.
enum class OpenMetadataStatus {
	Ok,
	NotFound,
	BadHeader,
	SchemaMismatch,
	Corrupt,
};

struct OpenedMetadata {
	OpenMetadataStatus status = OpenMetadataStatus::NotFound;
	uint32_t foundSchemaVersion = 0;  // valid from SchemaMismatch and Ok
	CacheData data;
	std::filesystem::path containerPath;  // beside the metadata, named by the metadata
};

OpenedMetadata OpenMetadataFile(const std::filesystem::path& metadataPath);

// Finds referenced parts among the cache's current entries.
ReferencedPartSource CachedParts();
// ValidatePart for an entry on disk, and whether tools read it from its pages as its tables say. visit: gets every page of a valid one.
std::vector<std::string> ValidateContainer(const CacheData& data, const std::filesystem::path& containerPath, const ReferencedPartSource& references, size_t maxFindings = 8,
	const std::function<void(std::span<const std::byte> page)>& visit = {});

// Cache-only mode makes a cache miss an error instead of a silent rebuild, so a tool can be sure
// it is rendering the cache it was given. Builder entry points call ThrowIfCacheOnly. Importers
// may catch that exception and carry on without the mesh, so the count lets the caller check
// afterwards that nothing was asked to build.
void SetCacheOnlyMode(bool enabled);
bool IsCacheOnlyMode();
void ThrowIfCacheOnly(std::string_view builder);
uint64_t GetCacheOnlyViolationCount();

}
