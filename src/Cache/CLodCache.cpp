#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CachePack.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/Runtime/CLodPartPages.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <system_error>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cwctype>
#include <string_view>

#include <boost/container_hash/hash.hpp>
#include <BasicTelemetry/Telemetry.h>
#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

#include <ORGClusterLOD/CachePaths.h>

#include <ORGClusterLOD/clodPageFormat.h>

namespace org::clod {


namespace CLodCache {

	namespace {
		struct {
			std::atomic<uint64_t> entries, mergedMeshes, materials, containers, containerReopens;
		} g_readCounts; // ReadCounts
	}

	struct MappedContainerLease::Impl {
#ifdef _WIN32
		~Impl() {
			if (data != nullptr && !inCachePack) {
				UnmapViewOfFile(data);
			}
			if (mappingHandle != nullptr) {
				CloseHandle(mappingHandle);
			}
			if (fileHandle != INVALID_HANDLE_VALUE) {
				CloseHandle(fileHandle);
			}
		}

		HANDLE fileHandle = INVALID_HANDLE_VALUE;
		HANDLE mappingHandle = nullptr;
#endif
		const std::byte* data = nullptr;
		uint64_t fileSize = 0u;
		uint32_t pageCount = 0u;
		bool inCachePack = false;
	};

	MappedContainerLease::MappedContainerLease(
		std::shared_ptr<const Impl> impl)
		: m_impl(std::move(impl)) {
	}

	MappedContainerLease::~MappedContainerLease() = default;

	uint32_t MappedContainerLease::GetPageCount() const {
		return m_impl != nullptr ? m_impl->pageCount : 0u;
	}

	bool MappedContainerLease::GetBlob(
		uint64_t offset,
		uint32_t size,
		std::span<const std::byte>& outBlob) const {
		outBlob = {};
		if (m_impl == nullptr || m_impl->data == nullptr) {
			return false;
		}
		const uint64_t end = offset + static_cast<uint64_t>(size);
		if (end < offset || end > m_impl->fileSize) {
			return false;
		}
		outBlob = std::span<const std::byte>(
			m_impl->data + offset, size);
		return true;
	}

	bool MappedContainerLease::WarmBlob(
		uint64_t offset,
		uint32_t size) const {
		return WarmBlobs(
			std::span<const uint64_t>(&offset, 1u),
			std::span<const uint32_t>(&size, 1u));
	}

	bool MappedContainerLease::WarmBlobs(
		std::span<const uint64_t> offsets,
		std::span<const uint32_t> sizes) const {
		if (m_impl == nullptr ||
			m_impl->data == nullptr ||
			offsets.size() != sizes.size()) {
			return false;
		}
		if (offsets.empty()) {
			return true;
		}
#ifdef _WIN32
		thread_local std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
		ranges.clear();
		ranges.reserve(offsets.size());
		for (size_t i = 0u; i < offsets.size(); ++i) {
			const uint64_t end =
				offsets[i] + static_cast<uint64_t>(sizes[i]);
			if (end < offsets[i] || end > m_impl->fileSize) {
				return false;
			}
			WIN32_MEMORY_RANGE_ENTRY range{};
			range.VirtualAddress = const_cast<std::byte*>(
				m_impl->data + offsets[i]);
			range.NumberOfBytes = sizes[i];
			ranges.push_back(range);
		}
		return PrefetchVirtualMemory(
			GetCurrentProcess(),
			static_cast<ULONG_PTR>(ranges.size()),
			ranges.data(),
			0u) != FALSE;
#else
		return false;
#endif
	}

	bool AcquireMappedContainer(
		const std::wstring& containerPath,
		uint32_t expectedPageCount,
		std::shared_ptr<const MappedContainerLease>& outLease) {
		ZoneScopedN("CLodCache::AcquireMappedContainer");
		BASIC_TELEMETRY_SCOPE("CLodCache::AcquireMappedContainer");
		ZoneValue(static_cast<int64_t>(expectedPageCount));
		outLease.reset();
#ifndef _WIN32
		(void)containerPath;
		(void)expectedPageCount;
		return false;
#else
		// Already mapped, so there is nothing to open, retain or share.
		if (CachePack::Entry packed{}; CachePack::Find(containerPath, packed) && packed.size >= 16u) {
			auto impl = std::make_shared<MappedContainerLease::Impl>();
			impl->data = packed.data;
			impl->fileSize = packed.size;
			impl->pageCount = expectedPageCount;
			impl->inCachePack = true;
			outLease = std::shared_ptr<const MappedContainerLease>(new MappedContainerLease(std::move(impl)));
			return true;
		}
		static std::mutex cacheMutex;
		struct CacheEntry {
			std::weak_ptr<const MappedContainerLease> lease;
			std::shared_ptr<const MappedContainerLease> retainedLease;
			std::list<std::wstring>::iterator retainedPosition{};
			bool retained = false;
		};
		// Static templates using the same CLod container are often prepared in
		// separate waves. A weak-only cache discarded the mapping between those
		// waves and paid CreateFileW again thousands of times. Retain a bounded
		// working set: mapped views consume address space but only fault the blobs
		// that streaming actually touches, while the bound prevents preprocessing
		// large worlds from pinning every container for the process lifetime.
		static constexpr size_t retainedLeaseLimit = 1024u;
		static std::unordered_map<std::wstring, CacheEntry> cache;
		static std::list<std::wstring> retainedLru;
		static std::unordered_set<std::wstring> openedPaths;
		static std::unordered_map<std::wstring, std::shared_ptr<std::mutex>> pathMutexes;
		auto retain = [&](const std::wstring& path, CacheEntry& entry,
			std::shared_ptr<const MappedContainerLease> lease) {
			if (entry.retained) {
				retainedLru.erase(entry.retainedPosition);
			}
			retainedLru.push_front(path);
			entry.retainedPosition = retainedLru.begin();
			entry.retained = true;
			entry.retainedLease = std::move(lease);
			while (retainedLru.size() > retainedLeaseLimit) {
				auto oldest = std::prev(retainedLru.end());
				if (auto it = cache.find(*oldest); it != cache.end()) {
					it->second.retainedLease.reset();
					it->second.retained = false;
				}
				retainedLru.erase(oldest);
				basic_telemetry::AddCounter("CLodCache.MappedContainer.RetentionEvictions");
			}
		};
		std::unique_lock<std::mutex> lock(cacheMutex, std::defer_lock);
		std::shared_ptr<std::mutex> pathMutex;
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::WaitCacheMutex");
			BASIC_TELEMETRY_SCOPE("CLodCache::AcquireMappedContainer::WaitCacheMutex");
			lock.lock();
			auto& entry = pathMutexes[containerPath];
			if (!entry) {
				entry = std::make_shared<std::mutex>();
			}
			pathMutex = entry;
		}
		if (auto it = cache.find(containerPath); it != cache.end()) {
			ZoneScopedN("CLodCache::AcquireMappedContainer::CacheHit");
			if (auto existing = it->second.lease.lock(); existing && existing->GetPageCount() == expectedPageCount) {
				basic_telemetry::AddCounter(it->second.retained
					? "CLodCache.MappedContainer.RetainedHits"
					: "CLodCache.MappedContainer.LiveLeaseHits");
				retain(containerPath, it->second, existing);
				outLease = std::move(existing);
				return true;
			}
			if (it->second.retained) {
				retainedLru.erase(it->second.retainedPosition);
			}
			cache.erase(it);
		}
		lock.unlock();

		// Only one worker may populate a particular container. Different container
		// paths still open and map concurrently.
		std::unique_lock<std::mutex> pathLock(*pathMutex, std::defer_lock);
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::WaitPathMutex");
			BASIC_TELEMETRY_SCOPE("CLodCache::AcquireMappedContainer::WaitPathMutex");
			pathLock.lock();
		}
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::RecheckCache");
			std::lock_guard cacheLock(cacheMutex);
			if (auto it = cache.find(containerPath); it != cache.end()) {
				if (auto existing = it->second.lease.lock(); existing && existing->GetPageCount() == expectedPageCount) {
					basic_telemetry::AddCounter(it->second.retained
						? "CLodCache.MappedContainer.RetainedHits"
						: "CLodCache.MappedContainer.LiveLeaseHits");
					retain(containerPath, it->second, existing);
					outLease = std::move(existing);
					return true;
				}
				if (it->second.retained) {
					retainedLru.erase(it->second.retainedPosition);
				}
				cache.erase(it);
			}
		}
		{
			std::lock_guard cacheLock(cacheMutex);
			const bool firstOpen = openedPaths.insert(containerPath).second;
			++(firstOpen ? g_readCounts.containers : g_readCounts.containerReopens);
			basic_telemetry::AddCounter(firstOpen
				? "CLodCache.MappedContainer.FirstOpens"
				: "CLodCache.MappedContainer.Reopens");
		}

		auto impl = std::make_shared<MappedContainerLease::Impl>();
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::OpenFile");
			BASIC_TELEMETRY_SCOPE("CLodCache::AcquireMappedContainer::OpenFile");
			impl->fileHandle = CreateFileW(
				containerPath.c_str(),
				GENERIC_READ,
				FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
				nullptr,
				OPEN_EXISTING,
				FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
				nullptr);
		}
		if (impl->fileHandle == INVALID_HANDLE_VALUE) {
			return false;
		}
		LARGE_INTEGER fileSize{};
		if (!GetFileSizeEx(impl->fileHandle, &fileSize) ||
			fileSize.QuadPart < 16) {
			return false;
		}
		impl->fileSize = static_cast<uint64_t>(fileSize.QuadPart);
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::CreateFileMapping");
			BASIC_TELEMETRY_SCOPE("CLodCache::AcquireMappedContainer::CreateFileMapping");
			impl->mappingHandle = CreateFileMappingW(
				impl->fileHandle, nullptr, PAGE_READONLY, 0, 0, nullptr);
		}
		if (impl->mappingHandle == nullptr) {
			return false;
		}
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::MapView");
			BASIC_TELEMETRY_SCOPE("CLodCache::AcquireMappedContainer::MapView");
			impl->data = static_cast<const std::byte*>(
				MapViewOfFile(impl->mappingHandle, FILE_MAP_READ, 0, 0, 0));
		}
		if (impl->data == nullptr) {
			return false;
		}
		// The companion metadata was schema-validated when the mesh cache was
		// loaded and owns the page locators/count. Avoid faulting the first page of
		// every one of thousands of containers merely to re-read those fields.
		// GetBlob still validates every locator against the mapped file size.
		impl->pageCount = expectedPageCount;
		auto lease = std::shared_ptr<const MappedContainerLease>(
			new MappedContainerLease(std::move(impl)));
		{
			ZoneScopedN("CLodCache::AcquireMappedContainer::PublishCache");
			lock.lock();
			auto& entry = cache[containerPath];
			if (auto existing = entry.lease.lock();
				existing && existing->GetPageCount() == expectedPageCount) {
				retain(containerPath, entry, existing);
				outLease = std::move(existing);
				return true;
			}
			entry.lease = lease;
			retain(containerPath, entry, lease);
		}
		outLease = std::move(lease);
		return true;
#endif
	}

	namespace {
		std::wstring SanitizeFolderName(const std::wstring& input)
		{
			if (input.empty()) {
				return L"scene";
			}

			std::wstring out;
			out.reserve(input.size());
			for (wchar_t ch : input) {
				if (std::iswalnum(ch) != 0 || ch == L'_' || ch == L'-') {
					out.push_back(ch);
				}
				else {
					out.push_back(L'_');
				}
			}

			if (out.empty()) {
				return L"scene";
			}

			return out;
		}

		std::wstring BuildSceneCacheSubdirectory(const std::string& sourceIdentifier)
		{
			std::wstring stem = L"scene";
			if (!sourceIdentifier.empty()) {
				std::filesystem::path sourcePath = s2ws(sourceIdentifier);
				std::wstring sourceStem = sourcePath.stem().wstring();
				if (!sourceStem.empty()) {
					stem = sourceStem;
				}
			}

			stem = SanitizeFolderName(stem);

			size_t hashSeed = 0;
			boost::hash_combine(hashSeed, sourceIdentifier);

			std::wstringstream folderName;
			folderName << stem << L"_" << std::hex << hashSeed;
			return L"clod\\" + folderName.str();
		}

		std::wstring GetCacheFilePathBySource(const std::wstring& fileName, const std::string& sourceIdentifier)
		{
			return GetCacheFilePathUnder(GetSceneCacheRoot(sourceIdentifier), fileName, BuildSceneCacheSubdirectory(sourceIdentifier));
		}

		std::wstring BuildCacheFilePathBySource(const std::wstring& fileName, const std::string& sourceIdentifier)
		{
			return BuildCacheFilePathUnder(GetSceneCacheRoot(sourceIdentifier), fileName, BuildSceneCacheSubdirectory(sourceIdentifier));
		}

		// Merged meshes share one directory, so they can be listed without knowing their keys (ListMergedMeshes).
		constexpr const wchar_t* kMergedMeshSubdirectory = L"clod\\merged";

		std::wstring BuildCacheFilePathByKey(const std::wstring& fileName, const std::string& sourceIdentifier, std::string_view primPath)
		{
			if (primPath == kMergedMeshPrimPath) return BuildCacheFilePath(fileName, kMergedMeshSubdirectory);
			return BuildCacheFilePathBySource(fileName, sourceIdentifier);
		}

		template<typename T>
		void WritePod(std::vector<std::byte>& out, const T& value)
		{
			const std::byte* ptr = reinterpret_cast<const std::byte*>(&value);
			out.insert(out.end(), ptr, ptr + sizeof(T));
		}

		template<typename T>
		bool ReadPod(const std::vector<std::byte>& in, size_t& offset, T& out)
		{
			if (offset + sizeof(T) > in.size()) {
				return false;
			}
			std::memcpy(&out, in.data() + offset, sizeof(T));
			offset += sizeof(T);
			return true;
		}

		template<typename T>
		void WriteVectorPod(std::vector<std::byte>& out, const std::vector<T>& values)
		{
			const uint64_t count = static_cast<uint64_t>(values.size());
			WritePod(out, count);
			if (!values.empty()) {
				const std::byte* ptr = reinterpret_cast<const std::byte*>(values.data());
				out.insert(out.end(), ptr, ptr + sizeof(T) * values.size());
			}
		}

		template<typename T>
		bool ReadVectorPod(const std::vector<std::byte>& in, size_t& offset, std::vector<T>& values)
		{
			uint64_t count = 0;
			if (!ReadPod(in, offset, count)) {
				return false;
			}
			// Divided rather than multiplied: a damaged count must not wrap to a small size.
			if (count > (in.size() - offset) / sizeof(T)) {
				return false;
			}
			const size_t byteCount = sizeof(T) * static_cast<size_t>(count);
			values.resize(static_cast<size_t>(count));
			if (byteCount > 0) {
				std::memcpy(values.data(), in.data() + offset, byteCount);
			}
			offset += byteCount;
			return true;
		}

		void WriteString(std::vector<std::byte>& out, const std::string& value)
		{
			const uint64_t length = static_cast<uint64_t>(value.size());
			WritePod(out, length);
			if (!value.empty()) {
				const std::byte* ptr = reinterpret_cast<const std::byte*>(value.data());
				out.insert(out.end(), ptr, ptr + value.size());
			}
		}

		bool ReadString(const std::vector<std::byte>& in, size_t& offset, std::string& value)
		{
			uint64_t length = 0;
			if (!ReadPod(in, offset, length)) {
				return false;
			}
			if (length > in.size() - offset) {
				return false;
			}
			value.resize(static_cast<size_t>(length));
			if (length > 0) {
				std::memcpy(value.data(), in.data() + offset, static_cast<size_t>(length));
			}
			offset += static_cast<size_t>(length);
			return true;
		}

		static constexpr uint32_t kMaterialSlotSectionTag = 0x4C4F534Du; // MSOL
		static constexpr uint32_t kExternalPartSectionTag = 0x3250584Du; // MXP2: the parts' materials by name (SaveMaterial)
		static constexpr uint32_t kPortalEntrySectionTag = 0x544E4550u; // PENT
		static constexpr uint32_t kBuilderRevisionSectionTag = 0x56455242u; // BREV

		void WriteExternalParts(std::vector<std::byte>& out, const ClusterLODPrebuiltData& data)
		{
			WritePod(out, static_cast<uint64_t>(data.externalParts.size()));
			for (const ClusterLODExternalPart& part : data.externalParts) {
				WriteString(out, part.sourceIdentifier);
				WriteString(out, part.primPath);
				WriteString(out, part.subsetName);
				WritePod(out, part.buildConfigHash);
				WriteString(out, part.assetKey);
				WritePod(out, part.variantHash);
				WriteVectorPod(out, part.variant);
				WritePod(out, part.partIndex);
				WritePod(out, part.meshIndex);
				WritePod(out, part.nodeCount);
				WritePod(out, part.flags);
				WritePod(out, part.material);
			}
			WriteVectorPod(out, data.paletteParts);
		}

		bool ReadExternalParts(const std::vector<std::byte>& in, size_t& offset, ClusterLODPrebuiltData& data)
		{
			// What WriteExternalParts writes for a part whose strings and variant are empty: five lengths, three hashes, four words.
			constexpr size_t kSmallestPart = 5u * sizeof(uint64_t) + 3u * sizeof(uint64_t) + 4u * sizeof(uint32_t);
			uint64_t count = 0;
			if (!ReadPod(in, offset, count) || count > (in.size() - offset) / kSmallestPart) return false;
			data.externalParts.resize(static_cast<size_t>(count));
			for (ClusterLODExternalPart& part : data.externalParts) {
				if (!ReadString(in, offset, part.sourceIdentifier) || !ReadString(in, offset, part.primPath) ||
					!ReadString(in, offset, part.subsetName) || !ReadPod(in, offset, part.buildConfigHash) ||
					!ReadString(in, offset, part.assetKey) || !ReadPod(in, offset, part.variantHash) ||
					!ReadVectorPod(in, offset, part.variant) || !ReadPod(in, offset, part.partIndex) ||
					!ReadPod(in, offset, part.meshIndex) || !ReadPod(in, offset, part.nodeCount) || !ReadPod(in, offset, part.flags) ||
					!ReadPod(in, offset, part.material)) {
					return false;
				}
			}
			if (!ReadVectorPod(in, offset, data.paletteParts)) return false;
			for (const uint32_t part : data.paletteParts) {
				if (part >= data.externalParts.size()) return false;
			}
			return true;
		}

		// The pages with clusters, by their numbers in the tables. Of an index without errors.
		std::vector<ClusterLODGroupDiskLocator> PageLocators(const PartIndex& index, size_t tablePages)
		{
			std::vector<ClusterLODGroupDiskLocator> out(tablePages);
			for (size_t entry = 0; entry < index.pages.size(); ++entry) {
				if (index.pageNumbers[entry] == PartIndex::kNoPage) continue;
				ClusterLODGroupDiskLocator& locator = out[index.pageNumbers[entry]];
				locator.blobOffset = index.pages[entry].offset;
				locator.blobSizeBytes = index.pages[entry].bytes;
				locator.checksum = index.pages[entry].checksum;
			}
			return out;
		}

		std::shared_ptr<const CLodPartPages> PartPages(const ClusterLODPrebuiltData& data, const PartIndex& index)
		{
			const bool forked = std::ranges::any_of(data.groups, [](const ClusterLODGroup& group) { return ClusterLODGroupBranches(group.flags) != 3u; });
			return MakeCLodPartPages(index, data.groups, data.groupPageReferenceOffsets, data.groupPageReferences, forked);
		}

		std::vector<std::byte> SerializeMetadata(
			uint64_t buildConfigHash,
			const ClusterLODPrebuiltData& prebuiltData,
			const PartIndex& partIndex,
			const ClusterLODCacheSource& cacheSource)
		{
			std::vector<std::byte> out;
			WritePod(out, kSchemaVersion);
			WritePod(out, buildConfigHash);

			WriteVectorPod(out, prebuiltData.groups);
			WriteVectorPod(out, prebuiltData.segments);
			WriteVectorPod(out, prebuiltData.segmentBounds);
			WritePod(out, prebuiltData.objectBoundingSphere);
			const uint8_t hasInlineGroupChunks = prebuiltData.groupChunks.empty() ? 0u : 1u;
			WritePod(out, hasInlineGroupChunks);
			if (hasInlineGroupChunks != 0u) {
				WriteVectorPod(out, prebuiltData.groupChunks);
			}
			WriteVectorPod(out, prebuiltData.groupDiskLocators);
			WriteVectorPod(out, partIndex.pages);
			WriteVectorPod(out, partIndex.dependencies);
			WritePod(out, partIndex.contentHash);
			WriteVectorPod(out, partIndex.referenceContent);
			WriteVectorPod(out, partIndex.pageNumbers);
			WriteVectorPod(out, partIndex.nodeNumbers);
			WriteVectorPod(out, partIndex.portalNumbers);
			WriteVectorPod(out, prebuiltData.groupPageReferences);
			WriteVectorPod(out, prebuiltData.groupPageReferenceOffsets);
			WritePod(out, prebuiltData.trianglePageCount);
			WritePod(out, prebuiltData.voxelPageBase);
			WritePod(out, prebuiltData.voxelPageCount);
			WriteString(out, cacheSource.sourceIdentifier);
			WriteString(out, cacheSource.primPath);
			WriteString(out, cacheSource.subsetName);
			WritePod(out, cacheSource.buildConfigHash);
			WriteString(out, ws2s(cacheSource.containerFileName));
			WriteVectorPod(out, prebuiltData.nodes);
			WriteVectorPod(out, prebuiltData.nodeSkinningInfos);
			WriteVectorPod(out, prebuiltData.nodeBoneIndices);
			WritePod(out, prebuiltData.nodeBoneLimit);
			WriteVectorPod(out, prebuiltData.lodNodeRanges);
			WriteVectorPod(out, prebuiltData.lodLevelRoots);
			WriteVectorPod(out, prebuiltData.assemblyTransforms);
			WriteVectorPod(out, prebuiltData.assemblyInstances);
			WriteVectorPod(out, prebuiltData.assemblyBoneRemaps);
			WriteVectorPod(out, prebuiltData.assemblyBoneRemapIndices);
			WritePod(out, prebuiltData.assemblySkeletonArtifact.id.digest);
			WritePod(out, prebuiltData.assemblySkeletonArtifact.schemaVersion);
			WritePod(out, prebuiltData.assemblySkeletonArtifact.jointCount);
			WriteVectorPod(out, prebuiltData.partRecords);
			WritePod(out, prebuiltData.rootPartIndex);
			WritePod(out, prebuiltData.maxDepth);
			WritePod(out, prebuiltData.maxTraversalDepth);
			// Stage 6 appearance blocks in the triangle pages (docs/clod-appearance-stage6.md), written for every mesh: zero counts
			// when its pages carry none. Whether a cluster has a block is its page's attribute bits and UV set 0 descriptor.
			WritePod(out, prebuiltData.uvRemapClusters);
			WritePod(out, prebuiltData.uvRemapBytes);
			WritePod(out, prebuiltData.normalSpreadClusters);
			WritePod(out, prebuiltData.normalSpreadBytes);
			WritePod(out, prebuiltData.vertexFlags);
			WritePod(out, prebuiltData.vertexByteSize);
			WritePod(out, prebuiltData.skinningVertexByteSize);
			// Optional trailing section: material slots. Absent for single-material meshes.
			if (prebuiltData.materialSlotCount > 1u || !prebuiltData.assemblyTransformMaterialBases.empty()) {
				WritePod(out, kMaterialSlotSectionTag);
				WritePod(out, prebuiltData.materialSlotCount);
				WriteVectorPod(out, prebuiltData.assemblyTransformMaterialBases);
			}
			// Optional trailing section: a merged mesh's external parts and palette.
			if (!prebuiltData.externalParts.empty()) {
				WritePod(out, kExternalPartSectionTag);
				WriteExternalParts(out, prebuiltData);
			}
			// Optional trailing section: how far into its part each portal enters. Absent for a mesh without portals.
			if (!prebuiltData.portalEntryErrors.empty()) {
				WritePod(out, kPortalEntrySectionTag);
				WriteVectorPod(out, prebuiltData.portalEntryErrors);
			}
			WritePod(out, kBuilderRevisionSectionTag);
			WritePod(out, kBuilderRevision);

			return out;
		}

		bool DeserializeMetadata(const std::vector<std::byte>& blob, CacheData& out)
		{
			size_t offset = 0;
			if (!ReadPod(blob, offset, out.schemaVersion)) return false;
			if (out.schemaVersion != kSchemaVersion) return false;
			if (!ReadPod(blob, offset, out.buildConfigHash)) return false;

			if (!ReadVectorPod(blob, offset, out.prebuiltData.groups)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.segments)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.segmentBounds)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.objectBoundingSphere)) return false;

			uint8_t hasInlineGroupChunks = 0u;
			if (!ReadPod(blob, offset, hasInlineGroupChunks)) return false;
			if (hasInlineGroupChunks != 0u) {
				if (!ReadVectorPod(blob, offset, out.prebuiltData.groupChunks)) return false;
			}
			else {
				out.prebuiltData.groupChunks.clear();
			}
			if (!ReadVectorPod(blob, offset, out.prebuiltData.groupDiskLocators)) return false;
			if (!ReadVectorPod(blob, offset, out.partIndex.pages) || !ReadVectorPod(blob, offset, out.partIndex.dependencies) || !ReadPod(blob, offset, out.partIndex.contentHash) ||
				!ReadVectorPod(blob, offset, out.partIndex.referenceContent) || !ReadVectorPod(blob, offset, out.partIndex.pageNumbers) ||
				!ReadVectorPod(blob, offset, out.partIndex.nodeNumbers) || !ReadVectorPod(blob, offset, out.partIndex.portalNumbers)) {
				return false;
			}
			if (!ReadVectorPod(blob, offset, out.prebuiltData.groupPageReferences)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.groupPageReferenceOffsets)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.trianglePageCount)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.voxelPageBase)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.voxelPageCount)) return false;
			const uint64_t tablePages = uint64_t{ out.prebuiltData.voxelPageBase } + out.prebuiltData.voxelPageCount;
			if (tablePages > out.partIndex.pages.size() || !FindIndexError(out.partIndex, static_cast<size_t>(tablePages)).empty()) return false;
			out.prebuiltData.pageDiskLocators = PageLocators(out.partIndex, static_cast<size_t>(tablePages));
			out.prebuiltData.partPages = PartPages(out.prebuiltData, out.partIndex);
			if (out.prebuiltData.partPages == nullptr) return false;
			if (!ReadString(blob, offset, out.prebuiltData.cacheSource.sourceIdentifier)) return false;
			if (!ReadString(blob, offset, out.prebuiltData.cacheSource.primPath)) return false;
			if (!ReadString(blob, offset, out.prebuiltData.cacheSource.subsetName)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.cacheSource.buildConfigHash)) return false;
			std::string containerFileName;
			if (!ReadString(blob, offset, containerFileName)) return false;
			try {
				out.prebuiltData.cacheSource.containerFileName = s2ws(containerFileName);
			}
			catch (const std::system_error&) {
				return false; // not UTF-8: a damaged entry
			}
			if (!ReadVectorPod(blob, offset, out.prebuiltData.nodes)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.nodeSkinningInfos)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.nodeBoneIndices)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.nodeBoneLimit)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.lodNodeRanges)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.lodLevelRoots)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.assemblyTransforms)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.assemblyInstances)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.assemblyBoneRemaps)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.assemblyBoneRemapIndices)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.assemblySkeletonArtifact.id.digest)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.assemblySkeletonArtifact.schemaVersion)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.assemblySkeletonArtifact.jointCount)) return false;
			if (!ReadVectorPod(blob, offset, out.prebuiltData.partRecords)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.rootPartIndex)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.maxDepth)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.maxTraversalDepth)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.uvRemapClusters)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.uvRemapBytes)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.normalSpreadClusters)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.normalSpreadBytes)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.vertexFlags)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.vertexByteSize)) return false;
			if (!ReadPod(blob, offset, out.prebuiltData.skinningVertexByteSize)) return false;
			// Blocks and their bytes come together.
			if ((out.prebuiltData.uvRemapClusters == 0u) != (out.prebuiltData.uvRemapBytes == 0u)) return false;
			if ((out.prebuiltData.normalSpreadClusters == 0u) != (out.prebuiltData.normalSpreadBytes == 0u)) return false;
			out.prebuiltData.materialSlotCount = 1u;
			out.prebuiltData.assemblyTransformMaterialBases.clear();
			out.prebuiltData.externalParts.clear();
			out.prebuiltData.paletteParts.clear();
			out.prebuiltData.portalEntryErrors.clear();
			// Builders up to revision 3 kept it in the key alone.
			out.builderRevision = 3u;
			// Optional trailing sections, each at most once.
			bool haveSlots = false, haveExternalParts = false, havePortalEntries = false, haveBuilderRevision = false;
			while (offset < blob.size()) {
				uint32_t tag = 0u;
				if (!ReadPod(blob, offset, tag)) return false;
				if (tag == kMaterialSlotSectionTag && !haveSlots) {
					haveSlots = true;
					if (!ReadPod(blob, offset, out.prebuiltData.materialSlotCount)) return false;
					if (!ReadVectorPod(blob, offset, out.prebuiltData.assemblyTransformMaterialBases)) return false;
				}
				else if (tag == kExternalPartSectionTag && !haveExternalParts) {
					haveExternalParts = true;
					if (!ReadExternalParts(blob, offset, out.prebuiltData)) return false;
				}
				else if (tag == kPortalEntrySectionTag && !havePortalEntries) {
					havePortalEntries = true;
					if (!ReadVectorPod(blob, offset, out.prebuiltData.portalEntryErrors)) return false;
					if (out.prebuiltData.portalEntryErrors.size() != out.prebuiltData.assemblyInstances.size()) return false;
				}
				else if (tag == kBuilderRevisionSectionTag && !haveBuilderRevision) {
					haveBuilderRevision = true;
					if (!ReadPod(blob, offset, out.builderRevision)) return false;
				}
				else {
					return false;
				}
			}
			return offset == blob.size();
		}

		// Whether an older builder wrote the entry and today's would write another: such an entry is a miss.
		bool OutdatedByBuilder(const CacheData& data)
		{
			if (data.builderRevision < 10u) return true; // every entry of the schema
			// 11: parts with a triangle and a voxel branch, whose voxel clusters named the triangle version of what they refine into.
			// 12: groups that replace the same clusters together.
			const uint32_t flags = (data.builderRevision < 11u ? CLOD_GROUP_FLAG_BRANCH_VOXEL : 0u) | (data.builderRevision < 12u ? CLOD_GROUP_FLAG_USED_WITH_NEXT : 0u);
			return std::ranges::any_of(data.prebuiltData.groups, [&](const ClusterLODGroup& group) { return (group.flags & flags) != 0u; });
		}

		static constexpr uint32_t kContainerMagic = 0x444F4C43u; // CLOD
		static constexpr uint32_t kMetadataMagic = 0x4D4C4F43u; // COLM
		static constexpr uint32_t kMetadataVersion = 1u;

		static constexpr uint32_t kContainerVersion = 6u; // 6: the pages of a part's index, which locates them

		struct ContainerHeader {
			uint32_t magic = kContainerMagic;
			uint32_t version = kContainerVersion;
			uint32_t entryCount = 0; // of the part's index
			uint32_t pageCount = 0;  // those with clusters
			uint64_t contentHash = 0; // of the pages' bytes and sizes, never 0: what a sidecar (opacity micromaps) was made from
			uint64_t pageLayoutHash = CLOD_PAGE_LAYOUT_HASH; // format/clod_page.format.jsonc
		};
		static_assert(sizeof(ContainerHeader) == 32);

		// Whether this build can read the container's pages.
		bool IsReadableContainer(const ContainerHeader& header)
		{
			return header.magic == kContainerMagic && header.version == kContainerVersion && header.pageLayoutHash == CLOD_PAGE_LAYOUT_HASH;
		}

		// Eight bytes at a time: every page of every container goes through it when it is written and when it is read.
		uint64_t HashPageBytes(uint64_t hash, std::span<const std::byte> bytes)
		{
			const auto mix = [&hash](uint64_t word) {
				hash = std::rotl(hash ^ (word * 0x9E3779B97F4A7C15ull), 29) * 0xBF58476D1CE4E5B9ull;
			};
			mix(bytes.size());
			size_t at = 0;
			for (; at + sizeof(uint64_t) <= bytes.size(); at += sizeof(uint64_t)) {
				uint64_t word;
				std::memcpy(&word, bytes.data() + at, sizeof(word));
				mix(word);
			}
			if (at < bytes.size()) {
				uint64_t word = 0;
				std::memcpy(&word, bytes.data() + at, bytes.size() - at);
				mix(word);
			}
			return hash ^ (hash >> 32u);
		}
	}

	uint32_t PageChecksum(std::span<const std::byte> page)
	{
		return static_cast<uint32_t>(HashPageBytes(0x5041474553554D00ull, page));
	}

	bool PageIsIntact(const ClusterLODGroupDiskLocator& locator, std::span<const std::byte> page)
	{
		return page.size() == locator.blobSizeBytes && PageChecksum(page) == locator.checksum;
	}

	namespace {
#ifdef _WIN32
		class MappedContainerFile
		{
		public:
			~MappedContainerFile()
			{
				Close();
			}

			bool Open(const std::wstring& path)
			{
				if (valid && filePath == path) {
					return true;
				}

				Close();
				filePath = path;
				if (filePath.empty()) {
					return false;
				}
				// Served from the cache pack's view, which stays mapped for the process: nothing to open or unmap.
				if (CachePack::Entry packed{}; CachePack::Find(filePath, packed)) {
					ContainerHeader header{};
					if (packed.size < sizeof(header)) {
						return false;
					}
					std::memcpy(&header, packed.data, sizeof(header));
					if (!IsReadableContainer(header)) {
						return false;
					}
					data = packed.data;
					inCachePack = true;
					fileSize = packed.size;
					pageCount = header.pageCount;
					valid = true;
					return true;
				}

				fileHandle = CreateFileW(
					filePath.c_str(),
					GENERIC_READ,
					FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
					nullptr,
					OPEN_EXISTING,
					FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
					nullptr);
				if (fileHandle == INVALID_HANDLE_VALUE) {
					return false;
				}

				LARGE_INTEGER fileSizeLarge{};
				if (!GetFileSizeEx(fileHandle, &fileSizeLarge) || fileSizeLarge.QuadPart < static_cast<LONGLONG>(sizeof(ContainerHeader))) {
					Close();
					return false;
				}
				fileSize = static_cast<uint64_t>(fileSizeLarge.QuadPart);

				mappingHandle = CreateFileMappingW(fileHandle, nullptr, PAGE_READONLY, 0, 0, nullptr);
				if (mappingHandle == nullptr) {
					Close();
					return false;
				}

				const void* mappedView = MapViewOfFile(mappingHandle, FILE_MAP_READ, 0, 0, 0);
				if (mappedView == nullptr) {
					Close();
					return false;
				}
				data = static_cast<const std::byte*>(mappedView);

				ContainerHeader header{};
				std::memcpy(&header, data, sizeof(header));
				if (!IsReadableContainer(header)) {
					Close();
					return false;
				}

				pageCount = header.pageCount;
				valid = true;
				return true;
			}

			void Close()
			{
				if (data != nullptr && !inCachePack) {
					UnmapViewOfFile(data);
				}
				data = nullptr;
				inCachePack = false;
				if (mappingHandle != nullptr) {
					CloseHandle(mappingHandle);
					mappingHandle = nullptr;
				}
				if (fileHandle != INVALID_HANDLE_VALUE) {
					CloseHandle(fileHandle);
					fileHandle = INVALID_HANDLE_VALUE;
				}
				fileSize = 0;
				pageCount = 0;
				valid = false;
			}

			// Empty when the file does not have them.
			std::span<const std::byte> At(uint64_t offset, uint32_t bytes) const
			{
				return valid && offset <= fileSize && bytes <= fileSize - offset ? std::span(data + offset, bytes) : std::span<const std::byte>{};
			}

			bool ReadBlob(const ClusterLODGroupDiskLocator& locator, std::vector<std::byte>& outBlob) const
			{
				if (!valid || data == nullptr) {
					return false;
				}
				const uint64_t blobEnd = locator.blobOffset + static_cast<uint64_t>(locator.blobSizeBytes);
				if (blobEnd < locator.blobOffset || blobEnd > fileSize) {
					return false;
				}

				outBlob.resize(locator.blobSizeBytes);
				if (locator.blobSizeBytes != 0u) {
					std::memcpy(outBlob.data(), data + locator.blobOffset, locator.blobSizeBytes);
				}
				return PageIsIntact(locator, outBlob);
			}

			uint32_t PageCount() const
			{
				return pageCount;
			}

		private:
			std::wstring filePath;
			HANDLE fileHandle = INVALID_HANDLE_VALUE;
			HANDLE mappingHandle = nullptr;
			const std::byte* data = nullptr;
			bool inCachePack = false;
			uint64_t fileSize = 0;
			uint32_t pageCount = 0;
			bool valid = false;
		};
#endif

		bool ReadPageBlobDirect(std::ifstream& file,
			const ClusterLODGroupDiskLocator& locator,
			std::vector<std::byte>& outBlob)
		{
			if (locator.blobOffset > static_cast<uint64_t>((std::numeric_limits<std::streamoff>::max)())) {
				return false;
			}
			// Before the allocation: a damaged size can be 4 GB.
			file.seekg(0, std::ios::end);
			const std::streamoff fileSize = file.tellg();
			if (!file.good() || fileSize < 0 || locator.blobOffset > static_cast<uint64_t>(fileSize) ||
				locator.blobSizeBytes > static_cast<uint64_t>(fileSize) - locator.blobOffset) {
				return false;
			}
			file.seekg(static_cast<std::streamoff>(locator.blobOffset), std::ios::beg);
			if (!file.good()) {
				return false;
			}
			outBlob.resize(locator.blobSizeBytes);
			if (locator.blobSizeBytes != 0u) {
				file.read(reinterpret_cast<char*>(outBlob.data()), static_cast<std::streamsize>(locator.blobSizeBytes));
			}
			return file.good() && PageIsIntact(locator, outBlob);
		}

		std::wstring BuildCacheArtifactFileName(const CacheKey& key, uint64_t buildConfigHash, std::string_view extension)
		{
			size_t hashSeed = 0;
			boost::hash_combine(hashSeed, key.sourceIdentifier);
			boost::hash_combine(hashSeed, key.primPath);
			boost::hash_combine(hashSeed, key.subsetName);
			boost::hash_combine(hashSeed, buildConfigHash);
			boost::hash_combine(hashSeed, kSchemaVersion);

			std::stringstream ss;
			ss << "clod_" << std::hex << hashSeed << extension;
			return s2ws(ss.str());
		}

		template<typename T>
		bool TryGetByteSize(const std::vector<T>& values, uint32_t& outSizeBytes)
		{
			const uint64_t sizeBytes64 = static_cast<uint64_t>(values.size()) * static_cast<uint64_t>(sizeof(T));
			if (sizeBytes64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
				return false;
			}
			outSizeBytes = static_cast<uint32_t>(sizeBytes64);
			return true;
		}

		// Writes a file beside its place and then moves it there, so that no reader sees half of it. what: for messages.
		bool ReplaceCacheFile(const std::wstring& cachePath, std::initializer_list<std::span<const std::byte>> contents, std::string_view what)
		{
			static std::atomic<uint64_t> tempCounter{ 0 };
			static std::array<std::mutex, 64> replacementLocks;

			const std::filesystem::path finalPath(cachePath);
			std::wstringstream tempName;
			tempName << L".clodtemp."
					 << std::hash<std::thread::id>{}(std::this_thread::get_id())
					 << L"." << tempCounter.fetch_add(1, std::memory_order_relaxed)
					 << L".tmp";
			const auto tempPath = (finalPath.parent_path() / tempName.str()).wstring();
			auto cleanupTemp = [&tempPath]()
			{
				std::error_code cleanupEc;
				std::filesystem::remove(tempPath, cleanupEc);
			};
			{
				std::ofstream file(tempPath, std::ios::binary | std::ios::trunc);
				if (!file.is_open()) {
					spdlog::warn("Failed to open temporary {} file: {}", what, ws2s(tempPath));
					return false;
				}
				for (const std::span<const std::byte> bytes : contents) {
					if (!bytes.empty()) file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
				}
				if (!file.good()) {
					cleanupTemp();
					return false;
				}
			}

			CachePack::NoteFileChanged(cachePath);
			std::error_code ec;
			const auto lockIndex = std::hash<std::wstring>{}(cachePath) % replacementLocks.size();
			{
				std::scoped_lock lock(replacementLocks[lockIndex]);
				for (int attempt = 0; attempt < 16; ++attempt) {
					std::filesystem::remove(cachePath, ec);
					ec.clear();
					std::filesystem::rename(tempPath, cachePath, ec);
					if (!ec) {
						return true;
					}
					std::error_code existsEc;
					if (std::filesystem::exists(cachePath, existsEc)) {
						spdlog::debug("{} already exists after replace race: {}", what, ws2s(cachePath));
						cleanupTemp();
						return true;
					}

					if (attempt < 15) {
						std::this_thread::sleep_for(std::chrono::milliseconds(2));
					}
				}
				if (ec) {
					spdlog::warn("Failed to replace {} '{}' with '{}': {}",
						what, ws2s(cachePath), ws2s(tempPath), ec.message());
					cleanupTemp();
					return false;
				}
			}
			return true;
		}

		bool WriteMetadataBlob(const std::wstring& cachePath, const std::vector<std::byte>& blob)
		{
			struct { uint32_t magic = kMetadataMagic, version = kMetadataVersion; uint64_t blobSize = 0; } prefix;
			prefix.blobSize = blob.size();
			return ReplaceCacheFile(cachePath, { std::as_bytes(std::span(&prefix, 1u)), blob }, "CLod metadata");
		}

		// A metadata file's bytes held in memory (the cache pack): its prefix, then the blob.
		bool ParseMetadataFileBytes(std::span<const std::byte> file, std::vector<std::byte>& blob)
		{
			constexpr std::size_t kPrefixBytes = sizeof(uint32_t) * 2u + sizeof(uint64_t);
			uint32_t magic = 0;
			uint32_t version = 0;
			uint64_t blobSize = 0;
			if (file.size() < kPrefixBytes) {
				return false;
			}
			std::memcpy(&magic, file.data(), sizeof(magic));
			std::memcpy(&version, file.data() + sizeof(magic), sizeof(version));
			std::memcpy(&blobSize, file.data() + sizeof(magic) + sizeof(version), sizeof(blobSize));
			if (magic != kMetadataMagic || version != kMetadataVersion || blobSize > file.size() - kPrefixBytes) {
				return false;
			}
			blob.assign(file.data() + kPrefixBytes, file.data() + kPrefixBytes + blobSize);
			return true;
		}

		// A whole file, opened so that another thread or process can replace or delete it meanwhile. A std::ifstream does
		// not share deletion on Windows: a reader would make the writer's delete fail.
		bool ReadFileSharingDelete(const std::filesystem::path& path, std::vector<std::byte>& bytes)
		{
			bytes.clear();
#ifdef _WIN32
			const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
				nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
			if (file == INVALID_HANDLE_VALUE) {
				return false;
			}
			LARGE_INTEGER size{};
			bool ok = GetFileSizeEx(file, &size) && size.QuadPart >= 0 && size.QuadPart <= (std::numeric_limits<DWORD>::max)();
			if (ok) {
				bytes.resize(static_cast<std::size_t>(size.QuadPart));
				DWORD read = 0;
				ok = ReadFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &read, nullptr) && read == bytes.size();
			}
			CloseHandle(file);
			return ok;
#else
			std::ifstream file(path, std::ios::binary | std::ios::ate);
			if (!file.is_open()) {
				return false;
			}
			bytes.resize(static_cast<std::size_t>(file.tellg()));
			file.seekg(0);
			file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
			return file.good();
#endif
		}

		// Deletes a file that others may hold open for a moment. True when it is gone.
		bool RemoveFileWithRetry(const std::filesystem::path& path, std::error_code& ec)
		{
			constexpr int kAttempts = 50;
			for (int attempt = 0; attempt < kAttempts; ++attempt) {
				ec.clear();
				std::filesystem::remove(path, ec);
				if (!ec) {
					return true;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(2));
			}
			return false;
		}

		bool ReadMetadataBlob(const std::wstring& cachePath, std::vector<std::byte>& blob)
		{
			if (CachePack::Entry packed{}; CachePack::Find(cachePath, packed)) {
				return ParseMetadataFileBytes({ packed.data, static_cast<std::size_t>(packed.size) }, blob);
			}
			std::vector<std::byte> file;
			return ReadFileSharingDelete(cachePath, file) && ParseMetadataFileBytes(file, blob);
		}

		template<typename T>
		bool WriteVectorRaw(std::ofstream& file, const std::vector<T>& values)
		{
			if (values.empty()) {
				return true;
			}
			file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
			return file.good();
		}

		// Writes the part's pages one behind the other, and fills in the index what is known only then.
		bool SaveContainerPayload(const std::wstring& containerPath, const PartEncoder& encoder, size_t tablePages, PartIndex& outIndex)
		{
			ZoneScopedN("CLodCache::SaveContainerPayload");
			outIndex = encoder.Index();
			TracyPlot("CLOD.Cache.SaveContainer.Pages", static_cast<int64_t>(outIndex.pages.size()));

			CachePack::NoteFileChanged(containerPath);
			std::ofstream file(containerPath, std::ios::binary | std::ios::trunc);
			if (!file.is_open()) {
				return false;
			}

			ContainerHeader header{};
			header.entryCount = encoder.EntryCount();
			header.pageCount = static_cast<uint32_t>(tablePages);
			header.contentHash = 0x434C4F4450414745ull; // "CLODPAGE"
			file.write(reinterpret_cast<const char*>(&header), sizeof(header));
			uint64_t offset = sizeof(header);
			for (uint32_t entry = 0; entry < encoder.EntryCount(); ++entry) {
				const std::vector<std::byte> page = encoder.Page(entry);
				header.contentHash = HashPageBytes(header.contentHash, page);
				file.write(reinterpret_cast<const char*>(page.data()), static_cast<std::streamsize>(page.size()));
				if (!file.good()) return false;
				outIndex.pages[entry].offset = offset;
				outIndex.pages[entry].bytes = static_cast<uint32_t>(page.size());
				outIndex.pages[entry].checksum = PageChecksum(page);
				offset += page.size();
			}
			TracyPlot("CLOD.Cache.SaveContainer.Bytes", static_cast<int64_t>(offset));

			if (header.contentHash == 0u) header.contentHash = 1u;
			outIndex.contentHash = header.contentHash;
			file.seekp(0, std::ios::beg);
			file.write(reinterpret_cast<const char*>(&header), sizeof(header));
			return file.good();
		}

		template<typename T>
		bool ReadVectorRaw(std::ifstream& file, uint32_t sizeBytes, std::vector<T>& outValues)
		{
			if ((sizeBytes % sizeof(T)) != 0u) {
				return false;
			}
			outValues.resize(static_cast<size_t>(sizeBytes / sizeof(T)));
			if (sizeBytes == 0u) {
				return true;
			}
			file.read(reinterpret_cast<char*>(outValues.data()), static_cast<std::streamsize>(sizeBytes));
			return file.good();
		}

		std::mutex& MetadataMemoryCacheMutex()
		{
			static std::mutex mutex;
			return mutex;
		}

		std::unordered_map<std::wstring, std::shared_ptr<const CacheData>>& MetadataMemoryCache()
		{
			static std::unordered_map<std::wstring, std::shared_ptr<const CacheData>> cache;
			return cache;
		}

		std::shared_ptr<const CacheData> TryLoadMetadataFromMemoryCache(const std::wstring& cachePath)
		{
			std::lock_guard lock(MetadataMemoryCacheMutex());
			const auto it = MetadataMemoryCache().find(cachePath);
			return it != MetadataMemoryCache().end() ? it->second : nullptr;
		}

		std::shared_ptr<const CacheData> StoreMetadataInMemoryCache(const std::wstring& cachePath, CacheData data)
		{
			std::shared_ptr<const CacheData> cached = std::make_shared<CacheData>(std::move(data));
			std::lock_guard lock(MetadataMemoryCacheMutex());
			MetadataMemoryCache().insert_or_assign(cachePath, cached);
			return cached;
		}

		void EraseMetadataFromMemoryCache(const std::wstring& cachePath)
		{
			std::lock_guard lock(MetadataMemoryCacheMutex());
			MetadataMemoryCache().erase(cachePath);
		}

		// The entries readers found damaged, by metadata file name: a line "+name" when one is found, "-name" when it was replaced.
		// Lines are only appended, so a reader and a writer never rewrite each other's.
		class DamagedEntries
		{
		public:
			static DamagedEntries& Get()
			{
				static DamagedEntries entries;
				return entries;
			}

			// Without a mark, which is nearly always, this costs one atomic load.
			bool Any() const
			{
				return m_any.load(std::memory_order_acquire);
			}

			bool Contains(const std::wstring& metadataFileName)
			{
				if (!Any()) {
					return false;
				}
				std::lock_guard lock(m_mutex);
				return m_marked.contains(ws2s(metadataFileName));
			}

			// Counts from the next process on. False when this process already noted the entry.
			bool Note(const std::wstring& metadataFileName)
			{
				const std::string name = ws2s(metadataFileName);
				std::lock_guard lock(m_mutex);
				return !m_marked.contains(name) && m_found.insert(name).second && Append('+', name);
			}

			void Replaced(const std::wstring& metadataFileName)
			{
				const std::string name = ws2s(metadataFileName);
				std::lock_guard lock(m_mutex);
				const bool marked = m_marked.erase(name) != 0u;
				const bool found = m_found.erase(name) != 0u;
				if (marked || found) {
					(void)Append('-', name);
				}
				m_any.store(!m_marked.empty(), std::memory_order_release);
			}

		private:
			DamagedEntries()
			{
				std::ifstream file(Path());
				std::string line;
				while (std::getline(file, line)) {
					if (line.size() < 2u) {
						continue;
					}
					if (line[0] == '+') {
						m_marked.insert(line.substr(1u));
					}
					else if (line[0] == '-') {
						m_marked.erase(line.substr(1u));
					}
				}
				m_any.store(!m_marked.empty(), std::memory_order_release);
			}

			static std::filesystem::path Path()
			{
				return GetCacheRootPath() / L"clod" / L"damaged_entries.txt";
			}

			static bool Append(char sign, const std::string& name)
			{
				std::ofstream file(Path(), std::ios::app);
				file << sign << name << '\n';
				file.flush();
				if (!file.good()) {
					spdlog::warn("Could not note a damaged or replaced CLod cache entry in '{}'", ws2s(Path().wstring()));
					return false;
				}
				return true;
			}

			std::mutex m_mutex;
			std::unordered_set<std::string> m_marked; // by earlier processes, and not replaced since
			std::unordered_set<std::string> m_found;  // by this one
			std::atomic<bool> m_any{ false };
		};

	}

	namespace {
		// What an entry's pages say about the entry and the parts it names, where its readers look for it.
		void SetContentOfReferences(CacheData& data)
		{
			data.prebuiltData.cacheSource.contentHash = data.partIndex.contentHash;
			for (size_t i = 0; i < data.prebuiltData.externalParts.size() && i < data.partIndex.referenceContent.size(); ++i) {
				data.prebuiltData.externalParts[i].content = data.partIndex.referenceContent[i];
			}
		}

		bool SaveImpl(const CacheKey& key, uint64_t buildConfigHash, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload, ClusterLODPrebuiltData* outSavedPrebuiltData)
		{
			ZoneScopedN("CLodCache::SaveImpl");
			const CacheLookup lookup = BuildCacheLookup(key, buildConfigHash);
			if (std::filesystem::exists(lookup.metadataPath)) {
				// An entry that loads is never overwritten. One that does not would be rebuilt on every run if it stayed.
				if (IsCacheOnlyMode() || TryLoad(key, buildConfigHash)) {
					spdlog::warn("Skipping CLod cache save because the entry already exists: {}", ws2s(lookup.metadataPath));
					return false;
				}
				spdlog::info("Replacing a CLod cache entry that does not load: {}", ws2s(lookup.metadataPath));
				if (!Remove(key, buildConfigHash)) {
					return false;
				}
			}

			spdlog::debug("CLodCache::SaveImpl  metadata='{}' container='{}'",
				ws2s(lookup.metadataPath), ws2s(lookup.containerPath));

			static const std::vector<std::vector<std::byte>> noPages;
			const std::vector<std::vector<std::byte>>& pages = payload.meshPageBlobs != nullptr ? *payload.meshPageBlobs : noPages;
			std::string encodeError;
			const std::unique_ptr<PartEncoder> encoder = PartEncoder::Create(prebuiltData, pages, CachedParts(), encodeError);
			if (encoder == nullptr) {
				spdlog::error("CLod cache entry '{}' '{}' cannot be written: {}", key.sourceIdentifier, key.primPath, encodeError);
				return false;
			}

			{
				std::error_code ec; // BuildCacheLookup does not create the entry's directory.
				std::filesystem::create_directories(std::filesystem::path(lookup.containerPath).parent_path(), ec);
			}
			PartIndex partIndex;
			if (!SaveContainerPayload(lookup.containerPath, *encoder, pages.size(), partIndex)) {
				spdlog::warn("Failed to write CLod container payload: {}", ws2s(lookup.containerPath));
				return false;
			}

			ClusterLODCacheSource cacheSource = prebuiltData.cacheSource;
			cacheSource.sourceIdentifier = key.sourceIdentifier;
			cacheSource.primPath = key.primPath;
			cacheSource.subsetName = key.subsetName;
			cacheSource.buildConfigHash = buildConfigHash;
			cacheSource.containerFileName = lookup.containerFileName;

			std::vector<std::byte> blob;
			{
				ZoneScopedN("CLodCache::SaveImpl::SerializeMetadata");
				blob = SerializeMetadata(buildConfigHash, prebuiltData, partIndex, cacheSource);
			}
			TracyPlot("CLOD.Cache.MetadataBytes", static_cast<int64_t>(blob.size()));
			{
				ZoneScopedN("CLodCache::SaveImpl::WriteMetadata");
				if (!WriteMetadataBlob(lookup.metadataPath, blob)) {
					spdlog::warn("Failed to write CLod cache metadata: {}", ws2s(lookup.metadataPath));
					return false;
				}
			}
			DamagedEntries::Get().Replaced(lookup.metadataFileName);

			CacheData savedData{};
			savedData.schemaVersion = kSchemaVersion;
			savedData.buildConfigHash = buildConfigHash;
			savedData.prebuiltData = prebuiltData;
			savedData.prebuiltData.pageDiskLocators = PageLocators(partIndex, pages.size());
			savedData.prebuiltData.partPages = PartPages(savedData.prebuiltData, partIndex);
			savedData.partIndex = std::move(partIndex);
			savedData.prebuiltData.cacheSource = cacheSource;
			// As a reader sets them (Load): the entry may be loaded from memory next.
			SetContentOfReferences(savedData);

			// For tests: what is written is read again and held against the format's rules.
			static const bool validate = !GetClusterLODEnvironmentVariable("ORGCLOD_VALIDATE_SAVES").empty();
			if (validate) {
				const std::vector<std::string> findings = ValidateContainer(savedData, lookup.containerPath, CachedParts());
				for (const std::string& finding : findings) spdlog::error("CLod cache entry '{}' '{}' is not valid: {}", key.sourceIdentifier, key.primPath, finding);
				if (!findings.empty()) {
					Remove(key, buildConfigHash);
					return false;
				}
			}

			if (outSavedPrebuiltData != nullptr) {
				*outSavedPrebuiltData = savedData.prebuiltData;
			}

			StoreMetadataInMemoryCache(lookup.metadataPath, std::move(savedData));

			return true;
		}
	}

	namespace {
		// Every output-affecting setting but the host word, by value (floats by their bits). A new field of ClusterLODBuilderSettings
		// that changes what is built goes here.
		uint64_t HashBuilderSettings(const ClusterLODBuilderSettings& settings)
		{
			size_t seed = 0x5345'5454u; // "SETT"
			const auto add = [&seed](auto value) {
				if constexpr (std::is_same_v<decltype(value), float>) {
					boost::hash_combine(seed, std::bit_cast<uint32_t>(value));
				}
				else {
					boost::hash_combine(seed, static_cast<uint32_t>(value));
				}
			};
			add(settings.disableSloppyFallback);
			add(settings.disableSloppyFallback && settings.sloppyLastResort); // only acts without the global fallback
			add(settings.disableSloppyFallback && settings.sloppyLastResort && settings.sloppyLastResortRejected);
			add(settings.disableSloppyFallback && settings.sloppyLastResort && settings.sloppyLastResortFit);
			add(settings.disableSloppyFallback && settings.sloppyLastResort ? settings.sloppyLastResortErrorFactor : 0.0f);
			add(settings.sloppyFallbackErrorFactor);
			add(settings.lodErrorMergePrevious);
			add(settings.lodErrorMergeAdditive);
			add(settings.partitionSizeFloor);
			add(std::clamp(settings.nodeBoneLimit, 1u, CLOD_NODE_BONE_LIMIT_HARD_MAX));
			add(settings.preserveImportedNormals);
			add(settings.smoothSourceNormals);
			add(settings.enableNormalAttributeSimplification);
			add(settings.simplifyPermissive);
			add(settings.normalAttributeWeight);
			add(settings.simplifyTangentWeight);
			add(settings.simplifyTangentSignWeight);
			add(settings.simplifyValidation);
			add(settings.simplifyValidationRetries);
			add(settings.simplifyValidationFoldAngle);
			add(settings.simplifyValidationFoldArea);
			add(settings.simplifyValidationShadingAngle);
			add(settings.simplifyValidationShadingArea);
			add(settings.simplifyValidationRadiusScale);
			add(settings.simplifyValidationCoverageArea);
			add(settings.simplifyUpdate);
			add(settings.simplifyUpdatePositions);
			add(settings.simplifyUpdateRefitAngle);
			add(settings.simplifyUpdateMeasuredError);
			add(settings.simplifyUpdateUvTransfer);
			add(settings.simplifyOptimal);
			add(settings.simplifyOptimalSheetAngle);
			add(settings.simplifyOptimalFlipAngle);
			add(settings.simplifyOptimalPreserveFolds);
			add(settings.simplifyOptimalMoves);
			add(settings.lodErrorChannels);
			add(settings.lodErrorChannelsTexture);
			add(settings.lodErrorChannelsTextureSlide);
			add(settings.lodErrorChannelsTextureColor);
			add(settings.lodErrorChannelsTextureColorFootprint);
			add(settings.lodErrorChannelsTextureColorAll);
			add(settings.lodErrorChannelsTextureRemap);
			add(settings.lodErrorChannelsTextureRemapTexel);
			add(settings.lodErrorChannelsTextureRemapMaxNodes);
			add(settings.lodErrorChannelsTextureRemapLayout);
			add(settings.lodErrorChannelsTextureRemapCellMiss);
			add(settings.lodErrorChannelsTextureRemapReserve);
			add(settings.lodNormalSpread);
			add(settings.lodNormalSpreadFootprint);
			add(settings.lodNormalSpreadSampleCap);
			add(settings.simplifyTopology);
			add(settings.simplifyTopologyRetries);
			add(settings.simplifyTopologyRelaxUv);
			add(settings.simplifyTopologyUpdateFallback);
			add(settings.simplifyTopologyTextureArea);
			add(settings.simplifyTopologyTextureSlide);
			add(settings.simplifyTopologyTextureCharts);
			add(settings.simplifyTopologyTextureTexels);
			add(settings.simplifyTopologyTextureResolution);
			add(settings.simplifyTopologyTextureColor);
			// Build cost: the side-aware match's shell and the sample counts, by the values the builder uses.
			const uint32_t facingGrid = ClusterLODMatchFacingGrid(settings);
			add(settings.simplifyMatchReach);
			add(facingGrid != 0u ? 0u : std::min(settings.simplifyMatchCandidates, 32u));
			add(facingGrid);
			add(settings.simplifyUpdateFitSamples & 31u);
			const auto areaSamples = [](uint32_t requested) { return requested == 1u || requested == 2u ? requested : 4u; };
			add(areaSamples(settings.lodErrorChannelsSamples));
			add(areaSamples(settings.simplifyValidationSamples));
			if (settings.simplifyUpdateRefitCheck > 0.0f)
			{
				add(std::min(settings.simplifyUpdateRefitCheck, 180.0f));
			}
			add(settings.coveragePreservationMode);
			add(settings.voxelGridBaseResolution);
			add(settings.voxelMinResolution);
			add(settings.voxelRaysPerCell);
			add(settings.voxelFallbackScalingFactor);
			add(settings.voxelFallbackMaxRetryCount);
			add(settings.voxelFallbackGrowthFactor);
			add(settings.voxelFallbackAcceptanceBias);
			add(settings.voxelFallbackOpacityThreshold);
			add(settings.voxelTailMaxLevels);
			add(settings.voxelTailGrowthFactor);
			add(settings.voxelSurfaceLossLimit);
			add(settings.doubleSidedVoxelSourceNormals);
			add(settings.voxelFork);
			add(settings.voxelForkStallRatio);
			add(settings.voxelForkMinTriangles);
			add(settings.voxelForkDoubleSidedOnly);
			add(settings.voxelForkSurfaceLoss);
			if (settings.lockExteriorEdges)
			{
				add(settings.lockExteriorEdges);
			}
			return seed;
		}
	}

	uint64_t ComputeBuildConfigHash(std::string_view assetIdentifier)
	{
		// The builder revision that every entry in use has at least. Raise it to kBuilderRevision only when a change of the builder
		// concerns every entry; otherwise OutdatedByBuilder tells the outdated ones apart.
		constexpr uint32_t kOldestBuilderRevision = 10u;

		// The effective settings: the defaults, the asset's rule in the settings document, then the environment. So a variable or a
		// rule that sets a default keys the same caches as leaving it unset, and tuning one asset invalidates only its own. They
		// depend on the asset only through its rule (and on there being one), and this runs for every mesh of every cached asset,
		// while reading the environment takes the CRT's process-wide lock: each worker works them out once per rule. The environment
		// is fixed before the renderer starts.
		thread_local std::unordered_map<uint64_t, uint64_t> settingsHashes;
		const uint64_t rule = assetIdentifier.empty() ? 1u : GetCLodAssetSettingsHash(assetIdentifier);
		const auto [settingsHash, inserted] = settingsHashes.try_emplace(rule);
		if (inserted) settingsHash->second = HashBuilderSettings(GetDefaultBuilderSettings(assetIdentifier));

		size_t seed = 0;
		boost::hash_combine(seed, kOldestBuilderRevision);
		boost::hash_combine(seed, kSchemaVersion);
		boost::hash_combine(seed, CLOD_PAGE_LAYOUT_HASH);
		boost::hash_combine(seed, settingsHash->second);
		return static_cast<uint64_t>(seed);
	}

	uint64_t BuilderSettingsCacheKey(ClusterLODBuilderSettings settings, std::string_view assetIdentifier)
	{
		ClusterLODBuilderSettings defaults = GetDefaultBuilderSettings(assetIdentifier);
		settings.doubleSidedVoxelSourceNormals = defaults.doubleSidedVoxelSourceNormals = false; // MeshCacheIdentity has its own field for it
		const uint64_t hash = HashBuilderSettings(settings);
		return hash == HashBuilderSettings(defaults) ? 0u : std::max<uint64_t>(hash, 1u);
	}

	std::wstring BuildCacheFileName(const CacheKey& key, uint64_t buildConfigHash)
	{
		return BuildCacheArtifactFileName(key, buildConfigHash, ".clodmeta");
	}

	CacheLookup BuildCacheLookup(const CacheKey& key, uint64_t buildConfigHash)
	{
		CacheLookup lookup{};
		lookup.key = key;
		lookup.buildConfigHash = buildConfigHash;
		lookup.metadataFileName = BuildCacheArtifactFileName(key, buildConfigHash, ".clodmeta");
		// Paths only: a lookup is mostly a read, and creating each entry's directory here put a filesystem call under
		// GetCacheFilePath's process-wide mutex into every first load of a mesh (14 ms a merged root on a cold
		// directory, with every scene-preparation thread queued behind it). Writers create the directory (SaveImpl).
		lookup.metadataPath = BuildCacheFilePathByKey(lookup.metadataFileName, key.sourceIdentifier, key.primPath);
		lookup.containerFileName = BuildCacheArtifactFileName(key, buildConfigHash, ".clodbin");
		lookup.containerPath = BuildCacheFilePathByKey(lookup.containerFileName, key.sourceIdentifier, key.primPath);
		return lookup;
	}

	std::wstring GetCacheFilePathForSource(const std::wstring& fileName, const std::string& sourceIdentifier)
	{
		return GetCacheFilePathBySource(fileName, sourceIdentifier);
	}

	std::filesystem::path RelativeMetadataPath(const CacheKey& key, uint64_t buildConfigHash)
	{
		const std::wstring directory = key.primPath == kMergedMeshPrimPath ? std::wstring(kMergedMeshSubdirectory) : BuildSceneCacheSubdirectory(key.sourceIdentifier);
		return std::filesystem::path(directory) / BuildCacheFileName(key, buildConfigHash);
	}

	// keep: in memory, for whoever loads it next.
	static std::shared_ptr<CacheData> Load(const CacheKey& key, uint64_t expectedBuildConfigHash, bool keep)
	{
		ZoneScopedN("CLodCache::TryLoad");
		const CacheLookup lookup = BuildCacheLookup(key, expectedBuildConfigHash);
		if (key.primPath != kMergedMeshPrimPath && !IsCacheOnlyMode() && DamagedEntries::Get().Contains(lookup.metadataFileName)) {
			spdlog::info("CLod cache entry '{}' '{}' has a damaged page: it is built again", key.sourceIdentifier, key.primPath);
			return nullptr;
		}
		if (auto memoryCached = TryLoadMetadataFromMemoryCache(lookup.metadataPath)) {
			if (memoryCached->buildConfigHash == expectedBuildConfigHash &&
				memoryCached->schemaVersion == kSchemaVersion) {
				return keep ? std::const_pointer_cast<CacheData>(memoryCached) : std::make_shared<CacheData>(*memoryCached);
			}
		}
		// ReadMetadataBlob reads the pack first: only a loose file needs the existence check, which is a filesystem call.
		if (CachePack::Entry packed{}; !CachePack::Find(lookup.metadataPath, packed) && !std::filesystem::exists(lookup.metadataPath)) {
			return nullptr;
		}

		CacheData out;
		std::vector<std::byte> bytes;
		{
			ZoneScopedN("CLodCache::TryLoad::ReadMetadata");
			if (!ReadMetadataBlob(lookup.metadataPath, bytes)) {
				spdlog::warn("Failed to deserialize CLod cache blob: {}", ws2s(lookup.metadataPath));
				return nullptr;
			}
		}
		++(key.primPath == kMergedMeshPrimPath ? g_readCounts.mergedMeshes : g_readCounts.entries);
		TracyPlot("CLOD.Cache.LoadMetadataBytes", static_cast<int64_t>(bytes.size()));
		{
			ZoneScopedN("CLodCache::TryLoad::DeserializeMetadata");
			if (!DeserializeMetadata(bytes, out)) {
				spdlog::warn("Failed to deserialize CLod cache blob: {}", ws2s(lookup.metadataPath));
				return nullptr;
			}
		}

		if (out.buildConfigHash != expectedBuildConfigHash || out.schemaVersion != kSchemaVersion || OutdatedByBuilder(out)) {
			return nullptr;
		}

		if (out.prebuiltData.cacheSource.sourceIdentifier.empty()) {
			out.prebuiltData.cacheSource.sourceIdentifier = key.sourceIdentifier;
		}
		if (out.prebuiltData.cacheSource.primPath.empty()) {
			out.prebuiltData.cacheSource.primPath = key.primPath;
		}
		if (out.prebuiltData.cacheSource.subsetName.empty()) {
			out.prebuiltData.cacheSource.subsetName = key.subsetName;
		}
		if (out.prebuiltData.cacheSource.buildConfigHash == 0) {
			out.prebuiltData.cacheSource.buildConfigHash = expectedBuildConfigHash;
		}
		if (out.prebuiltData.cacheSource.containerFileName.empty()) {
			out.prebuiltData.cacheSource.containerFileName = lookup.containerFileName;
		}
		SetContentOfReferences(out);

		const uint32_t pageCount = out.prebuiltData.voxelPageBase + out.prebuiltData.voxelPageCount;
		// An assembly whose placements all stay open has no pages of clusters: only those of its hierarchy.
		const bool hasContainerLocators = (pageCount > 0u || !out.prebuiltData.externalParts.empty()) && out.prebuiltData.pageDiskLocators.size() == pageCount;
		if (hasContainerLocators) {
			return keep ? std::const_pointer_cast<CacheData>(StoreMetadataInMemoryCache(lookup.metadataPath, std::move(out))) : std::make_shared<CacheData>(std::move(out));
		}

		spdlog::warn(
			"CLod cache '{}' is missing disk locator metadata for {} mesh pages; treating as cache miss.",
			ws2s(lookup.metadataPath),
			pageCount);
		return nullptr;
	}

	static std::shared_ptr<const CacheData> LoadShared(const CacheKey& key, uint64_t expectedBuildConfigHash)
	{
		return Load(key, expectedBuildConfigHash, true);
	}

	std::optional<ClusterLODPrebuiltData> TryLoadReferenced(const ClusterLODCacheSource& source)
	{
		try {
			const std::shared_ptr<CacheData> loaded = Load({ source.sourceIdentifier, source.primPath, source.subsetName }, source.buildConfigHash, false);
			return loaded ? std::optional(std::move(loaded->prebuiltData)) : std::nullopt;
		} catch (const std::exception& e) { // the name comes from a file, which can be damaged: it may not even be text
			spdlog::warn("A CLod cache entry could not be looked up: {}", e.what());
			return std::nullopt;
		}
	}

	bool HasWholeContainer(const ClusterLODPrebuiltData& entry)
	{
		uint64_t end = 0;
		for (const ClusterLODGroupDiskLocator& page : entry.pageDiskLocators) end = std::max(end, page.blobOffset + page.blobSizeBytes);
		const std::filesystem::path path = ResolveContainerPath(entry.cacheSource);
		if (CachePack::Entry packed{}; CachePack::Find(path, packed)) return packed.size >= end;
		std::error_code error;
		const uint64_t size = std::filesystem::file_size(path, error);
		return !error && size >= end;
	}

	std::string FindMissingReferencedPart(const ClusterLODPrebuiltData& mesh)
	{
		for (const ClusterLODExternalPart& part : mesh.externalParts) {
			if (part.content == 0u) continue; // no portal leads into it
			const std::optional<ClusterLODPrebuiltData> found = TryLoadReferenced({ .sourceIdentifier = part.sourceIdentifier, .primPath = part.primPath,
				.subsetName = part.subsetName, .buildConfigHash = part.buildConfigHash });
			const char* const reason = !found ? "is missing" : found->cacheSource.contentHash != part.content || found->nodes.size() != part.nodeCount ? "was built again" :
				!HasWholeContainer(*found) ? "has lost its container, or some of it" : nullptr;
			if (reason != nullptr) return std::format("part '{}' {} {}", part.sourceIdentifier, part.primPath, reason);
		}
		return {};
	}

	std::span<const std::byte> OpenedPart::Page(uint32_t page) const
	{
		std::span<const std::byte> bytes;
		if (page >= m_tables.pageDiskLocators.size() || !m_container->GetBlob(m_tables.pageDiskLocators[page].blobOffset, m_tables.pageDiskLocators[page].blobSizeBytes, bytes)) return {};
		return bytes;
	}

	std::shared_ptr<const OpenedPart> OpenPart(const ClusterLODCacheSource& source, std::string* outError)
	{
		const auto fail = [&](std::string error) -> std::shared_ptr<const OpenedPart> {
			if (outError) *outError = std::move(error);
			return nullptr;
		};
		const std::shared_ptr<CacheData> loaded = Load({ source.sourceIdentifier, source.primPath, source.subsetName }, source.buildConfigHash, false);
		if (!loaded) return fail("its cache entry is missing");
		const std::shared_ptr<OpenedPart> part(new OpenedPart());
		if (!AcquireMappedContainer(ResolveContainerPath(loaded->prebuiltData.cacheSource), static_cast<uint32_t>(loaded->prebuiltData.pageDiskLocators.size()), part->m_container)) {
			return fail("its container is unavailable");
		}
		const auto page = [&](uint32_t entry) {
			std::span<const std::byte> bytes;
			const PartIndexPage& place = loaded->partIndex.pages[entry];
			return part->m_container->GetBlob(place.offset, place.bytes, bytes) ? bytes : std::span<const std::byte>();
		};
		if (std::string error = ReadPart(loaded->prebuiltData, loaded->partIndex, page, part->m_tables); !error.empty()) return fail(std::move(error));
		part->m_index = loaded->partIndex;
		return part;
	}

	std::optional<CacheData> TryLoad(const CacheKey& key, uint64_t expectedBuildConfigHash)
	{
		const std::shared_ptr<const CacheData> loaded = LoadShared(key, expectedBuildConfigHash);
		return loaded ? std::optional(*loaded) : std::nullopt;
	}

	std::vector<std::string> ValidateContainer(const CacheData& data, const std::filesystem::path& containerPath, const ReferencedPartSource& references, size_t maxFindings,
		const std::function<void(std::span<const std::byte> page)>& visit)
	{
#ifdef _WIN32
		MappedContainerFile container;
		if (!container.Open(containerPath.wstring())) return { "the container cannot be read" };
		const auto page = [&](uint32_t entry) { return container.At(data.partIndex.pages[entry].offset, data.partIndex.pages[entry].bytes); };
		std::vector<std::string> findings = ValidatePart(data.prebuiltData, data.partIndex, page, references, maxFindings);
		if (findings.empty()) {
			ClusterLODPrebuiltData read;
			if (std::string error = ReadPart(data.prebuiltData, data.partIndex, page, read); !error.empty()) findings.push_back("read from its pages: " + error);
			else findings = FindReadDifferences(read, data.prebuiltData);
		}
		for (uint32_t entry = 0; visit && findings.empty() && entry < data.partIndex.pages.size(); ++entry) visit(page(entry));
		return findings;
#else
		return { "containers are only mapped on Windows" };
#endif
	}

	ReferencedPartSource CachedParts()
	{
		return [](const ClusterLODExternalPart& part) -> ReferencedPart {
			const std::shared_ptr<const CacheData> loaded = LoadShared({ part.sourceIdentifier, part.primPath, part.subsetName }, part.buildConfigHash);
			if (!loaded) return {};
			return { &loaded->prebuiltData, &loaded->partIndex, loaded };
		};
	}

	namespace {
		bool IsCurrentMetadataBlob(const std::vector<std::byte>& bytes, const std::wstring& fileName)
		{
			CacheData data;
			if (!DeserializeMetadata(bytes, data)) {
				return false; // another schema
			}
			if (OutdatedByBuilder(data)) {
				return false;
			}
			const ClusterLODCacheSource& source = data.prebuiltData.cacheSource;
			if (source.sourceIdentifier.empty()) {
				return false;
			}
			const uint64_t buildConfigHash = ComputeBuildConfigHash(source.sourceIdentifier);
			if (data.buildConfigHash != buildConfigHash) {
				return false;
			}
			const CacheKey key{ source.sourceIdentifier, source.primPath, source.subsetName };
			return BuildCacheFileName(key, buildConfigHash) == fileName;
		}
	}

	bool IsCurrentMetadataFile(const std::filesystem::path& metadataPath)
	{
		std::vector<std::byte> bytes;
		return ReadMetadataBlob(metadataPath.wstring(), bytes) && IsCurrentMetadataBlob(bytes, metadataPath.filename().wstring());
	}

	bool IsCurrentMetadata(std::span<const std::byte> fileBytes, const std::wstring& fileName)
	{
		std::vector<std::byte> bytes;
		return ParseMetadataFileBytes(fileBytes, bytes) && IsCurrentMetadataBlob(bytes, fileName);
	}

	uint64_t CurrentSettingsFingerprint()
	{
		size_t seed = static_cast<size_t>(ComputeBuildConfigHash({}));
		boost::hash_combine(seed, GetCLodAssetSettingsConfigHash());
		boost::hash_combine(seed, kBuilderRevision);
		return static_cast<uint64_t>(seed);
	}

	bool Save(const CacheKey& key, const CacheData& data)
	{
		if (data.schemaVersion != kSchemaVersion) {
			return false;
		}
		ClusterLODCacheBuildPayload payload{};
		return SaveImpl(key, data.buildConfigHash, data.prebuiltData, payload, nullptr);
	}

	bool Save(const CacheKey& key, uint64_t buildConfigHash, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload)
	{
		return SaveImpl(key, buildConfigHash, prebuiltData, payload, nullptr);
	}

	bool Save(const CacheKey& key, uint64_t buildConfigHash, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload, ClusterLODPrebuiltData* outSavedPrebuiltData)
	{
		return SaveImpl(key, buildConfigHash, prebuiltData, payload, outSavedPrebuiltData);
	}

	bool LoadGroupPayload(const CacheData& cacheData, uint32_t groupLocalIndex, LoadedGroupPayload& outPayload)
	{
		const auto& prebuilt = cacheData.prebuiltData;
		if (groupLocalIndex >= prebuilt.groups.size()) {
			return false;
		}
		uint32_t pageCount = 0u;
		const std::wstring containerPath = ResolveContainerPath(prebuilt.cacheSource);
		if (!ReadContainerPageCount(prebuilt.cacheSource, pageCount) || pageCount != prebuilt.pageDiskLocators.size()) {
			return false;
		}
		const ClusterLODGroup& group = prebuilt.groups[groupLocalIndex];
		if (groupLocalIndex < prebuilt.groupChunks.size()) {
			outPayload.groupChunkMetadata = prebuilt.groupChunks[groupLocalIndex];
		}
		std::vector<uint32_t> meshPageIndices;
		if (groupLocalIndex + 1u < prebuilt.groupPageReferenceOffsets.size()) {
			const uint32_t refBegin = prebuilt.groupPageReferenceOffsets[groupLocalIndex];
			const uint32_t refEnd = prebuilt.groupPageReferenceOffsets[groupLocalIndex + 1u];
			if (refBegin <= refEnd && refEnd <= prebuilt.groupPageReferences.size()) {
				meshPageIndices.assign(prebuilt.groupPageReferences.begin() + refBegin, prebuilt.groupPageReferences.begin() + refEnd);
			}
		}
		if (!meshPageIndices.empty()) {
			if (meshPageIndices.size() != group.pageCount ||
				std::any_of(meshPageIndices.begin(), meshPageIndices.end(), [&](uint32_t pageIndex) { return pageIndex >= prebuilt.pageDiskLocators.size(); })) {
				return false;
			}
			return LoadMeshPagesSelectiveMapped(
				containerPath,
				std::span<const ClusterLODGroupDiskLocator>(prebuilt.pageDiskLocators.data(), prebuilt.pageDiskLocators.size()),
				std::span<const uint32_t>(meshPageIndices.data(), meshPageIndices.size()),
				{},
				outPayload);
		}
		const uint64_t groupPageEnd = static_cast<uint64_t>(group.pageMapBase) + static_cast<uint64_t>(group.pageCount);
		if (groupPageEnd > prebuilt.pageDiskLocators.size()) {
			return false;
		}
		return LoadMeshPagesSelectiveMapped(
			containerPath,
			std::span<const ClusterLODGroupDiskLocator>(prebuilt.pageDiskLocators.data(), prebuilt.pageDiskLocators.size()),
			group.pageMapBase,
			group.pageCount,
			{},
			outPayload);
	}

	std::wstring ResolveContainerPath(const ClusterLODCacheSource& cacheSource)
	{
		if (cacheSource.containerFileName.empty()) {
			return {};
		}

		// The serialized filename is the authoritative locator. Rebuilding the
		// metadata and container identities here duplicated hashing/formatting and
		// entered the write-side directory creation lock for every mesh.
		return BuildCacheFilePathByKey(cacheSource.containerFileName, cacheSource.sourceIdentifier, cacheSource.primPath);
	}

	CacheKey MergedMeshCacheKey(std::string_view assetKey)
	{
		return CacheKey{ std::string(assetKey), std::string(kMergedMeshPrimPath), "" };
	}

	uint64_t MergedMeshBuildConfigHash(std::string_view assetKey)
	{
		return ComputeBuildConfigHash(assetKey);
	}

	std::optional<CacheData> TryLoadMergedMesh(std::string_view assetKey)
	{
		return TryLoad(MergedMeshCacheKey(assetKey), MergedMeshBuildConfigHash(assetKey));
	}

	bool Remove(const CacheKey& key, uint64_t buildConfigHash)
	{
		const CacheLookup lookup = BuildCacheLookup(key, buildConfigHash);
		// The pack may hold it alone (its build deletes loose files): the note drops it there, and stops it being served.
		CachePack::NoteFileChanged(lookup.metadataPath);
		CachePack::NoteFileChanged(lookup.containerPath);
		EraseMetadataFromMemoryCache(lookup.metadataPath);
		// The metadata first, and the pages only once it is gone: metadata without its pages would name an entry that
		// cannot be drawn, and Save would refuse to replace it.
		std::error_code ec;
		if (!RemoveFileWithRetry(lookup.metadataPath, ec)) {
			spdlog::warn("Could not delete CLod cache entry '{}' '{}' (its files are kept): '{}': {}", key.sourceIdentifier, key.primPath, ws2s(lookup.metadataPath), ec.message());
			return false;
		}
		if (!RemoveFileWithRetry(lookup.containerPath, ec)) {
			// Harmless: nothing names the file now, and a new build under the key writes over it.
			spdlog::warn("Could not delete the pages of CLod cache entry '{}' '{}': '{}': {}", key.sourceIdentifier, key.primPath, ws2s(lookup.containerPath), ec.message());
		}
		return true;
	}

	void MarkDamaged(const ClusterLODCacheSource& cacheSource, uint32_t entry, const ClusterLODGroupDiskLocator& locator)
	{
		if (IsCacheOnlyMode()) {
			return;
		}
		const CacheLookup lookup = BuildCacheLookup({ cacheSource.sourceIdentifier, cacheSource.primPath, cacheSource.subsetName }, cacheSource.buildConfigHash);
		// Metadata that does not load is replaced anyway, but a host cache may hold a copy that does: that one needs the mark.
		std::vector<std::byte> bytes;
		CacheData data;
		if (ReadMetadataBlob(lookup.metadataPath, bytes) && DeserializeMetadata(bytes, data)) {
			const std::vector<PartIndexPage>& pages = data.partIndex.pages;
			if (entry >= pages.size() || pages[entry].offset != locator.blobOffset || pages[entry].bytes != locator.blobSizeBytes || pages[entry].checksum != locator.checksum) {
				return;
			}
		}
		if (DamagedEntries::Get().Note(lookup.metadataFileName)) {
			spdlog::warn("CLod cache entry '{}' '{}' ({}) has a damaged page: it is built again the next time another run {} it",
				cacheSource.sourceIdentifier, cacheSource.primPath, ws2s(lookup.metadataFileName),
				cacheSource.primPath == kMergedMeshPrimPath ? "preprocesses" : "imports");
		}
	}

	bool IsMarkedDamaged(const ClusterLODCacheSource& cacheSource)
	{
		return !IsCacheOnlyMode() && DamagedEntries::Get().Any() &&
			DamagedEntries::Get().Contains(BuildCacheFileName({ cacheSource.sourceIdentifier, cacheSource.primPath, cacheSource.subsetName }, cacheSource.buildConfigHash));
	}

	bool RemoveMergedMesh(std::string_view assetKey)
	{
		return Remove(MergedMeshCacheKey(assetKey), MergedMeshBuildConfigHash(assetKey));
	}

	bool SaveMergedMesh(std::string_view assetKey, const ClusterLODPrebuiltData& prebuiltData, const ClusterLODCacheBuildPayload& payload)
	{
		// Merged meshes are rebuilt on every preprocess, and Save never overwrites an entry that loads: remove the previous one.
		if (!RemoveMergedMesh(assetKey)) return false;
		return Save(MergedMeshCacheKey(assetKey), MergedMeshBuildConfigHash(assetKey), prebuiltData, payload);
	}

	// Every current merged mesh on disk, loose or in the pack; one that is in both, twice.
	static void ForEachMergedMesh(const std::function<void(const ClusterLODPrebuiltData&)>& visit)
	{
		const auto consider = [&](std::span<const std::byte> fileBytes) {
			std::vector<std::byte> blob;
			CacheData data;
			if (!ParseMetadataFileBytes(fileBytes, blob) || !DeserializeMetadata(blob, data) || OutdatedByBuilder(data)) return;
			if (data.prebuiltData.cacheSource.primPath == kMergedMeshPrimPath) visit(data.prebuiltData);
		};
		const std::filesystem::path directory = GetCacheRootPath() / kMergedMeshSubdirectory;
		CachePack::ForEachEntryUnder(directory, [&](const std::filesystem::path& path, const CachePack::Entry& entry) {
			if (path.extension() == L".clodmeta") consider({ entry.data, static_cast<size_t>(entry.size) });
		});
		std::error_code ec;
		for (std::filesystem::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
			if (it->path().extension() != L".clodmeta") continue;
			// Worlds merge in parallel: another one may be replacing this file.
			std::vector<std::byte> bytes;
			if (ReadFileSharingDelete(it->path(), bytes)) consider(bytes);
		}
	}

	std::vector<std::string> ListMergedMeshes(std::string_view assetKeyPrefix)
	{
		std::unordered_set<std::string> keys;
		ForEachMergedMesh([&](const ClusterLODPrebuiltData& data) {
			if (data.cacheSource.sourceIdentifier.starts_with(assetKeyPrefix)) keys.insert(data.cacheSource.sourceIdentifier);
		});
		std::vector<std::string> out(keys.begin(), keys.end());
		std::sort(out.begin(), out.end());
		return out;
	}

	namespace {
		constexpr const wchar_t* kMaterialSubdirectory = L"clod\\materials";

		uint64_t MaterialName(std::span<const std::byte> encoded) { return std::max<uint64_t>(HashPageBytes(0x434C4F444D415400ull, encoded), 1u); }
		std::wstring MaterialFileName(uint64_t material) { return s2ws(std::format("{:016x}.clodmat", material)); }

		// The bytes of an entry as they are.
		bool ReadMaterialFile(uint64_t material, std::vector<std::byte>& bytes)
		{
			const std::wstring path = BuildCacheFilePath(MaterialFileName(material), kMaterialSubdirectory);
			if (CachePack::Entry packed{}; CachePack::Find(path, packed)) {
				bytes.assign(packed.data, packed.data + packed.size);
				return true;
			}
			return ReadFileSharingDelete(path, bytes);
		}
	}

	std::optional<uint64_t> SaveMaterial(std::span<const std::byte> encoded)
	{
		if (encoded.empty()) return 0u;
		const uint64_t material = MaterialName(encoded);
		if (std::vector<std::byte> there; ReadMaterialFile(material, there)) {
			if (std::ranges::equal(there, encoded)) return material;
			if (MaterialName(there) == material) {
				spdlog::error("Two different materials have the name {:016x}", material);
				return std::nullopt;
			}
		}
		if (!ReplaceCacheFile(GetCacheFilePath(MaterialFileName(material), kMaterialSubdirectory), { encoded }, "CLod material")) return std::nullopt;
		return material;
	}

	std::vector<std::byte> TryLoadMaterial(uint64_t material)
	{
		std::vector<std::byte> bytes;
		if (material == 0u || !ReadMaterialFile(material, bytes) || MaterialName(bytes) != material) return {};
		++g_readCounts.materials;
		return bytes;
	}

	ReadCounts GetReadCounts()
	{
		return { g_readCounts.entries, g_readCounts.mergedMeshes, g_readCounts.materials, g_readCounts.containers, g_readCounts.containerReopens };
	}

	size_t RemoveUnusedMaterials()
	{
		std::unordered_set<std::wstring> used;
		ForEachMergedMesh([&](const ClusterLODPrebuiltData& data) {
			for (const ClusterLODExternalPart& part : data.externalParts) if (part.material != 0u) used.insert(MaterialFileName(part.material));
		});
		std::unordered_set<std::wstring> unused; // paths
		const auto consider = [&](const std::filesystem::path& path) {
			if (path.extension() == L".clodmat" && !used.contains(path.filename().wstring())) unused.insert(path.wstring());
		};
		const std::filesystem::path directory = GetCacheRootPath() / kMaterialSubdirectory;
		CachePack::ForEachEntryUnder(directory, [&](const std::filesystem::path& path, const CachePack::Entry&) { consider(path); });
		std::error_code ec;
		for (std::filesystem::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) consider(it->path());
		for (const std::wstring& path : unused) {
			CachePack::NoteFileChanged(path);
			RemoveFileWithRetry(path, ec);
		}
		return unused.size();
	}

	bool LoadMeshPagesSelective(std::ifstream& file,
		std::span<const ClusterLODGroupDiskLocator> pageLocators,
		uint32_t firstPage,
		uint32_t pageCount,
		const std::vector<bool>& pageNeedsFetch,
		LoadedGroupPayload& outPayload)
	{
		outPayload.pageBlobs.assign(pageCount, {});
		const uint64_t endPage = static_cast<uint64_t>(firstPage) + static_cast<uint64_t>(pageCount);
		if (endPage > pageLocators.size()) {
			return false;
		}
		for (uint32_t pageOffset = 0; pageOffset < pageCount; ++pageOffset) {
			if (!pageNeedsFetch.empty() &&
				pageOffset < static_cast<uint32_t>(pageNeedsFetch.size()) &&
				!pageNeedsFetch[pageOffset]) {
				continue;
			}
			if (!ReadPageBlobDirect(file, pageLocators[firstPage + pageOffset], outPayload.pageBlobs[pageOffset])) {
				return false;
			}
		}
		return true;
	}

	bool LoadMeshPagesSelective(std::ifstream& file,
		std::span<const ClusterLODGroupDiskLocator> pageLocators,
		std::span<const uint32_t> meshPageIndices,
		const std::vector<bool>& pageNeedsFetch,
		LoadedGroupPayload& outPayload)
	{
		outPayload.pageBlobs.assign(meshPageIndices.size(), {});
		for (uint32_t pageOffset = 0; pageOffset < static_cast<uint32_t>(meshPageIndices.size()); ++pageOffset) {
			if (!pageNeedsFetch.empty() &&
				pageOffset < static_cast<uint32_t>(pageNeedsFetch.size()) &&
				!pageNeedsFetch[pageOffset]) {
				continue;
			}
			const uint32_t meshPageIndex = meshPageIndices[pageOffset];
			if (meshPageIndex >= pageLocators.size() ||
				!ReadPageBlobDirect(file, pageLocators[meshPageIndex], outPayload.pageBlobs[pageOffset])) {
				return false;
			}
		}
		return true;
	}

	bool LoadMeshPagesSelectiveMapped(
		const std::wstring& containerPath,
		std::span<const ClusterLODGroupDiskLocator> pageLocators,
		uint32_t firstPage,
		uint32_t pageCount,
		const std::vector<bool>& pageNeedsFetch,
		LoadedGroupPayload& outPayload)
	{
#ifndef _WIN32
		(void)containerPath;
		(void)pageLocators;
		(void)firstPage;
		(void)pageCount;
		(void)pageNeedsFetch;
		(void)outPayload;
		return false;
#else
		thread_local MappedContainerFile mappedContainer;
		if (!mappedContainer.Open(containerPath) || mappedContainer.PageCount() != pageLocators.size()) {
			return false;
		}

		outPayload.pageBlobs.assign(pageCount, {});
		const uint64_t endPage = static_cast<uint64_t>(firstPage) + static_cast<uint64_t>(pageCount);
		if (endPage > pageLocators.size()) {
			return false;
		}
		for (uint32_t pageOffset = 0; pageOffset < pageCount; ++pageOffset) {
			if (!pageNeedsFetch.empty() &&
				pageOffset < static_cast<uint32_t>(pageNeedsFetch.size()) &&
				!pageNeedsFetch[pageOffset]) {
				continue;
			}
			if (!mappedContainer.ReadBlob(pageLocators[firstPage + pageOffset], outPayload.pageBlobs[pageOffset])) {
				return false;
			}
		}
		return true;
#endif
	}

	bool LoadMeshPagesSelectiveMapped(
		const std::wstring& containerPath,
		std::span<const ClusterLODGroupDiskLocator> pageLocators,
		std::span<const uint32_t> meshPageIndices,
		const std::vector<bool>& pageNeedsFetch,
		LoadedGroupPayload& outPayload)
	{
#ifndef _WIN32
		(void)containerPath;
		(void)pageLocators;
		(void)meshPageIndices;
		(void)pageNeedsFetch;
		(void)outPayload;
		return false;
#else
		thread_local MappedContainerFile mappedContainer;
		if (!mappedContainer.Open(containerPath) || mappedContainer.PageCount() != pageLocators.size()) {
			return false;
		}

		outPayload.pageBlobs.assign(meshPageIndices.size(), {});
		for (uint32_t pageOffset = 0; pageOffset < static_cast<uint32_t>(meshPageIndices.size()); ++pageOffset) {
			if (!pageNeedsFetch.empty() &&
				pageOffset < static_cast<uint32_t>(pageNeedsFetch.size()) &&
				!pageNeedsFetch[pageOffset]) {
				continue;
			}
			const uint32_t meshPageIndex = meshPageIndices[pageOffset];
			if (meshPageIndex >= pageLocators.size() ||
				!mappedContainer.ReadBlob(pageLocators[meshPageIndex], outPayload.pageBlobs[pageOffset])) {
				return false;
			}
		}
		return true;
#endif
	}

	bool GetMeshPagePayloadLayout(std::span<const ClusterLODGroupDiskLocator> pageLocators,
		uint32_t firstPage,
		uint32_t pageCount,
		PagePayloadLayoutMetadata& outLayout)
	{
		outLayout.Clear();
		const uint64_t endPage = static_cast<uint64_t>(firstPage) + static_cast<uint64_t>(pageCount);
		if (endPage > pageLocators.size()) {
			return false;
		}
		outLayout.pageBlobSizes.reserve(pageCount);
		outLayout.pageBlobOffsets.reserve(pageCount);
		for (uint32_t pageOffset = 0; pageOffset < pageCount; ++pageOffset) {
			const ClusterLODGroupDiskLocator& locator = pageLocators[firstPage + pageOffset];
			outLayout.pageBlobSizes.push_back(locator.blobSizeBytes);
			outLayout.pageBlobOffsets.push_back(locator.blobOffset);
		}
		return true;
	}

	bool GetMeshPagePayloadLayout(std::span<const ClusterLODGroupDiskLocator> pageLocators,
		std::span<const uint32_t> meshPageIndices,
		PagePayloadLayoutMetadata& outLayout)
	{
		outLayout.Clear();
		outLayout.pageBlobSizes.reserve(meshPageIndices.size());
		outLayout.pageBlobOffsets.reserve(meshPageIndices.size());
		for (uint32_t meshPageIndex : meshPageIndices) {
			if (meshPageIndex >= pageLocators.size()) {
				outLayout.Clear();
				return false;
			}
			const ClusterLODGroupDiskLocator& locator = pageLocators[meshPageIndex];
			outLayout.pageBlobSizes.push_back(locator.blobSizeBytes);
			outLayout.pageBlobOffsets.push_back(locator.blobOffset);
		}
		return true;
	}

	bool OpenContainerFile(const ClusterLODCacheSource& cacheSource,
		std::ifstream& outFile,
		uint32_t& outPageCount)
	{
		outPageCount = 0u;
		if (cacheSource.containerFileName.empty()) {
			return false;
		}

		return OpenContainerFile(std::filesystem::path(ResolveContainerPath(cacheSource)), outFile, outPageCount);
	}

	bool ReadContainerPageCount(const ClusterLODCacheSource& cacheSource, uint32_t& outPageCount)
	{
		outPageCount = 0u;
		if (cacheSource.containerFileName.empty()) {
			return false;
		}
		const std::wstring containerPath = ResolveContainerPath(cacheSource);
		if (CachePack::Entry packed{}; CachePack::Find(containerPath, packed)) {
			ContainerHeader header{};
			if (packed.size < sizeof(header)) {
				return false;
			}
			std::memcpy(&header, packed.data, sizeof(header));
			if (!IsReadableContainer(header)) {
				return false;
			}
			outPageCount = header.pageCount;
			return true;
		}
		std::ifstream file;
		return OpenContainerFile(std::filesystem::path(containerPath), file, outPageCount);
	}

	uint64_t ReadContainerContentHash(const std::filesystem::path& containerPath)
	{
		ContainerHeader header{};
		if (CachePack::Entry packed{}; CachePack::Find(containerPath, packed)) {
			if (packed.size < sizeof(header)) return 0u;
			std::memcpy(&header, packed.data, sizeof(header));
		}
		else {
			std::ifstream file(containerPath, std::ios::binary);
			if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) return 0u;
		}
		return IsReadableContainer(header) ? header.contentHash : 0u;
	}

	bool OpenContainerFile(const std::filesystem::path& containerPath,
		std::ifstream& outFile,
		uint32_t& outPageCount)
	{
		outPageCount = 0u;
		outFile.open(containerPath, std::ios::binary);
		if (!outFile.is_open()) {
			return false;
		}

		ContainerHeader header{};
		outFile.read(reinterpret_cast<char*>(&header), sizeof(header));
		if (!outFile.good() || !IsReadableContainer(header)) {
			outFile.close();
			return false;
		}

		outPageCount = header.pageCount;
		return true;
	}

	OpenedMetadata OpenMetadataFile(const std::filesystem::path& metadataPath)
	{
		OpenedMetadata result;
		std::error_code existsError;
		if (CachePack::Entry packed{}; !CachePack::Find(metadataPath, packed) && !std::filesystem::exists(metadataPath, existsError)) {
			return result;
		}

		std::vector<std::byte> blob;
		if (!ReadMetadataBlob(metadataPath.wstring(), blob)) {
			result.status = OpenMetadataStatus::BadHeader;
			return result;
		}
		size_t offset = 0;
		if (!ReadPod(blob, offset, result.foundSchemaVersion)) {
			result.status = OpenMetadataStatus::Corrupt;
			return result;
		}
		if (result.foundSchemaVersion != kSchemaVersion) {
			result.status = OpenMetadataStatus::SchemaMismatch;
			return result;
		}
		if (!DeserializeMetadata(blob, result.data)) {
			result.status = OpenMetadataStatus::Corrupt;
			return result;
		}
		result.containerPath = metadataPath.parent_path() / result.data.prebuiltData.cacheSource.containerFileName;
		result.status = OpenMetadataStatus::Ok;
		return result;
	}

	namespace {
		std::atomic<bool> g_cacheOnlyMode{ false };
		std::atomic<uint64_t> g_cacheOnlyViolations{ 0u };
	}

	void SetCacheOnlyMode(bool enabled)
	{
		g_cacheOnlyMode.store(enabled, std::memory_order_relaxed);
	}

	bool IsCacheOnlyMode()
	{
		return g_cacheOnlyMode.load(std::memory_order_relaxed);
	}

	void ThrowIfCacheOnly(std::string_view builder)
	{
		if (!IsCacheOnlyMode()) {
			return;
		}
		g_cacheOnlyViolations.fetch_add(1u, std::memory_order_relaxed);
		const std::string message = "CLod cache-only mode: " + std::string(builder) + " was asked to build after a cache miss";
		spdlog::critical("{}", message);
		throw std::runtime_error(message);
	}

	uint64_t GetCacheOnlyViolationCount()
	{
		return g_cacheOnlyViolations.load(std::memory_order_relaxed);
	}

}

} // namespace org::clod
