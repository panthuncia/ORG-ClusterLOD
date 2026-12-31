// Review 2026-12-26 round 4, area pclod: CLod's cache entries, page containers and page parsers, over random and damaged files.
//
//   pclod_cache_random <property> [seed] [count]
//
//   roundtrip           a saved entry comes back as it was, from memory and from its file, and no other key's save changes it
//   damaged-metadata    a cut or altered metadata file is an entry or a miss, never an exception; a miss can be saved again
//   damaged-container   every reader of a container returns exactly the file's bytes for a locator, or refuses it
//   damaged-pages       a page that Parse accepts can be read through every accessor without leaving the page
//   voxel-pack          the cells of a voxel payload come back from its pages: the same places, opacity and values, once each
//
// Files go to a folder of the run's own under the temp folder. Exit code: 0 pass, 1 bug, 2 broken control or setup. CPU only.

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodSourceTypes.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include "../Support/ClustersOnly.h"
#include "../Support/TinyPart.h"

#include <DirectXMath.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include <windows.h>

namespace {
namespace fs = std::filesystem;
using namespace org::clod;

constexpr int kPass = 0, kBug = 1, kBroken = 2;
constexpr int kMaxFailures = 10;
constexpr double kSecondsPerProperty = 14.0; // stops early on a slow machine; the count reached is printed

using Bytes = std::vector<std::byte>;

fs::path g_root;

struct Random {
	uint64_t state;
	explicit Random(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
	uint64_t Next()
	{
		state += 0x9E3779B97F4A7C15ull;
		uint64_t z = state;
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31u);
	}
	uint32_t Below(uint32_t n) { return n == 0u ? 0u : static_cast<uint32_t>(Next() % n); }
	uint32_t Range(uint32_t low, uint32_t high) { return low + Below(high - low + 1u); }
	float Unit() { return static_cast<float>(Next() >> 40u) / 16777216.0f; }
	bool Chance(uint32_t percent) { return Below(100u) < percent; }
};

int Broken(const std::string& what)
{
	std::printf("CONTROL FAILED: %s\n", what.c_str());
	return kBroken;
}

// ---- Random entries. What the pages repeat (groups, segments, nodes) is a small part's; every other plain struct is filled with random
// bytes: the cache stores them and must not interpret them.

template <class T>
std::vector<T> RandomPods(Random& random, uint32_t maxCount)
{
	static_assert(std::is_trivially_copyable_v<T>);
	std::vector<T> values(random.Chance(20) ? 0u : random.Range(1u, maxCount));
	for (T& value : values) {
		std::array<std::byte, sizeof(T)> raw;
		for (std::byte& b : raw) b = static_cast<std::byte>(random.Next() & 0xFFu);
		std::memcpy(static_cast<void*>(&value), raw.data(), sizeof(T));
	}
	return values;
}

std::string RandomText(Random& random, uint32_t maxLength)
{
	static constexpr const char* kPieces[] = { "a", "B", "7", "/", ".", " ", "_", "|", "\"", "\n", "\xC3\xA9", "\xE6\x97\xA5", "\xF0\x9F\x8C\xB2", ":", "*" };
	std::string text;
	const uint32_t length = random.Chance(20) ? 0u : random.Below(maxLength + 1u);
	while (text.size() < length) text += kPieces[random.Below(static_cast<uint32_t>(std::size(kPieces)))];
	return text;
}

Bytes RandomBytes(Random& random, size_t size)
{
	Bytes bytes(size);
	for (std::byte& b : bytes) b = static_cast<std::byte>(random.Next() & 0xFFu);
	return bytes;
}

struct Entry {
	ClusterLODPrebuiltData data;
	std::vector<Bytes> pages;
};

Entry RandomEntry(Random& random, bool compact)
{
	const uint32_t n = compact ? 3u : 40u;
	Entry entry;
	ClusterLODPrebuiltData& d = entry.data;
	std::vector<uint32_t> clusters(random.Range(1u, compact ? 3u : 12u));
	for (uint32_t& count : clusters) count = random.Chance(50) ? 1u : random.Range(1u, compact ? 3u : 300u);
	clod_test::TinyPart part = clod_test::MakeTinyPart(clusters, static_cast<uint32_t>(random.Next()));
	d = std::move(part.data);
	entry.pages = std::move(part.pages);
	d.segmentBounds = RandomPods<BoundingSphere>(random, n);
	d.objectBoundingSphere = {};
	d.objectBoundingSphere.sphere = { random.Unit(), random.Unit(), random.Unit(), random.Unit() };
	d.groupChunks = RandomPods<ClusterLODGroupChunk>(random, n);
	d.groupDiskLocators = RandomPods<ClusterLODGroupDiskLocator>(random, n);
	d.nodeBoneIndices = RandomPods<uint32_t>(random, n);
	if (random.Chance(50)) {
		d.nodeSkinningInfos.resize(d.nodes.size());
		for (ClusterLODNodeSkinningInfo& info : d.nodeSkinningInfos) {
			info.boneListOffset = random.Below(static_cast<uint32_t>(d.nodeBoneIndices.size()) + 1u);
			info.boneCount = static_cast<decltype(info.boneCount)>(random.Below(static_cast<uint32_t>(d.nodeBoneIndices.size()) - info.boneListOffset + 1u));
		}
	}
	d.nodeBoneLimit = static_cast<uint32_t>(random.Next());
	d.lodNodeRanges = RandomPods<ClusterLODNodeRangeAlloc>(random, n);
	d.lodLevelRoots = RandomPods<uint32_t>(random, n);
	d.assemblyTransforms = RandomPods<ClusterLODAssemblyTransform>(random, n);
	d.assemblyInstances = RandomPods<ClusterLODAssemblyInstance>(random, n);
	if (d.assemblyTransforms.empty()) d.assemblyInstances.clear();
	for (ClusterLODAssemblyInstance& portal : d.assemblyInstances) {
		portal.transformIndex = random.Below(static_cast<uint32_t>(d.assemblyTransforms.size()));
		portal.targetNode = 0u;
		portal.flags = 0u;
	}
	d.portalEntryErrors.resize(d.assemblyInstances.size());
	for (float& error : d.portalEntryErrors) error = random.Unit();
	d.assemblyBoneRemaps = RandomPods<ClusterLODAssemblyBoneRemap>(random, n);
	d.assemblyBoneRemapIndices = RandomPods<uint32_t>(random, n);
	d.partRecords = RandomPods<ClusterLODPartRecord>(random, n);
	d.rootPartIndex = 0xFFFFFFFFu; // no record of the root: its top node is the first
	d.maxDepth = static_cast<uint32_t>(random.Next());
	d.maxTraversalDepth = static_cast<uint32_t>(random.Next());
	// The two optional sections, each with its condition's corners.
	d.materialSlotCount = random.Chance(50) ? 1u : random.Range(2u, 5u);
	if (random.Chance(50)) d.assemblyTransformMaterialBases = RandomPods<uint32_t>(random, n);
	for (uint32_t i = random.Chance(50) ? 0u : random.Range(1u, 4u); i > 0u; --i) {
		ClusterLODExternalPart part;
		part.sourceIdentifier = RandomText(random, 60u);
		part.primPath = RandomText(random, 60u);
		part.subsetName = RandomText(random, 20u);
		part.assetKey = RandomText(random, 60u);
		part.buildConfigHash = random.Next();
		part.variantHash = random.Next();
		part.variant = RandomBytes(random, random.Below(30u));
		part.partIndex = random.Below(100u);
		part.meshIndex = random.Below(100u);
		part.nodeCount = random.Below(100u);
		part.flags = random.Below(4u);
		part.material = random.Chance(50) ? 0u : random.Next();
		d.externalParts.push_back(std::move(part));
	}
	if (!d.externalParts.empty()) {
		for (uint32_t i = random.Below(6u); i > 0u; --i) d.paletteParts.push_back(random.Below(static_cast<uint32_t>(d.externalParts.size())));
	}
	// A count of clusters with blocks and their bytes are both zero or both not.
	if (random.Chance(50)) {
		d.uvRemapClusters = random.Range(1u, 9u);
		d.uvRemapBytes = random.Next() | 1u;
	}
	if (random.Chance(50)) {
		d.normalSpreadClusters = random.Range(1u, 9u);
		d.normalSpreadBytes = random.Next() | 1u;
	}
	d.vertexFlags = static_cast<uint32_t>(random.Next());
	d.vertexByteSize = random.Below(200u);
	d.skinningVertexByteSize = random.Below(200u);
	return entry;
}

template <class T>
std::string Raw(const std::vector<T>& values)
{
	static_assert(std::is_trivially_copyable_v<T>);
	std::string text(values.size() * sizeof(T), '\0');
	if (!values.empty()) std::memcpy(text.data(), values.data(), text.size());
	return text;
}

// Everything an entry stores of the mesh, by name. Page locators are the container's and are checked against the pages.
std::vector<std::pair<const char*, std::string>> Fields(const ClusterLODPrebuiltData& d)
{
	std::vector<std::pair<const char*, std::string>> fields;
	const auto number = [&](const char* name, uint64_t value) { fields.emplace_back(name, std::to_string(value)); };
	fields.emplace_back("groups", Raw(d.groups));
	fields.emplace_back("segments", Raw(d.segments));
	fields.emplace_back("segmentBounds", Raw(d.segmentBounds));
	fields.emplace_back("objectBoundingSphere", Raw(std::vector<BoundingSphere>{ d.objectBoundingSphere }));
	fields.emplace_back("groupChunks", Raw(d.groupChunks));
	fields.emplace_back("groupDiskLocators", Raw(d.groupDiskLocators));
	fields.emplace_back("groupPageReferences", Raw(d.groupPageReferences));
	fields.emplace_back("groupPageReferenceOffsets", Raw(d.groupPageReferenceOffsets));
	number("trianglePageCount", d.trianglePageCount);
	number("voxelPageBase", d.voxelPageBase);
	number("voxelPageCount", d.voxelPageCount);
	fields.emplace_back("nodes", Raw(d.nodes));
	fields.emplace_back("nodeSkinningInfos", Raw(d.nodeSkinningInfos));
	fields.emplace_back("nodeBoneIndices", Raw(d.nodeBoneIndices));
	number("nodeBoneLimit", d.nodeBoneLimit);
	fields.emplace_back("lodNodeRanges", Raw(d.lodNodeRanges));
	fields.emplace_back("lodLevelRoots", Raw(d.lodLevelRoots));
	fields.emplace_back("assemblyTransforms", Raw(d.assemblyTransforms));
	fields.emplace_back("assemblyInstances", Raw(d.assemblyInstances));
	fields.emplace_back("portalEntryErrors", Raw(d.portalEntryErrors));
	fields.emplace_back("assemblyBoneRemaps", Raw(d.assemblyBoneRemaps));
	fields.emplace_back("assemblyBoneRemapIndices", Raw(d.assemblyBoneRemapIndices));
	std::string skeletons;
	for (const auto& slot : d.skeletonSlots) {
		skeletons += slot.skeleton.id.ToString() + "/" + std::to_string(slot.skeleton.schemaVersion) + "/" + std::to_string(slot.skeleton.jointCount) +
			Raw(std::vector{ slot.toRoot }) + Raw(std::vector{ slot.sphere });
	}
	fields.emplace_back("skeletonSlots", skeletons);
	fields.emplace_back("partRecords", Raw(d.partRecords));
	number("rootPartIndex", d.rootPartIndex);
	number("maxDepth", d.maxDepth);
	number("maxTraversalDepth", d.maxTraversalDepth);
	number("materialSlotCount", d.materialSlotCount);
	fields.emplace_back("assemblyTransformMaterialBases", Raw(d.assemblyTransformMaterialBases));
	fields.emplace_back("paletteParts", Raw(d.paletteParts));
	number("uvRemapClusters", d.uvRemapClusters);
	number("uvRemapBytes", d.uvRemapBytes);
	number("normalSpreadClusters", d.normalSpreadClusters);
	number("normalSpreadBytes", d.normalSpreadBytes);
	number("vertexFlags", d.vertexFlags);
	number("vertexByteSize", d.vertexByteSize);
	number("skinningVertexByteSize", d.skinningVertexByteSize);
	return fields;
}

std::string Difference(const ClusterLODPrebuiltData& expected, const ClusterLODPrebuiltData& got)
{
	const auto a = Fields(expected), b = Fields(got);
	for (size_t i = 0; i < a.size(); ++i) {
		if (a[i].second != b[i].second) {
			return std::string("the saved ") + a[i].first + " (" + std::to_string(a[i].second.size()) + " bytes), got others (" + std::to_string(b[i].second.size()) + " bytes)";
		}
	}
	if (expected.externalParts != got.externalParts) return "the saved external parts, got others";
	return {};
}

ClusterLODCacheBuildPayload Payload(const Entry& entry) { return { .groupPageBlobs = nullptr, .meshPageBlobs = &entry.pages }; }

Bytes ReadFileBytes(const fs::path& path)
{
	std::ifstream in(path, std::ios::binary);
	const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	Bytes bytes(text.size());
	if (!text.empty()) std::memcpy(bytes.data(), text.data(), text.size());
	return bytes;
}

bool WriteFileBytes(const fs::path& path, const Bytes& bytes)
{
	std::error_code ec;
	fs::create_directories(path.parent_path(), ec);
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	return out.good();
}

// The pages a container gives for the entry's locators: the saved ones, but for the sections that the file adds.
std::string CheckPages(const fs::path& container, const ClusterLODPrebuiltData& data, const std::vector<Bytes>& pages)
{
	if (data.pageDiskLocators.size() != pages.size()) return std::to_string(pages.size()) + " page locators, got " + std::to_string(data.pageDiskLocators.size());
	std::ifstream file;
	uint32_t count = 0;
	if (!CLodCache::OpenContainerFile(container, file, count) || count != pages.size()) {
		return "a container of " + std::to_string(pages.size()) + " pages, got " + std::to_string(count);
	}
	CLodCache::LoadedGroupPayload payload;
	if (!CLodCache::LoadMeshPagesSelective(file, data.pageDiskLocators, 0u, count, {}, payload) ||
		!std::ranges::equal(payload.pageBlobs, pages, {}, clod_test::ClustersOnly, clod_test::ClustersOnly)) return "the saved pages, got others";
	return {};
}

// ---- roundtrip

// Contract: TryLoad after Save gives the mesh that was saved, now (from the memory cache) and in the next process (from the file).
std::string CaseRoundtrip(uint64_t seed, std::string& text)
{
	Random random(seed);
	const Entry entry = RandomEntry(random, false), other = RandomEntry(random, true);
	const uint64_t hash = random.Next();
	CLodCache::CacheKey key{ "r" + std::to_string(seed) + RandomText(random, 40u), RandomText(random, 300u), RandomText(random, 100u) };
	// A key whose parts read the same one after another, and one that differs in the hash alone.
	CLodCache::CacheKey shifted = key;
	uint64_t otherHash = hash;
	if (random.Chance(50) || key.primPath.size() < 2u) otherHash ^= uint64_t{ 1 } << random.Below(64u);
	else {
		// Whole characters: the text is UTF-8.
		size_t cut = key.primPath.size() - 1u;
		while (cut > 0u && (static_cast<unsigned char>(key.primPath[cut]) & 0xC0u) == 0x80u) --cut;
		shifted.primPath = key.primPath.substr(0, cut);
		shifted.subsetName = key.primPath.substr(cut) + key.subsetName;
	}
	text = std::to_string(entry.pages.size()) + " pages, " + std::to_string(entry.data.groups.size()) + " groups, prim path of " +
		std::to_string(key.primPath.size()) + " bytes, " + (otherHash != hash ? "other hash" : "shifted key");

	ClusterLODPrebuiltData saved;
	if (!CLodCache::Save(key, hash, entry.data, Payload(entry), &saved)) return "the entry saved, got a refusal";
	if (!CLodCache::Save(shifted, otherHash, other.data, Payload(other))) return "the second key's entry saved, got a refusal";
	if (CLodCache::Save(key, hash, other.data, Payload(other))) return "a save over an entry that loads refused, got it accepted";

	const CLodCache::CacheLookup lookup = CLodCache::BuildCacheLookup(key, hash);
	const auto memory = CLodCache::TryLoad(key, hash);
	if (!memory) return "the entry to load after its save, got a miss";
	const CLodCache::OpenedMetadata file = CLodCache::OpenMetadataFile(lookup.metadataPath);
	if (file.status != CLodCache::OpenMetadataStatus::Ok) return "the entry's file to open, got status " + std::to_string(static_cast<int>(file.status));
	const struct {
		const char* from;
		const ClusterLODPrebuiltData* data;
	} copies[] = { { "Save's copy", &saved }, { "TryLoad", &memory->prebuiltData }, { "the file", &file.data.prebuiltData } };
	for (const auto& copy : copies) {
		std::string error = Difference(entry.data, *copy.data);
		if (error.empty()) error = CheckPages(lookup.containerPath, *copy.data, entry.pages);
		const ClusterLODCacheSource& source = copy.data->cacheSource;
		if (error.empty() && (source.sourceIdentifier != key.sourceIdentifier || source.primPath != key.primPath || source.subsetName != key.subsetName ||
								 source.buildConfigHash != hash || source.containerFileName != lookup.containerFileName)) {
			error = "the entry's own key and container name in it, got others";
		}
		if (!error.empty()) return error + " (from " + copy.from + ")";
	}
	if (file.containerPath != fs::path(lookup.containerPath)) return "the container beside the metadata, got another path";
	const auto second = CLodCache::TryLoad(shifted, otherHash);
	if (!second || !Difference(other.data, second->prebuiltData).empty()) return "the second key's own entry, got another or none";
	if (!CLodCache::Remove(key, hash) || CLodCache::TryLoad(key, hash)) return "a removed entry gone, got it still loading";
	if (!CLodCache::TryLoad(shifted, otherHash)) return "the second key's entry to stay when the first is removed, got a miss";
	CLodCache::Remove(shifted, otherHash);
	return {};
}

// ---- damage

struct Damage {
	Bytes bytes;
	std::string text;
	bool cut = false; // only shortened
};

Damage DamageBytes(const Bytes& source, Random& random)
{
	Damage result{ source, {}, false };
	Bytes& b = result.bytes;
	if (source.empty()) return result;
	const auto place = [&] { return random.Chance(40) ? random.Below(static_cast<uint32_t>(std::min<size_t>(b.size(), 128u))) : random.Below(static_cast<uint32_t>(b.size())); };
	const uint32_t kind = random.Below(8u);
	if (kind == 0u) {
		const uint32_t keep = random.Chance(30) ? static_cast<uint32_t>(b.size()) - 1u : random.Below(static_cast<uint32_t>(b.size()));
		b.resize(keep);
		result.text = "cut to " + std::to_string(keep) + " of " + std::to_string(source.size()) + " bytes";
		result.cut = true;
	} else if (kind == 1u) {
		const uint32_t extra = random.Range(1u, 64u);
		const Bytes tail = RandomBytes(random, extra);
		b.insert(b.end(), tail.begin(), tail.end());
		result.text = std::to_string(extra) + " bytes appended";
	} else if (kind == 2u) {
		const uint32_t at = place(), size = std::min<uint32_t>(random.Range(1u, 16u), static_cast<uint32_t>(b.size()) - at);
		b.erase(b.begin() + at, b.begin() + at + size);
		result.text = std::to_string(size) + " bytes missing at " + std::to_string(at);
	} else if (kind <= 4u) {
		// A word at one of the limits, where counts and offsets live: on a 4-byte step mostly.
		static constexpr uint64_t kWords[] = { 0u, 1u, 2u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu, 0x100000000u, 0x0FFFFFFFFFFFFFFFu, 0x2000000000000000u,
			0x8000000000000000u, 0xFFFFFFFFFFFFFFFFu, 0xFFFFFFFFFFFFFFF0u };
		const uint32_t size = random.Chance(50) ? 4u : 8u;
		const uint64_t word = kWords[random.Below(static_cast<uint32_t>(std::size(kWords)))];
		uint32_t at = place();
		if (random.Chance(80)) at &= ~3u;
		for (uint32_t i = 0; i < size && at + i < b.size(); ++i) b[at + i] = static_cast<std::byte>((word >> (8u * i)) & 0xFFu);
		char line[96];
		std::snprintf(line, sizeof(line), "%u bytes at %u set to 0x%llx", size, at, static_cast<unsigned long long>(word));
		result.text = line;
	} else {
		const uint32_t flips = random.Range(1u, kind == 5u ? 1u : 4u);
		for (uint32_t i = 0; i < flips; ++i) {
			const uint32_t at = place(), bit = random.Below(8u);
			b[at] ^= static_cast<std::byte>(1u << bit);
			result.text += (i == 0u ? "bit " : ", bit ") + std::to_string(bit) + " of byte " + std::to_string(at) + " flipped";
		}
	}
	return result;
}

// Contract: TryLoad gives an entry or nothing (std::optional), OpenMetadataFile a status, and Save replaces an entry that does not
// load, since "One that does not would be rebuilt on every run if it stayed". The entry has no checksum, so an altered value may load.
std::string CaseDamagedMetadata(uint64_t seed, std::string& text)
{
	Random random(seed);
	const Entry entry = RandomEntry(random, true);
	const uint64_t hash = random.Next();
	const CLodCache::CacheKey good{ "damaged", "/good/" + std::to_string(seed), "s" }, bad{ "damaged", "/bad/" + std::to_string(seed), "s" };
	if (!CLodCache::Save(good, hash, entry.data, Payload(entry))) return "the undamaged entry saved, got a refusal";
	const Bytes bytes = ReadFileBytes(CLodCache::BuildCacheLookup(good, hash).metadataPath);
	CLodCache::Remove(good, hash);
	const Damage damage = DamageBytes(bytes, random);
	text = damage.text;
	const fs::path path = CLodCache::BuildCacheLookup(bad, hash).metadataPath;
	if (!WriteFileBytes(path, damage.bytes)) throw std::runtime_error("could not write the damaged file");

	const char* step = "OpenMetadataFile";
	try {
		const CLodCache::OpenedMetadata opened = CLodCache::OpenMetadataFile(path);
		const bool ok = opened.status == CLodCache::OpenMetadataStatus::Ok;
		if (ok && damage.cut) return "a shortened file refused, got it accepted";
		if (opened.status == CLodCache::OpenMetadataStatus::NotFound) return "a status about the file that is there, got NotFound";
		if (ok) {
			// Accepted: a whole value. If it can be saved and read again, it is the same one (a section count of 0 or 1 is stored alike).
			const CLodCache::CacheKey again{ "damaged", "/again/" + std::to_string(seed), "s" };
			step = "saving the accepted entry again";
			ClusterLODPrebuiltData accepted = opened.data.prebuiltData;
			if (accepted.materialSlotCount == 0u && accepted.assemblyTransformMaterialBases.empty()) accepted.materialSlotCount = 1u;
			// The change may have made its tables contradict each other or the pages, which Save does not write.
			const bool same = Difference(entry.data, accepted).empty();
			if (!CLodCache::Save(again, hash, accepted, Payload(entry))) {
				if (same) return "the accepted entry to save, got a refusal";
				CLodCache::Remove(bad, hash);
				return {};
			}
			const CLodCache::OpenedMetadata copy = CLodCache::OpenMetadataFile(CLodCache::BuildCacheLookup(again, hash).metadataPath);
			CLodCache::Remove(again, hash);
			if (copy.status != CLodCache::OpenMetadataStatus::Ok) return "the accepted entry, saved again, to open, got status " + std::to_string(static_cast<int>(copy.status));
			const std::string difference = Difference(accepted, copy.data.prebuiltData);
			if (!difference.empty()) return "the accepted entry unchanged by a save: " + difference;
		}
		step = "TryLoad";
		const bool loads = CLodCache::TryLoad(bad, hash).has_value();
		if (loads && !ok) return "TryLoad to miss a file OpenMetadataFile refuses, got an entry";
		if (!loads) {
			step = "Save over the damaged entry";
			if (!CLodCache::Save(bad, hash, entry.data, Payload(entry))) return "a save to replace the entry that does not load, got a refusal";
			const CLodCache::OpenedMetadata replaced = CLodCache::OpenMetadataFile(path);
			if (replaced.status != CLodCache::OpenMetadataStatus::Ok || !Difference(entry.data, replaced.data.prebuiltData).empty()) return "the replaced entry whole, got a damaged one";
		}
		CLodCache::Remove(bad, hash);
	} catch (const std::exception& error) {
		std::error_code ec;
		fs::remove(path, ec);
		return std::string("a miss, got an exception from ") + step + ": " + error.what();
	}
	return {};
}

// ---- damaged-container

constexpr size_t kContainerHeaderBytes = 32u;
constexpr uint32_t kMaxDamagedBlob = 32u << 20u; // The stream reader sizes its buffer before it reads.

// Contract: a locator is a range of the container's file. The model reads the bytes written to the file.
std::string CaseDamagedContainer(uint64_t seed, std::string& text)
{
	Random random(seed);
	const Entry entry = RandomEntry(random, random.Chance(50));
	const uint64_t hash = random.Next();
	const CLodCache::CacheKey key{ "container", "/" + std::to_string(seed), "s" };
	ClusterLODPrebuiltData saved;
	if (!CLodCache::Save(key, hash, entry.data, Payload(entry), &saved)) return "the undamaged entry saved, got a refusal";
	const Bytes whole = ReadFileBytes(CLodCache::BuildCacheLookup(key, hash).containerPath);
	CLodCache::Remove(key, hash);
	if (whole.size() < kContainerHeaderBytes) throw std::runtime_error("the container has no header");

	const bool intact = random.Chance(25);
	const Damage damage = intact ? Damage{ whole, "an intact file", false } : DamageBytes(whole, random);
	const Bytes& bytes = damage.bytes;
	std::vector<ClusterLODGroupDiskLocator> locators = saved.pageDiskLocators;
	std::string locatorText;
	if (random.Chance(50)) {
		// A locator of an entry whose metadata was damaged, or belongs to another container. Around the file's end, and at the limits.
		ClusterLODGroupDiskLocator& l = locators[random.Below(static_cast<uint32_t>(locators.size()))];
		switch (random.Below(5u)) {
		case 0: l = { bytes.size() - std::min<size_t>(bytes.size(), 5u), 5u, 0u }; break;
		case 1: l = { bytes.size() - std::min<size_t>(bytes.size(), 5u), 6u, 0u }; break;
		case 2: l = { ~uint64_t{ 0 } - random.Below(16u), random.Range(1u, 32u), 0u }; break;
		case 3: l = { uint64_t{ 1 } << random.Range(31u, 63u), random.Range(1u, 32u), 0u }; break;
		default: l = { random.Below(static_cast<uint32_t>(bytes.size()) + 10u), random.Range(1u, kMaxDamagedBlob), 0u }; break;
		}
		locatorText = ", a locator at " + std::to_string(l.blobOffset) + " of " + std::to_string(l.blobSizeBytes) + " bytes";
		if (l.blobOffset <= bytes.size() && l.blobSizeBytes <= bytes.size() - l.blobOffset && random.Chance(70)) {
			l.checksum = CLodCache::PageChecksum(std::span<const std::byte>(bytes).subspan(static_cast<size_t>(l.blobOffset), l.blobSizeBytes));
			locatorText += " with their checksum";
		}
	}
	if (random.Chance(15)) {
		locators.push_back({ 0u, 4u, 0u });
		locatorText += ", one locator too many";
	}
	text = damage.text + ", " + std::to_string(bytes.size()) + " bytes" + locatorText;
	const fs::path path = g_root / ("container_" + std::to_string(seed) + ".bin");
	if (!WriteFileBytes(path, bytes)) throw std::runtime_error("could not write the container");

	// The model. A container opens when its magic and version (the first 8 bytes) and its layout hash (the last 8 of the header) are ours.
	const bool opens = bytes.size() >= kContainerHeaderBytes && std::equal(bytes.begin(), bytes.begin() + 8, whole.begin()) &&
		std::equal(bytes.begin() + 24, bytes.begin() + 32, whole.begin() + 24);
	uint32_t headerPages = 0;
	if (opens) std::memcpy(&headerPages, bytes.data() + 12, 4u);
	const auto range = [&](const ClusterLODGroupDiskLocator& l) -> std::optional<Bytes> {
		if (l.blobOffset > bytes.size() || l.blobSizeBytes > bytes.size() - l.blobOffset) return std::nullopt;
		return Bytes(bytes.begin() + static_cast<ptrdiff_t>(l.blobOffset), bytes.begin() + static_cast<ptrdiff_t>(l.blobOffset + l.blobSizeBytes));
	};

	std::vector<uint32_t> wanted;
	std::vector<bool> fetch;
	const bool asRange = random.Chance(40);
	const uint32_t locatorCount = static_cast<uint32_t>(locators.size());
	uint32_t first = 0;
	if (asRange) {
		first = random.Below(locatorCount + 1u);
		for (uint32_t i = random.Below(locatorCount - first + (random.Chance(20) ? 2u : 1u)), at = first; i > 0u; --i) wanted.push_back(at++);
	} else {
		for (uint32_t i = random.Below(6u); i > 0u; --i) wanted.push_back(random.Chance(5) ? locatorCount + random.Below(3u) : random.Below(locatorCount));
	}
	if (random.Chance(50)) {
		for (uint32_t i = random.Below(static_cast<uint32_t>(wanted.size()) + 2u); i > 0u; --i) fetch.push_back(random.Chance(60)); // may be shorter: the rest is fetched
	}
	bool complete = true, emptyPastEnd = false;
	std::vector<Bytes> expected(wanted.size());
	for (size_t i = 0; i < wanted.size(); ++i) {
		if (asRange && wanted[i] >= locatorCount) complete = false; // a range past the end is refused whole
		if (i < fetch.size() && !fetch[i]) continue;
		if (wanted[i] >= locatorCount) {
			complete = false;
			continue;
		}
		const auto blob = range(locators[wanted[i]]);
		if (blob && CLodCache::PageChecksum(*blob) == locators[wanted[i]].checksum) expected[i] = *blob;
		else {
			complete = false;
			emptyPastEnd |= locators[wanted[i]].blobSizeBytes == 0u; // nothing to read: the readers may differ on it
		}
	}
	const auto check = [&](const char* reader, bool readable, bool got, const CLodCache::LoadedGroupPayload& payload) -> std::string {
		if (emptyPastEnd) return {};
		if (got != (readable && complete)) {
			return std::string(reader) + (readable && complete ? " to read the pages, got a refusal" : " to refuse, got the pages accepted");
		}
		if (got && payload.pageBlobs != expected) return std::string(reader) + " to give the file's bytes at the locators, got others";
		return {};
	};

	std::string error;
	{
		std::ifstream file;
		uint32_t count = 0;
		const bool opened = CLodCache::OpenContainerFile(path, file, count);
		if (opened != opens || count != headerPages) {
			error = std::string("the container ") + (opens ? "opened with " : "refused, ") + std::to_string(headerPages) + " pages, got " + (opened ? "opened with " : "refused, ") + std::to_string(count);
		}
		if (error.empty() && opened) {
			CLodCache::LoadedGroupPayload payload;
			const bool got = asRange ? CLodCache::LoadMeshPagesSelective(file, locators, first, static_cast<uint32_t>(wanted.size()), fetch, payload)
									 : CLodCache::LoadMeshPagesSelective(file, locators, wanted, fetch, payload);
			error = check("the stream reader", true, got, payload);
			if (error.empty() && !got) {
				// The one caller clears the stream and goes on with it: a page of the intact part still reads.
				file.clear();
				CLodCache::LoadedGroupPayload header;
				const std::vector<ClusterLODGroupDiskLocator> start{ { 0u, 8u, CLodCache::PageChecksum(std::span<const std::byte>(bytes).first(8u)) } };
				if (!CLodCache::LoadMeshPagesSelective(file, start, 0u, 1u, {}, header) || !std::equal(header.pageBlobs[0].begin(), header.pageBlobs[0].end(), bytes.begin())) {
					error = "a cleared stream to read again after a refused page, got a failure";
				}
			}
		}
	}
	if (error.empty()) {
		CLodCache::LoadedGroupPayload payload;
		const bool got = asRange ? CLodCache::LoadMeshPagesSelectiveMapped(path.wstring(), locators, first, static_cast<uint32_t>(wanted.size()), fetch, payload)
								 : CLodCache::LoadMeshPagesSelectiveMapped(path.wstring(), locators, wanted, fetch, payload);
		error = check("the mapped reader", opens && headerPages == locators.size(), got, payload);
	}
	{
		// The lease checks no header (the metadata was), only ranges. A path keeps its lease for a while, so few cases use one.
		std::shared_ptr<const CLodCache::MappedContainerLease> lease;
		if (error.empty() && seed % 8u == 0u && CLodCache::AcquireMappedContainer(path.wstring(), locatorCount, lease)) {
			for (const ClusterLODGroupDiskLocator& l : locators) {
				std::span<const std::byte> blob;
				const bool got = lease->GetBlob(l.blobOffset, l.blobSizeBytes, blob);
				const auto want = range(l);
				if (l.blobSizeBytes == 0u) continue;
				if (got != want.has_value() || (got && !std::equal(blob.begin(), blob.end(), want->begin(), want->end()))) {
					error = "the lease to give the file's bytes at the locator or refuse it, got the other";
				}
			}
		}
	}
	// Lets go of the readers' mappings, so that the file can go.
	CLodCache::LoadedGroupPayload none;
	CLodCache::LoadMeshPagesSelectiveMapped(std::wstring(), locators, 0u, 0u, {}, none);
	CLodCache::LoadMeshPagesSelectiveMapped(std::wstring(), locators, std::span<const uint32_t>(), {}, none);
	std::error_code ec;
	fs::remove(path, ec);
	return error;
}

// ---- damaged-pages

// Bytes that end where the readable memory does: one byte read past them faults.
class GuardedPage {
public:
	explicit GuardedPage(size_t capacity)
	{
		SYSTEM_INFO info{};
		GetSystemInfo(&info);
		m_page = info.dwPageSize;
		m_size = (capacity + m_page - 1u) / m_page * m_page;
		m_base = static_cast<std::byte*>(VirtualAlloc(nullptr, m_size + m_page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
		DWORD old = 0;
		if (m_base == nullptr || !VirtualProtect(m_base + m_size, m_page, PAGE_NOACCESS, &old)) throw std::runtime_error("no guarded memory");
	}
	~GuardedPage() { VirtualFree(m_base, 0, MEM_RELEASE); }
	GuardedPage(const GuardedPage&) = delete;
	GuardedPage& operator=(const GuardedPage&) = delete;
	std::span<const std::byte> Place(const Bytes& bytes)
	{
		if (bytes.size() > m_size) throw std::runtime_error("the guarded memory is too small");
		std::byte* at = m_base + m_size - bytes.size();
		if (!bytes.empty()) std::memcpy(at, bytes.data(), bytes.size());
		return { at, bytes.size() };
	}

private:
	std::byte* m_base = nullptr;
	size_t m_page = 0, m_size = 0;
};

const char* g_accessor = "Parse";
volatile uint64_t g_sink = 0; // keeps the reads

// Reads a page through everything its class offers, inside the counts it gives. True when Parse accepted it.
bool ReadAll(std::span<const std::byte> bytes)
{
	uint64_t sum = 0;
	const auto add = [&sum](float value) { sum += std::bit_cast<uint32_t>(value); };
	g_accessor = "TrianglePage::Parse";
	CLodCache::TrianglePage page;
	if (CLodCache::TrianglePage::Parse(bytes, page)) {
		for (uint32_t m = 0; m < page.MeshletCount(); ++m) {
			g_accessor = "Meshlet";
			const CLodCache::TriangleMeshlet meshlet = page.Meshlet(m);
			g_accessor = "HostWord";
			sum += page.HostWord(m);
			g_accessor = "UvRemapBlock";
			for (const std::byte b : page.UvRemapBlock(m)) sum += static_cast<uint8_t>(b);
			g_accessor = "NormalSpreadBlock";
			for (const std::byte b : page.NormalSpreadBlock(m)) sum += static_cast<uint8_t>(b);
			for (uint32_t v = 0; v < meshlet.vertexCount; ++v) {
				g_accessor = "Position";
				add(page.Position(meshlet, v).z);
				g_accessor = "Normal";
				if (page.HasNormals()) add(page.Normal(meshlet, v).z);
				g_accessor = "Tangent";
				add(page.Tangent(meshlet, v).w);
				g_accessor = "Color";
				add(page.Color(meshlet, v).z);
				g_accessor = "NormalSpread";
				if (page.HasNormalSpread()) add(page.NormalSpread(m, v));
				g_accessor = "Attribute";
				for (uint32_t s = 0; s < page.AttributeSetCount(); ++s) add(page.Attribute(m, meshlet, s, v).y);
			}
			g_accessor = "AttributeComponents";
			for (uint32_t s = 0; s < page.AttributeSetCount(); ++s) sum += page.AttributeComponents(m, s);
			g_accessor = "Triangle";
			for (uint32_t t = 0; t < meshlet.triangleCount; ++t) {
				for (const uint8_t corner : page.Triangle(meshlet, t)) {
					if (corner >= meshlet.vertexCount) throw std::logic_error("a triangle of an accepted page has vertex " + std::to_string(corner) + " of a cluster of " + std::to_string(meshlet.vertexCount));
				}
			}
		}
		g_accessor = "TrianglePage::Streams";
		uint64_t streams = 0;
		for (const CLodCache::PageStream& stream : page.Streams()) streams += stream.sizeBytes;
		g_sink = g_sink + sum + (streams == bytes.size() ? 1u : 0u);
		if (streams != bytes.size()) throw std::logic_error("the streams of an accepted triangle page add up to " + std::to_string(streams) + " of its " + std::to_string(bytes.size()) + " bytes");
		return true;
	}
	g_accessor = "VoxelPage::Parse";
	CLodCache::VoxelPage voxels;
	if (!CLodCache::VoxelPage::Parse(bytes, voxels)) return false;
	g_accessor = "Cluster";
	for (uint32_t i = 0; i < voxels.ClusterCount(); ++i) {
		const CLodVoxelClusterRecord cluster = voxels.Cluster(i);
		g_accessor = "a cluster's Cube";
		for (uint32_t c = 0; c < cluster.cubeCount; ++c) sum += voxels.Cube(cluster.firstCube + c).cubeCoord;
	}
	g_accessor = "a cube's Attribute";
	for (uint32_t i = 0; i < voxels.CubeCount(); ++i) {
		const CLodVoxelCubeRecord cube = voxels.Cube(i);
		const uint32_t cells = static_cast<uint32_t>(std::popcount(cube.occupancyMask));
		for (uint32_t c = 0; c < cells; ++c) add(voxels.Attribute(cube.firstAttribute + c).opacity);
	}
	g_accessor = "VoxelPage::Streams";
	uint64_t streams = 0;
	for (const CLodCache::PageStream& stream : voxels.Streams()) streams += stream.sizeBytes;
	g_sink = g_sink + sum;
	if (streams != bytes.size()) throw std::logic_error("the streams of an accepted voxel page add up to " + std::to_string(streams) + " of its " + std::to_string(bytes.size()) + " bytes");
	return true;
}

enum class ReadResult { Refused, Accepted, Threw, Faulted };
std::string g_thrown;

__declspec(noinline) ReadResult ReadCaught(std::span<const std::byte> bytes)
{
	try {
		return ReadAll(bytes) ? ReadResult::Accepted : ReadResult::Refused;
	} catch (const std::exception& error) {
		g_thrown = error.what();
		return ReadResult::Threw;
	}
}

int OnlyFaults(DWORD code) { return code == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH; }

// No object of this function needs unwinding, as __try asks.
ReadResult ReadGuarded(const std::span<const std::byte>* bytes)
{
	ReadResult result = ReadResult::Faulted;
	__try {
		result = ReadCaught(*bytes);
	} __except (OnlyFaults(GetExceptionCode())) {
		result = ReadResult::Faulted;
	}
	return result;
}

// Clang's __try sees the faults of the functions called in it, not those of its own block.
__declspec(noinline) void ReadByte(const std::byte* at) { g_sink = g_sink + static_cast<uint8_t>(*reinterpret_cast<const volatile unsigned char*>(at)); }

bool Faults(const std::byte* at)
{
	bool faulted = false;
	__try {
		ReadByte(at);
	} __except (OnlyFaults(GetExceptionCode())) {
		faulted = true;
	}
	return faulted;
}

// Pages of real builds: triangles with every attribute, triangles with positions and normals alone, voxels.
struct PageSet {
	std::vector<Bytes> pages;
	size_t largest = 0;
	void Add(const ClusterLODPrebuildArtifacts& built)
	{
		for (const Bytes& page : built.cacheBuildData.meshPageBlobs) {
			pages.push_back(page);
			largest = std::max(largest, page.size());
		}
	}
};

ClusterLODPrebuildArtifacts BuildSheet(uint32_t n, uint32_t flags, bool blocks)
{
	const uint32_t stride = VertexLayout::VertexSize(flags);
	Bytes vertices(size_t{ n + 1u } * (n + 1u) * stride);
	std::vector<uint32_t> indices;
	std::vector<AttributeSetData> sets;
	if ((flags & kVertexTexcoords) != 0u) {
		sets.push_back({ .name = "uv", .components = 2u });
		sets.push_back({ .name = "scalar", .components = 1u });
	}
	for (uint32_t row = 0; row <= n; ++row) {
		for (uint32_t column = 0; column <= n; ++column) {
			const float u = static_cast<float>(column) / static_cast<float>(n), v = static_cast<float>(row) / static_cast<float>(n);
			std::byte* at = vertices.data() + (size_t{ row } * (n + 1u) + column) * stride;
			const DirectX::XMFLOAT3 p{ u, v, 0.08f * std::sin(u * 17.0f) * std::cos(v * 13.0f) }, normal{ 0.0f, 0.0f, 1.0f };
			const DirectX::XMFLOAT4 tangent{ 1.0f, 0.0f, 0.0f, 1.0f }, color{ u, v, 0.5f, 1.0f };
			const DirectX::XMFLOAT2 uv{ u, v };
			std::memcpy(at + VertexLayout::PositionOffset, &p, sizeof(p));
			std::memcpy(at + VertexLayout::NormalOffset, &normal, sizeof(normal));
			if ((flags & kVertexTangents) != 0u) std::memcpy(at + VertexLayout::TangentOffset(flags), &tangent, sizeof(tangent));
			if ((flags & kVertexTexcoords) != 0u) std::memcpy(at + VertexLayout::TexcoordOffset(flags), &uv, sizeof(uv));
			if ((flags & kVertexColors) != 0u) std::memcpy(at + VertexLayout::ColorOffset(flags), &color, sizeof(color));
			if (!sets.empty()) {
				sets[0].values.push_back(uv);
				sets[1].values.push_back({ u * v, 0.0f });
			}
			if (row < n && column < n) {
				const uint32_t a = row * (n + 1u) + column, b = a + 1u, c = a + n + 1u, d = c + 1u;
				indices.insert(indices.end(), { a, b, d, a, d, c });
			}
		}
	}
	ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
	settings.voxelFork = ClusterLODVoxelForkMode::Off;
	if (blocks) settings.clusterHostWord = [](const ClusterLODClusterHostWordInput& input) { return input.vertexCount; };
	return BuildClusterLODArtifactsFromGeometry(vertices, stride, nullptr, 0u, indices, sets, flags, settings);
}

using CellKey = std::tuple<uint32_t, uint32_t, uint32_t>;

VoxelGroupPayload RandomVoxels(Random& random)
{
	constexpr uint32_t kResolutions[] = { 1u, 2u, 4u, 5u, 16u, 63u, 64u, 1024u, 4096u };
	VoxelGroupPayload payload;
	payload.resolution = kResolutions[random.Below(static_cast<uint32_t>(std::size(kResolutions)))];
	payload.voxelWidth = std::ldexp(1.0f, static_cast<int>(random.Below(9u)) - 4);
	payload.aabbMin = { static_cast<float>(random.Below(17u)) - 8.0f, static_cast<float>(random.Below(17u)) - 8.0f, static_cast<float>(random.Below(17u)) - 8.0f };
	const float side = static_cast<float>(payload.resolution) * payload.voxelWidth;
	payload.aabbMax = { payload.aabbMin.x + side, payload.aabbMin.y + side, payload.aabbMin.z + side };
	std::map<CellKey, VoxelCell> cells;
	const uint32_t count = random.Chance(20) ? 1u : random.Range(1u, random.Chance(20) ? 6000u : 300u);
	const bool dense = random.Chance(50); // near one corner, so that cubes fill up
	const uint32_t reach = dense ? std::min(payload.resolution, 24u) : payload.resolution;
	const uint32_t base = random.Below(payload.resolution - reach + 1u);
	for (uint32_t i = 0; i < count; ++i) {
		VoxelCell cell;
		cell.x = base + random.Below(reach);
		cell.y = base + random.Below(reach);
		cell.z = random.Chance(10) ? payload.resolution - 1u : base + random.Below(reach);
		cell.opacity = random.Chance(10) ? 1.0f : 0.01f + 0.98f * random.Unit();
		cell.sggxAxisAndSigmas = { random.Unit(), random.Unit(), random.Unit(), random.Unit() };
		cell.uv = { random.Unit() * 8.0f - 4.0f, random.Unit() };
		cells[{ cell.x, cell.y, cell.z }] = cell;
	}
	for (const auto& [key, cell] : cells) payload.activeCells.push_back(cell);
	for (size_t i = payload.activeCells.size(); i > 1u; --i) std::swap(payload.activeCells[i - 1u], payload.activeCells[random.Below(static_cast<uint32_t>(i))]);
	return payload;
}

const PageSet& SourcePages()
{
	static const PageSet pages = [] {
		PageSet set;
		set.Add(BuildSheet(20u, kVertexNormals | kVertexTangents | kVertexTexcoords | kVertexColors, true));
		set.Add(BuildSheet(12u, kVertexNormals, false));
		Random random(77u);
		for (int i = 0; i < 3; ++i) {
			VoxelGroupPayload voxels = RandomVoxels(random);
			if (voxels.activeCells.size() > 300u) voxels.activeCells.resize(300u);
			set.Add(BuildVoxelOnlyClusterLODArtifactsFromPayload(voxels, GetDefaultBuilderSettings()));
		}
		return set;
	}();
	return pages;
}

// Contract (CLodPageDecoder.h): Parse refuses a page "with a cluster reaching outside a section, so the accessors below stay in the page".
std::string CaseDamagedPages(uint64_t seed, std::string& text)
{
	Random random(seed);
	const PageSet& set = SourcePages();
	static GuardedPage guarded(set.largest + 4096u);
	const uint32_t index = random.Below(static_cast<uint32_t>(set.pages.size()));
	const Bytes& source = set.pages[index];
	// Many damages of one page: a parse is cheap, and most are refused.
	for (uint32_t round = 0; round < 40u; ++round) {
		Damage damage = DamageBytes(source, random);
		if (random.Chance(30)) {
			// A second one, for what one alone cannot make consistent.
			const Damage more = DamageBytes(damage.bytes, random);
			damage.bytes = more.bytes;
			damage.text += "; " + more.text;
		}
		text = std::string(CLodCache::GetPageKind(source) == CLodCache::PageKind::Triangle ? "triangle" : "voxel") + " page " + std::to_string(index) + " of " +
			std::to_string(source.size()) + " bytes, " + damage.text;
		const std::span<const std::byte> bytes = guarded.Place(damage.bytes);
		const ReadResult result = ReadGuarded(&bytes);
		if (result == ReadResult::Faulted) return std::string("the page refused or read inside its bytes, got a read outside them in ") + g_accessor;
		if (result == ReadResult::Threw) return "the page refused or readable, got: " + g_thrown;
	}
	return {};
}

// ---- voxel-pack

// Contract (CLodPageLayout.h): a cube's coordinate in cubes, a bit a cell (x | y << 2 | z << 4), "the others follow in cell order";
// a cluster's sphere is what culling tests, so it holds the cluster's cells.
std::string CaseVoxelPack(uint64_t seed, std::string& text)
{
	Random random(seed);
	const VoxelGroupPayload payload = RandomVoxels(random);
	const uint32_t maxCubes = random.Chance(50) ? static_cast<uint32_t>(CLOD_VOXEL_MAX_CUBES_PER_CLUSTER) : random.Range(1u, 8u);
	text = std::to_string(payload.activeCells.size()) + " cells of " + std::to_string(payload.resolution) + " per side, voxel width " + std::to_string(payload.voxelWidth) +
		", at most " + std::to_string(maxCubes) + " cubes a cluster";
	const ClusterLODPrebuildArtifacts built = BuildVoxelOnlyClusterLODArtifactsFromPayload(payload, GetDefaultBuilderSettings(), maxCubes);
	std::map<CellKey, const VoxelCell*> left;
	for (const VoxelCell& cell : payload.activeCells) left[{ cell.x, cell.y, cell.z }] = &cell;
	for (const Bytes& bytes : built.cacheBuildData.meshPageBlobs) {
		CLodCache::VoxelPage page;
		std::string error;
		if (!CLodCache::VoxelPage::Parse(bytes, page, &error)) return "voxel pages that parse, got: " + error;
		std::vector<uint32_t> owners(page.CubeCount(), 0u);
		for (uint32_t c = 0; c < page.ClusterCount(); ++c) {
			const CLodVoxelClusterRecord cluster = page.Cluster(c);
			if (cluster.cubeCount == 0u || cluster.cubeCount > maxCubes) return "1 to " + std::to_string(maxCubes) + " cubes a cluster, got " + std::to_string(cluster.cubeCount);
			if (cluster.resolution != payload.resolution || cluster.aabbMinAndVoxelWidth.w != payload.voxelWidth || cluster.aabbMinAndVoxelWidth.x != payload.aabbMin.x ||
				cluster.aabbMinAndVoxelWidth.y != payload.aabbMin.y || cluster.aabbMinAndVoxelWidth.z != payload.aabbMin.z) {
				return "the payload's grid in every cluster, got another";
			}
			for (uint32_t i = cluster.firstCube; i < cluster.firstCube + cluster.cubeCount; ++i) {
				++owners[i];
				const CLodVoxelCubeRecord cube = page.Cube(i);
				uint32_t sample = cube.firstAttribute;
				float opacity = 0.0f;
				for (uint32_t bit = 0; bit < 64u; ++bit) {
					if ((cube.occupancyMask >> bit & 1u) == 0u) continue;
					const uint32_t x = (cube.cubeCoord & 1023u) * 4u + (bit & 3u), y = (cube.cubeCoord >> 10u & 1023u) * 4u + (bit >> 2u & 3u),
								   z = (cube.cubeCoord >> 20u & 1023u) * 4u + (bit >> 4u);
					const std::string where = "cell (" + std::to_string(x) + ", " + std::to_string(y) + ", " + std::to_string(z) + ")";
					const auto found = left.find({ x, y, z });
					if (found == left.end()) return "only the payload's cells, once each, got another or a second " + where;
					const CLodVoxelAttributeSample got = page.Attribute(sample++);
					const VoxelCell& cell = *found->second;
					if (got.opacity != cell.opacity || std::memcmp(&got.uv, &cell.uv, sizeof(cell.uv)) != 0 ||
						std::memcmp(&got.sggxAxisAndSigmas, &cell.sggxAxisAndSigmas, sizeof(cell.sggxAxisAndSigmas)) != 0) {
						return "the values of " + where + ", got another cell's";
					}
					opacity += cell.opacity;
					// Its far corner from the sphere's centre.
					double squared = 0.0;
					const float low[3] = { payload.aabbMin.x, payload.aabbMin.y, payload.aabbMin.z }, center[3] = { cluster.bounds.x, cluster.bounds.y, cluster.bounds.z };
					const uint32_t at[3] = { x, y, z };
					for (int axis = 0; axis < 3; ++axis) {
						const double from = low[axis] + double{ payload.voxelWidth } * at[axis] - center[axis], to = from + payload.voxelWidth;
						squared += std::max(from * from, to * to);
					}
					const double slack = 1.0e-3 * payload.voxelWidth + 1.0e-5 * cluster.bounds.w;
					if (!(std::sqrt(squared) <= cluster.bounds.w + slack)) {
						return "the cluster's sphere of radius " + std::to_string(cluster.bounds.w) + " to hold " + where + ", got its corner " + std::to_string(std::sqrt(squared)) + " from the centre";
					}
					left.erase(found);
				}
				if (std::fabs(cube.opacitySum - opacity) > 1.0e-3f * (1.0f + opacity)) return "a cube's opacity sum " + std::to_string(opacity) + ", got " + std::to_string(cube.opacitySum);
			}
		}
		if (std::any_of(owners.begin(), owners.end(), [](uint32_t n) { return n != 1u; })) return "every cube of a page in one cluster, got one in none or two";
	}
	if (!left.empty()) return "all " + std::to_string(payload.activeCells.size()) + " cells in the pages, got " + std::to_string(left.size()) + " missing";
	return {};
}

// ---- Controls: the tools of this file see what they must.

int Control()
{
	Random random(5u);
	Entry entry = RandomEntry(random, true);
	if (!Difference(entry.data, entry.data).empty()) return Broken("an entry equals itself");
	ClusterLODPrebuiltData changed = entry.data;
	changed.nodeBoneLimit ^= 1u;
	if (Difference(entry.data, changed).empty()) return Broken("a changed value is seen");

	// A read one byte past a guarded page faults and is caught; the source pages are all accepted.
	const PageSet& set = SourcePages();
	uint32_t triangles = 0, voxels = 0;
	for (const Bytes& page : set.pages) (CLodCache::GetPageKind(page) == CLodCache::PageKind::Triangle ? triangles : voxels) += 1u;
	if (triangles < 2u || voxels == 0u) return Broken("triangle and voxel pages to damage");
	GuardedPage guarded(set.largest);
	for (const Bytes& page : set.pages) {
		const std::span<const std::byte> bytes = guarded.Place(page);
		if (ReadGuarded(&bytes) != ReadResult::Accepted) return Broken(std::string("an undamaged page reads, failed in ") + g_accessor + " " + g_thrown);
		if (!Faults(bytes.data() + bytes.size())) return Broken("the memory after a guarded page faults");
	}
	std::puts("CONTROL ok");
	return kPass;
}

struct Property {
	const char* name;
	std::string (*run)(uint64_t seed, std::string& text);
	uint32_t count;
};

constexpr Property kProperties[] = {
	{ "roundtrip", &CaseRoundtrip, 150u },
	{ "damaged-metadata", &CaseDamagedMetadata, 1500u },
	{ "damaged-container", &CaseDamagedContainer, 1000u },
	{ "damaged-pages", &CaseDamagedPages, 2000u },
	{ "voxel-pack", &CaseVoxelPack, 400u },
};

// Folders of runs that ended before they could clean up, or whose mappings kept a file.
void RemoveOldFolders()
{
	std::error_code ec;
	const auto now = fs::file_time_type::clock::now();
	std::vector<fs::path> old;
	for (fs::directory_iterator it(fs::temp_directory_path(ec), ec), end; !ec && it != end; it.increment(ec)) {
		std::error_code entryError;
		if (it->path().filename().wstring().starts_with(L"pclod_cache_") && now - it->last_write_time(entryError) > std::chrono::hours(1) && !entryError) old.push_back(it->path());
	}
	for (const fs::path& path : old) fs::remove_all(path, ec);
}

int Run(int argc, char** argv)
{
	const std::string_view name = argc > 1 ? argv[1] : "";
	const auto property = std::find_if(std::begin(kProperties), std::end(kProperties), [&](const Property& p) { return name == p.name; });
	if (property == std::end(kProperties)) {
		std::puts("usage: pclod_cache_random roundtrip|damaged-metadata|damaged-container|damaged-pages|voxel-pack [seed] [count]");
		return kBroken;
	}
	const uint64_t firstSeed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000u;
	const bool counted = argc > 3;
	const uint32_t count = counted ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : property->count;
	if (const int control = Control(); control != kPass) return control;

	const auto start = std::chrono::steady_clock::now();
	int failures = 0;
	uint32_t done = 0;
	for (; done < count && failures < kMaxFailures; ++done) {
		if (!counted && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > kSecondsPerProperty) break;
		std::string text;
		const std::string error = property->run(firstSeed + done, text);
		if (error.empty()) continue;
		++failures;
		std::printf("BUG pclod_%s: expected %s [seed %llu; %s]\n", property->name, error.c_str(), static_cast<unsigned long long>(firstSeed + done), text.c_str());
	}
	std::printf("%s: %u cases, %d failures\n", property->name, done, failures);
	return failures == 0 ? kPass : kBug;
}

// Registered before the cache makes its own statics, so it runs after they, and the files they map, are gone.
void RemoveRoot()
{
	std::error_code ec;
	fs::remove_all(g_root, ec);
}

} // namespace

int main(int argc, char** argv)
{
	spdlog::set_level(spdlog::level::off); // every damaged file is warned about
	RemoveOldFolders();
	// A cache root of this run's own, chosen before anything resolves the process's; no cache pack.
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	std::error_code ec;
	g_root = fs::temp_directory_path(ec) / ("pclod_cache_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(stamp));
	fs::create_directories(g_root, ec);
	std::atexit(&RemoveRoot);
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	int result = kBroken;
	if (!SetCacheRootPath(g_root)) std::puts("the cache root was already chosen");
	else {
		try {
			result = Run(argc, argv);
		} catch (const std::exception& error) {
			std::printf("unexpected exception: %s\n", error.what());
		}
	}
	std::fflush(stdout);
	fs::remove_all(g_root, ec); // what the cache's container leases still map goes in RemoveRoot
	return result;
}
