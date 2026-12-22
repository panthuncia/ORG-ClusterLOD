#pragma once

// Opacity micromaps baked offline for a CLod mesh's alpha-tested clusters: a sidecar to the mesh's .clodbin, one per
// material they were baked against, named <container stem>.<identity>.clodomm. The path tracer's cluster BVH builds
// each group's micromap array from it (CLodRayTracingSystem); a mesh drawn with another material finds no file of its
// identity and leaves the alpha test to any-hit.
//
// A group's blob is laid out for upload as it is: the micromaps' descriptors (D3D12_RAYTRACING_OPACITY_MICROMAP_DESC),
// then one index unit per cluster (kOpacityMicromapIndexUnitBytes: an int32 per triangle, a micromap of the group's
// array or a special index -1 to -4), then the micromaps' data, which the descriptors' byte offsets point into.
// Clusters are in the order the BVH gives a group's CLAS: its segments, each segment's meshlets.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace org::clod::CLodCache {

// 2: the exact bilinear range over each micro-triangle, and a level per triangle by its texel area.
// 3: baked from the host's coverage (OpacityMicromapCoverageKey): any channel of each read, a UV set, an affine transform.
inline constexpr uint32_t kOpacityMicromapCacheVersion = 3;
// Bytes of indices per cluster: 128 triangles of int32. The BVH's index pool unit (CLOD_RT_OMM_INDEX_UNIT_BYTES).
inline constexpr uint32_t kOpacityMicromapIndexUnitBytes = 512;
inline constexpr uint32_t kOpacityMicromapMaxTrianglesPerCluster = kOpacityMicromapIndexUnitBytes / 4u;
// D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_4_STATE.
inline constexpr uint16_t kOpacityMicromapFormat4State = 2;

// D3D12_RAYTRACING_OPACITY_MICROMAP_DESC, as the array build reads it.
struct OpacityMicromapDesc {
	uint32_t byteOffset = 0; // Into the group's data.
	uint16_t subdivisionLevel = 0;
	uint16_t format = kOpacityMicromapFormat4State;
};
static_assert(sizeof(OpacityMicromapDesc) == 8);

inline constexpr uint32_t kOpacityMicromapMaxCoverageReads = 2;

// One texture read of an alpha test: the texture's identity (for a processed texture, its cache key) and the channel the
// test takes.
struct OpacityMicromapCoverageRead {
	std::string_view texture;
	uint32_t channel = 3;
};

// What an alpha test computes, for the bake and for finding its bake again: the host's coverage for the raster material,
//
//   alpha(uv) = factor * read0(T(uv)).channel0 * read1(T(uv)).channel1,   tested against cutoff,
//
// with uv the triangle's UV set uvSet and T the affine map u' = t0 u + t1 v + t2, v' = t3 u + t4 v + t5. Sampler address
// modes aren't part of it: the bake assumes wrap. Where clamping would differ, the conservative bounds already read both,
// so only an unknown micro-triangle's opaque or transparent subtype could.
struct OpacityMicromapCoverageKey {
	std::array<OpacityMicromapCoverageRead, kOpacityMicromapMaxCoverageReads> reads{};
	uint32_t readCount = 0;
	uint32_t uvSet = 0;
	std::array<float, 6> transform{ 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
	float cutoff = 0.5f;
	float factor = 1.0f;
};

// A nonzero 31-bit hash of the key and kOpacityMicromapCacheVersion. The subdivision level is the file's: the BVH builds
// whatever level was baked.
uint32_t OpacityMicromapIdentity(const OpacityMicromapCoverageKey& key);

// <container stem>.<identity, 8 hex digits>.clodomm, beside the container.
std::wstring OpacityMicromapPath(const std::wstring& containerPath, uint32_t identity);
// The container's size as a reader would see it: its cache pack entry, else the loose file. 0 when there's neither.
uint64_t OpacityMicromapContainerBytes(const std::wstring& containerPath);

struct OpacityMicromapFileInfo {
	uint32_t identity = 0;
	uint32_t subdivisionLevel = 0;
	uint16_t format = kOpacityMicromapFormat4State;
	uint64_t containerBytes = 0; // The .clodbin's size when baked: a rebuilt container makes the file stale.
	uint32_t groupCount = 0;     // The mesh's groups; those without micromaps have no blob.
};

// One group's micromaps, for writing.
struct OpacityMicromapGroupInput {
	uint32_t groupLocalIndex = 0;
	uint32_t clusterCount = 0;
	std::vector<OpacityMicromapDesc> descs;
	std::vector<int32_t> indices; // clusterCount * kOpacityMicromapMaxTrianglesPerCluster.
	std::vector<std::byte> data;
};

// Writes atomically (a temporary renamed into place), and tells the cache pack (CachePack::NoteFileChanged). False with
// a reason on failure.
bool SaveOpacityMicromaps(const std::wstring& path, const OpacityMicromapFileInfo& info, std::span<const OpacityMicromapGroupInput> groups,
	std::string* error = nullptr);

// A group's micromaps as stored: views into the mapped file.
struct OpacityMicromapGroupView {
	uint32_t clusterCount = 0;
	std::span<const OpacityMicromapDesc> descs;
	std::span<const std::byte> indices; // clusterCount index units.
	std::span<const std::byte> data;
	std::span<const std::byte> blob;    // descs, then indices, then data: what uploads.
	uint32_t descsOffset = 0;           // In blob.
	uint32_t indicesOffset = 0;
	uint32_t dataOffset = 0;
	// How many micromaps of each subdivision level (0 to 12), for the array's prebuild.
	std::array<uint32_t, 13> levelCounts{};
};

// A .clodomm, read from the cache pack when it holds it and mapped from the loose file otherwise, and checked whole on
// opening: every group's blob in the file, every index in range, every micromap's data inside its group's. Thread
// safe once open.
class OpacityMicromapFile {
public:
	~OpacityMicromapFile();
	OpacityMicromapFile(const OpacityMicromapFile&) = delete;
	OpacityMicromapFile& operator=(const OpacityMicromapFile&) = delete;

	// Null with a reason when there is no such file, it's stale (another identity or container size) or malformed.
	static std::shared_ptr<const OpacityMicromapFile> Open(const std::wstring& path, uint32_t expectedIdentity, uint64_t expectedContainerBytes,
		std::string* error = nullptr);

	const OpacityMicromapFileInfo& Info() const { return m_info; }
	// False when the group has no micromaps (not alpha tested, or nothing there any-hit couldn't decide).
	bool Group(uint32_t groupLocalIndex, OpacityMicromapGroupView& out) const;

private:
	struct Mapping;
	OpacityMicromapFile() = default;

	std::unique_ptr<Mapping> m_mapping;
	OpacityMicromapFileInfo m_info{};
	std::vector<OpacityMicromapGroupView> m_groups;
};

}
