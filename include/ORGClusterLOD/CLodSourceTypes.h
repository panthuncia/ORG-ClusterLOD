#pragma once

// Source data CLod's build input and cache carry that a host also uses: a mesh's named UV sets, and the reference a skinned
// assembly keeps to the skeleton the host stores beside the cache. BasicRenderer names them MeshUvSetData
// (BasicRenderer/Assets/MeshData.h) and SkeletonArtifactId / SkeletonArtifactReference
// (BasicRenderer/Scene/Animation/SkeletonArtifact.h), as aliases of these.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <DirectXMath.h>

namespace org::clod {

// One named attribute set of a mesh's vertices, parallel to its vertices: a UV set, or any other per-vertex value of one or two
// components a host names (a mask, a weight). The cache stores it as a UV set: a one-component set keeps the first component
// (the second is 0, and stores no bits) and marks its descriptor (CLodMeshletUvDescriptor::uvBits bits 16-23, 0 meaning 2).
// `weight` is how strongly simplification keeps the set's values when it moves a vertex (0: the UV default, light).
struct UvSetData {
	std::string name;
	std::vector<DirectX::XMFLOAT2> values;
	std::uint32_t components = 2; // 1 or 2
	float weight = 0.0f;
};

// The content digest of a skeleton the host stores. The cache stores the 32 bytes as they are.
struct SkeletonReferenceId
{
	std::array<std::uint8_t, 32> digest{};

	bool Empty() const noexcept
	{
		for (std::uint8_t byte : digest) if (byte != 0u) return false;
		return true;
	}
	std::string ToString() const
	{
		static constexpr char hex[] = "0123456789abcdef";
		std::string result(digest.size() * 2u, '0');
		for (std::size_t i = 0; i < digest.size(); ++i) {
			result[i * 2u] = hex[digest[i] >> 4u];
			result[i * 2u + 1u] = hex[digest[i] & 15u];
		}
		return result;
	}
	friend bool operator==(const SkeletonReferenceId&, const SkeletonReferenceId&) = default;
};

// A cached assembly's skeleton (ClusterLODPrebuiltData::assemblySkeletonArtifact): the host's digest, its schema version and
// joint count. CLod never reads the skeleton; on a cache hit the host checks the reference (SetSkeletonReferenceValidator in
// ORGClusterLOD/CLodBuildHost.h).
struct SkeletonReference
{
	SkeletonReferenceId id{};
	std::uint32_t schemaVersion = 0;
	std::uint32_t jointCount = 0;

	bool Empty() const noexcept { return id.Empty() || jointCount == 0; }
};

} // namespace org::clod

namespace std {
template<> struct hash<org::clod::SkeletonReferenceId>
{
	size_t operator()(const org::clod::SkeletonReferenceId& id) const noexcept
	{
		size_t result = 0;
		for (std::uint8_t byte : id.digest) result = (result * 131u) ^ byte;
		return result;
	}
};
}
