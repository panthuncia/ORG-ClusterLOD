#include <ORGClusterLOD/VoxelGroupBuilder.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <embree4/rtcore.h>
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/parallel_sort.h>
#include <oneapi/tbb/task_arena.h>
#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/CLodBuildHost.h>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/CLodVertexFormat.h>

namespace org::clod {

uint32_t ComputeVoxelClusterCullMetadata(
	std::span<const CLodVoxelCubeRecord> cubeRecords,
	uint32_t firstCube,
	uint32_t cubeCount)
{
	uint32_t flags = 0u;
	bool hasSkinned = false;
	bool hasRigid = false;
	const uint32_t endCube = std::min<uint32_t>(
		static_cast<uint32_t>(cubeRecords.size()),
		firstCube + cubeCount);
	for (uint32_t cubeIndex = firstCube; cubeIndex < endCube; ++cubeIndex)
	{
		if (cubeRecords[cubeIndex].dominantBoneIndex != CLOD_VOXEL_STATIC_BONE_INDEX)
		{
			hasSkinned = true;
		}
		else
		{
			hasRigid = true;
		}
	}
	if (hasSkinned)
		flags |= CLOD_CLUSTER_CULL_FLAG_ANIMATED | CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW;
	if (hasRigid)
		flags |= CLOD_CLUSTER_CULL_FLAG_RIGID_COMPONENT;
	return CLodPackClusterCullMetadata(CLOD_CLUSTER_KIND_VOXEL, flags, 0u, 0u);
}

namespace
{
	// Helpers

	using org::clod::sggx::CompressSGGXToAxial;
	using org::clod::sggx::EncodeAxialSGGX;
	using org::clod::sggx::Float3;
	using org::clod::sggx::SGGXFromNormal;
	using org::clod::sggx::SymmetricMatrix3;
	using org::clod::sggx::BuildSGGXFromNormals;
	using org::clod::sggx::BuildSGGXFromWeightedNormals;

	struct PackedSkinningInfluences
	{
		DirectX::XMUINT4 joints0{ 0, 0, 0, 0 };
		DirectX::XMUINT4 joints1{ 0, 0, 0, 0 };
		DirectX::XMFLOAT4 weights0{ 0, 0, 0, 0 };
		DirectX::XMFLOAT4 weights1{ 0, 0, 0, 0 };
	};

	uint32_t PackVoxelCubeActiveBounds(uint32_t minX, uint32_t minY, uint32_t minZ, uint32_t maxX, uint32_t maxY, uint32_t maxZ)
	{
		return
			((minX & 0x3u) << 0u) |
			((minY & 0x3u) << 2u) |
			((minZ & 0x3u) << 4u) |
			((maxX & 0x3u) << 6u) |
			((maxY & 0x3u) << 8u) |
			((maxZ & 0x3u) << 10u);
	}

	Float3 ReadPosition(const std::vector<std::byte>& vertices, size_t stride, uint32_t index)
	{
		Float3 p;
		const size_t offset = static_cast<size_t>(index) * stride;
		std::memcpy(&p.x, vertices.data() + offset, sizeof(float));
		std::memcpy(&p.y, vertices.data() + offset + sizeof(float), sizeof(float));
		std::memcpy(&p.z, vertices.data() + offset + sizeof(float) * 2, sizeof(float));
		return p;
	}

	Float3 ReadNormal(const std::vector<std::byte>& vertices, size_t stride, uint32_t index)
	{
		if (stride < org::clod::VertexLayout::NormalOffset + sizeof(float) * 3u)
		{
			return Float3(0.0f, 0.0f, 0.0f);
		}

		Float3 n;
		const size_t offset = static_cast<size_t>(index) * stride + org::clod::VertexLayout::NormalOffset;
		std::memcpy(&n.x, vertices.data() + offset, sizeof(float));
		std::memcpy(&n.y, vertices.data() + offset + sizeof(float), sizeof(float));
		std::memcpy(&n.z, vertices.data() + offset + sizeof(float) * 2, sizeof(float));
		return n;
	}

	DirectX::XMFLOAT2 ReadTexcoord(const std::vector<std::byte>& vertices, size_t stride, uint32_t index)
	{
		const size_t texcoordOffset = org::clod::VertexLayout::TexcoordOffset(org::clod::kVertexTexcoords);
		if (stride < texcoordOffset + sizeof(float) * 2u || stride == 0u || index >= vertices.size() / stride)
		{
			return DirectX::XMFLOAT2(0.0f, 0.0f);
		}

		DirectX::XMFLOAT2 uv{};
		const size_t offset = static_cast<size_t>(index) * stride + texcoordOffset;
		std::memcpy(&uv.x, vertices.data() + offset, sizeof(float));
		std::memcpy(&uv.y, vertices.data() + offset + sizeof(float), sizeof(float));
		return uv;
	}

	DirectX::XMFLOAT2 InterpolateUv(const DirectX::XMFLOAT2& uv0, const DirectX::XMFLOAT2& uv1, const DirectX::XMFLOAT2& uv2, float bary0, float bary1, float bary2)
	{
		return DirectX::XMFLOAT2(
			uv0.x * bary0 + uv1.x * bary1 + uv2.x * bary2,
			uv0.y * bary0 + uv1.y * bary1 + uv2.y * bary2);
	}

	struct WeldCellKey
	{
		int64_t x = 0;
		int64_t y = 0;
		int64_t z = 0;

		bool operator==(const WeldCellKey&) const = default;
	};

	struct WeldCellKeyHash
	{
		size_t operator()(const WeldCellKey& key) const
		{
			size_t seed = std::hash<int64_t>{}(key.x);
			seed ^= std::hash<int64_t>{}(key.y) + 0x9E3779B9u + (seed << 6u) + (seed >> 2u);
			seed ^= std::hash<int64_t>{}(key.z) + 0x9E3779B9u + (seed << 6u) + (seed >> 2u);
			return seed;
		}
	};

	class DisjointSet
	{
	public:
		explicit DisjointSet(uint32_t count) : m_parent(count), m_rank(count, 0u)
		{
			std::iota(m_parent.begin(), m_parent.end(), 0u);
		}

		uint32_t Find(uint32_t value)
		{
			uint32_t root = value;
			while (m_parent[root] != root)
			{
				root = m_parent[root];
			}
			while (m_parent[value] != value)
			{
				const uint32_t next = m_parent[value];
				m_parent[value] = root;
				value = next;
			}
			return root;
		}

		void Unite(uint32_t lhs, uint32_t rhs)
		{
			lhs = Find(lhs);
			rhs = Find(rhs);
			if (lhs == rhs)
			{
				return;
			}
			if (m_rank[lhs] < m_rank[rhs])
			{
				std::swap(lhs, rhs);
			}
			m_parent[rhs] = lhs;
			if (m_rank[lhs] == m_rank[rhs])
			{
				++m_rank[lhs];
			}
		}

	private:
		std::vector<uint32_t> m_parent;
		std::vector<uint8_t> m_rank;
	};

	// For each vertex the number of its place; vertices closer than a millionth of the mesh's size share one.
	std::vector<uint32_t> WeldVertices(const std::vector<std::byte>& vertices, size_t vertexStrideBytes, size_t vertexCount)
	{
		Float3 boundsMin(
			std::numeric_limits<float>::max(),
			std::numeric_limits<float>::max(),
			std::numeric_limits<float>::max());
		Float3 boundsMax(
			-std::numeric_limits<float>::max(),
			-std::numeric_limits<float>::max(),
			-std::numeric_limits<float>::max());
		std::vector<Float3> positions(vertexCount);
		for (uint32_t vertexIndex = 0u; vertexIndex < vertexCount; ++vertexIndex)
		{
			const Float3 position = ReadPosition(vertices, vertexStrideBytes, vertexIndex);
			positions[vertexIndex] = position;
			if (std::isfinite(position.x) && std::isfinite(position.y) && std::isfinite(position.z))
			{
				boundsMin.x = std::min(boundsMin.x, position.x);
				boundsMin.y = std::min(boundsMin.y, position.y);
				boundsMin.z = std::min(boundsMin.z, position.z);
				boundsMax.x = std::max(boundsMax.x, position.x);
				boundsMax.y = std::max(boundsMax.y, position.y);
				boundsMax.z = std::max(boundsMax.z, position.z);
			}
		}
		const Float3 boundsExtent = boundsMax - boundsMin;
		const float boundsDiagonal = std::sqrt(std::max(0.0f, boundsExtent.lengthSq()));
		const float positionEpsilon = std::max(1.0e-6f, std::isfinite(boundsDiagonal) ? boundsDiagonal * 1.0e-6f : 1.0e-6f);
		const float invPositionEpsilon = 1.0f / positionEpsilon;

		// The weld grid: an open-addressed table from cell to the first and last weld id in it, the ids in a cell chained in the
		// order they were made (what a list per cell would hold, without an allocation per cell).
		struct WeldCell
		{
			uint32_t first = std::numeric_limits<uint32_t>::max(); // its cell is weldCellOf[first]
			uint32_t last = 0u;
		};
		std::vector<WeldCellKey> weldCellOf;
		size_t cellCapacity = 16u;
		while (cellCapacity < static_cast<size_t>(vertexCount) * 2u)
		{
			cellCapacity *= 2u;
		}
		std::vector<WeldCell> weldGrid(cellCapacity);
		const auto cellHash = [](const WeldCellKey& key) {
			uint64_t h = static_cast<uint64_t>(key.x) * 0x9E3779B97F4A7C15ull;
			h = (h ^ (h >> 29) ^ static_cast<uint64_t>(key.y)) * 0xBF58476D1CE4E5B9ull;
			h = (h ^ (h >> 31) ^ static_cast<uint64_t>(key.z)) * 0x94D049BB133111EBull;
			return static_cast<size_t>(h ^ (h >> 32));
		};
		// Most of a vertex's 27 neighbour cells are empty, and hashing and probing the grid for each misses the cache. A bit per
		// filter key (a few bits per cell, small enough to stay in cache) says which cells may hold a weld; a clear bit skips the
		// probe, which would have found nothing, so the welds are the same. The key is linear in the cell, so a neighbour's is the
		// cell's plus a constant.
		const size_t filterBits = std::min<size_t>(cellCapacity * 4u, size_t(1) << 27u);
		const uint32_t filterShift = 64u - static_cast<uint32_t>(std::countr_zero(filterBits));
		std::vector<uint64_t> cellFilter(filterBits / 64u, 0u);
		constexpr uint64_t kFilterX = 0x9E3779B97F4A7C15ull, kFilterY = 0xC2B2AE3D27D4EB4Full, kFilterZ = 0x165667B19E3779F9ull;
		const auto filterKey = [](const WeldCellKey& key) {
			return static_cast<uint64_t>(key.x) * kFilterX + static_cast<uint64_t>(key.y) * kFilterY + static_cast<uint64_t>(key.z) * kFilterZ;
		};
		const auto filterHas = [&](uint64_t key) {
			const uint64_t bit = key >> filterShift;
			return (cellFilter[bit >> 6u] & (uint64_t{ 1u } << (bit & 63u))) != 0u;
		};
		uint64_t neighbourKeyOffsets[27];
		for (int32_t dz = -1, i = 0; dz <= 1; ++dz)
		{
			for (int32_t dy = -1; dy <= 1; ++dy)
			{
				for (int32_t dx = -1; dx <= 1; ++dx, ++i)
				{
					neighbourKeyOffsets[i] = static_cast<uint64_t>(static_cast<int64_t>(dx)) * kFilterX +
						static_cast<uint64_t>(static_cast<int64_t>(dy)) * kFilterY + static_cast<uint64_t>(static_cast<int64_t>(dz)) * kFilterZ;
				}
			}
		}
		const auto findCellHashed = [&](const WeldCellKey& key, size_t hash) -> WeldCell& {
			size_t slot = hash & (cellCapacity - 1u);
			while (weldGrid[slot].first != std::numeric_limits<uint32_t>::max() && !(weldCellOf[weldGrid[slot].first] == key))
			{
				slot = (slot + 1u) & (cellCapacity - 1u);
			}
			return weldGrid[slot];
		};
		std::vector<uint32_t> nextInCell;
		std::vector<Float3> weldPositions;
		std::vector<uint32_t> vertexWeldIds(vertexCount);
		for (uint32_t vertexIndex = 0u; vertexIndex < vertexCount; ++vertexIndex)
		{
			const Float3 position = positions[vertexIndex];
			if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z))
			{
				vertexWeldIds[vertexIndex] = static_cast<uint32_t>(weldPositions.size());
				weldPositions.push_back(position);
				nextInCell.push_back(std::numeric_limits<uint32_t>::max());
				weldCellOf.push_back(WeldCellKey{ INT64_MIN, INT64_MIN, INT64_MIN });
				continue;
			}
			const WeldCellKey cell{
				static_cast<int64_t>(std::floor(position.x * invPositionEpsilon)),
				static_cast<int64_t>(std::floor(position.y * invPositionEpsilon)),
				static_cast<int64_t>(std::floor(position.z * invPositionEpsilon)) };
			uint32_t weldId = std::numeric_limits<uint32_t>::max();
			const uint64_t cellKey = filterKey(cell);
			for (int32_t dz = -1, i = 0; dz <= 1 && weldId == std::numeric_limits<uint32_t>::max(); ++dz)
			{
				for (int32_t dy = -1; dy <= 1 && weldId == std::numeric_limits<uint32_t>::max(); ++dy)
				{
					for (int32_t dx = -1; dx <= 1 && weldId == std::numeric_limits<uint32_t>::max(); ++dx, ++i)
					{
						if (!filterHas(cellKey + neighbourKeyOffsets[i]))
						{
							continue;
						}
						const WeldCellKey neighbour{ cell.x + dx, cell.y + dy, cell.z + dz };
						const WeldCell& found = findCellHashed(neighbour, cellHash(neighbour));
						for (uint32_t candidate = found.first; candidate != std::numeric_limits<uint32_t>::max(); candidate = nextInCell[candidate])
						{
							const Float3 delta = weldPositions[candidate] - position;
							if (delta.lengthSq() <= positionEpsilon * positionEpsilon)
							{
								weldId = candidate;
								break;
							}
						}
					}
				}
			}
			if (weldId == std::numeric_limits<uint32_t>::max())
			{
				weldId = static_cast<uint32_t>(weldPositions.size());
				weldPositions.push_back(position);
				nextInCell.push_back(std::numeric_limits<uint32_t>::max());
				weldCellOf.push_back(cell);
				const uint64_t bit = cellKey >> filterShift;
				cellFilter[bit >> 6u] |= uint64_t{ 1u } << (bit & 63u);
				WeldCell& slot = findCellHashed(cell, cellHash(cell));
				if (slot.first == std::numeric_limits<uint32_t>::max())
				{
					slot.first = weldId;
				}
				else
				{
					nextInCell[slot.last] = weldId;
				}
				slot.last = weldId;
			}
			vertexWeldIds[vertexIndex] = weldId;
		}
		return vertexWeldIds;
	}

	std::vector<uint32_t> BuildTriangleUvChartIds(
		const std::vector<std::byte>& vertices,
		size_t vertexStrideBytes,
		const std::vector<uint32_t>& triangleIndices)
	{
		const size_t vertexCount = vertexStrideBytes > 0u ? vertices.size() / vertexStrideBytes : 0u;
		const uint32_t triangleCount = static_cast<uint32_t>(triangleIndices.size() / 3u);
		std::vector<uint32_t> chartIds(triangleCount);
		std::iota(chartIds.begin(), chartIds.end(), 0u);
		if (vertexCount == 0u || triangleCount == 0u)
		{
			return chartIds;
		}

		const std::vector<uint32_t> vertexWeldIds = WeldVertices(vertices, vertexStrideBytes, vertexCount);

		constexpr float kUvContinuityEpsilon = 1.0e-5f;
		auto uvMatches = [](const DirectX::XMFLOAT2& lhs, const DirectX::XMFLOAT2& rhs)
		{
			return std::isfinite(lhs.x) && std::isfinite(lhs.y) &&
				std::isfinite(rhs.x) && std::isfinite(rhs.y) &&
				std::abs(lhs.x - rhs.x) <= kUvContinuityEpsilon &&
				std::abs(lhs.y - rhs.y) <= kUvContinuityEpsilon;
		};

		// Triangles sharing a welded edge with matching UVs join one chart. Each triangle is united with every earlier one on its
		// edge that matches, and the chart ids are each component's lowest triangle, so the result depends only on which pairs
		// match: the edges are grouped by sorting, not by a map of lists.
		DisjointSet charts(triangleCount);
		struct EdgeEntry
		{
			uint32_t weldA, weldB, triangleIndex;
			DirectX::XMFLOAT2 uvA, uvB;
		};
		std::vector<EdgeEntry> edges;
		edges.reserve(static_cast<size_t>(triangleCount) * 3u);
		for (uint32_t triangleIndex = 0u; triangleIndex < triangleCount; ++triangleIndex)
		{
			const uint32_t indices[3] = {
				triangleIndices[static_cast<size_t>(triangleIndex) * 3u + 0u],
				triangleIndices[static_cast<size_t>(triangleIndex) * 3u + 1u],
				triangleIndices[static_cast<size_t>(triangleIndex) * 3u + 2u] };
			for (uint32_t edgeIndex = 0u; edgeIndex < 3u; ++edgeIndex)
			{
				const uint32_t vertexA = indices[edgeIndex];
				const uint32_t vertexB = indices[(edgeIndex + 1u) % 3u];
				if (vertexA >= vertexCount || vertexB >= vertexCount)
				{
					continue;
				}
				uint32_t weldA = vertexWeldIds[vertexA];
				uint32_t weldB = vertexWeldIds[vertexB];
				DirectX::XMFLOAT2 uvA = ReadTexcoord(vertices, vertexStrideBytes, vertexA);
				DirectX::XMFLOAT2 uvB = ReadTexcoord(vertices, vertexStrideBytes, vertexB);
				if (weldA == weldB)
				{
					continue;
				}
				if (weldB < weldA)
				{
					std::swap(weldA, weldB);
					std::swap(uvA, uvB);
				}
				edges.push_back(EdgeEntry{ weldA, weldB, triangleIndex, uvA, uvB });
			}
		}
		oneapi::tbb::parallel_sort(edges.begin(), edges.end(), [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
			return lhs.weldA != rhs.weldA ? lhs.weldA < rhs.weldA : lhs.weldB != rhs.weldB ? lhs.weldB < rhs.weldB : lhs.triangleIndex < rhs.triangleIndex;
		});
		for (size_t first = 0u; first < edges.size();)
		{
			size_t end = first + 1u;
			while (end < edges.size() && edges[end].weldA == edges[first].weldA && edges[end].weldB == edges[first].weldB)
			{
				++end;
			}
			for (size_t i = first + 1u; i < end; ++i)
			{
				for (size_t j = first; j < i; ++j)
				{
					if (uvMatches(edges[i].uvA, edges[j].uvA) && uvMatches(edges[i].uvB, edges[j].uvB))
					{
						charts.Unite(edges[i].triangleIndex, edges[j].triangleIndex);
					}
				}
			}
			first = end;
		}

		std::vector<uint32_t> componentMinimum(triangleCount, std::numeric_limits<uint32_t>::max());
		for (uint32_t triangleIndex = 0u; triangleIndex < triangleCount; ++triangleIndex)
		{
			const uint32_t root = charts.Find(triangleIndex);
			componentMinimum[root] = std::min(componentMinimum[root], triangleIndex);
		}
		for (uint32_t triangleIndex = 0u; triangleIndex < triangleCount; ++triangleIndex)
		{
			chartIds[triangleIndex] = componentMinimum[charts.Find(triangleIndex)];
		}
		return chartIds;
	}

	// The same for the triangles from each of `first` to the next on their own, side by side. The weld is most of the time and has one thread each.
	std::vector<uint32_t> BuildTriangleUvChartIds(const std::vector<std::byte>& vertices, size_t vertexStrideBytes, const std::vector<uint32_t>& triangleIndices,
		std::span<const uint32_t> first)
	{
		if (first.size() < 2u || vertexStrideBytes == 0u)
		{
			return BuildTriangleUvChartIds(vertices, vertexStrideBytes, triangleIndices);
		}
		std::vector<uint32_t> chartIds(triangleIndices.size() / 3u);
		org::clod::ParallelFor("VoxelGroupBuilder::UvCharts", first.size(), [&](size_t i)
		{
			const auto begin = triangleIndices.begin() + size_t{ first[i] } * 3u;
			const auto end = i + 1u < first.size() ? triangleIndices.begin() + size_t{ first[i + 1u] } * 3u : triangleIndices.end();
			if (begin == end) return;
			const auto [low, high] = std::minmax_element(begin, end);
			const uint32_t base = *low;
			const std::vector<std::byte> own(vertices.begin() + base * vertexStrideBytes, vertices.begin() + (size_t{ *high } + 1u) * vertexStrideBytes);
			std::vector<uint32_t> indices(begin, end);
			for (uint32_t& index : indices) index -= base;
			const std::vector<uint32_t> charts = BuildTriangleUvChartIds(own, vertexStrideBytes, indices);
			for (size_t t = 0; t < charts.size(); ++t) chartIds[first[i] + t] = first[i] + charts[t];
		});
		return chartIds;
	}

	Float3 ToFloat3(const DirectX::XMFLOAT3& v) { return { v.x, v.y, v.z }; }
	DirectX::XMFLOAT3 ToXM(const Float3& v) { return { v.x, v.y, v.z }; }
	Float3 TriangleNormal(const Float3& a, const Float3& b, const Float3& c)
	{
		return (b - a).cross(c - a).normalized();
	}

	bool ReadSkinningInfluences(
		const std::vector<std::byte>& skinningVertices,
		size_t skinningVertexStrideBytes,
		uint32_t vertexIndex,
		PackedSkinningInfluences& outInfluences)
	{
		constexpr size_t kSkinningInfluenceOffset = sizeof(DirectX::XMFLOAT3) + sizeof(DirectX::XMFLOAT3);
		if (skinningVertexStrideBytes < kSkinningInfluenceOffset + sizeof(PackedSkinningInfluences))
		{
			return false;
		}

		const size_t vertexCount = skinningVertices.size() / skinningVertexStrideBytes;
		if (vertexIndex >= vertexCount)
		{
			return false;
		}

		const size_t sourceByteOffset = static_cast<size_t>(vertexIndex) * skinningVertexStrideBytes + kSkinningInfluenceOffset;
		std::memcpy(&outInfluences, skinningVertices.data() + sourceByteOffset, sizeof(PackedSkinningInfluences));
		return true;
	}

	void AccumulateInfluenceSet(
		const DirectX::XMUINT4& joints,
		const DirectX::XMFLOAT4& weights,
		std::unordered_map<uint32_t, float>& boneWeights)
	{
		const uint32_t jointValues[4] = { joints.x, joints.y, joints.z, joints.w };
		const float weightValues[4] = { weights.x, weights.y, weights.z, weights.w };
		for (uint32_t influenceIndex = 0; influenceIndex < 4u; ++influenceIndex)
		{
			if (weightValues[influenceIndex] <= 0.0f)
			{
				continue;
			}

			boneWeights[jointValues[influenceIndex]] += weightValues[influenceIndex];
		}
	}

	uint32_t SelectDominantBoneIndex(const std::unordered_map<uint32_t, float>& boneWeights)
	{
		uint32_t dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
		float dominantWeight = 0.0f;
		for (const auto& [boneIndex, weight] : boneWeights)
		{
			if (weight <= dominantWeight)
			{
				continue;
			}

			dominantBoneIndex = boneIndex;
			dominantWeight = weight;
		}

		return dominantBoneIndex;
	}

	// Ray `ray` of a face of across x across rays, along an axis: where it crosses the face, in cells from the grid's corner along the two axes after
	// it, anywhere in its own square of the face. The same for all cells of the row, so that what it meets in one tells what it has passed in
	// the others. Half of the rays go each way: what a cell is seen as from either side counts.
	struct VoxelRowRay
	{
		double u = 0.0, v = 0.0;
		bool backwards = false;
	};

	VoxelRowRay RowRay(uint32_t axis, uint32_t rowU, uint32_t rowV, uint32_t ray, uint32_t across)
	{
		uint64_t x = (uint64_t{ axis } << 60u | uint64_t{ rowU } << 34u | uint64_t{ rowV } << 8u | ray) + 0x9e3779b97f4a7c15ull;
		x = (x ^ x >> 30u) * 0xbf58476d1ce4e5b9ull;
		x = (x ^ x >> 27u) * 0x94d049bb133111ebull;
		x ^= x >> 31u;
		const uint32_t column = ray % across, line = ray / across;
		const auto place = [&](uint32_t cell, uint32_t square, uint64_t random) { return cell + (square + static_cast<double>(random & 0xFFFFFFu) * 0x1p-24) / across; };
		return { place(rowU, column, x), place(rowV, line, x >> 32u), (column + line) % 2u != 0u };
	}

	// What one ray meets first in a cell, of the triangles that count for a refined group.
	struct RowHit
	{
		uint32_t cell = 0;  // in its brick
		uint32_t group = 0; // VoxelizeTrianglesInput::groups
		uint32_t axis = 0;
		uint32_t ray = 0;
		float weight = 1.0f;
		Float3 normal{};
		DirectX::XMFLOAT2 uv{};
		uint64_t triangle = 0;

		auto Order() const { return std::tuple(cell, group, axis, ray); }
	};

	// Of a cell's hits, the one whose texture coordinate is nearest to the mean of the chart that most of them are in.
	const RowHit* RepresentativeOf(std::span<const RowHit* const> hits, const VoxelSourceTriangleBVH& source)
	{
		struct Chart
		{
			uint64_t id = 0;
			float weight = 0.0f;
			DirectX::XMFLOAT2 uv{};
		};
		std::vector<Chart> charts;
		const auto isRead = [](const RowHit& hit) { return hit.weight > 0.0f && std::isfinite(hit.uv.x) && std::isfinite(hit.uv.y); };
		for (const RowHit* const hit : hits)
		{
			if (!isRead(*hit)) continue;
			const uint64_t id = source.UvChart(hit->triangle);
			auto chart = std::ranges::find(charts, id, &Chart::id);
			if (chart == charts.end()) chart = charts.insert(charts.end(), Chart{ .id = id });
			chart->weight += hit->weight;
			chart->uv.x += hit->uv.x * hit->weight;
			chart->uv.y += hit->uv.y * hit->weight;
		}
		if (charts.empty()) return nullptr;
		const Chart& most = *std::ranges::min_element(charts, {}, [](const Chart& chart) { return std::pair(-chart.weight, chart.id); });
		const DirectX::XMFLOAT2 mean(most.uv.x / most.weight, most.uv.y / most.weight);
		const RowHit* best = nullptr;
		std::tuple<float, float, uint64_t> least{};
		for (const RowHit* const hit : hits)
		{
			if (!isRead(*hit) || source.UvChart(hit->triangle) != most.id) continue;
			const float dx = hit->uv.x - mean.x, dy = hit->uv.y - mean.y;
			const std::tuple key(dx * dx + dy * dy, -hit->weight, hit->triangle);
			if (best != nullptr && !(key < least)) continue;
			best = hit;
			least = key;
		}
		return best;
	}

	DirectX::XMFLOAT2 ComputeTriangleUvDensity(
		const Float3& p0,
		const Float3& p1,
		const Float3& p2,
		const DirectX::XMFLOAT2& uv0,
		const DirectX::XMFLOAT2& uv1,
		const DirectX::XMFLOAT2& uv2)
	{
		const Float3 edge1 = p1 - p0;
		const Float3 edge2 = p2 - p0;
		const DirectX::XMFLOAT2 duv1{ uv1.x - uv0.x, uv1.y - uv0.y };
		const DirectX::XMFLOAT2 duv2{ uv2.x - uv0.x, uv2.y - uv0.y };
		const float determinant = duv1.x * duv2.y - duv2.x * duv1.y;
		if (!std::isfinite(determinant) || std::abs(determinant) <= 1.0e-10f)
		{
			return { -1.0f, -1.0f };
		}

		const float invDeterminant = 1.0f / determinant;
		const Float3 dPdu = (edge1 * duv2.y - edge2 * duv1.y) * invDeterminant;
		const Float3 dPdv = (edge2 * duv1.x - edge1 * duv2.x) * invDeterminant;
		const float dPduLength = std::sqrt(std::max(0.0f, dPdu.lengthSq()));
		const float dPdvLength = std::sqrt(std::max(0.0f, dPdv.lengthSq()));
		const float densityU = std::isfinite(dPduLength) && dPduLength > 1.0e-6f
			? 1.0f / dPduLength
			: -1.0f;
		const float densityV = std::isfinite(dPdvLength) && dPdvLength > 1.0e-6f
			? 1.0f / dPdvLength
			: -1.0f;
		return {
			std::isfinite(densityU) ? densityU : -1.0f,
			std::isfinite(densityV) ? densityV : -1.0f };
	}

	bool ApplyCoverageMaterialSample(
		const VoxelCoverageMaterialSampler* sampler,
		VoxelCoverageHit& hit,
		Float3& normal,
		float& weight)
	{
		weight = 1.0f;
		if (sampler == nullptr)
		{
			return true;
		}

		const VoxelCoverageMaterialSample sample = (*sampler)(hit);
		if (!sample.accepted || sample.weight <= 0.0f || !std::isfinite(sample.weight))
		{
			return false;
		}

		weight = sample.weight;
		if (sample.overrideUv && std::isfinite(sample.uv.x) && std::isfinite(sample.uv.y))
		{
			hit.uv = sample.uv;
		}
		if (sample.overrideNormal &&
			std::isfinite(sample.normal.x) &&
			std::isfinite(sample.normal.y) &&
			std::isfinite(sample.normal.z))
		{
			const Float3 sampledNormal(sample.normal.x, sample.normal.y, sample.normal.z);
			if (sampledNormal.lengthSq() > 1.0e-20f)
			{
				normal = sampledNormal.normalized();
				hit.normal = sample.normal;
			}
		}
		return true;
	}

	// Morton code: 10-bit per axis -> 30-bit interleaved
	uint32_t ExpandBits10(uint32_t v)
	{
		// Spread 10 bits across 30 bits: --9--8--7--6--5--4--3--2--1--0
		v = (v | (v << 16)) & 0x030000FFu;
		v = (v | (v << 8)) & 0x0300F00Fu;
		v = (v | (v << 4)) & 0x030C30C3u;
		v = (v | (v << 2)) & 0x09249249u;
		return v;
	}

	uint32_t Morton3D(uint32_t x, uint32_t y, uint32_t z)
	{
		return (ExpandBits10(x) << 2) | (ExpandBits10(y) << 1) | ExpandBits10(z);
	}

	uint32_t PackCubeCoord(uint32_t cubeX, uint32_t cubeY, uint32_t cubeZ)
	{
		if (std::max({ cubeX, cubeY, cubeZ }) >= CLOD_VOXEL_MAX_GRID_RESOLUTION / 4u)
		{
			throw std::out_of_range("CLod voxel cube outside the addressable grid: its voxels are too narrow for the extent");
		}
		return cubeX | (cubeY << 10u) | (cubeZ << 20u);
	}
}

struct VoxelSourceTriangleBVH::EmbreeScene
{
	std::vector<uint32_t> triangleUvChartIds;
	RTCScene scene = nullptr;

	~EmbreeScene()
	{
		if (scene != nullptr) rtcReleaseScene(scene);
	}
};

namespace
{
	RTCDevice GetVoxelCoverageEmbreeDevice()
	{
		static RTCDevice device = []() {
			RTCDevice created = rtcNewDevice(nullptr);
			// A failed commit leaves an empty scene that misses every ray, which otherwise looks like geometry with no coverage.
			rtcSetDeviceErrorFunction(created, [](void*, RTCError code, const char* message) {
				spdlog::error("Voxel coverage Embree error {}: {}", static_cast<int>(code), message != nullptr ? message : "");
			}, nullptr);
			return created;
		}();
		return device;
	}

	// A scene that could not be built must not be traced: it misses every ray, or worse.
	void CommitVoxelScene(RTCDevice device, RTCScene scene, size_t size, const char* of)
	{
		rtcCommitScene(scene);
		if (const RTCError failure = rtcGetDeviceError(device); failure != RTC_ERROR_NONE)
		{
			throw std::runtime_error("voxel coverage: the ray tree of " + std::to_string(size) + of + " could not be built, " +
				(failure == RTC_ERROR_OUT_OF_MEMORY ? "out of memory" : "Embree error " + std::to_string(static_cast<int>(failure))));
		}
	}
}

VoxelSourceTriangleBVH::VoxelSourceTriangleBVH() = default;
VoxelSourceTriangleBVH::~VoxelSourceTriangleBVH() = default;

void VoxelSourceTriangleBVH::Build(
	const std::vector<std::byte>* vertices,
	size_t vertexStrideBytes,
	const std::vector<uint32_t>* triangleIndices,
	const std::vector<std::byte>* skinningVertices,
	size_t skinningVertexStrideBytes,
	const std::vector<int32_t>* triangleRefinedGroupIds)
{
	ZoneScopedN("VoxelSourceTriangleBVH::Build");
	m_vertices = vertices;
	m_vertexStrideBytes = vertexStrideBytes;
	m_skinningVertices = skinningVertices;
	m_skinningVertexStrideBytes = skinningVertexStrideBytes;
	m_triangleIndices = triangleIndices;
	m_triangleRefinedGroupIds = triangleRefinedGroupIds;
	m_placements.clear();
	m_uvDensity = { 0.0f, 0.0f };
	m_embreeScene.reset();

	if (vertices == nullptr || triangleIndices == nullptr || vertexStrideBytes < sizeof(float) * 3u || triangleIndices->size() < 3u || (triangleIndices->size() % 3u) != 0u)
	{
		return;
	}
	const size_t triangleCount = triangleIndices->size() / 3u, vertexCount = vertices->size() / vertexStrideBytes;
	TracyPlot("CLOD.Voxel.BVH.Triangles", static_cast<int64_t>(triangleCount));
	RTCDevice device = GetVoxelCoverageEmbreeDevice();
	if (device == nullptr)
	{
		return;
	}

	auto embreeScene = std::make_unique<EmbreeScene>();
	const auto buildScene = [&]()
	{
		ZoneScopedN("VoxelSourceTriangleBVH::Build::EmbreeScene");
		(void)rtcGetDeviceError(device); // this thread's; cleared by reading it
		embreeScene->scene = rtcNewScene(device);
		RTCGeometry geometry = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
		// Read in place where it can be: Embree reads 16 bytes for each vertex.
		if (vertexStrideBytes >= 16u && vertexStrideBytes % 4u == 0u)
		{
			rtcSetSharedGeometryBuffer(geometry, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, vertices->data(), 0, vertexStrideBytes, vertexCount);
		}
		else
		{
			auto* const copied = static_cast<DirectX::XMFLOAT3*>(rtcSetNewGeometryBuffer(geometry, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, sizeof(DirectX::XMFLOAT3), vertexCount));
			for (size_t v = 0; copied != nullptr && v < vertexCount; ++v) copied[v] = ToXM(ReadPosition(*vertices, vertexStrideBytes, static_cast<uint32_t>(v)));
		}
		rtcSetSharedGeometryBuffer(geometry, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, triangleIndices->data(), 0, sizeof(uint32_t) * 3u, triangleCount);
		rtcCommitGeometry(geometry);
		rtcAttachGeometry(embreeScene->scene, geometry);
		rtcReleaseGeometry(geometry);
		CommitVoxelScene(device, embreeScene->scene, triangleCount, " triangles");
	};
	// The UV charts (a serial weld) and the Embree scene are independent: built side by side.
	oneapi::tbb::this_task_arena::isolate([&] {
		org::clod::ParallelFor("VoxelSourceTriangleBVH::Build", 2, [&](size_t i) {
			if (i == 0u) embreeScene->triangleUvChartIds = BuildTriangleUvChartIds(*vertices, vertexStrideBytes, *triangleIndices);
			else buildScene();
		});
	});
	m_embreeScene = std::move(embreeScene);
	ComputeUvDensity();
}

void VoxelSourceTriangleBVH::Build(std::vector<VoxelSourcePlacement> placements)
{
	ZoneScopedN("VoxelSourceTriangleBVH::BuildPlacements");
	m_vertices = m_skinningVertices = nullptr;
	m_triangleIndices = nullptr;
	m_triangleRefinedGroupIds = nullptr;
	m_uvDensity = { 0.0f, 0.0f };
	m_embreeScene.reset();
	m_placements = std::move(placements);
	std::erase_if(m_placements, [](const VoxelSourcePlacement& placement) { return placement.mesh == nullptr || !placement.mesh->IsValid(); });
	RTCDevice device = GetVoxelCoverageEmbreeDevice();
	if (m_placements.empty() || device == nullptr) return;
	auto embreeScene = std::make_unique<EmbreeScene>();
	(void)rtcGetDeviceError(device);
	embreeScene->scene = rtcNewScene(device);
	for (uint32_t i = 0; i < m_placements.size(); ++i)
	{
		RTCGeometry instance = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_INSTANCE);
		rtcSetGeometryInstancedScene(instance, m_placements[i].mesh->m_embreeScene->scene);
		const ClusterLODAssemblyTransform& t = m_placements[i].toSource;
		const float rows[12]{ t.row0.x, t.row0.y, t.row0.z, t.row0.w, t.row1.x, t.row1.y, t.row1.z, t.row1.w, t.row2.x, t.row2.y, t.row2.z, t.row2.w };
		rtcSetGeometryTransform(instance, 0u, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, rows);
		rtcCommitGeometry(instance);
		rtcAttachGeometryByID(embreeScene->scene, instance, i);
		rtcReleaseGeometry(instance);
	}
	CommitVoxelScene(device, embreeScene->scene, m_placements.size(), " placements");
	m_embreeScene = std::move(embreeScene);
	ComputeUvDensity();
}

bool VoxelSourceTriangleBVH::IsValid() const
{
	return m_embreeScene != nullptr;
}

void VoxelSourceTriangleBVH::SetRefinedGroupDomainMap(std::vector<std::vector<int32_t>> refinedGroupDomainMap)
{
	m_refinedGroupDomainMap = std::move(refinedGroupDomainMap);
}

std::vector<int32_t> VoxelSourceTriangleBVH::DomainOf(int32_t refinedGroup) const
{
	if (refinedGroup >= 0 && static_cast<size_t>(refinedGroup) < m_refinedGroupDomainMap.size() && !m_refinedGroupDomainMap[static_cast<size_t>(refinedGroup)].empty())
	{
		return m_refinedGroupDomainMap[static_cast<size_t>(refinedGroup)];
	}
	return { refinedGroup };
}

std::vector<int32_t> VoxelSourceTriangleBVH::Groups() const
{
	std::vector<int32_t> groups;
	for (const VoxelSourcePlacement& placement : m_placements) groups.push_back(placement.group);
	if (m_placements.empty() && m_triangleRefinedGroupIds != nullptr)
	{
		for (const int32_t group : *m_triangleRefinedGroupIds) if (groups.empty() || group != groups.back()) groups.push_back(group);
	}
	if (groups.empty()) groups.push_back(-1);
	std::ranges::sort(groups);
	groups.erase(std::ranges::unique(groups).begin(), groups.end());
	return groups;
}

void VoxelSourceTriangleBVH::AlongRay(const DirectX::XMFLOAT3& origin, const DirectX::XMFLOAT3& direction, float tMax, std::vector<VoxelRayHit>& hits) const
{
	if (m_embreeScene == nullptr) return;
	struct Context
	{
		RTCRayQueryContext query;
		std::vector<VoxelRayHit>* hits;
	} context;
	rtcInitRayQueryContext(&context.query);
	context.hits = &hits;
	RTCIntersectArguments args;
	rtcInitIntersectArguments(&args);
	args.context = &context.query;
	args.flags = static_cast<RTCRayQueryFlags>(RTC_RAY_QUERY_FLAG_COHERENT | RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER);
	// Takes each triangle down and lets the ray go on.
	args.filter = [](const RTCFilterFunctionNArguments* of) {
		const auto& ray = *reinterpret_cast<const RTCRay*>(of->ray);
		const auto& hit = *reinterpret_cast<const RTCHit*>(of->hit);
		const uint64_t placement = hit.instID[0] == RTC_INVALID_GEOMETRY_ID ? 0u : hit.instID[0];
		reinterpret_cast<Context*>(of->context)->hits->push_back({ ray.tfar, hit.u, hit.v, placement << 32u | hit.primID });
		of->valid[0] = 0;
	};
	RTCRayHit ray{};
	ray.ray.org_x = origin.x;
	ray.ray.org_y = origin.y;
	ray.ray.org_z = origin.z;
	ray.ray.dir_x = direction.x;
	ray.ray.dir_y = direction.y;
	ray.ray.dir_z = direction.z;
	ray.ray.tfar = tMax;
	ray.ray.mask = ~0u;
	ray.hit.geomID = ray.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
	rtcIntersect1(m_embreeScene->scene, &ray, &args);
}

void VoxelSourceTriangleBVH::Bounds(DirectX::XMFLOAT3& low, DirectX::XMFLOAT3& high) const
{
	RTCBounds bounds{};
	if (m_embreeScene != nullptr) rtcGetSceneBounds(m_embreeScene->scene, &bounds);
	low = { bounds.lower_x, bounds.lower_y, bounds.lower_z };
	high = { bounds.upper_x, bounds.upper_y, bounds.upper_z };
}

VoxelSourceTriangleSample VoxelSourceTriangleBVH::TriangleSample(uint64_t triangle) const
{
	if (!m_placements.empty())
	{
		const VoxelSourcePlacement& placement = m_placements[triangle >> 32u];
		VoxelSourceTriangleSample sample = placement.mesh->TriangleSample(triangle & 0xFFFFFFFFu);
		const ClusterLODAssemblyTransform& t = placement.toSource;
		const Float3 x{ t.row0.x, t.row0.y, t.row0.z }, y{ t.row1.x, t.row1.y, t.row1.z }, z{ t.row2.x, t.row2.y, t.row2.z };
		// A plane's normal goes with the cofactors, which turn with a mirroring.
		const Float3 ofX = y.cross(z), ofY = z.cross(x), ofZ = x.cross(y);
		const float turned = x.dot(ofX) < 0.0f ? -1.0f : 1.0f;
		for (uint32_t corner = 0; corner < 3u; ++corner)
		{
			const Float3 p = ToFloat3(sample.positions[corner]), n = ToFloat3(sample.normals[corner]) * turned;
			sample.positions[corner] = { x.dot(p) + t.row0.w, y.dot(p) + t.row1.w, z.dot(p) + t.row2.w };
			const Float3 normal{ ofX.dot(n), ofY.dot(n), ofZ.dot(n) };
			if (normal.lengthSq() > 0.0f) sample.normals[corner] = ToXM(normal.normalized());
		}
		return sample;
	}
	VoxelSourceTriangleSample sample;
	for (uint32_t corner = 0; corner < 3u; ++corner)
	{
		const uint32_t vertex = (*m_triangleIndices)[triangle * 3u + corner];
		sample.positions[corner] = ToXM(ReadPosition(*m_vertices, m_vertexStrideBytes, vertex));
		sample.normals[corner] = ToXM(ReadNormal(*m_vertices, m_vertexStrideBytes, vertex));
		sample.uvs[corner] = ReadTexcoord(*m_vertices, m_vertexStrideBytes, vertex);
		sample.vertices[corner] = m_vertices->data() + size_t{ vertex } * m_vertexStrideBytes;
	}
	return sample;
}

int32_t VoxelSourceTriangleBVH::GroupOf(uint64_t triangle) const
{
	if (!m_placements.empty()) return m_placements[triangle >> 32u].group;
	return m_triangleRefinedGroupIds != nullptr && triangle < m_triangleRefinedGroupIds->size() ? (*m_triangleRefinedGroupIds)[triangle] : -1;
}

uint64_t VoxelSourceTriangleBVH::UvChart(uint64_t triangle) const
{
	if (!m_placements.empty()) return (triangle & ~uint64_t{ 0xFFFFFFFFu }) | m_placements[triangle >> 32u].mesh->UvChart(triangle & 0xFFFFFFFFu);
	return m_embreeScene->triangleUvChartIds[triangle];
}

uint32_t VoxelSourceTriangleBVH::DominantBone(uint64_t triangle) const
{
	if (m_placements.empty()) return DominantBone(static_cast<uint32_t>(triangle), {});
	const VoxelSourcePlacement& placement = m_placements[triangle >> 32u];
	return placement.mesh->DominantBone(static_cast<uint32_t>(triangle), placement.boneOf);
}

uint32_t VoxelSourceTriangleBVH::DominantBone(uint32_t triangle, const std::function<uint32_t(uint32_t)>& boneOf) const
{
	if (m_skinningVertices == nullptr || m_skinningVertices->empty() || m_skinningVertexStrideBytes == 0u) return CLOD_VOXEL_STATIC_BONE_INDEX;
	std::unordered_map<uint32_t, float> boneWeights;
	for (uint32_t corner = 0; corner < 3u; ++corner)
	{
		PackedSkinningInfluences influences{};
		if (!ReadSkinningInfluences(*m_skinningVertices, m_skinningVertexStrideBytes, (*m_triangleIndices)[size_t{ triangle } * 3u + corner], influences)) continue;
		AccumulateInfluenceSet(influences.joints0, influences.weights0, boneWeights);
		AccumulateInfluenceSet(influences.joints1, influences.weights1, boneWeights);
	}
	const uint32_t bone = SelectDominantBoneIndex(boneWeights);
	return bone == CLOD_VOXEL_STATIC_BONE_INDEX || !boneOf ? bone : boneOf(bone);
}

void VoxelSourceTriangleBVH::ComputeUvDensity()
{
	ZoneScopedN("VoxelSourceTriangleBVH::ComputeUvDensity");
	struct WeightedValue
	{
		float value;
		float weight;
		uint64_t stableIndex;
	};

	m_area = 0.0f;
	std::vector<WeightedValue> uValues;
	std::vector<WeightedValue> vValues;
	auto appendDensity = [&](const DirectX::XMFLOAT2& density, float area, uint64_t stableIndex)
	{
		if (!std::isfinite(area) || area <= 1.0e-12f)
		{
			return;
		}
		m_area += area;
		if (std::isfinite(density.x) && density.x >= 0.0f)
		{
			uValues.push_back({ density.x, area, stableIndex });
		}
		if (std::isfinite(density.y) && density.y >= 0.0f)
		{
			vValues.push_back({ density.y, area, stableIndex });
		}
	};

	// The median of placements is that of their meshes' medians.
	for (size_t i = 0; i < m_placements.size(); ++i)
	{
		const VoxelSourcePlacement& placement = m_placements[i];
		const ClusterLODAssemblyTransform& t = placement.toSource;
		const float scale = LinearMapMaxScale({ t.row0.x, t.row1.x, t.row2.x }, { t.row0.y, t.row1.y, t.row2.y }, { t.row0.z, t.row1.z, t.row2.z });
		const DirectX::XMFLOAT2 own = placement.mesh->UvDensity();
		if (scale > 0.0f) appendDensity({ own.x / scale, own.y / scale }, placement.mesh->m_area * scale * scale, i);
	}
	if (m_vertices != nullptr && m_triangleIndices != nullptr)
	{
		const uint32_t triangleCount = static_cast<uint32_t>(std::min<size_t>(
			m_triangleIndices->size() / 3u,
			std::numeric_limits<uint32_t>::max()));
		uValues.reserve(triangleCount);
		vValues.reserve(triangleCount);
		for (uint32_t triangleIndex = 0u; triangleIndex < triangleCount; ++triangleIndex)
		{
			const size_t triangleBase = static_cast<size_t>(triangleIndex) * 3u;
			const Float3 p0 = ReadPosition(*m_vertices, m_vertexStrideBytes, (*m_triangleIndices)[triangleBase + 0u]);
			const Float3 p1 = ReadPosition(*m_vertices, m_vertexStrideBytes, (*m_triangleIndices)[triangleBase + 1u]);
			const Float3 p2 = ReadPosition(*m_vertices, m_vertexStrideBytes, (*m_triangleIndices)[triangleBase + 2u]);
			const float area = 0.5f * std::sqrt(std::max(0.0f, (p1 - p0).cross(p2 - p0).lengthSq()));
			appendDensity(
				ComputeTriangleUvDensity(
					p0, p1, p2,
					ReadTexcoord(*m_vertices, m_vertexStrideBytes, (*m_triangleIndices)[triangleBase + 0u]),
					ReadTexcoord(*m_vertices, m_vertexStrideBytes, (*m_triangleIndices)[triangleBase + 1u]),
					ReadTexcoord(*m_vertices, m_vertexStrideBytes, (*m_triangleIndices)[triangleBase + 2u])),
				area,
				triangleIndex);
		}
	}

	auto weightedMedian = [](std::vector<WeightedValue>& values) -> float
	{
		if (values.empty())
		{
			return 0.0f;
		}
		std::sort(values.begin(), values.end(), [](const WeightedValue& lhs, const WeightedValue& rhs) {
			return lhs.value == rhs.value ? lhs.stableIndex < rhs.stableIndex : lhs.value < rhs.value;
		});
		float totalWeight = 0.0f;
		for (const WeightedValue& value : values)
		{
			totalWeight += value.weight;
		}
		const float targetWeight = totalWeight * 0.5f;
		float accumulatedWeight = 0.0f;
		for (const WeightedValue& value : values)
		{
			accumulatedWeight += value.weight;
			if (accumulatedWeight >= targetWeight)
			{
				return value.value;
			}
		}
		return values.back().value;
	};

	m_uvDensity = { weightedMedian(uValues), weightedMedian(vValues) };
}

VoxelizeTrianglesResult VoxelizeTrianglesDetailed(const VoxelizeTrianglesInput& input)
{
	ZoneScopedN("VoxelGroupBuilder::VoxelizeTrianglesDetailed");
	VoxelizeTrianglesResult detailedResult{};
	TracyPlot("CLOD.Voxelize.Resolution", static_cast<int64_t>(input.resolution));
	TracyPlot("CLOD.Voxelize.RaysPerCell", static_cast<int64_t>(input.raysPerCell));
	if (input.source == nullptr || !input.source->IsValid() || input.resolution < 2u || !(input.voxelWidth > 0.0f) || !std::isfinite(input.voxelWidth)) return detailedResult;
	const VoxelSourceTriangleBVH& source = *input.source;
	const double width = input.voxelWidth;
	const std::array<double, 3> gridMin{ input.aabbMin.x, input.aabbMin.y, input.aabbMin.z };

	VoxelGroupPayload result{};
	result.resolution = input.resolution;
	result.aabbMin = input.aabbMin;
	const float extent = input.voxelWidth * static_cast<float>(input.resolution);
	result.aabbMax = { input.aabbMin.x + extent, input.aabbMin.y + extent, input.aabbMin.z + extent };
	result.voxelWidth = input.voxelWidth;
	result.uvDensity = source.UvDensity();

	// By a triangle's group, one up since there is a -1: the refined groups it counts for.
	std::vector<VoxelRefinedGroup> groups = input.groups;
	if (groups.empty()) for (const int32_t group : source.Groups()) groups.push_back({ group, group });
	std::ranges::sort(groups, {}, &VoxelRefinedGroup::refinedGroup);
	std::vector<std::vector<uint32_t>> countsFor;
	for (uint32_t g = 0; g < groups.size(); ++g)
	{
		for (const int32_t of : source.DomainOf(groups[g].domain))
		{
			const auto at = static_cast<size_t>(of + 1);
			if (at >= countsFor.size()) countsFor.resize(at + 1u);
			countsFor[at].push_back(g);
		}
	}
	const auto groupsOf = [&](uint64_t triangle) -> std::span<const uint32_t> {
		const auto at = static_cast<size_t>(source.GroupOf(triangle) + 1);
		return at < countsFor.size() ? std::span<const uint32_t>(countsFor[at]) : std::span<const uint32_t>{};
	};

	// Rows that pass the triangles by are left out.
	std::array<uint32_t, 3> firstCell{}, endCell{};
	double farthest = 0.0;
	{
		DirectX::XMFLOAT3 low, high;
		source.Bounds(low, high);
		const std::array<double, 3> lows{ low.x, low.y, low.z }, highs{ high.x, high.y, high.z };
		for (uint32_t axis = 0; axis < 3u; ++axis)
		{
			farthest = std::max({ farthest, std::abs(gridMin[axis]), std::abs(gridMin[axis] + extent) });
			const auto cellAt = [&](double p) { return std::clamp((p - gridMin[axis]) / width, 0.0, static_cast<double>(input.resolution)); };
			firstCell[axis] = static_cast<uint32_t>(std::max(0.0, std::floor(cellAt(lows[axis])) - 1.0));
			endCell[axis] = static_cast<uint32_t>(std::min<double>(input.resolution, std::ceil(cellAt(highs[axis])) + 1.0));
		}
	}
	// A surface between two cells is the upper one's for every ray that meets it, though rounding puts each hit on either side.
	const double rounding = 16.0 * std::numeric_limits<float>::epsilon() * (farthest + extent) / width;

	const uint32_t raysAcross = VoxelRaysAcross(input.raysPerCell), raysAlong = raysAcross * raysAcross;
	constexpr uint32_t kBrick = 16u;
	const uint32_t bricks = (input.resolution + kBrick - 1u) / kBrick;
	// The rows through a brick's face, and what their rays meet, in the order of the bricks along them.
	struct Rows
	{
		std::vector<RowHit> hits;
		std::vector<uint32_t> firstOfBrick;
	};
	std::array<std::vector<Rows>, 3> rowsOf;
	for (std::vector<Rows>& rows : rowsOf) rows.resize(size_t{ bricks } * bricks);
	{
		ZoneScopedN("VoxelGroupBuilder::VoxelizeTrianglesDetailed::TraceRows");
		org::clod::ParallelFor("VoxelGroupBuilder::TraceRows", size_t{ 3u } * bricks * bricks, [&](size_t task) {
			const auto axis = static_cast<uint32_t>(task / (size_t{ bricks } * bricks));
			const uint32_t axisU = (axis + 1u) % 3u, axisV = (axis + 2u) % 3u;
			const auto face = static_cast<uint32_t>(task % (size_t{ bricks } * bricks));
			const uint32_t brickU = face % bricks, brickV = face / bricks;
			Rows& rows = rowsOf[axis][face];
			std::vector<std::pair<uint32_t, RowHit>> found; // with the brick
			std::vector<VoxelRayHit> met;
			std::vector<uint32_t> open; // the groups that the ray has met nothing of in the cell
			const auto placed = [&](double x, double y, double z) {
				return DirectX::XMFLOAT3(static_cast<float>(gridMin[0] + x * width), static_cast<float>(gridMin[1] + y * width), static_cast<float>(gridMin[2] + z * width));
			};
			for (uint32_t v = std::max(firstCell[axisV], brickV * kBrick); v < std::min(endCell[axisV], (brickV + 1u) * kBrick); ++v)
			for (uint32_t u = std::max(firstCell[axisU], brickU * kBrick); u < std::min(endCell[axisU], (brickU + 1u) * kBrick); ++u)
			for (uint32_t ray = 0; ray < raysAlong; ++ray)
			{
				const VoxelRowRay at = RowRay(axis, u, v, ray, raysAcross);
				const double begins = at.backwards ? endCell[axis] + 1.0 : firstCell[axis] - 1.0;
				std::array<double, 3> from{};
				from[axis] = begins;
				from[axisU] = at.u;
				from[axisV] = at.v;
				std::array<float, 3> along{};
				along[axis] = at.backwards ? -1.0f : 1.0f;
				met.clear();
				source.AlongRay(placed(from[0], from[1], from[2]), { along[0], along[1], along[2] }, static_cast<float>((endCell[axis] - firstCell[axis] + 2.0) * width), met);
				std::erase_if(met, [&](const VoxelRayHit& hit) { return groupsOf(hit.triangle).empty(); });
				std::ranges::sort(met, {}, [](const VoxelRayHit& hit) { return std::pair(hit.t, hit.triangle); });
				uint32_t last = std::numeric_limits<uint32_t>::max();
				for (const VoxelRayHit& hit : met)
				{
					double p = begins + (at.backwards ? -1.0 : 1.0) * (hit.t / width);
					if (const double border = std::round(p); std::abs(p - border) <= rounding) p = border;
					if (p < 0.0 || p > input.resolution) continue;
					const uint32_t depth = std::min(static_cast<uint32_t>(p), input.resolution - 1u);
					if (depth != last)
					{
						last = depth;
						open.resize(groups.size());
						std::iota(open.begin(), open.end(), 0u);
					}
					const std::span<const uint32_t> of = groupsOf(hit.triangle);
					if (std::ranges::none_of(of, [&](uint32_t g) { return std::ranges::binary_search(open, g); })) continue;

					const VoxelSourceTriangleSample triangle = source.TriangleSample(hit.triangle);
					const float w = 1.0f - hit.u - hit.v;
					Float3 normal = ToFloat3(triangle.normals[0]) * w + ToFloat3(triangle.normals[1]) * hit.u + ToFloat3(triangle.normals[2]) * hit.v;
					normal = normal.lengthSq() > 1.0e-20f ? normal.normalized()
						: TriangleNormal(ToFloat3(triangle.positions[0]), ToFloat3(triangle.positions[1]), ToFloat3(triangle.positions[2]));
					from[axis] = p;
					VoxelCoverageHit asked{
						.triangleIndex = static_cast<uint32_t>(hit.triangle),
						.position = placed(from[0], from[1], from[2]),
						.normal = ToXM(normal),
						.uv = InterpolateUv(triangle.uvs[0], triangle.uvs[1], triangle.uvs[2], w, hit.u, hit.v),
						.trianglePositions = { triangle.positions[0], triangle.positions[1], triangle.positions[2] },
						.triangleUvs = { triangle.uvs[0], triangle.uvs[1], triangle.uvs[2] },
						.barycentrics = { w, hit.u, hit.v },
						.vertices = { triangle.vertices[0], triangle.vertices[1], triangle.vertices[2] },
					};
					float weight = 1.0f;
					if (!ApplyCoverageMaterialSample(input.coverageMaterialSampler, asked, normal, weight)) continue;
					std::array<uint32_t, 3> cell{};
					cell[axis] = depth % kBrick;
					cell[axisU] = u % kBrick;
					cell[axisV] = v % kBrick;
					for (const uint32_t g : of)
					{
						const auto still = std::ranges::lower_bound(open, g);
						if (still == open.end() || *still != g) continue;
						open.erase(still);
						found.push_back({ depth / kBrick, { .cell = (cell[2] * kBrick + cell[1]) * kBrick + cell[0], .group = g, .axis = axis, .ray = ray, .weight = weight, .normal = normal,
							.uv = asked.uv, .triangle = hit.triangle } });
					}
				}
			}
			if (found.empty()) return;
			rows.firstOfBrick.assign(bricks + 1u, 0u);
			for (const auto& [brick, hit] : found) ++rows.firstOfBrick[brick + 1u];
			for (uint32_t brick = 0; brick < bricks; ++brick) rows.firstOfBrick[brick + 1u] += rows.firstOfBrick[brick];
			rows.hits.resize(found.size());
			std::vector<uint32_t> next = rows.firstOfBrick;
			for (const auto& [brick, hit] : found) rows.hits[next[brick]++] = hit;
		});
	}

	{
		ZoneScopedN("VoxelGroupBuilder::VoxelizeTrianglesDetailed::CellsOfRows");
		std::vector<std::vector<VoxelCell>> cellsOf(size_t{ bricks } * bricks);
		org::clod::ParallelFor("VoxelGroupBuilder::CellsOfRows", cellsOf.size(), [&](size_t task) {
			std::array<uint32_t, 3> brick{ 0u, static_cast<uint32_t>(task % bricks), static_cast<uint32_t>(task / bricks) };
			std::vector<const RowHit*> hits;
			std::vector<Float3> normals;
			std::vector<float> weights;
			for (brick[0] = 0u; brick[0] < bricks; ++brick[0])
			{
				hits.clear();
				for (uint32_t axis = 0; axis < 3u; ++axis)
				{
					const Rows& rows = rowsOf[axis][size_t{ brick[(axis + 2u) % 3u] } * bricks + brick[(axis + 1u) % 3u]];
					if (rows.hits.empty()) continue;
					for (uint32_t i = rows.firstOfBrick[brick[axis]]; i < rows.firstOfBrick[brick[axis] + 1u]; ++i) hits.push_back(&rows.hits[i]);
				}
				std::ranges::sort(hits, {}, [](const RowHit* hit) { return hit->Order(); });
				for (size_t first = 0, end = 0; first < hits.size(); first = end)
				{
					const RowHit& any = *hits[first];
					while (end < hits.size() && hits[end]->cell == any.cell && hits[end]->group == any.group) ++end;
					VoxelCell cell{};
					normals.clear();
					weights.clear();
					float covered = 0.0f;
					for (size_t i = first; i < end; ++i)
					{
						const RowHit& hit = *hits[i];
						cell.met[hit.axis] |= uint64_t{ 1 } << hit.ray;
						covered += hit.weight;
						normals.push_back(hit.normal);
						weights.push_back(hit.weight);
					}
					cell.x = brick[0] * kBrick + any.cell % kBrick;
					cell.y = brick[1] * kBrick + any.cell / kBrick % kBrick;
					cell.z = brick[2] * kBrick + any.cell / (kBrick * kBrick);
					cell.opacity = covered / static_cast<float>(3u * raysAlong);
					cell.sggxAxisAndSigmas = EncodeAxialSGGX(CompressSGGXToAxial(BuildSGGXFromWeightedNormals(normals, weights)));
					cell.dominantBoneIndex = CLOD_VOXEL_STATIC_BONE_INDEX;
					if (const RowHit* const shown = RepresentativeOf(std::span(hits).subspan(first, end - first), source); shown != nullptr)
					{
						cell.uv = shown->uv;
						cell.dominantBoneIndex = source.DominantBone(shown->triangle);
					}
					cell.refinedGroup = groups[any.group].refinedGroup;
					cellsOf[task].push_back(cell);
				}
			}
		});
		size_t count = 0;
		for (const std::vector<VoxelCell>& cells : cellsOf) count += cells.size();
		result.activeCells.reserve(count);
		for (const std::vector<VoxelCell>& cells : cellsOf) result.activeCells.insert(result.activeCells.end(), cells.begin(), cells.end());
		for (const VoxelCell& cell : result.activeCells) detailedResult.totalCoverage += cell.opacity;
	}
	TracyPlot("CLOD.Voxelize.EmittedCells", static_cast<int64_t>(result.activeCells.size()));

	if (input.emitSourcePayload) detailedResult.sourcePayload = input.emitRenderPayload ? result : std::move(result);
	if (input.emitRenderPayload)
	{
		ZoneScopedN("VoxelGroupBuilder::VoxelizeTrianglesDetailed::Thin");
		detailedResult.renderPayload = std::move(result);
		if (input.thin)
		{
			detailedResult.due = CountVoxelsDue(detailedResult.renderPayload.activeCells);
			detailedResult.prunedCellCount = ThinByCubes(detailedResult.renderPayload.activeCells, raysAcross, false);
		}
	}
	TracyPlot("CLOD.Voxelize.RenderCells", static_cast<int64_t>(detailedResult.renderPayload.activeCells.size()));
	TracyPlot("CLOD.Voxelize.PrunedCells", static_cast<int64_t>(detailedResult.prunedCellCount));
	return detailedResult;
}

VoxelGroupPayload VoxelizeTriangles(const VoxelizeTrianglesInput& input)
{
	VoxelizeTrianglesInput renderOnlyInput = input;
	renderOnlyInput.emitRenderPayload = true;
	renderOnlyInput.emitSourcePayload = false;
	return VoxelizeTrianglesDetailed(renderOnlyInput).renderPayload;
}

PackedVoxelGroupBuildResult PackVoxelGroupToCubes(const PackVoxelGroupInput& input)
{
	ZoneScopedN("VoxelGroupBuilder::PackVoxelGroupToCubes");
	PackedVoxelGroupBuildResult result{};

	if (input.payload == nullptr || input.payload->resolution == 0u)
	{
		return result;
	}

	const VoxelGroupPayload& payload = *input.payload;
	const float voxelWidth = payload.voxelWidth;

	result.metadata.aabbMinAndVoxelWidth = DirectX::XMFLOAT4(
		payload.aabbMin.x,
		payload.aabbMin.y,
		payload.aabbMin.z,
		voxelWidth);
	result.metadata.aabbMaxAndError = DirectX::XMFLOAT4(
		payload.aabbMax.x,
		payload.aabbMax.y,
		payload.aabbMax.z,
		input.voxelError);
	result.metadata.firstCube = input.firstCube;
	if (payload.resolution > 0xFFFFu) throw std::length_error("a voxel grid is too fine for the page format");
	result.metadata.resolution = payload.resolution;
	result.metadata.uvDensity = payload.uvDensity;

	struct CubeAccum
	{
		uint32_t cubeCoord = 0;
		int32_t refinedGroup = -1;
		uint64_t mask = 0;
		uint32_t minLocalX = 3;
		uint32_t minLocalY = 3;
		uint32_t minLocalZ = 3;
		uint32_t maxLocalX = 0;
		uint32_t maxLocalY = 0;
		uint32_t maxLocalZ = 0;
		float opacitySum = 0.0f;
		std::array<CLodVoxelAttributeSample, 64> attributes{};
		std::unordered_map<uint32_t, float> boneWeights;
	};

	std::map<std::tuple<int32_t, uint32_t, uint32_t>, CubeAccum> cubeMap; // by refined group, place and bone (cubePerBone), as the cubes are ordered
	const auto placeInOrder = [&](uint32_t x, uint32_t y, uint32_t z) { return input.cubesAlongCurve ? Morton3D(x, y, z) : PackCubeCoord(x, y, z); };

	for (const VoxelCell& cell : payload.activeCells)
	{
		if (cell.opacity < input.opacityThreshold)
		{
			continue;
		}

		const uint32_t cubeX = cell.x / 4u;
		const uint32_t cubeY = cell.y / 4u;
		const uint32_t cubeZ = cell.z / 4u;
		const uint32_t localX = cell.x & 3u;
		const uint32_t localY = cell.y & 3u;
		const uint32_t localZ = cell.z & 3u;
		const uint32_t localBit = localX | (localY << 2u) | (localZ << 4u);
		const uint32_t cubeCoord = PackCubeCoord(cubeX, cubeY, cubeZ);
		CubeAccum& accum = cubeMap[{ cell.refinedGroup, placeInOrder(cubeX, cubeY, cubeZ), input.cubePerBone ? cell.dominantBoneIndex : 0u }];
		accum.cubeCoord = cubeCoord;
		accum.refinedGroup = cell.refinedGroup;
		accum.mask |= (uint64_t{ 1 } << localBit);
		accum.minLocalX = std::min(accum.minLocalX, localX);
		accum.minLocalY = std::min(accum.minLocalY, localY);
		accum.minLocalZ = std::min(accum.minLocalZ, localZ);
		accum.maxLocalX = std::max(accum.maxLocalX, localX);
		accum.maxLocalY = std::max(accum.maxLocalY, localY);
		accum.maxLocalZ = std::max(accum.maxLocalZ, localZ);
		accum.opacitySum += cell.opacity;
		accum.attributes[localBit].sggxAxisAndSigmas = cell.sggxAxisAndSigmas;
		accum.attributes[localBit].opacity = cell.opacity;
		accum.attributes[localBit].uv = cell.uv;
		if (cell.dominantBoneIndex != CLOD_VOXEL_STATIC_BONE_INDEX)
		{
			accum.boneWeights[cell.dominantBoneIndex] += std::max(cell.opacity, 1.0e-6f);
		}
	}

	result.cubeRecords.reserve(cubeMap.size());
	for (const auto& [cubeKey, accum] : cubeMap)
	{
		if (accum.mask == 0)
		{
			continue;
		}

		CLodVoxelCubeRecord record{};
		record.cubeCoord = accum.cubeCoord;
		record.dominantBoneIndex = accum.boneWeights.empty()
			? input.dominantBoneIndex
			: SelectDominantBoneIndex(accum.boneWeights);
		record.refinedGroup = accum.refinedGroup;
		record.occupancyMask = accum.mask;
		record.opacitySum = accum.opacitySum;
		record.firstAttribute = input.firstAttribute + static_cast<uint32_t>(result.attributeSamples.size());
		record.activeBounds = PackVoxelCubeActiveBounds(
			accum.minLocalX,
			accum.minLocalY,
			accum.minLocalZ,
			accum.maxLocalX,
			accum.maxLocalY,
			accum.maxLocalZ);
		for (uint32_t localBit = 0; localBit < 64u; ++localBit)
		{
			if ((accum.mask & (uint64_t{ 1 } << localBit)) != 0u)
			{
				result.attributeSamples.push_back(accum.attributes[localBit]);
			}
		}
		result.cubeRecords.push_back(record);
	}

	result.metadata.cubeCount = static_cast<uint32_t>(result.cubeRecords.size());
	TracyPlot("CLOD.Voxel.Pack.ActiveCells", static_cast<int64_t>(payload.activeCells.size()));
	TracyPlot("CLOD.Voxel.Pack.Cubes", static_cast<int64_t>(result.cubeRecords.size()));
	TracyPlot("CLOD.Voxel.Pack.AttributeSamples", static_cast<int64_t>(result.attributeSamples.size()));
	return result;
}

void BuildVoxelClustersFromCubes(PackedVoxelGroupBuildResult& packed, uint32_t maxCubesPerCluster, uint32_t maxBonesPerCluster)
{
	ZoneScopedN("VoxelGroupBuilder::BuildVoxelClustersFromCubes");
	packed.clusterRecords.clear();
	packed.metadata.clusterCount = 0u;

	if (packed.cubeRecords.empty())
	{
		return;
	}

	const uint32_t clusterLimit = std::clamp(maxCubesPerCluster, 1u, CLOD_VOXEL_MAX_CUBES_PER_CLUSTER);
	const DirectX::XMFLOAT3 aabbMin{
		packed.metadata.aabbMinAndVoxelWidth.x,
		packed.metadata.aabbMinAndVoxelWidth.y,
		packed.metadata.aabbMinAndVoxelWidth.z
	};
	const float voxelWidth = packed.metadata.aabbMinAndVoxelWidth.w;
	const float cubeWidth = voxelWidth * 4.0f;

	uint32_t runBegin = 0u;
	while (runBegin < static_cast<uint32_t>(packed.cubeRecords.size()))
	{
		const int32_t refinedGroup = packed.cubeRecords[runBegin].refinedGroup;
		uint32_t runEnd = runBegin + 1u;
		while (runEnd < static_cast<uint32_t>(packed.cubeRecords.size()) &&
			packed.cubeRecords[runEnd].refinedGroup == refinedGroup)
		{
			runEnd++;
		}

		for (uint32_t clusterBegin = runBegin, clusterEnd = runBegin; clusterBegin < runEnd; clusterBegin = clusterEnd)
		{
			clusterEnd = std::min(runEnd, clusterBegin + clusterLimit);
			if (maxBonesPerCluster < clusterEnd - clusterBegin)
			{
				std::set<uint32_t> bones;
				for (uint32_t cubeIndex = clusterBegin; cubeIndex < clusterEnd; ++cubeIndex)
				{
					const uint32_t bone = packed.cubeRecords[cubeIndex].dominantBoneIndex;
					if (bone == CLOD_VOXEL_STATIC_BONE_INDEX || !bones.insert(bone).second || bones.size() <= maxBonesPerCluster) continue;
					clusterEnd = cubeIndex;
				}
			}
			DirectX::XMFLOAT3 clusterMin{
				std::numeric_limits<float>::max(),
				std::numeric_limits<float>::max(),
				std::numeric_limits<float>::max()
			};
			DirectX::XMFLOAT3 clusterMax{
				-std::numeric_limits<float>::max(),
				-std::numeric_limits<float>::max(),
				-std::numeric_limits<float>::max()
			};

			for (uint32_t cubeIndex = clusterBegin; cubeIndex < clusterEnd; ++cubeIndex)
			{
				const uint32_t packedCoord = packed.cubeRecords[cubeIndex].cubeCoord;
				const uint32_t cubeX = packedCoord & 0x3FFu;
				const uint32_t cubeY = (packedCoord >> 10u) & 0x3FFu;
				const uint32_t cubeZ = (packedCoord >> 20u) & 0x3FFu;
				const DirectX::XMFLOAT3 cubeMin{
					aabbMin.x + static_cast<float>(cubeX) * cubeWidth,
					aabbMin.y + static_cast<float>(cubeY) * cubeWidth,
					aabbMin.z + static_cast<float>(cubeZ) * cubeWidth
				};
				const DirectX::XMFLOAT3 cubeMax{
					cubeMin.x + cubeWidth,
					cubeMin.y + cubeWidth,
					cubeMin.z + cubeWidth
				};
				clusterMin.x = std::min(clusterMin.x, cubeMin.x);
				clusterMin.y = std::min(clusterMin.y, cubeMin.y);
				clusterMin.z = std::min(clusterMin.z, cubeMin.z);
				clusterMax.x = std::max(clusterMax.x, cubeMax.x);
				clusterMax.y = std::max(clusterMax.y, cubeMax.y);
				clusterMax.z = std::max(clusterMax.z, cubeMax.z);
			}

			const DirectX::XMFLOAT3 center{
				(clusterMin.x + clusterMax.x) * 0.5f,
				(clusterMin.y + clusterMax.y) * 0.5f,
				(clusterMin.z + clusterMax.z) * 0.5f
			};
			const float dx = clusterMax.x - center.x;
			const float dy = clusterMax.y - center.y;
			const float dz = clusterMax.z - center.z;
			const float radius = std::sqrt(dx * dx + dy * dy + dz * dz);

			CLodVoxelClusterRecord cluster{};
			cluster.firstCube = clusterBegin;
			cluster.cubeCount = clusterEnd - clusterBegin;
			cluster.refinedGroup = refinedGroup;
			cluster.kindFlagsAndBoneCount = ComputeVoxelClusterCullMetadata(packed.cubeRecords, cluster.firstCube, cluster.cubeCount);
			cluster.bounds = DirectX::XMFLOAT4(center.x, center.y, center.z, radius);
			cluster.aabbMinAndVoxelWidth = packed.metadata.aabbMinAndVoxelWidth;
			cluster.resolution = static_cast<uint16_t>(packed.metadata.resolution);
			cluster.uvDensity = packed.metadata.uvDensity;
			packed.clusterRecords.push_back(cluster);
		}

		runBegin = runEnd;
	}

	packed.metadata.clusterCount = static_cast<uint32_t>(packed.clusterRecords.size());
	TracyPlot("CLOD.Voxel.Clusters", static_cast<int64_t>(packed.clusterRecords.size()));
}

// Public API: MortonSort
std::vector<uint32_t> MortonSort(
	const DirectX::XMFLOAT3* positions,
	uint32_t count,
	const DirectX::XMFLOAT3& aabbMin,
	const DirectX::XMFLOAT3& aabbMax)
{
	std::vector<uint32_t> permutation(count);
	std::iota(permutation.begin(), permutation.end(), 0u);

	if (count <= 1)
		return permutation;

	const float extX = aabbMax.x - aabbMin.x;
	const float extY = aabbMax.y - aabbMin.y;
	const float extZ = aabbMax.z - aabbMin.z;

	const float invExtX = extX > 1e-12f ? 1.0f / extX : 0.0f;
	const float invExtY = extY > 1e-12f ? 1.0f / extY : 0.0f;
	const float invExtZ = extZ > 1e-12f ? 1.0f / extZ : 0.0f;

	// Compute 30-bit Morton codes
	std::vector<uint32_t> mortonCodes(count);
	for (uint32_t i = 0; i < count; ++i)
	{
		float nx = (positions[i].x - aabbMin.x) * invExtX;
		float ny = (positions[i].y - aabbMin.y) * invExtY;
		float nz = (positions[i].z - aabbMin.z) * invExtZ;

		nx = std::max(0.0f, std::min(nx, 1.0f));
		ny = std::max(0.0f, std::min(ny, 1.0f));
		nz = std::max(0.0f, std::min(nz, 1.0f));

		const uint32_t ix = std::min(static_cast<uint32_t>(nx * 1023.0f), 1023u);
		const uint32_t iy = std::min(static_cast<uint32_t>(ny * 1023.0f), 1023u);
		const uint32_t iz = std::min(static_cast<uint32_t>(nz * 1023.0f), 1023u);

		mortonCodes[i] = Morton3D(ix, iy, iz);
	}

	// Sort permutation by Morton code
	std::sort(permutation.begin(), permutation.end(),
		[&mortonCodes](uint32_t a, uint32_t b)
		{
			return mortonCodes[a] < mortonCodes[b];
		});

	return permutation;
}

// Public API: MergeGroupsSpatial
std::vector<std::vector<uint32_t>> MergeGroupsSpatial(
	const std::vector<uint32_t>& sortedGroupIndices,
	uint32_t maxFanout)
{
	std::vector<std::vector<uint32_t>> batches;

	if (sortedGroupIndices.empty() || maxFanout == 0)
		return batches;

	maxFanout = std::max(1u, maxFanout);

	std::vector<uint32_t> currentBatch;
	currentBatch.reserve(maxFanout);

	for (uint32_t idx : sortedGroupIndices)
	{
		currentBatch.push_back(idx);
		if (static_cast<uint32_t>(currentBatch.size()) >= maxFanout)
		{
			batches.push_back(std::move(currentBatch));
			currentBatch = {};
			currentBatch.reserve(maxFanout);
		}
	}

	if (!currentBatch.empty())
	{
		batches.push_back(std::move(currentBatch));
	}

	return batches;
}

} // namespace org::clod
