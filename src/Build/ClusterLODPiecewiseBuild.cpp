// See include/ORGClusterLOD/ClusterLODPiecewiseBuild.h.
//
// Both stages run the same level: the clusters are partitioned by neighbourhood, vertices that more than one group has are kept, each group
// is simplified and cut into new clusters, and the group is written with the clusters it was made from. A group's bounds hold those of the
// groups its clusters refine into and its error is above theirs, so a cut never draws a cluster and what replaces it, nor neither.

#include <ORGClusterLOD/ClusterLODPiecewiseBuild.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include <meshoptimizer.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/CLodBuildHost.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include "Build/ClusterLODBuildState.h"
#include "Build/ClusterLODHierarchy.h"
#include "Build/ClusterLODSkinningSidecar.h"

namespace org::clod {

namespace
{
	using DirectX::XMFLOAT3;
	using DirectX::XMFLOAT4;

	constexpr uint32_t kSerialVersion = 1u;
	constexpr uint32_t kSerialMagic = 0x43504C43u; // CLPC
	constexpr uint32_t kMaxLevels = 32u;

	struct Cluster
	{
		std::vector<uint32_t> indices;
		int32_t refinedGroup = -1;
		uint32_t vertexCount = 0;
		XMFLOAT4 sphere{};
		float error = 0.0f;
	};

	// The surface as it stands between two levels.
	struct Surface
	{
		uint32_t stride = 0;
		uint32_t flags = 0;
		std::vector<std::byte> vertices;
		std::vector<uint32_t> positionOf; // the first vertex at the same position
		std::vector<Cluster> clusters;

		XMFLOAT3 Position(uint32_t vertex) const
		{
			XMFLOAT3 p;
			std::memcpy(&p, vertices.data() + size_t{ vertex } * stride + VertexLayout::PositionOffset, sizeof(p));
			return p;
		}
		size_t VertexCount() const { return vertices.size() / stride; }
		void FindPositions()
		{
			positionOf.resize(VertexCount());
			meshopt_generatePositionRemap(positionOf.data(), reinterpret_cast<const float*>(vertices.data()), VertexCount(), stride);
		}
	};

	// What a level made of one group.
	struct GroupResult
	{
		clodBounds bounds{};
		clod_detail::MergeGroupOutput output;
		std::vector<Cluster> clusters;
		std::vector<std::pair<uint32_t, std::vector<std::byte>>> refit; // vertices with new attributes
		bool kept = false;
	};

	float Length(const XMFLOAT3& a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
	XMFLOAT3 Minus(const XMFLOAT3& a, const XMFLOAT3& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }

	void Enclose(XMFLOAT4& a, const XMFLOAT4& b)
	{
		const XMFLOAT3 to{ b.x - a.x, b.y - a.y, b.z - a.z };
		const float d = Length(to);
		if (d + b.w <= a.w) return;
		if (d + a.w <= b.w) {
			a = b;
			return;
		}
		const float r = 0.5f * (d + a.w + b.w), t = (r - a.w) / d;
		a = XMFLOAT4(a.x + to.x * t, a.y + to.y * t, a.z + to.z * t, r * (1.0f + 1e-6f));
	}

	std::vector<Cluster> CutIntoClusters(const std::vector<uint32_t>& indices, const std::vector<float>& positions)
	{
		std::vector<Cluster> clusters;
		if (indices.empty()) return clusters;
		const size_t bound = meshopt_buildMeshletsBound(indices.size(), MS_MESHLET_SIZE, MS_MESHLET_SIZE);
		std::vector<meshopt_Meshlet> meshlets(bound);
		std::vector<unsigned int> meshletVertices(bound * MS_MESHLET_SIZE);
		std::vector<unsigned char> meshletTriangles(bound * MS_MESHLET_SIZE * 3u);
		const size_t vertexCount = positions.size() / 3u;
		meshlets.resize(meshopt_buildMeshlets(meshlets.data(), meshletVertices.data(), meshletTriangles.data(), indices.data(), indices.size(),
			positions.data(), vertexCount, sizeof(float) * 3u, MS_MESHLET_SIZE, MS_MESHLET_SIZE, 0.0f));
		clusters.reserve(meshlets.size());
		for (const meshopt_Meshlet& meshlet : meshlets) {
			const meshopt_Bounds bounds = meshopt_computeMeshletBounds(&meshletVertices[meshlet.vertex_offset], &meshletTriangles[meshlet.triangle_offset],
				meshlet.triangle_count, positions.data(), vertexCount, sizeof(float) * 3u);
			Cluster& cluster = clusters.emplace_back();
			cluster.vertexCount = meshlet.vertex_count;
			cluster.sphere = XMFLOAT4(bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius);
			cluster.indices.reserve(meshlet.triangle_count * 3u);
			for (uint32_t i = 0; i < meshlet.triangle_count * 3u; ++i) {
				cluster.indices.push_back(meshletVertices[meshlet.vertex_offset + meshletTriangles[meshlet.triangle_offset + i]]);
			}
		}
		return clusters;
	}

	// The clusters by group: neighbours together, about groupTriangles each.
	std::vector<std::vector<uint32_t>> Partition(const Surface& surface, uint32_t groupTriangles)
	{
		ZoneScopedN("PiecewiseBuild::Partition");
		const size_t count = surface.clusters.size();
		std::vector<unsigned int> clusterIndices, clusterIndexCounts(count);
		std::vector<unsigned int> compact(surface.VertexCount(), ~0u), corners;
		std::vector<float> positions;
		for (size_t c = 0; c < count; ++c) {
			corners.clear();
			for (const uint32_t vertex : surface.clusters[c].indices) corners.push_back(surface.positionOf[vertex]);
			std::ranges::sort(corners);
			corners.erase(std::ranges::unique(corners).begin(), corners.end());
			clusterIndexCounts[c] = static_cast<unsigned int>(corners.size());
			for (const uint32_t vertex : corners) {
				if (compact[vertex] == ~0u) {
					compact[vertex] = static_cast<unsigned int>(positions.size() / 3u);
					const XMFLOAT3 p = surface.Position(vertex);
					positions.insert(positions.end(), { p.x, p.y, p.z });
				}
				clusterIndices.push_back(compact[vertex]);
			}
		}
		std::vector<unsigned int> groupOf(count);
		const size_t groupCount = meshopt_partitionClusters(groupOf.data(), clusterIndices.data(), clusterIndices.size(), clusterIndexCounts.data(), count,
			positions.data(), positions.size() / 3u, sizeof(float) * 3u, (std::max)(groupTriangles / MS_MESHLET_SIZE, 2u));
		std::vector<std::vector<uint32_t>> groups(groupCount);
		for (uint32_t c = 0; c < count; ++c) groups[groupOf[c]].push_back(c);
		std::erase_if(groups, [](const auto& group) { return group.empty(); });
		return groups;
	}

	// A group being simplified, by its own vertices.
	struct GroupGeometry
	{
		std::vector<uint32_t> source;    // the surface's vertices
		std::vector<float> positions;
		std::vector<std::byte> vertices;
		std::vector<uint32_t> indices;
		std::vector<unsigned char> kept; // vertices another group has too
	};

	// Triangles seen from behind along the axis. Upright ones, seen on edge, are no harm: they close the step between a kept border and a
	// triangle that passes along it.
	std::vector<uint32_t> TurnedTriangles(const GroupGeometry& g, const std::vector<uint32_t>& indices, const XMFLOAT3& axis)
	{
		std::vector<uint32_t> turned;
		const auto at = [&](uint32_t v, int k) { return static_cast<double>(g.positions[v * 3u + k]); };
		for (uint32_t t = 0; t + 2u < indices.size(); t += 3u) {
			const uint32_t a = indices[t], b = indices[t + 1u], c = indices[t + 2u];
			const double e[3] = { at(b, 0) - at(a, 0), at(b, 1) - at(a, 1), at(b, 2) - at(a, 2) };
			const double f[3] = { at(c, 0) - at(a, 0), at(c, 1) - at(a, 1), at(c, 2) - at(a, 2) };
			const double facing = (e[1] * f[2] - e[2] * f[1]) * axis.x + (e[2] * f[0] - e[0] * f[2]) * axis.y + (e[0] * f[1] - e[1] * f[0]) * axis.z;
			const double scale = std::sqrt((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) * (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]));
			if (facing < -1e-7 * scale) turned.push_back(t);
		}
		return turned;
	}

	// Keeps the vertices around the turned triangles, wider at every attempt.
	void KeepAround(const GroupGeometry& g, const std::vector<uint32_t>& indices, const std::vector<uint32_t>& turned, const XMFLOAT3& axis,
		uint32_t attempt, std::vector<unsigned char>& locks)
	{
		// Seen along the axis: two directions across it.
		const float length = Length(axis);
		const XMFLOAT3 z{ axis.x / length, axis.y / length, axis.z / length };
		const XMFLOAT3 other = std::abs(z.x) < 0.5f ? XMFLOAT3{ 1, 0, 0 } : XMFLOAT3{ 0, 1, 0 };
		XMFLOAT3 u{ z.y * other.z - z.z * other.y, z.z * other.x - z.x * other.z, z.x * other.y - z.y * other.x };
		const float uLength = Length(u);
		u = { u.x / uLength, u.y / uLength, u.z / uLength };
		const XMFLOAT3 v{ z.y * u.z - z.z * u.y, z.z * u.x - z.x * u.z, z.x * u.y - z.y * u.x };
		const auto across = [&](uint32_t i) {
			const float* p = &g.positions[i * 3u];
			return std::array{ p[0] * u.x + p[1] * u.y + p[2] * u.z, p[0] * v.x + p[1] * v.y + p[2] * v.z };
		};
		struct Box { std::array<float, 2> lo, hi; };
		std::vector<Box> boxes;
		for (const uint32_t t : turned) {
			Box box{ across(indices[t]), across(indices[t]) };
			for (uint32_t k = 1; k < 3u; ++k) {
				const auto p = across(indices[t + k]);
				for (int d = 0; d < 2; ++d) box.lo[d] = (std::min)(box.lo[d], p[d]), box.hi[d] = (std::max)(box.hi[d], p[d]);
			}
			const float margin = (std::max)(box.hi[0] - box.lo[0], box.hi[1] - box.lo[1]) * 0.5f * static_cast<float>(attempt) * (1.0f + 1e-5f);
			for (int d = 0; d < 2; ++d) box.lo[d] -= margin, box.hi[d] += margin;
			boxes.push_back(box);
		}
		for (uint32_t i = 0; i < locks.size(); ++i) {
			const auto p = across(i);
			if (std::ranges::any_of(boxes, [&](const Box& b) { return p[0] >= b.lo[0] && p[0] <= b.hi[0] && p[1] >= b.lo[1] && p[1] <= b.hi[1]; })) {
				locks[i] = meshopt_SimplifyVertex_Lock;
			}
		}
	}

	// The group's triangles at about simplifyRatio, and their error. False when they are the input again.
	bool Simplify(const GroupGeometry& g, uint32_t flags, uint32_t stride, float extent, const ClusterLODPiecewiseSettings& settings,
		std::vector<uint32_t>& out, float& error)
	{
		const bool hasNormals = (flags & kVertexNormals) != 0u;
		const float weight = (std::max)(settings.normalWeight, extent > 0.0f ? settings.normalWeightDistance / extent : 0.0f);
		const float weights[3] = { weight, weight, weight };
		const bool checked = Length(settings.heightAxis) > 0.0f;
		std::vector<unsigned char> locks(g.kept);
		// When keeping what is around the turned triangles does not end them: rounder triangles, then smaller steps.
		struct Try { float step; unsigned int options; };
		constexpr Try kTries[] = { { 1.0f, 0u }, { 1.0f, meshopt_SimplifyRegularize }, { 0.6f, 0u }, { 0.3f, meshopt_SimplifyRegularize } };
		constexpr uint32_t kWider = 6u; // attempts a try, each keeping more
		const uint32_t attempts = checked ? static_cast<uint32_t>(std::size(kTries)) * kWider : 1u;
		for (uint32_t attempt = 0; attempt < attempts; ++attempt) {
			const Try& now = kTries[attempt / kWider];
			if (attempt % kWider == 0u) locks = g.kept;
			const float ratio = 1.0f - (1.0f - settings.simplifyRatio) * now.step;
			const size_t target = static_cast<size_t>(static_cast<float>(g.indices.size() / 3u) * ratio) * 3u;
			out.resize(g.indices.size());
			out.resize(meshopt_simplifyWithAttributes(out.data(), g.indices.data(), g.indices.size(), g.positions.data(), g.source.size(), sizeof(float) * 3u,
				hasNormals ? reinterpret_cast<const float*>(g.vertices.data() + VertexLayout::NormalOffset) : nullptr, hasNormals ? stride : 0u,
				hasNormals ? weights : nullptr, hasNormals ? 3u : 0u, locks.data(), target, (std::numeric_limits<float>::max)(),
				meshopt_SimplifyErrorAbsolute | now.options, &error));
			if (out.empty()) break;
			if (!checked) return out.size() < g.indices.size();
			const std::vector<uint32_t> turned = TurnedTriangles(g, out, settings.heightAxis);
			if (turned.empty()) return out.size() < g.indices.size();
			KeepAround(g, out, turned, settings.heightAxis, attempt % kWider, locks);
		}
		out = g.indices;
		error = 0.0f;
		return false;
	}

	GroupResult BuildGroup(const Surface& surface, const std::vector<uint32_t>& members, const std::vector<uint8_t>& shared,
		const std::vector<clodBounds>& groupBounds, uint32_t groupIndex, uint32_t depth, bool terminal, bool refit, const ClusterLODPiecewiseSettings& settings)
	{
		ZoneScopedN("PiecewiseBuild::Group");
		GroupResult result;
		GroupGeometry g;
		clod_detail::MergeCapturedGroup captured{};
		std::unordered_map<uint32_t, uint32_t> localOf;
		float finerError = 0.0f;
		std::vector<uint32_t> refined;
		for (const uint32_t member : members) {
			const Cluster& cluster = surface.clusters[member];
			clod_detail::MergeCapturedCluster written{};
			written.refinedGroup = cluster.refinedGroup;
			written.bounds.center[0] = cluster.sphere.x;
			written.bounds.center[1] = cluster.sphere.y;
			written.bounds.center[2] = cluster.sphere.z;
			written.bounds.radius = cluster.sphere.w;
			written.bounds.error = cluster.error;
			written.indicesOffset = static_cast<uint32_t>(g.indices.size());
			written.indexCount = static_cast<uint32_t>(cluster.indices.size());
			written.vertexCount = cluster.vertexCount;
			captured.clusters.push_back(written);
			for (const uint32_t vertex : cluster.indices) {
				const auto [it, added] = localOf.try_emplace(vertex, static_cast<uint32_t>(g.source.size()));
				if (added) {
					g.source.push_back(vertex);
					const std::byte* bytes = surface.vertices.data() + size_t{ vertex } * surface.stride;
					g.vertices.insert(g.vertices.end(), bytes, bytes + surface.stride);
					const XMFLOAT3 p = surface.Position(vertex);
					g.positions.insert(g.positions.end(), { p.x, p.y, p.z });
					g.kept.push_back(shared[surface.positionOf[vertex]] != 0u ? meshopt_SimplifyVertex_Lock : 0u);
				}
				g.indices.push_back(it->second);
			}
			if (cluster.refinedGroup >= 0) refined.push_back(static_cast<uint32_t>(cluster.refinedGroup));
		}
		std::ranges::sort(refined);
		refined.erase(std::ranges::unique(refined).begin(), refined.end());

		XMFLOAT3 lo{ g.positions[0], g.positions[1], g.positions[2] }, hi = lo;
		for (size_t i = 0; i < g.positions.size(); i += 3u) {
			lo = { (std::min)(lo.x, g.positions[i]), (std::min)(lo.y, g.positions[i + 1u]), (std::min)(lo.z, g.positions[i + 2u]) };
			hi = { (std::max)(hi.x, g.positions[i]), (std::max)(hi.y, g.positions[i + 1u]), (std::max)(hi.z, g.positions[i + 2u]) };
		}
		XMFLOAT4 sphere{ 0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z), 0.5f * Length(Minus(hi, lo)) * (1.0f + 1e-5f) };
		for (const uint32_t finer : refined) {
			const clodBounds& b = groupBounds[finer];
			Enclose(sphere, XMFLOAT4(b.center[0], b.center[1], b.center[2], b.radius));
			finerError = (std::max)(finerError, b.error);
		}
		result.bounds.center[0] = sphere.x;
		result.bounds.center[1] = sphere.y;
		result.bounds.center[2] = sphere.z;
		result.bounds.radius = sphere.w;

		if (terminal) {
			result.bounds.error = (std::numeric_limits<float>::max)();
		} else {
			std::vector<uint32_t> simplified;
			float error = 0.0f;
			result.kept = !Simplify(g, surface.flags, surface.stride, (std::max)({ hi.x - lo.x, hi.y - lo.y, hi.z - lo.z }), settings, simplified, error);
			// Above what it is made from, always: the coarser level must switch first.
			const float least = finerError * (std::max)(settings.errorGrowth, 1.0001f) + (std::numeric_limits<float>::min)();
			result.bounds.error = (std::max)(error * settings.errorScale, least);
			result.clusters = CutIntoClusters(simplified, g.positions);
			for (Cluster& cluster : result.clusters) {
				cluster.refinedGroup = static_cast<int32_t>(groupIndex);
				cluster.error = result.bounds.error;
				for (uint32_t& index : cluster.indices) index = g.source[index];
			}
			if (refit && settings.refitVertex) {
				std::vector<std::pair<float, uint32_t>> edges(g.source.size());
				for (size_t t = 0; t < simplified.size(); t += 3u) {
					for (uint32_t k = 0; k < 3u; ++k) {
						const uint32_t a = simplified[t + k], b = simplified[t + (k + 1u) % 3u];
						const float length = Length({ g.positions[a * 3u] - g.positions[b * 3u], g.positions[a * 3u + 1u] - g.positions[b * 3u + 1u],
							g.positions[a * 3u + 2u] - g.positions[b * 3u + 2u] });
						for (const uint32_t v : { a, b }) edges[v].first += length, ++edges[v].second;
					}
				}
				for (uint32_t i = 0; i < edges.size(); ++i) {
					if (edges[i].second == 0u || g.kept[i] != 0u) continue;
					std::vector<std::byte> bytes(g.vertices.begin() + size_t{ i } * surface.stride, g.vertices.begin() + size_t{ i + 1u } * surface.stride);
					settings.refitVertex(bytes, edges[i].first / static_cast<float>(edges[i].second));
					std::memcpy(bytes.data() + VertexLayout::PositionOffset, &g.positions[i * 3u], sizeof(XMFLOAT3));
					result.refit.emplace_back(g.source[i], std::move(bytes));
				}
			}
		}

		captured.depth = static_cast<int>(depth);
		captured.simplified = result.bounds;
		captured.flattenedIndices = std::move(g.indices);
		result.output = clod_detail::BuildMergeGroupOutput(captured, groupIndex, g.vertices, {}, surface.flags, surface.stride, settings.positionExponent);
		return result;
	}

	// One level: every cluster goes into a group, and the surface becomes what the groups made. With terminal, it ends.
	std::vector<GroupResult> BuildLevel(Surface& surface, const std::vector<std::vector<uint32_t>>& groups, const std::vector<uint8_t>& alwaysKept,
		const std::vector<clodBounds>& groupBounds, uint32_t firstGroup, uint32_t depth, bool terminal, bool refit, const ClusterLODPiecewiseSettings& settings)
	{
		// Positions of more than one group.
		std::vector<uint32_t> owner(surface.VertexCount(), ~0u);
		std::vector<uint8_t> shared = alwaysKept;
		shared.resize(surface.VertexCount(), 0u);
		for (uint32_t group = 0; group < groups.size(); ++group) {
			for (const uint32_t member : groups[group]) {
				for (const uint32_t vertex : surface.clusters[member].indices) {
					const uint32_t position = surface.positionOf[vertex];
					if (owner[position] == ~0u) owner[position] = group;
					else if (owner[position] != group) shared[position] = 1u;
				}
			}
		}
		std::vector<GroupResult> results(groups.size());
		ParallelFor("CLod piecewise groups", groups.size(), [&](size_t i) {
			results[i] = BuildGroup(surface, groups[i], shared, groupBounds, firstGroup + static_cast<uint32_t>(i), depth, terminal, refit, settings);
		});
		surface.clusters.clear();
		for (GroupResult& result : results) {
			for (const auto& [vertex, bytes] : result.refit) std::memcpy(surface.vertices.data() + size_t{ vertex } * surface.stride, bytes.data(), bytes.size());
			for (Cluster& cluster : result.clusters) surface.clusters.push_back(std::move(cluster));
			result.refit.clear();
			result.clusters.clear();
		}
		return results;
	}

	uint64_t TriangleCount(const std::vector<Cluster>& clusters)
	{
		uint64_t count = 0;
		for (const Cluster& cluster : clusters) count += cluster.indices.size() / 3u;
		return count;
	}

	// Only what the clusters use, in the order they use it.
	void Compact(Surface& surface)
	{
		std::vector<uint32_t> to(surface.VertexCount(), ~0u);
		std::vector<std::byte> vertices;
		uint32_t count = 0;
		for (Cluster& cluster : surface.clusters) {
			for (uint32_t& vertex : cluster.indices) {
				if (to[vertex] == ~0u) {
					to[vertex] = count++;
					const std::byte* bytes = surface.vertices.data() + size_t{ vertex } * surface.stride;
					vertices.insert(vertices.end(), bytes, bytes + surface.stride);
				}
				vertex = to[vertex];
			}
		}
		surface.vertices = std::move(vertices);
		surface.FindPositions();
	}

	class Writer
	{
	public:
		template <typename T>
		void Pod(const T& value)
		{
			static_assert(std::is_trivially_copyable_v<T>);
			Bytes(&value, sizeof(T));
		}
		template <typename T>
		void Vector(const std::vector<T>& values)
		{
			static_assert(std::is_trivially_copyable_v<T>);
			Pod(static_cast<uint64_t>(values.size()));
			Bytes(values.data(), values.size() * sizeof(T));
		}
		std::vector<std::byte> bytes;

	private:
		void Bytes(const void* data, size_t size)
		{
			const auto* first = static_cast<const std::byte*>(data);
			bytes.insert(bytes.end(), first, first + size);
		}
	};

	class Reader
	{
	public:
		explicit Reader(std::span<const std::byte> bytes) : m_bytes(bytes) {}
		template <typename T>
		bool Pod(T& value)
		{
			if (m_bytes.size() < sizeof(T)) return false;
			std::memcpy(&value, m_bytes.data(), sizeof(T));
			m_bytes = m_bytes.subspan(sizeof(T));
			return true;
		}
		template <typename T>
		bool Vector(std::vector<T>& values)
		{
			uint64_t count = 0;
			if (!Pod(count) || count > m_bytes.size() / sizeof(T)) return false;
			values.resize(static_cast<size_t>(count));
			if (count != 0u) std::memcpy(values.data(), m_bytes.data(), values.size() * sizeof(T));
			m_bytes = m_bytes.subspan(values.size() * sizeof(T));
			return true;
		}
		// How many of something at least minimumSize bytes long can follow.
		bool Count(uint64_t& count, size_t minimumSize) { return Pod(count) && count <= m_bytes.size() / minimumSize; }
		bool Done() const { return m_bytes.empty(); }

	private:
		std::span<const std::byte> m_bytes;
	};

	double MsSince(std::chrono::steady_clock::time_point begin)
	{
		return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
	}
}

ClusterLODBuiltPiece BuildClusterLODPiece(std::span<const std::byte> vertices, uint32_t vertexByteSize, uint32_t vertexFlags,
	std::span<const uint32_t> indices, const ClusterLODPiecewiseSettings& settings)
{
	ZoneScopedN("BuildClusterLODPiece");
	if (vertexByteSize != VertexLayout::VertexSize(vertexFlags) || vertices.size() % vertexByteSize != 0u) throw std::runtime_error("piecewise build: vertices do not match their flags");
	if (indices.size() % 3u != 0u) throw std::runtime_error("piecewise build: indices are not triangles");
	const size_t vertexCount = vertices.size() / vertexByteSize;
	if (std::ranges::any_of(indices, [&](uint32_t index) { return index >= vertexCount; })) throw std::runtime_error("piecewise build: an index is past the vertices");

	ClusterLODBuiltPiece piece;
	piece.vertexFlags = vertexFlags;
	piece.vertexByteSize = vertexByteSize;
	Surface surface;
	surface.stride = vertexByteSize;
	surface.flags = vertexFlags;
	surface.vertices.assign(vertices.begin(), vertices.end());
	surface.FindPositions();

	// Open edges: where other pieces may continue.
	std::vector<uint8_t> kept(vertexCount, 0u);
	{
		std::unordered_map<uint64_t, uint32_t> edges;
		edges.reserve(indices.size());
		const auto key = [&](uint32_t a, uint32_t b) { return (static_cast<uint64_t>((std::min)(a, b)) << 32u) | (std::max)(a, b); };
		const auto each = [&](const auto& visit) {
			for (size_t t = 0; t < indices.size(); t += 3u) {
				for (uint32_t k = 0; k < 3u; ++k) visit(surface.positionOf[indices[t + k]], surface.positionOf[indices[t + (k + 1u) % 3u]]);
			}
		};
		each([&](uint32_t a, uint32_t b) { ++edges[key(a, b)]; });
		each([&](uint32_t a, uint32_t b) {
			if (edges[key(a, b)] == 1u) kept[a] = kept[b] = 1u;
		});
	}

	{
		std::vector<float> positions(vertexCount * 3u);
		for (uint32_t v = 0; v < vertexCount; ++v) {
			const XMFLOAT3 p = surface.Position(v);
			std::memcpy(&positions[size_t{ v } * 3u], &p, sizeof(p));
		}
		surface.clusters = CutIntoClusters({ indices.begin(), indices.end() }, positions);
	}

	std::vector<clodBounds> bounds;
	for (; piece.levels < settings.pieceLevels && surface.clusters.size() > 1u; ++piece.levels) {
		std::vector<GroupResult> level = BuildLevel(surface, Partition(surface, settings.groupTriangles), kept, bounds, static_cast<uint32_t>(bounds.size()),
			piece.levels, false, false, settings);
		for (GroupResult& result : level) {
			bounds.push_back(result.bounds);
			piece.keptGroups += result.kept ? 1u : 0u;
			ClusterLODBuiltPiece::Group& group = piece.groups.emplace_back();
			group.group = result.output.group;
			group.chunk = result.output.groupChunk;
			group.segments = std::move(result.output.segments);
			group.segmentBounds = std::move(result.output.segmentBounds);
			group.pages = std::move(result.output.pageBlobs);
		}
	}

	Compact(surface);
	piece.vertices = std::move(surface.vertices);
	for (const Cluster& cluster : surface.clusters) {
		piece.clusters.push_back({ .refinedGroup = cluster.refinedGroup, .firstIndex = static_cast<uint32_t>(piece.indices.size()),
			.indexCount = static_cast<uint32_t>(cluster.indices.size()), .vertexCount = cluster.vertexCount, .sphere = cluster.sphere, .error = cluster.error });
		piece.indices.insert(piece.indices.end(), cluster.indices.begin(), cluster.indices.end());
	}
	return piece;
}

ClusterLODPrebuildArtifacts FinishClusterLODPieces(std::vector<ClusterLODBuiltPiece>&& pieces, const ClusterLODPiecewiseSettings& settings,
	ClusterLODPiecewiseStats* stats)
{
	ZoneScopedN("FinishClusterLODPieces");
	std::erase_if(pieces, [](const ClusterLODBuiltPiece& piece) { return piece.clusters.empty(); });
	if (pieces.empty()) throw std::runtime_error("piecewise build: no triangles");
	auto begin = std::chrono::steady_clock::now();
	ClusterLODPiecewiseStats local;
	local.pieces = static_cast<uint32_t>(pieces.size());

	clod_detail::ClusterLODBuildState state;
	std::vector<clodBounds> bounds;
	uint32_t meshlets = 0, groupVertices = 0;
	const auto append = [&](ClusterLODGroup group, const ClusterLODGroupChunk& chunk, std::vector<ClusterLODGroupSegment>& segments,
		std::vector<BoundingSphere>& segmentBounds, std::vector<std::vector<std::byte>>& pages) {
		group.firstSegment = static_cast<uint32_t>(state.segments.size());
		group.firstMeshlet = meshlets;
		group.firstGroupVertex = groupVertices;
		meshlets += group.meshletCount;
		groupVertices += group.groupVertexCount;
		local.triangles += chunk.meshletTrianglesByteCount / 3u;
		state.segments.insert(state.segments.end(), segments.begin(), segments.end());
		state.segmentBounds.insert(state.segmentBounds.end(), segmentBounds.begin(), segmentBounds.end());
		state.groups.push_back(group);
		state.groupChunks.push_back(chunk);
		state.groupPageBlobs.push_back(std::move(pages));
		bounds.push_back(group.bounds);
	};

	Surface surface;
	surface.stride = pieces.front().vertexByteSize;
	surface.flags = pieces.front().vertexFlags;
	uint32_t depth = 0;
	{
		ZoneScopedN("FinishClusterLODPieces::Join");
		std::vector<uint32_t> groupBase(pieces.size());
		uint32_t groups = 0;
		for (size_t p = 0; p < pieces.size(); ++p) {
			if (pieces[p].vertexByteSize != surface.stride || pieces[p].vertexFlags != surface.flags) throw std::runtime_error("piecewise build: pieces of different vertex formats");
			groupBase[p] = groups;
			groups += static_cast<uint32_t>(pieces[p].groups.size());
			depth = (std::max)(depth, pieces[p].levels);
		}
		if (groups >= clod_detail::kMaxTriangleRefinedGroup) throw std::runtime_error("piecewise build: more groups than a cluster can name; use larger groups");
		ParallelFor("CLod piecewise join", pieces.size(), [&](size_t p) {
			for (ClusterLODBuiltPiece::Group& group : pieces[p].groups) {
				for (ClusterLODGroupSegment& segment : group.segments) {
					if (segment.refinedGroup >= 0) segment.refinedGroup += static_cast<int32_t>(groupBase[p]);
				}
				for (std::vector<std::byte>& page : group.pages) clod_detail::RebasePageGroups(page, groupBase[p]);
			}
		});
		for (size_t p = 0; p < pieces.size(); ++p) {
			ClusterLODBuiltPiece& piece = pieces[p];
			local.keptGroups += piece.keptGroups;
			for (ClusterLODBuiltPiece::Group& group : piece.groups) append(group.group, group.chunk, group.segments, group.segmentBounds, group.pages);
			const uint32_t vertexBase = static_cast<uint32_t>(surface.vertices.size() / surface.stride);
			surface.vertices.insert(surface.vertices.end(), piece.vertices.begin(), piece.vertices.end());
			for (const ClusterLODBuiltPiece::Cluster& source : piece.clusters) {
				Cluster& cluster = surface.clusters.emplace_back();
				cluster.refinedGroup = source.refinedGroup < 0 ? -1 : source.refinedGroup + static_cast<int32_t>(groupBase[p]);
				cluster.vertexCount = source.vertexCount;
				cluster.sphere = source.sphere;
				cluster.error = source.error;
				for (uint32_t i = 0; i < source.indexCount; ++i) cluster.indices.push_back(vertexBase + piece.indices[source.firstIndex + i]);
			}
			piece = {};
		}
		// The vertices two pieces have become one.
		std::vector<unsigned int> remap(surface.VertexCount());
		const size_t unique = meshopt_generateVertexRemap(remap.data(), nullptr, remap.size(), surface.vertices.data(), remap.size(), surface.stride);
		std::vector<std::byte> welded(unique * surface.stride);
		meshopt_remapVertexBuffer(welded.data(), surface.vertices.data(), remap.size(), surface.stride, remap.data());
		surface.vertices = std::move(welded);
		for (Cluster& cluster : surface.clusters) {
			for (uint32_t& index : cluster.indices) index = remap[index];
		}
		surface.FindPositions();
		pieces.clear();
	}

	uint64_t last = (std::numeric_limits<uint64_t>::max)();
	for (bool terminal = false; !terminal; ++depth) {
		const uint64_t before = TriangleCount(surface.clusters);
		const std::vector<std::vector<uint32_t>> groups = Partition(surface, settings.groupTriangles);
		// The top, or past the last level that helped: then every group stays at the top on its own.
		terminal = before <= settings.groupTriangles / 2u || static_cast<double>(before) > 0.95 * static_cast<double>(last) || depth >= kMaxLevels;
		last = before;
		std::vector<GroupResult> level = BuildLevel(surface, groups, {}, bounds, static_cast<uint32_t>(bounds.size()), depth, terminal, true, settings);
		for (GroupResult& result : level) {
			local.keptGroups += result.kept ? 1u : 0u;
			append(result.output.group, result.output.groupChunk, result.output.segments, result.output.segmentBounds, result.output.pageBlobs);
		}
		if (state.groups.size() >= clod_detail::kMaxTriangleRefinedGroup) throw std::runtime_error("piecewise build: more groups than a cluster can name; use larger groups");
		if (terminal) local.rootTriangles = static_cast<uint32_t>(before);
	}
	local.levels = depth;
	local.groups = static_cast<uint32_t>(state.groups.size());
	local.clusters = meshlets;
	local.levelsMs = MsSince(begin);

	begin = std::chrono::steady_clock::now();
	state.voxelGroupMapping.groupToPayloadIndex.resize(state.groups.size(), -1);
	state.voxelGroupMapping.groupToPackedMetadataIndex.resize(state.groups.size(), -1);
	clod_detail::BuildClusterLODTraversalHierarchy(state, settings.traversalNodeWidth);
	state.maxTraversalDepth = clod_detail::ComputeCLodTraversalDepth(state.nodes, state.topNode);
	std::vector<ClusterLODNodeSkinningInfo> nodeSkinningInfos;
	std::vector<uint32_t> nodeBoneIndices;
	clod_detail::BuildNodeSkinningSidecar(state, CLOD_NODE_BONE_LIMIT_DEFAULT, nodeSkinningInfos, nodeBoneIndices);
	local.hierarchyMs = MsSince(begin);

	begin = std::chrono::steady_clock::now();
	ClusterLODPrebuildArtifacts out{};
	ClusterLODPrebuiltData& data = out.prebuiltData;
	clod_detail::FinalizeMeshWidePagePacking(state, out.cacheBuildData.meshPageBlobs, data.groupPageReferences, data.groupPageReferenceOffsets,
		data.trianglePageCount, data.voxelPageBase, data.voxelPageCount);
	local.pagesMs = MsSince(begin);

	data.groups = std::move(state.groups);
	data.segments = std::move(state.segments);
	data.segmentBounds = std::move(state.segmentBounds);
	data.objectBoundingSphere = clod_detail::BuildObjectBoundingSphereFromTopNode(state.nodes, state.topNode);
	data.groupChunks = std::move(state.groupChunks);
	data.nodes = std::move(state.nodes);
	data.nodeSkinningInfos = std::move(nodeSkinningInfos);
	data.nodeBoneIndices = std::move(nodeBoneIndices);
	data.nodeBoneLimit = CLOD_NODE_BONE_LIMIT_DEFAULT;
	data.lodNodeRanges = std::move(state.lodNodeRanges);
	data.lodLevelRoots = std::move(state.lodLevelRoots);
	data.maxDepth = state.maxDepth;
	data.maxTraversalDepth = state.maxTraversalDepth;
	data.vertexFlags = surface.flags;
	data.vertexByteSize = surface.stride;
	clod_detail::AssignSingleRootPartRecord(data, state.topNode);
	out.cacheBuildData.voxelGroupMapping = std::move(state.voxelGroupMapping);
	std::string reason;
	if (!ValidateClusterLODPageRepresentations(data, &out.cacheBuildData.meshPageBlobs, &reason)) throw std::runtime_error("piecewise build: page validation failed: " + reason);
	if (stats) *stats = local;
	return out;
}

std::vector<std::byte> SerializeClusterLODPiece(const ClusterLODBuiltPiece& piece)
{
	Writer writer;
	for (const uint32_t value : { kSerialMagic, kSerialVersion, piece.vertexFlags, piece.vertexByteSize, piece.levels, piece.keptGroups }) writer.Pod(value);
	writer.Pod(static_cast<uint64_t>(piece.groups.size()));
	for (const ClusterLODBuiltPiece::Group& group : piece.groups) {
		writer.Pod(group.group);
		writer.Pod(group.chunk);
		writer.Vector(group.segments);
		writer.Vector(group.segmentBounds);
		writer.Pod(static_cast<uint64_t>(group.pages.size()));
		for (const std::vector<std::byte>& page : group.pages) writer.Vector(page);
	}
	writer.Vector(piece.vertices);
	writer.Vector(piece.indices);
	writer.Vector(piece.clusters);
	return std::move(writer.bytes);
}

bool DeserializeClusterLODPiece(std::span<const std::byte> bytes, ClusterLODBuiltPiece& out)
{
	Reader reader(bytes);
	ClusterLODBuiltPiece piece;
	uint32_t magic = 0, version = 0;
	uint64_t groups = 0;
	if (!reader.Pod(magic) || !reader.Pod(version) || magic != kSerialMagic || version != kSerialVersion) return false;
	if (!reader.Pod(piece.vertexFlags) || !reader.Pod(piece.vertexByteSize) || !reader.Pod(piece.levels) || !reader.Pod(piece.keptGroups)) return false;
	if (!reader.Count(groups, sizeof(ClusterLODGroup) + sizeof(ClusterLODGroupChunk))) return false;
	piece.groups.resize(static_cast<size_t>(groups));
	for (ClusterLODBuiltPiece::Group& group : piece.groups) {
		uint64_t pages = 0;
		if (!reader.Pod(group.group) || !reader.Pod(group.chunk) || !reader.Vector(group.segments) || !reader.Vector(group.segmentBounds)) return false;
		if (!reader.Count(pages, sizeof(uint64_t))) return false;
		group.pages.resize(static_cast<size_t>(pages));
		for (std::vector<std::byte>& page : group.pages) {
			if (!reader.Vector(page)) return false;
		}
	}
	if (!reader.Vector(piece.vertices) || !reader.Vector(piece.indices) || !reader.Vector(piece.clusters) || !reader.Done()) return false;
	// What indexes something must stay inside it.
	const uint64_t vertexCount = piece.vertexByteSize != 0u ? piece.vertices.size() / piece.vertexByteSize : 0u;
	if (std::ranges::any_of(piece.indices, [&](uint32_t index) { return index >= vertexCount; })) return false;
	for (const ClusterLODBuiltPiece::Cluster& cluster : piece.clusters) {
		if (uint64_t{ cluster.firstIndex } + cluster.indexCount > piece.indices.size() || cluster.refinedGroup >= static_cast<int64_t>(groups)) return false;
	}
	out = std::move(piece);
	return true;
}

} // namespace org::clod
