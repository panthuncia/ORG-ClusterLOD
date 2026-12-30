#include "Core/ViewCost.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <map>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace org::clod::eval {

namespace {
	using DirectX::XMFLOAT3;
	using Key = std::array<uint32_t, 3>;

	Key KeyOf(const XMFLOAT3& p) { return { std::bit_cast<uint32_t>(p.x + 0.0f), std::bit_cast<uint32_t>(p.y + 0.0f), std::bit_cast<uint32_t>(p.z + 0.0f) }; }

	struct EdgeHash {
		size_t operator()(const std::pair<Key, Key>& e) const noexcept
		{
			uint64_t h = 0x9E3779B97F4A7C15ull;
			for (const Key* k : { &e.first, &e.second }) {
				for (const uint32_t v : *k) h = (h ^ v) * 0xBF58476D1CE4E5B9ull, h ^= h >> 31u;
			}
			return static_cast<size_t>(h);
		}
	};

	constexpr float kSurfaceCell = 512.0f;
	uint64_t SurfaceCell(float x, float z)
	{
		return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(std::floor(x / kSurfaceCell)))) << 32u |
			static_cast<uint32_t>(static_cast<int32_t>(std::floor(z / kSurfaceCell)));
	}
}

void ViewCostMeasurer::CountTriangles(Opened& part)
{
	const CLodPartView view = part.mesh->Part();
	part.segmentTriangles.assign(view.Segments().size(), 0u);
	for (uint32_t g = 0; g < view.Groups().size(); ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) continue;
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			part.mesh->VisitSegmentMeshlets(g, view.Segments()[s], [&](const CLodCache::TrianglePage&, const CLodCache::TriangleMeshlet& meshlet) {
				part.segmentTriangles[s] += meshlet.triangleCount;
			});
		}
	}
}

ViewCostMeasurer::ViewCostMeasurer(const CachedMesh& root)
{
	const auto external = root.Part().ExternalParts();
	m_parts.resize(1u + external.size());
	m_parts[0].mesh = &root;
	const std::filesystem::path tree = root.MetadataPath().parent_path().parent_path().parent_path();
	std::vector<std::string> errors(m_parts.size());
	std::atomic<size_t> next{ 0 };
	std::vector<std::jthread> threads;
	for (uint32_t t = 0; t < std::max(std::thread::hardware_concurrency(), 1u); ++t) {
		threads.emplace_back([&] {
			for (size_t i = next++; i < m_parts.size(); i = next++) {
				Opened& part = m_parts[i];
				if (i > 0) {
					const ClusterLODExternalPart& name = external[i - 1u];
					part.owned = CachedMesh::Open(tree / CLodCache::RelativeMetadataPath({ name.sourceIdentifier, name.primPath, name.subsetName }, name.buildConfigHash), errors[i]);
					part.mesh = part.owned.get();
				}
				if (part.mesh) CountTriangles(part);
			}
		});
	}
	threads.clear();
	for (std::string& error : errors) {
		if (!error.empty()) m_problems.push_back(std::move(error));
	}
}

ViewCost ViewCostMeasurer::Measure(const XMFLOAT3& eye, float pixelWorld, float threshold, bool checkEdges, uint32_t skippedGroupFlags) const
{
	ViewCost cost;
	std::unordered_map<std::pair<Key, Key>, uint32_t, EdgeHash> edges;
	std::unordered_set<uint64_t> surface;
	const auto measure = [&](const Opened& part, const ClusterLODAssemblyTransform& t, bool merged, const auto& self) -> void {
		if (!part.mesh) return;
		const CLodPartView view = part.mesh->Part();
		const auto place = [&](float x, float y, float z) {
			return XMFLOAT3(t.row0.x * x + t.row0.y * y + t.row0.z * z + t.row0.w, t.row1.x * x + t.row1.y * y + t.row1.z * z + t.row1.w,
				t.row2.x * x + t.row2.y * y + t.row2.z * z + t.row2.w);
		};
		const float scale = std::sqrt(std::max({ t.row0.x * t.row0.x + t.row1.x * t.row1.x + t.row2.x * t.row2.x,
			t.row0.y * t.row0.y + t.row1.y * t.row1.y + t.row2.y * t.row2.y, t.row0.z * t.row0.z + t.row1.z * t.row1.z + t.row2.z * t.row2.z }));
		// Whether what the group replaces is not good enough.
		std::vector<uint8_t> wanted(view.Groups().size());
		std::set<uint32_t> pages;
		for (uint32_t g = 0; g < wanted.size(); ++g) {
			if ((view.Groups()[g].flags & skippedGroupFlags) != 0u) continue;
			const clodBounds b = view.Groups()[g].bounds;
			const XMFLOAT3 c = place(b.center[0], b.center[1], b.center[2]);
			const float distance = std::max(std::sqrt((c.x - eye.x) * (c.x - eye.x) + (c.y - eye.y) * (c.y - eye.y) + (c.z - eye.z) * (c.z - eye.z)) - b.radius * scale, 1.0f);
			wanted[g] = b.error * scale > threshold * pixelWorld * distance;
			if (!wanted[g]) continue;
			++cost.groups;
			for (uint32_t r = view.GroupPageReferenceOffsets()[g]; r < view.GroupPageReferenceOffsets()[g + 1u]; ++r) pages.insert(view.GroupPageReferences()[r]);
		}
		cost.pages += pages.size();
		for (const uint32_t page : pages) cost.pageBytes += part.mesh->Prebuilt().pageDiskLocators[page].blobSizeBytes;
		for (uint32_t g = 0; g < wanted.size(); ++g) {
			if (!wanted[g]) continue;
			const ClusterLODGroup group = view.Groups()[g];
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				const ClusterLODGroupSegment segment = view.Segments()[s];
				if (segment.refinedGroup >= 0 && wanted[static_cast<uint32_t>(segment.refinedGroup)]) continue;
				cost.triangles += part.segmentTriangles[s];
				cost.clusters += segment.meshletCount;
				if (merged) cost.mergedTriangles += part.segmentTriangles[s];
				if (!checkEdges) continue;
				part.mesh->VisitSegmentMeshlets(g, segment, [&](const CLodCache::TrianglePage& page, const CLodCache::TriangleMeshlet& meshlet) {
					for (uint32_t i = 0; i < meshlet.triangleCount; ++i) {
						const auto corners = page.Triangle(meshlet, i);
						XMFLOAT3 p[3];
						for (uint32_t k = 0; k < 3u; ++k) {
							const XMFLOAT3 local = page.Position(meshlet, corners[k]);
							p[k] = place(local.x, local.y, local.z);
						}
						for (uint32_t k = 0; k < 3u; ++k) {
							Key a = KeyOf(p[k]), b = KeyOf(p[(k + 1u) % 3u]);
							if (b < a) std::swap(a, b);
							++edges[{ a, b }];
						}
						// The surface cells the triangle covers, by their centres.
						const float x0 = std::min({ p[0].x, p[1].x, p[2].x }), x1 = std::max({ p[0].x, p[1].x, p[2].x });
						const float z0 = std::min({ p[0].z, p[1].z, p[2].z }), z1 = std::max({ p[0].z, p[1].z, p[2].z });
						const float area = (p[1].x - p[0].x) * (p[2].z - p[0].z) - (p[2].x - p[0].x) * (p[1].z - p[0].z);
						for (float x = (std::floor(x0 / kSurfaceCell) + 0.5f) * kSurfaceCell; x < x1; x += kSurfaceCell) {
							for (float z = (std::floor(z0 / kSurfaceCell) + 0.5f) * kSurfaceCell; z < z1; z += kSurfaceCell) {
								bool inside = area != 0.0f;
								for (uint32_t k = 0; k < 3u && inside; ++k) {
									const XMFLOAT3 &u = p[k], &v = p[(k + 1u) % 3u];
									inside = ((v.x - u.x) * (z - u.z) - (x - u.x) * (v.z - u.z)) * area >= 0.0f;
								}
								if (inside) surface.insert(SurfaceCell(x, z));
							}
						}
					}
				});
			}
		}
		if (!merged) return;
		for (const auto& [group, portal] : view.GroupPortals()) {
			if (!wanted[group]) continue;
			++cost.openedPortals;
			const ClusterLODAssemblyInstance instance = view.Portals()[portal];
			if (instance.stackDepth + 1u < m_parts.size()) self(m_parts[instance.stackDepth + 1u], view.Transforms()[instance.transformIndex], false, self);
		}
	};
	ClusterLODAssemblyTransform identity{};
	identity.row0 = { 1, 0, 0, 0 };
	identity.row1 = { 0, 1, 0, 0 };
	identity.row2 = { 0, 0, 1, 0 };
	measure(m_parts[0], identity, !m_parts[0].mesh->Part().ExternalParts().empty(), measure);

	for (const auto& [edge, count] : edges) {
		if (count != 1u) continue;
		const auto point = [](const Key& k) { return XMFLOAT3(std::bit_cast<float>(k[0]), std::bit_cast<float>(k[1]), std::bit_cast<float>(k[2])); };
		const XMFLOAT3 a = point(edge.first), b = point(edge.second);
		const float x = 0.5f * (a.x + b.x), z = 0.5f * (a.z + b.z);
		// Surface all around: not the edge of the world, or of a hole in it.
		bool inside = true;
		for (int dz = -2; dz <= 2 && inside; ++dz) {
			for (int dx = -2; dx <= 2 && inside; ++dx) inside = surface.contains(SurfaceCell(x + static_cast<float>(dx) * kSurfaceCell, z + static_cast<float>(dz) * kSurfaceCell));
		}
		if (!inside) continue;
		++cost.openEdges;
		cost.openEdgeLength += std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
		if (cost.openEdgeSamples.size() < 4u) cost.openEdgeSamples.push_back(XMFLOAT3(x, 0.5f * (a.y + b.y), z));
	}
	return cost;
}

}
