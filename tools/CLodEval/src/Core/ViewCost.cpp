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
	using DirectX::XMFLOAT4;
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

void ViewCostMeasurer::CountContents(Opened& part)
{
	const CLodPartView view = part.mesh->Part();
	part.segmentTriangles.assign(view.Segments().size(), 0u);
	part.segmentCubes.assign(view.Segments().size(), 0u);
	part.segmentVoxels.assign(view.Segments().size(), 0u);
	for (uint32_t g = 0; g < view.Groups().size(); ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) {
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				const ClusterLODGroupSegment segment = view.Segments()[s];
				uint32_t meshPage = 0;
				CLodCache::VoxelPage page;
				if (segment.meshletCount == 0u || !CLodCache::ResolveSegmentMeshPage(part.mesh->Prebuilt(), g, segment, meshPage) ||
					!CLodCache::VoxelPage::Parse(part.mesh->Page(meshPage), page)) continue;
				for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
					const CLodVoxelClusterRecord cluster = page.Cluster(c);
					part.segmentCubes[s] += cluster.cubeCount;
					for (uint32_t i = 0; i < cluster.cubeCount; ++i) part.segmentVoxels[s] += static_cast<uint32_t>(std::popcount(page.Cube(cluster.firstCube + i).occupancyMask));
				}
			}
			continue;
		}
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			part.mesh->VisitSegmentMeshlets(g, view.Segments()[s], [&](const CLodCache::TrianglePage&, const CLodCache::TriangleMeshlet& meshlet) {
				part.segmentTriangles[s] += meshlet.triangleCount;
			});
		}
	}
}

void ViewCostMeasurer::ReadNodes(Opened& part)
{
	const CLodPartView view = part.mesh->Part();
	part.nodes.assign(view.Nodes().begin(), view.Nodes().end());
	part.nodeBranches.assign(part.nodes.size(), 0u);
	const auto read = [&](uint32_t n, const auto& self) -> uint8_t {
		const ClusterLODNodeRange range = part.nodes[n].range;
		if (range.kind != CLOD_NODE_INTERNAL) return part.nodeBranches[n] = static_cast<uint8_t>(ClusterLODGroupBranches(view.Groups()[range.ownerGroupId].flags));
		uint8_t below = 0u;
		for (uint32_t c = range.indexOrOffset; c <= range.indexOrOffset + range.countMinusOne; ++c) below |= self(c, self);
		return part.nodeBranches[n] = below;
	};
	read(view.TopNode(), read);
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
				if (part.mesh) {
					CountContents(part);
					ReadNodes(part);
				}
			}
		});
	}
	threads.clear();
	for (std::string& error : errors) {
		if (!error.empty()) m_problems.push_back(std::move(error));
	}
}

ViewCost ViewCostMeasurer::Measure(const XMFLOAT3& eye, float pixelWorld, float threshold, bool checkEdges, uint32_t branch) const
{
	ViewCost cost;
	std::unordered_map<std::pair<Key, Key>, uint32_t, EdgeHash> edges;
	std::unordered_set<uint64_t> surface;
	const auto measure = [&](const Opened& part, const ClusterLODAssemblyTransform& t, bool merged, uint32_t levelsAbove, const auto& self) -> void {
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
			const ClusterLODGroup group = view.Groups()[g];
			if ((ClusterLODGroupBranches(group.flags) & branch) == 0u) continue;
			const clodBounds b = branch == CLOD_BRANCH_VOXEL && group.branchGroupId >= 0 ? view.Groups()[static_cast<uint32_t>(group.branchGroupId)].bounds : group.bounds;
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
				cost.cubes += part.segmentCubes[s];
				cost.voxels += part.segmentVoxels[s];
				if (merged) cost.mergedTriangles += part.segmentTriangles[s], cost.mergedClusters += segment.meshletCount;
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
		const auto& nodes = part.nodes;
		uint32_t ownLevels = 0;
		const auto opens = [&](const ClusterLODNode& node) {
			const XMFLOAT4 s = node.traversalMetric.lodBoundingSphere;
			const XMFLOAT3 c = place(s.x, s.y, s.z);
			const float distance = std::max(std::sqrt((c.x - eye.x) * (c.x - eye.x) + (c.y - eye.y) * (c.y - eye.y) + (c.z - eye.z) * (c.z - eye.z)) - s.w * scale, 1.0f);
			const float error = std::max({ node.traversalMetric.maxQuadricError, node.traversalMetric.maxMeasuredGeometricError, node.traversalMetric.maxAppearanceError });
			return error * scale > threshold * pixelWorld * distance;
		};
		std::vector<std::pair<uint32_t, uint32_t>> open{ { view.TopNode(), levelsAbove + 1u } }; // node, level
		while (!open.empty()) {
			const auto [node, level] = open.back();
			const ClusterLODNodeRange range = nodes[node].range;
			open.pop_back();
			++cost.innerNodes;
			cost.nodeLevels = std::max(cost.nodeLevels, level);
			if (merged) ownLevels = std::max(ownLevels, level);
			cost.mergedInnerNodes += merged ? 1u : 0u;
			bool any = false;
			uint32_t listed = 0, hidden = 0;
			for (uint32_t c = range.indexOrOffset; c <= range.indexOrOffset + range.countMinusOne; ++c) {
				const ClusterLODNode child = nodes[c];
				++cost.looked;
				if (child.range.kind == CLOD_NODE_INTERNAL) {
					if ((part.nodeBranches[c] & branch) == 0u || !opens(child)) continue;
					open.push_back({ c, level + 1u });
				}
				else {
					if (!wanted[child.range.ownerGroupId]) continue;
					if (child.range.kind != CLOD_NODE_PORTAL) {
						++cost.leaves;
						const int32_t refined = ClusterLODLeafRefinedGroup(child.range);
						const bool replaced = refined >= 0 && wanted[static_cast<uint32_t>(refined)];
						cost.hiddenLeaves += replaced ? 1u : 0u;
						hidden += replaced ? 1u : 0u;
					}
				}
				++listed;
				any = true;
			}
			cost.emptyNodes += any ? 0u : 1u;
			cost.replacedNodes += listed != 0u && listed == hidden ? 1u : 0u;
		}
		if (!merged) return;
		for (const auto& [group, portal] : view.GroupPortals()) {
			if (!wanted[group]) continue;
			++cost.openedPortals;
			const ClusterLODAssemblyInstance instance = view.Portals()[portal];
			if (instance.stackDepth + 1u < m_parts.size()) self(m_parts[instance.stackDepth + 1u], view.Transforms()[instance.transformIndex], false, ownLevels, self);
		}
	};
	ClusterLODAssemblyTransform identity{};
	identity.row0 = { 1, 0, 0, 0 };
	identity.row1 = { 0, 1, 0, 0 };
	identity.row2 = { 0, 0, 1, 0 };
	measure(m_parts[0], identity, !m_parts[0].mesh->Part().ExternalParts().empty(), 0u, measure);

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
