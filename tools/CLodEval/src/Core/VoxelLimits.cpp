#include "Core/VoxelLimits.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <thread>
#include <unordered_map>
#include <unordered_set>


namespace org::clod::eval {
using DirectX::XMFLOAT3;
using DirectX::XMFLOAT4;

namespace {
	XMFLOAT3 operator-(const XMFLOAT3& a, const XMFLOAT3& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
	XMFLOAT3 operator+(const XMFLOAT3& a, const XMFLOAT3& b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
	XMFLOAT3 operator*(const XMFLOAT3& a, float s) { return { a.x * s, a.y * s, a.z * s }; }
	float Dot(const XMFLOAT3& a, const XMFLOAT3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
	XMFLOAT3 Cross(const XMFLOAT3& a, const XMFLOAT3& b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
	XMFLOAT3 Unit(const XMFLOAT3& a) { return a * (1.0f / std::sqrt(Dot(a, a))); }
	XMFLOAT3 Times(const std::array<XMFLOAT3, 3>& rows, const XMFLOAT3& v) { return { Dot(rows[0], v), Dot(rows[1], v), Dot(rows[2], v) }; }

	std::array<XMFLOAT3, 3> Inverse(const std::array<XMFLOAT3, 3>& m)
	{
		const XMFLOAT3 a = Cross(m[1], m[2]), b = Cross(m[2], m[0]), c = Cross(m[0], m[1]);
		const float s = 1.0f / Dot(m[0], a);
		return { XMFLOAT3(a.x * s, b.x * s, c.x * s), XMFLOAT3(a.y * s, b.y * s, c.y * s), XMFLOAT3(a.z * s, b.z * s, c.z * s) };
	}

	template <typename Work> void InParallel(size_t count, const Work& work)
	{
		std::atomic<size_t> next{ 0 };
		std::vector<std::jthread> threads;
		for (uint32_t t = 0; t < std::max(std::thread::hardware_concurrency(), 1u); ++t) {
			threads.emplace_back([&] {
				for (size_t i = next++; i < count; i = next++) work(i);
			});
		}
	}

	uint64_t CellKey(int64_t x, int64_t y, int64_t z)
	{
		const auto part = [](int64_t v) { return static_cast<uint64_t>(v + (1 << 20)) & 0x1FFFFFu; };
		return part(x) | part(y) << 21u | part(z) << 42u;
	}
	int64_t CellAt(float v, float width) { return static_cast<int64_t>(std::floor(v / width)); }
}

VoxelCuts::VoxelCuts(const CachedMesh& root)
{
	const auto external = root.Part().ExternalParts();
	m_parts.resize(1u + external.size());
	m_parts[0].mesh = &root;
	const std::filesystem::path tree = root.MetadataPath().parent_path().parent_path().parent_path();
	std::vector<std::string> errors(m_parts.size());
	InParallel(m_parts.size(), [&](size_t i) {
		Opened& part = m_parts[i];
		if (i > 0) {
			const ClusterLODExternalPart& name = external[i - 1u];
			part.owned = CachedMesh::Open(tree / CLodCache::RelativeMetadataPath({ name.sourceIdentifier, name.primPath, name.subsetName }, name.buildConfigHash), errors[i]);
			part.mesh = part.owned.get();
		}
		if (part.mesh) Read(part);
	});
	for (std::string& error : errors) {
		if (!error.empty()) m_problems.push_back(std::move(error));
	}
	m_parts[0].placements = 1u;
	for (const auto& [group, portal] : root.Part().GroupPortals()) {
		const ClusterLODAssemblyInstance instance = root.Part().Portals()[portal];
		if ((ClusterLODGroupBranches(root.Part().Groups()[group].flags) & CLOD_BRANCH_VOXEL) != 0u && instance.stackDepth + 1u < m_parts.size()) ++m_parts[instance.stackDepth + 1u].placements;
	}
}

void VoxelCuts::Read(Opened& part)
{
	const CLodPartView view = part.mesh->Part();
	part.segmentClusters.assign(view.Segments().size(), {});
	part.segmentTriangles.assign(view.Segments().size(), 0u);
	part.parentWidth.assign(view.Groups().size(), 0.0f);
	for (uint32_t g = 0; g < view.Groups().size(); ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		if ((ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_VOXEL) == 0u) continue;
		const bool voxels = (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			const ClusterLODGroupSegment segment = view.Segments()[s];
			if (!voxels) {
				part.mesh->VisitSegmentMeshlets(g, segment, [&](const CLodCache::TrianglePage&, const CLodCache::TriangleMeshlet& meshlet) { part.segmentTriangles[s] += meshlet.triangleCount; });
				continue;
			}
			uint32_t meshPage = 0;
			CLodCache::VoxelPage page;
			if (segment.meshletCount == 0u || !CLodCache::ResolveSegmentMeshPage(part.mesh->Prebuilt(), g, segment, meshPage) ||
				!CLodCache::VoxelPage::Parse(part.mesh->Page(meshPage), page)) continue;
			part.segmentClusters[s] = { static_cast<uint32_t>(part.clusters.size()), segment.meshletCount };
			for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
				const CLodVoxelClusterRecord record = page.Cluster(c);
				const XMFLOAT4 origin = record.aabbMinAndVoxelWidth;
				Cluster cluster{ .firstVoxel = static_cast<uint32_t>(part.centers.size()), .cubes = record.cubeCount, .width = origin.w };
				part.firstCube.push_back(static_cast<uint32_t>(part.cubes.size()));
				for (uint32_t i = 0; i < record.cubeCount; ++i) {
					const CLodVoxelCubeRecord cube = page.Cube(record.firstCube + i);
					const auto side = [&](float from, uint32_t shift, uint32_t boundShift, uint32_t end) {
						return from + static_cast<float>((cube.cubeCoord >> shift & 0x3FFu) * 4u + (cube.activeBounds >> boundShift & 3u) + end) * origin.w;
					};
					part.cubes.push_back({ { side(origin.x, 0u, 0u, 0u), side(origin.y, 10u, 2u, 0u), side(origin.z, 20u, 4u, 0u) },
						{ side(origin.x, 0u, 6u, 1u), side(origin.y, 10u, 8u, 1u), side(origin.z, 20u, 10u, 1u) }, 0u, static_cast<uint32_t>(part.centers.size()) });
					for (uint64_t mask = cube.occupancyMask; mask != 0u; mask &= mask - 1u) {
						const uint32_t cell = static_cast<uint32_t>(std::countr_zero(mask));
						const auto at = [&](float from, uint32_t shift, uint32_t cellShift) {
							return from + (static_cast<float>((cube.cubeCoord >> shift & 0x3FFu) * 4u + (cell >> cellShift & 3u)) + 0.5f) * origin.w;
						};
						part.bones.push_back(cube.dominantBoneIndex);
						part.centers.push_back({ at(origin.x, 0u, 0u), at(origin.y, 10u, 2u), at(origin.z, 20u, 4u) });
					}
				}
				cluster.voxels = static_cast<uint32_t>(part.centers.size()) - cluster.firstVoxel;
				part.clusters.push_back(cluster);
				if (segment.refinedGroup >= 0) {
					float& width = part.parentWidth[static_cast<uint32_t>(segment.refinedGroup)];
					width = std::max(width, cluster.width);
				}
			}
		}
	}
	part.firstCube.push_back(static_cast<uint32_t>(part.cubes.size()));
	part.nodeOf.resize(view.Groups().size());
	for (uint32_t g = 0; g < part.nodeOf.size(); ++g) part.nodeOf[g] = g != 0u && view.Groups()[g].parentGroupId == static_cast<int32_t>(g - 1u) ? part.nodeOf[g - 1u] : g;
	// Clusters refine into the last of the groups that hold a set.
	for (size_t g = part.parentWidth.size(); g-- > 1u;) {
		if (part.parentWidth[g - 1u] == 0.0f && view.Groups()[static_cast<uint32_t>(g)].parentGroupId == static_cast<int32_t>(g - 1u)) part.parentWidth[g - 1u] = part.parentWidth[g];
	}
}

DrawnVoxels VoxelCuts::Draw(const XMFLOAT3& eye, float pixelWorld, float threshold, Rule rule) const
{
	DrawnVoxels out;
	struct Above { float parentWidth = 0.0f, error = std::numeric_limits<float>::max(); XMFLOAT4 sphere{}; };
	const auto draw = [&](uint32_t partIndex, const ClusterLODAssemblyTransform& t, const Above& above, uint32_t placement, uint32_t transform, const auto& self) -> void {
		const Opened& part = m_parts[partIndex];
		if (!part.mesh) return;
		const CLodPartView view = part.mesh->Part();
		const std::array<XMFLOAT3, 3> linear{ XMFLOAT3(t.row0.x, t.row0.y, t.row0.z), XMFLOAT3(t.row1.x, t.row1.y, t.row1.z), XMFLOAT3(t.row2.x, t.row2.y, t.row2.z) };
		const XMFLOAT3 moved(t.row0.w, t.row1.w, t.row2.w);
		const float scale = std::sqrt(std::max({ t.row0.x * t.row0.x + t.row1.x * t.row1.x + t.row2.x * t.row2.x, t.row0.y * t.row0.y + t.row1.y * t.row1.y + t.row2.y * t.row2.y,
			t.row0.z * t.row0.z + t.row1.z * t.row1.z + t.row2.z * t.row2.z }));
		const auto boundsOf = [&](uint32_t g) {
			const ClusterLODGroup group = view.Groups()[g];
			return group.branchGroupId >= 0 ? view.Groups()[static_cast<uint32_t>(group.branchGroupId)].bounds : group.bounds;
		};
		const auto worldSphere = [&](const clodBounds& b) {
			const XMFLOAT3 c = Times(linear, { b.center[0], b.center[1], b.center[2] }) + moved;
			return XMFLOAT4(c.x, c.y, c.z, b.radius * scale);
		};
		std::vector<uint8_t> wanted(view.Groups().size());
		for (uint32_t g = 0; g < wanted.size(); ++g) {
			if ((ClusterLODGroupBranches(view.Groups()[g].flags) & CLOD_BRANCH_VOXEL) == 0u) continue;
			const clodBounds b = boundsOf(g);
			const XMFLOAT4 s = worldSphere(b);
			const XMFLOAT3 to = XMFLOAT3(s.x, s.y, s.z) - eye;
			const float distance = std::max(std::sqrt(Dot(to, to)) - s.w, 1.0f);
			const bool hasWidth = rule == Rule::Width && part.parentWidth[g] > 0.0f;
			wanted[g] = (hasWidth ? part.parentWidth[g] : b.error) * scale > threshold * pixelWorld * distance;
		}
		const std::array<XMFLOAT3, 3> toLocal = Inverse(linear);
		const CLodPartView root = m_parts[0].mesh->Part();
		const uint32_t base = partIndex != 0u && transform < root.TransformMaterialBases().size() ? root.TransformMaterialBases()[transform] : 0u;
		const auto jointOf = [&](uint32_t bone) {
			if (partIndex == 0u || bone == CLOD_VOXEL_STATIC_BONE_INDEX || transform >= root.BoneRemaps().size()) return bone;
			const ClusterLODAssemblyBoneRemap remap = root.BoneRemaps()[transform];
			return remap.remapIndexCount == 0u ? bone : (bone & 0xFFFFu) < remap.remapIndexCount ? root.BoneRemapIndices()[remap.remapIndexBase + (bone & 0xFFFFu)] : UINT32_MAX - 1u;
		};
		for (uint32_t g = 0; g < wanted.size(); ++g) {
			if (!wanted[g]) continue;
			const ClusterLODGroup group = view.Groups()[g];
			const clodBounds b = boundsOf(g);
			const bool top = b.error * scale > 1.0e18f;
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				const ClusterLODGroupSegment segment = view.Segments()[s];
				if (segment.refinedGroup >= 0 && wanted[static_cast<uint32_t>(segment.refinedGroup)]) continue;
				out.triangles += part.segmentTriangles[s];
				for (uint32_t c = part.segmentClusters[s][0]; c < part.segmentClusters[s][0] + part.segmentClusters[s][1]; ++c) {
					const Cluster& cluster = part.clusters[c];
					DrawnVoxelCluster drawn{ .toWorld = linear, .toLocal = toLocal, .halfWidth = 0.5f * cluster.width, .width = cluster.width * scale, .moved = moved, .cubes = cluster.cubes, .part = partIndex,
						.placement = placement, .node = part.nodeOf[g], .refined = segment.refinedGroup >= 0 ? part.nodeOf[static_cast<uint32_t>(segment.refinedGroup)] : UINT32_MAX,
						.palette = base + (group.flags >> CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT), .slot = group.flags >> CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT, .depth = static_cast<uint32_t>(std::max(group.depth, 0)), .top = top };
					drawn.parentWidth = top ? above.parentWidth : part.parentWidth[g] * scale;
					drawn.error = top ? above.error : b.error * scale;
					drawn.sphere = top ? above.sphere : worldSphere(b);
					for (uint32_t i = part.firstCube[c]; i < part.firstCube[c + 1u]; ++i) {
						DrawnVoxelCube cube = part.cubes[i];
						cube.cluster = static_cast<uint32_t>(out.clusters.size());
						cube.firstVoxel += static_cast<uint32_t>(out.centers.size()) - cluster.firstVoxel;
						out.cubes.push_back(cube);
					}
					for (uint32_t v = cluster.firstVoxel; v < cluster.firstVoxel + cluster.voxels; ++v) {
						out.bones.push_back(jointOf(part.bones[v]));
						out.centers.push_back(Times(linear, part.centers[v]) + moved);
						out.clusterOf.push_back(static_cast<uint32_t>(out.clusters.size()));
					}
					out.clusters.push_back(drawn);
				}
			}
		}
		if (partIndex != 0u) return;
		for (const auto& [group, portal] : view.GroupPortals()) {
			if (!wanted[group]) continue;
			const ClusterLODAssemblyInstance instance = view.Portals()[portal];
			if (instance.stackDepth + 1u >= m_parts.size()) continue;
			++out.openedPortals;
			const clodBounds b = boundsOf(group);
			self(instance.stackDepth + 1u, view.Transforms()[instance.transformIndex], Above{ part.parentWidth[group] * scale, b.error * scale, worldSphere(b) }, portal + 1u, instance.transformIndex, self);
		}
	};
	ClusterLODAssemblyTransform identity{};
	identity.row0 = { 1, 0, 0, 0 };
	identity.row1 = { 0, 1, 0, 0 };
	identity.row2 = { 0, 0, 1, 0 };
	draw(0u, identity, {}, 0u, UINT32_MAX, draw);
	return out;
}

void VoxelCuts::VisitTriangles(const std::function<void(std::span<const XMFLOAT3>)>& visit) const
{
	std::vector<std::vector<XMFLOAT3>> finest(m_parts.size());
	InParallel(m_parts.size(), [&](size_t p) {
		if (!m_parts[p].mesh || p == 0u) return;
		const CLodPartView view = m_parts[p].mesh->Part();
		for (uint32_t g = 0; g < view.Groups().size(); ++g) {
			const ClusterLODGroup group = view.Groups()[g];
			if ((ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_TRIANGLE) == 0u || (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) continue;
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				if (view.Segments()[s].refinedGroup >= 0) continue;
				m_parts[p].mesh->VisitSegmentMeshlets(g, view.Segments()[s], [&](const CLodCache::TrianglePage& page, const CLodCache::TriangleMeshlet& meshlet) {
					for (uint32_t t = 0; t < meshlet.triangleCount; ++t) {
						for (const uint8_t corner : page.Triangle(meshlet, t)) finest[p].push_back(page.Position(meshlet, corner));
					}
				});
			}
		}
	});
	const CLodPartView root = m_parts[0].mesh->Part();
	std::vector<ClusterLODAssemblyInstance> placed;
	for (const auto& [group, portal] : root.GroupPortals()) {
		const ClusterLODAssemblyInstance instance = root.Portals()[portal];
		if ((ClusterLODGroupBranches(root.Groups()[group].flags) & CLOD_BRANCH_VOXEL) != 0u && instance.stackDepth + 1u < m_parts.size()) placed.push_back(instance);
	}
	InParallel(placed.size(), [&](size_t i) {
		const ClusterLODAssemblyTransform t = root.Transforms()[placed[i].transformIndex];
		const std::array<XMFLOAT3, 3> linear{ XMFLOAT3(t.row0.x, t.row0.y, t.row0.z), XMFLOAT3(t.row1.x, t.row1.y, t.row1.z), XMFLOAT3(t.row2.x, t.row2.y, t.row2.z) };
		const XMFLOAT3 moved(t.row0.w, t.row1.w, t.row2.w);
		std::vector<XMFLOAT3> corners(finest[placed[i].stackDepth + 1u]);
		for (XMFLOAT3& corner : corners) corner = Times(linear, corner) + moved;
		visit(corners);
	});
}

std::string VoxelCuts::PartName(uint32_t part) const
{
	if (part == 0u) return "merged nodes";
	const auto external = m_parts[0].mesh->Part().ExternalParts();
	const std::string& path = external[part - 1u].primPath;
	return std::format("part {} {}", part, path.substr(path.size() > 40u ? path.size() - 40u : 0u));
}

XMFLOAT4 VoxelCuts::Sphere() const
{
	const CLodPartView view = m_parts[0].mesh->Part();
	return view.Nodes()[view.TopNode()].traversalMetric.cullingSphere;
}

std::string VoxelCuts::FormatLevels() const
{
	std::string text;
	for (uint32_t p = 0; p < m_parts.size(); ++p) {
		const Opened& part = m_parts[p];
		if (!part.mesh) continue;
		const CLodPartView view = part.mesh->Part();
		struct Level { uint64_t groups = 0, clusters = 0, cubes = 0, voxels = 0, triangles = 0; double width = 0.0; std::vector<uint32_t> ids; };
		std::map<uint32_t, Level> levels;
		for (uint32_t g = 0; g < view.Groups().size(); ++g) {
			const ClusterLODGroup group = view.Groups()[g];
			if ((ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_VOXEL) == 0u || group.segmentCount == 0u) continue;
			Level& level = levels[static_cast<uint32_t>(std::max(group.depth, 0))];
			++level.groups;
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				level.triangles += part.segmentTriangles[s];
				for (uint32_t c = part.segmentClusters[s][0]; c < part.segmentClusters[s][0] + part.segmentClusters[s][1]; ++c) {
					const Cluster& cluster = part.clusters[c];
					++level.clusters, level.cubes += cluster.cubes, level.voxels += cluster.voxels, level.width += static_cast<double>(cluster.width) * cluster.voxels;
					level.ids.push_back(c);
				}
			}
		}
		text += std::format("{}: {} placements\n  level  groups clusters     cubes    voxels triangles   width | of the level below: width voxels cubes clusters | its voxels' cells in this grid\n", PartName(p), part.placements);
		const Level* below = nullptr;
		for (auto& [depth, level] : levels) {
			level.width /= static_cast<double>(std::max<uint64_t>(level.voxels, 1u));
			const auto over = [](double a, double b) { return b > 0.0 ? a / b : 0.0; };
			text += std::format("  {:5} {:7} {:8} {:9} {:9} {:9} {:7.4f}", depth, level.groups, level.clusters, level.cubes, level.voxels, level.triangles, level.width);
			if (below && below->voxels != 0u && level.voxels != 0u) {
				std::unordered_set<uint64_t> cells;
				const float width = static_cast<float>(level.width);
				for (const uint32_t c : below->ids) {
					for (uint32_t v = part.clusters[c].firstVoxel; v < part.clusters[c].firstVoxel + part.clusters[c].voxels; ++v) {
						const XMFLOAT3 at = part.centers[v];
						cells.insert(CellKey(CellAt(at.x, width), CellAt(at.y, width), CellAt(at.z, width)));
					}
				}
				text += std::format(" | {:.2f} {:.2f} {:.2f} {:.2f} | {}", over(level.width, below->width), over(static_cast<double>(level.voxels), static_cast<double>(below->voxels)),
					over(static_cast<double>(level.cubes), static_cast<double>(below->cubes)), over(static_cast<double>(level.clusters), static_cast<double>(below->clusters)), cells.size());
			}
			text += '\n';
			below = &level;
		}
	}
	return text;
}

VoxelCoverage DrawVoxels(const DrawnVoxels& voxels, const VoxelView& view, std::vector<uint8_t>& seen)
{
	seen.resize(voxels.centers.size());
	VoxelCoverage result;
	if (voxels.centers.empty()) return result;
	const XMFLOAT3 forward = Unit(view.forward);
	const XMFLOAT3 right = Unit(Cross(std::abs(forward.y) > 0.9f ? XMFLOAT3(1, 0, 0) : XMFLOAT3(0, 1, 0), forward)), up = Cross(forward, right);
	struct Place { float x, y, reach; };
	const auto project = [&](size_t v) {
		const XMFLOAT3 to = voxels.centers[v] - view.eye;
		const float reach = voxels.clusters[voxels.clusterOf[v]].width * 0.8661f, depth = Dot(to, forward);
		const float pixel = view.orthographic ? view.pixel : view.pixel * std::max(depth - reach, 1e-3f);
		// In perspective the reach is that of the sphere's nearest side, plus what the change of depth moves its rim.
		const float x = Dot(to, right), y = Dot(to, up);
		if (view.orthographic) return Place{ x / pixel, y / pixel, reach / pixel };
		const float centre = view.pixel * std::max(depth, 1e-3f), aside = std::max(std::abs(x), std::abs(y));
		return Place{ x / centre, y / centre, reach / pixel + aside * (1.0f / pixel - 1.0f / centre) };
	};
	float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
	for (size_t v = 0; v < voxels.centers.size(); ++v) {
		const Place p = project(v);
		x0 = std::min(x0, p.x - p.reach), x1 = std::max(x1, p.x + p.reach), y0 = std::min(y0, p.y - p.reach), y1 = std::max(y1, p.y + p.reach);
	}
	const auto left = static_cast<int64_t>(std::floor(x0)), bottom = static_cast<int64_t>(std::floor(y0));
	const auto columns = static_cast<int64_t>(std::ceil(x1)) - left + 1, rows = static_cast<int64_t>(std::ceil(y1)) - bottom + 1;
	std::vector<float> nearest(static_cast<size_t>(columns * rows), std::numeric_limits<float>::max());
	std::vector<uint32_t> who(nearest.size(), UINT32_MAX);
	for (size_t v = 0; v < voxels.centers.size(); ++v) {
		const Place p = project(v);
		const DrawnVoxelCluster& cluster = voxels.clusters[voxels.clusterOf[v]];
		const auto firstX = static_cast<int64_t>(std::ceil(p.x - p.reach - 0.5f)), lastX = static_cast<int64_t>(std::floor(p.x + p.reach - 0.5f));
		const auto firstY = static_cast<int64_t>(std::ceil(p.y - p.reach - 0.5f)), lastY = static_cast<int64_t>(std::floor(p.y + p.reach - 0.5f));
		for (int64_t y = firstY; y <= lastY; ++y) {
			for (int64_t x = firstX; x <= lastX; ++x) {
				const XMFLOAT3 aside = right * ((static_cast<float>(x) + 0.5f) * view.pixel) + up * ((static_cast<float>(y) + 0.5f) * view.pixel);
				const XMFLOAT3 from = Times(cluster.toLocal, (view.orthographic ? view.eye + aside : view.eye) - voxels.centers[v]);
				const XMFLOAT3 along = Times(cluster.toLocal, view.orthographic ? forward : forward + aside);
				float enter = -std::numeric_limits<float>::max(), leave = std::numeric_limits<float>::max();
				const float o[3] = { from.x, from.y, from.z }, d[3] = { along.x, along.y, along.z };
				for (uint32_t a = 0; a < 3u; ++a) {
					if (std::abs(d[a]) < 1e-12f) {
						if (std::abs(o[a]) > cluster.halfWidth) enter = std::numeric_limits<float>::max();
						continue;
					}
					const float t0 = (-cluster.halfWidth - o[a]) / d[a], t1 = (cluster.halfWidth - o[a]) / d[a];
					enter = std::max(enter, std::min(t0, t1)), leave = std::min(leave, std::max(t0, t1));
				}
				if (enter > leave) continue;
				++result.samples;
				const size_t at = static_cast<size_t>((y - bottom) * columns + (x - left));
				if (enter < nearest[at]) nearest[at] = enter, who[at] = static_cast<uint32_t>(v);
			}
		}
	}
	std::vector<uint8_t> here(voxels.centers.size());
	for (const uint32_t v : who) {
		if (v == UINT32_MAX) continue;
		++result.pixels;
		result.visible += here[v] ? 0u : 1u;
		here[v] = seen[v] = 1u;
	}
	return result;
}

std::vector<uint8_t> SeenFromAround(const DrawnVoxels& voxels, float pixel, uint32_t count)
{
	XMFLOAT3 low(1e30f, 1e30f, 1e30f), high(-1e30f, -1e30f, -1e30f);
	for (const XMFLOAT3& c : voxels.centers) {
		low = { std::min(low.x, c.x), std::min(low.y, c.y), std::min(low.z, c.z) };
		high = { std::max(high.x, c.x), std::max(high.y, c.y), std::max(high.z, c.z) };
	}
	std::vector<std::vector<uint8_t>> seen(count);
	InParallel(count, [&](size_t i) {
		const float y = 1.0f - (2.0f * static_cast<float>(i) + 1.0f) / static_cast<float>(count), ring = std::sqrt(1.0f - y * y);
		const float turn = static_cast<float>(i) * std::numbers::pi_v<float> * (3.0f - std::sqrt(5.0f));
		DrawVoxels(voxels, { .eye = (low + high) * 0.5f, .forward = { ring * std::cos(turn), y, ring * std::sin(turn) }, .pixel = pixel, .orthographic = true }, seen[i]);
	});
	std::vector<uint8_t> any(voxels.centers.size());
	for (const std::vector<uint8_t>& one : seen) {
		for (size_t v = 0; v < any.size(); ++v) any[v] |= one[v];
	}
	return any;
}

DrawnVoxels CellsOf(const DrawnVoxels& voxels, float width, std::vector<uint32_t>* voxelsOf, std::vector<uint32_t>* clustersOf)
{
	DrawnVoxels cells;
	const std::array<XMFLOAT3, 3> identity{ XMFLOAT3(1, 0, 0), XMFLOAT3(0, 1, 0), XMFLOAT3(0, 0, 1) };
	cells.clusters.push_back({ .toWorld = identity, .toLocal = identity, .halfWidth = 0.5f * width, .width = width });
	std::unordered_map<uint64_t, uint32_t> known;
	std::vector<uint32_t> last, count, clusters; // by cell; voxels of a cluster are in a row
	const auto cellAt = [&](const XMFLOAT3& at) {
		const int64_t x = CellAt(at.x, width), y = CellAt(at.y, width), z = CellAt(at.z, width);
		const auto [found, added] = known.try_emplace(CellKey(x, y, z), static_cast<uint32_t>(cells.centers.size()));
		if (added) {
			cells.centers.push_back({ (static_cast<float>(x) + 0.5f) * width, (static_cast<float>(y) + 0.5f) * width, (static_cast<float>(z) + 0.5f) * width });
			cells.clusterOf.push_back(0u);
			last.push_back(UINT32_MAX), count.push_back(0u), clusters.push_back(0u);
		}
		return found->second;
	};
	for (size_t v = 0; v < voxels.centers.size(); ++v) {
		const uint32_t cluster = voxels.clusterOf[v];
		const DrawnVoxelCluster& of = voxels.clusters[cluster];
		const uint32_t cell = cellAt(voxels.centers[v]);
		++count[cell];
		if (last[cell] != cluster) ++clusters[cell], last[cell] = cluster;
		// A box wider than a cell reaches more of them: by points no further apart than a cell.
		const auto steps = static_cast<int32_t>(std::ceil(of.width / width - 0.01f));
		for (int32_t i = 0; steps > 1 && i < steps * steps * steps; ++i) {
			const auto at = [&](int32_t k) { return ((static_cast<float>(k) + 0.5f) / static_cast<float>(steps) * 2.0f - 1.0f) * of.halfWidth; };
			cellAt(voxels.centers[v] + Times(of.toWorld, { at(i % steps), at(i / steps % steps), at(i / steps / steps) }));
		}
	}
	if (voxelsOf) *voxelsOf = std::move(count);
	if (clustersOf) *clustersOf = std::move(clusters);
	return cells;
}

namespace {
	uint64_t Mixed(uint64_t h, uint64_t v)
	{
		h = (h ^ v) * 0x9E3779B97F4A7C15ull;
		return h ^ h >> 29u;
	}

	struct Axes { XMFLOAT3 forward, right, up; };
	Axes AxesOf(const VoxelView& view)
	{
		const XMFLOAT3 forward = Unit(view.forward), right = Unit(Cross(std::abs(forward.y) > 0.9f ? XMFLOAT3(1, 0, 0) : XMFLOAT3(0, 1, 0), forward));
		return { forward, right, Cross(forward, right) };
	}
}

SplitCounts CountSplit(const DrawnVoxels& voxels, float width, uint32_t splits, std::span<const uint32_t> materials)
{
	std::vector<std::array<uint64_t, 3>> rows; // cluster, cube, cell
	rows.reserve(voxels.centers.size());
	for (size_t v = 0; v < voxels.centers.size(); ++v) {
		const DrawnVoxelCluster& c = voxels.clusters[voxels.clusterOf[v]];
		float grid = width;
		uint64_t cluster = 1u;
		if (width == 0.0f) {
			const auto step = static_cast<int64_t>(std::lround(std::log2(c.width) * 4.0f));
			grid = std::exp2(static_cast<float>(step) * 0.25f);
			cluster = Mixed(cluster, static_cast<uint64_t>(step + 1000));
		}
		const uint64_t placed = uint64_t{ c.placement } << 32u;
		if (splits & kSplitRefined) cluster = Mixed(Mixed(cluster, 1u), c.refined == UINT32_MAX ? placed | c.node | 0x80000000u : placed | c.refined);
		if (splits & kSplitNode) cluster = Mixed(Mixed(cluster, 2u), placed | c.node);
		if (splits & kSplitLevel) cluster = Mixed(Mixed(cluster, 3u), (c.placement != 0u ? 100u : 0u) + c.depth);
		if (splits & kSplitPlacement) cluster = Mixed(Mixed(cluster, 4u), c.placement);
		if (splits & kSplitMaterial) cluster = Mixed(Mixed(cluster, 5u), c.palette < materials.size() ? materials[c.palette] : c.palette);
		const auto add = [&](const XMFLOAT3& at) {
			const int64_t x = CellAt(at.x, grid), y = CellAt(at.y, grid), z = CellAt(at.z, grid);
			uint64_t cube = Mixed(cluster, CellKey(x >> 2, y >> 2, z >> 2));
			if (splits & kSplitBone) cube = Mixed(cube, voxels.bones[v]);
			rows.push_back({ cluster, cube, CellKey(x, y, z) });
		};
		add(voxels.centers[v]);
		const auto steps = width == 0.0f ? 1 : static_cast<int32_t>(std::ceil(c.width / width - 0.01f));
		for (int32_t i = 0; steps > 1 && i < steps * steps * steps; ++i) {
			const auto at = [&](int32_t k) { return ((static_cast<float>(k) + 0.5f) / static_cast<float>(steps) * 2.0f - 1.0f) * c.halfWidth; };
			add(voxels.centers[v] + Times(c.toWorld, { at(i % steps), at(i / steps % steps), at(i / steps / steps) }));
		}
	}
	std::ranges::sort(rows);
	SplitCounts out;
	uint64_t cubes = 0;
	for (size_t r = 0; r < rows.size(); ++r) {
		const bool cluster = r == 0u || rows[r][0] != rows[r - 1u][0], cube = cluster || rows[r][1] != rows[r - 1u][1];
		if (cluster) cubes = 0;
		out.voxels += cube || rows[r][2] != rows[r - 1u][2] ? 1u : 0u;
		if (!cube) continue;
		++out.cubes;
		if (cubes++ % CLOD_VOXEL_MAX_CUBES_PER_CLUSTER == 0u) ++out.clusters;
	}
	return out;
}

CubePixels CountCubePixels(const DrawnVoxels& voxels, const VoxelView& view, bool traced)
{
	const Axes axes = AxesOf(view);
	std::atomic<uint64_t> rectangle{ 0 }, covered{ 0 }, onScreen{ 0 }, voxelsOnScreen{ 0 };
	std::vector<uint8_t> clusterOnScreen(voxels.clusters.size());
	constexpr size_t kAtOnce = 1024;
	InParallel(voxels.cubes.size() / kAtOnce + 1u, [&](size_t block) {
		uint64_t rectangles = 0, hits = 0, cubes = 0, cells = 0;
		for (size_t i = block * kAtOnce; i < std::min((block + 1u) * kAtOnce, voxels.cubes.size()); ++i) {
			const DrawnVoxelCube& cube = voxels.cubes[i];
			const DrawnVoxelCluster& cluster = voxels.clusters[cube.cluster];
			const XMFLOAT3 middle = Times(cluster.toWorld, (cube.low + cube.high) * 0.5f) + cluster.moved - view.eye, extent = (cube.high - cube.low) * 0.5f;
			const auto reachAlong = [&](const XMFLOAT3& axis) {
				const auto edge = [&](float XMFLOAT3::* c) { return XMFLOAT3(cluster.toWorld[0].*c, cluster.toWorld[1].*c, cluster.toWorld[2].*c); };
				return extent.x * std::abs(Dot(edge(&XMFLOAT3::x), axis)) + extent.y * std::abs(Dot(edge(&XMFLOAT3::y), axis)) + extent.z * std::abs(Dot(edge(&XMFLOAT3::z), axis));
			};
			const float depth = Dot(middle, axes.forward), deep = reachAlong(axes.forward), nearInverse = 1.0f / std::max(depth - deep, 1e-20f), farInverse = 1.0f / std::max(depth + deep, 1e-20f);
			const auto range = [&](const XMFLOAT3& axis) {
				const float at = Dot(middle, axis), reach = reachAlong(axis);
				float low = at - reach, high = at + reach;
				if (!view.orthographic) low *= low < 0.0f ? nearInverse : farInverse, high *= high < 0.0f ? farInverse : nearInverse;
				return std::array<int64_t, 2>{ static_cast<int64_t>(std::ceil(low / view.pixel - (0.5f + 1.0f / 64.0f))), static_cast<int64_t>(std::floor(high / view.pixel - (0.5f - 1.0f / 64.0f))) };
			};
			std::array<int64_t, 2> x = range(axes.right), y = range(axes.up);
			const size_t last = i + 1u < voxels.cubes.size() ? voxels.cubes[i + 1u].firstVoxel : voxels.centers.size();
			if (view.halfWidth != 0) {
				if (depth + deep <= 0.0f || x[1] < -view.halfWidth || x[0] >= view.halfWidth || y[1] < -view.halfHeight || y[0] >= view.halfHeight) continue;
				x = { std::max(x[0], -view.halfWidth), std::min(x[1], view.halfWidth - 1) }, y = { std::max(y[0], -view.halfHeight), std::min(y[1], view.halfHeight - 1) };
			}
			++cubes, cells += last - cube.firstVoxel;
			std::atomic_ref(clusterOnScreen[cube.cluster]).store(1u, std::memory_order_relaxed);
			if (x[0] > x[1] || y[0] > y[1]) continue;
			rectangles += static_cast<uint64_t>((x[1] - x[0] + 1) * (y[1] - y[0] + 1));
			if (!traced) continue;
			for (int64_t row = y[0]; row <= y[1]; ++row) {
				for (int64_t column = x[0]; column <= x[1]; ++column) {
					const XMFLOAT3 aside = axes.right * ((static_cast<float>(column) + 0.5f) * view.pixel) + axes.up * ((static_cast<float>(row) + 0.5f) * view.pixel);
					const XMFLOAT3 along = Times(cluster.toLocal, view.orthographic ? axes.forward : axes.forward + aside);
					bool hit = false;
					for (size_t v = cube.firstVoxel; v < last && !hit; ++v) {
						const XMFLOAT3 from = Times(cluster.toLocal, (view.orthographic ? view.eye + aside : view.eye) - voxels.centers[v]);
						float enter = -1e30f, leave = 1e30f;
						for (float XMFLOAT3::* c : { &XMFLOAT3::x, &XMFLOAT3::y, &XMFLOAT3::z }) {
							const float slope = std::abs(along.*c) < 1e-12f ? 1e-12f : along.*c;
							const float t0 = (-cluster.halfWidth - from.*c) / slope, t1 = (cluster.halfWidth - from.*c) / slope;
							enter = std::max(enter, std::min(t0, t1)), leave = std::min(leave, std::max(t0, t1));
						}
						hit = enter <= leave;
					}
					hits += hit ? 1u : 0u;
				}
			}
		}
		rectangle += rectangles, covered += hits, onScreen += cubes, voxelsOnScreen += cells;
	});
	return { rectangle, covered, onScreen, static_cast<uint64_t>(std::ranges::count(clusterOnScreen, uint8_t{ 1 })), voxelsOnScreen };
}

Silhouette SilhouetteOf(const DrawnVoxels& voxels, const VoxelView& view, int64_t half)
{
	Silhouette out{ half, std::vector<uint8_t>(static_cast<size_t>(4 * half * half)) };
	const Axes axes = AxesOf(view);
	constexpr size_t kAtOnce = 1024;
	InParallel(voxels.centers.size() / kAtOnce + 1u, [&](size_t block) {
		for (size_t v = block * kAtOnce; v < std::min((block + 1u) * kAtOnce, voxels.centers.size()); ++v) {
			const DrawnVoxelCluster& cluster = voxels.clusters[voxels.clusterOf[v]];
			const XMFLOAT3 to = voxels.centers[v] - view.eye;
			// The outline of a box: the hull of its corners, here as the samples whose ray meets it.
			const float scale = view.pixel * (view.orthographic ? 1.0f : Dot(to, axes.forward)), x = Dot(to, axes.right) / scale, y = Dot(to, axes.up) / scale, reach = cluster.width * 0.9f / scale;
			for (int64_t row = std::max(static_cast<int64_t>(std::floor(y - reach)), -half); row <= std::min(static_cast<int64_t>(std::ceil(y + reach)), half - 1); ++row) {
				for (int64_t column = std::max(static_cast<int64_t>(std::floor(x - reach)), -half); column <= std::min(static_cast<int64_t>(std::ceil(x + reach)), half - 1); ++column) {
					uint8_t& covered = out.covered[static_cast<size_t>((row + half) * 2 * half + column + half)];
					if (std::atomic_ref(covered).load(std::memory_order_relaxed)) continue;
					const XMFLOAT3 aside = axes.right * ((static_cast<float>(column) + 0.5f) * view.pixel) + axes.up * ((static_cast<float>(row) + 0.5f) * view.pixel);
					const XMFLOAT3 along = Times(cluster.toLocal, view.orthographic ? axes.forward : axes.forward + aside), from = Times(cluster.toLocal, (view.orthographic ? aside : XMFLOAT3()) - to);
					float enter = -1e30f, leave = 1e30f;
					for (float XMFLOAT3::* c : { &XMFLOAT3::x, &XMFLOAT3::y, &XMFLOAT3::z }) {
						const float slope = std::abs(along.*c) < 1e-12f ? 1e-12f : along.*c;
						const float t0 = (-cluster.halfWidth - from.*c) / slope, t1 = (cluster.halfWidth - from.*c) / slope;
						enter = std::max(enter, std::min(t0, t1)), leave = std::min(leave, std::max(t0, t1));
					}
					if (enter <= leave) std::atomic_ref(covered).store(1u, std::memory_order_relaxed);
				}
			}
		}
	});
	return out;
}

Silhouette SilhouetteOf(const VoxelCuts& cuts, const VoxelView& view, int64_t half)
{
	Silhouette out{ half, std::vector<uint8_t>(static_cast<size_t>(4 * half * half)) };
	const Axes axes = AxesOf(view);
	cuts.VisitTriangles([&](std::span<const XMFLOAT3> corners) {
		for (size_t t = 0; t + 2u < corners.size(); t += 3u) {
			std::array<float, 3> x, y;
			for (size_t k = 0; k < 3u; ++k) {
				const XMFLOAT3 to = corners[t + k] - view.eye;
				const float scale = view.pixel * (view.orthographic ? 1.0f : Dot(to, axes.forward));
				x[k] = Dot(to, axes.right) / scale, y[k] = Dot(to, axes.up) / scale;
			}
			const auto firstX = std::max(static_cast<int64_t>(std::ceil(std::ranges::min(x) - 0.5f)), -half), lastX = std::min(static_cast<int64_t>(std::floor(std::ranges::max(x) - 0.5f)), half - 1);
			const auto firstY = std::max(static_cast<int64_t>(std::ceil(std::ranges::min(y) - 0.5f)), -half), lastY = std::min(static_cast<int64_t>(std::floor(std::ranges::max(y) - 0.5f)), half - 1);
			for (int64_t row = firstY; row <= lastY; ++row) {
				for (int64_t column = firstX; column <= lastX; ++column) {
					const float px = static_cast<float>(column) + 0.5f, py = static_cast<float>(row) + 0.5f;
					uint32_t above = 0, below = 0;
					for (size_t k = 0; k < 3u; ++k) {
						const size_t n = (k + 1u) % 3u;
						const float side = (x[n] - x[k]) * (py - y[k]) - (y[n] - y[k]) * (px - x[k]);
						above += side >= 0.0f ? 1u : 0u, below += side <= 0.0f ? 1u : 0u;
					}
					if (above == 3u || below == 3u) std::atomic_ref(out.covered[static_cast<size_t>((row + half) * 2 * half + column + half)]).store(1u, std::memory_order_relaxed);
				}
			}
		}
	});
	return out;
}

uint64_t BlocksOf(const DrawnVoxels& cells, float width, uint32_t side, const std::vector<uint8_t>& chosen)
{
	std::unordered_set<uint64_t> blocks;
	const float block = width * static_cast<float>(side);
	for (size_t c = 0; c < cells.centers.size(); ++c) {
		const XMFLOAT3 at = cells.centers[c];
		if (chosen.empty() || chosen[c]) blocks.insert(CellKey(CellAt(at.x, block), CellAt(at.y, block), CellAt(at.z, block)));
	}
	return blocks.size();
}

}
