#include "Core/RayCuts.h"

#include "VirtualGeometry/GeometryStorage/CLodCutGroups.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <thread>

namespace org::clod::eval {

namespace {
	using DirectX::XMFLOAT3;

	struct Model { // rows, for column vectors
		float m[3][4]{};
		XMFLOAT3 Place(const float p[3]) const
		{
			return { m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3], m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
				m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3] };
		}
		float Dot(int a, int b) const { return m[0][a] * m[0][b] + m[1][a] * m[1][b] + m[2][a] * m[2][b]; }
		float Scale() const { return std::sqrt(std::max({ Dot(0, 0), Dot(1, 1), Dot(2, 2) })); }
		// No vector gets longer than by this.
		float Reach() const
		{
			const float ab = std::abs(Dot(0, 1)), ac = std::abs(Dot(0, 2)), bc = std::abs(Dot(1, 2));
			return std::sqrt(std::max({ Dot(0, 0) + ab + ac, Dot(1, 1) + ab + bc, Dot(2, 2) + ac + bc }));
		}
	};
	Model Compose(const Model& outer, const Model& inner)
	{
		Model r;
		for (int i = 0; i < 3; ++i) {
			for (int j = 0; j < 4; ++j) r.m[i][j] = outer.m[i][0] * inner.m[0][j] + outer.m[i][1] * inner.m[1][j] + outer.m[i][2] * inner.m[2][j] + (j == 3 ? outer.m[i][3] : 0.0f);
		}
		return r;
	}

	// The rays' metric (clodTraversal.hlsli CLodRayGeometricError): the denominator alone.
	struct View {
		XMFLOAT3 eye, right, up, back;
		float projX = 1.0f, projY = 1.0f, zNear = 0.1f, threshold = 0.0f;

		static float Slack(float projection) { return std::max(1.5f * projection, std::sqrt(1.0f + projection * projection)); } // CLodRayViewSlack
		float Distance(const XMFLOAT3& p, float radius) const
		{
			const XMFLOAT3 d{ p.x - eye.x, p.y - eye.y, p.z - eye.z };
			const auto along = [&](const XMFLOAT3& axis) { return d.x * axis.x + d.y * axis.y + d.z * axis.z; };
			const float depth = -along(back);
			const bool inside = depth + radius > 0.0f && std::abs(along(right)) * projX <= depth + radius * Slack(projX) &&
				std::abs(along(up)) * projY <= depth + radius * Slack(projY);
			return inside ? std::max(depth - radius, zNear) : std::max(std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - radius, zNear) * 8.0f;
		}
		// The least and the largest that it can be for any sphere within this one; whole: all are within the view, or none is.
		void Range(const XMFLOAT3& p, float radius, float& least, float& most, bool& whole) const
		{
			const XMFLOAT3 d{ p.x - eye.x, p.y - eye.y, p.z - eye.z };
			const auto along = [&](const XMFLOAT3& axis) { return d.x * axis.x + d.y * axis.y + d.z * axis.z; };
			const float depth = -along(back), x = std::abs(along(right)) * projX, y = std::abs(along(up)) * projY;
			const float distance = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
			const bool inside = x <= depth - radius * std::sqrt(1.0f + projX * projX) && y <= depth - radius * std::sqrt(1.0f + projY * projY);
			const bool outside = depth + radius <= 0.0f || x > depth + radius * Slack(projX) || y > depth + radius * Slack(projY);
			least = (outside ? std::max(distance - radius, zNear) * 8.0f : std::max(depth - radius, zNear));
			most = (inside ? std::max(depth + radius, zNear) : std::max(distance + radius, zNear) * 8.0f);
			whole = inside || outside;
		}
	};
}

struct RayCutsMeasurer::Part {
	std::unique_ptr<CachedMesh> owned;
	const CachedMesh* mesh = nullptr;
	struct Group {
		float center[3], radius, error;
		bool rays = false; // in the triangles' branch
	};
	struct Segment {
		uint32_t group;
		int32_t refined;
		uint32_t clusters;
	};
	struct Node {
		float center[3], radius, error;
		uint32_t first, count;
		int32_t group; // -1: nodes below
	};
	std::vector<Group> groups;
	std::vector<Segment> segments;
	std::vector<Node> nodes;
	std::vector<uint32_t> groupsWithLeaves;
	struct Portal {
		uint32_t group, part;
		bool voxelsStandIn;
		Model place;
	};
	std::vector<Portal> portals;
	uint32_t top = 0;
	float sphere[4]{};
	std::vector<float> errors;
	std::vector<uint32_t> byError; // groups of the rays' branch
	size_t storedRows = 0; // of CLod::CutGroups
	bool storedRight = false;

	void Read()
	{
		const CLodPartView view = mesh->Part();
		const auto& all = view.Groups();
		groups.resize(all.size());
		float low[3] = { FLT_MAX, FLT_MAX, FLT_MAX }, high[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
		for (uint32_t g = 0; g < groups.size(); ++g) {
			const ClusterLODGroup group = all[g];
			Group& to = groups[g];
			std::copy_n(group.bounds.center, 3, to.center);
			to.radius = group.bounds.radius;
			to.error = group.bounds.error >= FLT_MAX * 0.5f ? 1.0e20f : group.bounds.error;
			to.rays = (ClusterLODGroupBranches(group.flags) & CLOD_BRANCH_TRIANGLE) != 0u;
			if (!to.rays) continue;
			errors.push_back(to.error);
			byError.push_back(g);
			for (int a = 0; a < 3; ++a) low[a] = std::min(low[a], to.center[a]), high[a] = std::max(high[a], to.center[a]);
			for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
				const ClusterLODGroupSegment segment = view.Segments()[s];
				if (segment.meshletCount != 0u) segments.push_back({ g, segment.refinedGroup, segment.meshletCount });
			}
		}
		for (int a = 0; a < 3; ++a) sphere[a] = (low[a] + high[a]) * 0.5f;
		for (const Group& g : groups) {
			if (!g.rays) continue;
			const float x = g.center[0] - sphere[0], y = g.center[1] - sphere[1], z = g.center[2] - sphere[2];
			sphere[3] = std::max(sphere[3], std::sqrt(x * x + y * y + z * z) + g.radius);
		}
		std::ranges::sort(errors);
		errors.erase(std::unique(errors.begin(), errors.end()), errors.end());
		std::ranges::stable_sort(byError, {}, [&](uint32_t g) { return groups[g].error; });
		// What the store writes for culling to ask has to be these groups.
		const CutGroups stored = CutGroups::Of(view, !view.GroupPortals().empty());
		storedRows = stored.groups.size();
		storedRight = stored.groups.size() <= byError.size() && (stored.groups.empty() || std::equal(stored.sphere.begin(), stored.sphere.end(), sphere));
		for (size_t i = 0; storedRight && i < storedRows; ++i) {
			const Group& g = groups[byError[byError.size() - storedRows + i]];
			const CLodCutGroup& row = stored.groups[i];
			storedRight = row.error == g.error && row.sphere[3] == g.radius && std::equal(g.center, g.center + 3, row.sphere);
		}
		top = view.TopNode();
		for (const ClusterLODNode node : view.Nodes()) {
			const auto& metric = node.traversalMetric;
			nodes.push_back({ { metric.lodBoundingSphere.x, metric.lodBoundingSphere.y, metric.lodBoundingSphere.z }, metric.lodBoundingSphere.w, metric.maxQuadricError,
				node.range.indexOrOffset, node.range.countMinusOne + 1u, node.range.kind == CLOD_NODE_INTERNAL ? -1 : static_cast<int32_t>(node.range.ownerGroupId) });
		}
		for (const auto& [group, portal] : view.GroupPortals()) {
			const ClusterLODAssemblyInstance instance = view.Portals()[portal];
			const ClusterLODAssemblyTransform t = view.Transforms()[instance.transformIndex];
			const int32_t above = all[group].parentGroupId;
			portals.push_back({ group, instance.stackDepth + 1u, above >= 0 && (all[static_cast<uint32_t>(above)].flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u,
				{ { { t.row0.x, t.row0.y, t.row0.z, t.row0.w }, { t.row1.x, t.row1.y, t.row1.z, t.row1.w }, { t.row2.x, t.row2.y, t.row2.z, t.row2.w } } } });
		}
	}

	struct Cut {
		uint64_t hash = 0, clusters = 0, unreached = 0;
		std::vector<uint8_t> wanted;
	};
	void Walk(const Model& model, const View& view, Cut& cut) const
	{
		const float scale = model.Scale();
		const auto above = [&](const float center[3], float radius, float error) { return error * scale / view.Distance(model.Place(center), radius * scale) > view.threshold; };
		cut.wanted.assign(groups.size(), 0u);
		cut.hash = 0x9E3779B97F4A7C15ull, cut.clusters = cut.unreached = 0;
		for (uint32_t g = 0; g < groups.size(); ++g) {
			cut.wanted[g] = groups[g].rays && above(groups[g].center, groups[g].radius, groups[g].error);
			cut.hash = (cut.hash ^ cut.wanted[g]) * 0xBF58476D1CE4E5B9ull;
			cut.hash ^= cut.hash >> 31u;
		}
		for (const Segment& s : segments) {
			if (cut.wanted[s.group] && !(s.refined >= 0 && cut.wanted[static_cast<uint32_t>(s.refined)])) cut.clusters += s.clusters;
		}
		const auto look = [&](uint32_t n, bool open, const auto& self) -> void {
			const Node& node = nodes[n];
			if (node.group >= 0) {
				cut.unreached += !open && cut.wanted[static_cast<uint32_t>(node.group)];
				return;
			}
			if (n != top) open = open && above(node.center, node.radius, node.error);
			for (uint32_t c = node.first; c < node.first + node.count; ++c) self(c, open, self);
		};
		look(top, true, look);
	}
};

RayCutsMeasurer::RayCutsMeasurer(const CachedMesh& root)
{
	const auto external = root.Part().ExternalParts();
	const std::filesystem::path tree = root.MetadataPath().parent_path().parent_path().parent_path();
	m_parts.push_back(std::make_unique<Part>());
	m_parts[0]->mesh = &root;
	m_parts[0]->Read();
	for (const ClusterLODExternalPart& name : external) {
		auto& part = *m_parts.emplace_back(std::make_unique<Part>());
		std::string error;
		part.owned = CachedMesh::Open(tree / CLodCache::RelativeMetadataPath({ name.sourceIdentifier, name.primPath, name.subsetName }, name.buildConfigHash), error);
		part.mesh = part.owned.get();
		if (part.mesh) part.Read();
		else m_problems.push_back(error);
	}
}

RayCutsMeasurer::~RayCutsMeasurer() = default;

RayCuts RayCutsMeasurer::Measure(const std::vector<RayCutsPlace>& places, const RayCutsCamera& camera) const
{
	View view;
	const float yaw = DirectX::XMConvertToRadians(camera.yaw), pitch = DirectX::XMConvertToRadians(camera.pitch);
	view.eye = camera.eye;
	view.back = { -std::sin(yaw) * std::cos(pitch), -std::sin(pitch), std::cos(yaw) * std::cos(pitch) };
	view.right = { std::cos(yaw), 0.0f, std::sin(yaw) };
	view.up = { -std::sin(yaw) * std::sin(pitch), std::cos(pitch), std::cos(yaw) * std::sin(pitch) };
	view.projY = 1.0f / std::tan(DirectX::XMConvertToRadians(camera.fieldOfView) * 0.5f);
	view.projX = view.projY * camera.height / camera.width;
	view.zNear = camera.zNear;
	view.threshold = camera.threshold / (view.projY * 0.5f * camera.height);

	struct Placement {
		uint32_t part, interval; // UINT32_MAX: walked
		uint64_t hash, clusters;
		uint32_t first = 0, mask = 0;
		bool asked = false;
	};
	RayCuts total;
	std::mutex mutex;
	std::vector<Placement> all;
	std::atomic<size_t> next{ 0 };
	std::vector<std::jthread> threads;
	for (uint32_t t = 0; t < std::max(std::thread::hardware_concurrency() / 2u, 1u); ++t) {
		threads.emplace_back([&] {
			Part::Cut root, cut;
			std::vector<Placement> mine;
			RayCuts sum;
			for (size_t i = next++; i < places.size(); i = next++) {
				const float turn = DirectX::XMConvertToRadians(places[i].turn), c = std::cos(turn), s = std::sin(turn);
				const Model tree{ { { c, 0, s, places[i].x }, { 0, 1, 0, places[i].y }, { -s, 0, c, places[i].z } } };
				m_parts[0]->Walk(tree, view, root);
				sum.unreached += root.unreached;
				mine.push_back({ 0u, UINT32_MAX, root.hash, root.clusters });
				for (const Part::Portal& portal : m_parts[0]->portals) {
					const bool wanted = root.wanted[portal.group] != 0u;
					if (portal.part >= m_parts.size() || !m_parts[0]->groups[portal.group].rays || (!wanted && !portal.voxelsStandIn)) continue;
					const Part& part = *m_parts[portal.part];
					if (!part.mesh) continue;
					sum.standInPortals += !wanted;
					const Model model = Compose(tree, portal.place);
					part.Walk(model, view, cut);
					sum.unreached += cut.unreached;
					if (cut.clusters == 0u) continue;
					float least, most;
					bool whole;
					view.Range(model.Place(part.sphere), part.sphere[3] * model.Reach(), least, most, whole);
					const float low = view.threshold * least / model.Scale() * (1.0f - 1.0e-6f), high = view.threshold * most / model.Scale() * (1.0f + 1.0e-6f);
					const size_t below = static_cast<size_t>(std::ranges::upper_bound(part.errors, low) - part.errors.begin());
					const bool uniform = below == part.errors.size() || part.errors[below] > high;
					if (!uniform) ++(whole ? sum.straddlingError : sum.straddlingView), sum.straddlingClusters += cut.clusters;
					Placement placement{ portal.part, uniform ? static_cast<uint32_t>(below) : UINT32_MAX, cut.hash, cut.clusters };
					const auto error = [&](uint32_t g) { return part.groups[g].error; };
					const uint32_t from = static_cast<uint32_t>(std::ranges::upper_bound(part.byError, low, {}, error) - part.byError.begin());
					const uint32_t to = static_cast<uint32_t>(std::ranges::upper_bound(part.byError, high, {}, error) - part.byError.begin());
					uint32_t first = to, last = to;
					for (uint32_t i = to; i-- > from;) if (cut.wanted[part.byError[i]]) first = i;
					for (uint32_t i = first; i < to; ++i) if (!cut.wanted[part.byError[i]]) last = i;
					const uint32_t span = last == to ? 0u : last - first;
					placement.first = first, placement.asked = span <= 32u;
					for (uint32_t i = first + 1u; placement.asked && i < to; ++i) if (!cut.wanted[part.byError[i]]) placement.mask |= 1u << (i - first - 1u);
					sum.askedGroups += to - from, sum.askedMost = std::max<uint64_t>(sum.askedMost, to - from);
					++sum.spans[span == 0u ? 0 : span <= 8u ? 1 : span <= 16u ? 2 : span <= 32u ? 3 : 4];
					mine.push_back(placement);
				}
			}
			std::lock_guard lock(mutex);
			all.insert(all.end(), mine.begin(), mine.end());
			total.straddlingError += sum.straddlingError, total.straddlingView += sum.straddlingView, total.straddlingClusters += sum.straddlingClusters;
			total.askedGroups += sum.askedGroups, total.askedMost = std::max(total.askedMost, sum.askedMost);
			for (int i = 0; i < 5; ++i) total.spans[i] += sum.spans[i];
			total.standInPortals += sum.standInPortals, total.unreached += sum.unreached;
		});
	}
	threads.clear();
	std::map<std::pair<uint32_t, uint32_t>, uint64_t> providers;
	std::map<std::pair<uint32_t, uint64_t>, uint64_t> cuts;
	std::map<std::array<uint32_t, 3>, uint64_t> asked;
	for (const Placement& p : all) {
		if (p.clusters == 0u) continue;
		const auto [known, first] = p.asked ? asked.emplace(std::array{ p.part, p.first, p.mask }, p.hash) : std::pair{ asked.end(), true };
		if (first) total.askedClusters += p.clusters, total.askedWalked += !p.asked && p.part != 0u;
		else total.askedDiffering += known->second != p.hash;
	}
	for (const Placement& p : all) {
		if (p.clusters == 0u) continue;
		++total.rows;
		total.walkedClusters += p.clusters;
		if (cuts.emplace(std::pair{ p.part, p.hash }, p.clusters).second) total.distinctClusters += p.clusters;
		if (p.part == 0u) total.ownClusters += p.clusters;
		if (p.interval == UINT32_MAX) {
			total.sharedClusters += p.clusters;
			continue;
		}
		const auto [provider, first] = providers.emplace(std::pair{ p.part, p.interval }, p.hash);
		if (first) ++total.providers, total.sharedClusters += p.clusters;
		else ++total.takers, total.differing += provider->second != p.hash;
	}
	total.distinctCuts = cuts.size();
	for (const auto& part : m_parts) {
		if (!part->mesh) continue;
		total.storedRows += part->storedRows;
		total.storedWrong += part->storedRight ? 0u : 1u;
	}
	return total;
}

}
