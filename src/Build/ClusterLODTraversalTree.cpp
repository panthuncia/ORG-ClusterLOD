#include <ORGClusterLOD/ClusterLODTraversalTree.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>

#include <meshoptimizer.h>

namespace org::clod
{
	namespace
	{
		constexpr float kPad = 1.0f + 1e-5f;
		// Leaves that are wanted alike have a node of their own from this many on.
		constexpr size_t kLeavesOfANode = 2;

		struct Item
		{
			ClusterLODNode node;
			uint32_t branches = 0;
			uint32_t apart = 0; // items that differ in it share only the nodes at the top
		};

		// Of leaves in different branches a view wants one. A portal's node has no bones to bound it by, nor has any node above it.
		uint32_t Apart(const ClusterLODNode& leaf, uint32_t branches) { return branches << 1u | (leaf.range.kind == CLOD_NODE_PORTAL ? 1u : 0u); }

		float SelectionError(const ClusterLODNode& node)
		{
			const ClusterLODTraversalMetric& m = node.traversalMetric;
			return (std::max)({ m.maxQuadricError, m.maxMeasuredGeometricError, m.maxAppearanceError });
		}

		DirectX::XMFLOAT4 Enclosing(std::span<const Item> items, DirectX::XMFLOAT4 ClusterLODTraversalMetric::* sphere)
		{
			std::vector<DirectX::XMFLOAT4> spheres;
			spheres.reserve(items.size());
			for (const Item& item : items) spheres.push_back(item.node.traversalMetric.*sphere);
			const auto same = [&](const DirectX::XMFLOAT4& s) { return s.x == spheres[0].x && s.y == spheres[0].y && s.z == spheres[0].z && s.w == spheres[0].w; };
			if (std::ranges::all_of(spheres, same)) return spheres[0];
			const meshopt_Bounds b = meshopt_computeSphereBounds(&spheres[0].x, spheres.size(), sizeof(spheres[0]), &spheres[0].w, sizeof(spheres[0]));
			return { b.center[0], b.center[1], b.center[2], b.radius * kPad };
		}

		class Builder
		{
		public:
			Builder(ClusterLODTraversalTree& tree, uint32_t width, float topError) : m_tree(tree), m_width(width), m_topError(topError) {}

			Item Reduce(std::vector<Item> items)
			{
				if (items.size() > m_width) JoinAlike(items);
				Item top = Split(std::move(items));
				if (top.node.range.kind != CLOD_NODE_INTERNAL) top = Parent(std::span(&top, 1u));
				ClusterLODTraversalMetric& metric = top.node.traversalMetric;
				metric.maxQuadricError = (std::max)(metric.maxQuadricError, m_topError);
				if ((metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u) metric.maxMeasuredGeometricError = (std::max)(metric.maxMeasuredGeometricError, m_topError);
				return top;
			}

		private:

			// A node over the items, which become a block of nodes.
			Item Parent(std::span<const Item> items)
			{
				Item parent;
				parent.node.range.kind = CLOD_NODE_INTERNAL;
				parent.node.range.indexOrOffset = static_cast<uint32_t>(m_tree.nodes.size());
				parent.node.range.countMinusOne = static_cast<uint32_t>(items.size()) - 1u;
				ClusterLODTraversalMetric& metric = parent.node.traversalMetric;
				metric.cullingSphere = Enclosing(items, &ClusterLODTraversalMetric::cullingSphere);
				metric.lodBoundingSphere = Enclosing(items, &ClusterLODTraversalMetric::lodBoundingSphere);
				// Error channels: the largest of the children's, present only when every child has them.
				metric.channelFlags = CLOD_NODE_CHANNELS_PRESENT;
				for (const Item& item : items) {
					const ClusterLODTraversalMetric& child = item.node.traversalMetric;
					metric.maxQuadricError = (std::max)(metric.maxQuadricError, child.maxQuadricError);
					metric.maxMeasuredGeometricError = (std::max)(metric.maxMeasuredGeometricError, child.maxMeasuredGeometricError);
					metric.maxAppearanceError = (std::max)(metric.maxAppearanceError, child.maxAppearanceError);
					metric.channelFlags &= child.channelFlags;
					parent.branches |= item.branches;
					parent.apart = item.apart;
					Place(item);
				}
				if ((metric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) == 0u) {
					metric.maxMeasuredGeometricError = metric.maxAppearanceError = 0.0f;
					metric.channelFlags = 0u;
				}
				return parent;
			}

			void Place(const Item& item)
			{
				m_tree.nodes.push_back(item.node);
				m_tree.branches.push_back(static_cast<uint8_t>(item.branches));
			}

			// The node over leaves that are wanted alike is wanted exactly when they are.
			void JoinAlike(std::vector<Item>& items)
			{
				std::map<std::array<uint32_t, 8>, std::vector<Item>> alike;
				for (const Item& item : items) {
					const ClusterLODTraversalMetric& m = item.node.traversalMetric;
					const DirectX::XMFLOAT4& s = m.lodBoundingSphere;
					alike[{ item.apart, std::bit_cast<uint32_t>(m.maxQuadricError), std::bit_cast<uint32_t>(m.maxMeasuredGeometricError),
							  std::bit_cast<uint32_t>(m.maxAppearanceError), std::bit_cast<uint32_t>(s.x), std::bit_cast<uint32_t>(s.y), std::bit_cast<uint32_t>(s.z),
							  std::bit_cast<uint32_t>(s.w) }].push_back(item);
				}
				if (alike.size() == 1u) return;
				items.clear();
				for (auto& [key, list] : alike) {
					if (list.size() >= kLeavesOfANode) items.push_back(Split(std::move(list)));
					else items.insert(items.end(), list.begin(), list.end());
				}
			}

			Item Split(std::vector<Item> items)
			{
				if (items.size() == 1u) return items[0];
				if (items.size() <= m_width) return Parent(items);
				std::ranges::stable_sort(items, {}, &Item::apart);
				struct Kind
				{
					std::span<Item> items;
					size_t unit = 1; // the most items below a child: full nodes, but for the last
					size_t Children() const { return (items.size() + unit - 1u) / unit; }
				};
				std::vector<Kind> kinds;
				for (size_t first = 0; first < items.size();) {
					size_t end = first;
					while (end < items.size() && items[end].apart == items[first].apart) ++end;
					kinds.push_back({ std::span(items).subspan(first, end - first) });
					first = end;
				}
				if (kinds.size() > m_width) kinds = { { std::span(items) } };
				// A kind of few items stays as near the top as the others leave room for.
				const auto children = [&] { return std::accumulate(kinds.begin(), kinds.end(), size_t{ 0 }, [](size_t sum, const Kind& kind) { return sum + kind.Children(); }); };
				while (children() > m_width) std::ranges::max_element(kinds, {}, &Kind::Children)->unit *= m_width;
				std::vector<std::span<Item>> sets;
				for (const Kind& kind : kinds) Cut(kind.items, kind.unit, sets);
				std::vector<Item> nodes;
				for (const auto& set : sets) nodes.push_back(Split(std::vector<Item>(set.begin(), set.end())));
				return Parent(nodes);
			}

			// Cuts the set in two until no piece has over `unit` items, each time where the pieces are visited least: a node is about as likely to
			// be seen as its surface is large, and opened in the more views the higher its largest error is.
			void Cut(std::span<Item> set, size_t unit, std::vector<std::span<Item>>& pieces)
			{
				if (set.size() <= unit) {
					pieces.push_back(set);
					return;
				}
				const size_t units = (set.size() + unit - 1u) / unit;
				float least = std::numeric_limits<float>::max(), most = 0.0f;
				for (const Item& item : set) {
					const float error = SelectionError(item.node);
					if (error >= kClusterLODOpenError || error <= 0.0f) continue;
					least = (std::min)(least, error);
					most = (std::max)(most, error);
				}
				most = (std::max)(most, least);
				const auto logError = [&](const Item& item) { return std::log2(std::clamp(SelectionError(item.node), least, most * 2.0f) / least); };
				const float errorRange = 1.0f + std::log2(most / least);

				struct Box
				{
					std::array<float, 3> lo{ 1e30f, 1e30f, 1e30f }, hi{ -1e30f, -1e30f, -1e30f };
					float error = 0.0f;
					float Surface() const
					{
						const float x = hi[0] - lo[0], y = hi[1] - lo[1], z = hi[2] - lo[2];
						return x * y + y * z + z * x;
					}
				};
				const auto add = [&](Box& box, const Item& item) {
					const DirectX::XMFLOAT4& s = item.node.traversalMetric.cullingSphere;
					const float at[3] = { s.x, s.y, s.z };
					for (size_t a = 0; a < 3u; ++a) {
						box.lo[a] = (std::min)(box.lo[a], at[a] - s.w);
						box.hi[a] = (std::max)(box.hi[a], at[a] + s.w);
					}
					box.error = (std::max)(box.error, logError(item));
				};
				Box all;
				for (const Item& item : set) add(all, item);
				const float surface = (std::max)(all.Surface(), 1e-30f);
				const auto cost = [&](const Box& box, size_t count) {
					return static_cast<float>(count) * (0.25f + 0.75f * box.Surface() / surface) * ((1.0f + box.error) / errorRange);
				};

				std::vector<Item> best;
				size_t bestAt = 0;
				float bestCost = std::numeric_limits<float>::max();
				std::vector<Item> sorted(set.begin(), set.end());
				std::vector<Box> after(units);
				for (size_t axis = 0; axis < 4u; ++axis) {
					std::ranges::stable_sort(sorted, {}, [&](const Item& item) {
						const DirectX::XMFLOAT4& s = item.node.traversalMetric.cullingSphere;
						return axis == 0u ? s.x : axis == 1u ? s.y : axis == 2u ? s.z : -SelectionError(item.node);
					});
					Box box;
					for (size_t u = units - 1u; u > 0u; --u) {
						for (size_t i = u * unit; i < (std::min)((u + 1u) * unit, sorted.size()); ++i) add(box, sorted[i]);
						after[u] = box;
					}
					box = {};
					bool found = false;
					for (size_t u = 1; u < units; ++u) {
						for (size_t i = (u - 1u) * unit; i < u * unit; ++i) add(box, sorted[i]);
						const float c = cost(box, u * unit) + cost(after[u], sorted.size() - u * unit);
						if (c >= bestCost) continue;
						bestCost = c;
						bestAt = u * unit;
						found = true;
					}
					if (found) best = sorted;
				}
				if (best.empty()) throw std::runtime_error("Cluster LOD: traversal nodes with bounds that are not finite");
				std::ranges::copy(best, set.begin());
				Cut(set.first(bestAt), unit, pieces);
				Cut(set.subspan(bestAt), unit, pieces);
			}

			ClusterLODTraversalTree& m_tree;
			uint32_t m_width;
			float m_topError;
		};
	}

	ClusterLODTraversalTree BuildClusterLODTraversalTree(std::span<const ClusterLODTraversalLeaf> leaves, uint32_t width, float structuralError)
	{
		if (leaves.empty()) throw std::runtime_error("Cluster LOD: a traversal hierarchy without leaves");
		std::vector<Item> items;
		items.reserve(leaves.size());
		for (const ClusterLODTraversalLeaf& leaf : leaves) items.push_back({ leaf.node, leaf.branches, Apart(leaf.node, leaf.branches) });
		ClusterLODTraversalTree tree;
		tree.nodes.resize(1u);
		tree.branches.resize(1u);
		Item top = Builder(tree, (std::max)(width, 2u), structuralError).Reduce(std::move(items));
		tree.nodes[0] = top.node;
		tree.branches[0] = static_cast<uint8_t>(top.branches);
		return tree;
	}
}
