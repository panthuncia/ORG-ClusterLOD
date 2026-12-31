// The tree over a mesh's leaves (ClusterLODTraversalTree.h): every leaf is reached once, every node bounds what is below it, and leaves that
// are wanted alike share a node. CPU only.

#include <ORGClusterLOD/ClusterLODTraversalTree.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <tuple>

using namespace org::clod;
using DirectX::XMFLOAT4;

namespace {
int g_failures = 0;
#define CHECK(condition) \
	do { \
		if (!(condition)) { \
			if (++g_failures <= 20) std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
		} \
	} while (false)

bool Holds(const XMFLOAT4& a, const XMFLOAT4& b)
{
	const float x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
	return std::sqrt(x * x + y * y + z * z) + b.w <= a.w * (1.0f + 1e-4f) + 1e-4f;
}

struct Case { const char* name; uint32_t levels, groups, leavesOfAGroup; bool channels; uint32_t width; };

void Test(const Case& test, uint32_t seed)
{
	std::mt19937 random(seed);
	std::uniform_real_distribution<float> place(-500.0f, 500.0f), unit(0.0f, 1.0f);
	std::vector<ClusterLODTraversalLeaf> given;
	uint32_t leaves = 0, group = 0;
	for (uint32_t level = 0; level < test.levels; ++level) {
		for (uint32_t g = 0; g < std::max(test.groups >> level, 1u); ++g, ++group) {
			ClusterLODNode node{};
			node.range.kind = CLOD_NODE_SEGMENT_LEAF;
			node.range.ownerGroupId = group;
			ClusterLODTraversalMetric& m = node.traversalMetric;
			m.lodBoundingSphere = { place(random), place(random), place(random), 1.0f + 20.0f * unit(random) };
			m.maxQuadricError = level + 1u == test.levels && g == 0u ? 3.0e38f : std::ldexp(0.01f + unit(random), static_cast<int>(level));
			if (test.channels) m.maxMeasuredGeometricError = m.maxQuadricError, m.maxAppearanceError = 0.1f * unit(random), m.channelFlags = CLOD_NODE_CHANNELS_PRESENT;
			const uint32_t branches = 1u + random() % 3u;
			for (uint32_t l = 1u + random() % test.leavesOfAGroup; l > 0u; --l, ++leaves) {
				m.cullingSphere = m.lodBoundingSphere;
				m.cullingSphere.x += unit(random);
				node.range.indexOrOffset = leaves;
				given.push_back({ node, branches });
			}
		}
	}
	const ClusterLODTraversalTree tree = BuildClusterLODTraversalTree(given, test.width, 1.0e20f);
	CHECK(tree.nodes.size() == tree.branches.size() && tree.nodes[0].range.kind == CLOD_NODE_INTERNAL);
	CHECK(tree.nodes[0].traversalMetric.maxQuadricError >= 1.0e20f);

	std::vector<uint32_t> seenLeaves(leaves, 0u), seenNodes(tree.nodes.size(), 0u);
	const std::function<void(uint32_t)> visit = [&](uint32_t n) {
		++seenNodes[n];
		const ClusterLODNode& node = tree.nodes[n];
		if (node.range.kind != CLOD_NODE_INTERNAL) {
			++seenLeaves[node.range.indexOrOffset];
			const ClusterLODTraversalLeaf& leaf = given[node.range.indexOrOffset];
			CHECK(leaf.branches == tree.branches[n] && std::memcmp(&leaf.node, &node, sizeof(node)) == 0);
			return;
		}
		CHECK(node.range.countMinusOne < test.width);
		uint32_t branches = 0u;
		for (uint32_t c = node.range.indexOrOffset; c <= node.range.indexOrOffset + node.range.countMinusOne; ++c) {
			const ClusterLODTraversalMetric &a = node.traversalMetric, &b = tree.nodes[c].traversalMetric;
			CHECK(Holds(a.cullingSphere, b.cullingSphere) && Holds(a.lodBoundingSphere, b.lodBoundingSphere));
			CHECK(a.maxQuadricError >= b.maxQuadricError && a.maxMeasuredGeometricError >= b.maxMeasuredGeometricError && a.maxAppearanceError >= b.maxAppearanceError);
			CHECK((a.channelFlags != 0u) == test.channels);
			branches |= tree.branches[c];
			visit(c);
		}
		CHECK(branches == tree.branches[n]);
	};
	visit(0u);
	CHECK(std::ranges::all_of(seenLeaves, [](uint32_t n) { return n == 1u; }));
	CHECK(std::ranges::all_of(seenNodes, [](uint32_t n) { return n == 1u; }));

	// Leaves that are wanted alike and fit one node are in one.
	std::map<uint32_t, std::map<uint32_t, uint32_t>> parentsOfGroup; // parent, leaves
	std::map<uint32_t, uint32_t> leavesOfGroup;
	for (uint32_t n = 0; n < tree.nodes.size(); ++n) {
		const ClusterLODNodeRange range = tree.nodes[n].range;
		if (range.kind != CLOD_NODE_INTERNAL) continue;
		for (uint32_t c = range.indexOrOffset; c <= range.indexOrOffset + range.countMinusOne; ++c) {
			if (tree.nodes[c].range.kind == CLOD_NODE_INTERNAL) continue;
			++parentsOfGroup[tree.nodes[c].range.ownerGroupId][n];
			++leavesOfGroup[tree.nodes[c].range.ownerGroupId];
		}
	}
	for (const auto& [of, parents] : parentsOfGroup) {
		if (leavesOfGroup[of] < 2u || leavesOfGroup[of] > test.width) continue;
		CHECK(parents.size() == 1u);
	}
	std::printf("%s: %u leaves, %zu nodes\n", test.name, leaves, tree.nodes.size());
}
}

int main()
{
	uint32_t seed = 0;
	for (const Case& test : { Case{ "one leaf", 1u, 1u, 1u, false, 8u }, Case{ "one node", 1u, 3u, 2u, true, 8u }, Case{ "a mesh", 6u, 200u, 6u, true, 8u },
			 Case{ "large groups", 4u, 60u, 40u, false, 8u }, Case{ "many levels", 20u, 9u, 3u, false, 8u }, Case{ "two children a node", 5u, 50u, 5u, false, 2u } }) {
		for (uint32_t i = 0; i < 4u; ++i) Test(test, ++seed);
	}
	if (g_failures != 0) std::fprintf(stderr, "%d failures\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
