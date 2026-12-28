#pragma once

// A small part with whole pages, for tests of what stores and reads parts: made without the builder, whatever its size.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/clodPageFormat.h>

namespace clod_test {

struct TinyPart
{
	org::clod::ClusterLODPrebuiltData data;
	std::vector<std::vector<std::byte>> pages;
};

// A triangle page of clusters with one triangle each.
inline std::vector<std::byte> TinyTrianglePage(uint32_t clusters, uint32_t seed)
{
	using namespace org::clod;
	const CLodTrianglePageCounts counts{ .meshlets = clusters, .vertices = clusters * 3u, .triangles = clusters };
	const CLodTrianglePagePlan plan = CLodPlanTrianglePage(counts);
	std::vector<std::byte> page(static_cast<size_t>(plan.totalBytes));
	const auto store = [&](size_t at, const auto& value) { std::memcpy(page.data() + at, &value, sizeof(value)); };
	store(0u, CLodMakeTrianglePageHeader(counts, plan));
	store(sizeof(CLodPageHeader), CLodMakePartSectionsHeader(counts.part, CLodPlanPartSections(counts.part)));
	for (uint32_t c = 0; c < clusters; ++c) {
		CLodMeshletDescriptor descriptor{};
		descriptor.bounds = { 0.0f, 0.0f, 0.0f, 1.0f };
		descriptor.positionByteOffset = c * 36u;
		descriptor.triangleCountAndRefinedGroup = CLodPackTriangleCountAndRefinedGroup(1u, -1);
		descriptor.vertexAttributeOffset = c * 3u;
		descriptor.triangleByteOffset = c * 3u;
		descriptor.packedVertexCount = CLodPackVertexCount(3u);
		store(plan.descriptors + size_t{ c } * sizeof(descriptor), descriptor);
		for (uint32_t i = 0; i < 9u; ++i) store(plan.positions + size_t{ c } * 36u + size_t{ i } * 4u, static_cast<float>((seed * 31u + c * 7u + i * 13u) % 97u));
		for (uint32_t i = 0; i < 3u; ++i) store(plan.triangles + size_t{ c } * 3u + i, static_cast<uint8_t>(i));
	}
	return page;
}

// A page for each of clusterCounts, each with a group of its own under one root node: at most 255.
inline TinyPart MakeTinyPart(const std::vector<uint32_t>& clusterCounts, uint32_t seed = 0u)
{
	using namespace org::clod;
	TinyPart part;
	ClusterLODPrebuiltData& data = part.data;
	const uint32_t count = static_cast<uint32_t>(clusterCounts.size());
	const DirectX::XMFLOAT4 sphere{ 0.0f, 0.0f, 0.0f, 1.0f };
	ClusterLODNode root{};
	root.range = { .kind = CLOD_NODE_INTERNAL, .indexOrOffset = 1u, .countMinusOne = count - 1u };
	root.traversalMetric = { .cullingSphere = sphere, .lodBoundingSphere = sphere, .maxQuadricError = 1.0e20f };
	data.nodes.push_back(root);
	data.groupPageReferenceOffsets.push_back(0u);
	for (uint32_t g = 0; g < count; ++g) {
		part.pages.push_back(TinyTrianglePage(clusterCounts[g], seed + g));
		ClusterLODGroup group{};
		group.bounds.radius = 1.0f;
		group.bounds.error = 1.0f + static_cast<float>(g);
		group.meshletCount = clusterCounts[g];
		group.firstSegment = g;
		group.segmentCount = 1u;
		group.terminalSegmentCount = 1u;
		group.pageMapBase = g;
		group.pageCount = 1u;
		data.groups.push_back(group);
		data.segments.push_back({ .refinedGroup = -1, .firstMeshletInPage = 0u, .meshletCount = clusterCounts[g], .pageIndex = g });
		data.groupPageReferences.push_back(g);
		data.groupPageReferenceOffsets.push_back(g + 1u);
		ClusterLODNode leaf{};
		leaf.range = { .kind = CLOD_NODE_SEGMENT_LEAF, .indexOrOffset = g, .countMinusOne = 0u, .ownerGroupId = g };
		leaf.traversalMetric = { .cullingSphere = sphere, .lodBoundingSphere = sphere, .maxQuadricError = group.bounds.error };
		data.nodes.push_back(leaf);
	}
	data.trianglePageCount = count;
	data.voxelPageBase = count;
	return part;
}

}
