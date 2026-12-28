#include <ORGClusterLOD/ClusterLODUtilities.h>

#include <limits>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <bit>
#include <cmath>
#include <array>
#include <functional>
#include <cstring>
#include <iterator>
#include <mutex>
#include <atomic>
#include <cassert>
#include <stdexcept>
#include <numeric>
#include <optional>
#include <span>
#include <chrono>
#include <string>
#include <format>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/CLodBuildHost.h>
#include <condition_variable>
#include <exception>
#include <memory>
#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>
#include <meshoptimizer.h>

#include <ORGClusterLOD/clodPageFormat.h>

namespace org::clod {

bool ValidateClusterLODPageRepresentations(
	const ClusterLODPrebuiltData& prebuiltData,
	const std::vector<std::vector<std::byte>>* meshPageBlobs,
	std::string* outError)
{
	const CLodPartView part(prebuiltData);
	auto fail = [&](std::string message) -> bool
		{
			if (outError != nullptr)
			{
				*outError = std::move(message);
			}
			return false;
		};

	if (prebuiltData.nodeBoneLimit < 1u || prebuiltData.nodeBoneLimit > CLOD_NODE_BONE_LIMIT_HARD_MAX)
	{
		return fail(std::format("node bone limit {} is outside supported range [1, {}]",
			prebuiltData.nodeBoneLimit, CLOD_NODE_BONE_LIMIT_HARD_MAX));
	}
	if (part.NodeSkinningInfos().size() != part.Nodes().size())
	{
		return fail(std::format("node skinning info count {} does not match node count {}",
			part.NodeSkinningInfos().size(), part.Nodes().size()));
	}
	for (size_t nodeIndex = 0; nodeIndex < part.NodeSkinningInfos().size(); ++nodeIndex)
	{
		const ClusterLODNodeSkinningInfo& info = part.NodeSkinningInfos()[nodeIndex];
		if (!ClusterLODNodeSkinningInfoIsConsistent(info) || info.boneCount > prebuiltData.nodeBoneLimit)
		{
			return fail(std::format("node {} has invalid skinning metadata (count={}, flags=0x{:X}, limit={})",
				nodeIndex, info.boneCount, info.flags, prebuiltData.nodeBoneLimit));
		}
		const uint64_t boneEnd = static_cast<uint64_t>(info.boneListOffset) + info.boneCount;
		if (boneEnd > part.NodeBoneIndices().size())
		{
			return fail(std::format("node {} bone range [{}, {}) exceeds bone index count {}",
					nodeIndex, info.boneListOffset, boneEnd, part.NodeBoneIndices().size()));
		}
		const auto boneBeginIt = part.NodeBoneIndices().begin() + info.boneListOffset;
		const auto boneEndIt = part.NodeBoneIndices().begin() + static_cast<size_t>(boneEnd);
		if (!std::is_sorted(boneBeginIt, boneEndIt) || std::adjacent_find(boneBeginIt, boneEndIt) != boneEndIt)
		{
			return fail(std::format("node {} explicit bone list is not sorted and unique", nodeIndex));
		}
	}
	for (size_t nodeIndex = 0; nodeIndex < part.Nodes().size(); ++nodeIndex)
	{
		const ClusterLODNode& node = part.Nodes()[nodeIndex];
		if (node.range.kind != CLOD_NODE_INTERNAL) continue;
		const uint32_t childCount = node.range.countMinusOne + 1u;
		if (node.range.indexOrOffset > part.Nodes().size() ||
			childCount > part.Nodes().size() - node.range.indexOrOffset)
		{
			return fail(std::format("internal node {} has invalid child range", nodeIndex));
		}
		const ClusterLODNodeSkinningInfo& parentInfo = part.NodeSkinningInfos()[nodeIndex];
		const bool parentListsBones = (parentInfo.flags & CLOD_NODE_SKINNING_FALLBACK_FLAGS) == 0u;
		std::vector<uint32_t> expectedUnion;
		for (uint32_t childOffset = 0u; childOffset < childCount; ++childOffset)
		{
			const ClusterLODNodeSkinningInfo& childInfo =
				part.NodeSkinningInfos()[node.range.indexOrOffset + childOffset];
			if ((childInfo.flags & CLOD_NODE_SKINNING_FLAG_COARSE_FALLBACK) != 0u &&
				(parentInfo.flags & CLOD_NODE_SKINNING_FLAG_COARSE_FALLBACK) == 0u)
			{
				return fail(std::format("internal node {} does not propagate child coarse fallback", nodeIndex));
			}
			if ((childInfo.flags & CLOD_NODE_SKINNING_FLAG_OVERFLOW) != 0u && parentListsBones)
			{
				return fail(std::format("internal node {} does not propagate child bone overflow", nodeIndex));
			}
			if (parentInfo.boneCount != 0u && (parentInfo.flags & CLOD_NODE_SKINNING_FLAG_STATIC_PARTS) == 0u &&
				(childInfo.boneCount == 0u || (childInfo.flags & CLOD_NODE_SKINNING_FLAG_STATIC_PARTS) != 0u))
			{
				return fail(std::format("internal node {} does not propagate a child's static parts", nodeIndex));
			}
			if (parentListsBones)
			{
				expectedUnion.insert(
					expectedUnion.end(),
					part.NodeBoneIndices().begin() + childInfo.boneListOffset,
					part.NodeBoneIndices().begin() + childInfo.boneListOffset + childInfo.boneCount);
			}
		}
		if (parentListsBones)
		{
			std::ranges::sort(expectedUnion);
			expectedUnion.erase(std::unique(expectedUnion.begin(), expectedUnion.end()), expectedUnion.end());
			const auto parentBegin = part.NodeBoneIndices().begin() + parentInfo.boneListOffset;
			const auto parentEnd = parentBegin + parentInfo.boneCount;
			if (!std::equal(expectedUnion.begin(), expectedUnion.end(), parentBegin, parentEnd))
			{
				return fail(std::format("internal node {} explicit bone list does not equal its child union", nodeIndex));
			}
		}
	}

	const uint64_t totalPageCount64 =
		static_cast<uint64_t>(prebuiltData.voxelPageBase) + prebuiltData.voxelPageCount;
	if (prebuiltData.voxelPageBase != prebuiltData.trianglePageCount)
	{
		return fail(std::format(
			"voxelPageBase {} does not equal trianglePageCount {}",
			prebuiltData.voxelPageBase,
			prebuiltData.trianglePageCount));
	}
	if (totalPageCount64 > std::numeric_limits<uint32_t>::max())
	{
		return fail("mesh page count overflows uint32");
	}
	const uint32_t totalPageCount = static_cast<uint32_t>(totalPageCount64);
	if (meshPageBlobs != nullptr && meshPageBlobs->size() != totalPageCount)
	{
		return fail(std::format(
			"mesh page blob count {} does not match metadata page count {}",
			meshPageBlobs->size(),
			totalPageCount));
	}
	if (part.GroupPageReferenceOffsets().size() != part.Groups().size() + 1ull)
	{
		return fail(std::format(
			"group page reference offset count {} does not equal group count + 1 ({})",
			part.GroupPageReferenceOffsets().size(),
			part.Groups().size() + 1ull));
	}

	// Descriptor `meshlet` of a triangle segment whose page-map index has been checked. False when it lies outside the page.
	const auto readSegmentDescriptor = [&](uint32_t groupIndex, const ClusterLODGroupSegment& segment, uint32_t meshlet, CLodMeshletDescriptor& out) -> bool
		{
			const uint32_t reference = part.GroupPageReferenceOffsets()[groupIndex] + segment.pageIndex - part.Groups()[groupIndex].pageMapBase;
			const std::vector<std::byte>& blob = (*meshPageBlobs)[part.GroupPageReferences()[reference]];
			CLodPageHeader header{};
			if (blob.size() < sizeof(header)) return false;
			std::memcpy(&header, blob.data(), sizeof(header));
			const uint64_t index = static_cast<uint64_t>(segment.firstMeshletInPage) + meshlet;
			const uint64_t offset = header.descriptorOffset + index * sizeof(CLodMeshletDescriptor);
			if (index >= header.meshletCount || offset + sizeof(CLodMeshletDescriptor) > blob.size()) return false;
			std::memcpy(&out, blob.data() + offset, sizeof(out));
			return true;
		};

	for (uint32_t groupIndex = 0; groupIndex < static_cast<uint32_t>(part.Groups().size()); ++groupIndex)
	{
		const ClusterLODGroup& group = part.Groups()[groupIndex];
		const bool expectVoxel = (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
		const uint32_t refBegin = part.GroupPageReferenceOffsets()[groupIndex];
		const uint32_t refEnd = part.GroupPageReferenceOffsets()[groupIndex + 1u];
		if (refBegin > refEnd || refEnd > part.GroupPageReferences().size())
		{
			return fail(std::format(
				"group {} has invalid page reference range [{}, {}) of {}",
				groupIndex, refBegin, refEnd, part.GroupPageReferences().size()));
		}
		if (refEnd - refBegin != group.pageCount)
		{
			return fail(std::format(
				"group {} pageCount {} does not match reference count {}",
				groupIndex, group.pageCount, refEnd - refBegin));
		}

		for (uint32_t refIndex = refBegin; refIndex < refEnd; ++refIndex)
		{
			const uint32_t meshPageIndex = part.GroupPageReferences()[refIndex];
			if (meshPageIndex >= totalPageCount)
			{
				return fail(std::format(
					"group {} references mesh page {} outside page count {}",
					groupIndex, meshPageIndex, totalPageCount));
			}
			const bool referencedPageIsVoxel =
				meshPageIndex >= prebuiltData.voxelPageBase &&
				meshPageIndex < prebuiltData.voxelPageBase + prebuiltData.voxelPageCount;
			if (referencedPageIsVoxel != expectVoxel)
			{
				return fail(std::format(
					"group {} flags=0x{:08x} expects {} pages but reference {} points to {} mesh page {}",
					groupIndex,
					group.flags,
					expectVoxel ? "voxel" : "triangle",
					refIndex - refBegin,
					referencedPageIsVoxel ? "voxel" : "triangle",
					meshPageIndex));
			}

			if (meshPageBlobs != nullptr)
			{
				const std::vector<std::byte>& blob = (*meshPageBlobs)[meshPageIndex];
				uint32_t firstWord = 0u;
				if (blob.size() >= sizeof(uint32_t))
				{
					std::memcpy(&firstWord, blob.data(), sizeof(uint32_t));
				}
				const bool blobIsVoxel = firstWord == CLOD_VOXEL_PAGE_MAGIC;
				if (blob.empty() || blobIsVoxel != expectVoxel)
				{
					return fail(std::format(
						"group {} flags=0x{:08x} references mesh page {} with size {} and firstWord=0x{:08x}",
						groupIndex, group.flags, meshPageIndex, blob.size(), firstWord));
				}
			}
		}

		const uint32_t segmentEnd = std::min<uint32_t>(
			group.firstSegment + group.segmentCount,
			static_cast<uint32_t>(part.Segments().size()));
		if (segmentEnd != group.firstSegment + group.segmentCount)
		{
			return fail(std::format("group {} segment range is out of bounds", groupIndex));
		}
		for (uint32_t segmentIndex = group.firstSegment; segmentIndex < segmentEnd; ++segmentIndex)
		{
			const ClusterLODGroupSegment& segment = part.Segments()[segmentIndex];
			if (segment.meshletCount == 0u)
			{
				continue;
			}
			if (segment.pageIndex < group.pageMapBase ||
				segment.pageIndex >= group.pageMapBase + group.pageCount)
			{
				return fail(std::format(
					"group {} segment {} page-map index {} is outside [{}, {})",
					groupIndex,
					segmentIndex,
					segment.pageIndex,
					group.pageMapBase,
					group.pageMapBase + group.pageCount));
			}
			if (meshPageBlobs == nullptr || expectVoxel)
			{
				continue;
			}
			// Traversal reads the refined group from the segment, cluster culling from the descriptor.
			for (uint32_t meshlet = 0; meshlet < segment.meshletCount; ++meshlet)
			{
				CLodMeshletDescriptor descriptor{};
				if (!readSegmentDescriptor(groupIndex, segment, meshlet, descriptor))
				{
					return fail(std::format("group {} segment {} cluster {} is outside its page", groupIndex, segmentIndex, meshlet));
				}
				if (CLodDescRefinedGroupId(descriptor) != std::max(segment.refinedGroup, -1))
				{
					return fail(std::format(
						"group {} segment {} refines into group {} but its cluster {} names group {}",
						groupIndex, segmentIndex, segment.refinedGroup, meshlet, CLodDescRefinedGroupId(descriptor)));
				}
			}
		}
	}

	for (uint32_t nodeIndex = 0; nodeIndex < static_cast<uint32_t>(part.Nodes().size()); ++nodeIndex)
	{
		const ClusterLODNode& node = part.Nodes()[nodeIndex];
		if (node.range.kind != CLOD_NODE_VOXEL_LEAF && node.range.kind != CLOD_NODE_SEGMENT_LEAF)
		{
			continue;
		}
		if (node.range.ownerGroupId >= part.Groups().size())
		{
			return fail(std::format(
				"node {} owns group {} outside group count {}",
				nodeIndex, node.range.ownerGroupId, part.Groups().size()));
		}
		const bool groupIsVoxel =
			(part.Groups()[node.range.ownerGroupId].flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
		const bool nodeIsVoxel = node.range.kind == CLOD_NODE_VOXEL_LEAF;
		if (groupIsVoxel != nodeIsVoxel)
		{
			return fail(std::format(
				"node {} type {} disagrees with owner group {} flags=0x{:08x}",
				nodeIndex,
				node.range.kind,
				node.range.ownerGroupId,
				part.Groups()[node.range.ownerGroupId].flags));
		}
		if (node.range.kind == CLOD_NODE_SEGMENT_LEAF)
		{
			const ClusterLODGroup& ownerGroup = part.Groups()[node.range.ownerGroupId];
			const uint64_t ownerSegmentEnd =
				static_cast<uint64_t>(ownerGroup.firstSegment) + ownerGroup.segmentCount;
			if (node.range.indexOrOffset < ownerGroup.firstSegment ||
				node.range.indexOrOffset + ClusterLODLeafSegmentCount(node.range) > ownerSegmentEnd)
			{
				return fail(std::format(
					"segment leaf node {} references segment {} and {} more outside owner group {} range [{}, {})",
					nodeIndex,
					node.range.indexOrOffset,
					ClusterLODLeafSegmentCount(node.range) - 1u,
					node.range.ownerGroupId,
					ownerGroup.firstSegment,
					ownerSegmentEnd));
			}
			for (uint32_t s = 0; s < ClusterLODLeafSegmentCount(node.range); ++s)
			{
				const ClusterLODGroupSegment& segment = part.Segments()[node.range.indexOrOffset + s];
				const ClusterLODGroupSegment& before = part.Segments()[node.range.indexOrOffset + (s == 0u ? 0u : s - 1u)];
				if (s == 0u ? segment.refinedGroup != ClusterLODLeafRefinedGroup(node.range)
					: segment.pageIndex != before.pageIndex || segment.firstMeshletInPage != before.firstMeshletInPage + before.meshletCount)
				{
					return fail(std::format("segment leaf node {} disagrees with its segment {}", nodeIndex, node.range.indexOrOffset + s));
				}
			}
			if (meshPageBlobs == nullptr || (part.NodeSkinningInfos()[nodeIndex].flags & CLOD_NODE_SKINNING_FALLBACK_FLAGS) != 0u)
			{
				continue;
			}
			const ClusterLODGroupSegment& segment = part.Segments()[node.range.indexOrOffset];
			for (uint32_t meshlet = 0; meshlet < segment.meshletCount; ++meshlet)
			{
				CLodMeshletDescriptor descriptor{};
				if (readSegmentDescriptor(node.range.ownerGroupId, segment, meshlet, descriptor) &&
					(CLodClusterCullFlags({ .kindFlagsAndBoneCount = descriptor.kindFlagsAndBoneCount }) & CLOD_CLUSTER_CULL_FLAG_BONE_OVERFLOW) != 0u)
				{
					return fail(std::format("segment leaf node {} lists its bones but its cluster {} is over the bone limit", nodeIndex, meshlet));
				}
			}
		}
	}

	if (outError != nullptr)
	{
		outError->clear();
	}
	return true;
}

} // namespace org::clod

