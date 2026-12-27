#include <ORGClusterLOD/ClusterLODUtilities.h>
#include "Build/ClusterLODVoxelPacking.h"
#include "Build/ClusterLODPagePackingTelemetry.h"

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
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/VoxelGroupBuilder.h>
#include <meshoptimizer.h>

#include <ORGClusterLOD/clodPageFormat.h>

#include "Build/ClusterLODBuildState.h"
#include <ORGClusterLOD/ClusterLODUvRemap.h>
#include <ORGClusterLOD/ClusterLODNormalSpread.h>

namespace org::clod::clod_detail
{
	struct PagePackingSegmentRef
	{
		uint32_t groupIndex = 0;
		uint32_t segmentIndex = 0;
		uint32_t sourcePageIndex = 0;
		uint32_t firstMeshletInPage = 0;
		uint32_t meshletCount = 0;
	};

	using TriangleMeshPageSegmentRef = PagePackingSegmentRef;

	struct TriangleMeshPageBuildTotals : clod_detail::TrianglePageTotals
	{
		// The clusters' own blocks, which a page drops when they do not fit.
		uint32_t uvRemapBytes = 0;
		uint32_t normalSpreadBytes = 0;
	};

	template<typename T>
	bool ReadPodAt(const std::vector<std::byte>& bytes, size_t offset, T& outValue)
	{
		if (offset + sizeof(T) > bytes.size())
		{
			return false;
		}
		std::memcpy(&outValue, bytes.data() + offset, sizeof(T));
		return true;
	}

	uint32_t ReadUint32At(const std::vector<std::byte>& bytes, size_t offset)
	{
		uint32_t value = 0u;
		(void)ReadPodAt(bytes, offset, value);
		return value;
	}

	bool IsVoxelPageBlob(const std::vector<std::byte>& blob)
	{
		return blob.size() >= sizeof(uint32_t) &&
			ReadUint32At(blob, 0u) == CLOD_VOXEL_PAGE_MAGIC;
	}

	bool ReadTrianglePageHeader(const std::vector<std::byte>& blob, CLodPageHeader& outHeader)
	{
		if (blob.size() < sizeof(CLodPageHeader) || IsVoxelPageBlob(blob))
		{
			return false;
		}
		if (!ReadPodAt(blob, 0u, outHeader))
		{
			return false;
		}
		return outHeader.positionFormat == CLOD_POSITION_FORMAT_FLOAT3 &&
			outHeader.formatAndKind == CLOD_TRIANGLE_PAGE_MAGIC &&
			outHeader.descriptorOffset != 0u &&
			outHeader.positionArrayOffset != 0u &&
			outHeader.triangleStreamOffset != 0u;
	}

	bool ReadVoxelPageHeader(const std::vector<std::byte>& blob, CLodVoxelPageHeader& outHeader)
	{
		if (blob.size() < sizeof(CLodVoxelPageHeader) || !IsVoxelPageBlob(blob))
		{
			return false;
		}
		if (!ReadPodAt(blob, 0u, outHeader))
		{
			return false;
		}
		return outHeader.formatAndKind == CLOD_VOXEL_PAGE_MAGIC &&
			outHeader.descriptorOffset != 0u &&
			outHeader.cubeRecordsOffset != 0u &&
			outHeader.attributeSamplesOffset != 0u &&
			outHeader.attributeSamplesPerCube == CLOD_VOXEL_ATTRIBUTE_SAMPLES_COMPACT &&
			outHeader.clusterRecordStride == sizeof(CLodVoxelClusterRecord) &&
			outHeader.cubeRecordStride == sizeof(CLodVoxelCubeRecord) &&
			outHeader.attributeSampleStride == sizeof(CLodVoxelAttributeSample);
	}

	bool ReadVoxelClusterRecord(
		const std::vector<std::byte>& blob,
		const CLodVoxelPageHeader& header,
		uint32_t clusterIndex,
		CLodVoxelClusterRecord& outRecord)
	{
		if (clusterIndex >= header.clusterCount)
		{
			return false;
		}
		return ReadPodAt(
			blob,
			static_cast<size_t>(header.descriptorOffset) + static_cast<size_t>(clusterIndex) * header.clusterRecordStride,
			outRecord);
	}

	bool ReadVoxelCubeRecord(
		const std::vector<std::byte>& blob,
		const CLodVoxelPageHeader& header,
		uint32_t cubeIndex,
		CLodVoxelCubeRecord& outRecord)
	{
		if (cubeIndex >= header.cubeCount)
		{
			return false;
		}
		return ReadPodAt(
			blob,
			static_cast<size_t>(header.cubeRecordsOffset) + static_cast<size_t>(cubeIndex) * header.cubeRecordStride,
			outRecord);
	}

	bool ReadTriangleMeshletDescriptor(
		const std::vector<std::byte>& blob,
		const CLodPageHeader& header,
		uint32_t meshletIndex,
		CLodMeshletDescriptor& outDescriptor)
	{
		if (meshletIndex >= header.meshletCount)
		{
			return false;
		}
		return ReadPodAt(
			blob,
			static_cast<size_t>(header.descriptorOffset) + static_cast<size_t>(meshletIndex) * sizeof(CLodMeshletDescriptor),
			outDescriptor);
	}

	void RebasePageGroups(std::vector<std::byte>& page, uint32_t groupBase)
	{
		const auto rebase = [&](int32_t group) { return group >= 0 ? group + static_cast<int32_t>(groupBase) : group; };
		const auto truncated = [] { return std::runtime_error("ClusterLOD: a page to copy into another mesh is truncated"); };
		CLodVoxelPageHeader voxelHeader{};
		if (ReadVoxelPageHeader(page, voxelHeader))
		{
			for (uint32_t clusterIndex = 0; clusterIndex < voxelHeader.clusterCount; ++clusterIndex)
			{
				CLodVoxelClusterRecord cluster{};
				if (!ReadVoxelClusterRecord(page, voxelHeader, clusterIndex, cluster)) throw truncated();
				cluster.refinedGroup = rebase(cluster.refinedGroup);
				StorePod(page, static_cast<size_t>(voxelHeader.descriptorOffset) + static_cast<size_t>(clusterIndex) * voxelHeader.clusterRecordStride, cluster);
			}
			for (uint32_t cubeIndex = 0; cubeIndex < voxelHeader.cubeCount; ++cubeIndex)
			{
				CLodVoxelCubeRecord cube{};
				if (!ReadVoxelCubeRecord(page, voxelHeader, cubeIndex, cube)) throw truncated();
				cube.refinedGroup = rebase(cube.refinedGroup);
				StorePod(page, static_cast<size_t>(voxelHeader.cubeRecordsOffset) + static_cast<size_t>(cubeIndex) * voxelHeader.cubeRecordStride, cube);
			}
			return;
		}
		CLodPageHeader header{};
		if (!ReadTrianglePageHeader(page, header))
		{
			throw std::runtime_error("ClusterLOD: a page to copy into another mesh has an unknown layout");
		}
		for (uint32_t meshletIndex = 0; meshletIndex < header.meshletCount; ++meshletIndex)
		{
			CLodMeshletDescriptor descriptor{};
			if (!ReadTriangleMeshletDescriptor(page, header, meshletIndex, descriptor)) throw truncated();
			descriptor.triangleCountAndRefinedGroup =
				CLodPackTriangleCountAndRefinedGroup(CLodDescTriangleCount(descriptor), rebase(CLodDescRefinedGroupId(descriptor)));
			StorePod(page, static_cast<size_t>(header.descriptorOffset) + static_cast<size_t>(meshletIndex) * sizeof(CLodMeshletDescriptor), descriptor);
		}
	}

	// A cluster's host word (CLOD_PAGE_ATTRIBUTE_HOST_WORDS); 0 when the page has no host-word array.
	uint32_t ReadTriangleHostWord(
		const std::vector<std::byte>& blob,
		const CLodPageHeader& header,
		uint32_t meshletIndex)
	{
		if ((header.attributeMask & CLOD_PAGE_ATTRIBUTE_HOST_WORDS) == 0u || meshletIndex >= header.meshletCount)
		{
			return 0u;
		}
		return ReadUint32At(blob, CLodPageHostWordOffset(header.descriptorOffset, header.meshletCount, meshletIndex));
	}

	bool ReadTriangleAttributeDescriptor(
		const std::vector<std::byte>& blob,
		const CLodPageHeader& header,
		uint32_t meshletIndex,
		uint32_t attributeSetIndex,
		CLodMeshletAttributeDescriptor& outDescriptor)
	{
		if (header.attributeSetCount == 0u || header.attributeDescriptorOffset == 0u ||
			meshletIndex >= header.meshletCount || attributeSetIndex >= header.attributeSetCount)
		{
			return false;
		}
		const size_t descriptorIndex =
			static_cast<size_t>(meshletIndex) * static_cast<size_t>(header.attributeSetCount) + attributeSetIndex;
		return ReadPodAt(
			blob,
			static_cast<size_t>(header.attributeDescriptorOffset) + descriptorIndex * sizeof(CLodMeshletAttributeDescriptor),
			outDescriptor);
	}

	void AppendBitsFromBytes(
		const std::vector<std::byte>& source,
		uint32_t sourceByteOffset,
		uint64_t sourceBitOffset,
		uint64_t bitCount,
		std::vector<uint32_t>& destWords,
		uint64_t& destBitCursor)
	{
		for (uint64_t bitIndex = 0; bitIndex < bitCount; ++bitIndex)
		{
			const uint64_t absoluteSourceBit = static_cast<uint64_t>(sourceByteOffset) * 8ull + sourceBitOffset + bitIndex;
			const size_t sourceByteIndex = static_cast<size_t>(absoluteSourceBit >> 3ull);
			if (sourceByteIndex >= source.size())
			{
				AppendBits(destWords, destBitCursor, 0u, 1u);
				continue;
			}

			const uint32_t sourceBitInByte = static_cast<uint32_t>(absoluteSourceBit & 7ull);
			const uint32_t bitValue = (std::to_integer<uint32_t>(source[sourceByteIndex]) >> sourceBitInByte) & 1u;
			AppendBits(destWords, destBitCursor, bitValue, 1u);
		}
	}

	// A cluster's block as the build stored it beside the group's pages (empty: none). A group's page blobs hold its raw meshlets in
	// order (BuildClusterLODGroupOutput bins them sequentially), so the raw index is the page's first meshlet plus the local one.
	std::span<const std::byte> FindMeshletBlock(
		const ClusterLODBuildState& state,
		const std::vector<std::vector<std::vector<std::byte>>>& perGroupBlocks,
		uint32_t groupIndex,
		uint32_t sourcePageIndex,
		uint32_t sourceMeshletIndex)
	{
		if (groupIndex >= perGroupBlocks.size() || perGroupBlocks[groupIndex].empty() ||
			groupIndex >= state.groupPageBlobs.size())
		{
			return {};
		}
		uint32_t rawMeshlet = sourceMeshletIndex;
		const std::vector<std::vector<std::byte>>& pages = state.groupPageBlobs[groupIndex];
		for (uint32_t page = 0; page < sourcePageIndex && page < pages.size(); ++page)
		{
			rawMeshlet += ReadUint32At(pages[page], offsetof(CLodPageHeader, meshletCount));
		}
		const std::vector<std::vector<std::byte>>& blocks = perGroupBlocks[groupIndex];
		return rawMeshlet < blocks.size() ? std::span<const std::byte>(blocks[rawMeshlet]) : std::span<const std::byte>{};
	}

	// The page from a block's offset on, for a page that already holds its blocks: an assembly repacks its parts' finished pages.
	// Empty when the cluster has none.
	std::span<const std::byte> PageFromBlock(
		const std::vector<std::byte>& page,
		uint32_t attributeBit,
		uint32_t CLodMeshletAttributeDescriptor::* blockOffset,
		uint32_t meshletIndex)
	{
		CLodPageHeader header{};
		CLodMeshletAttributeDescriptor uvDesc{};
		if (!ReadTrianglePageHeader(page, header) || (header.attributeMask & attributeBit) == 0u ||
			!ReadTriangleAttributeDescriptor(page, header, meshletIndex, 0u, uvDesc) ||
			uvDesc.*blockOffset == 0u || uvDesc.*blockOffset >= page.size())
		{
			return {};
		}
		return std::span<const std::byte>(page).subspan(uvDesc.*blockOffset);
	}

	// Stage 6 step 2: the remap block of a cluster of a group's page blob (empty: none).
	std::span<const std::byte> FindMeshletUvRemap(
		const ClusterLODBuildState& state,
		uint32_t groupIndex,
		uint32_t sourcePageIndex,
		uint32_t sourceMeshletIndex)
	{
		if (const std::span<const std::byte> block = FindMeshletBlock(state, state.meshletUvRemaps, groupIndex, sourcePageIndex, sourceMeshletIndex); !block.empty())
		{
			return block;
		}
		const std::span<const std::byte> rest = PageFromBlock(state.groupPageBlobs[groupIndex][sourcePageIndex],
			CLOD_PAGE_ATTRIBUTE_UV_REMAP, &CLodMeshletAttributeDescriptor::uvRemapOffset, sourceMeshletIndex);
		const uint32_t size = clod_uv_remap::BlockSize(rest);
		return size <= rest.size() ? rest.first(size) : std::span<const std::byte>{};
	}

	// Stage 6 step 3: the normal spread block of a cluster of a group's page blob (empty: none).
	std::span<const std::byte> FindMeshletNormalSpread(
		const ClusterLODBuildState& state,
		uint32_t groupIndex,
		uint32_t sourcePageIndex,
		uint32_t sourceMeshletIndex,
		uint32_t vertexCount)
	{
		if (const std::span<const std::byte> block = FindMeshletBlock(state, state.meshletNormalSpreads, groupIndex, sourcePageIndex, sourceMeshletIndex); !block.empty())
		{
			return block;
		}
		const std::span<const std::byte> rest = PageFromBlock(state.groupPageBlobs[groupIndex][sourcePageIndex],
			CLOD_PAGE_ATTRIBUTE_NORMAL_SPREAD, &CLodMeshletAttributeDescriptor::normalSpreadOffset, sourceMeshletIndex);
		const uint32_t size = clod_normal_spread::BlockSize(vertexCount);
		return size <= rest.size() ? rest.first(size) : std::span<const std::byte>{};
	}

	TriangleMeshPageBuildTotals ComputeTriangleMeshPageTotals(
		const ClusterLODBuildState& state,
		std::span<const TriangleMeshPageSegmentRef> segments,
		uint32_t attributeMask,
		uint32_t attributeSetCount)
	{
		TriangleMeshPageBuildTotals totals{};
		totals.attributeBitsPerSet.assign(attributeSetCount, 0ull);
		totals.counts.attributeMask = attributeMask;
		totals.counts.attributeSets = attributeSetCount;

		for (const TriangleMeshPageSegmentRef& segment : segments)
		{
			if (segment.groupIndex >= state.groupPageBlobs.size() ||
				segment.sourcePageIndex >= state.groupPageBlobs[segment.groupIndex].size())
			{
				continue;
			}

			const std::vector<std::byte>& blob = state.groupPageBlobs[segment.groupIndex][segment.sourcePageIndex];
			CLodPageHeader header{};
			if (!ReadTrianglePageHeader(blob, header))
			{
				continue;
			}

			for (uint32_t localMeshlet = 0; localMeshlet < segment.meshletCount; ++localMeshlet)
			{
				const uint32_t sourceMeshletIndex = segment.firstMeshletInPage + localMeshlet;
				CLodMeshletDescriptor desc{};
				if (!ReadTriangleMeshletDescriptor(blob, header, sourceMeshletIndex, desc))
				{
					continue;
				}

				const uint32_t vertexCount = CLodDescVertexCount(desc);
				totals.counts.meshlets++;
				totals.counts.vertices += vertexCount;
				totals.counts.triangles += CLodDescTriangleCount(desc);
				totals.counts.bones += CLodDescBoneCount(desc);
				if (attributeSetCount > 0u)
				{
					totals.uvRemapBytes += static_cast<uint32_t>(FindMeshletUvRemap(state, segment.groupIndex, segment.sourcePageIndex, sourceMeshletIndex).size());
					totals.normalSpreadBytes += static_cast<uint32_t>(FindMeshletNormalSpread(state, segment.groupIndex, segment.sourcePageIndex, sourceMeshletIndex, vertexCount).size());
				}

				for (uint32_t attributeSetIndex = 0; attributeSetIndex < attributeSetCount; ++attributeSetIndex)
				{
					CLodMeshletAttributeDescriptor uvDesc{};
					if (attributeSetIndex < header.attributeSetCount &&
						ReadTriangleAttributeDescriptor(blob, header, sourceMeshletIndex, attributeSetIndex, uvDesc))
					{
						totals.attributeBitsPerSet[attributeSetIndex] +=
							static_cast<uint64_t>(vertexCount) *
							static_cast<uint64_t>(CLodAttributeDescBitsX(uvDesc) + CLodAttributeDescBitsY(uvDesc));
					}
					else
					{
						totals.attributeBitsPerSet[attributeSetIndex] += static_cast<uint64_t>(vertexCount) * 2ull;
					}
				}
			}
		}

		return totals;
	}

	std::vector<std::byte> BuildPackedTriangleMeshPageBlob(
		const ClusterLODBuildState& state,
		std::span<const TriangleMeshPageSegmentRef> segments,
		uint32_t attributeMask,
		uint32_t attributeSetCount)
	{
		const TriangleMeshPageBuildTotals totals = ComputeTriangleMeshPageTotals(state, segments, attributeMask, attributeSetCount);
		if (totals.counts.meshlets == 0u)
		{
			return {};
		}

		const bool pageHasNormals = (attributeMask & CLOD_PAGE_ATTRIBUTE_NORMAL) != 0u;
		const bool pageHasTangentFrames = (attributeMask & CLOD_PAGE_ATTRIBUTE_TANGENT_FRAME) != 0u;
		const bool pageHasColors = (attributeMask & CLOD_PAGE_ATTRIBUTE_COLOR) != 0u;
		const bool pageHasJoints = (attributeMask & CLOD_PAGE_ATTRIBUTE_JOINTS) != 0u;
		const bool pageHasWeights = (attributeMask & CLOD_PAGE_ATTRIBUTE_WEIGHTS) != 0u;
		const bool pageHasAttributeSets = attributeSetCount > 0u;
		// Some source page had host words (the traits' mask is the union of the source pages'): the repacked page carries the
		// array for all its clusters, 0 for those whose source page had none.
		const bool pageHasHostWords = (attributeMask & CLOD_PAGE_ATTRIBUTE_HOST_WORDS) != 0u;

		CLodTrianglePageCounts counts = totals.Counts();
		std::vector<uint32_t> attributeBitstreamOffsets(attributeSetCount, 0u);
		CLodTrianglePagePlan plan = CLodPlanTrianglePage(counts, attributeBitstreamOffsets);
		// Stage 6 step 2: remap blocks after the triangle stream (word multiples, so each starts aligned). A page whose segments alone
		// come close to the page size (packing splits only between segments) keeps its geometry and drops its remaps, so its clusters
		// draw with their corner UVs. Stage 6 step 3: the normal spread blocks after them, on the same terms.
		const auto includeBlocks = [&](uint32_t CLodTrianglePageCounts::* words, uint32_t bytes, const char* what)
		{
			if (bytes == 0u) return false;
			CLodTrianglePageCounts withBlocks = counts;
			withBlocks.*words = bytes / 4u;
			const CLodTrianglePagePlan candidate = CLodPlanTrianglePage(withBlocks);
			if (candidate.totalBytes > CLOD_PAGE_SIZE)
			{
				spdlog::warn("ClusterLOD: a page of {} clusters drops {} bytes of {} blocks that do not fit", counts.meshlets, bytes, what);
				return false;
			}
			counts = withBlocks;
			plan = candidate;
			return true;
		};
		const bool includeUvRemaps = includeBlocks(&CLodTrianglePageCounts::uvRemapWords, totals.uvRemapBytes, "UV remap");
		const bool includeNormalSpreads = includeBlocks(&CLodTrianglePageCounts::normalSpreadWords, totals.normalSpreadBytes, "normal spread");
		if (plan.totalBytes > CLOD_PAGE_SIZE)
		{
			return {};
		}
		const size_t totalBlobSize = static_cast<size_t>(plan.totalBytes);

		std::vector<std::byte> blob(totalBlobSize, std::byte{ 0 });
		std::vector<CLodMeshletDescriptor> descriptors(counts.meshlets);
		std::vector<uint32_t> hostWords(pageHasHostWords ? counts.meshlets : 0u, 0u);
		std::vector<CLodMeshletAttributeDescriptor> attributeDescriptors(static_cast<size_t>(counts.meshlets) * static_cast<size_t>(attributeSetCount));
		std::vector<std::vector<uint32_t>> uvWordsPerSet(attributeSetCount);
		std::vector<uint64_t> attributeBitCursors(attributeSetCount, 0ull);

		uint32_t outputMeshletIndex = 0u;
		uint32_t positionByteCursor = 0u;
		uint32_t vertexAttributeCursor = 0u;
		uint32_t boneIndexCursor = 0u;
		uint32_t triangleByteCursor = 0u;
		uint32_t uvRemapCursor = 0u;
		uint32_t uvRemapClusters = 0u;
		uint32_t normalSpreadCursor = 0u;
		uint32_t normalSpreadClusters = 0u;

		for (const TriangleMeshPageSegmentRef& segment : segments)
		{
			const std::vector<std::byte>& sourceBlob = state.groupPageBlobs[segment.groupIndex][segment.sourcePageIndex];
			CLodPageHeader sourceHeader{};
			if (!ReadTrianglePageHeader(sourceBlob, sourceHeader))
			{
				continue;
			}

			for (uint32_t localMeshlet = 0; localMeshlet < segment.meshletCount; ++localMeshlet)
			{
				const uint32_t sourceMeshletIndex = segment.firstMeshletInPage + localMeshlet;
				CLodMeshletDescriptor sourceDesc{};
				if (!ReadTriangleMeshletDescriptor(sourceBlob, sourceHeader, sourceMeshletIndex, sourceDesc))
				{
					continue;
				}

				const uint32_t vertexCount = CLodDescVertexCount(sourceDesc);
				const uint32_t triangleCount = CLodDescTriangleCount(sourceDesc);
				const uint32_t positionBytesForMeshlet = vertexCount * CLOD_NATIVE_POSITION_STRIDE_BYTES;
				const uint32_t triangleBytesForMeshlet = triangleCount * 3u;

				CLodMeshletDescriptor& destDesc = descriptors[outputMeshletIndex];
				destDesc = sourceDesc;
				destDesc.positionByteOffset = positionByteCursor;
				destDesc.vertexAttributeOffset = vertexAttributeCursor;
				destDesc.triangleByteOffset = triangleByteCursor;
				destDesc.boneListOffset = boneIndexCursor;
				destDesc.sourceGroupLocalIndex = segment.groupIndex;
				if (pageHasHostWords)
				{
					hostWords[outputMeshletIndex] = ReadTriangleHostWord(sourceBlob, sourceHeader, sourceMeshletIndex);
				}

				auto copyBytes = [&](uint32_t destOffset, uint32_t sourceOffset, uint32_t byteCount)
				{
					if (byteCount == 0u) return;
					if (static_cast<size_t>(sourceOffset) + byteCount > sourceBlob.size() ||
						static_cast<size_t>(destOffset) + byteCount > blob.size())
					{
						throw std::runtime_error("ClusterLOD: a cluster's stream lies outside its page while repacking");
					}
					std::memcpy(blob.data() + destOffset, sourceBlob.data() + sourceOffset, byteCount);
				};

				copyBytes(
					plan.positions + positionByteCursor,
					sourceHeader.positionArrayOffset + sourceDesc.positionByteOffset,
					positionBytesForMeshlet);

				if (pageHasNormals && sourceHeader.normalArrayOffset != 0u)
				{
					copyBytes(
						plan.normals + vertexAttributeCursor * static_cast<uint32_t>(sizeof(uint32_t)),
						sourceHeader.normalArrayOffset + sourceDesc.vertexAttributeOffset * static_cast<uint32_t>(sizeof(uint32_t)),
						vertexCount * static_cast<uint32_t>(sizeof(uint32_t)));
				}
				if (pageHasTangentFrames && sourceHeader.tangentFrameArrayOffset != 0u)
				{
					copyBytes(
						plan.tangentFrames + vertexAttributeCursor * static_cast<uint32_t>(sizeof(uint32_t)),
						sourceHeader.tangentFrameArrayOffset + sourceDesc.vertexAttributeOffset * static_cast<uint32_t>(sizeof(uint32_t)),
						vertexCount * static_cast<uint32_t>(sizeof(uint32_t)));
				}
				if (pageHasColors && sourceHeader.colorArrayOffset != 0u)
				{
					copyBytes(
						plan.colors + vertexAttributeCursor * static_cast<uint32_t>(sizeof(uint32_t)),
						sourceHeader.colorArrayOffset + sourceDesc.vertexAttributeOffset * static_cast<uint32_t>(sizeof(uint32_t)),
						vertexCount * static_cast<uint32_t>(sizeof(uint32_t)));
				}
				else if (pageHasColors)
				{
					// White, as a group's own page fills it for clusters without colours.
					std::memset(blob.data() + plan.colors + vertexAttributeCursor * sizeof(uint32_t), 0xFF, vertexCount * sizeof(uint32_t));
				}
				if (pageHasJoints && sourceHeader.jointArrayOffset != 0u)
				{
					copyBytes(
						plan.joints + vertexAttributeCursor * static_cast<uint32_t>(sizeof(DirectX::XMUINT4)) * 2u,
						sourceHeader.jointArrayOffset + sourceDesc.vertexAttributeOffset * static_cast<uint32_t>(sizeof(DirectX::XMUINT4)) * 2u,
						vertexCount * static_cast<uint32_t>(sizeof(DirectX::XMUINT4)) * 2u);
				}
				if (pageHasWeights && sourceHeader.weightArrayOffset != 0u)
				{
					copyBytes(
						plan.weights + vertexAttributeCursor * static_cast<uint32_t>(sizeof(DirectX::XMFLOAT4)) * 2u,
						sourceHeader.weightArrayOffset + sourceDesc.vertexAttributeOffset * static_cast<uint32_t>(sizeof(DirectX::XMFLOAT4)) * 2u,
						vertexCount * static_cast<uint32_t>(sizeof(DirectX::XMFLOAT4)) * 2u);
				}
				const uint32_t sourceBoneCount = CLodDescBoneCount(sourceDesc);
				if (sourceBoneCount != 0u && sourceHeader.boneIndexStreamOffset != 0u)
				{
					copyBytes(
						plan.bones + boneIndexCursor * static_cast<uint32_t>(sizeof(uint32_t)),
						sourceHeader.boneIndexStreamOffset + sourceDesc.boneListOffset * static_cast<uint32_t>(sizeof(uint32_t)),
						sourceBoneCount * static_cast<uint32_t>(sizeof(uint32_t)));
				}
				copyBytes(
					plan.triangles + triangleByteCursor,
					sourceHeader.triangleStreamOffset + sourceDesc.triangleByteOffset,
					triangleBytesForMeshlet);

				for (uint32_t attributeSetIndex = 0; attributeSetIndex < attributeSetCount; ++attributeSetIndex)
				{
					CLodMeshletAttributeDescriptor destUvDesc{};
					destUvDesc.bitOffset = static_cast<uint32_t>(attributeBitCursors[attributeSetIndex]);
					if (attributeSetIndex < sourceHeader.attributeSetCount &&
						ReadTriangleAttributeDescriptor(sourceBlob, sourceHeader, sourceMeshletIndex, attributeSetIndex, destUvDesc))
					{
						const uint32_t sourceAttributeStreamOffset = ReadUint32At(
							sourceBlob,
							static_cast<size_t>(sourceHeader.attributeBitstreamDirectoryOffset) + static_cast<size_t>(attributeSetIndex) * sizeof(uint32_t));
						const uint64_t sourceUvBitOffset = destUvDesc.bitOffset;
						destUvDesc.bitOffset = static_cast<uint32_t>(attributeBitCursors[attributeSetIndex]);
						const uint64_t bitCount =
							static_cast<uint64_t>(vertexCount) *
							static_cast<uint64_t>(CLodAttributeDescBitsX(destUvDesc) + CLodAttributeDescBitsY(destUvDesc));
						AppendBitsFromBytes(sourceBlob, sourceAttributeStreamOffset, sourceUvBitOffset, bitCount, uvWordsPerSet[attributeSetIndex], attributeBitCursors[attributeSetIndex]);
					}
					else
					{
						destUvDesc.scaleX = 0.0f;
						destUvDesc.scaleY = 0.0f;
						destUvDesc.componentBits = CLodPackComponentBits(1u, 1u, 0u);
						for (uint32_t vertexIndex = 0; vertexIndex < vertexCount; ++vertexIndex)
						{
							AppendBits(uvWordsPerSet[attributeSetIndex], attributeBitCursors[attributeSetIndex], 0u, 1u);
							AppendBits(uvWordsPerSet[attributeSetIndex], attributeBitCursors[attributeSetIndex], 0u, 1u);
						}
					}
					// Offsets within the source page; the blocks written below set this page's.
					destUvDesc.uvRemapOffset = 0u;
					destUvDesc.normalSpreadOffset = 0u;
					attributeDescriptors[static_cast<size_t>(outputMeshletIndex) * static_cast<size_t>(attributeSetCount) + attributeSetIndex] = destUvDesc;
				}
				if (includeUvRemaps)
				{
					if (const std::span<const std::byte> remap = FindMeshletUvRemap(state, segment.groupIndex, segment.sourcePageIndex, sourceMeshletIndex); !remap.empty())
					{
						const uint32_t blockOffset = plan.uvRemaps + uvRemapCursor;
						std::memcpy(blob.data() + blockOffset, remap.data(), remap.size());
						attributeDescriptors[static_cast<size_t>(outputMeshletIndex) * static_cast<size_t>(attributeSetCount)].uvRemapOffset = blockOffset;
						uvRemapCursor += static_cast<uint32_t>(remap.size());
						++uvRemapClusters;
					}
				}
				if (includeNormalSpreads && attributeSetCount > 0u)
				{
					if (const std::span<const std::byte> spread = FindMeshletNormalSpread(state, segment.groupIndex, segment.sourcePageIndex, sourceMeshletIndex, vertexCount); !spread.empty())
					{
						const uint32_t blockOffset = plan.normalSpreads + normalSpreadCursor;
						std::memcpy(blob.data() + blockOffset, spread.data(), spread.size());
						attributeDescriptors[static_cast<size_t>(outputMeshletIndex) * static_cast<size_t>(attributeSetCount)].normalSpreadOffset = blockOffset;
						normalSpreadCursor += static_cast<uint32_t>(spread.size());
						++normalSpreadClusters;
					}
				}

				positionByteCursor += positionBytesForMeshlet;
				vertexAttributeCursor += vertexCount;
				boneIndexCursor += sourceBoneCount;
				triangleByteCursor += triangleBytesForMeshlet;
				outputMeshletIndex++;
			}
		}

		std::memcpy(blob.data() + plan.descriptors, descriptors.data(), descriptors.size() * sizeof(CLodMeshletDescriptor));
		if (pageHasHostWords)
		{
			std::memcpy(blob.data() + plan.hostWords, hostWords.data(), hostWords.size() * sizeof(uint32_t));
		}
		if (pageHasAttributeSets)
		{
			std::memcpy(blob.data() + plan.attributeDescriptors, attributeDescriptors.data(), attributeDescriptors.size() * sizeof(CLodMeshletAttributeDescriptor));
			std::memcpy(blob.data() + plan.attributeDirectory, attributeBitstreamOffsets.data(), static_cast<size_t>(attributeSetCount) * sizeof(uint32_t));
			for (uint32_t attributeSetIndex = 0; attributeSetIndex < attributeSetCount; ++attributeSetIndex)
			{
				if (!uvWordsPerSet[attributeSetIndex].empty())
				{
					std::memcpy(
						blob.data() + attributeBitstreamOffsets[attributeSetIndex],
						uvWordsPerSet[attributeSetIndex].data(),
						uvWordsPerSet[attributeSetIndex].size() * sizeof(uint32_t));
				}
			}
		}

		counts.attributeMask |= (uvRemapClusters != 0u ? CLOD_PAGE_ATTRIBUTE_UV_REMAP : 0u) |
			(normalSpreadClusters != 0u ? CLOD_PAGE_ATTRIBUTE_NORMAL_SPREAD : 0u);
		const CLodPageHeader header = CLodMakeTrianglePageHeader(counts, plan);
		std::memcpy(blob.data(), &header, sizeof(CLodPageHeader));

		return blob;
	}

	CLodVoxelPageCounts ComputeVoxelMeshPageTotals(
		const ClusterLODBuildState& state,
		std::span<const PagePackingSegmentRef> segments)
	{
		CLodVoxelPageCounts totals{};
		for (const PagePackingSegmentRef& segment : segments)
		{
			if (segment.groupIndex >= state.groupPageBlobs.size() ||
				segment.sourcePageIndex >= state.groupPageBlobs[segment.groupIndex].size())
			{
				continue;
			}

			const std::vector<std::byte>& sourceBlob = state.groupPageBlobs[segment.groupIndex][segment.sourcePageIndex];
			CLodVoxelPageHeader sourceHeader{};
			if (!ReadVoxelPageHeader(sourceBlob, sourceHeader) ||
				segment.firstMeshletInPage + segment.meshletCount > sourceHeader.clusterCount)
			{
				continue;
			}

			for (uint32_t localCluster = 0; localCluster < segment.meshletCount; ++localCluster)
			{
				CLodVoxelClusterRecord cluster{};
				if (!ReadVoxelClusterRecord(sourceBlob, sourceHeader, segment.firstMeshletInPage + localCluster, cluster))
				{
					continue;
				}
				totals.clusters++;
				totals.cubes += cluster.cubeCount;
				totals.bones += CLodVoxelClusterBoneCount(cluster);
				for (uint32_t cubeOffset = 0; cubeOffset < cluster.cubeCount; ++cubeOffset)
				{
					CLodVoxelCubeRecord cube{};
					if (ReadVoxelCubeRecord(sourceBlob, sourceHeader, cluster.firstCube + cubeOffset, cube))
					{
						totals.attributes += CountVoxelAttributeSamples(cube.occupancyMask);
					}
				}
			}
		}
		return totals;
	}

	std::vector<std::byte> BuildPackedVoxelMeshPageBlob(
		const ClusterLODBuildState& state,
		std::span<const PagePackingSegmentRef> segments)
	{
		const CLodVoxelPageCounts counts = ComputeVoxelMeshPageTotals(state, segments);
		if (counts.clusters == 0u || counts.cubes == 0u)
		{
			return {};
		}
		const CLodVoxelPagePlan plan = CLodPlanVoxelPage(counts);
		if (plan.totalBytes > CLOD_PAGE_SIZE)
		{
			return {};
		}

		std::vector<std::byte> blob(static_cast<size_t>(plan.totalBytes), std::byte{ 0 });
		StorePod(blob, 0u, CLodMakeVoxelPageHeader(counts, plan));

		uint32_t outputClusterIndex = 0u;
		uint32_t outputCubeIndex = 0u;
		uint32_t outputAttributeIndex = 0u;
		uint32_t outputBoneIndex = 0u;
		for (const PagePackingSegmentRef& segment : segments)
		{
			if (segment.groupIndex >= state.groupPageBlobs.size() ||
				segment.sourcePageIndex >= state.groupPageBlobs[segment.groupIndex].size())
			{
				continue;
			}

			const std::vector<std::byte>& sourceBlob = state.groupPageBlobs[segment.groupIndex][segment.sourcePageIndex];
			CLodVoxelPageHeader sourceHeader{};
			if (!ReadVoxelPageHeader(sourceBlob, sourceHeader) ||
				segment.firstMeshletInPage + segment.meshletCount > sourceHeader.clusterCount)
			{
				continue;
			}

			for (uint32_t localCluster = 0; localCluster < segment.meshletCount; ++localCluster)
			{
				CLodVoxelClusterRecord sourceCluster{};
				if (!ReadVoxelClusterRecord(sourceBlob, sourceHeader, segment.firstMeshletInPage + localCluster, sourceCluster))
				{
					continue;
				}

				const uint32_t outputFirstCube = outputCubeIndex;
				CLodVoxelClusterRecord outputCluster = sourceCluster;
				outputCluster.firstCube = outputFirstCube;
				outputCluster.boneListOffset = outputBoneIndex;
				StorePod(blob, plan.clusterRecords + outputClusterIndex * sizeof(CLodVoxelClusterRecord), outputCluster);
				outputClusterIndex++;

				const uint32_t clusterBoneCount = CLodVoxelClusterBoneCount(sourceCluster);
				if (clusterBoneCount != 0u && sourceHeader.boneIndexStreamOffset != 0u)
				{
					const size_t sourceBoneOffset = static_cast<size_t>(sourceHeader.boneIndexStreamOffset) +
						static_cast<size_t>(sourceCluster.boneListOffset) * sizeof(uint32_t);
					const size_t boneBytes = static_cast<size_t>(clusterBoneCount) * sizeof(uint32_t);
					if (sourceBoneOffset + boneBytes <= sourceBlob.size())
					{
						std::memcpy(
							blob.data() + plan.bones + static_cast<size_t>(outputBoneIndex) * sizeof(uint32_t),
							sourceBlob.data() + sourceBoneOffset,
							boneBytes);
						outputBoneIndex += clusterBoneCount;
					}
				}

				for (uint32_t cubeOffset = 0; cubeOffset < sourceCluster.cubeCount; ++cubeOffset)
				{
					CLodVoxelCubeRecord sourceCube{};
					if (!ReadVoxelCubeRecord(sourceBlob, sourceHeader, sourceCluster.firstCube + cubeOffset, sourceCube))
					{
						continue;
					}

					const uint32_t outputFirstAttribute = outputAttributeIndex;
					const uint32_t attributeCount = CountVoxelAttributeSamples(sourceCube.occupancyMask);
					CLodVoxelCubeRecord outputCube = sourceCube;
					outputCube.firstAttribute = outputFirstAttribute;
					StorePod(blob, plan.cubeRecords + outputCubeIndex * sizeof(CLodVoxelCubeRecord), outputCube);

					const size_t sourceAttributeOffset =
						static_cast<size_t>(sourceHeader.attributeSamplesOffset) +
						static_cast<size_t>(sourceCube.firstAttribute) * sourceHeader.attributeSampleStride;
					const size_t destAttributeOffset =
						static_cast<size_t>(plan.attributeSamples) +
						static_cast<size_t>(outputFirstAttribute) * sizeof(CLodVoxelAttributeSample);
					const size_t attributeBytes =
						static_cast<size_t>(attributeCount) * sizeof(CLodVoxelAttributeSample);
					if (sourceAttributeOffset + attributeBytes <= sourceBlob.size() &&
						destAttributeOffset + attributeBytes <= blob.size())
					{
						std::memcpy(blob.data() + destAttributeOffset, sourceBlob.data() + sourceAttributeOffset, attributeBytes);
					}

					outputCubeIndex++;
					outputAttributeIndex += attributeCount;
				}
			}
		}

		return blob;
	}

	template <class PageTraits, class ReadTraitsFn, class MergeTraitsFn, class ComputeSizeFn, class BuildPageFn>
	void FinalizeRepresentationPagePacking(
		ClusterLODBuildState& state,
		std::span<const uint32_t> groupOrder,
		std::span<const uint8_t> rootGroups,
		bool packVoxelGroups,
		std::vector<std::vector<std::byte>>& outMeshPageBlobs,
		std::vector<std::vector<uint32_t>>& groupReferencedPages,
		ReadTraitsFn readTraits,
		MergeTraitsFn mergeTraits,
		ComputeSizeFn computeSize,
		BuildPageFn buildPage)
	{
		std::vector<PagePackingSegmentRef> currentPage;
		PageTraits currentTraits{};
		// The segments of one leaf (ClusterLODLeafSegmentCount) stay together: they come from one page and go to one.
		std::vector<uint8_t> joinsNext(state.segments.size(), 0u);
		for (const ClusterLODNode& node : state.nodes)
		{
			if (node.range.kind != CLOD_NODE_SEGMENT_LEAF)
			{
				continue;
			}
			for (uint32_t s = 0u; s + 1u < ClusterLODLeafSegmentCount(node.range); ++s)
			{
				joinsNext.at(node.range.indexOrOffset + s) = 1u;
			}
		}
		std::vector<PagePackingSegmentRef> unit;

		auto flushPage = [&]()
		{
			if (currentPage.empty())
			{
				return;
			}

			std::vector<std::byte> pageBlob = buildPage(
				state,
				std::span<const PagePackingSegmentRef>(currentPage.data(), currentPage.size()),
				currentTraits);
			if (pageBlob.empty())
			{
				throw std::runtime_error(std::format("ClusterLOD: {} page segments do not fit the page they were packed into", currentPage.size()));
			}

			const uint32_t meshPageIndex = static_cast<uint32_t>(outMeshPageBlobs.size());
			uint32_t pageLocalMeshlet = 0u;
			for (const PagePackingSegmentRef& segment : currentPage)
			{
				if (segment.segmentIndex < state.segments.size())
				{
					ClusterLODGroupSegment& outSegment = state.segments[segment.segmentIndex];
					outSegment.pageIndex = meshPageIndex;
					outSegment.firstMeshletInPage = pageLocalMeshlet;
					if (segment.groupIndex < groupReferencedPages.size())
					{
						groupReferencedPages[segment.groupIndex].push_back(meshPageIndex);
					}
				}
				pageLocalMeshlet += segment.meshletCount;
			}

			outMeshPageBlobs.push_back(std::move(pageBlob));
			currentPage.clear();
			currentTraits = {};
		};

		for (uint32_t groupIndex : groupOrder)
		{
			if (groupIndex >= state.groups.size())
			{
				continue;
			}
			const ClusterLODGroup& group = state.groups[groupIndex];
			const bool isBaseGroup =
				groupIndex < rootGroups.size() && rootGroups[groupIndex];
			const size_t targetPageSize = isBaseGroup
				? 16u * 1024u
				: CLOD_STREAMING_PAGE_SIZE_BYTES;
			const bool isVoxelGroup = (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u;
			if (isVoxelGroup != packVoxelGroups)
			{
				continue;
			}

			const uint32_t segEnd = std::min<uint32_t>(
				group.firstSegment + group.segmentCount,
				static_cast<uint32_t>(state.segments.size()));
			for (uint32_t segmentIndex = group.firstSegment; segmentIndex < segEnd; ++segmentIndex)
			{
				const ClusterLODGroupSegment& segment = state.segments[segmentIndex];
				if (segment.meshletCount == 0u ||
					groupIndex >= state.groupPageBlobs.size() ||
					segment.pageIndex >= state.groupPageBlobs[groupIndex].size())
				{
					continue;
				}

				const std::vector<std::byte>& sourceBlob = state.groupPageBlobs[groupIndex][segment.pageIndex];
				PageTraits sourceTraits{};
				if (!readTraits(sourceBlob, sourceTraits))
				{
					continue;
				}

				PagePackingSegmentRef candidate{};
				candidate.groupIndex = groupIndex;
				candidate.segmentIndex = segmentIndex;
				candidate.sourcePageIndex = segment.pageIndex;
				candidate.firstMeshletInPage = segment.firstMeshletInPage;
				candidate.meshletCount = segment.meshletCount;
				unit.push_back(candidate);
				if (joinsNext[segmentIndex] != 0u)
				{
					continue;
				}

				std::vector<PagePackingSegmentRef> candidatePage = currentPage;
				candidatePage.insert(candidatePage.end(), unit.begin(), unit.end());
				PageTraits candidateTraits = currentPage.empty() ? sourceTraits : currentTraits;
				if (!currentPage.empty())
				{
					mergeTraits(candidateTraits, sourceTraits);
				}

				const size_t candidateSize = computeSize(
					state,
					std::span<const PagePackingSegmentRef>(candidatePage.data(), candidatePage.size()),
					candidateTraits);
				const bool currentPageIsBase =
					!currentPage.empty() &&
					currentPage.front().groupIndex < rootGroups.size() &&
					rootGroups[currentPage.front().groupIndex];
				if ((!currentPage.empty() && currentPageIsBase != isBaseGroup) ||
					(candidateSize > targetPageSize && !currentPage.empty()))
				{
					flushPage();
				}

				if (currentPage.empty())
				{
					currentTraits = sourceTraits;
				}
				else
				{
					mergeTraits(currentTraits, sourceTraits);
				}
				currentPage.insert(currentPage.end(), unit.begin(), unit.end());
				unit.clear();
			}
		}

		flushPage();
	}

	void FinalizeMeshWidePagePacking(
		ClusterLODBuildState& state,
		std::vector<std::vector<std::byte>>& outMeshPageBlobs,
		std::vector<uint32_t>& outGroupPageReferences,
		std::vector<uint32_t>& outGroupPageReferenceOffsets,
		uint32_t& outTrianglePageCount,
		uint32_t& outVoxelPageBase,
		uint32_t& outVoxelPageCount)
	{
		outMeshPageBlobs.clear();
		outGroupPageReferences.clear();
		outGroupPageReferenceOffsets.clear();
		outTrianglePageCount = 0u;
		outVoxelPageBase = 0u;
		outVoxelPageCount = 0u;

		std::vector<std::vector<uint32_t>> groupReferencedPages(state.groups.size());

		std::vector<uint32_t> groupOrder(state.groups.size());
		std::iota(groupOrder.begin(), groupOrder.end(), 0u);
		std::stable_sort(groupOrder.begin(), groupOrder.end(), [&](uint32_t a, uint32_t b)
		{
			const ClusterLODGroup& groupA = state.groups[a];
			const ClusterLODGroup& groupB = state.groups[b];
			if (groupA.depth != groupB.depth) return groupA.depth < groupB.depth;
			if (groupA.parentGroupId != groupB.parentGroupId) return groupA.parentGroupId < groupB.parentGroupId;
			return a < b;
		});

		std::vector<uint32_t> incomingParentCounts(state.groups.size(), 0u);
		for (const ClusterLODGroupSegment& segment : state.segments)
		{
			if (segment.refinedGroup >= 0 &&
				static_cast<uint32_t>(segment.refinedGroup) < incomingParentCounts.size())
			{
				incomingParentCounts[static_cast<uint32_t>(segment.refinedGroup)]++;
			}
		}
		std::vector<uint8_t> rootGroups(state.groups.size(), 0u);
		for (uint32_t groupIndex = 0u; groupIndex < static_cast<uint32_t>(state.groups.size()); ++groupIndex)
		{
			const bool includedInTraversal =
				state.traversalGroupMask.empty() ||
				(groupIndex < state.traversalGroupMask.size() &&
					state.traversalGroupMask[groupIndex] != 0u);
			rootGroups[groupIndex] =
				includedInTraversal && incomingParentCounts[groupIndex] == 0u ? 1u : 0u;
		}
		std::stable_partition(groupOrder.begin(), groupOrder.end(), [&](uint32_t groupIndex)
		{
			return groupIndex < rootGroups.size() && rootGroups[groupIndex];
		});

		struct TrianglePageTraits
		{
			uint32_t attributeMask = 0u;
			uint32_t attributeSetCount = 0u;
		};
		FinalizeRepresentationPagePacking<TrianglePageTraits>(
			state,
			std::span<const uint32_t>(groupOrder.data(), groupOrder.size()),
			std::span<const uint8_t>(rootGroups.data(), rootGroups.size()),
			false,
			outMeshPageBlobs,
			groupReferencedPages,
			[](const std::vector<std::byte>& sourceBlob, TrianglePageTraits& outTraits) -> bool
			{
				CLodPageHeader sourceHeader{};
				if (!ReadTrianglePageHeader(sourceBlob, sourceHeader))
				{
					return false;
				}
				// A page has the block bits when blocks reach it, not when its sources had some.
				outTraits.attributeMask = sourceHeader.attributeMask & ~(CLOD_PAGE_ATTRIBUTE_UV_REMAP | CLOD_PAGE_ATTRIBUTE_NORMAL_SPREAD);
				outTraits.attributeSetCount = sourceHeader.attributeSetCount;
				return true;
			},
			[](TrianglePageTraits& target, const TrianglePageTraits& source)
			{
				target.attributeMask |= source.attributeMask;
				target.attributeSetCount = std::max(target.attributeSetCount, source.attributeSetCount);
			},
			[](const ClusterLODBuildState& packState, std::span<const PagePackingSegmentRef> segments, const TrianglePageTraits& traits) -> size_t
			{
				const TriangleMeshPageBuildTotals candidateTotals = ComputeTriangleMeshPageTotals(
					packState,
					segments,
					traits.attributeMask,
					traits.attributeSetCount);
				return static_cast<size_t>(CLodPlanTrianglePage(candidateTotals.Counts()).totalBytes) + candidateTotals.uvRemapBytes + candidateTotals.normalSpreadBytes;
			},
			[](const ClusterLODBuildState& packState, std::span<const PagePackingSegmentRef> segments, const TrianglePageTraits& traits) -> std::vector<std::byte>
			{
				return BuildPackedTriangleMeshPageBlob(packState, segments, traits.attributeMask, traits.attributeSetCount);
			});

		outTrianglePageCount = static_cast<uint32_t>(outMeshPageBlobs.size());
		outVoxelPageBase = outTrianglePageCount;

		// Stage 6 step 2: what of the remap blocks reached the pages.
		state.uvRemapClustersWritten = 0u;
		state.uvRemapBytesWritten = 0u;
		for (const std::vector<std::byte>& page : outMeshPageBlobs)
		{
			CLodPageHeader header{};
			if (!ReadTrianglePageHeader(page, header) || (header.attributeMask & CLOD_PAGE_ATTRIBUTE_UV_REMAP) == 0u)
			{
				continue;
			}
			for (uint32_t meshlet = 0; meshlet < header.meshletCount; ++meshlet)
			{
				CLodMeshletAttributeDescriptor uvDesc{};
				if (ReadTriangleAttributeDescriptor(page, header, meshlet, 0u, uvDesc) && uvDesc.uvRemapOffset != 0u)
				{
					++state.uvRemapClustersWritten;
					state.uvRemapBytesWritten += clod_uv_remap::BlockSize(
						std::span<const std::byte>(page.data() + uvDesc.uvRemapOffset, page.size() - uvDesc.uvRemapOffset));
				}
			}
		}

		// Stage 6 step 3: what of the normal spread blocks reached the pages.
		state.normalSpreadClustersWritten = 0u;
		state.normalSpreadBytesWritten = 0u;
		for (const std::vector<std::byte>& page : outMeshPageBlobs)
		{
			CLodPageHeader header{};
			if (!ReadTrianglePageHeader(page, header) || (header.attributeMask & CLOD_PAGE_ATTRIBUTE_NORMAL_SPREAD) == 0u)
			{
				continue;
			}
			for (uint32_t meshlet = 0; meshlet < header.meshletCount; ++meshlet)
			{
				CLodMeshletAttributeDescriptor uvDesc{};
				CLodMeshletDescriptor desc{};
				if (ReadTriangleAttributeDescriptor(page, header, meshlet, 0u, uvDesc) && uvDesc.normalSpreadOffset != 0u &&
					ReadTriangleMeshletDescriptor(page, header, meshlet, desc))
				{
					++state.normalSpreadClustersWritten;
					state.normalSpreadBytesWritten += clod_normal_spread::BlockSize(CLodDescVertexCount(desc));
				}
			}
		}

		struct VoxelPageTraits
		{
			uint32_t unused = 0u;
		};
		FinalizeRepresentationPagePacking<VoxelPageTraits>(
			state,
			std::span<const uint32_t>(groupOrder.data(), groupOrder.size()),
			std::span<const uint8_t>(rootGroups.data(), rootGroups.size()),
			true,
			outMeshPageBlobs,
			groupReferencedPages,
			[](const std::vector<std::byte>& sourceBlob, VoxelPageTraits& outTraits) -> bool
			{
				(void)outTraits;
				CLodVoxelPageHeader sourceHeader{};
				return ReadVoxelPageHeader(sourceBlob, sourceHeader);
			},
			[](VoxelPageTraits& target, const VoxelPageTraits& source)
			{
				(void)target;
				(void)source;
			},
			[](const ClusterLODBuildState& packState, std::span<const PagePackingSegmentRef> segments, const VoxelPageTraits&) -> size_t
			{
				return static_cast<size_t>(CLodPlanVoxelPage(ComputeVoxelMeshPageTotals(packState, segments)).totalBytes);
			},
			[](const ClusterLODBuildState& packState, std::span<const PagePackingSegmentRef> segments, const VoxelPageTraits&) -> std::vector<std::byte>
			{
				return BuildPackedVoxelMeshPageBlob(packState, segments);
			});

		outVoxelPageCount = static_cast<uint32_t>(outMeshPageBlobs.size()) - outVoxelPageBase;

		outGroupPageReferenceOffsets.reserve(state.groups.size() + 1ull);
		std::vector<std::unordered_map<uint32_t, uint32_t>> groupPageMapSlots(state.groups.size());
		uint32_t pageMapCursor = 0u;
		for (uint32_t groupIndex = 0; groupIndex < static_cast<uint32_t>(state.groups.size()); ++groupIndex)
		{
			outGroupPageReferenceOffsets.push_back(static_cast<uint32_t>(outGroupPageReferences.size()));
			std::vector<uint32_t>& refs = groupReferencedPages[groupIndex];
			std::sort(refs.begin(), refs.end());
			refs.erase(std::unique(refs.begin(), refs.end()), refs.end());

			ClusterLODGroup& group = state.groups[groupIndex];
			if (refs.empty())
			{
				group.pageMapBase = 0u;
				group.pageCount = 0u;
				continue;
			}

			group.pageMapBase = pageMapCursor;
			group.pageCount = static_cast<uint32_t>(refs.size());
			auto& slotByMeshPage = groupPageMapSlots[groupIndex];
			slotByMeshPage.reserve(refs.size());
			for (uint32_t pageOffset = 0u; pageOffset < static_cast<uint32_t>(refs.size()); ++pageOffset)
			{
				slotByMeshPage.emplace(refs[pageOffset], group.pageMapBase + pageOffset);
			}
			pageMapCursor += group.pageCount;
			outGroupPageReferences.insert(outGroupPageReferences.end(), refs.begin(), refs.end());
		}
		outGroupPageReferenceOffsets.push_back(static_cast<uint32_t>(outGroupPageReferences.size()));

		for (uint32_t groupIndex = 0; groupIndex < static_cast<uint32_t>(state.groups.size()); ++groupIndex)
		{
			const ClusterLODGroup& group = state.groups[groupIndex];
			if (group.pageCount == 0u)
			{
				continue;
			}

			const uint32_t segEnd = std::min<uint32_t>(
				group.firstSegment + group.segmentCount,
				static_cast<uint32_t>(state.segments.size()));
			const auto& slotByMeshPage = groupPageMapSlots[groupIndex];
			for (uint32_t segmentIndex = group.firstSegment; segmentIndex < segEnd; ++segmentIndex)
			{
				ClusterLODGroupSegment& segment = state.segments[segmentIndex];
				if (segment.meshletCount == 0u)
				{
					continue;
				}
				auto slotIt = slotByMeshPage.find(segment.pageIndex);
				if (slotIt != slotByMeshPage.end())
				{
					segment.pageIndex = slotIt->second;
				}
				else
				{
					spdlog::warn(
						"ClusterLOD: group {} segment {} references mesh page {} without a page-map slot",
						groupIndex,
						segmentIndex,
						segment.pageIndex);
				}
			}
		}
	}

}
