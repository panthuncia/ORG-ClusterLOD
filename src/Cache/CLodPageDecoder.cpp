#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/ClusterLODUvRemap.h>
#include <ORGClusterLOD/ClusterLODNormalSpread.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>

namespace org::clod::CLodCache {

namespace {
	// Page bytes come from a std::vector<std::byte> or a mapped file, so nothing here assumes alignment.
	template<typename T>
	T Load(std::span<const std::byte> page, size_t offset)
	{
		T value{};
		std::memcpy(&value, page.data() + offset, sizeof(T));
		return value;
	}

	bool Fail(std::string* outError, std::string message)
	{
		if (outError != nullptr) {
			*outError = std::move(message);
		}
		return false;
	}

	bool RangeFits(uint64_t offset, uint64_t size, uint64_t total)
	{
		return offset <= total && size <= total - offset;
	}

	// The inverse of OctEncodeNormal and PackOctNormalSnorm16 in ClusterLODClustering.cpp.
	DirectX::XMFLOAT3 DecodeOctNormalWord(uint32_t word)
	{
		const auto low = static_cast<int16_t>(word & 0xFFFFu);
		const auto high = static_cast<int16_t>(word >> 16u);
		const float octX = std::max(static_cast<float>(low) / 32767.0f, -1.0f);
		const float octY = std::max(static_cast<float>(high) / 32767.0f, -1.0f);

		float x = octX;
		float y = octY;
		const float z = 1.0f - std::abs(octX) - std::abs(octY);
		if (z < 0.0f) {
			x = (1.0f - std::abs(octY)) * (octX >= 0.0f ? 1.0f : -1.0f);
			y = (1.0f - std::abs(octX)) * (octY >= 0.0f ? 1.0f : -1.0f);
		}
		const float length = std::sqrt(x * x + y * y + z * z);
		if (length <= 0.0f) {
			return { 0.0f, 0.0f, 1.0f };
		}
		return { x / length, y / length, z / length };
	}
}

PageKind GetPageKind(std::span<const std::byte> page)
{
	if (page.size() < sizeof(uint32_t)) {
		return PageKind::Invalid;
	}
	switch (Load<uint32_t>(page, 0)) {
	case CLOD_TRIANGLE_PAGE_MAGIC: return PageKind::Triangle;
	case CLOD_VOXEL_PAGE_MAGIC: return PageKind::Voxel;
	default: return PageKind::Invalid;
	}
}

bool TrianglePage::Parse(std::span<const std::byte> page, TrianglePage& out, std::string* outError)
{
	if (page.size() < sizeof(CLodPageHeader)) {
		return Fail(outError, std::format("triangle page of {} bytes is smaller than its header", page.size()));
	}
	if (GetPageKind(page) != PageKind::Triangle) {
		return Fail(outError, "page does not have the triangle page magic");
	}
	out.m_page = page;
	out.m_header = Load<CLodPageHeader>(page, 0);
	const CLodPageHeader& header = out.m_header;
	if (header.positionFormat != CLOD_POSITION_FORMAT_FLOAT3) {
		return Fail(outError, std::format("unknown position format {}", header.positionFormat));
	}

	// The counts the page was laid out for, from its descriptors. The two descriptor tables' own places need only the cluster and set
	// counts, so they are checked first.
	CLodTrianglePageCounts counts{ .attributeMask = header.attributeMask, .meshlets = header.meshletCount, .uvSets = header.uvSetCount };
	const uint64_t uvDescriptorBytes = uint64_t{ header.meshletCount } * header.uvSetCount * sizeof(CLodMeshletUvDescriptor);
	if (header.meshletCount > page.size() / sizeof(CLodMeshletDescriptor) || header.uvSetCount > page.size() ||
		uvDescriptorBytes > page.size()) {
		return Fail(outError, std::format("{} meshlets with {} UV sets do not fit in a page of {} bytes", header.meshletCount, header.uvSetCount, page.size()));
	}
	const CLodTrianglePagePlan tables = CLodPlanTrianglePage(counts);
	if (header.descriptorOffset != tables.descriptors || header.uvDescriptorOffset != tables.uvDescriptors || tables.positions > page.size()) {
		return Fail(outError, std::format("the descriptor tables of {} meshlets with {} UV sets are not where the format puts them, or do not fit",
			header.meshletCount, header.uvSetCount));
	}
	std::vector<uint64_t> bitsPerSet(header.uvSetCount, 0u);
	for (uint32_t meshletIndex = 0; meshletIndex < header.meshletCount; ++meshletIndex) {
		const TriangleMeshlet meshlet = out.Meshlet(meshletIndex);
		counts.vertices += meshlet.vertexCount;
		counts.triangles += meshlet.triangleCount;
		counts.bones += CLodDescBoneCount(meshlet.descriptor);
		for (uint32_t uvSet = 0; uvSet < header.uvSetCount; ++uvSet) {
			const CLodMeshletUvDescriptor desc = out.UvDescriptor(meshletIndex, uvSet);
			bitsPerSet[uvSet] += uint64_t{ meshlet.vertexCount } * (CLodUvDescBitsU(desc) + CLodUvDescBitsV(desc));
			if (uvSet != 0u) {
				continue;
			}
			std::string blockError;
			if (desc.uvRemapOffset != 0u) {
				if (!out.HasUvRemap() || desc.uvRemapOffset >= page.size() || (desc.uvRemapOffset % 4u) != 0u ||
					!clod_uv_remap::ValidateBlock(page.subspan(desc.uvRemapOffset), meshlet.triangleCount, &blockError)) {
					return Fail(outError, std::format("meshlet {} UV remap block at {}: {}", meshletIndex, desc.uvRemapOffset, blockError));
				}
				counts.uvRemapWords += clod_uv_remap::BlockSize(page.subspan(desc.uvRemapOffset)) / 4u;
			}
			if (desc.normalSpreadOffset != 0u) {
				if (!out.HasNormalSpread() || desc.normalSpreadOffset >= page.size() || (desc.normalSpreadOffset % 4u) != 0u ||
					!clod_normal_spread::ValidateBlock(page.subspan(desc.normalSpreadOffset), meshlet.vertexCount)) {
					return Fail(outError, std::format("meshlet {} normal spread block at {} is malformed", meshletIndex, desc.normalSpreadOffset));
				}
				counts.normalSpreadWords += clod_normal_spread::BlockSize(meshlet.vertexCount) / 4u;
			}
		}
	}

	// The page is what those counts give...
	counts.bitsPerSet = bitsPerSet;
	std::vector<uint32_t> uvBitstreamOffsets(header.uvSetCount, 0u);
	out.m_plan = CLodPlanTrianglePage(counts, uvBitstreamOffsets);
	if (out.m_plan.totalBytes != page.size()) {
		return Fail(outError, std::format("a page of {} meshlets takes {} bytes and has {}", header.meshletCount, out.m_plan.totalBytes, page.size()));
	}
	const CLodPageHeader expected = CLodMakeTrianglePageHeader(counts, out.m_plan);
	if (std::memcmp(&expected, &header, sizeof(header)) != 0) {
		return Fail(outError, std::format("the header of a page of {} meshlets does not give the layout of its {} vertices, {} triangles and {} bones",
			header.meshletCount, counts.vertices, counts.triangles, counts.bones));
	}
	for (uint32_t uvSet = 0; uvSet < header.uvSetCount; ++uvSet) {
		if (Load<uint32_t>(page, out.m_plan.uvDirectory + size_t{ uvSet } * 4u) != uvBitstreamOffsets[uvSet]) {
			return Fail(outError, std::format("UV set {}'s bitstream is not at {}", uvSet, uvBitstreamOffsets[uvSet]));
		}
	}
	// ...and every cluster stays in its sections.
	for (uint32_t meshletIndex = 0; meshletIndex < header.meshletCount; ++meshletIndex) {
		const TriangleMeshlet meshlet = out.Meshlet(meshletIndex);
		const CLodMeshletDescriptor& desc = meshlet.descriptor;
		if (!RangeFits(desc.positionByteOffset, uint64_t{ meshlet.vertexCount } * CLOD_POSITION_FORMAT_FLOAT3_STRIDE_BYTES,
				uint64_t{ counts.vertices } * CLOD_POSITION_FORMAT_FLOAT3_STRIDE_BYTES) ||
			!RangeFits(desc.vertexAttributeOffset, meshlet.vertexCount, counts.vertices)) {
			return Fail(outError, std::format("meshlet {} vertices are outside the page's", meshletIndex));
		}
		if (!RangeFits(desc.triangleByteOffset, uint64_t{ meshlet.triangleCount } * 3u, uint64_t{ counts.triangles } * 3u)) {
			return Fail(outError, std::format("meshlet {} triangles are outside the page's", meshletIndex));
		}
		if (!RangeFits(desc.boneListOffset, CLodDescBoneCount(desc), counts.bones)) {
			return Fail(outError, std::format("meshlet {} bones are outside the page's", meshletIndex));
		}
		for (uint32_t uvSet = 0; uvSet < header.uvSetCount; ++uvSet) {
			const CLodMeshletUvDescriptor uvDesc = out.UvDescriptor(meshletIndex, uvSet);
			if (!RangeFits(uvDesc.uvBitOffset, uint64_t{ meshlet.vertexCount } * (CLodUvDescBitsU(uvDesc) + CLodUvDescBitsV(uvDesc)), bitsPerSet[uvSet])) {
				return Fail(outError, std::format("meshlet {} UV set {} is outside the page's", meshletIndex, uvSet));
			}
		}
	}
	return true;
}

CLodMeshletUvDescriptor TrianglePage::UvDescriptor(uint32_t meshletIndex, uint32_t uvSet) const
{
	return Load<CLodMeshletUvDescriptor>(m_page, static_cast<size_t>(m_header.uvDescriptorOffset) +
		(static_cast<size_t>(meshletIndex) * m_header.uvSetCount + uvSet) * sizeof(CLodMeshletUvDescriptor));
}

std::span<const std::byte> TrianglePage::UvRemapBlock(uint32_t meshletIndex) const
{
	if (!HasUvRemap() || m_header.uvSetCount == 0u || m_header.uvDescriptorOffset == 0u || meshletIndex >= m_header.meshletCount) {
		return {};
	}
	const uint32_t blockOffset = UvDescriptor(meshletIndex, 0u).uvRemapOffset;
	if (blockOffset == 0u || blockOffset >= m_page.size()) {
		return {};
	}
	const std::span<const std::byte> rest = m_page.subspan(blockOffset);
	const uint32_t size = clod_uv_remap::BlockSize(rest);
	return size != 0u && size <= rest.size() ? rest.first(size) : std::span<const std::byte>{};
}

std::span<const std::byte> TrianglePage::NormalSpreadBlock(uint32_t meshletIndex) const
{
	if (!HasNormalSpread() || m_header.uvSetCount == 0u || m_header.uvDescriptorOffset == 0u || meshletIndex >= m_header.meshletCount) {
		return {};
	}
	const uint32_t blockOffset = UvDescriptor(meshletIndex, 0u).normalSpreadOffset;
	if (blockOffset == 0u || blockOffset >= m_page.size()) {
		return {};
	}
	const uint32_t size = clod_normal_spread::BlockSize(Meshlet(meshletIndex).vertexCount);
	const std::span<const std::byte> rest = m_page.subspan(blockOffset);
	return size <= rest.size() ? rest.first(size) : std::span<const std::byte>{};
}

float TrianglePage::NormalSpread(uint32_t meshletIndex, uint32_t vertexIndex) const
{
	const std::span<const std::byte> block = NormalSpreadBlock(meshletIndex);
	return block.empty() ? 0.0f : clod_normal_spread::Decode(clod_normal_spread::VertexByte(block, vertexIndex));
}

uint32_t TrianglePage::HostWord(uint32_t meshletIndex, uint32_t fallback) const
{
	if (!HasHostWords() || meshletIndex >= m_header.meshletCount) {
		return fallback;
	}
	return Load<uint32_t>(m_page, CLodPageHostWordOffset(m_header.descriptorOffset, m_header.meshletCount, meshletIndex));
}

TriangleMeshlet TrianglePage::Meshlet(uint32_t meshletIndex) const
{
	TriangleMeshlet meshlet;
	meshlet.descriptor = Load<CLodMeshletDescriptor>(
		m_page, m_header.descriptorOffset + static_cast<size_t>(meshletIndex) * sizeof(CLodMeshletDescriptor));
	meshlet.vertexCount = CLodDescVertexCount(meshlet.descriptor);
	meshlet.triangleCount = CLodDescTriangleCount(meshlet.descriptor);
	meshlet.refinedGroup = CLodDescRefinedGroupId(meshlet.descriptor);
	return meshlet;
}

DirectX::XMFLOAT3 TrianglePage::Position(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const
{
	return Load<DirectX::XMFLOAT3>(
		m_page,
		static_cast<size_t>(m_header.positionArrayOffset) + meshlet.descriptor.positionByteOffset +
			static_cast<size_t>(vertexIndex) * sizeof(DirectX::XMFLOAT3));
}

DirectX::XMFLOAT3 TrianglePage::Normal(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const
{
	return DecodeOctNormalWord(Load<uint32_t>(
		m_page,
		static_cast<size_t>(m_header.normalArrayOffset) +
			(static_cast<size_t>(meshlet.descriptor.vertexAttributeOffset) + vertexIndex) * sizeof(uint32_t)));
}

std::array<uint8_t, 3> TrianglePage::Triangle(const TriangleMeshlet& meshlet, uint32_t triangleIndex) const
{
	return Load<std::array<uint8_t, 3>>(
		m_page,
		static_cast<size_t>(m_header.triangleStreamOffset) + meshlet.descriptor.triangleByteOffset +
			static_cast<size_t>(triangleIndex) * 3u);
}

DirectX::XMFLOAT2 TrianglePage::Uv(uint32_t meshletIndex, const TriangleMeshlet& meshlet, uint32_t uvSet, uint32_t vertexIndex) const
{
	if (uvSet >= m_header.uvSetCount || m_header.uvDescriptorOffset == 0u || m_header.uvBitstreamDirectoryOffset == 0u) {
		return DirectX::XMFLOAT2(0.0f, 0.0f);
	}
	const CLodMeshletUvDescriptor desc = UvDescriptor(meshletIndex, uvSet);
	const uint32_t bitstreamBase = Load<uint32_t>(m_page, static_cast<size_t>(m_header.uvBitstreamDirectoryOffset) + uvSet * 4u);
	const uint32_t bitsU = CLodUvDescBitsU(desc);
	const uint32_t bitsV = CLodUvDescBitsV(desc);
	uint64_t cursor = static_cast<uint64_t>(bitstreamBase) * 8u + desc.uvBitOffset +
		static_cast<uint64_t>(vertexIndex) * (bitsU + bitsV);
	auto readBits = [&](uint32_t count) -> uint32_t {
		uint32_t value = 0u;
		for (uint32_t bit = 0; bit < count; ++bit, ++cursor) {
			const size_t byte = static_cast<size_t>(cursor >> 3u);
			if (byte >= m_page.size()) break;
			const uint32_t b = (static_cast<uint32_t>(m_page[byte]) >> (cursor & 7u)) & 1u;
			value |= b << bit;
		}
		return value;
	};
	const uint32_t u = readBits(bitsU);
	const uint32_t v = readBits(bitsV);
	(void)meshlet;
	return DirectX::XMFLOAT2(desc.uvMinU + static_cast<float>(u) * desc.uvScaleU, desc.uvMinV + static_cast<float>(v) * desc.uvScaleV);
}

uint32_t TrianglePage::UvComponents(uint32_t meshletIndex, uint32_t uvSet) const
{
	if (uvSet >= m_header.uvSetCount || m_header.uvDescriptorOffset == 0u) {
		return 0u;
	}
	const CLodMeshletUvDescriptor desc = UvDescriptor(meshletIndex, uvSet);
	const uint32_t components = CLodUvDescComponentsWord(desc);
	return components == 0u ? 2u : components;
}

DirectX::XMFLOAT3 TrianglePage::Color(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const
{
	if (!HasColors()) return DirectX::XMFLOAT3(1.0f, 1.0f, 1.0f);
	const uint32_t word = Load<uint32_t>(m_page, static_cast<size_t>(m_header.colorArrayOffset) +
		(static_cast<size_t>(meshlet.descriptor.vertexAttributeOffset) + vertexIndex) * sizeof(uint32_t));
	return DirectX::XMFLOAT3((word & 0xFFu) / 255.0f, ((word >> 8u) & 0xFFu) / 255.0f, ((word >> 16u) & 0xFFu) / 255.0f);
}

std::vector<PageStream> TrianglePage::Streams() const
{
	// In the format's order. An offset of 0 means the section is absent.
	const struct { const char* name; uint32_t offset; } layout[] = {
		{ "header", 0u },
		{ "meshlet_descriptors", m_plan.descriptors },
		{ "host_words", m_plan.hostWords },
		{ "uv_descriptors", m_plan.uvDescriptors },
		{ "positions", m_plan.positions },
		{ "normals", m_plan.normals },
		{ "tangent_frames", m_plan.tangentFrames },
		{ "colors", m_plan.colors },
		{ "joints", m_plan.joints },
		{ "weights", m_plan.weights },
		{ "uvs", m_plan.uvDirectory },
		{ "bone_indices", m_plan.bones },
		{ "triangles", m_plan.triangles },
		{ "uv_remap", m_plan.uvRemaps },
		{ "normal_spread", m_plan.normalSpreads },
	};
	std::vector<PageStream> streams;
	size_t index = 0;
	for (const auto& entry : layout) {
		const size_t current = index++;
		if (current != 0u && entry.offset == 0u) {
			continue;
		}
		uint64_t end = m_page.size();
		for (size_t next = current + 1u; next < std::size(layout); ++next) {
			if (layout[next].offset != 0u) {
				end = layout[next].offset;
				break;
			}
		}
		streams.push_back({ entry.name, end - entry.offset });
	}
	return streams;
}

bool VoxelPage::Parse(std::span<const std::byte> page, VoxelPage& out, std::string* outError)
{
	if (page.size() < sizeof(CLodVoxelPageHeader)) {
		return Fail(outError, std::format("voxel page of {} bytes is smaller than its header", page.size()));
	}
	if (GetPageKind(page) != PageKind::Voxel) {
		return Fail(outError, "page does not have the voxel page magic");
	}
	out.m_page = page;
	out.m_header = Load<CLodVoxelPageHeader>(page, 0);
	const CLodVoxelPageHeader& header = out.m_header;
	if (header.clusterRecordStride != sizeof(CLodVoxelClusterRecord) || header.cubeRecordStride != sizeof(CLodVoxelCubeRecord) ||
		header.attributeSampleStride != sizeof(CLodVoxelAttributeSample)) {
		return Fail(outError, std::format(
			"voxel page strides {}/{}/{} do not match this build",
			header.clusterRecordStride, header.cubeRecordStride, header.attributeSampleStride));
	}
	if (!RangeFits(header.descriptorOffset, static_cast<uint64_t>(header.clusterCount) * sizeof(CLodVoxelClusterRecord), page.size())) {
		return Fail(outError, std::format("{} voxel clusters do not fit in the page", header.clusterCount));
	}
	if (!RangeFits(header.cubeRecordsOffset, static_cast<uint64_t>(header.cubeCount) * sizeof(CLodVoxelCubeRecord), page.size())) {
		return Fail(outError, std::format("{} voxel cubes do not fit in the page", header.cubeCount));
	}

	uint64_t attributeCount = 0;
	for (uint32_t cubeIndex = 0; cubeIndex < header.cubeCount; ++cubeIndex) {
		const CLodVoxelCubeRecord cube = out.Cube(cubeIndex);
		if (cube.firstAttribute != attributeCount) {
			return Fail(outError, std::format(
				"voxel cube {} starts at attribute {} but {} attributes precede it", cubeIndex, cube.firstAttribute, attributeCount));
		}
		attributeCount += static_cast<uint64_t>(std::popcount(cube.occupancyMask));
	}
	if (!RangeFits(header.attributeSamplesOffset, attributeCount * sizeof(CLodVoxelAttributeSample), page.size())) {
		return Fail(outError, std::format("{} voxel attributes do not fit in the page", attributeCount));
	}
	out.m_attributeCount = static_cast<uint32_t>(attributeCount);
	uint32_t boneCount = 0;
	for (uint32_t clusterIndex = 0; clusterIndex < header.clusterCount; ++clusterIndex) {
		const CLodVoxelClusterRecord cluster = out.Cluster(clusterIndex);
		if (static_cast<uint64_t>(cluster.firstCube) + cluster.cubeCount > header.cubeCount) {
			return Fail(outError, std::format(
				"voxel cluster {} cubes [{}, +{}) exceed the page's {}", clusterIndex, cluster.firstCube, cluster.cubeCount, header.cubeCount));
		}
		boneCount += CLodVoxelClusterBoneCount(cluster);
	}
	const CLodVoxelPageCounts counts{ .clusters = header.clusterCount, .cubes = header.cubeCount, .attributes = out.m_attributeCount, .bones = boneCount };
	const CLodVoxelPagePlan plan = CLodPlanVoxelPage(counts);
	const CLodVoxelPageHeader expected = CLodMakeVoxelPageHeader(counts, plan);
	if (plan.totalBytes != page.size() || std::memcmp(&expected, &header, sizeof(header)) != 0) {
		return Fail(outError, std::format("the header of a voxel page of {} bytes does not give the layout of its {} clusters, {} cubes, {} attributes and {} bones",
			page.size(), counts.clusters, counts.cubes, counts.attributes, counts.bones));
	}
	for (uint32_t clusterIndex = 0; clusterIndex < header.clusterCount; ++clusterIndex) {
		const CLodVoxelClusterRecord cluster = out.Cluster(clusterIndex);
		if (!RangeFits(cluster.boneListOffset, CLodVoxelClusterBoneCount(cluster), boneCount)) {
			return Fail(outError, std::format("voxel cluster {} bones are outside the page's", clusterIndex));
		}
	}
	return true;
}

CLodVoxelClusterRecord VoxelPage::Cluster(uint32_t clusterIndex) const
{
	return Load<CLodVoxelClusterRecord>(
		m_page, m_header.descriptorOffset + static_cast<size_t>(clusterIndex) * sizeof(CLodVoxelClusterRecord));
}

CLodVoxelCubeRecord VoxelPage::Cube(uint32_t cubeIndex) const
{
	return Load<CLodVoxelCubeRecord>(
		m_page, m_header.cubeRecordsOffset + static_cast<size_t>(cubeIndex) * sizeof(CLodVoxelCubeRecord));
}

CLodVoxelAttributeSample VoxelPage::Attribute(uint32_t attributeIndex) const
{
	return Load<CLodVoxelAttributeSample>(
		m_page, m_header.attributeSamplesOffset + static_cast<size_t>(attributeIndex) * sizeof(CLodVoxelAttributeSample));
}

std::vector<PageStream> VoxelPage::Streams() const
{
	return {
		{ "header", m_header.descriptorOffset },
		{ "voxel_clusters", static_cast<uint64_t>(m_header.cubeRecordsOffset) - m_header.descriptorOffset },
		{ "voxel_cubes", static_cast<uint64_t>(m_header.attributeSamplesOffset) - m_header.cubeRecordsOffset },
		{ "voxel_attributes", static_cast<uint64_t>(m_header.boneIndexStreamOffset) - m_header.attributeSamplesOffset },
		{ "bone_indices", static_cast<uint64_t>(m_page.size()) - m_header.boneIndexStreamOffset },
	};
}

bool ResolveSegmentMeshPage(
	const ClusterLODPrebuiltData& prebuiltData,
	uint32_t groupIndex,
	const ClusterLODGroupSegment& segment,
	uint32_t& outMeshPageIndex)
{
	if (groupIndex >= prebuiltData.groups.size() || groupIndex + 1u >= prebuiltData.groupPageReferenceOffsets.size()) {
		return false;
	}
	const ClusterLODGroup& group = prebuiltData.groups[groupIndex];
	if (segment.pageIndex < group.pageMapBase || segment.pageIndex - group.pageMapBase >= group.pageCount) {
		return false;
	}
	const uint64_t reference = static_cast<uint64_t>(prebuiltData.groupPageReferenceOffsets[groupIndex]) + (segment.pageIndex - group.pageMapBase);
	if (reference >= prebuiltData.groupPageReferenceOffsets[groupIndex + 1u] || reference >= prebuiltData.groupPageReferences.size()) {
		return false;
	}
	outMeshPageIndex = prebuiltData.groupPageReferences[static_cast<size_t>(reference)];
	return true;
}

}
