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

	// Whether the bones listed for a cluster are of its skeleton slot: the shaders take one skinning row for all of them.
	bool BonesHaveSlot(std::span<const std::byte> page, uint32_t bonesOffset, uint32_t first, uint32_t count, uint32_t slot)
	{
		for (uint32_t bone = first; bone < first + count; ++bone) {
			if (CLodJointNameSlot(Load<CLodJointName>(page, bonesOffset + size_t{ bone } * sizeof(CLodJointName))) != slot) return false;
		}
		return true;
	}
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

void TangentAngleBasis(DirectX::XMFLOAT3 normal, DirectX::XMFLOAT3& tangent, DirectX::XMFLOAT3& bitangent)
{
	const auto normalizedCross = [](DirectX::XMFLOAT3 a, DirectX::XMFLOAT3 b) {
		const DirectX::XMFLOAT3 c{ a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
		const float length = std::sqrt(c.x * c.x + c.y * c.y + c.z * c.z);
		return DirectX::XMFLOAT3{ c.x / length, c.y / length, c.z / length };
	};
	const DirectX::XMFLOAT3 helper = std::abs(normal.z) < 0.999f ? DirectX::XMFLOAT3{ 0.0f, 0.0f, 1.0f } : DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f };
	tangent = normalizedCross(helper, normal);
	bitangent = normalizedCross(tangent, normal);
}

PageKind GetPageKind(std::span<const std::byte> page)
{
	if (page.size() < sizeof(uint32_t)) {
		return PageKind::Invalid;
	}
	switch (Load<uint32_t>(page, 0)) {
	case CLOD_TRIANGLE_PAGE_MAGIC: return PageKind::Triangle;
	case CLOD_VOXEL_PAGE_MAGIC: return PageKind::Voxel;
	case CLOD_HIERARCHY_PAGE_MAGIC: return PageKind::Hierarchy;
	default: return PageKind::Invalid;
	}
}

bool PartSections::Parse(std::span<const std::byte> page, PartSections& out, std::string* outError)
{
	constexpr size_t kPartHeader = sizeof(CLodPageHeader);
	if (GetPageKind(page) == PageKind::Invalid || page.size() < kPartHeader + sizeof(CLodPartPageHeader)) {
		return Fail(outError, std::format("{} bytes that are no page", page.size()));
	}
	if (page.size() > CLOD_PAGE_SIZE) return Fail(outError, std::format("{} bytes, more than a page has", page.size()));
	out.m_page = page;
	out.m_header = CLodCache::Load<CLodPartPageHeader>(page, kPartHeader);
	const CLodPartPageHeader& header = out.m_header;
	out.m_counts = { .directoryEntries = header.directoryEntries, .nodes = header.nodeCount, .skinnedNodes = header.nodeSkinningOffset != 0u ? header.nodeCount : 0u,
		.nodeBones = header.nodeBoneCount, .voxelBoundaries = header.voxelBoundaryCount, .instances = header.instanceCount, .portals = header.portalCount,
		.boneRemaps = header.boneRemapCount, .runs = header.runCount, .links = header.linkCount, .references = header.referenceCount };
	out.m_plan = CLodPlanPartSections(out.m_counts);
	if (out.m_plan.endBytes > page.size()) {
		return Fail(outError, std::format("the part sections take {} bytes of a page of {}", out.m_plan.endBytes, page.size()));
	}
	CLodPartPageHeader expected = CLodMakePartSectionsHeader(out.m_counts, out.m_plan); // fits: the sections are in the page
	expected.owner = header.owner;
	expected.contentStamp = header.contentStamp;
	expected.vertexFlags = header.vertexFlags;
	expected.entry = header.entry;
	expected.flags = header.flags;
	expected.materialSlotCount = header.materialSlotCount;
	if (std::memcmp(&expected, &header, sizeof(header)) != 0) {
		return Fail(outError, "the part header does not give the layout of its counts");
	}
	return true;
}

bool TrianglePage::Parse(std::span<const std::byte> page, TrianglePage& out, std::string* outError)
{
	if (page.size() < sizeof(CLodPageHeader)) {
		return Fail(outError, std::format("triangle page of {} bytes is smaller than its header", page.size()));
	}
	if (GetPageKind(page) != PageKind::Triangle) {
		return Fail(outError, "page does not have the triangle page magic");
	}
	if (!PartSections::Parse(page, out.m_part, outError)) {
		return false;
	}
	out.m_page = page;
	out.m_header = Load<CLodPageHeader>(page, 0);
	const CLodPageHeader& header = out.m_header;
	if (header.positionFormat != CLOD_POSITION_FORMAT_FLOAT3) {
		return Fail(outError, std::format("unknown position format {}", header.positionFormat));
	}

	// The counts the page was laid out for, from its descriptors. The two descriptor tables' own places need only the cluster and set
	// counts, so they are checked first.
	CLodTrianglePageCounts counts{ .part = out.m_part.Counts(), .attributeMask = header.attributeMask, .meshlets = header.meshletCount, .attributeSets = header.attributeSetCount };
	const uint64_t attributeDescriptorBytes = uint64_t{ header.meshletCount } * header.attributeSetCount * sizeof(CLodMeshletAttributeDescriptor);
	if (header.meshletCount > page.size() / sizeof(CLodMeshletDescriptor) || header.attributeSetCount > page.size() ||
		attributeDescriptorBytes > page.size()) {
		return Fail(outError, std::format("{} meshlets with {} attribute sets do not fit in a page of {} bytes", header.meshletCount, header.attributeSetCount, page.size()));
	}
	const CLodTrianglePagePlan tables = CLodPlanTrianglePage(counts);
	if (header.descriptorOffset != tables.descriptors || header.attributeDescriptorOffset != tables.attributeDescriptors || tables.positions > page.size()) {
		return Fail(outError, std::format("the descriptor tables of {} meshlets with {} attribute sets are not where the format puts them, or do not fit",
			header.meshletCount, header.attributeSetCount));
	}
	std::vector<uint64_t> bitsPerSet(header.attributeSetCount, 0u);
	for (uint32_t meshletIndex = 0; meshletIndex < header.meshletCount; ++meshletIndex) {
		const TriangleMeshlet meshlet = out.Meshlet(meshletIndex);
		counts.vertices += meshlet.vertexCount;
		counts.triangles += meshlet.triangleCount;
		counts.bones += CLodDescBoneCount(meshlet.descriptor);
		for (uint32_t attributeSet = 0; attributeSet < header.attributeSetCount; ++attributeSet) {
			const CLodMeshletAttributeDescriptor desc = out.AttributeDescriptor(meshletIndex, attributeSet);
			bitsPerSet[attributeSet] += uint64_t{ meshlet.vertexCount } * (CLodAttributeDescBitsX(desc) + CLodAttributeDescBitsY(desc));
			if (attributeSet != 0u) {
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
	std::vector<uint32_t> attributeBitstreamOffsets(header.attributeSetCount, 0u);
	out.m_plan = CLodPlanTrianglePage(counts, attributeBitstreamOffsets);
	if (out.m_plan.totalBytes != page.size()) {
		return Fail(outError, std::format("a page of {} meshlets takes {} bytes and has {}", header.meshletCount, out.m_plan.totalBytes, page.size()));
	}
	const CLodPageHeader expected = CLodMakeTrianglePageHeader(counts, out.m_plan);
	if (std::memcmp(&expected, &header, sizeof(header)) != 0) {
		return Fail(outError, std::format("the header of a page of {} meshlets does not give the layout of its {} vertices, {} triangles and {} bones",
			header.meshletCount, counts.vertices, counts.triangles, counts.bones));
	}
	for (uint32_t attributeSet = 0; attributeSet < header.attributeSetCount; ++attributeSet) {
		if (Load<uint32_t>(page, out.m_plan.attributeDirectory + size_t{ attributeSet } * 4u) != attributeBitstreamOffsets[attributeSet]) {
			return Fail(outError, std::format("attribute set {}'s bitstream is not at {}", attributeSet, attributeBitstreamOffsets[attributeSet]));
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
		// The accessors take a triangle's corners as vertex indices.
		const std::span<const std::byte> corners = page.subspan(size_t{ header.triangleStreamOffset } + desc.triangleByteOffset, size_t{ meshlet.triangleCount } * 3u);
		if (std::ranges::any_of(corners, [&](std::byte corner) { return std::to_integer<uint32_t>(corner) >= meshlet.vertexCount; })) {
			return Fail(outError, std::format("meshlet {} has a triangle with a vertex past its {}", meshletIndex, meshlet.vertexCount));
		}
		if (!RangeFits(CLodDescBoneListOffset(desc), CLodDescBoneCount(desc), counts.bones)) {
			return Fail(outError, std::format("meshlet {} bones are outside the page's", meshletIndex));
		}
		if (!BonesHaveSlot(page, header.boneIndexStreamOffset, CLodDescBoneListOffset(desc), CLodDescBoneCount(desc), CLodDescSkeletonSlot(desc))) {
			return Fail(outError, std::format("meshlet {} names a bone of another skeleton", meshletIndex));
		}
		for (uint32_t attributeSet = 0; attributeSet < header.attributeSetCount; ++attributeSet) {
			const CLodMeshletAttributeDescriptor attributeDesc = out.AttributeDescriptor(meshletIndex, attributeSet);
			if (!RangeFits(attributeDesc.bitOffset, uint64_t{ meshlet.vertexCount } * (CLodAttributeDescBitsX(attributeDesc) + CLodAttributeDescBitsY(attributeDesc)), bitsPerSet[attributeSet])) {
				return Fail(outError, std::format("meshlet {} attribute set {} is outside the page's", meshletIndex, attributeSet));
			}
		}
	}
	return true;
}

CLodMeshletAttributeDescriptor TrianglePage::AttributeDescriptor(uint32_t meshletIndex, uint32_t attributeSet) const
{
	return Load<CLodMeshletAttributeDescriptor>(m_page, static_cast<size_t>(m_header.attributeDescriptorOffset) +
		(static_cast<size_t>(meshletIndex) * m_header.attributeSetCount + attributeSet) * sizeof(CLodMeshletAttributeDescriptor));
}

std::span<const std::byte> TrianglePage::UvRemapBlock(uint32_t meshletIndex) const
{
	if (!HasUvRemap() || m_header.attributeSetCount == 0u || m_header.attributeDescriptorOffset == 0u || meshletIndex >= m_header.meshletCount) {
		return {};
	}
	const uint32_t blockOffset = AttributeDescriptor(meshletIndex, 0u).uvRemapOffset;
	if (blockOffset == 0u || blockOffset >= m_page.size()) {
		return {};
	}
	const std::span<const std::byte> rest = m_page.subspan(blockOffset);
	const uint32_t size = clod_uv_remap::BlockSize(rest);
	return size != 0u && size <= rest.size() ? rest.first(size) : std::span<const std::byte>{};
}

std::span<const std::byte> TrianglePage::NormalSpreadBlock(uint32_t meshletIndex) const
{
	if (!HasNormalSpread() || m_header.attributeSetCount == 0u || m_header.attributeDescriptorOffset == 0u || meshletIndex >= m_header.meshletCount) {
		return {};
	}
	const uint32_t blockOffset = AttributeDescriptor(meshletIndex, 0u).normalSpreadOffset;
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

DirectX::XMFLOAT4 TrianglePage::Tangent(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const
{
	if (!HasTangentFrames()) {
		return { 1.0f, 0.0f, 0.0f, 0.0f };
	}
	const uint32_t word = Load<uint32_t>(
		m_page, m_plan.tangentFrames + (static_cast<size_t>(meshlet.descriptor.vertexAttributeOffset) + vertexIndex) * sizeof(uint32_t));
	const float angle = static_cast<float>(word & 0xFFFFu) / 65535.0f * 6.28318530718f;
	DirectX::XMFLOAT3 t, b;
	TangentAngleBasis(Normal(meshlet, vertexIndex), t, b);
	const float c = std::cos(angle), s = std::sin(angle);
	return { t.x * c + b.x * s, t.y * c + b.y * s, t.z * c + b.z * s, (word & (1u << 16u)) != 0u ? -1.0f : 1.0f };
}

std::array<uint8_t, 3> TrianglePage::Triangle(const TriangleMeshlet& meshlet, uint32_t triangleIndex) const
{
	return Load<std::array<uint8_t, 3>>(
		m_page,
		static_cast<size_t>(m_header.triangleStreamOffset) + meshlet.descriptor.triangleByteOffset +
			static_cast<size_t>(triangleIndex) * 3u);
}

DirectX::XMFLOAT2 TrianglePage::Attribute(uint32_t meshletIndex, const TriangleMeshlet& meshlet, uint32_t attributeSet, uint32_t vertexIndex) const
{
	if (attributeSet >= m_header.attributeSetCount || m_header.attributeDescriptorOffset == 0u || m_header.attributeBitstreamDirectoryOffset == 0u) {
		return DirectX::XMFLOAT2(0.0f, 0.0f);
	}
	const CLodMeshletAttributeDescriptor desc = AttributeDescriptor(meshletIndex, attributeSet);
	const uint32_t bitstreamBase = Load<uint32_t>(m_page, static_cast<size_t>(m_header.attributeBitstreamDirectoryOffset) + attributeSet * 4u);
	const uint32_t bitsU = CLodAttributeDescBitsX(desc);
	const uint32_t bitsV = CLodAttributeDescBitsY(desc);
	uint64_t cursor = static_cast<uint64_t>(bitstreamBase) * 8u + desc.bitOffset +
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
	return DirectX::XMFLOAT2(desc.minX + static_cast<float>(u) * desc.scaleX, desc.minY + static_cast<float>(v) * desc.scaleY);
}

uint32_t TrianglePage::AttributeComponents(uint32_t meshletIndex, uint32_t attributeSet) const
{
	if (attributeSet >= m_header.attributeSetCount || m_header.attributeDescriptorOffset == 0u) {
		return 0u;
	}
	const CLodMeshletAttributeDescriptor desc = AttributeDescriptor(meshletIndex, attributeSet);
	const uint32_t components = CLodAttributeDescComponentsWord(desc);
	return components == 0u ? 2u : components;
}

DirectX::XMFLOAT3 TrianglePage::Color(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const
{
	if (!HasColors()) return DirectX::XMFLOAT3(1.0f, 1.0f, 1.0f);
	const uint32_t word = Load<uint32_t>(m_page, static_cast<size_t>(m_header.colorArrayOffset) +
		(static_cast<size_t>(meshlet.descriptor.vertexAttributeOffset) + vertexIndex) * sizeof(uint32_t));
	return DirectX::XMFLOAT3((word & 0xFFu) / 255.0f, ((word >> 8u) & 0xFFu) / 255.0f, ((word >> 16u) & 0xFFu) / 255.0f);
}

std::pair<std::array<uint32_t, 8>, std::array<float, 8>> TrianglePage::Influences(const TriangleMeshlet& meshlet, uint32_t vertexIndex) const
{
	const size_t offset = (static_cast<size_t>(meshlet.descriptor.vertexAttributeOffset) + vertexIndex) * 32u;
	return { Load<std::array<uint32_t, 8>>(m_page, m_header.jointArrayOffset + offset), Load<std::array<float, 8>>(m_page, m_header.weightArrayOffset + offset) };
}

std::vector<PageStream> TrianglePage::Streams() const
{
	// In the format's order. An offset of 0 means the section is absent.
	constexpr uint32_t kHeaders = sizeof(CLodPageHeader) + sizeof(CLodPartPageHeader);
	const struct { const char* name; uint32_t offset; } layout[] = {
		{ "header", 0u },
		{ "part_sections", m_plan.descriptors > kHeaders ? kHeaders : 0u },
		{ "meshlet_descriptors", m_plan.descriptors },
		{ "host_words", m_plan.hostWords },
		{ "uv_descriptors", m_plan.attributeDescriptors },
		{ "positions", m_plan.positions },
		{ "normals", m_plan.normals },
		{ "tangent_frames", m_plan.tangentFrames },
		{ "colors", m_plan.colors },
		{ "joints", m_plan.joints },
		{ "weights", m_plan.weights },
		{ "uvs", m_plan.attributeDirectory },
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
	if (!PartSections::Parse(page, out.m_part, outError)) {
		return false;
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
	const CLodVoxelPageCounts counts{ .part = out.m_part.Counts(), .clusters = header.clusterCount, .cubes = header.cubeCount, .attributes = out.m_attributeCount, .bones = boneCount };
	const CLodVoxelPagePlan plan = CLodPlanVoxelPage(counts);
	const CLodVoxelPageHeader expected = CLodMakeVoxelPageHeader(counts, plan);
	if (plan.totalBytes != page.size() || std::memcmp(&expected, &header, sizeof(header)) != 0) {
		return Fail(outError, std::format("the header of a voxel page of {} bytes does not give the layout of its {} clusters, {} cubes, {} attributes and {} bones",
			page.size(), counts.clusters, counts.cubes, counts.attributes, counts.bones));
	}
	for (uint32_t clusterIndex = 0; clusterIndex < header.clusterCount; ++clusterIndex) {
		const CLodVoxelClusterRecord cluster = out.Cluster(clusterIndex);
		if (!RangeFits(CLodVoxelClusterBoneListOffset(cluster), CLodVoxelClusterBoneCount(cluster), boneCount)) {
			return Fail(outError, std::format("voxel cluster {} bones are outside the page's", clusterIndex));
		}
		if (!BonesHaveSlot(page, header.boneIndexStreamOffset, CLodVoxelClusterBoneListOffset(cluster), CLodVoxelClusterBoneCount(cluster), CLodVoxelClusterSkeletonSlot(cluster))) {
			return Fail(outError, std::format("voxel cluster {} names a bone of another skeleton", clusterIndex));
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
		{ "header", sizeof(CLodVoxelPageHeader) + sizeof(CLodPartPageHeader) },
		{ "part_sections", m_header.descriptorOffset - sizeof(CLodVoxelPageHeader) - sizeof(CLodPartPageHeader) },
		{ "voxel_clusters", static_cast<uint64_t>(m_header.cubeRecordsOffset) - m_header.descriptorOffset },
		{ "voxel_cubes", static_cast<uint64_t>(m_header.attributeSamplesOffset) - m_header.cubeRecordsOffset },
		{ "voxel_attributes", static_cast<uint64_t>(m_header.boneIndexStreamOffset) - m_header.attributeSamplesOffset },
		{ "bone_indices", static_cast<uint64_t>(m_page.size()) - m_header.boneIndexStreamOffset },
	};
}

bool ResolveSegmentMeshPage(
	const CLodPartView& part,
	uint32_t groupIndex,
	const ClusterLODGroupSegment& segment,
	uint32_t& outMeshPageIndex)
{
	if (groupIndex >= part.Groups().size() || groupIndex + 1u >= part.GroupPageReferenceOffsets().size()) {
		return false;
	}
	const ClusterLODGroup& group = part.Groups()[groupIndex];
	if (segment.pageIndex < group.pageMapBase || segment.pageIndex - group.pageMapBase >= group.pageCount) {
		return false;
	}
	const uint64_t reference = static_cast<uint64_t>(part.GroupPageReferenceOffsets()[groupIndex]) + (segment.pageIndex - group.pageMapBase);
	if (reference >= part.GroupPageReferenceOffsets()[groupIndex + 1u] || reference >= part.GroupPageReferences().size()) {
		return false;
	}
	outMeshPageIndex = part.GroupPageReferences()[static_cast<size_t>(reference)];
	return true;
}

}
