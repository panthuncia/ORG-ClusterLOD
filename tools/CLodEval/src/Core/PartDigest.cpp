#include "Core/PartDigest.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <span>
#include <utility>

#include <oneapi/tbb/parallel_for.h>

namespace org::clod::eval {

namespace {
	uint64_t Mix(uint64_t value)
	{
		value += 0x9E3779B97F4A7C15ull;
		value = (value ^ (value >> 30u)) * 0xBF58476D1CE4E5B9ull;
		value = (value ^ (value >> 27u)) * 0x94D049BB133111EBull;
		return value ^ (value >> 31u);
	}

	class Hasher {
	public:
		void Word(uint64_t value) { m_hash = Mix(m_hash ^ value) + 0x632BE59BD9B4E019ull * ++m_count; }
		void Float(float value) { Word(std::bit_cast<uint32_t>(value)); }
		void Floats(std::initializer_list<float> values)
		{
			for (const float value : values) Float(value);
		}
		void Bytes(std::span<const std::byte> bytes)
		{
			Word(bytes.size());
			for (size_t at = 0; at < bytes.size(); at += sizeof(uint64_t)) {
				uint64_t word = 0;
				std::memcpy(&word, bytes.data() + at, std::min(sizeof(word), bytes.size() - at));
				Word(word);
			}
		}
		void Text(std::string_view text) { Bytes(std::as_bytes(std::span(text.data(), text.size()))); }
		void Sphere(const DirectX::XMFLOAT4& sphere) { Floats({ sphere.x, sphere.y, sphere.z, sphere.w }); }
		uint64_t Value() const { return Mix(m_hash); }

	private:
		uint64_t m_hash = 0;
		uint64_t m_count = 0;
	};

	uint32_t ReadWord(std::span<const std::byte> page, uint64_t offset)
	{
		uint32_t word = 0;
		if (offset + sizeof(word) <= page.size()) std::memcpy(&word, page.data() + offset, sizeof(word));
		return word;
	}

	uint64_t HashCluster(const CLodCache::TrianglePage& page, std::span<const std::byte> bytes, uint32_t index)
	{
		const CLodCache::TriangleMeshlet cluster = page.Meshlet(index);
		const CLodMeshletDescriptor& descriptor = cluster.descriptor;
		const CLodPageHeader& header = page.Header();
		Hasher hash;
		hash.Sphere(descriptor.bounds);
		hash.Word(cluster.vertexCount);
		hash.Word(cluster.triangleCount);
		hash.Word(static_cast<uint32_t>(cluster.refinedGroup));
		hash.Word(descriptor.sourceGroupLocalIndex);
		hash.Word(descriptor.materialSlot);
		hash.Word(CLodClusterCullFlags(CLodClusterCullHeader{ .kindFlagsAndBoneCount = descriptor.kindFlagsAndBoneCount }));
		const uint32_t bones = CLodDescBoneCount(descriptor);
		hash.Word(bones);
		for (uint32_t b = 0; b < bones; ++b) hash.Word(ReadWord(bytes, header.boneIndexStreamOffset + 4ull * (CLodDescBoneListOffset(descriptor) + b)));
		const auto perVertex = [&](uint32_t mask, uint32_t offset, uint32_t stride) {
			const bool present = (header.attributeMask & mask) != 0u;
			hash.Word(present ? stride : 0u);
			if (present) hash.Bytes(bytes.subspan(offset + static_cast<size_t>(descriptor.vertexAttributeOffset) * stride, static_cast<size_t>(cluster.vertexCount) * stride));
		};
		for (uint32_t v = 0; v < cluster.vertexCount; ++v) {
			const DirectX::XMFLOAT3 position = page.Position(cluster, v);
			hash.Floats({ position.x, position.y, position.z });
		}
		perVertex(CLOD_PAGE_ATTRIBUTE_NORMAL, header.normalArrayOffset, 4u);
		perVertex(CLOD_PAGE_ATTRIBUTE_TANGENT_FRAME, header.tangentFrameArrayOffset, 4u);
		perVertex(CLOD_PAGE_ATTRIBUTE_COLOR, header.colorArrayOffset, 4u);
		perVertex(CLOD_PAGE_ATTRIBUTE_JOINTS, header.jointArrayOffset, 32u);
		perVertex(CLOD_PAGE_ATTRIBUTE_WEIGHTS, header.weightArrayOffset, 32u);
		hash.Word(page.AttributeSetCount());
		for (uint32_t set = 0; set < page.AttributeSetCount(); ++set) {
			hash.Word(page.AttributeComponents(index, set));
			for (uint32_t v = 0; v < cluster.vertexCount; ++v) {
				const DirectX::XMFLOAT2 value = page.Attribute(index, cluster, set, v);
				hash.Floats({ value.x, value.y });
			}
		}
		for (uint32_t t = 0; t < cluster.triangleCount; ++t) {
			const std::array<uint8_t, 3> triangle = page.Triangle(cluster, t);
			hash.Word(triangle[0] | (triangle[1] << 8u) | (triangle[2] << 16u));
		}
		hash.Word(page.HostWord(index));
		hash.Bytes(page.UvRemapBlock(index));
		hash.Bytes(page.NormalSpreadBlock(index));
		return hash.Value();
	}

	uint64_t HashCluster(const CLodCache::VoxelPage& page, std::span<const std::byte> bytes, uint32_t index)
	{
		const CLodVoxelClusterRecord cluster = page.Cluster(index);
		Hasher hash;
		hash.Sphere(cluster.bounds);
		hash.Sphere(cluster.aabbMinAndVoxelWidth);
		hash.Word(cluster.resolution);
		hash.Floats({ cluster.uvDensity.x, cluster.uvDensity.y });
		hash.Word(static_cast<uint32_t>(cluster.refinedGroup));
		hash.Word(CLodVoxelClusterFlags(cluster));
		const uint32_t bones = CLodVoxelClusterBoneCount(cluster);
		hash.Word(bones);
		for (uint32_t b = 0; b < bones; ++b) hash.Word(ReadWord(bytes, page.Header().boneIndexStreamOffset + 4ull * (CLodVoxelClusterBoneListOffset(cluster) + b)));
		hash.Word(cluster.cubeCount);
		for (uint32_t c = 0; c < cluster.cubeCount; ++c) {
			const CLodVoxelCubeRecord cube = page.Cube(cluster.firstCube + c);
			hash.Word(cube.cubeCoord);
			hash.Word(cube.dominantBoneIndex);
			hash.Word(cube.occupancyMask);
			hash.Float(cube.opacitySum);
			hash.Word(static_cast<uint32_t>(cube.refinedGroup));
			hash.Word(cube.activeBounds);
			for (int cell = 0; cell < std::popcount(cube.occupancyMask); ++cell) {
				const CLodVoxelAttributeSample sample = page.Attribute(cube.firstAttribute + static_cast<uint32_t>(cell));
				hash.Sphere(sample.sggxAxisAndSigmas);
				hash.Floats({ sample.opacity, sample.uv.x, sample.uv.y });
			}
		}
		return hash.Value();
	}
}

uint64_t PartDigest::Groups() const
{
	Hasher hash;
	for (const GroupDigest& group : groups) hash.Word(group.record);
	return hash.Value();
}

uint64_t PartDigest::Clusters() const
{
	Hasher hash;
	for (const GroupDigest& group : groups) hash.Word(group.clusters);
	return hash.Value();
}

std::optional<PartDigest> DigestPart(const CachedMesh& mesh, std::string& outError)
{
	const ClusterLODPrebuiltData& data = mesh.Prebuilt();
	const CLodPartView part = mesh.Part();
	const std::vector<BoundingSphere>& segmentBounds = mesh.Data().prebuiltData.segmentBounds; // no page has them
	PartDigest out;
	out.key = data.cacheSource.sourceIdentifier + "|" + data.cacheSource.primPath + "|" + data.cacheSource.subsetName;

	struct ParsedPage {
		bool triangle = false, voxel = false;
		CLodCache::TrianglePage triangles;
		CLodCache::VoxelPage voxels;
	};
	// Pages and groups each on their own, as one part can be most of a cache. What is found first is in their order.
	std::vector<ParsedPage> pages(mesh.PageCount());
	std::vector<std::string> pageErrors(pages.size());
	tbb::parallel_for(size_t{ 0 }, pages.size(), [&](size_t pageIndex) {
		const std::span<const std::byte> bytes = mesh.Page(static_cast<uint32_t>(pageIndex));
		ParsedPage& page = pages[pageIndex];
		page.triangle = CLodCache::GetPageKind(bytes) == CLodCache::PageKind::Triangle && CLodCache::TrianglePage::Parse(bytes, page.triangles, &pageErrors[pageIndex]);
		page.voxel = CLodCache::GetPageKind(bytes) == CLodCache::PageKind::Voxel && CLodCache::VoxelPage::Parse(bytes, page.voxels, &pageErrors[pageIndex]);
	});
	const uint32_t groupCount = static_cast<uint32_t>(part.Groups().size());
	out.groups.resize(groupCount);
	std::vector<std::string> groupErrors(groupCount);
	tbb::parallel_for(0u, groupCount, [&](uint32_t g) {
		const ClusterLODGroup group = part.Groups()[g];
		GroupDigest& digest = out.groups[g];
		Hasher record;
		record.Floats({ group.bounds.center[0], group.bounds.center[1], group.bounds.center[2], group.bounds.radius, group.bounds.error,
			group.maxParentError, group.representationError });
		record.Word(static_cast<uint32_t>(group.depth));
		record.Word(group.flags);
		record.Word(group.meshletCount);
		record.Word(group.groupVertexCount);
		record.Word(static_cast<uint32_t>(group.parentGroupId));
		record.Word(static_cast<uint32_t>(group.branchGroupId));
		digest.record = record.Value();
		for (uint32_t s = 0; s < group.segmentCount; ++s) {
			const ClusterLODGroupSegment segment = part.Segments()[group.firstSegment + s];
			if (segment.meshletCount == 0u) continue;
			uint32_t pageIndex = 0;
			if (!CLodCache::ResolveSegmentMeshPage(part, g, segment, pageIndex)) {
				groupErrors[g] = std::format("group {} segment {} has no page", g, s);
				return;
			}
			const std::span<const std::byte> bytes = mesh.Page(pageIndex);
			if (pageIndex >= pages.size() || (!pages[pageIndex].triangle && !pages[pageIndex].voxel)) {
				groupErrors[g] = std::format("page {} cannot be read: {}", pageIndex, pageIndex < pages.size() ? pageErrors[pageIndex] : "it is not there");
				return;
			}
			const ParsedPage& page = pages[pageIndex];
			const uint32_t available = page.triangle ? page.triangles.MeshletCount() : page.voxels.ClusterCount();
			if (segment.firstMeshletInPage > available || segment.meshletCount > available - segment.firstMeshletInPage) {
				groupErrors[g] = std::format("group {} segment {} leaves page {}", g, s, pageIndex);
				return;
			}
			for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
				const uint64_t hash = page.triangle ? HashCluster(page.triangles, bytes, c) : HashCluster(page.voxels, bytes, c);
				digest.clusters += Mix(hash ^ static_cast<uint32_t>(segment.refinedGroup));
				digest.primitives += page.triangle ? page.triangles.Meshlet(c).triangleCount : page.voxels.Cluster(c).cubeCount;
				++digest.clusterCount;
			}
		}
	});
	if (const auto error = std::ranges::find_if(groupErrors, [](const std::string& text) { return !text.empty(); }); error != groupErrors.end()) {
		outError = *error;
		return std::nullopt;
	}

	// A node by what is below it. Portals within the part are followed: what they open belongs to it.
	const uint32_t nodeCount = static_cast<uint32_t>(part.Nodes().size());
	out.nodes = nodeCount;
	std::vector<uint64_t> nodeHashes(nodeCount, 0u);
	std::vector<uint8_t> state(nodeCount, 0u);
	bool broken = false;
	struct GroupLeaves {
		uint64_t metric = 0;                 // of every leaf, which must not differ
		std::map<int32_t, uint64_t> refined; // clusters by what they refine into
	};
	std::map<std::pair<uint32_t, uint32_t>, GroupLeaves> leaves; // by group and kind
	const std::function<uint64_t(uint32_t)> visit = [&](uint32_t index) -> uint64_t {
		if (index >= nodeCount || state[index] == 1u) {
			broken = true;
			return 0u;
		}
		if (state[index] == 2u) return nodeHashes[index];
		state[index] = 1u;
		const ClusterLODNode node = part.Nodes()[index];
		Hasher hash;
		hash.Word(node.range.kind);
		hash.Sphere(node.traversalMetric.cullingSphere);
		hash.Sphere(node.traversalMetric.lodBoundingSphere);
		hash.Floats({ node.traversalMetric.maxQuadricError, node.traversalMetric.maxMeasuredGeometricError, node.traversalMetric.maxAppearanceError });
		hash.Word(node.traversalMetric.channelFlags);
		if (index < part.NodeSkinningInfos().size()) {
			const ClusterLODNodeSkinningInfo skinning = part.NodeSkinningInfos()[index];
			hash.Word(skinning.boneCount | (static_cast<uint32_t>(skinning.flags) << 16u));
			for (uint32_t b = 0; b < skinning.boneCount && skinning.boneListOffset + b < part.NodeBoneIndices().size(); ++b) {
				hash.Word(part.NodeBoneIndices()[skinning.boneListOffset + b]);
			}
		}
		if (node.range.kind == CLOD_NODE_INTERNAL) {
			hash.Word(node.range.countMinusOne);
			for (uint32_t child = 0; child <= node.range.countMinusOne; ++child) hash.Word(visit(node.range.indexOrOffset + child));
		}
		else if (node.range.kind == CLOD_NODE_PORTAL) {
			hash.Word(node.range.ownerGroupId);
			if (node.range.indexOrOffset < part.Portals().size()) {
				const uint32_t portal = node.range.indexOrOffset;
				const ClusterLODAssemblyInstance instance = part.Portals()[portal];
				Hasher opened;
				opened.Word(instance.flags);
				if ((instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u) opened.Word(instance.stackDepth);
				else opened.Word(visit(instance.targetNode));
				if (portal < part.PortalEntryErrors().size()) opened.Float(part.PortalEntryErrors()[portal]);
				if (instance.transformIndex < part.Transforms().size()) {
					const ClusterLODAssemblyTransform transform = part.Transforms()[instance.transformIndex];
					opened.Sphere(transform.row0);
					opened.Sphere(transform.row1);
					opened.Sphere(transform.row2);
					if (instance.transformIndex < part.TransformMaterialBases().size()) opened.Word(part.TransformMaterialBases()[instance.transformIndex]);
					if (instance.transformIndex < part.BoneRemaps().size()) {
						const ClusterLODAssemblyBoneRemap remap = part.BoneRemaps()[instance.transformIndex];
						opened.Word(remap.remapIndexCount);
						opened.Word(remap.skinBase);
						for (uint32_t b = 0; b < remap.remapIndexCount && remap.remapIndexBase + b < part.BoneRemapIndices().size(); ++b) {
							opened.Word(part.BoneRemapIndices()[remap.remapIndexBase + b]);
						}
					}
				}
				hash.Word(opened.Value());
				Hasher portalHash;
				portalHash.Word(node.range.ownerGroupId);
				portalHash.Word(opened.Value());
				portalHash.Floats({ node.traversalMetric.lodBoundingSphere.x, node.traversalMetric.lodBoundingSphere.y, node.traversalMetric.lodBoundingSphere.z,
					node.traversalMetric.lodBoundingSphere.w, node.traversalMetric.maxQuadricError });
				out.portalHash += Mix(portalHash.Value());
				++out.portals;
			}
		}
		else {
			hash.Word(node.range.ownerGroupId);
			hash.Word(node.range.countMinusOne);
			Hasher metric;
			metric.Sphere(node.traversalMetric.lodBoundingSphere);
			metric.Floats({ node.traversalMetric.maxQuadricError, node.traversalMetric.maxMeasuredGeometricError, node.traversalMetric.maxAppearanceError });
			metric.Word(node.traversalMetric.channelFlags);
			GroupLeaves& ofGroup = leaves[{ node.range.ownerGroupId, node.range.kind }];
			if (ofGroup.metric != 0u && ofGroup.metric != metric.Value()) broken = true;
			ofGroup.metric = metric.Value();
			// A voxel leaf is of its whole group, a triangle leaf of the segments it names.
			const bool wholeGroup = node.range.kind == CLOD_NODE_VOXEL_LEAF;
			const ClusterLODGroup owner = part.Groups()[std::min<uint32_t>(node.range.ownerGroupId, groupCount - 1u)];
			const uint32_t segmentCount = wholeGroup ? owner.segmentCount : ClusterLODLeafSegmentCount(node.range);
			for (uint32_t s = 0; s < segmentCount; ++s) {
				const uint32_t index = (wholeGroup ? owner.firstSegment : node.range.indexOrOffset) + s;
				if (index >= part.Segments().size()) {
					broken = true;
					break;
				}
				hash.Word(static_cast<uint32_t>(part.Segments()[index].refinedGroup));
				hash.Word(part.Segments()[index].meshletCount);
				ofGroup.refined[part.Segments()[index].refinedGroup] += part.Segments()[index].meshletCount;
				if (index < segmentBounds.size()) hash.Sphere(segmentBounds[index].sphere);
			}
		}
		state[index] = 2u;
		return nodeHashes[index] = hash.Value();
	};
	Hasher hierarchy;
	if (nodeCount != 0u) hierarchy.Word(visit(part.TopNode()));
	for (const uint32_t top : part.LevelTopNodes()) hierarchy.Word(visit(top));
	for (const ClusterLODPartRecord& record : data.partRecords) hierarchy.Word(visit(record.topNode));
	out.hierarchy = hierarchy.Value();
	if (broken) {
		outError = "the hierarchy leaves its tables, has a cycle or leaves of one group that differ";
		return std::nullopt;
	}
	Hasher ofLeaves;
	for (const auto& [group, held] : leaves) {
		ofLeaves.Word(group.first);
		ofLeaves.Word(group.second);
		ofLeaves.Word(held.metric);
		for (const auto& [refined, clusters] : held.refined) {
			ofLeaves.Word(static_cast<uint32_t>(refined));
			ofLeaves.Word(clusters);
		}
	}
	out.leaves = ofLeaves.Value();

	out.bounds = data.objectBoundingSphere.sphere;
	Hasher whole;
	whole.Word(data.materialSlotCount);
	whole.Word(data.vertexFlags);
	whole.Word(data.vertexByteSize);
	whole.Word(data.skinningVertexByteSize);
	whole.Word(data.maxDepth);
	whole.Word(data.maxTraversalDepth);
	whole.Word(data.nodeBoneLimit);
	for (const uint32_t slot : data.paletteParts) whole.Word(slot);
	for (const ClusterLODExternalPart& external : part.ExternalParts()) {
		whole.Text(external.sourceIdentifier);
		whole.Text(external.primPath);
		whole.Text(external.subsetName);
		whole.Text(external.assetKey);
		whole.Word(external.variantHash);
		whole.Bytes(external.variant);
		whole.Word(external.partIndex);
		whole.Word(external.meshIndex);
		whole.Word(external.nodeCount);
		whole.Word(external.flags);
	}
	out.fields = whole.Value();
	out.depths = std::format("{}/{}", data.maxDepth, data.maxTraversalDepth);
	for (const ClusterLODExternalPart& external : part.ExternalParts()) out.references.push_back(external.sourceIdentifier + "|" + external.primPath + "|" + external.subsetName);
	whole.Sphere(data.objectBoundingSphere.sphere);
	out.part = whole.Value();
	return out;
}

}
