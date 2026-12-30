#include "Core/SharingCensus.h"

#include <algorithm>
#include <bit>
#include <format>
#include <map>
#include <set>

namespace org::clod::eval {

namespace {
	class Hasher {
	public:
		void Word(uint64_t value)
		{
			m_hash ^= value + 0x9E3779B97F4A7C15ull * ++m_count;
			m_hash = (m_hash ^ (m_hash >> 30u)) * 0xBF58476D1CE4E5B9ull;
			m_hash = (m_hash ^ (m_hash >> 27u)) * 0x94D049BB133111EBull;
			m_hash ^= m_hash >> 31u;
		}
		void Float(float value) { Word(std::bit_cast<uint32_t>(value + 0.0f)); } // -0 as 0
		uint64_t Value() const { return m_hash; }

	private:
		uint64_t m_hash = 0;
		uint64_t m_count = 0;
	};

	struct Content {
		uint64_t content = 0, shape = 0;
		double weight = 0.0; // what the cluster's own data takes, up to a factor of the page
	};

	Content OfCluster(const CLodCache::TrianglePage& page, uint32_t index)
	{
		const CLodCache::TriangleMeshlet cluster = page.Meshlet(index);
		Hasher shape;
		shape.Word(cluster.vertexCount | (uint64_t{ cluster.triangleCount } << 32u));
		for (uint32_t v = 0; v < cluster.vertexCount; ++v) {
			const DirectX::XMFLOAT3 position = page.Position(cluster, v);
			shape.Float(position.x);
			shape.Float(position.y);
			shape.Float(position.z);
		}
		for (uint32_t t = 0; t < cluster.triangleCount; ++t) {
			const std::array<uint8_t, 3> triangle = page.Triangle(cluster, t);
			shape.Word(triangle[0] | (triangle[1] << 8u) | (triangle[2] << 16u));
		}
		Hasher all;
		all.Word(shape.Value());
		const uint32_t sets = page.AttributeSetCount();
		for (uint32_t v = 0; v < cluster.vertexCount; ++v) {
			if (page.HasNormals()) {
				const DirectX::XMFLOAT3 normal = page.Normal(cluster, v);
				all.Float(normal.x);
				all.Float(normal.y);
				all.Float(normal.z);
			}
			if (page.HasColors()) {
				const DirectX::XMFLOAT3 color = page.Color(cluster, v);
				all.Float(color.x);
				all.Float(color.y);
				all.Float(color.z);
			}
			for (uint32_t set = 0; set < sets; ++set) {
				const DirectX::XMFLOAT2 value = page.Attribute(index, cluster, set, v);
				all.Float(value.x);
				all.Float(value.y);
			}
		}
		return { all.Value(), shape.Value(), 64.0 + cluster.vertexCount * (8.0 + (page.HasNormals() ? 4.0 : 0.0) + (page.HasTangentFrames() ? 4.0 : 0.0) + 4.0 * sets) + 3.0 * cluster.triangleCount };
	}

	Content OfCluster(const CLodCache::VoxelPage& page, uint32_t index)
	{
		const CLodVoxelClusterRecord cluster = page.Cluster(index);
		Hasher shape, all;
		shape.Float(cluster.aabbMinAndVoxelWidth.x);
		shape.Float(cluster.aabbMinAndVoxelWidth.y);
		shape.Float(cluster.aabbMinAndVoxelWidth.z);
		shape.Float(cluster.aabbMinAndVoxelWidth.w);
		shape.Word(cluster.cubeCount);
		double cells = 0.0;
		for (uint32_t c = 0; c < cluster.cubeCount; ++c) {
			const CLodVoxelCubeRecord cube = page.Cube(cluster.firstCube + c);
			shape.Word(cube.cubeCoord);
			shape.Word(cube.occupancyMask);
			for (int cell = 0; cell < std::popcount(cube.occupancyMask); ++cell) {
				const CLodVoxelAttributeSample sample = page.Attribute(cube.firstAttribute + static_cast<uint32_t>(cell));
				all.Float(sample.sggxAxisAndSigmas.x);
				all.Float(sample.sggxAxisAndSigmas.y);
				all.Float(sample.sggxAxisAndSigmas.z);
				all.Float(sample.opacity);
				all.Float(sample.uv.x);
				all.Float(sample.uv.y);
			}
			cells += std::popcount(cube.occupancyMask);
		}
		all.Word(shape.Value());
		return { all.Value(), shape.Value(), static_cast<double>(sizeof(CLodVoxelClusterRecord)) + static_cast<double>(sizeof(CLodVoxelCubeRecord)) * cluster.cubeCount +
			static_cast<double>(sizeof(CLodVoxelAttributeSample)) * cells };
	}
}

std::optional<SharingRow> CountSharing(const CachedMesh& mesh, uint32_t partRow, std::string& outError)
{
	const ClusterLODPrebuiltData& tables = mesh.Data().prebuiltData; // as the builder made them: parts of the file
	const CLodCache::PartIndex& index = mesh.Data().partIndex;
	const CLodPartView part = mesh.Part();
	SharingRow out;
	const auto name = [](const auto& source) { return std::format("{}|{}|{}|{:016x}", source.sourceIdentifier, source.primPath, source.subsetName, source.buildConfigHash); };
	out.name = name(tables.cacheSource);
	out.contentHash = index.contentHash;
	out.pages = static_cast<uint32_t>(index.pages.size());
	out.groups = static_cast<uint32_t>(part.Groups().size());
	out.transforms = static_cast<uint32_t>(tables.assemblyTransforms.size());
	out.traversalDepth = tables.maxTraversalDepth;
	out.skinned = !part.NodeSkinningInfos().empty();
	std::vector<uint8_t> basePages(mesh.PageCount(), 0u);
	for (size_t entry = 0; entry < index.pages.size(); ++entry) {
		const CLodCache::PartIndexPage& page = index.pages[entry];
		const uint64_t pool = std::bit_ceil(std::max<uint64_t>(page.bytes, 4096u));
		const bool base = CLodCache::PartPageBaseBranches(page) != 0u;
		out.pageBytes += page.bytes;
		out.poolBytes += pool;
		out.basePoolBytes += base ? pool : 0u;
		out.pageSizes.push_back(page.bytes | (base ? 0x80000000u : 0u));
		if (const uint32_t number = entry < index.pageNumbers.size() ? index.pageNumbers[entry] : CLodCache::PartIndex::kNoPage; base && number < basePages.size()) basePages[number] = 1u;
	}

	// The parts of the file, by group. A record that covers the file as a whole is not one.
	std::vector<uint32_t> filePartOf(part.Groups().size(), 0u);
	for (size_t p = 0; p < tables.partRecords.size(); ++p) {
		const ClusterLODPartRecord& record = tables.partRecords[p];
		if ((record.flags & CLOD_PART_RECORD_FLAG_ROOT) != 0u || record.groupCount == 0u) continue;
		++out.fileParts;
		for (uint32_t g = record.groupBase; g < record.groupBase + record.groupCount && g < filePartOf.size(); ++g) filePartOf[g] = static_cast<uint32_t>(p) + 1u;
	}
	out.referencePortals.resize(tables.externalParts.size(), 0u);
	for (const ClusterLODExternalPart& reference : tables.externalParts) out.references.push_back(name(reference));
	for (const ClusterLODAssemblyInstance& instance : tables.assemblyInstances) {
		if ((instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u) {
			++out.portals;
			if (instance.stackDepth < out.referencePortals.size()) ++out.referencePortals[instance.stackDepth];
		}
		else if (out.fileParts != 0u) ++out.filePortals;
		else ++out.copies;
	}

	std::set<uint32_t> stoodFor; // groups that clusters refine into
	for (const ClusterLODGroupSegment& segment : tables.segments) {
		if (segment.refinedGroup >= 0 && segment.meshletCount != 0u) stoodFor.insert(static_cast<uint32_t>(segment.refinedGroup));
	}
	for (const auto& [group, portal] : CLodPartView(tables).GroupPortals()) {
		if (!stoodFor.contains(group) || (tables.groups[group].flags & CLOD_GROUP_FLAG_NO_STAND_IN) != 0u) ++out.portalsAlone;
	}

	struct Page {
		bool triangle = false, voxel = false;
		CLodCache::TrianglePage triangles;
		CLodCache::VoxelPage voxels;
		std::vector<Content> clusters;
		double scale = 0.0;
	};
	std::map<uint32_t, Page> pages;
	for (uint32_t g = 0; g < part.Groups().size(); ++g) {
		const ClusterLODGroup group = part.Groups()[g];
		for (uint32_t s = 0; s < group.segmentCount; ++s) {
			const ClusterLODGroupSegment segment = part.Segments()[group.firstSegment + s];
			if (segment.meshletCount == 0u) continue;
			uint32_t number = 0;
			if (!CLodCache::ResolveSegmentMeshPage(part, g, segment, number) || number >= mesh.PageCount()) {
				outError = std::format("group {} segment {} has no page", g, s);
				return std::nullopt;
			}
			const auto [it, added] = pages.try_emplace(number);
			Page& page = it->second;
			if (added) {
				const std::span<const std::byte> bytes = mesh.Page(number);
				page.triangle = CLodCache::GetPageKind(bytes) == CLodCache::PageKind::Triangle && CLodCache::TrianglePage::Parse(bytes, page.triangles, &outError);
				page.voxel = !page.triangle && CLodCache::GetPageKind(bytes) == CLodCache::PageKind::Voxel && CLodCache::VoxelPage::Parse(bytes, page.voxels, &outError);
				if (!page.triangle && !page.voxel) return std::nullopt;
				const uint32_t count = page.triangle ? page.triangles.MeshletCount() : page.voxels.ClusterCount();
				double weight = 0.0;
				for (uint32_t c = 0; c < count; ++c) weight += page.clusters.emplace_back(page.triangle ? OfCluster(page.triangles, c) : OfCluster(page.voxels, c)).weight;
				page.scale = weight > 0.0 ? static_cast<double>(bytes.size()) / weight : 0.0;
			}
			if (segment.firstMeshletInPage + segment.meshletCount > page.clusters.size()) {
				outError = std::format("group {} segment {} leaves page {}", g, s, number);
				return std::nullopt;
			}
			for (uint32_t c = segment.firstMeshletInPage; c < segment.firstMeshletInPage + segment.meshletCount; ++c) {
				const Content& content = page.clusters[c];
				out.clusters.push_back({ content.content, content.shape, partRow, static_cast<uint32_t>(content.weight * page.scale + 0.5), group.bounds.error,
					(page.voxel ? kSharedVoxel : 0u) | (basePages[number] != 0u ? kSharedBase : 0u) | (segment.refinedGroup < 0 ? kSharedTerminal : 0u) | (filePartOf[g] << kSharedFilePartShift) });
			}
		}
	}
	return out;
}

}
