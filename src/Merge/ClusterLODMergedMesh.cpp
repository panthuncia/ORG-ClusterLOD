#include <ORGClusterLOD/ClusterLODMergedMesh.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <format>
#include <functional>
#include <map>
#include <stdexcept>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>
#include <spdlog/spdlog.h>

#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include "Cache/CLodPartTargets.h"

namespace org::clod {

namespace
{
	// Row-vector matrix of a column-vector 3x4.
	DirectX::XMMATRIX ToMatrix(const ClusterLODAssemblyTransform& t)
	{
		return DirectX::XMMatrixSet(
			t.row0.x, t.row1.x, t.row2.x, 0.0f,
			t.row0.y, t.row1.y, t.row2.y, 0.0f,
			t.row0.z, t.row1.z, t.row2.z, 0.0f,
			t.row0.w, t.row1.w, t.row2.w, 1.0f);
	}

	// Moves the geometry appended from `firstVertex` and `firstTriangle` on by the transform (none: as it is) and offsets
	// its slots by the base. A mirroring transform turns the triangles, so that they face as their normals do.
	void PlaceAppended(ClusterLODMergeGeometry& g, size_t firstVertex, size_t firstTriangle, const ClusterLODAssemblyTransform* transform,
		uint32_t slotBase)
	{
		if (transform) {
			const DirectX::XMMATRIX m = ToMatrix(*transform);
			const DirectX::XMMATRIX n = DirectX::XMMatrixTranspose(DirectX::XMMatrixInverse(nullptr, m));
			for (size_t v = firstVertex; v < g.positions.size(); ++v) {
				DirectX::XMStoreFloat3(&g.positions[v], DirectX::XMVector3TransformCoord(DirectX::XMLoadFloat3(&g.positions[v]), m));
				if (v < g.normals.size()) {
					DirectX::XMStoreFloat3(&g.normals[v], DirectX::XMVector3Normalize(DirectX::XMVector3TransformNormal(DirectX::XMLoadFloat3(&g.normals[v]), n)));
				}
			}
			if (DirectX::XMVectorGetX(DirectX::XMMatrixDeterminant(m)) < 0.0f) {
				for (size_t i = firstTriangle * 3u; i + 2u < g.indices.size(); i += 3u) std::swap(g.indices[i + 1u], g.indices[i + 2u]);
			}
		}
		for (size_t t = firstTriangle; t < g.triangleSlots.size(); ++t) g.triangleSlots[t] = static_cast<uint16_t>(g.triangleSlots[t] + slotBase);
	}

	// Appends a part's coarse geometry (its own space) to g.
	// Makes room for further UV sets. Vertices that have fewer read (0, 0) in them, as from a page.
	void HoldMoreUvSets(ClusterLODMergeGeometry& g, uint32_t count)
	{
		if (count <= g.moreUvSets) return;
		std::vector<DirectX::XMFLOAT2> wider(g.positions.size() * count, DirectX::XMFLOAT2(0, 0));
		for (size_t i = 0; i < g.moreUvs.size(); ++i) wider[i / g.moreUvSets * count + i % g.moreUvSets] = g.moreUvs[i];
		g.moreUvs = std::move(wider);
		g.moreUvSets = count;
	}

	void AppendGeometry(ClusterLODMergeGeometry& g, const ClusterLODMergeGeometry& part, const ClusterLODAssemblyTransform& transform, uint32_t slotBase)
	{
		const size_t firstVertex = g.positions.size(), firstTriangle = g.triangleSlots.size();
		const auto base = static_cast<uint32_t>(firstVertex);
		const size_t count = part.positions.size();
		HoldMoreUvSets(g, part.moreUvSets);
		g.positions.insert(g.positions.end(), part.positions.begin(), part.positions.end());
		for (size_t v = 0; v < count; ++v) {
			for (uint32_t set = 0; set < g.moreUvSets; ++set) g.moreUvs.push_back(set < part.moreUvSets ? part.moreUvs[v * part.moreUvSets + set] : DirectX::XMFLOAT2(0, 0));
			g.normals.push_back(v < part.normals.size() ? part.normals[v] : DirectX::XMFLOAT3(0, 0, 1));
			g.uvs.push_back(v < part.uvs.size() ? part.uvs[v] : DirectX::XMFLOAT2(0, 0));
			g.colors.push_back(v < part.colors.size() ? part.colors[v] : DirectX::XMFLOAT3(1, 1, 1));
		}
		for (const uint32_t index : part.indices) g.indices.push_back(base + index);
		const size_t triangles = part.indices.size() / 3u;
		for (size_t t = 0; t < triangles; ++t) g.triangleSlots.push_back(t < part.triangleSlots.size() ? part.triangleSlots[t] : uint16_t{ 0 });
		PlaceAppended(g, firstVertex, firstTriangle, &transform, slotBase);
	}

	// Nothing replaces a coarsest group: its error is the largest float, over every cut.
	constexpr float kLargestCut = (std::numeric_limits<float>::max)() * 0.5f;

	constexpr uint32_t kNotClusters = CLOD_GROUP_FLAG_BRANCH_SHADOW;

	// A mesh's hierarchy as one branch sees it.
	struct BranchView
	{
		CLodPartTable<ClusterLODGroup> groups;
		CLodPartTable<ClusterLODGroupSegment> segments;
		uint32_t branch = CLOD_BRANCH_TRIANGLE;
		std::vector<uint8_t> underVoxels; // by group: voxel clusters of the branch refine into it

		BranchView(const CLodPartView& part, uint32_t branchIn) :
			groups(part.Groups()), segments(part.Segments()), branch(branchIn), underVoxels(groups.size(), 0u)
		{
			for (uint32_t g = 0; g < groups.size(); ++g) {
				if (!InBranch(g) || !IsVoxel(g)) continue;
				for (uint32_t s = 0; s < groups[g].segmentCount; ++s) {
					const int32_t child = segments[groups[g].firstSegment + s].refinedGroup;
					if (child >= 0 && static_cast<uint32_t>(child) < groups.size()) underVoxels[static_cast<uint32_t>(child)] = 1u;
				}
			}
		}
		bool InBranch(uint32_t g) const { return (ClusterLODGroupBranches(groups[g].flags) & branch) != 0u; }
		bool IsVoxel(uint32_t g) const { return (groups[g].flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u; }
		// The error of what replaces the group's clusters. A shared group of a fork has the voxel branch's in its shadow record.
		float ReplacementError(uint32_t g) const
		{
			const int32_t shadow = groups[g].branchGroupId;
			return branch == CLOD_BRANCH_VOXEL && shadow >= 0 && static_cast<uint32_t>(shadow) < groups.size()
				? groups[static_cast<uint32_t>(shadow)].bounds.error
				: groups[g].bounds.error;
		}
		// The error of the segment's clusters: that of what replaced the group they refine into.
		float Error(const ClusterLODGroupSegment& segment) const
		{
			return segment.refinedGroup >= 0 ? ReplacementError(static_cast<uint32_t>(segment.refinedGroup)) : 0.0f;
		}
	};
}

float ClusterLODMergePartInfo::CutErrorWithin(float maxError) const
{
	const auto above = std::upper_bound(cutErrors.begin(), cutErrors.end(), maxError);
	return above == cutErrors.begin() ? 0.0f : *(above - 1);
}

ClusterLODMergePartInfo DescribeClusterLODMergePart(const org::clod::CLodMeshAsset& mesh, bool skinned)
{
	std::string error;
	const auto part = skinned ? nullptr : CLodCache::OpenPart(mesh.CacheSource(), &error);
	ClusterLODMergePartInfo info;
	if (!part) {
		info.reason = skinned ? "skinned" : error;
		return info;
	}
	info = DescribeClusterLODMergePart(part->Tables(), false);
	info.contentHash = part->ContentHash();
	if (!info.valid) return info;
	// Its full detail: the clusters of the groups that are not coarser versions of others.
	const CLodPartView view(part->Tables());
	std::unordered_map<uint32_t, CLodCache::TrianglePage> pages;
	info.finestTriangles = 0u;
	for (uint32_t g = 0; g < view.Groups().size(); ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		if ((group.flags & (kNotClusters | CLOD_GROUP_FLAG_IS_VOXEL)) != 0u || group.depth != 0) continue;
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			const ClusterLODGroupSegment segment = view.Segments()[s];
			uint32_t number = 0;
			if (!CLodCache::ResolveSegmentMeshPage(view, g, segment, number)) continue;
			const auto [page, added] = pages.try_emplace(number);
			if (added) (void)CLodCache::TrianglePage::Parse(part->Page(number), page->second); // ReadPart parsed it already
			for (uint32_t c = 0; c < segment.meshletCount; ++c) info.finestTriangles += page->second.Meshlet(segment.firstMeshletInPage + c).triangleCount;
		}
	}
	return info;
}

ClusterLODMergePartInfo DescribeClusterLODMergePart(const ClusterLODPrebuiltData& mesh, bool skinned)
{
	ClusterLODMergePartInfo info;
	if (skinned) {
		info.reason = "skinned";
		return info;
	}
	// A merged mesh takes its materials from the parts it names. An assembly has its host's, and may hold its parts itself.
	const bool merged = !mesh.externalParts.empty() && !mesh.paletteParts.empty();
	const CLodPartView part(mesh);
	if (!part.Portals().empty() && !merged) {
		info.reason = "assembly";
		return info;
	}
	const CLodPartTable<ClusterLODGroup> groups = part.Groups();
	if (groups.empty() || part.TopNode() >= part.Nodes().size()) {
		info.reason = "no hierarchy";
		return info;
	}
	const auto& chunks = mesh.groupChunks;
	bool anyTriangles = merged;
	for (uint32_t g = 0; g < groups.size(); ++g) {
		const ClusterLODGroup& group = groups[g];
		if (group.bounds.error <= kLargestCut) info.cutErrors.push_back(group.bounds.error);
		if ((group.flags & kNotClusters) != 0u) continue;
		if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) {
			info.hasVoxelBranch |= (group.flags & CLOD_GROUP_FLAG_BRANCH_VOXEL) != 0u;
			continue;
		}
		anyTriangles |= group.meshletCount != 0u;
		if (group.depth == 0 && g < chunks.size()) info.finestTriangles += chunks[g].meshletTrianglesByteCount / 3u;
	}
	if (!anyTriangles) {
		info.reason = "no triangle groups";
		return info;
	}
	std::ranges::sort(info.cutErrors);
	info.cutErrors.erase(std::unique(info.cutErrors.begin(), info.cutErrors.end()), info.cutErrors.end());
	info.topNode = part.TopNode();
	info.traversalDepth = mesh.maxTraversalDepth;
	info.lodSphere = part.Nodes()[info.topNode].traversalMetric.lodBoundingSphere;
	info.radius = mesh.objectBoundingSphere.sphere.w;
	info.valid = true;
	return info;
}

// ClusterLODMergeGeometry::cuts of a part without portals.
static std::vector<ClusterLODMergePartCut> CutsFrom(const ClusterLODPrebuiltData& data, const std::function<std::span<const std::byte>(uint32_t)>& pageBlob,
	const CLodCache::PartTargets& targets, uint32_t branch, float error)
{
	constexpr float kStep = 1.1f; // from one cut to the next
	const CLodPartView part(data);
	const BranchView view(part, branch);
	struct Drawn
	{
		float from, to; // drawn at the errors in between
		uint32_t clusters, primitives;
	};
	std::vector<Drawn> segments;
	std::vector<float> errors;
	std::unordered_map<uint32_t, CLodCache::TrianglePage> trianglePages;
	std::unordered_map<uint32_t, CLodCache::VoxelPage> voxelPages;
	for (uint32_t g = 0; g < part.Groups().size(); ++g) {
		const ClusterLODGroup& group = part.Groups()[g];
		if (!view.InBranch(g) || (group.flags & kNotClusters) != 0u) continue;
		const float replaced = view.ReplacementError(g);
		if (replaced <= error) continue;
		for (uint32_t s = 0; s < group.segmentCount; ++s) {
			const ClusterLODGroupSegment& segment = part.Segments()[group.firstSegment + s];
			uint32_t number = 0;
			if (!CLodCache::ResolveSegmentMeshPage(data, g, segment, number)) return {};
			Drawn drawn{ view.Error(segment), replaced, segment.meshletCount, 0u };
			if (view.IsVoxel(g)) {
				const auto [page, added] = voxelPages.try_emplace(number);
				if (added && !CLodCache::VoxelPage::Parse(pageBlob(number), page->second)) return {};
				if (segment.firstMeshletInPage + segment.meshletCount > page->second.ClusterCount()) return {};
				for (uint32_t c = 0; c < segment.meshletCount; ++c) drawn.primitives += page->second.Cluster(segment.firstMeshletInPage + c).cubeCount;
			} else {
				const auto [page, added] = trianglePages.try_emplace(number);
				if (added && !CLodCache::TrianglePage::Parse(pageBlob(number), page->second)) return {};
				if (segment.firstMeshletInPage + segment.meshletCount > page->second.MeshletCount()) return {};
				for (uint32_t c = 0; c < segment.meshletCount; ++c) drawn.primitives += page->second.Meshlet(segment.firstMeshletInPage + c).triangleCount;
			}
			segments.push_back(drawn);
			if (drawn.from > error) errors.push_back(drawn.from);
		}
	}
	std::ranges::sort(errors);
	std::vector<ClusterLODMergePartCut> cuts;
	const auto add = [&](float at) {
		ClusterLODMergePartCut cut{ .error = at };
		for (const Drawn& drawn : segments) {
			if (drawn.from > at || drawn.to <= at) continue;
			cut.clusters += drawn.clusters;
			cut.primitives += drawn.primitives;
		}
		cut.entryPages = targets.Enter(CLodCache::PartTargets::kWholePart, at, branch).entries;
		cuts.push_back(std::move(cut));
	};
	add(error);
	for (size_t i = 0; i < errors.size(); ++i) {
		// The last of those within a step, which is the coarsest.
		if (errors[i] > cuts.back().error && (i + 1u == errors.size() || errors[i + 1u] > cuts.back().error * kStep)) add(errors[i]);
	}
	return cuts;
}

// page: a page of the mesh by number, null when it cannot be read.
static ClusterLODMergeCut ExtractCut(const ClusterLODPrebuiltData& data, const std::function<std::span<const std::byte>(uint32_t)>& pageBlob,
	uint32_t branch, float maxError, const ClusterLODPortalPartCut& portalPart)
{
	ClusterLODMergeCut result;
	const CLodPartView part(data);
	const BranchView view(part, branch);

	// False when the segment's page cannot be read: geometry missing a page would merge with a hole.
	const auto appendTriangles = [&](ClusterLODMergeGeometry& g, uint32_t groupIndex, const ClusterLODGroupSegment& segment) {
		uint32_t meshPage = 0;
		if (!CLodCache::ResolveSegmentMeshPage(data, groupIndex, segment, meshPage)) return false;
		CLodCache::TrianglePage page;
		if (!CLodCache::TrianglePage::Parse(pageBlob(meshPage), page) || segment.firstMeshletInPage + segment.meshletCount > page.MeshletCount()) return false;
		HoldMoreUvSets(g, (std::max)(page.AttributeSetCount(), 1u) - 1u);
		for (uint32_t m = 0; m < segment.meshletCount; ++m) {
			const uint32_t meshletIndex = segment.firstMeshletInPage + m;
			const CLodCache::TriangleMeshlet meshlet = page.Meshlet(meshletIndex);
			const auto base = static_cast<uint32_t>(g.positions.size());
			for (uint32_t v = 0; v < meshlet.vertexCount; ++v) {
				g.positions.push_back(page.Position(meshlet, v));
				g.normals.push_back(page.HasNormals() ? page.Normal(meshlet, v) : DirectX::XMFLOAT3(0, 0, 1));
				g.uvs.push_back(page.Attribute(meshletIndex, meshlet, 0u, v));
				for (uint32_t set = 1; set <= g.moreUvSets; ++set) g.moreUvs.push_back(page.Attribute(meshletIndex, meshlet, set, v));
				g.colors.push_back(page.Color(meshlet, v));
				if (page.HasSkinning()) {
					const auto [joints, weights] = page.Influences(meshlet, v);
					g.influences.resize(g.positions.size());
					g.influences.back() = { joints, weights };
				}
			}
			// Every cluster names its palette slot in descriptor word 15 (ClusterLODClustering; 0 for a mesh without slots): its
			// triangles keep it, as the part-local slot a merge offsets by the item's material base.
			const uint16_t slot = static_cast<uint16_t>(meshlet.descriptor.materialSlot);
			for (uint32_t t = 0; t < meshlet.triangleCount; ++t) {
				const auto tri = page.Triangle(meshlet, t);
				g.indices.insert(g.indices.end(), { base + tri[0], base + tri[1], base + tri[2] });
				g.triangleSlots.push_back(slot);
			}
		}
		return true;
	};

	ClusterLODMergeGeometry& g = result.geometry;
	// Adds what the hierarchy below a node draws at the cut, placed by the transform. Instance transforms and material bases are the
	// mesh's own (an embedded mesh's are already composed), so a subtree is placed by the instance that reached it, never by a product
	// down the chain, and the cut's error in the subtree's space is maxError over that transform's scale.
	const std::function<bool(uint32_t, const ClusterLODAssemblyTransform*, uint32_t, uint32_t)> appendSubtree =
		[&](uint32_t topNode, const ClusterLODAssemblyTransform* transform, uint32_t slotBase, uint32_t depth) -> bool {
		if (depth > CLOD_ASSEMBLY_MAX_STACK_DEPTH + 8u) {
			result.reason = "embedded meshes nest too deeply";
			return false;
		}
		const float scale = transform ? AssemblyTransformMaxScale(*transform) : 1.0f;
		const float cut = (std::min)(scale > 0.0f ? maxError / scale : maxError, kLargestCut);
		// The subtree's own groups are those its traversal reaches without passing an instance.
		std::vector<uint32_t> groups, instances;
		std::vector<uint8_t> visited(part.Nodes().size(), 0u);
		std::vector<uint32_t> stack{ topNode };
		while (!stack.empty()) {
			const uint32_t n = stack.back();
			stack.pop_back();
			if (n >= part.Nodes().size() || visited[n]) continue;
			visited[n] = 1u;
			const ClusterLODNode& node = part.Nodes()[n];
			if (node.range.kind == CLOD_NODE_INTERNAL) {
				for (uint32_t c = 0; c <= node.range.countMinusOne; ++c) stack.push_back(node.range.indexOrOffset + c);
				continue;
			}
			const uint32_t owner = node.range.ownerGroupId;
			if (owner >= part.Groups().size() || !view.InBranch(owner)) continue;
			if (node.range.kind == CLOD_NODE_PORTAL) {
				if (view.ReplacementError(owner) > cut) instances.push_back(node.range.indexOrOffset);
			} else if ((part.Groups()[owner].flags & kNotClusters) == 0u) {
				groups.push_back(owner);
			}
		}
		std::ranges::sort(groups);
		groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
		std::ranges::sort(instances);
		instances.erase(std::unique(instances.begin(), instances.end()), instances.end());

		for (const uint32_t groupIndex : groups) {
			const ClusterLODGroup& group = part.Groups()[groupIndex];
			const bool drawn = view.ReplacementError(groupIndex) > cut;
			// Voxels have no triangles to give. What they were made from, the triangles they refine into, stands for them.
			const bool source = !view.IsVoxel(groupIndex) && (drawn || view.underVoxels[groupIndex] != 0u);
			if (!drawn && !source) continue;
			const size_t firstVertex = g.positions.size(), firstTriangle = g.triangleSlots.size();
			for (uint32_t s = 0; s < group.segmentCount; ++s) {
				const ClusterLODGroupSegment& segment = part.Segments()[group.firstSegment + s];
				const float error = view.Error(segment);
				if (error > cut) continue; // what it refines into draws instead
				if (drawn) g.error = (std::max)(g.error, error * scale);
				if (source && !appendTriangles(g, groupIndex, segment)) {
					result.reason = "a page could not be read";
					return false;
				}
			}
			PlaceAppended(g, firstVertex, firstTriangle, transform, slotBase);
		}
		for (const uint32_t instanceIndex : instances) {
			if (instanceIndex >= part.Portals().size()) continue;
			const ClusterLODAssemblyInstance& instance = part.Portals()[instanceIndex];
			const bool own = instance.transformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL && instance.transformIndex < part.Transforms().size();
			const ClusterLODAssemblyTransform ownTransform = own ? part.Transforms()[instance.transformIndex] : ClusterLODAssemblyTransform{};
			const ClusterLODAssemblyTransform* placed = own ? &ownTransform : transform;
			const uint32_t base = own && instance.transformIndex < part.TransformMaterialBases().size()
				? part.TransformMaterialBases()[instance.transformIndex]
				: slotBase;
			if ((instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) == 0u) {
				if (!appendSubtree(instance.targetNode, placed, base, depth + 1u)) return false;
				continue;
			}
			const ClusterLODAssemblyTransform identity{ { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } };
			const ClusterLODAssemblyTransform& partTransform = placed ? *placed : identity;
			const float partScale = AssemblyTransformMaxScale(partTransform);
			const std::shared_ptr<const ClusterLODMergeCut> opened =
				portalPart ? portalPart(instance.stackDepth, branch, partScale > 0.0f ? maxError / partScale : maxError) : nullptr;
			if (!opened || !opened->valid) {
				result.reason = std::format("portal {}: {}", instance.stackDepth, opened ? opened->reason : std::string("no part mesh"));
				return false;
			}
			AppendGeometry(g, opened->geometry, partTransform, base);
			g.error = (std::max)(g.error, opened->geometry.error * partScale);
		}
		return true;
	};
	if (!appendSubtree(part.TopNode(), nullptr, 0u, 0u)) return result;
	if (g.indices.empty()) {
		result.reason = "no triangles at the cut";
		return result;
	}
	result.valid = true;
	return result;
}

ClusterLODMergeCut ExtractClusterLODMergeCut(
	const org::clod::CLodMeshAsset& mesh, uint32_t branch, float maxError, const ClusterLODPortalPartCut& portalPart)
{
	ClusterLODMergeCut unread;
	const auto part = CLodCache::OpenPart(mesh.CacheSource(), &unread.reason);
	if (!part) return unread;
	ClusterLODMergeCut cut = ExtractCut(part->Tables(), [&](uint32_t page) { return part->Page(page); }, branch, maxError, portalPart);
	if (cut.valid && CLodPartView(part->Tables()).Portals().empty()) {
		const CLodCache::PartTargets targets(part->Tables(), part->Index(), CLodCache::PartTargets::EntriesOf(part->Tables(), part->Index()));
		cut.geometry.entryPages = targets.Enter(CLodCache::PartTargets::kWholePart, cut.geometry.error, branch).entries;
		if (branch == CLOD_BRANCH_VOXEL) cut.geometry.cuts = CutsFrom(part->Tables(), [&](uint32_t page) { return part->Page(page); }, targets, branch, cut.geometry.error);
	}
	return cut;
}

ClusterLODMergeCut ExtractClusterLODMergeCut(const ClusterLODPrebuildArtifacts& mesh, uint32_t branch, float maxError)
{
	const auto& pages = mesh.cacheBuildData.meshPageBlobs;
	return ExtractCut(mesh.prebuiltData, [&](uint32_t page) { return page < pages.size() ? std::span<const std::byte>(pages[page]) : std::span<const std::byte>(); }, branch, maxError, {});
}

namespace
{
	// A part of an assembly, wherever its pages are.
	struct AssemblyPart
	{
		const ClusterLODPrebuiltData* tables = nullptr;
		const CLodCache::PartIndex* index = nullptr;
		uint32_t pageCount = 0;
		std::function<std::span<const std::byte>(uint32_t)> page;
	};
}

// The settings name the parts (externalParts), in their order.
static ClusterLODPrebuildArtifacts BuildAssembly(std::span<const AssemblyPart> parts,
	std::span<const ClusterLODAssemblyInstanceSpec> instances, ClusterLODMergeSettings settings, ClusterLODMergeStats* stats)
{
	if (parts.empty() || instances.empty()) throw std::runtime_error("ClusterLOD assembly: needs parts and instances");

	struct Part
	{
		ClusterLODMergePartInfo info;
		bool voxels = false;
		bool skinned = false;
		CLodCache::PartTargets targets;
		std::map<std::pair<float, uint32_t>, uint32_t> cuts; // (error, branch): into geometries
	};
	std::vector<Part> described(parts.size());
	for (size_t p = 0; p < parts.size(); ++p) {
		const ClusterLODPrebuiltData& mesh = *parts[p].tables;
		if (mesh.groups.empty() || mesh.nodes.empty()) throw std::runtime_error("ClusterLOD assembly: a part has no CLod hierarchy");
		const bool skinned = std::ranges::any_of(mesh.nodeSkinningInfos, [](const ClusterLODNodeSkinningInfo& info) { return info.boneCount != 0u || info.flags != 0u; });
		described[p].skinned = skinned;
		described[p].info = DescribeClusterLODMergePart(mesh, skinned && settings.skeletons.empty());
		described[p].targets = CLodCache::PartTargets(mesh, *parts[p].index, CLodCache::PartTargets::EntriesOf(mesh, *parts[p].index));
		described[p].voxels = std::ranges::any_of(mesh.groups, [](const ClusterLODGroup& group) { return (group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u; });
		for (uint32_t number = 0; number < parts[p].pageCount && described[p].info.valid; ++number) {
			const std::span<const std::byte> bytes = parts[p].page(number);
			CLodCache::TrianglePage page;
			if (CLodCache::GetPageKind(bytes) != CLodCache::PageKind::Triangle || !CLodCache::TrianglePage::Parse(bytes, page)) continue;
			if (!page.HasNormals()) {
				described[p].info.valid = false;
				described[p].info.reason = "no normals";
			}
		}
		if (!described[p].info.valid) spdlog::info("ClusterLOD assembly: placements of part {} do not merge: {}", settings.externalParts[p].primPath, described[p].info.reason);
	}

	std::vector<ClusterLODMergeGeometry> geometries;
	std::vector<ClusterLODMergeItem> items;
	std::vector<std::span<const uint32_t>> boneRemaps;
	items.reserve(instances.size());
	bool voxels = false;
	const auto cut = [&](uint32_t p, uint32_t branch, float maxError) -> uint32_t {
		const ClusterLODMergePartInfo& info = described[p].info;
		const std::pair key{ info.CutErrorWithin(maxError), branch };
		const auto [it, added] = described[p].cuts.try_emplace(key, UINT32_MAX);
		if (added) {
			ClusterLODMergeCut extracted = ExtractCut(*parts[p].tables, parts[p].page, branch, key.first, {});
			// A cluster can wait for no more pages than a link names, so a portal into a large part opens at a coarser cut.
			for (auto coarser = std::ranges::upper_bound(info.cutErrors, key.first); extracted.valid; ++coarser) {
				extracted.geometry.entryPages = described[p].targets.Enter(CLodCache::PartTargets::kWholePart, extracted.geometry.error, branch).entries;
				// A voxel node chooses among the cuts itself.
				if (branch == CLOD_BRANCH_VOXEL || extracted.geometry.entryPages.size() <= CLOD_LINK_MAX_TARGETS || coarser == info.cutErrors.end()) break;
				extracted = ExtractCut(*parts[p].tables, parts[p].page, branch, *coarser, {});
			}
			if (!extracted.valid) throw std::runtime_error("ClusterLOD assembly: " + extracted.reason);
			if (branch == CLOD_BRANCH_VOXEL) extracted.geometry.cuts = CutsFrom(*parts[p].tables, parts[p].page, described[p].targets, branch, extracted.geometry.error);
			it->second = static_cast<uint32_t>(geometries.size());
			geometries.push_back(std::move(extracted.geometry));
		}
		return it->second;
	};
	for (const ClusterLODAssemblyInstanceSpec& spec : instances) {
		if (spec.partIndex >= parts.size()) throw std::runtime_error("ClusterLOD assembly: instance part out of range");
		const ClusterLODPrebuiltData& mesh = *parts[spec.partIndex].tables;
		if (spec.rootNode >= mesh.nodes.size()) throw std::runtime_error("ClusterLOD assembly: instance root node out of range");
		const Part& part = described[spec.partIndex];
		if (uint64_t{ spec.materialBase } + (std::max)(mesh.materialSlotCount, 1u) > (std::max)(settings.materialSlotCount, 1u)) {
			throw std::runtime_error("ClusterLOD assembly: an instance's materials are out of range of the palette");
		}
		ClusterLODMergeItem item;
		item.materialBase = spec.materialBase;
		item.part = spec.partIndex;
		item.partTraversalDepth = mesh.maxTraversalDepth;
		item.partNode = spec.rootNode;
		DirectX::XMStoreFloat4x4(&item.partToHierarchy, ToMatrix(spec.transform));
		item.partLodSphere = mesh.nodes[spec.rootNode].traversalMetric.lodBoundingSphere;
		item.flags = spec.flags;
		if (!spec.boneRemapIndices.empty()) {
			item.boneRemap = static_cast<uint32_t>(boneRemaps.size());
			boneRemaps.push_back(spec.boneRemapIndices);
			item.skinBase = spec.skinBase;
		}
		// Geometry is a cut of the whole part.
		item.keepOpen = spec.keepOpen || !part.info.valid || (!spec.boneRemapIndices.empty() && settings.skeletons.empty()) || (part.skinned && spec.boneRemapIndices.empty()) || spec.rootNode != part.info.topNode ? 1u : 0u;
		if (item.keepOpen == 0u) {
			const float entry = ClusterLODMergeEntryError(settings, part.info.radius, item.partToHierarchy);
			item.geometry = cut(spec.partIndex, CLOD_BRANCH_TRIANGLE, entry);
			if (part.voxels) item.voxelGeometry = cut(spec.partIndex, CLOD_BRANCH_VOXEL, ClusterLODMergeVoxelEntryError(settings, part.info.radius, item.partToHierarchy));
			voxels |= part.voxels;
		}
		items.push_back(std::move(item));
	}
	// Each item has its portal's group and at most as many nodes' above it, once a branch.
	if (instances.size() * (voxels ? 4u : 2u) >= 0xFFFFu) {
		for (ClusterLODMergeItem& item : items) {
			item.keepOpen = 1u;
			item.voxelGeometry = UINT32_MAX;
		}
	}
	settings.assembly = true;
	settings.boneRemaps = boneRemaps;
	return BuildClusterLODMergeHierarchy(geometries, items, settings, stats);
}

ClusterLODPrebuildArtifacts BuildClusterLODAssembly(std::span<const ClusterLODExternalPart> parts,
	std::span<const ClusterLODAssemblyInstanceSpec> instances, ClusterLODMergeSettings settings, ClusterLODMergeStats* stats)
{
	CLodCache::ThrowIfCacheOnly("BuildClusterLODAssembly");
	std::vector<std::shared_ptr<const CLodCache::OpenedPart>> opened; // keeps the parts' files mapped
	std::vector<AssemblyPart> named;
	settings.externalParts.assign(parts.begin(), parts.end());
	for (ClusterLODExternalPart& part : settings.externalParts) {
		const ClusterLODCacheSource source{
			.sourceIdentifier = part.sourceIdentifier, .primPath = part.primPath, .subsetName = part.subsetName, .buildConfigHash = part.buildConfigHash };
		std::string error;
		const auto file = CLodCache::OpenPart(source, &error);
		if (!file) throw std::runtime_error(std::format("ClusterLOD assembly: part '{}' {}: {}", part.sourceIdentifier, part.primPath, error));
		const ClusterLODPrebuiltData& tables = file->Tables();
		if (!CLodPartView(tables).Portals().empty()) throw std::runtime_error("ClusterLOD assembly: a named part has portals of its own");
		part.nodeCount = static_cast<uint32_t>(tables.nodes.size());
		part.content = file->ContentHash();
		named.push_back({ &tables, &file->Index(), static_cast<uint32_t>(tables.pageDiskLocators.size()), [file = file.get()](uint32_t page) { return file->Page(page); } });
		opened.push_back(file);
	}
	settings.paletteParts.clear();
	return BuildAssembly(named, instances, std::move(settings), stats);
}

ClusterLODExternalPart DescribeClusterLODExternalPart(const org::clod::CLodMeshAsset& part)
{
	const ClusterLODCacheSource& source = part.CacheSource();
	ClusterLODExternalPart out;
	out.sourceIdentifier = source.sourceIdentifier;
	out.primPath = source.primPath;
	out.subsetName = source.subsetName;
	out.buildConfigHash = source.buildConfigHash;
	out.nodeCount = static_cast<uint32_t>(part.Part().Nodes().size());
	return out;
}

std::string ClusterLODExternalPartMismatch(const ClusterLODExternalPart& expected, const org::clod::CLodMeshAsset& part)
{
	const ClusterLODExternalPart actual = DescribeClusterLODExternalPart(part);
	if (actual.sourceIdentifier != expected.sourceIdentifier || actual.primPath != expected.primPath || actual.subsetName != expected.subsetName) {
		return std::format("the mesh is '{}' {} '{}', not the part's cache '{}' {} '{}'", actual.sourceIdentifier, actual.primPath,
			actual.subsetName, expected.sourceIdentifier, expected.primPath, expected.subsetName);
	}
	if (actual.buildConfigHash != expected.buildConfigHash) {
		return std::format("the part was rebuilt (build hash {:016x}, the table names {:016x})", actual.buildConfigHash, expected.buildConfigHash);
	}
	// A registered mesh may have released its CPU nodes (MeshCpuDataPolicy): the cache identity then has to do.
	if (actual.nodeCount != 0u && actual.nodeCount != expected.nodeCount) {
		return std::format("the part has {} nodes, the table was built against {}", actual.nodeCount, expected.nodeCount);
	}
	if ((expected.flags & CLOD_EXTERNAL_PART_FLAG_NESTED) != 0u || !part.ExternalParts().empty()) {
		return "the part is itself a merged mesh: a portal cannot open one (merging embeds it instead)";
	}
	return {};
}

bool LoadClusterLODMergeEmbeddedMesh(const ClusterLODCacheSource& source, ClusterLODMergeEmbeddedMesh& out, std::string* outReason)
{
	const auto part = CLodCache::OpenPart(source, outReason);
	if (!part) return false;
	if (part->Tables().externalParts.empty() || part->Tables().paletteParts.empty()) {
		if (outReason) *outReason = "not a merged mesh (no external parts, or no palette)";
		return false;
	}
	out.data = part->Tables();
	out.meshPageBlobs.clear();
	for (uint32_t page = 0; page < out.data.pageDiskLocators.size(); ++page) {
		const std::span<const std::byte> bytes = part->Page(page);
		out.meshPageBlobs.emplace_back(bytes.begin(), bytes.end());
	}
	return true;
}

std::string ValidateClusterLODMergedMeshParts(const ClusterLODPrebuiltData& prebuiltData,
	std::span<const org::clod::CLodMeshAsset* const> parts, const std::function<bool(std::size_t part)>& partHasMaterial)
{
	if (prebuiltData.externalParts.empty() || prebuiltData.paletteParts.empty()) return "the cache names no external parts";
	if (parts.size() != prebuiltData.externalParts.size()) {
		return std::format("{} parts given, the cache names {}", parts.size(), prebuiltData.externalParts.size());
	}
	if (prebuiltData.paletteParts.size() != (std::max)(prebuiltData.materialSlotCount, 1u)) {
		return std::format("the palette has {} slots, the clusters {}", prebuiltData.paletteParts.size(), prebuiltData.materialSlotCount);
	}
	for (std::size_t i = 0; i < parts.size(); ++i) {
		if (!parts[i]) return std::format("part {} is missing", i);
		if (auto mismatch = ClusterLODExternalPartMismatch(prebuiltData.externalParts[i], *parts[i]); !mismatch.empty()) {
			return std::format("part {} ('{}'): {}", i, prebuiltData.externalParts[i].assetKey, mismatch);
		}
	}
	for (const uint32_t part : prebuiltData.paletteParts) {
		if (part >= parts.size() || !partHasMaterial(part)) return std::format("palette part {} has no material", part);
	}
	return {};
}

} // namespace org::clod
