// Merge hierarchies: see include/BasicRenderer/Assets/Import/ClusterLODMergeHierarchy.h and docs/merge_hierarchies.md.
//
// Every entity (an item, or a node made of entities) has a representation: geometry in hierarchy space and the error
// of that geometry against what it stands for. A node's representation is its children's, merged and simplified, and
// its error is never below theirs. N's children are its members. They refine apart: every cluster of N comes from one of them.
// Where a surface crosses members (sharedItemBorders) or one voxel covers several, those members refine together, as one member set.
// So do small child nodes (memberSetClusters).
// For node N, in the cut rules the renderer uses (a group's error is the error of whatever replaces it):
//   M_S  what replaces N's clusters of member set S: a group with sphere(N), error(N), which they refine into. It holds the
//        clusters of a child node, or the portal of a child item (a link group: portals and nothing else).
//   T    a node with no parent has its clusters in a group of its own, and an item with no parent has its portal in one, with the
//        largest error: nothing replaces them.
// So N's clusters of S draw while N is good enough and wanted, and what replaces them is wanted, usable and dropped together. N's sets
// are wanted together too, but arrive apart.
//
// A group's residency tells of its own part's pages only. A set of a node and an item would hold clusters whose use depends on
// another part's pages, and so would everything finer than them. So a set is nodes or items, never both: the items of a mixed one
// get a node of their own each, which stands for exactly what the portal under it enters (a pass-through node).
//
// With voxel items (forked parts) the levels are built twice into one root, a triangle pass and a voxel pass, whose
// groups are tagged CLOD_GROUP_FLAG_BRANCH_TRIANGLE and _VOXEL. In the voxel pass a voxel item has no triangles: its
// part's voxel source is voxelized, together with its voxel siblings', by the node above it, into voxel groups (one per
// material slot). All voxel children of a node are one member set. The groups of a set of nodes (triangles, then one per node and
// slot) are used together: each but the last has CLOD_GROUP_FLAG_USED_WITH_NEXT and is the next one's parent, so that the last is
// resident when all are, and what is finer than any of them has the last as its parent.
//
// An item may embed a merged mesh (the header's "Nesting"): its portal then leads to a non-portal instance whose target is
// a copy of that mesh, appended after the root's own hierarchy is built (EmbedMergedMesh).

#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <format>
#include <numeric>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include <meshoptimizer.h>
#include <spdlog/spdlog.h>

#include <ORGClusterLOD/CLodBuildHost.h>
#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/ClusterLODMergedMesh.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include "Build/ClusterLODBuildState.h"
#include "Build/ClusterLODHierarchy.h"
#include "Build/ClusterLODMergeSkinning.h"
#include "Build/ClusterLODPagePlanner.h"
#include "Build/ClusterLODSkinningSidecar.h"

namespace org::clod {

namespace
{
	using namespace DirectX;
	using clod_detail::ClusterLODBuildState;
	using clod_detail::NodeBoneSet;

	constexpr uint32_t kVertexFlags = org::clod::kVertexNormals | org::clod::kVertexTexcoords | org::clod::kVertexColors;

	struct Vertex
	{
		XMFLOAT3 position;
		XMFLOAT3 normal;
		XMFLOAT2 uv;
		XMFLOAT3 color;
		uint32_t slot;
		uint32_t item; // the leaf entity it is from; 0 with sharedItemBorders, where all of a node's members are one set
	};

	struct Representation
	{
		std::vector<Vertex> vertices;
		std::vector<uint32_t> indices;
		std::vector<ClusterLODMergeInfluences> influences; // by vertex, joints of the entity's skeleton; empty when no bone moves it
		std::vector<XMFLOAT2> moreUvs; // by vertex, then set: the UV sets after the first, as many as any item of the build has
		float error = 0.0f;
		XMFLOAT4 sphere{ 0, 0, 0, 0 };
	};

	// Adds a child's triangles.
	void Append(Representation& to, const Representation& from)
	{
		const uint32_t base = static_cast<uint32_t>(to.vertices.size());
		if (!from.influences.empty() || !to.influences.empty()) {
			to.influences.resize(base);
			to.influences.insert(to.influences.end(), from.influences.begin(), from.influences.end());
			to.influences.resize(base + from.vertices.size());
		}
		to.vertices.insert(to.vertices.end(), from.vertices.begin(), from.vertices.end());
		to.moreUvs.insert(to.moreUvs.end(), from.moreUvs.begin(), from.moreUvs.end());
		for (const uint32_t index : from.indices) to.indices.push_back(base + index);
	}

	// A cluster of a node's triangles, by the node's own vertices.
	struct NodeCluster
	{
		std::vector<uint32_t> indices;
		XMFLOAT4 sphere{ 0, 0, 0, 0 };
		uint32_t vertexCount = 0;
		uint32_t slot = 0;
		uint32_t set = 0; // into the node's memberSets
	};

	// What a node of voxels takes to draw, or its children where it would take over from them, and its cost in cubes: ClusterLODMergeSettings::voxelClusterCost.
	struct VoxelDrawing
	{
		double primitives = 0.0, clusters = 0.0, leaves = 0.0;

		double Cost(const ClusterLODMergeSettings& settings) const { return primitives + clusters * settings.voxelClusterCost + leaves * settings.voxelLeafCost; }
		VoxelDrawing Times(double by) const { return { primitives * by, clusters * by, leaves * by }; }
		void Add(const VoxelDrawing& of) { primitives += of.primitives, clusters += of.clusters, leaves += of.leaves; }
	};

	struct Entity
	{
		bool leaf = true;
		uint32_t item = 0;
		std::vector<uint32_t> children;
		Representation rep;
		uint32_t level = 0;
		uint32_t parent = UINT32_MAX;
		bool folded = false;    // a node holding its children's exact triangles: no member sets, no portals below
		bool absorbed = false;  // not built: a folded node inside a folded node, a node dissolved into its parent, or one given up
		std::vector<std::vector<uint32_t>> memberSets; // the children, by what refines together
		uint32_t rejected = 0;  // groupings of it that would have been over maxNodeError
		std::vector<NodeCluster> clusters; // a node's triangles as clusters, of one material and one member set
		uint32_t heldBy = UINT32_MAX;      // the set of groups it is in, once built (nodes, and items with portals)
		// Voxel pass.
		bool voxel = false;          // a leaf drawn as voxels
		bool skinned = false;        // of a node: something in it has bones
		VoxelDrawing drawing;        // of a node of voxels
		uint64_t bytes = 0;          // of its voxels
		std::vector<uint32_t> voxelItems; // those items (a leaf's: its own), whose source triangles a node's voxels are made from
		size_t voxelVertices = 0;    // of those triangles
		size_t voxelTriangles = 0;
		std::vector<std::pair<uint32_t, clod_detail::MergeVoxelization>> voxels; // a node's voxels, by palette slot
		std::vector<uint64_t> voxelBytes; // of the pages that each of these takes
		// What a cluster that refines into it waits for (leaves).
		uint32_t part = 0;
		std::span<const uint32_t> entryPages;
		float entryError = 0.0f; // of the part's cut that its portal enters, in part space
		uint32_t skinBase = 0; // the slot of its skeleton
	};

	XMFLOAT4 MergeSpheres(XMFLOAT4 a, XMFLOAT4 b)
	{
		if (a.w <= 0.0f) return b;
		if (b.w <= 0.0f) return a;
		const XMVECTOR ca = XMVectorSet(a.x, a.y, a.z, 0), cb = XMVectorSet(b.x, b.y, b.z, 0);
		const float d = XMVectorGetX(XMVector3Length(XMVectorSubtract(cb, ca)));
		if (d + b.w <= a.w) return a;
		if (d + a.w <= b.w) return b;
		const float r = 0.5f * (d + a.w + b.w);
		const XMVECTOR c = d > 1e-12f ? XMVectorAdd(ca, XMVectorScale(XMVectorSubtract(cb, ca), (r - a.w) / d)) : ca;
		return XMFLOAT4(XMVectorGetX(c), XMVectorGetY(c), XMVectorGetZ(c), r * (1.0f + 1e-5f));
	}

	// positions: a random access range of XMFLOAT3.
	XMFLOAT4 SphereOfPositions(const auto& positions)
	{
		if (std::ranges::empty(positions)) return XMFLOAT4(0, 0, 0, 0);
		XMFLOAT3 lo = positions[0], hi = lo;
		for (const XMFLOAT3 p : positions) {
			lo = XMFLOAT3((std::min)(lo.x, p.x), (std::min)(lo.y, p.y), (std::min)(lo.z, p.z));
			hi = XMFLOAT3((std::max)(hi.x, p.x), (std::max)(hi.y, p.y), (std::max)(hi.z, p.z));
		}
		const XMFLOAT3 c(0.5f * (lo.x + hi.x), 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z));
		float r = 0.0f;
		for (const XMFLOAT3 p : positions) {
			const float dx = p.x - c.x, dy = p.y - c.y, dz = p.z - c.z;
			r = (std::max)(r, std::sqrt(dx * dx + dy * dy + dz * dz));
		}
		return XMFLOAT4(c.x, c.y, c.z, r * (1.0f + 1e-5f));
	}

	float MaxScale(const XMFLOAT4X4& m)
	{
		// Row vectors (p' = p M): the axes' images are the rows.
		return LinearMapMaxScale({ m._11, m._12, m._13 }, { m._21, m._22, m._23 }, { m._31, m._32, m._33 });
	}

	// Row-vector matrix to the column-vector 3x4 rows ClusterLODAssemblyTransform stores.
	ClusterLODAssemblyTransform ToAssemblyTransform(const XMFLOAT4X4& m)
	{
		ClusterLODAssemblyTransform t{};
		t.row0 = XMFLOAT4(m._11, m._21, m._31, m._41);
		t.row1 = XMFLOAT4(m._12, m._22, m._32, m._42);
		t.row2 = XMFLOAT4(m._13, m._23, m._33, m._43);
		return t;
	}

	Representation LeafRepresentation(const ClusterLODMergeGeometry& g, const ClusterLODMergeItem& item, uint32_t entity, const ClusterLODMergeSettings& settings,
		std::span<const uint32_t> slotOf, uint32_t moreUvSets)
	{
		Representation rep;
		const XMMATRIX m = XMLoadFloat4x4(&item.partToHierarchy);
		XMMATRIX normalMatrix = XMMatrixTranspose(XMMatrixInverse(nullptr, m));
		const size_t vertexCount = g.positions.size();
		const bool skinned = !settings.skeletons.empty() && g.influences.size() == vertexCount && vertexCount != 0u;
		const std::span<const uint32_t> bones = item.boneRemap != UINT32_MAX ? settings.boneRemaps[item.boneRemap] : std::span<const uint32_t>{};
		// One output vertex per (source vertex, material slot): a part's mesh is one material, but a vertex shared by
		// triangles of two slots must split so every vertex has exactly one.
		std::unordered_map<uint64_t, uint32_t> outputVertex;
		outputVertex.reserve(vertexCount);
		const size_t triangleCount = g.indices.size() / 3u;
		rep.indices.reserve(g.indices.size());
		// The runtime turns a mirroring portal's triangles. A merged node is drawn without the transform, so they are turned here.
		const bool mirrored = XMVectorGetX(XMMatrixDeterminant(m)) < 0.0f;
		for (size_t t = 0; t < triangleCount; ++t) {
			const uint32_t slot = t < g.triangleSlots.size() ? g.triangleSlots[t] : 0u;
			for (uint32_t k = 0; k < 3u; ++k) {
				const uint32_t corner = mirrored && k != 0u ? 3u - k : k;
				const uint32_t source = g.indices[t * 3u + corner];
				if (source >= vertexCount) throw std::runtime_error("merge hierarchy: item geometry index out of range");
				const uint64_t key = (static_cast<uint64_t>(source) << 16u) | slot;
				auto [it, inserted] = outputVertex.try_emplace(key, static_cast<uint32_t>(rep.vertices.size()));
				if (inserted) {
					Vertex v{};
					XMStoreFloat3(&v.position, XMVector3TransformCoord(XMLoadFloat3(&g.positions[source]), m));
					const XMFLOAT3 n0 = source < g.normals.size() ? g.normals[source] : XMFLOAT3(0, 0, 1);
					XMStoreFloat3(&v.normal, XMVector3Normalize(XMVector3TransformNormal(XMLoadFloat3(&n0), normalMatrix)));
					v.uv = source < g.uvs.size() ? g.uvs[source] : XMFLOAT2(0, 0);
					v.color = source < g.colors.size() ? g.colors[source] : XMFLOAT3(1, 1, 1);
					v.slot = item.materialBase + slot;
					if (v.slot < slotOf.size()) v.slot = slotOf[v.slot];
					v.item = entity;
					rep.vertices.push_back(v);
					for (uint32_t set = 0; set < moreUvSets; ++set) {
						const size_t at = size_t{ source } * g.moreUvSets + set;
						rep.moreUvs.push_back(set < g.moreUvSets && at < g.moreUvs.size() ? g.moreUvs[at] : XMFLOAT2(0, 0));
					}
					if (skinned) {
						ClusterLODMergeInfluences of = g.influences[source];
						for (uint32_t i = 0; i < of.joints.size(); ++i) {
							if (of.weights[i] <= 0.0f) {
								of.joints[i] = 0u;
								continue;
							}
							if (item.boneRemap != UINT32_MAX) of.joints[i] = of.joints[i] < bones.size() ? bones[of.joints[i]] : UINT32_MAX;
							if (of.joints[i] >= settings.skeletons[item.skinBase].size()) throw std::runtime_error("merge hierarchy: a vertex names a bone out of range");
						}
						rep.influences.push_back(of);
					}
				}
				rep.indices.push_back(it->second);
			}
		}
		rep.error = (std::max)(g.error, 0.0f) * MaxScale(item.partToHierarchy);
		XMFLOAT4 sphere = item.partLodSphere;
		{
			const XMVECTOR c = XMVector3TransformCoord(XMVectorSet(sphere.x, sphere.y, sphere.z, 1), m);
			sphere = XMFLOAT4(XMVectorGetX(c), XMVectorGetY(c), XMVectorGetZ(c), sphere.w * MaxScale(item.partToHierarchy));
		}
		rep.sphere = MergeSpheres(sphere, SphereOfPositions(rep.vertices | std::views::transform(&Vertex::position)));
		return rep;
	}

	// ---- What voxels are made from when a node has too many source triangles (ClusterLODMergeSettings::nodeVoxelSourceTriangles)

	float LongestSide(const XMFLOAT3& low, const XMFLOAT3& high) { return (std::max)({ high.x - low.x, high.y - low.y, high.z - low.z }); }

	// The triangles of a geometry that hang together, by position and material slot: a leaf, a trunk. Numbered so that neighbours follow each other.
	struct Pieces
	{
		struct Piece
		{
			XMFLOAT3 low{ FLT_MAX, FLT_MAX, FLT_MAX }, high{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
			double area = 0.0;
			XMVECTOR Centre() const { return XMVectorScale(XMVectorAdd(XMLoadFloat3(&low), XMLoadFloat3(&high)), 0.5f); }
		};
		std::vector<Piece> pieces;
		std::vector<uint32_t> of; // by triangle

		Pieces() = default;
		explicit Pieces(const ClusterLODMergeGeometry& g) : of(g.indices.size() / 3u)
		{
			if (of.empty()) return;
			std::vector<uint32_t> parent(g.positions.size());
			meshopt_generatePositionRemap(parent.data(), &g.positions[0].x, g.positions.size(), sizeof(XMFLOAT3));
			const auto root = [&](uint32_t v) {
				while (parent[v] != v) v = parent[v] = parent[parent[v]];
				return v;
			};
			for (size_t t = 0; t < of.size(); ++t) {
				const uint32_t a = root(g.indices[t * 3u]);
				parent[root(g.indices[t * 3u + 1u])] = a;
				parent[root(g.indices[t * 3u + 2u])] = root(a);
			}
			std::unordered_map<uint64_t, uint32_t> named;
			for (size_t t = 0; t < of.size(); ++t) {
				const uint64_t name = static_cast<uint64_t>(root(g.indices[t * 3u])) << 16u | (t < g.triangleSlots.size() ? g.triangleSlots[t] : 0u);
				of[t] = named.try_emplace(name, static_cast<uint32_t>(pieces.size())).first->second;
				if (of[t] == pieces.size()) pieces.emplace_back();
				Piece& piece = pieces[of[t]];
				for (uint32_t k = 0; k < 3u; ++k) {
					const XMVECTOR p = XMLoadFloat3(&g.positions[g.indices[t * 3u + k]]);
					XMStoreFloat3(&piece.low, XMVectorMin(XMLoadFloat3(&piece.low), p));
					XMStoreFloat3(&piece.high, XMVectorMax(XMLoadFloat3(&piece.high), p));
				}
				piece.area += Area(g, &g.indices[t * 3u]);
			}
			std::vector<XMFLOAT3> centres;
			for (const Piece& piece : pieces) XMStoreFloat3(&centres.emplace_back(), piece.Centre());
			std::vector<uint32_t> number(pieces.size());
			meshopt_spatialSortRemap(number.data(), &centres[0].x, centres.size(), sizeof(XMFLOAT3));
			std::vector<Piece> sorted(pieces.size());
			for (size_t p = 0; p < pieces.size(); ++p) sorted[number[p]] = pieces[p];
			pieces = std::move(sorted);
			for (uint32_t& p : of) p = number[p];
		}
		static double Area(const ClusterLODMergeGeometry& g, const uint32_t* corner)
		{
			return Area(XMLoadFloat3(&g.positions[corner[0]]), XMLoadFloat3(&g.positions[corner[1]]), XMLoadFloat3(&g.positions[corner[2]]));
		}
		static double Area(FXMVECTOR a, FXMVECTOR b, FXMVECTOR c)
		{
			return 0.5 * XMVectorGetX(XMVector3Length(XMVector3Cross(XMVectorSubtract(b, a), XMVectorSubtract(c, a))));
		}
	};

	// A geometry whose surfaces are simplified as far as a tolerance much smaller than the voxels allows. The rest is loose, and its triangles
	// stay as they are: pieces smaller than about a voxel, such as leaves, and those that lose area or keep over half of their triangles.
	// No tolerance: everything is loose.
	struct SimplerSource
	{
		std::vector<uint32_t> surface; // indices of the simplified pieces' triangles, into the geometry's vertices
		std::vector<uint16_t> surfaceSlots;
		std::vector<uint32_t> loose;   // the other triangles of the geometry

		SimplerSource() = default;
		SimplerSource(const ClusterLODMergeGeometry& g, const Pieces& pieces, float tolerance)
		{
			if (g.indices.empty()) return;
			if (tolerance == 0.0f) {
				loose.resize(pieces.of.size());
				std::iota(loose.begin(), loose.end(), 0u);
				return;
			}
			// What a place shows counts as the place does: texture coordinates at the density they have, on average.
			const uint32_t sets = (std::min)(1u + g.moreUvSets, 4u);
			std::vector<float> attributes(g.positions.size() * sets * 2u, 0.0f);
			const auto uvOf = [&](uint32_t set, size_t v) {
				const std::vector<XMFLOAT2>& from = set == 0u ? g.uvs : g.moreUvs;
				const size_t at = set == 0u ? v : v * g.moreUvSets + set - 1u;
				return at < from.size() ? from[at] : XMFLOAT2(0, 0);
			};
			for (uint32_t set = 0; set < sets; ++set) {
				double area = 0.0, uvArea = 0.0;
				for (size_t t = 0; t < pieces.of.size(); ++t) {
					const XMFLOAT2 a = uvOf(set, g.indices[t * 3u]), b = uvOf(set, g.indices[t * 3u + 1u]), c = uvOf(set, g.indices[t * 3u + 2u]);
					uvArea += 0.5 * std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
				}
				for (const Pieces::Piece& piece : pieces.pieces) area += piece.area;
				const float scale = uvArea > 0.0 && std::isfinite(uvArea) ? static_cast<float>(std::sqrt(area / uvArea)) : 0.0f;
				for (size_t v = 0; v < g.positions.size(); ++v) {
					const XMFLOAT2 uv = uvOf(set, v);
					attributes[v * sets * 2u + set * 2u] = uv.x * scale;
					attributes[v * sets * 2u + set * 2u + 1u] = uv.y * scale;
				}
			}
			std::array<float, 8> weights;
			weights.fill(1.0f / (std::max)(meshopt_simplifyScale(&g.positions[0].x, g.positions.size(), sizeof(XMFLOAT3)), 1e-12f));
			// A part's triangles need not share vertices: those that differ in nothing the simplifier keeps are one to it. A cluster cut has many.
			// Each of the triangles that stay takes its own normal of the ones a place has (hard edges, sheets back to back).
			std::vector<uint32_t> welded(g.positions.size()), first(g.positions.size(), UINT32_MAX), nextEqual(g.positions.size(), UINT32_MAX);
			std::vector<meshopt_Stream> streams{ { g.positions.data(), sizeof(XMFLOAT3), sizeof(XMFLOAT3) }, { attributes.data(), sets * 2u * sizeof(float), sets * 2u * sizeof(float) } };
			if (g.influences.size() == g.positions.size()) streams.push_back({ g.influences.data(), sizeof(g.influences[0]), sizeof(g.influences[0]) });
			meshopt_generateVertexRemapMulti(welded.data(), nullptr, welded.size(), welded.size(), streams.data(), streams.size());
			for (uint32_t v = 0; v < welded.size(); ++v) {
				if (first[welded[v]] == UINT32_MAX) first[welded[v]] = v;
				welded[v] = first[welded[v]];
				if (welded[v] == v || g.normals.empty()) continue;
				nextEqual[v] = nextEqual[welded[v]];
				nextEqual[welded[v]] = v;
			}
			const auto facing = [&](uint32_t v, FXMVECTOR face) {
				uint32_t best = v;
				float most = -1.0f;
				for (uint32_t of = v; of != UINT32_MAX && !g.normals.empty(); of = nextEqual[of]) {
					const float along = XMVectorGetX(XMVector3Dot(XMLoadFloat3(&g.normals[of]), face));
					const float score = std::fabs(along) + 1e-3f * along; // voxels keep an axis: the sign only decides between equals
					if (score > most) { most = score; best = of; }
				}
				return best;
			};
			// Where one bone's triangles meet another's, a longer triangle would move the line between them.
			std::vector<unsigned char> locks;
			if (g.influences.size() == g.positions.size()) {
				locks.resize(g.positions.size());
				const auto bone = [&](uint32_t v) {
					const auto& weight = g.influences[v].weights;
					return g.influences[v].joints[static_cast<size_t>(std::ranges::max_element(weight) - weight.begin())];
				};
				for (size_t t = 0; t < pieces.of.size(); ++t) {
					const uint32_t* const corner = &g.indices[t * 3u];
					if (bone(corner[0]) == bone(corner[1]) && bone(corner[0]) == bone(corner[2])) continue;
					for (uint32_t k = 0; k < 3u; ++k) locks[welded[corner[k]]] = meshopt_SimplifyVertex_Lock;
				}
			}
			std::vector<uint32_t> wide;
			for (uint32_t t = 0; t < pieces.of.size(); ++t) {
				const Pieces::Piece& piece = pieces.pieces[pieces.of[t]];
				(LongestSide(piece.low, piece.high) < 8.0f * tolerance ? loose : wide).push_back(t);
			}
			std::vector<uint32_t> indices, simpler, pieceOfVertex(g.positions.size(), UINT32_MAX);
			// What the tolerance takes area from may still keep it with a smaller one.
			for (uint32_t pass = 0; pass < 3u && !wide.empty(); ++pass, tolerance *= 0.25f) {
				std::map<uint16_t, std::vector<uint32_t>> bySlot;
				for (const uint32_t t : wide) bySlot[t < g.triangleSlots.size() ? g.triangleSlots[t] : uint16_t{ 0 }].push_back(t);
				std::vector<uint8_t> taken(pieces.pieces.size(), 0u);
				for (const auto& [slot, triangles] : bySlot) {
					indices.clear();
					std::vector<uint32_t> before(pieces.pieces.size(), 0u), after(pieces.pieces.size(), 0u);
					std::vector<double> area(pieces.pieces.size(), 0.0);
					for (const uint32_t t : triangles) {
						++before[pieces.of[t]];
						for (uint32_t k = 0; k < 3u; ++k) {
							indices.push_back(welded[g.indices[t * 3u + k]]);
							pieceOfVertex[indices.back()] = pieces.of[t];
						}
					}
					simpler.resize(indices.size());
					simpler.resize(meshopt_simplifyWithAttributes(simpler.data(), indices.data(), indices.size(), &g.positions[0].x, g.positions.size(), sizeof(XMFLOAT3),
						attributes.data(), sets * 2u * sizeof(float), weights.data(), sets * 2u, locks.empty() ? nullptr : locks.data(), 0u, tolerance,
						meshopt_SimplifyErrorAbsolute | meshopt_SimplifySparse, nullptr));
					for (size_t i = 0; i < simpler.size(); i += 3u) {
						const uint32_t piece = pieceOfVertex[simpler[i]];
						++after[piece];
						area[piece] += Pieces::Area(g, &simpler[i]);
					}
					for (const uint32_t t : triangles) {
						const uint32_t p = pieces.of[t];
						taken[p] = after[p] <= before[p] / 2u && std::fabs(area[p] - pieces.pieces[p].area) <= 0.04 * pieces.pieces[p].area ? 1u : 0u;
					}
					for (size_t i = 0; i < simpler.size(); i += 3u) {
						if (taken[pieceOfVertex[simpler[i]]] == 0u) continue;
						const XMVECTOR a = XMLoadFloat3(&g.positions[simpler[i]]);
						const XMVECTOR face = XMVector3Normalize(XMVector3Cross(XMVectorSubtract(XMLoadFloat3(&g.positions[simpler[i + 1u]]), a), XMVectorSubtract(XMLoadFloat3(&g.positions[simpler[i + 2u]]), a)));
						for (uint32_t k = 0; k < 3u; ++k) surface.push_back(facing(simpler[i + k], face));
						surfaceSlots.push_back(slot);
					}
				}
				std::erase_if(wide, [&](uint32_t t) { return taken[pieces.of[t]] != 0u; });
			}
			loose.insert(loose.end(), wide.begin(), wide.end());
		}
	};

	// Between 0 and 1, the same for a piece of an item in every node, so a wider node keeps a part of what a finer one keeps. What is below
	// any limit is spread evenly over consecutive numbers (steps of the golden ratio), and starts elsewhere in every item.
	float ThinningRank(uint32_t item, uint32_t piece)
	{
		uint64_t h = item + 0x9E3779B97F4A7C15ull;
		h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ull;
		h = (h ^ (h >> 27u)) * 0x94D049BB133111EBull;
		return static_cast<float>((static_cast<uint32_t>(h ^ (h >> 31u)) + piece * 2654435769u) >> 8u) * 0x1p-24f;
	}

	// The surfaces, and a share of the loose triangles: whole pieces, evenly chosen, each grown about its centre until the area is what it
	// was. More of the long ones stay, so that none grows past maxLength. A piece too long for that is thinned triangle by triangle.
	ClusterLODMergeGeometry Thinned(const ClusterLODMergeGeometry& from, const Pieces& pieces, const SimplerSource& source, uint32_t item, float share, float maxLength)
	{
		ClusterLODMergeGeometry to;
		to.error = from.error;
		to.moreUvSets = from.moreUvSets;
		const auto add = [&](uint32_t vertex) {
			to.positions.push_back(from.positions[vertex]);
			if (!from.normals.empty()) to.normals.push_back(from.normals[vertex]);
			if (!from.uvs.empty()) to.uvs.push_back(from.uvs[vertex]);
			if (!from.moreUvs.empty()) to.moreUvs.insert(to.moreUvs.end(), from.moreUvs.begin() + vertex * size_t{ from.moreUvSets }, from.moreUvs.begin() + (vertex + size_t{ 1 }) * from.moreUvSets);
			if (!from.colors.empty()) to.colors.push_back(from.colors[vertex]);
			if (!from.influences.empty()) to.influences.push_back(from.influences[vertex]);
			return static_cast<uint32_t>(to.positions.size() - 1u);
		};
		std::unordered_map<uint32_t, uint32_t> kept; // vertices that more than one triangle can have: all but those of what grows
		const auto keep = [&](uint32_t vertex) {
			const auto [at, isNew] = kept.try_emplace(vertex, 0u);
			if (isNew) at->second = add(vertex);
			to.indices.push_back(at->second);
		};
		for (const uint32_t vertex : source.surface) keep(vertex);
		to.triangleSlots = source.surfaceSlots;
		for (const uint32_t t : source.loose) {
			const uint32_t* const corner = &from.indices[t * size_t{ 3 }];
			const XMVECTOR p[3] = { XMLoadFloat3(&from.positions[corner[0]]), XMLoadFloat3(&from.positions[corner[1]]), XMLoadFloat3(&from.positions[corner[2]]) };
			const Pieces::Piece& piece = pieces.pieces[pieces.of[t]];
			float length = LongestSide(piece.low, piece.high);
			XMVECTOR centre = piece.Centre();
			uint32_t name = pieces.of[t];
			if (length * length > share * maxLength * maxLength) {
				length = (std::max)({ XMVectorGetX(XMVector3Length(XMVectorSubtract(p[1], p[0]))), XMVectorGetX(XMVector3Length(XMVectorSubtract(p[2], p[1]))),
					XMVectorGetX(XMVector3Length(XMVectorSubtract(p[0], p[2]))) });
				centre = XMVectorScale(XMVectorAdd(XMVectorAdd(p[0], p[1]), p[2]), 1.0f / 3.0f);
				name = static_cast<uint32_t>(pieces.pieces.size()) + t;
			}
			const float chance = (std::max)(share, (length * length) / (maxLength * maxLength));
			if (chance < 1.0f && ThinningRank(item, name) >= chance) continue;
			to.triangleSlots.push_back(t < from.triangleSlots.size() ? from.triangleSlots[t] : uint16_t{ 0 });
			if (chance >= 1.0f) {
				for (uint32_t k = 0; k < 3u; ++k) keep(corner[k]);
				continue;
			}
			const float growth = 1.0f / std::sqrt(chance);
			for (uint32_t k = 0; k < 3u; ++k) {
				const uint32_t vertex = add(corner[k]);
				XMStoreFloat3(&to.positions[vertex], XMVectorAdd(centre, XMVectorScale(XMVectorSubtract(p[k], centre), growth)));
				to.indices.push_back(vertex);
			}
		}
		return to;
	}

	// The pieces of geometries and their simpler sources, each made when a node first needs it.
	class SimplerSources
	{
	public:
		explicit SimplerSources(std::span<const ClusterLODMergeGeometry> geometries) : m_geometries(geometries), m_pieces(geometries.size()) {}
		const Pieces& PiecesOf(uint32_t geometry)
		{
			Made<Pieces>& made = m_pieces[geometry];
			std::call_once(made.once, [&] { made.value = Pieces(m_geometries[geometry]); });
			return made.value;
		}
		static constexpr int kAllLoose = -1000; // an exponent whose tolerance is 0
		// For a tolerance of 2^exponent in the geometry's space.
		const SimplerSource& Of(uint32_t geometry, int exponent)
		{
			Made<SimplerSource>* made = nullptr;
			{
				std::lock_guard lock(m_mutex);
				made = &m_simpler[{ geometry, exponent }];
			}
			std::call_once(made->once, [&] { made->value = SimplerSource(m_geometries[geometry], PiecesOf(geometry), std::ldexp(1.0f, exponent)); });
			return made->value;
		}

	private:
		template <class T>
		struct Made
		{
			std::once_flag once;
			T value;
		};
		std::span<const ClusterLODMergeGeometry> m_geometries;
		std::vector<Made<Pieces>> m_pieces;
		std::mutex m_mutex;
		std::map<std::pair<uint32_t, int>, Made<SimplerSource>> m_simpler;
	};

	// The items' geometry in hierarchy space, made anew for each node that needs it: all of it together is several times what the largest
	// node holds. Named by leaf entity, which is the item's number.
	struct ItemGeometry
	{
		std::span<const ClusterLODMergeGeometry> geometries;
		std::span<const ClusterLODMergeItem> items;
		const ClusterLODMergeSettings& settings;
		uint32_t moreUvSets = 0;
		uint32_t coverageUvSets = 0; // the further UV sets that ClusterLODMergeSettings::slotCoverage reads
		std::span<const uint32_t> slotOf; // by palette slot, the first with its material; empty when all differ
		SimplerSources& simpler;

		Representation Of(uint32_t item, uint32_t geometry, uint32_t uvSets) const
		{
			static const ClusterLODMergeGeometry none;
			return LeafRepresentation(items[item].keepOpen != 0u ? none : geometries[geometry], items[item], settings.sharedItemBorders ? 0u : item, settings, slotOf, uvSets);
		}
		Representation Triangles(uint32_t item) const { return Of(item, items[item].geometry, moreUvSets); }
		Representation VoxelSource(uint32_t item) const { return Of(item, items[item].voxelGeometry, coverageUvSets); }

		// What VoxelSource gives, with fewer triangles for voxels of a width or more: null for an item without geometry.
		const SimplerSource* Simpler(uint32_t item, float width, bool surfaces) const
		{
			if (items[item].keepOpen != 0u) return nullptr;
			int exponent = 0;
			(void)std::frexp(width / (8.0f * MaxScale(items[item].partToHierarchy)), &exponent); // a power of two, so that placements share them
			return &simpler.Of(items[item].voxelGeometry, surfaces ? exponent - 1 : SimplerSources::kAllLoose);
		}
		Representation ThinnedVoxelSource(uint32_t item, float width, float share, bool surfaces) const
		{
			const SimplerSource* const source = Simpler(item, width, surfaces);
			if (source == nullptr) return VoxelSource(item);
			const uint32_t geometry = items[item].voxelGeometry;
			return LeafRepresentation(Thinned(geometries[geometry], simpler.PiecesOf(geometry), *source, item, share, 0.5f * width / MaxScale(items[item].partToHierarchy)),
				items[item], settings.sharedItemBorders ? 0u : item, settings, slotOf, coverageUvSets);
		}
	};

	// sharedItemBorders: the positions more than one item has, with those items.
	struct PositionHash
	{
		size_t operator()(const std::array<uint32_t, 3>& p) const noexcept
		{
			uint64_t h = (static_cast<uint64_t>(p[0]) << 32u | p[1]) * 0x9E3779B97F4A7C15ull;
			h = (h ^ (h >> 29u) ^ p[2]) * 0xBF58476D1CE4E5B9ull;
			return static_cast<size_t>(h ^ (h >> 32u));
		}
	};
	using SharedPositions = std::unordered_map<std::array<uint32_t, 3>, std::vector<uint32_t>, PositionHash>;

	std::array<uint32_t, 3> PositionKey(const XMFLOAT3& p)
	{
		// + 0 turns -0 into 0, which draws in the same place.
		return { std::bit_cast<uint32_t>(p.x + 0.0f), std::bit_cast<uint32_t>(p.y + 0.0f), std::bit_cast<uint32_t>(p.z + 0.0f) };
	}

	SharedPositions FindSharedPositions(const std::vector<Entity>& leaves, const ItemGeometry& items)
	{
		SharedPositions positions;
		for (uint32_t e = 0; e < leaves.size(); ++e) {
			if (leaves[e].voxel) continue;
			for (const Vertex& v : items.Triangles(e).vertices) {
				std::vector<uint32_t>& of = positions[PositionKey(v.position)];
				if (of.empty() || of.back() != e) of.push_back(e);
			}
		}
		std::erase_if(positions, [](const auto& entry) { return entry.second.size() < 2u; });
		return positions;
	}

	// Children's representations merged and, past the budget, simplified. Material boundaries are vertex seams, which
	// the attribute-aware simplifier keeps; only the sloppy fallback may blend them.
	Representation BuildNodeRepresentation(
		const std::vector<Entity>& entities,
		const std::vector<uint32_t>& children,
		const ItemGeometry& items,
		uint32_t triangleBudget,
		const ClusterLODMergeSettings& settings,
		const SharedPositions& shared,
		const clod_detail::MergeSkeleton* skeleton,
		bool& usedSloppy,
		uint32_t& keptVertices)
	{
		const float maxError = settings.maxNodeError;
		Representation rep;
		float childError = 0.0f;
		for (const uint32_t child : children) {
			const Representation& source = entities[child].rep;
			Append(rep, entities[child].leaf ? items.Triangles(child) : source);
			childError = (std::max)(childError, source.error);
			rep.sphere = MergeSpheres(rep.sphere, source.sphere);
		}
		// A node's error is strictly above its children's, even when it only unions them: the cut needs a parent to
		// switch before its children, never at the same error.
		const float floorError = childError * 1.0001f + 1e-7f;
		rep.error = floorError;
		if (rep.indices.empty()) return rep;
		// Exact children that fit together: the union is exact, so the node stands for them at every distance.
		if (childError <= 0.0f && rep.indices.size() <= static_cast<size_t>(triangleBudget) * 3u) {
			rep.error = 0.0f;
			return rep;
		}
		// Every node simplifies toward its level's error, even under budget: an unsimplified union only duplicates its
		// children's geometry at their error.

		// Weld: coincident positions across children become exactly equal, so the simplifier sees the seams.
		const float targetError = (std::max)(childError * settings.errorGrowth, rep.sphere.w * 1e-4f);
		const size_t moreUvSets = rep.moreUvs.size() / rep.vertices.size();
		std::vector<unsigned char> locks; // empty: none
		if (settings.sharedItemBorders) {
			// The borders are equal already: one vertex for each, and the ones an item outside also has stay.
			std::vector<unsigned int> remap(rep.vertices.size());
			const std::array<meshopt_Stream, 2> streams{ {
				{ rep.vertices.data(), sizeof(Vertex), sizeof(Vertex) }, { rep.moreUvs.data(), moreUvSets * sizeof(XMFLOAT2), moreUvSets * sizeof(XMFLOAT2) } } };
			const size_t unique = meshopt_generateVertexRemapMulti(remap.data(), rep.indices.data(), rep.indices.size(), rep.vertices.size(), streams.data(), moreUvSets != 0u ? 2u : 1u);
			std::vector<Vertex> welded(unique);
			meshopt_remapVertexBuffer(welded.data(), rep.vertices.data(), rep.vertices.size(), sizeof(Vertex), remap.data());
			if (moreUvSets != 0u) {
				std::vector<XMFLOAT2> uvs(unique * moreUvSets);
				meshopt_remapVertexBuffer(uvs.data(), rep.moreUvs.data(), rep.vertices.size(), moreUvSets * sizeof(XMFLOAT2), remap.data());
				rep.moreUvs = std::move(uvs);
			}
			meshopt_remapIndexBuffer(rep.indices.data(), rep.indices.data(), rep.indices.size(), remap.data());
			rep.vertices = std::move(welded);

			std::vector<bool> inside(entities.size(), false);
			std::vector<uint32_t> pending = children;
			while (!pending.empty()) {
				const uint32_t e = pending.back();
				pending.pop_back();
				inside[e] = true;
				pending.insert(pending.end(), entities[e].children.begin(), entities[e].children.end());
			}
			locks.assign(rep.vertices.size(), 0u);
			for (size_t i = 0; i < rep.vertices.size(); ++i) {
				const auto found = shared.find(PositionKey(rep.vertices[i].position));
				if (found == shared.end() || std::ranges::all_of(found->second, [&](uint32_t e) { return inside[e]; })) continue;
				locks[i] = meshopt_SimplifyVertex_Lock;
				++keptVertices;
			}
			triangleBudget += keptVertices;
		} else {
			const float weld = (std::max)(targetError * settings.weldRelativeTolerance, 1e-5f);
			for (Vertex& v : rep.vertices) {
				v.position = XMFLOAT3(std::round(v.position.x / weld) * weld, std::round(v.position.y / weld) * weld, std::round(v.position.z / weld) * weld);
			}
		}
		const unsigned char* const vertexLock = locks.empty() ? nullptr : locks.data();

		// Where bones move the surface apart, a collapse that is flat in the bind pose is not. The poses' displacements count as position does.
		constexpr uint32_t kPoses = clod_detail::MergeSkeleton::kPoses;
		const uint32_t attributeCount = rep.influences.empty() ? 3u : 3u + 3u * kPoses;
		const size_t attributeStride = sizeof(float) * attributeCount;
		std::vector<float> attributes(rep.vertices.size() * attributeCount);
		for (size_t i = 0; i < rep.vertices.size(); ++i) {
			float* const of = attributes.data() + i * attributeCount;
			std::memcpy(of, &rep.vertices[i].normal, sizeof(XMFLOAT3));
			for (uint32_t pose = 0; attributeCount > 3u && pose < kPoses; ++pose) {
				const XMFLOAT3 moved = skeleton->PosedDisplacement(pose, rep.vertices[i].position, rep.influences[i]);
				std::memcpy(of + 3u + 3u * pose, &moved, sizeof(moved));
			}
		}
		std::array<float, 3u + 3u * kPoses> weights;
		weights.fill(1.0f / (std::max)(meshopt_simplifyScale(&rep.vertices[0].position.x, rep.vertices.size(), sizeof(Vertex)), 1e-12f));
		weights[0] = weights[1] = weights[2] = 0.5f;
		const size_t targetIndices = static_cast<size_t>(triangleBudget) * 3u;
		std::vector<uint32_t> simplified(rep.indices.size());
		std::vector<uint32_t> attemptIndices(rep.indices.size());
		float resultError = 0.0f;
		float error = targetError;
		size_t count = 0u;
		const auto simplify = [&](float allowed, unsigned options, float& achieved) {
			return meshopt_simplifyWithAttributes(
				attemptIndices.data(), rep.indices.data(), rep.indices.size(),
				&rep.vertices[0].position.x, rep.vertices.size(), sizeof(Vertex),
				attributes.data(), attributeStride, weights.data(), attributeCount, vertexLock,
				targetIndices, allowed, meshopt_SimplifyErrorAbsolute | options, &achieved);
		};
		// Error-driven, up to the budget: each pass allows twice the error, pruning components below it. A pass that
		// prunes everything retries without pruning; one that still leaves nothing keeps the last non-empty result.
		for (uint32_t attempt = 0; attempt < 12u; ++attempt) {
			float achieved = 0.0f;
			size_t attemptCount = simplify(error, meshopt_SimplifyPrune, achieved);
			if (attemptCount == 0u) attemptCount = simplify(error, 0u, achieved);
			if (attemptCount == 0u) break;
			std::copy(attemptIndices.begin(), attemptIndices.begin() + attemptCount, simplified.begin());
			count = attemptCount;
			resultError = achieved;
			if (count <= targetIndices) break;
			error *= 2.0f;
		}
		if (count == 0u) {
			// Nothing survives even the level's own error: keep the union.
			std::copy(rep.indices.begin(), rep.indices.end(), simplified.begin());
			count = rep.indices.size();
			resultError = 0.0f;
		}
		if (count > targetIndices * 2u) {
			// Disjoint pieces that cannot collapse further: drop below the budget regardless of seams.
			float sloppyError = 0.0f;
			const size_t sloppyCount = meshopt_simplifySloppy(
				attemptIndices.data(), rep.indices.data(), rep.indices.size(),
				&rep.vertices[0].position.x, rep.vertices.size(), sizeof(Vertex), vertexLock,
				targetIndices, (std::numeric_limits<float>::max)(), &sloppyError);
			// A sloppy pass that collapses everything keeps the over-budget result instead.
			if (sloppyCount > 0u) {
				usedSloppy = true;
				std::copy(attemptIndices.begin(), attemptIndices.begin() + sloppyCount, simplified.begin());
				count = sloppyCount;
				resultError = (std::max)(resultError, sloppyError);
			}
		}
		if (std::isfinite(maxError) && (std::max)(floorError, resultError) > maxError && floorError <= maxError) {
			// The budget would take the node over the cap, where it could not stand for its children at all. Spend
			// triangles instead: the fewest within the cap, and at worst the union, which is what the children draw when
			// open at that cut anyway; but no more than capBudgetFactor budgets, past which the node saves instances
			// and nothing else, so it is rejected and its children stay as they are.
			float achieved = 0.0f;
			const float allowed = (std::max)(maxError * 0.999f - 1e-7f, floorError);
			size_t capped = meshopt_simplifyWithAttributes(
				attemptIndices.data(), rep.indices.data(), rep.indices.size(),
				&rep.vertices[0].position.x, rep.vertices.size(), sizeof(Vertex),
				attributes.data(), attributeStride, weights.data(), attributeCount, vertexLock,
				0u, allowed, meshopt_SimplifyErrorAbsolute | meshopt_SimplifyPrune, &achieved);
			if (capped == 0u || (std::max)(floorError, achieved) > maxError) {
				std::copy(rep.indices.begin(), rep.indices.end(), attemptIndices.begin());
				capped = rep.indices.size();
				achieved = 0.0f;
			}
			if (capped <= static_cast<size_t>(triangleBudget) * 3u * (std::max)(settings.capBudgetFactor, 1u)) {
				std::copy(attemptIndices.begin(), attemptIndices.begin() + capped, simplified.begin());
				count = capped;
				resultError = achieved;
				usedSloppy = false;
			}
		}
		simplified.resize(count);

		// Compact the vertices the result uses.
		Representation out;
		out.sphere = rep.sphere;
		// Exact children simplified without loss (the budget pass removed nothing) are still exact: the node folds.
		out.error = childError <= 0.0f && resultError <= 0.0f && count == rep.indices.size() ? 0.0f : (std::max)(floorError, resultError);
		std::vector<uint32_t> remap(rep.vertices.size(), UINT32_MAX);
		out.indices.reserve(simplified.size());
		for (size_t t = 0; t + 2u < simplified.size(); t += 3u) {
			// A triangle the sloppy fallback made across materials or members takes its first corner's.
			const uint32_t slot = rep.vertices[simplified[t]].slot, item = rep.vertices[simplified[t]].item;
			for (uint32_t k = 0; k < 3u; ++k) {
				const uint32_t source = simplified[t + k];
				uint32_t& mapped = remap[source];
				if (mapped == UINT32_MAX || out.vertices[mapped].slot != slot || out.vertices[mapped].item != item) {
					Vertex v = rep.vertices[source];
					v.slot = slot;
					v.item = item;
					mapped = static_cast<uint32_t>(out.vertices.size());
					out.vertices.push_back(v);
					if (!rep.influences.empty()) out.influences.push_back(rep.influences[source]);
					out.moreUvs.insert(out.moreUvs.end(), rep.moreUvs.begin() + source * moreUvSets, rep.moreUvs.begin() + (source + 1u) * moreUvSets);
				}
				out.indices.push_back(mapped);
			}
		}
		return out;
	}

	// setOfItem: the member set of each leaf entity below the node; one set when empty.
	std::vector<NodeCluster> BuildNodeClusters(const Representation& rep, const std::unordered_map<uint32_t, uint32_t>& setOfItem)
	{
		// Partition triangles by member set and slot (each vertex has one of each), then cut each part into meshlets.
		std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> bySetAndSlot;
		for (size_t t = 0; t + 2u < rep.indices.size(); t += 3u) {
			const Vertex& v = rep.vertices[rep.indices[t]];
			auto& list = bySetAndSlot[{ setOfItem.empty() ? 0u : setOfItem.at(v.item), v.slot }];
			list.insert(list.end(), { rep.indices[t], rep.indices[t + 1u], rep.indices[t + 2u] });
		}
		std::vector<NodeCluster> clusters;
		for (const auto& [key, indices] : bySetAndSlot) {
			const size_t maxMeshlets = meshopt_buildMeshletsBound(indices.size(), MS_MESHLET_SIZE, MS_MESHLET_SIZE);
			std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
			std::vector<uint32_t> meshletVertices(maxMeshlets * MS_MESHLET_SIZE);
			std::vector<unsigned char> meshletTriangles(maxMeshlets * MS_MESHLET_SIZE * 3u);
			const size_t meshletCount = meshopt_buildMeshlets(meshlets.data(), meshletVertices.data(), meshletTriangles.data(),
				indices.data(), indices.size(), &rep.vertices[0].position.x, rep.vertices.size(), sizeof(Vertex),
				MS_MESHLET_SIZE, MS_MESHLET_SIZE, 0.0f);
			for (size_t m = 0; m < meshletCount; ++m) {
				const meshopt_Meshlet& meshlet = meshlets[m];
				const meshopt_Bounds bounds = meshopt_computeMeshletBounds(&meshletVertices[meshlet.vertex_offset],
					&meshletTriangles[meshlet.triangle_offset], meshlet.triangle_count, &rep.vertices[0].position.x,
					rep.vertices.size(), sizeof(Vertex));
				NodeCluster cluster;
				cluster.sphere = XMFLOAT4(bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius);
				cluster.vertexCount = meshlet.vertex_count;
				cluster.set = key.first;
				cluster.slot = key.second;
				cluster.indices.reserve(meshlet.triangle_count * 3u);
				for (uint32_t t = 0; t < meshlet.triangle_count * 3u; ++t) {
					cluster.indices.push_back(meshletVertices[meshlet.vertex_offset + meshletTriangles[meshlet.triangle_offset + t]]);
				}
				clusters.push_back(std::move(cluster));
			}
		}
		return clusters;
	}

	constexpr uint32_t kVertexStride = org::clod::VertexLayout::VertexSize(kVertexFlags);

	// Adds the vertices as the builder reads them (kVertexFlags), each with its uvSets values of moreUvs behind it.
	void AppendVertexBytes(std::vector<std::byte>& bytes, const std::vector<Vertex>& vertices, std::span<const XMFLOAT2> moreUvs = {}, uint32_t uvSets = 0)
	{
		const size_t first = bytes.size();
		const size_t stride = kVertexStride + uvSets * sizeof(XMFLOAT2);
		bytes.resize(first + vertices.size() * stride);
		for (size_t i = 0; i < vertices.size(); ++i) {
			std::byte* dst = bytes.data() + first + i * stride;
			const Vertex& v = vertices[i];
			std::memcpy(dst + org::clod::VertexLayout::PositionOffset, &v.position, sizeof(XMFLOAT3));
			std::memcpy(dst + org::clod::VertexLayout::NormalOffset, &v.normal, sizeof(XMFLOAT3));
			std::memcpy(dst + org::clod::VertexLayout::TexcoordOffset(kVertexFlags), &v.uv, sizeof(XMFLOAT2));
			const XMFLOAT4 color(v.color.x, v.color.y, v.color.z, 1.0f);
			std::memcpy(dst + org::clod::VertexLayout::ColorOffset(kVertexFlags), &color, sizeof(color));
			if (uvSets != 0u) std::memcpy(dst + kVertexStride, moreUvs.data() + i * uvSets, uvSets * sizeof(XMFLOAT2));
		}
	}

	// Adds the bones of vertices (MergeSkinVertex) after the first `base`. Vertices without bones have none before them, or no weights.
	void AppendSkinBytes(std::vector<std::byte>& bytes, const Representation& rep, uint32_t skinBase, size_t base)
	{
		if (rep.influences.empty()) return;
		bytes.resize((base + rep.vertices.size()) * sizeof(clod_detail::MergeSkinVertex));
		for (size_t i = 0; i < rep.vertices.size(); ++i) {
			clod_detail::MergeSkinVertex v{ rep.vertices[i].position, rep.vertices[i].normal, rep.influences[i] };
			for (size_t k = 0; k < v.influences.joints.size(); ++k) {
				if (v.influences.weights[k] > 0.0f) v.influences.joints[k] = CLodPackJointName(v.influences.joints[k], skinBase);
			}
			std::memcpy(bytes.data() + (base + i) * sizeof(v), &v, sizeof(v));
		}
	}

	// What a node's voxels are made from.
	struct NodeVoxels
	{
		std::vector<uint32_t> items; // Entity::voxelItems, voxelVertices and voxelTriangles
		size_t sourceVertices = 0;
		size_t sourceTriangles = 0;
		uint32_t skinBase = 0; // of all the items
	};

	// What a node's voxels are made from: the source triangles of all its voxel items, or fewer that cover the same (Thinned).
	struct VoxelSource
	{
		size_t stride = kVertexStride;
		std::vector<std::byte> vertices; // kVertexFlags, then ItemGeometry::coverageUvSets UV sets
		std::vector<std::byte> skin;     // MergeSkinVertex by vertex, or empty
		std::map<uint32_t, std::vector<uint32_t>> indices; // by palette slot
		std::map<uint32_t, std::vector<uint32_t>> triangleItems; // by palette slot, then triangle

		// width: of the voxels, or less
		VoxelSource(const NodeVoxels& node, const ItemGeometry& items, float width)
		{
			const bool thin = node.sourceTriangles > items.settings.nodeVoxelSourceTriangles;
			float share = 1.0f; // of the loose triangles
			bool surfaces = true;
			if (thin) {
				const size_t most = items.settings.nodeVoxelSourceTriangles;
				size_t surface = 0, loose = 0;
				const auto count = [&] {
					std::vector<std::pair<size_t, size_t>> counts(node.items.size());
					org::clod::ParallelFor("ClusterLODMergeHierarchy::SimplerSource", counts.size(), [&](size_t i) {
						if (const SimplerSource* const source = items.Simpler(node.items[i], width, surfaces)) counts[i] = { source->surfaceSlots.size(), source->loose.size() };
					});
					surface = loose = 0;
					for (const auto& [of, others] : counts) {
						surface += of;
						loose += others;
					}
				};
				count();
				if (surface > most / 4u * 3u) { // no room for the rest
					surfaces = false;
					count();
				}
				share = static_cast<float>((std::min)(1.0, static_cast<double>(most - surface) / static_cast<double>((std::max)(loose, size_t{ 1 }))));
			}
			stride += items.coverageUvSets * sizeof(XMFLOAT2);
			if (!thin) vertices.reserve(node.sourceVertices * stride);
			// A few items at a time: all of them together are what does not fit.
			constexpr size_t kItemsAtOnce = 32;
			for (size_t first = 0; first < node.items.size(); first += kItemsAtOnce) {
				std::vector<Representation> reps((std::min)(kItemsAtOnce, node.items.size() - first));
				org::clod::ParallelFor("ClusterLODMergeHierarchy::VoxelSource", reps.size(), [&](size_t i) {
					const uint32_t item = node.items[first + i];
					reps[i] = thin ? items.ThinnedVoxelSource(item, width, share, surfaces) : items.VoxelSource(item);
				});
				for (size_t i = 0; i < reps.size(); ++i) {
					const Representation& rep = reps[i];
					const auto base = static_cast<uint32_t>(vertices.size() / stride);
					AppendVertexBytes(vertices, rep.vertices, rep.moreUvs, items.coverageUvSets);
					if (!thin && skin.empty() && !rep.influences.empty()) skin.reserve(node.sourceVertices * sizeof(clod_detail::MergeSkinVertex));
					AppendSkinBytes(skin, rep, node.skinBase, base);
					for (size_t t = 0; t + 2u < rep.indices.size(); t += 3u) {
						auto& list = indices[rep.vertices[rep.indices[t]].slot];
						list.insert(list.end(), { base + rep.indices[t], base + rep.indices[t + 1u], base + rep.indices[t + 2u] });
						triangleItems[rep.vertices[rep.indices[t]].slot].push_back(node.items[first + i]);
					}
				}
			}
			if (!skin.empty()) skin.resize(vertices.size() / stride * sizeof(clod_detail::MergeSkinVertex));
		}
		XMFLOAT3 Position(size_t vertex) const
		{
			XMFLOAT3 p;
			std::memcpy(&p, vertices.data() + vertex * stride + org::clod::VertexLayout::PositionOffset, sizeof(p));
			return p;
		}
		auto Positions() const
		{
			return std::views::iota(size_t{ 0 }, vertices.size() / stride) | std::views::transform([this](size_t v) { return Position(v); });
		}
	};

	// At most how many pages the clusters that refine into a member set wait for: those the items' portals enter, one of the nodes'
	// triangles, and the first of each run of voxel groups that share pages (PlanPages).
	size_t PagesOfSet(const std::vector<Entity>& entities, std::span<const uint32_t> members)
	{
		std::set<std::pair<uint32_t, uint32_t>> entered;
		std::vector<uint64_t> voxelBytes;
		size_t unknown = 0; // items that do not say: one each
		bool triangles = false;
		for (const uint32_t member : members) {
			const Entity& e = entities[member];
			for (const uint32_t page : e.entryPages) entered.emplace(e.part, page);
			unknown += e.leaf && e.entryPages.empty() ? 1u : 0u;
			triangles |= !e.clusters.empty();
			voxelBytes.insert(voxelBytes.end(), e.voxelBytes.begin(), e.voxelBytes.end());
		}
		size_t pages = entered.size() + unknown + (triangles ? 1u : 0u);
		for (size_t first = 0; first < voxelBytes.size(); ++pages) {
			first += clod_detail::GroupsInOnePage(first, voxelBytes.size(), [&](size_t begin, size_t end) {
				return std::accumulate(voxelBytes.begin() + begin, voxelBytes.begin() + end, uint64_t{ 0 }) <= CLOD_PAGE_SIZE;
			});
		}
		return pages;
	}

	XMFLOAT4 SphereAround(const std::vector<Entity>& entities, std::span<const uint32_t> members)
	{
		std::vector<XMFLOAT4> spheres;
		for (const uint32_t member : members) spheres.push_back(entities[member].rep.sphere);
		if (spheres.size() == 1u) return spheres.front(); // the same sphere, not a slightly larger one a level
		const meshopt_Bounds bounds = meshopt_computeSphereBounds(&spheres.front().x, spheres.size(), sizeof(XMFLOAT4), &spheres.front().w, sizeof(XMFLOAT4));
		XMFLOAT4 around(bounds.center[0], bounds.center[1], bounds.center[2], 0.0f);
		for (const XMFLOAT4& s : spheres) {
			const float dx = s.x - around.x, dy = s.y - around.y, dz = s.z - around.z;
			around.w = (std::max)(around.w, std::sqrt(dx * dx + dy * dy + dz * dz) + s.w);
		}
		around.w *= 1.0f + 1e-5f;
		return around;
	}

	// The members, divided in space until a sphere of the radius holds each region, and it has no more than so many triangles or one member. What is
	// larger alone is in none.
	void DivideIntoRegions(const std::vector<Entity>& entities, std::vector<uint32_t> members, float maxRadius, const std::vector<double>& triangles, double maxTriangles,
		std::vector<std::vector<uint32_t>>& regions)
	{
		if (members.empty()) return;
		double all = 0.0;
		for (const uint32_t e : members) all += triangles[e];
		if (SphereAround(entities, members).w <= maxRadius && (all <= maxTriangles || members.size() == 1u)) {
			regions.push_back(std::move(members));
			return;
		}
		if (members.size() == 1u) return;
		const auto center = [&](uint32_t e, int axis) { return (&entities[e].rep.sphere.x)[axis]; };
		int longest = 0;
		float low = 0.0f, high = 0.0f;
		for (int axis = 0; axis < 3; ++axis) {
			const auto [least, most] = std::ranges::minmax(members | std::views::transform([&](uint32_t e) { return center(e, axis); }));
			if (axis != 0 && most - least <= high - low) continue;
			longest = axis;
			low = least;
			high = most;
		}
		const float middle = 0.5f * (low + high);
		auto second = std::stable_partition(members.begin(), members.end(), [&](uint32_t e) { return center(e, longest) <= middle; });
		if (second == members.end()) second = members.begin() + static_cast<std::ptrdiff_t>(members.size() / 2u); // all in one place
		std::vector<uint32_t> rest(second, members.end());
		members.erase(second, members.end());
		DivideIntoRegions(entities, std::move(members), maxRadius, triangles, maxTriangles, regions);
		DivideIntoRegions(entities, std::move(rest), maxRadius, triangles, maxTriangles, regions);
	}

	// Points on the triangles, spread evenly over their area.
	struct GeometrySample
	{
		std::vector<XMFLOAT3> positions;
		std::vector<uint16_t> slots; // part-local, by point
		double area = 0.0;
		std::array<std::pair<double, double>, 64> lengths{}; // triangles by their longest side's power of two: how many, and the sum of its squares

		// How many are left of them at least when thinned for voxels of a width (Thinned).
		double Triangles(float width) const
		{
			double all = 0.0;
			for (const auto& [count, squares] : lengths) all += (std::min)(count, squares / (0.25 * width * width));
			return all;
		}
	};

	GeometrySample SampleGeometry(const ClusterLODMergeGeometry& g)
	{
		constexpr size_t kPoints = 4096;
		const size_t triangles = g.indices.size() / 3u;
		const auto corner = [&](size_t t, size_t c) { return XMLoadFloat3(&g.positions[g.indices[t * 3u + c]]); };
		const auto area = [&](size_t t) {
			return 0.5 * static_cast<double>(XMVectorGetX(XMVector3Length(XMVector3Cross(corner(t, 1) - corner(t, 0), corner(t, 2) - corner(t, 0)))));
		};
		double total = 0.0;
		GeometrySample sample;
		for (size_t t = 0; t < triangles; ++t) {
			total += area(t);
			const float square = (std::max)({ XMVectorGetX(XMVector3LengthSq(corner(t, 1) - corner(t, 0))), XMVectorGetX(XMVector3LengthSq(corner(t, 2) - corner(t, 1))),
				XMVectorGetX(XMVector3LengthSq(corner(t, 0) - corner(t, 2))) });
			int exponent = 0;
			(void)std::frexp(square, &exponent);
			auto& [count, squares] = sample.lengths[static_cast<size_t>(std::clamp(exponent / 2 + 32, 0, 63))];
			count += 1.0;
			squares += square;
		}
		if (!(total > 0.0) || !std::isfinite(total)) return sample;
		sample.area = total;
		sample.positions.reserve(kPoints);
		// The golden ratio's powers place the points in the triangles without a pattern.
		double passed = 0.0;
		for (size_t t = 0; t < triangles; ++t) {
			passed += area(t);
			while (sample.positions.size() < kPoints && (static_cast<double>(sample.positions.size()) + 0.5) * total <= passed * static_cast<double>(kPoints)) {
				const double i = static_cast<double>(sample.positions.size()) + 0.5;
				auto u = static_cast<float>(i * 0.7548776662 - std::floor(i * 0.7548776662)), v = static_cast<float>(i * 0.5698402910 - std::floor(i * 0.5698402910));
				if (u + v > 1.0f) u = 1.0f - u, v = 1.0f - v;
				sample.slots.push_back(t < g.triangleSlots.size() ? g.triangleSlots[t] : uint16_t{ 0 });
				XMStoreFloat3(&sample.positions.emplace_back(), corner(t, 0) + (corner(t, 1) - corner(t, 0)) * u + (corner(t, 2) - corner(t, 0)) * v);
			}
		}
		return sample;
	}

	// The one place that decides whether voxels merge, for every mesh. What node and children both have to draw in clusters and leaves is left out: no
	// node goes below a cluster for each material, and next to those the coarsest levels would never pay, however few cubes they have. A level
	// that saves less than the gain on one cluster is not worth its visit, so a few last cubes do not become a chain of levels.
	bool VoxelMergePays(const VoxelDrawing& children, double childrenBytes, const VoxelDrawing& node, double nodeBytes, const ClusterLODMergeSettings& settings)
	{
		const double shared = VoxelDrawing{ 0.0, (std::min)(children.clusters, node.clusters), (std::min)(children.leaves, node.leaves) }.Cost(settings);
		const double childrenCost = children.Cost(settings) - shared, nodeCost = node.Cost(settings) - shared, saved = childrenCost - nodeCost;
		return nodeCost * settings.voxelMergeGain <= childrenCost && saved >= (settings.voxelMergeGain - 1.0) * settings.voxelClusterCost &&
			nodeBytes <= saved * settings.voxelMergeBytes + 0.5 * childrenBytes;
	}

	// Whether it could pay, before anything is traced: from the cubes that points on the triangles are in, a material's apart. Thinning keeps about
	// as many voxels of a cube as triangles of its area cover, a third of a voxel for each square of its width: a triangle shows half of its area
	// on average, and a voxel one and a half squares. A cube due fewer than voxelCellsPerCube is drawn as often as its share. How many cubes
	// the points miss follows from how many they hit once and twice (Chao 1984), never too many, however uneven the cubes are.
	bool VoxelMergeCouldPay(const std::vector<Entity>& entities, std::span<const uint32_t> children, const VoxelDrawing& childrenDrawing, double childrenBytes, float width, const ItemGeometry& items,
		std::span<const GeometrySample> samples)
	{
		const ClusterLODMergeSettings& settings = items.settings;
		struct Hits
		{
			std::unordered_map<uint64_t, std::pair<uint32_t, float>> cubes; // points, and the voxels that their area covers
			double once = 0.0, twice = 0.0, kept = 0.0;
		};
		std::map<uint32_t, Hits> slots; // by palette slot
		double points = 0.0, covered = 0.0;
		const auto keeps = [&](double voxels) { return (std::min)(-std::expm1(-voxels), voxels / (std::max)(settings.voxelCellsPerCube, 1u)); }; // the chance that a cube is drawn
		const auto pays = [&]() {
			double cubes = 0.0;
			for (const auto& [slot, of] : slots) cubes += of.kept + of.once * (std::max)(of.once - 1.0, 0.0) / (2.0 * (of.twice + 1.0)) * keeps(covered / (std::max)(points, 1.0));
			constexpr double kSure = 0.9; // it is an estimate, off by a twentieth or so for cubes
			const double bytes = cubes * sizeof(CLodVoxelCubeRecord) + (std::max)(covered, cubes) * sizeof(CLodVoxelAttributeSample);
			return VoxelMergePays(childrenDrawing, childrenBytes, VoxelDrawing{ cubes, std::ceil(cubes / CLOD_VOXEL_MAX_CUBES_PER_CLUSTER), 1.0 }.Times(kSure), kSure * bytes, settings);
		};
		if (!pays()) return false;
		const float perCube = 1.0f / (4.0f * width);
		for (const uint32_t child : children) {
			for (const uint32_t item : entities[child].voxelItems) {
				const GeometrySample& sample = samples[items.items[item].voxelGeometry];
				if (sample.positions.empty()) continue;
				const XMMATRIX m = XMLoadFloat4x4(&items.items[item].partToHierarchy);
				const float scale = MaxScale(items.items[item].partToHierarchy) / width;
				const auto voxels = static_cast<float>(sample.area * scale * scale / (3.0 * static_cast<double>(sample.positions.size()))); // a point's
				Hits* hits = nullptr;
				uint32_t last = 0;
				for (size_t p = 0; p < sample.positions.size(); ++p) {
					if (hits == nullptr || sample.slots[p] != last) {
						last = sample.slots[p];
						const uint32_t slot = items.items[item].materialBase + last;
						hits = &slots[slot < items.slotOf.size() ? items.slotOf[slot] : slot];
					}
					XMFLOAT3 at;
					XMStoreFloat3(&at, XMVectorFloor(XMVectorScale(XMVector3TransformCoord(XMLoadFloat3(&sample.positions[p]), m), perCube)));
					const auto part = [](float v) { return static_cast<uint64_t>(static_cast<int64_t>(v)) & 0x1FFFFFu; };
					auto& [count, of] = hits->cubes[part(at.x) | part(at.y) << 21u | part(at.z) << 42u];
					hits->once += count == 0u ? 1.0 : count == 1u ? -1.0 : 0.0;
					hits->twice += count == 1u ? 1.0 : count == 2u ? -1.0 : 0.0;
					hits->kept += keeps(of + voxels) - keeps(of);
					++count;
					of += voxels;
				}
				points += static_cast<double>(sample.positions.size());
				covered += static_cast<double>(voxels) * static_cast<double>(sample.positions.size());
				if (!pays()) return false;
			}
		}
		return true;
	}

	// The children in sets near each other, each with no more to wait for than a link can name. Items and nodes apart: a set that a portal is in
	// would wait for the items' parts and the nodes' voxels alike. Empty when one alone has too much.
	std::vector<std::vector<uint32_t>> SetsOfVoxels(const std::vector<Entity>& entities, std::span<const uint32_t> children)
	{
		std::vector<float> centers;
		for (const uint32_t child : children) centers.insert(centers.end(), { entities[child].rep.sphere.x, entities[child].rep.sphere.y, entities[child].rep.sphere.z });
		std::vector<uint32_t> place(children.size()), order(children.size());
		meshopt_spatialSortRemap(place.data(), centers.data(), children.size(), sizeof(float) * 3u);
		for (uint32_t i = 0; i < place.size(); ++i) order[place[i]] = children[i];
		std::vector<std::vector<uint32_t>> sets;
		for (const bool leaves : { false, true }) {
			bool open = false;
			for (const uint32_t child : order) {
				if (entities[child].leaf != leaves) continue;
				if (open) {
					sets.back().push_back(child);
					if (PagesOfSet(entities, sets.back()) <= CLOD_LINK_MAX_TARGETS) continue;
					sets.back().pop_back();
				}
				sets.push_back({ child });
				open = true;
				if (PagesOfSet(entities, sets.back()) > CLOD_LINK_MAX_TARGETS) return {};
			}
		}
		return sets;
	}

	// The triangles of a region, ready to be traced at one width after another.
	struct RegionSource
	{
		std::vector<uint32_t> items; // ascending
		size_t triangles = 0;
		VoxelSource source;
		std::map<uint32_t, VoxelCoverageMaterialSampler> samplers; // by palette slot, of those that let something through
		std::vector<uint32_t> setOfItem; // by place in items: what `sets` was made for
		std::map<uint32_t, std::vector<int32_t>> sets; // by palette slot, then triangle
		std::map<uint32_t, clod_detail::MergeVoxelCoverage> coverage; // by palette slot

		RegionSource(const NodeVoxels& node, const ItemGeometry& geometry, float width) : items(node.items), source(node, geometry, width)
		{
			for (const auto& [slot, indices] : source.indices) {
				triangles += indices.size() / 3u;
				const std::span<const VoxelCoverageMaterial> materials = geometry.settings.slotCoverage;
				if (slot >= materials.size() || !materials[slot].sampler) continue;
				samplers.emplace(slot, materials[slot].uvSet == 0u ? materials[slot].sampler
					: clod_detail::VoxelCoverageSamplerAt(materials[slot], kVertexStride + (materials[slot].uvSet - 1u) * sizeof(XMFLOAT2)));
			}
		}
		void TakeSets(std::vector<uint32_t> bySortedItem)
		{
			if (!sets.empty() && bySortedItem == setOfItem) return;
			setOfItem = std::move(bySortedItem);
			sets.clear();
			coverage.clear();
			for (const auto& [slot, named] : source.triangleItems) {
				std::vector<int32_t>& of = sets[slot];
				of.reserve(named.size());
				std::vector<uint32_t>& first = coverage[slot].firstTriangles;
				for (uint32_t t = 0; t < named.size(); ++t) if (t == 0u || named[t] != named[t - 1u]) first.push_back(t);
				for (const uint32_t item : named) of.push_back(static_cast<int32_t>(setOfItem[static_cast<size_t>(std::ranges::lower_bound(items, item) - items.begin())]));
			}
		}
	};

	// A region of children that could merge at a width, and the node they make if it pays.
	struct VoxelRegion
	{
		std::vector<uint32_t> children;
		VoxelDrawing childrenDrawing;
		double childrenBytes = 0.0;
		bool traced = false;
		bool pays = false;
		uint32_t clusters = 0, clustersAtBoneLimit = 0;
		uint64_t cubes = 0, bytes = 0;
		Entity node;
		std::vector<uint32_t> items; // under the children, ascending
		std::unique_ptr<RegionSource> source;
	};

	void TraceRegion(const std::vector<Entity>& entities, VoxelRegion& region, float width, uint32_t skinBase, const clod_detail::MergeSkeleton* skeleton, const ItemGeometry& items)
	{
		const ClusterLODMergeSettings& settings = items.settings;
		Entity& node = region.node;
		node.memberSets = SetsOfVoxels(entities, region.children);
		if (node.memberSets.empty()) return;
		region.traced = true;
		std::vector<std::pair<uint32_t, uint32_t>> setOfItem;
		for (uint32_t s = 0; s < node.memberSets.size(); ++s) {
			for (const uint32_t child : node.memberSets[s]) {
				node.voxelVertices += entities[child].voxelVertices;
				node.voxelTriangles += entities[child].voxelTriangles;
				for (const uint32_t item : entities[child].voxelItems) setOfItem.emplace_back(item, s);
			}
		}
		std::ranges::sort(setOfItem);
		std::vector<uint32_t> sets;
		for (const auto& [item, set] : setOfItem) {
			node.voxelItems.push_back(item);
			sets.push_back(set);
		}
		if (!region.source) region.source = std::make_unique<RegionSource>(NodeVoxels{ node.voxelItems, node.voxelVertices, node.voxelTriangles, skinBase }, items, width);
		RegionSource& from = *region.source;
		from.TakeSets(std::move(sets));

		const auto trace = [&](uint32_t rays, double allowance) {
			node.voxels.clear();
			node.voxelBytes.clear();
			region.cubes = region.bytes = 0u;
			region.clusters = region.clustersAtBoneLimit = 0u;
			double leaves = 0.0;
			std::vector<std::pair<uint32_t, clod_detail::MergeVoxelization>> materials;
			for (const auto& [slot, indices] : from.source.indices) {
				clod_detail::MergeVoxelization voxels;
				const auto sampler = from.samplers.find(slot);
				// A slot of which nothing is covered at this width is fine. No grid is too large: a region is a few hundred voxels.
				if (!clod_detail::VoxelizeMergeTriangles(from.source.vertices, from.source.stride, indices, width, rays,
						from.source.skin.empty() ? nullptr : &from.source.skin, sampler != from.samplers.end() ? &sampler->second : nullptr, from.coverage[slot], voxels, from.sets.at(slot), skeleton, settings.voxelBoneStray, settings.voxelCellsPerCube)) continue;
				materials.emplace_back(slot, std::move(voxels));
			}
			std::vector<clod_detail::MergeVoxelization*> together;
			for (auto& [slot, voxels] : materials) together.push_back(&voxels);
			clod_detail::DrawPlacesOnce(together);
			for (auto& [slot, voxels] : materials) {
				if (voxels.cubes == 0u) continue;
				for (clod_detail::MergeVoxelization& piece : clod_detail::SplitMergeVoxels(std::move(voxels), kMergeGroupMaxClusters, settings.nodeBoneLimit)) {
					const clod_detail::MergeVoxelCost cost = clod_detail::MeasureMergeVoxels(piece, settings.nodeBoneLimit);
					region.cubes += piece.cubes;
					region.clusters += cost.clusters;
					region.clustersAtBoneLimit += cost.clustersAtBoneLimit;
					region.bytes += cost.bytes;
					leaves += cost.leaves;
					node.voxelBytes.push_back(clod_detail::MergeVoxelGroupBytes(piece, settings.nodeBoneLimit));
					node.voxels.emplace_back(slot, std::move(piece));
				}
			}
			node.drawing = { static_cast<double>(region.cubes), static_cast<double>(region.clusters), leaves };
			return !node.voxels.empty() && VoxelMergePays(region.childrenDrawing, region.childrenBytes, node.drawing.Times(allowance), static_cast<double>(region.bytes) * allowance, settings);
		};
		// A few rays tell how many cubes there will be, all but a fifth or so. Most of the time goes into the rest, so only what can pay gets them.
		constexpr uint32_t kFewRays = 8;
		uint32_t rays = settings.voxelRaysPerCell;
		if (rays > kFewRays * 2u) {
			if (!trace(kFewRays, 0.8)) return;
			// A coarse node has few voxels, each of them a large piece of what is seen from afar: their rays cost little.
			constexpr size_t kCheapRays = size_t{ 1 } << 21u;
			size_t cells = 0;
			for (const auto& [slot, voxels] : node.voxels) cells += voxels.payload.activeCells.size();
			rays = static_cast<uint32_t>(std::clamp<size_t>(kCheapRays / (std::max)(cells, size_t{ 1 }), rays, rays * size_t{ 8 }));
		}
		region.pays = trace(rays, 1.0);
		if (!region.pays) return;
		node.leaf = false;
		node.skinBase = skinBase;
		node.skinned = !from.source.skin.empty();
		node.rep.error = width;
		node.rep.sphere = SphereAround(entities, region.children);
	}

	// The voxel branch's levels, over items and nodes drawn as voxels: at each width, a step of 1.41 after another, what is near each other becomes
	// one node where that is cheaper to draw. How many children a node has follows from their size and the width. What never pays stays as it
	// is, in `active` with the coarsest nodes. All of `active` follows one skeleton, or none.
	// A node's sphere holds its children's and its error is over theirs, so it is drawn exactly where they are not, from any camera.
	void BuildVoxelLevels(std::vector<Entity>& entities, std::vector<uint32_t>& active, const ItemGeometry& items, uint32_t skinBase, const clod_detail::MergeSkeleton* skeleton, uint32_t& level,
		std::vector<ClusterLODMergeVoxelLevel>& levels)
	{
		constexpr float kStep = 1.41421356f;
		const ClusterLODMergeSettings& settings = items.settings;
		if (active.empty() || !settings.voxelNodes) return;
		const float window = (std::max)(settings.minNodeDrawWindow, 1.01f);
		std::vector<GeometrySample> samples(items.geometries.size());
		{
			std::set<uint32_t> used;
			for (const uint32_t e : active) for (const uint32_t item : entities[e].voxelItems) used.insert(items.items[item].voxelGeometry);
			const std::vector<uint32_t> list(used.begin(), used.end());
			org::clod::ParallelFor("ClusterLODMergeHierarchy::SampleGeometry", list.size(), [&](size_t i) { samples[list[i]] = SampleGeometry(items.geometries[list[i]]); });
		}
		float width = (std::numeric_limits<float>::max)();
		for (const uint32_t e : active) width = (std::min)(width, window * (std::max)(entities[e].rep.error, entities[e].rep.sphere.w * 1e-4f));
		const float widest = (std::min)(settings.maxNodeError, SphereAround(entities, active).w);

		// What a portal enters and draws where a node of this width would take over from it: its part's coarsest cut under that.
		const auto enterAt = [&](Entity& e) -> VoxelDrawing {
			const ClusterLODMergeItem& item = items.items[e.item];
			const ClusterLODMergeGeometry& g = items.geometries[item.voxelGeometry];
			const float most = width / (MaxScale(item.partToHierarchy) * 1.0001f);
			const auto after = std::ranges::find_if(g.cuts, [&](const ClusterLODMergePartCut& cut) { return cut.error > most; });
			if (after == g.cuts.begin()) {
				e.entryPages = g.entryPages;
				e.entryError = g.error;
				const double triangles = static_cast<double>(g.indices.size() / 3u);
				return { triangles, std::ceil(triangles / 128.0), 1.0 };
			}
			const ClusterLODMergePartCut& cut = *(after - 1);
			e.entryPages = cut.entryPages;
			e.entryError = cut.error;
			return { static_cast<double>(cut.primitives), static_cast<double>(cut.clusters), 1.0 };
		};

		std::map<std::vector<uint32_t>, std::unique_ptr<RegionSource>> kept; // of the last width, by items
		// What a node over some items cost where it was last traced. The cubes of a surface halve from one width to the next, so a node that cost far
		// too much is not traced again right away.
		constexpr double kMostSavedAStep = 2.5;
		std::map<std::vector<uint32_t>, VoxelDrawing> costs;
		for (; width <= widest && !active.empty(); width *= kStep) {
			const auto start = std::chrono::steady_clock::now();
			ClusterLODMergeVoxelLevel& stats = [&]() -> ClusterLODMergeVoxelLevel& {
				for (ClusterLODMergeVoxelLevel& known : levels) if (std::abs(known.width - width) < 0.01f * width) return known;
				return levels.emplace_back(ClusterLODMergeVoxelLevel{ .width = width });
			}();
			std::vector<uint32_t> candidates;
			for (const uint32_t e : active) {
				if (entities[e].rep.error * window <= width * 1.0001f && entities[e].rep.sphere.w <= settings.voxelRegionRadius * width) candidates.push_back(e);
			}
			std::vector<VoxelRegion> regions;
			{
				std::vector<double> triangles(entities.size(), 0.0);
				for (const uint32_t e : candidates) for (const uint32_t item : entities[e].voxelItems) triangles[e] += samples[items.items[item].voxelGeometry].Triangles(width / MaxScale(items.items[item].partToHierarchy));
				std::vector<std::vector<uint32_t>> divided;
				DivideIntoRegions(entities, candidates, settings.voxelRegionRadius * width, triangles, settings.nodeVoxelSourceTriangles, divided);
				regions.resize(divided.size());
				for (size_t i = 0; i < divided.size(); ++i) regions[i].children = std::move(divided[i]);
			}
			stats.entities += static_cast<uint32_t>(candidates.size());
			stats.regions += static_cast<uint32_t>(regions.size());
			std::vector<uint8_t> could(regions.size(), 0u);
			org::clod::ParallelFor("ClusterLODMergeHierarchy::RegionCosts", regions.size(), [&](size_t i) {
				for (const uint32_t child : regions[i].children) {
					regions[i].childrenDrawing.Add(entities[child].leaf ? enterAt(entities[child]) : entities[child].drawing);
					regions[i].childrenBytes += static_cast<double>(entities[child].bytes);
				}
				// One placement has its part's own levels, which all placements share.
				if (regions[i].children.size() == 1u && entities[regions[i].children.front()].leaf) return;
				could[i] = VoxelMergeCouldPay(entities, regions[i].children, regions[i].childrenDrawing, regions[i].childrenBytes, width, items, samples) ? 1u : 0u;
			});
			for (size_t i = 0; i < regions.size(); ++i) {
				if (could[i] == 0u) continue;
				VoxelRegion& region = regions[i];
				for (const uint32_t child : region.children) region.items.insert(region.items.end(), entities[child].voxelItems.begin(), entities[child].voxelItems.end());
				std::ranges::sort(region.items);
				const auto known = costs.find(region.items);
				if (known == costs.end()) continue;
				known->second = known->second.Times(1.0 / kMostSavedAStep);
				if (!VoxelMergePays(region.childrenDrawing, region.childrenBytes, known->second, 0.0, settings)) could[i] = 0u;
			}
			// A few at a time, or one: a triangle takes about a kilobyte with what rays need of it, and so does a voxel of surface.
			const auto weigh = [&](const VoxelRegion& region) {
				size_t triangles = 0;
				double area = 0.0, longOnes = 0.0;
				for (const uint32_t child : region.children) triangles += entities[child].voxelTriangles;
				for (const uint32_t item : region.items) {
					const GeometrySample& sample = samples[items.items[item].voxelGeometry];
					const float scale = MaxScale(items.items[item].partToHierarchy);
					area += sample.area * scale * scale;
					longOnes += sample.Triangles(width / scale);
				}
				return (std::min)(static_cast<double>(triangles), (std::max)(longOnes, static_cast<double>(settings.nodeVoxelSourceTriangles))) + area / (static_cast<double>(width) * width);
			};
			const double most = 2.0 * settings.nodeVoxelSourceTriangles;
			constexpr size_t kMostAtOnce = 64;
			std::map<std::vector<uint32_t>, std::unique_ptr<RegionSource>> keep;
			size_t keptTriangles = 0;
			for (size_t first = 0; first < regions.size();) {
				std::vector<VoxelRegion*> together;
				for (double held = 0.0; first < regions.size() && together.size() < kMostAtOnce; ++first) {
					if (could[first] == 0u) continue;
					const double of = weigh(regions[first]);
					if (!together.empty() && held + of > most) break;
					held += of;
					if (auto known = kept.extract(regions[first].items); !known.empty()) regions[first].source = std::move(known.mapped());
					together.push_back(&regions[first]);
				}
				org::clod::ParallelFor("ClusterLODMergeHierarchy::TraceRegion", together.size(), [&](size_t i) { TraceRegion(entities, *together[i], width, skinBase, skeleton, items); });
				for (VoxelRegion* const region : together) {
					if (region->traced) costs[region->items] = region->node.drawing;
					if (!region->source || keptTriangles + region->source->triangles > settings.nodeVoxelSourceTriangles) {
						region->source.reset();
						continue;
					}
					keptTriangles += region->source->triangles;
					std::vector<uint32_t> named = region->source->items;
					keep.emplace(std::move(named), std::move(region->source));
				}
			}
			kept = std::move(keep);
			const bool any = std::ranges::any_of(regions, [](const VoxelRegion& region) { return region.pays; });
			if (any) ++level;
			std::vector<uint8_t> taken(entities.size(), 0u);
			std::vector<uint32_t> made;
			for (VoxelRegion& region : regions) {
				stats.traced += region.traced ? 1u : 0u;
				if (!region.pays) continue;
				const auto index = static_cast<uint32_t>(entities.size());
				for (const uint32_t child : region.children) {
					entities[child].parent = index;
					taken[child] = 1u;
				}
				stats.nodes += 1u;
				stats.sets += static_cast<uint32_t>(region.node.memberSets.size());
				stats.clusters += region.clusters;
				stats.clustersAtBoneLimit += region.clustersAtBoneLimit;
				stats.cubes += region.cubes;
				stats.bytes += region.bytes;
				region.node.level = level;
				region.node.bytes = region.bytes;
				region.node.children = std::move(region.children);
				entities.push_back(std::move(region.node));
				made.push_back(index);
			}
			std::erase_if(active, [&](uint32_t e) { return taken[e] != 0u; });
			active.insert(active.end(), made.begin(), made.end());
			stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		}
	}

	// Size-aware, spatial: each level merges the entities whose error is within errorGrowth of the smallest, in
	// spatial clusters of `fanout`. Large items wait until the level of their own error; single leftovers pass up.
	// Nothing merges over maxNodeError: what cannot merge under it is left at the top, as `active`.
	// All of `active` follows one skeleton, or none.
	void BuildLevels(std::vector<Entity>& entities, std::vector<uint32_t>& active, const ItemGeometry& items, const ClusterLODMergeSettings& settings,
		uint32_t skinBase, const clod_detail::MergeSkeleton* skeleton,
		uint32_t& levelsOut, uint32_t& sloppyNodes, uint32_t& rejectedNodes, uint32_t& linkSplitNodes, uint32_t& dissolvedNodes, uint32_t& passThroughNodes, uint64_t& keptVertices)
	{
		const SharedPositions shared = settings.sharedItemBorders ? FindSharedPositions(entities, items) : SharedPositions{};
		const float cap = settings.maxNodeError;
		const bool capped = std::isfinite(cap);
		const uint32_t fanout = (std::max)(settings.fanout, 2u);
		// Retried groupings change as levels widen, so an entity gets two chances before it is left at the top.
		constexpr uint32_t kMaxRejections = 2u;
		std::vector<uint32_t> top;
		uint32_t level = 0;
		const auto mergeable = [&](uint32_t e) {
			return entities[e].rejected < kMaxRejections && (!capped || entities[e].rep.error * 1.0001f + 1e-7f <= cap);
		};
		// The children that refine together because one surface crosses them; every other child is a set of its own.
		const bool together = settings.sharedItemBorders;
		const auto mixed = [&](const std::vector<uint32_t>& children) {
			return together && std::ranges::any_of(children, [&](uint32_t child) { return entities[child].leaf; }) &&
				std::ranges::any_of(children, [&](uint32_t child) { return !entities[child].leaf; });
		};
		std::vector<uint32_t> passThrough; // made for the node being built
		// A node over one item, that stands for what its portal enters. UINT32_MAX when it cannot be built.
		const auto makePassThroughNode = [&](uint32_t item, float maxError) -> uint32_t {
			Entity node;
			node.leaf = false;
			node.skinBase = skinBase;
			node.level = level;
			node.children = { item };
			node.memberSets = { node.children };
			node.rep = items.Triangles(item);
			node.rep.sphere = MergeSpheres(node.rep.sphere, entities[item].rep.sphere);
			node.rep.error = (std::max)(node.rep.error, entities[item].rep.error);
			if (PagesOfSet(entities, node.children) > CLOD_LINK_MAX_TARGETS) return UINT32_MAX;
			node.rep.error = (std::min)(node.rep.error * 1.0001f + 1e-7f, node.rep.error + (maxError - node.rep.error) * 0.5f); // below maxError
			node.skinned = !node.rep.influences.empty();
			node.clusters = BuildNodeClusters(node.rep, {});
			if (node.clusters.size() > kMergeGroupMaxClusters) return UINT32_MAX;
			passThrough.push_back(static_cast<uint32_t>(entities.size()));
			entities.push_back(std::move(node));
			return passThrough.back();
		};
		const auto wrapLeaves = [&](std::vector<uint32_t>& children, float maxError) {
			for (uint32_t& child : children) {
				if (!entities[child].leaf) continue;
				const uint32_t wrapped = makePassThroughNode(child, maxError);
				if (wrapped == UINT32_MAX) return false;
				child = wrapped;
			}
			return true;
		};
		const auto makeNode = [&](std::vector<uint32_t> children, uint32_t budget) -> uint32_t {
			passThrough.clear();
			const auto reject = [&]() {
				for (const uint32_t e : passThrough) entities[e].absorbed = true;
				++rejectedNodes;
				return UINT32_MAX;
			};
			float childError = 0.0f;
			for (const uint32_t child : children) childError = (std::max)(childError, entities[child].rep.error);
			if (capped && childError * 1.0001f + 1e-7f > cap) return reject();
			Entity node;
			node.leaf = false;
			node.skinBase = skinBase;
			node.level = level;
			node.children = std::move(children);
			bool sloppy = false;
			uint32_t kept = 0;
			node.rep = BuildNodeRepresentation(entities, node.children, items, budget, settings, shared, skeleton, sloppy, kept);
			node.skinned = !node.rep.influences.empty();
			if (capped && node.rep.error > cap) return reject();
			// Children that would draw over too narrow a range of cut dissolve into this node, recursively. Those of a set of nodes stay
			// when that would mix it with items or give it too many clusters.
			std::vector<uint32_t> dissolved;
			const auto dissolve = [&](bool sets) {
				std::vector<uint32_t> left, pending = node.children;
				dissolved.clear();
				while (!pending.empty()) {
					const uint32_t child = pending.back();
					pending.pop_back();
					const Entity& c = entities[child];
					if (!c.leaf && !c.folded && c.rep.error > 0.0f && node.rep.error < c.rep.error * settings.minNodeDrawWindow &&
						(sets || !together) && std::ranges::find(passThrough, child) == passThrough.end()) {
						dissolved.push_back(child);
						pending.insert(pending.end(), c.children.begin(), c.children.end());
						continue;
					}
					left.push_back(child);
				}
				return left;
			};
			std::vector<uint32_t> left = dissolve(true);
			size_t clustersTogether = 0;
			std::vector<uint32_t> oneSet;
			for (const uint32_t child : left) {
				if (!together) continue;
				clustersTogether += entities[child].clusters.size();
				oneSet.push_back(child);
			}
			if (clustersTogether > kMergeGroupMaxClusters || PagesOfSet(entities, oneSet) > CLOD_LINK_MAX_TARGETS) left = dissolve(false);
			node.children = std::move(left);
			bool exactChildren = true;
			for (const uint32_t child : node.children) {
				const Entity& c = entities[child];
				exactChildren &= c.leaf ? c.rep.error <= 0.0f : c.folded;
			}
			node.folded = exactChildren && node.rep.error <= 0.0f;
			std::unordered_map<uint32_t, uint32_t> setOfItem;
			if (!node.folded) {
				// Triangles only, so such a node's error is never over this one's.
				if (mixed(node.children) && !wrapLeaves(node.children, node.rep.error)) return reject();
				uint32_t shared = UINT32_MAX;
				uint32_t open = UINT32_MAX; // the set of nodes that takes the next one, and its clusters
				size_t openClusters = 0;
				for (const uint32_t child : node.children) {
					if (!together) {
						const size_t clusters = entities[child].clusters.size();
						if (entities[child].leaf) {
							node.memberSets.push_back({ child });
						} else if (open != UINT32_MAX && openClusters + clusters <= settings.memberSetClusters) {
							node.memberSets[open].push_back(child);
							openClusters += clusters;
						} else {
							open = static_cast<uint32_t>(node.memberSets.size());
							openClusters = clusters;
							node.memberSets.push_back({ child });
						}
						continue;
					}
					if (shared == UINT32_MAX) {
						shared = static_cast<uint32_t>(node.memberSets.size());
						node.memberSets.emplace_back();
					}
					node.memberSets[shared].push_back(child);
				}
				for (uint32_t s = 0; s < node.memberSets.size(); ++s) {
					size_t setClusters = 0;
					std::vector<uint32_t> pending = node.memberSets[s];
					for (const uint32_t child : pending) setClusters += entities[child].clusters.size();
					if (setClusters > kMergeGroupMaxClusters) return reject();
					if (PagesOfSet(entities, pending) > CLOD_LINK_MAX_TARGETS) {
						++linkSplitNodes;
						return reject();
					}
					while (!settings.sharedItemBorders && !pending.empty()) {
						const uint32_t e = pending.back();
						pending.pop_back();
						if (entities[e].leaf) setOfItem.emplace(e, s);
						pending.insert(pending.end(), entities[e].children.begin(), entities[e].children.end());
					}
				}
			}
			node.clusters = BuildNodeClusters(node.rep, setOfItem);
			if (node.clusters.size() > kMergeGroupMaxClusters) return reject();
			// It is built.
			sloppyNodes += sloppy ? 1u : 0u;
			keptVertices += kept;
			dissolvedNodes += static_cast<uint32_t>(dissolved.size());
			for (const uint32_t child : dissolved) entities[child].absorbed = true;
			if (node.folded) {
				for (const uint32_t child : node.children) entities[child].absorbed = !entities[child].leaf;
			}
			for (const uint32_t e : passThrough) {
				for (const uint32_t child : entities[e].children) entities[child].parent = e;
			}
			passThroughNodes += static_cast<uint32_t>(passThrough.size());
			const uint32_t index = static_cast<uint32_t>(entities.size());
			for (const uint32_t child : node.children) entities[child].parent = index;
			entities.push_back(std::move(node));
			return index;
		};

		while (level < settings.maxLevels) {
			std::erase_if(active, [&](uint32_t e) {
				if (mergeable(e)) return false;
				top.push_back(e);
				return true;
			});
			if (active.size() < 2u) break;
			++level;
			std::sort(active.begin(), active.end(), [&](uint32_t a, uint32_t b) { return entities[a].rep.error < entities[b].rep.error; });
			const float smallest = (std::max)(entities[active[0]].rep.error, 1e-6f);
			float threshold = smallest * settings.errorGrowth;
			// At least a full node's worth, so near-zero errors do not climb one doubling per level; but no further than
			// the sibling spread allows, so small items merge among themselves before they meet large ones.
			const float fullNode = entities[active[(std::min)(static_cast<size_t>(fanout), active.size()) - 1u]].rep.error;
			threshold = (std::max)(threshold, (std::min)(fullNode, smallest * std::pow(settings.errorGrowth, settings.maxSiblingSpreadLevels)));
			// And wide enough to reach the top (the cap, or the largest error) within the levels left: a big region
			// banded at errorGrowth runs out of levels and leaves what has not merged at the top.
			{
				const float target = capped ? cap : entities[active.back()].rep.error;
				const uint32_t remaining = settings.maxLevels - level + 1u;
				if (target > smallest && remaining > 0u) {
					threshold = (std::max)(threshold, smallest * std::pow(target / smallest, 1.0f / static_cast<float>(remaining)));
				}
			}
			std::vector<uint32_t> candidates, waiting;
			for (const uint32_t e : active) (entities[e].rep.error <= threshold ? candidates : waiting).push_back(e);
			const bool lastLevel = level == settings.maxLevels || candidates.size() == active.size();

			std::vector<float> centers(candidates.size() * 3u);
			for (size_t i = 0; i < candidates.size(); ++i) {
				const XMFLOAT4& s = entities[candidates[i]].rep.sphere;
				centers[i * 3u + 0u] = s.x; centers[i * 3u + 1u] = s.y; centers[i * 3u + 2u] = s.z;
			}
			std::vector<uint32_t> order(candidates.size());
			meshopt_spatialClusterPoints(order.data(), centers.data(), candidates.size(), sizeof(float) * 3u, fanout);

			std::vector<uint32_t> next = waiting;
			uint32_t created = 0;
			const auto childrenFrom = [&](size_t first) {
				std::vector<uint32_t> children;
				for (size_t i = first; i < (std::min)(first + fanout, order.size()); ++i) children.push_back(candidates[order[i]]);
				return children;
			};
			for (size_t first = 0; first < order.size(); first += fanout) {
				const size_t end = (std::min)(first + fanout, order.size());
				if (end - first < 2u) {
					next.push_back(candidates[order[first]]);
					continue;
				}
				std::vector<uint32_t> children = childrenFrom(first);
				const bool root = lastLevel && waiting.empty() && top.empty() && order.size() <= fanout;
				const uint32_t budget = settings.nodeTriangleBudget * (root ? (std::max)(settings.rootMaxGroups, 1u) : 1u);
				// A grouping over the cap is tried again as two halves: one heavy child need not leave its neighbours at the top.
				std::vector<std::vector<uint32_t>> groupings{ std::move(children) };
				while (!groupings.empty()) {
					const std::vector<uint32_t> grouping = std::move(groupings.back());
					groupings.pop_back();
					const uint32_t node = grouping.size() >= 2u ? makeNode(grouping, budget) : UINT32_MAX;
					if (node != UINT32_MAX) {
						next.push_back(node);
						++created;
					} else if (grouping.size() > 2u) {
						const auto half = grouping.begin() + static_cast<std::ptrdiff_t>(grouping.size() / 2u);
						groupings.emplace_back(grouping.begin(), half);
						groupings.emplace_back(half, grouping.end());
					} else {
						for (const uint32_t child : grouping) ++entities[child].rejected;
						next.insert(next.end(), grouping.begin(), grouping.end());
					}
				}
			}
			if (created == 0u) {
				// Nothing within range had a neighbour: merge the two smallest so every level makes progress. A rejection
				// counts against them, so this ends.
				const uint32_t node = makeNode({ active[0], active[1] }, settings.nodeTriangleBudget);
				if (node != UINT32_MAX) {
					next.assign(active.begin() + 2, active.end());
					next.push_back(node);
				}
				else {
					++entities[active[0]].rejected;
					++entities[active[1]].rejected;
					next = active;
				}
			}
			active = std::move(next);
		}
		if (!capped && active.size() > 1u && top.empty()) {
			// Out of levels: one root over what is left, at the root's budget.
			++level;
			const uint32_t node = makeNode(active, settings.nodeTriangleBudget * (std::max)(settings.rootMaxGroups, 1u));
			if (node != UINT32_MAX) active = { node };
		}
		active.insert(active.end(), top.begin(), top.end());
		levelsOut = level;
	}

	clodBounds MakeBounds(XMFLOAT4 sphere, float error)
	{
		clodBounds b{};
		b.center[0] = sphere.x; b.center[1] = sphere.y; b.center[2] = sphere.z;
		b.radius = sphere.w;
		b.error = error;
		return b;
	}

	// a after b, both column-vector 3x4 rows.
	ClusterLODMergeNodeView NodeView(const std::vector<Entity>& entities, const Entity& node, const ItemGeometry& itemGeometry, bool voxelBranch)
	{
		const auto triangles = [](const Representation& rep) {
			ClusterLODMergeNodeView::Triangles out;
			for (const Vertex& v : rep.vertices) out.positions.push_back(v.position);
			out.influences = rep.influences;
			out.indices = rep.indices;
			return out;
		};
		ClusterLODMergeNodeView view;
		view.level = node.level;
		view.error = node.rep.error;
		view.voxelBranch = voxelBranch;
		view.node = triangles(node.rep);
		for (const auto& [slot, voxels] : node.voxels) view.voxels.push_back({ &voxels.payload, voxels.cubes });
		Representation items;
		std::vector<uint32_t> pending = node.children;
		while (!pending.empty()) {
			const uint32_t index = pending.back();
			const Entity& e = entities[index];
			pending.pop_back();
			pending.insert(pending.end(), e.children.begin(), e.children.end());
			if (e.leaf) Append(items, e.voxel ? itemGeometry.VoxelSource(index) : itemGeometry.Triangles(index));
		}
		view.items = triangles(items);
		return view;
	}

	ClusterLODAssemblyTransform Compose(const ClusterLODAssemblyTransform& a, const ClusterLODAssemblyTransform& b)
	{
		const XMFLOAT4* ar[3] = { &a.row0, &a.row1, &a.row2 };
		ClusterLODAssemblyTransform out{};
		XMFLOAT4* orows[3] = { &out.row0, &out.row1, &out.row2 };
		for (uint32_t i = 0; i < 3u; ++i) {
			const XMFLOAT4& r = *ar[i];
			orows[i]->x = r.x * b.row0.x + r.y * b.row1.x + r.z * b.row2.x;
			orows[i]->y = r.x * b.row0.y + r.y * b.row1.y + r.z * b.row2.y;
			orows[i]->z = r.x * b.row0.z + r.y * b.row1.z + r.z * b.row2.z;
			orows[i]->w = r.x * b.row0.w + r.y * b.row1.w + r.z * b.row2.w + r.w;
		}
		return out;
	}

	struct BuildTables
	{
		std::vector<ClusterLODAssemblyTransform> transforms;
		std::vector<uint32_t> materialBases;
		std::vector<ClusterLODAssemblyInstance> instances;
		std::vector<float> entryErrors; // by instance: ClusterLODPrebuiltData::portalEntryErrors
		std::vector<ClusterLODAssemblyBoneRemap> boneRemaps; // by transform, of an assembly
		std::vector<uint32_t> boneRemapIndices;
		uint32_t cumulativeMeshlets = 0u;
		uint32_t cumulativeGroupVertices = 0u;
	};

	// Copies a mesh's first `groupCount` groups with their segments and pages to the end of the state, the groups they name renamed.
	// Returns where each segment went: groups own them in any order.
	std::vector<uint32_t> CopyGroups(ClusterLODBuildState& state, BuildTables& tables, const ClusterLODPrebuiltData& mesh,
		const std::vector<std::vector<std::byte>>& meshPages, uint32_t groupCount, std::string_view what)
	{
		const auto fail = [&](std::string_view problem) { throw std::runtime_error(std::format("merge hierarchy: {} {}", what, problem)); };
		const CLodPartView part(mesh);
		const uint32_t groupBase = static_cast<uint32_t>(state.groups.size());
		std::vector<uint32_t> copiedSegments(mesh.segments.size(), UINT32_MAX);
		if (part.GroupPageReferenceOffsets().size() != part.Groups().size() + 1u) fail("has no page map");
		if (part.Nodes().empty()) fail("has no nodes");

		std::vector<std::vector<std::byte>> pages(meshPages.size());
		std::vector<uint8_t> rebased(meshPages.size(), 0u);
		const auto page = [&](uint32_t meshPage) -> const std::vector<std::byte>& {
			if (meshPage >= meshPages.size() || meshPages[meshPage].empty()) fail("is missing a page");
			if (groupBase == 0u) return meshPages[meshPage];
			if (!rebased[meshPage]) {
				pages[meshPage] = meshPages[meshPage];
				clod_detail::RebasePageGroups(pages[meshPage], groupBase);
				rebased[meshPage] = 1u;
			}
			return pages[meshPage];
		};

		for (uint32_t g = 0; g < groupCount; ++g) {
			const ClusterLODGroup& source = part.Groups()[g];
			ClusterLODGroup group = source;
			group.firstSegment = static_cast<uint32_t>(state.segments.size());
			group.pageMapBase = 0u;
			if (group.parentGroupId >= 0) group.parentGroupId += static_cast<int32_t>(groupBase);
			if (group.branchGroupId >= 0) group.branchGroupId += static_cast<int32_t>(groupBase);
			group.firstMeshlet = tables.cumulativeMeshlets;
			group.firstGroupVertex = tables.cumulativeGroupVertices;
			tables.cumulativeMeshlets += group.meshletCount;
			tables.cumulativeGroupVertices += group.groupVertexCount;
			for (uint32_t s = 0; s < source.segmentCount; ++s) {
				const uint32_t index = source.firstSegment + s;
				if (index >= part.Segments().size()) fail("has a segment out of range");
				ClusterLODGroupSegment segment = part.Segments()[index];
				if (segment.refinedGroup >= 0) {
					segment.refinedGroup += static_cast<int32_t>(groupBase);
					if ((source.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u && static_cast<uint32_t>(segment.refinedGroup) > clod_detail::kMaxTriangleRefinedGroup) {
						fail(std::format("makes too many groups: a triangle cluster refines into group {}, past the limit of {}", segment.refinedGroup,
							clod_detail::kMaxTriangleRefinedGroup));
					}
				}
				if (segment.meshletCount != 0u && source.pageCount != 0u) {
					if (segment.pageIndex < source.pageMapBase || segment.pageIndex >= source.pageMapBase + source.pageCount) {
						fail("has a segment that names a page outside its group");
					}
					segment.pageIndex -= source.pageMapBase; // into the group's own page list, which packing rebuilds
				}
				copiedSegments[index] = static_cast<uint32_t>(state.segments.size());
				state.segments.push_back(segment);
				state.segmentBounds.push_back(index < part.SegmentBounds().size() ? part.SegmentBounds()[index] : BoundingSphere{});
			}
			std::vector<std::vector<std::byte>> groupPages;
			for (uint32_t r = part.GroupPageReferenceOffsets()[g]; r < part.GroupPageReferenceOffsets()[g + 1u]; ++r) {
				if (r >= part.GroupPageReferences().size()) fail("has a page map out of range");
				groupPages.push_back(page(part.GroupPageReferences()[r]));
			}
			state.groups.push_back(group);
			state.groupChunks.push_back(g < mesh.groupChunks.size() ? mesh.groupChunks[g] : ClusterLODGroupChunk{});
			state.groupPageBlobs.push_back(std::move(groupPages));
			state.traversalGroupMask.push_back(0u); // its own nodes lead to it
		}
		return copiedSegments;
	}

	// A copied mesh's node, with what it names renamed.
	ClusterLODNode CopiedNode(ClusterLODNode node, uint32_t nodeBase, uint32_t groupBase, uint32_t instanceBase, const std::vector<uint32_t>& copiedSegments)
	{
		if (node.range.kind == CLOD_NODE_INTERNAL) {
			node.range.indexOrOffset += nodeBase;
			return node;
		}
		if (node.range.kind == CLOD_NODE_SEGMENT_LEAF) {
			if (node.range.indexOrOffset >= copiedSegments.size() || copiedSegments[node.range.indexOrOffset] == UINT32_MAX) {
				throw std::runtime_error("merge hierarchy: a copied mesh's node names no segment");
			}
			node.range.indexOrOffset = copiedSegments[node.range.indexOrOffset];
		}
		else if (node.range.kind == CLOD_NODE_PORTAL) node.range.indexOrOffset += instanceBase;
		// A voxel leaf's offset is a segment within its own group.
		node.range.ownerGroupId += groupBase;
		if (node.range.countMinusOne != 0u) node.range.countMinusOne += groupBase; // refined group + 1
		return node;
	}

	// Copies an embedded merged mesh into the root under the item's transform (whose material base is where the mesh's
	// palette starts), its portals renamed to the root's external parts. Returns the copy's root node.
	uint32_t EmbedMergedMesh(ClusterLODBuildState& state, BuildTables& tables, const ClusterLODMergeItem& item,
		const ClusterLODMergeEmbeddedMesh& mesh, std::span<const uint32_t> partOrdinals)
	{
		const ClusterLODPrebuiltData& m = mesh.data;
		const CLodPartView part(m);
		const uint32_t groupBase = static_cast<uint32_t>(state.groups.size());
		const uint32_t nodeBase = static_cast<uint32_t>(state.nodes.size());
		const uint32_t transformBase = static_cast<uint32_t>(tables.transforms.size());
		const uint32_t instanceBase = static_cast<uint32_t>(tables.instances.size());
		if (static_cast<uint64_t>(groupBase) + part.Groups().size() >= 0xFFFFu) {
			throw std::runtime_error("merge hierarchy: embedding would take the root to 65535 groups, past what a cluster's refined group holds");
		}
		const std::vector<uint32_t> copiedSegments =
			CopyGroups(state, tables, m, mesh.meshPageBlobs, static_cast<uint32_t>(part.Groups().size()), "an embedded mesh");
		for (const ClusterLODNode& node : part.Nodes()) state.nodes.push_back(CopiedNode(node, nodeBase, groupBase, instanceBase, copiedSegments));

		// Its own clusters draw under the item's transform (which the instance below carries, and its portals compose).
		const ClusterLODAssemblyTransform itemTransform = ToAssemblyTransform(item.partToHierarchy);
		for (uint32_t t = 0; t < part.Transforms().size(); ++t) {
			tables.transforms.push_back(Compose(itemTransform, part.Transforms()[t]));
			tables.materialBases.push_back(item.materialBase + (t < part.TransformMaterialBases().size() ? part.TransformMaterialBases()[t] : 0u));
		}
		for (ClusterLODAssemblyInstance instance : part.Portals()) {
			if (instance.transformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL) instance.transformIndex += transformBase;
			if ((instance.flags & CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) != 0u) {
				if (instance.stackDepth >= partOrdinals.size()) throw std::runtime_error("merge hierarchy: an embedded mesh's portal names no part");
				instance.stackDepth = partOrdinals[instance.stackDepth];
			} else {
				instance.targetNode += nodeBase;
			}
			tables.instances.push_back(instance);
		}
		if (m.portalEntryErrors.size() != part.Portals().size()) throw std::runtime_error("merge hierarchy: an embedded mesh's portals have no entry errors");
		tables.entryErrors.insert(tables.entryErrors.end(), m.portalEntryErrors.begin(), m.portalEntryErrors.end());

		const uint32_t topNode = part.TopNode();
		if (topNode >= part.Nodes().size()) throw std::runtime_error("merge hierarchy: an embedded mesh's root node is out of range");
		return nodeBase + topNode;
	}

	// A part's table key: everything that tells two parts apart.
	std::string ExternalPartKey(const ClusterLODExternalPart& part)
	{
		std::string key = std::format("{}\x1f{}\x1f{}\x1f{:x}\x1f{}\x1f{:x}\x1f{}\x1f{}\x1f{}\x1f", part.sourceIdentifier, part.primPath, part.subsetName,
			part.buildConfigHash, part.assetKey, part.variantHash, part.partIndex, part.meshIndex, part.flags);
		key.append(reinterpret_cast<const char*>(part.variant.data()), part.variant.size());
		return key;
	}
}

float ClusterLODMergeEntryError(const ClusterLODMergeSettings& settings, float partRadius, const DirectX::XMFLOAT4X4& partToHierarchy)
{
	const float scale = MaxScale(partToHierarchy);
	const float capped = std::isfinite(settings.maxNodeError) && scale > 0.0f ? 0.5f * settings.maxNodeError / scale : std::numeric_limits<float>::infinity();
	return (std::min)(settings.entryErrorRadiusFraction * (std::max)(partRadius, 0.0f), capped);
}

float ClusterLODMergeVoxelEntryError(const ClusterLODMergeSettings& settings, float partRadius, const DirectX::XMFLOAT4X4& partToHierarchy)
{
	const float first = (std::max)(partRadius, 0.0f) / ((std::max)(settings.voxelRegionRadius, 1.0f) * (std::max)(settings.minNodeDrawWindow, 1.01f));
	return (std::min)(ClusterLODMergeEntryError(settings, partRadius, partToHierarchy), first);
}

ClusterLODPrebuildArtifacts BuildClusterLODMergeHierarchy(
	std::span<const ClusterLODMergeGeometry> geometries,
	std::span<const ClusterLODMergeItem> inputItems,
	const ClusterLODMergeSettings& settings,
	ClusterLODMergeStats* stats)
{
	if (inputItems.size() < (settings.assembly ? 1u : 2u)) throw std::runtime_error("merge hierarchy: needs at least two items, or one of an assembly");
	if (settings.assembly && !settings.embeddedMeshes.empty()) throw std::runtime_error("merge hierarchy: an assembly embeds no merged meshes");
	if (!settings.skeletons.empty() && settings.sharedItemBorders) throw std::runtime_error("merge hierarchy: items with shared borders have no bones");
	std::vector<clod_detail::MergeSkeleton> skeletons;
	for (const std::span<const ClusterLODMergeJoint> joints : settings.skeletons) skeletons.emplace_back(joints);
	ClusterLODMergeStats localStats{};
	localStats.items = static_cast<uint32_t>(inputItems.size());
	const std::span<const ClusterLODMergeEmbeddedMesh> embedded = settings.embeddedMeshes;
	bool anyEmbedded = false;
	bool anyLeaf = false;
	for (const ClusterLODMergeItem& item : inputItems) {
		if (!settings.assembly && (item.keepOpen != 0u || item.boneRemap != UINT32_MAX)) {
			throw std::runtime_error("merge hierarchy: only an assembly's items can be kept open or remap bones");
		}
		if (item.boneRemap != UINT32_MAX && item.boneRemap >= settings.boneRemaps.size()) throw std::runtime_error("merge hierarchy: item bones out of range");
		if (item.boneRemap != UINT32_MAX && item.keepOpen == 0u && settings.skeletons.empty()) throw std::runtime_error("merge hierarchy: a skinned item cannot merge: keep it open");
		if (item.boneRemap != UINT32_MAX && !settings.skeletons.empty() && item.skinBase >= settings.skeletons.size()) throw std::runtime_error("merge hierarchy: item skeleton out of range");
		if (item.boneRemap == UINT32_MAX && item.skinBase != 0u) throw std::runtime_error("merge hierarchy: an item without bones has a skeleton");
		if (item.embeddedMesh == UINT32_MAX && !settings.externalParts.empty() && item.part >= settings.externalParts.size()) {
			throw std::runtime_error("merge hierarchy: item part out of range of the external parts");
		}
		if (item.keepOpen != 0u) continue; // it gives no geometry
		if (item.geometry >= geometries.size()) throw std::runtime_error("merge hierarchy: item geometry out of range");
		if (item.voxelGeometry != UINT32_MAX && item.voxelGeometry >= geometries.size()) {
			throw std::runtime_error("merge hierarchy: item voxel geometry out of range");
		}
		localStats.voxelItems += item.voxelGeometry != UINT32_MAX ? 1u : 0u;
		if (item.embeddedMesh != UINT32_MAX) {
			if (item.embeddedMesh >= embedded.size()) throw std::runtime_error("merge hierarchy: item embedded mesh out of range");
			const ClusterLODPrebuiltData& mesh = embedded[item.embeddedMesh].data;
			if (mesh.externalParts.empty() || mesh.paletteParts.size() != (std::max)(mesh.materialSlotCount, 1u)) {
				throw std::runtime_error("merge hierarchy: an embedded mesh is not a merged mesh (no external parts, or no palette)");
			}
			anyEmbedded = true;
			continue;
		}
		anyLeaf = true;
	}
	if (settings.assembly && settings.paletteParts.empty()) {
		// The mesh's host gives the palette (CreateClusterLODMergedMesh in BasicRenderer, for one).
		for (const ClusterLODMergeItem& item : inputItems) {
			if (item.materialBase >= (std::max)(settings.materialSlotCount, 1u)) throw std::runtime_error("merge hierarchy: item material out of range of the palette");
		}
	} else if (!settings.externalParts.empty() || !settings.paletteParts.empty()) {
		if (settings.paletteParts.size() != (std::max)(settings.materialSlotCount, 1u)) {
			throw std::runtime_error("merge hierarchy: the palette's size differs from materialSlotCount");
		}
		for (const uint32_t part : settings.paletteParts) {
			if (part >= settings.externalParts.size()) throw std::runtime_error("merge hierarchy: palette slot names no external part");
		}
	} else if (anyEmbedded && anyLeaf) {
		throw std::runtime_error("merge hierarchy: embedding merged meshes beside leaf items needs the leaves' external parts and palette");
	}

	// The root's tables: the given ones, then each embedded mesh's parts (shared ones once) and its palette, whole, so
	// that its clusters' slots stay valid under a single base.
	std::vector<ClusterLODExternalPart> externalParts = settings.externalParts;
	std::vector<uint32_t> paletteParts = settings.paletteParts;
	std::vector<std::vector<uint32_t>> embeddedPartOrdinals(embedded.size());
	std::vector<uint32_t> embeddedPaletteBase(embedded.size(), UINT32_MAX);
	std::vector<ClusterLODMergeItem> itemStorage(inputItems.begin(), inputItems.end());
	if (anyEmbedded) {
		std::unordered_map<std::string, uint32_t> ordinalOf;
		for (uint32_t p = 0; p < externalParts.size(); ++p) ordinalOf.try_emplace(ExternalPartKey(externalParts[p]), p);
		for (ClusterLODMergeItem& item : itemStorage) {
			if (item.embeddedMesh == UINT32_MAX) continue;
			const uint32_t e = item.embeddedMesh;
			if (embeddedPaletteBase[e] == UINT32_MAX) {
				const ClusterLODPrebuiltData& mesh = embedded[e].data;
				for (const ClusterLODExternalPart& part : mesh.externalParts) {
					auto [it, added] = ordinalOf.try_emplace(ExternalPartKey(part), static_cast<uint32_t>(externalParts.size()));
					if (added) externalParts.push_back(part);
					// Only the part that a palette slot names has the material's name, and another mesh's slot may name another part.
					else if (externalParts[it->second].material == 0u) externalParts[it->second].material = part.material;
					embeddedPartOrdinals[e].push_back(it->second);
				}
				embeddedPaletteBase[e] = static_cast<uint32_t>(paletteParts.size());
				for (const uint32_t part : mesh.paletteParts) {
					if (part >= embeddedPartOrdinals[e].size()) throw std::runtime_error("merge hierarchy: an embedded mesh's palette names no part");
					paletteParts.push_back(embeddedPartOrdinals[e][part]);
				}
			}
			item.materialBase = embeddedPaletteBase[e];
		}
	}
	const uint32_t materialSlotCount = anyEmbedded ? static_cast<uint32_t>(paletteParts.size()) : (std::max)(settings.materialSlotCount, 1u);
	const std::span<const ClusterLODMergeItem> items = itemStorage;
	uint32_t moreUvSets = 0;
	for (const ClusterLODMergeGeometry& geometry : geometries) moreUvSets = (std::max)(moreUvSets, geometry.moreUvSets);

	uint32_t coverageUvSets = 0;
	for (const VoxelCoverageMaterial& material : settings.slotCoverage) coverageUvSets = (std::max)(coverageUvSets, material.sampler ? material.uvSet : 0u);

	SimplerSources simpler(geometries);
	std::vector<uint32_t> slotOf;
	if (!settings.slotMaterials.empty()) {
		if (settings.slotMaterials.size() != (std::max)(settings.materialSlotCount, 1u)) throw std::runtime_error("merge hierarchy: slotMaterials' size differs from materialSlotCount");
		std::unordered_map<uint32_t, uint32_t> firstSlot;
		for (const uint32_t material : settings.slotMaterials) slotOf.push_back(firstSlot.try_emplace(material, static_cast<uint32_t>(slotOf.size())).first->second);
	}
	const ItemGeometry itemGeometry{ geometries, items, settings, moreUvSets, coverageUvSets, slotOf, simpler };

	// One pass per branch: the triangle pass alone without voxel items (its groups untagged).
	struct Pass
	{
		bool voxel = false;
		uint32_t branchFlags = 0u;
		std::vector<Entity> entities;
		uint32_t levels = 0u;
		bool anyNode = false;
	};
	std::vector<Pass> passes(localStats.voxelItems != 0u ? 2u : 1u);
	passes[0].branchFlags = passes.size() > 1u ? CLOD_GROUP_FLAG_BRANCH_TRIANGLE : 0u;
	if (passes.size() > 1u) {
		passes[1].voxel = true;
		passes[1].branchFlags = CLOD_GROUP_FLAG_BRANCH_VOXEL;
	}
	for (Pass& pass : passes) {
		pass.entities.reserve(items.size() * 2u);
		const auto fromVoxelSource = [&](uint32_t i) { return items[i].keepOpen == 0u && pass.voxel && items[i].voxelGeometry != UINT32_MAX; };
		struct LeafSize
		{
			float error;
			XMFLOAT4 sphere;
			size_t vertices, triangles;
		};
		std::vector<LeafSize> sizes(items.size());
		org::clod::ParallelFor("ClusterLODMergeHierarchy::Leaves", items.size(), [&](size_t i) {
			const auto item = static_cast<uint32_t>(i);
			const Representation rep = fromVoxelSource(item) ? itemGeometry.VoxelSource(item) : itemGeometry.Triangles(item);
			sizes[i] = { rep.error, rep.sphere, rep.vertices.size(), rep.indices.size() / 3u };
		});
		std::map<uint32_t, std::vector<uint32_t>> bySkeleton; // the leaves, by skinBase
		for (uint32_t i = 0; i < items.size(); ++i) {
			const ClusterLODMergeItem& item = items[i];
			Entity leaf;
			leaf.item = i;
			leaf.part = item.part;
			leaf.skinBase = item.skinBase;
			if (item.keepOpen == 0u && item.embeddedMesh == UINT32_MAX) {
				const ClusterLODMergeGeometry& entered = geometries[pass.voxel && item.voxelGeometry != UINT32_MAX ? item.voxelGeometry : item.geometry];
				leaf.entryPages = entered.entryPages;
				leaf.entryError = entered.error;
			}
			if (item.keepOpen != 0u) leaf.rejected = UINT32_MAX;
			leaf.rep.error = sizes[i].error;
			leaf.rep.sphere = sizes[i].sphere;
			if (fromVoxelSource(i)) {
				// No triangles: the node above voxelizes the part's voxel source with its voxel siblings'.
				leaf.voxel = true;
				if (sizes[i].triangles != 0u) leaf.voxelItems.push_back(i);
				leaf.voxelVertices = sizes[i].vertices;
				leaf.voxelTriangles = sizes[i].triangles;
			} else if (!pass.voxel) {
				localStats.inputTriangles += sizes[i].triangles;
			}
			bySkeleton[item.skinBase].push_back(static_cast<uint32_t>(pass.entities.size()));
			pass.entities.push_back(std::move(leaf));
		}
		uint32_t sloppy = 0u, rejected = 0u, linkSplit = 0u, dissolved = 0u, passThrough = 0u;
		uint64_t kept = 0u;
		// What follows different skeletons moves apart, so it does not merge: a cluster names the joints of one.
		for (auto& [skinBase, active] : bySkeleton) {
			// What is drawn as voxels merges as voxels, and the rest as triangles beside it.
			std::vector<uint32_t> voxels;
			std::ranges::copy_if(active, std::back_inserter(voxels), [&](uint32_t e) { return pass.entities[e].voxel; });
			std::erase_if(active, [&](uint32_t e) { return pass.entities[e].voxel; });
			uint32_t levels = 0, voxelLevels = 0;
			std::vector<ClusterLODMergeVoxelLevel> unusedLevels;
			const clod_detail::MergeSkeleton* const skeleton = skinBase < skeletons.size() ? &skeletons[skinBase] : nullptr;
			BuildLevels(pass.entities, active, itemGeometry, settings, skinBase, skeleton, levels, sloppy, rejected, linkSplit, dissolved, passThrough, kept);
			if (pass.voxel) BuildVoxelLevels(pass.entities, voxels, itemGeometry, skinBase, skeleton, voxelLevels, settings.voxelLevels != nullptr ? *settings.voxelLevels : unusedLevels);
			pass.levels = (std::max)({ pass.levels, levels, voxelLevels });
		}
		localStats.skeletons = static_cast<uint32_t>(bySkeleton.size());
		localStats.linkSplitNodes += linkSplit;
		localStats.passThroughNodes += passThrough;
		if (!pass.voxel) {
			localStats.sloppyNodes = sloppy;
			localStats.rejectedNodes = rejected;
			localStats.dissolvedNodes = dissolved;
			localStats.keptBorderVertices = kept;
		}
		pass.anyNode = std::ranges::any_of(pass.entities, [](const Entity& e) { return !e.leaf && !e.absorbed; });
		for (const Entity& e : pass.entities) {
			if (e.leaf || e.absorbed) continue;
			localStats.skinnedNodes += e.skinned ? 1u : 0u;
			if (settings.onNode) settings.onNode(NodeView(pass.entities, e, itemGeometry, pass.voxel));
		}
	}
	if (!settings.assembly && !std::ranges::any_of(passes, [](const Pass& pass) { return pass.anyNode; })) {
		// Nothing merges under the cap: the items are better left as they are.
		if (stats) *stats = localStats;
		return {};
	}

	ClusterLODBuildState state{};
	BuildTables tables;
	std::vector<ClusterLODAssemblyTransform>& transforms = tables.transforms;
	std::vector<uint32_t>& materialBases = tables.materialBases;
	std::vector<ClusterLODAssemblyInstance>& instances = tables.instances;
	// Instances into embedded meshes, by item: their target is the copy's root, once it is made.
	std::vector<std::pair<uint32_t, uint32_t>> embeddedInstances;
	auto appendGroup = [&](const ClusterLODGroup& group, bool traversal) {
		const uint32_t index = static_cast<uint32_t>(state.groups.size());
		state.groups.push_back(group);
		state.groupChunks.emplace_back();
		state.groupPageBlobs.emplace_back();
		state.traversalGroupMask.push_back(traversal ? 1u : 0u);
		return index;
	};
	std::vector<std::byte> vertexBytes;
	std::vector<std::byte> skinBytes; // MergeSkinVertex by vertex; empty until a node with bones is written
	std::vector<AttributeSetData> uvSets; // the vertices' UV sets, when an item has more than one: the first set is in them too
	if (moreUvSets != 0u) {
		for (uint32_t set = 0; set <= moreUvSets; ++set) uvSets.push_back({ .name = std::format("UV{}", set) });
	}
	const uint32_t nodeBoneLimit = std::clamp(settings.nodeBoneLimit, 1u, CLOD_NODE_BONE_LIMIT_HARD_MAX);
	const uint32_t stride = kVertexStride;
	uint32_t& cumulativeMeshlets = tables.cumulativeMeshlets;
	uint32_t& cumulativeGroupVertices = tables.cumulativeGroupVertices;

	// The groups that hold a member set's clusters or portals, in a row: a cluster that refines into the set names the last.
	struct HeldSet
	{
		std::vector<uint32_t> members; // entities: nodes or items
		uint32_t parent = UINT32_MAX;  // the entity they are members of
		uint32_t firstGroup = 0;
		uint32_t groupCount = 0;
		uint32_t Lead() const { return firstGroup + groupCount - 1u; }
	};
	std::vector<std::vector<HeldSet>> setsByPass;

	for (Pass& pass : passes) {
		std::vector<Entity>& entities = pass.entities;
		std::vector<HeldSet>& sets = setsByPass.emplace_back();
		// An item inside a folded node has no portal: the node's exact triangles stand for it at every distance.
		const auto hasPortal = [&](const Entity& e) {
			return e.leaf && (e.parent == UINT32_MAX || !entities[e.parent].folded);
		};
		if (!pass.voxel) {
			std::set<uint32_t> levels;
			for (const Entity& e : entities) {
				if (!e.leaf && !e.absorbed) levels.insert(e.level);
			}
			localStats.levels = static_cast<uint32_t>(levels.size());
		}
		const uint32_t passFirstGroup = static_cast<uint32_t>(state.groups.size());

		// The groups first, so that clusters can name them. A folded node has none below it: its clusters are terminal.
		const auto addSet = [&](std::vector<uint32_t> members, uint32_t parent) {
			HeldSet set;
			set.parent = parent;
			set.firstGroup = static_cast<uint32_t>(state.groups.size());
			bool triangles = entities[members[0]].leaf;
			for (const uint32_t member : members) triangles |= !entities[member].clusters.empty();
			set.groupCount = triangles ? 1u : 0u;
			for (const uint32_t member : members) {
				set.groupCount += static_cast<uint32_t>(entities[member].voxels.size());
				entities[member].heldBy = static_cast<uint32_t>(sets.size());
			}
			for (uint32_t g = 0; g < set.groupCount; ++g) (void)appendGroup(ClusterLODGroup{}, true);
			set.members = std::move(members);
			sets.push_back(std::move(set));
		};
		for (uint32_t index = 0; index < entities.size(); ++index) {
			if (entities[index].absorbed) continue;
			if (!entities[index].leaf && entities[index].clusters.empty() && entities[index].voxels.empty()) {
				throw std::runtime_error("merge hierarchy: a node has neither triangles nor voxels");
			}
			if (entities[index].parent == UINT32_MAX) addSet({ index }, UINT32_MAX);
			if (entities[index].leaf || entities[index].folded) continue;
			for (const std::vector<uint32_t>& members : entities[index].memberSets) addSet(members, index);
		}
		if (pass.anyNode && state.groups.size() >= 0xFFFFu) throw std::runtime_error("merge hierarchy: over 65535 groups, past what a cluster's refined group holds");
		// Where the clusters of the node's member set refine into.
		const auto refinedGroup = [&](const Entity& e, uint32_t set) {
			return e.folded ? -1 : static_cast<int32_t>(sets[entities[e.memberSets[set][0]].heldBy].Lead());
		};
		// Adds a node's clusters to the group that is being captured.
		const auto appendClusters = [&](clod_detail::MergeCapturedGroup& captured, const Entity& e) {
			const uint32_t vertexBase = static_cast<uint32_t>(vertexBytes.size() / stride);
			AppendVertexBytes(vertexBytes, e.rep.vertices);
			for (uint32_t set = 0; set < uvSets.size(); ++set) {
				for (size_t i = 0; i < e.rep.vertices.size(); ++i) uvSets[set].values.push_back(set == 0u ? e.rep.vertices[i].uv : e.rep.moreUvs[i * moreUvSets + set - 1u]);
			}
			AppendSkinBytes(skinBytes, e.rep, e.skinBase, vertexBase);
			for (const NodeCluster& source : e.clusters) {
				clod_detail::MergeCapturedCluster cluster{};
				cluster.refinedGroup = refinedGroup(e, source.set);
				cluster.bounds = MakeBounds(source.sphere, e.rep.error);
				cluster.indicesOffset = static_cast<uint32_t>(captured.flattenedIndices.size());
				cluster.indexCount = static_cast<uint32_t>(source.indices.size());
				cluster.vertexCount = source.vertexCount;
				cluster.materialSlot = source.slot;
				for (const uint32_t index : source.indices) captured.flattenedIndices.push_back(vertexBase + index);
				captured.clusters.push_back(cluster);
			}
		};
		const auto moved = [&](uint32_t v) {
			clod_detail::MergeSkinVertex vertex;
			std::memcpy(&vertex, skinBytes.data() + size_t{ v } * sizeof(vertex), sizeof(vertex));
			return std::ranges::any_of(vertex.influences.weights, [](float weight) { return weight > 0.0f; });
		};
		// Writes a group of node clusters (none: a group without pages) and portals.
		const auto writeGroup = [&](uint32_t index, const clod_detail::MergeCapturedGroup& captured, std::span<const uint32_t> portalItems, bool topPortal) {
			ClusterLODGroup group{};
			if (!captured.clusters.empty()) {
				const bool skinned = std::ranges::any_of(captured.flattenedIndices, [&](uint32_t v) { return size_t{ v } * sizeof(clod_detail::MergeSkinVertex) < skinBytes.size() && moved(v); });
				clod_detail::MergeGroupOutput built = clod_detail::BuildMergeGroupOutput(captured, index, vertexBytes, uvSets, kVertexFlags, stride, std::nullopt,
					skinned ? &skinBytes : nullptr, nodeBoneLimit);
				group = built.group;
				group.firstSegment = static_cast<uint32_t>(state.segments.size());
				group.firstMeshlet = cumulativeMeshlets;
				group.firstGroupVertex = cumulativeGroupVertices;
				cumulativeMeshlets += group.meshletCount;
				cumulativeGroupVertices += group.groupVertexCount;
				state.segments.insert(state.segments.end(), built.segments.begin(), built.segments.end());
				state.segmentBounds.insert(state.segmentBounds.end(), built.segmentBounds.begin(), built.segmentBounds.end());
				state.groupPageBlobs[index] = std::move(built.pageBlobs);
				state.groupChunks[index] = built.groupChunk;
			}
			group.bounds = captured.simplified;
			group.depth = captured.depth;
			group.flags = pass.branchFlags | (portalItems.empty() ? 0u : CLOD_GROUP_FLAG_HAS_PORTALS);
			state.groups[index] = group;
			state.traversalGroupMask[index] = captured.clusters.empty() && portalItems.empty() ? 0u : 1u;
			for (const uint32_t itemIndex : portalItems) {
				const ClusterLODMergeItem& item = items[itemIndex];
				const uint32_t transformIndex = static_cast<uint32_t>(transforms.size());
				transforms.push_back(ToAssemblyTransform(item.partToHierarchy));
				materialBases.push_back(item.materialBase);
				// A leaf opens its part through a portal; an embedded merged mesh is entered at its copy's root, inside the root.
				const bool embeds = item.embeddedMesh != UINT32_MAX;
				ClusterLODAssemblyInstance instance{};
				instance.targetNode = item.partNode;
				instance.transformIndex = transformIndex;
				instance.flags = (embeds ? 0u : CLOD_ASSEMBLY_INSTANCE_FLAG_PART_PORTAL) | item.flags;
				instance.stackDepth = embeds ? 1u : item.part;
				const uint32_t instanceIndex = static_cast<uint32_t>(instances.size());
				if (embeds) embeddedInstances.emplace_back(instanceIndex, itemIndex);
				instances.push_back(instance);
				// Nothing stands for an assembly's part that is open at every distance: its coarsest groups are enough.
				tables.entryErrors.push_back(settings.assembly && topPortal ? (std::numeric_limits<float>::max)()
					: entities[itemIndex].entryError);
				if (settings.assembly) {
					ClusterLODAssemblyBoneRemap remap{ .skinBase = item.skinBase };
					if (item.boneRemap != UINT32_MAX) {
						const std::span<const uint32_t> bones = settings.boneRemaps[item.boneRemap];
						remap.remapIndexBase = static_cast<uint32_t>(tables.boneRemapIndices.size());
						remap.remapIndexCount = static_cast<uint32_t>(bones.size());
						tables.boneRemapIndices.insert(tables.boneRemapIndices.end(), bones.begin(), bones.end());
					}
					tables.boneRemaps.push_back(remap);
				}
				state.portals.push_back({ index, instanceIndex });
			}
		};
		const auto capture = [&](const clodBounds& bounds) {
			clod_detail::MergeCapturedGroup captured{};
			captured.simplified = bounds;
			captured.writeMaterialSlots = true;
			return captured;
		};

		for (const HeldSet& set : sets) {
			// All of a node's sets have the node's sphere and error, so they are wanted together, and one test culls them in the
			// traversal. They still arrive and leave apart.
			const Entity& held = entities[set.parent == UINT32_MAX ? set.members[0] : set.parent];
			const clodBounds bounds = MakeBounds(held.rep.sphere, set.parent == UINT32_MAX ? (std::numeric_limits<float>::max)() : held.rep.error);
			clod_detail::MergeCapturedGroup captured = capture(bounds); // depth 0 for portals; nodes' levels count from 1
			std::vector<uint32_t> portalItems;
			for (const uint32_t member : set.members) {
				const Entity& e = entities[member];
				if (e.leaf) {
					portalItems.push_back(e.item);
					continue;
				}
				captured.depth = (std::max)(captured.depth, static_cast<int>(e.level));
				appendClusters(captured, e);
			}
			uint32_t group = set.firstGroup;
			if (!captured.clusters.empty() || !portalItems.empty()) writeGroup(group++, captured, portalItems, set.parent == UINT32_MAX);
			for (const uint32_t member : set.members) {
				const Entity& e = entities[member];
				for (const auto& [slot, voxelization] : e.voxels) {
					std::vector<int32_t> refinedGroups;
					for (uint32_t s = 0; s < e.memberSets.size(); ++s) refinedGroups.push_back(refinedGroup(e, s));
					clod_detail::MergeGroupOutput built = clod_detail::AppendMergeVoxelGroup(state, voxelization, group, refinedGroups, nodeBoneLimit);
					ClusterLODGroup& written = state.groups[group];
					written = built.group;
					written.bounds = bounds;
					written.depth = static_cast<int32_t>(e.level);
					written.firstSegment = static_cast<uint32_t>(state.segments.size());
					written.flags |= pass.branchFlags | (slot << CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT);
					localStats.voxelCubes += voxelization.cubes;
					state.segments.insert(state.segments.end(), built.segments.begin(), built.segments.end());
					state.segmentBounds.insert(state.segmentBounds.end(), built.segmentBounds.begin(), built.segmentBounds.end());
					state.groupPageBlobs[group] = std::move(built.pageBlobs);
					++group;
				}
			}
			for (uint32_t g = set.firstGroup; g < set.Lead(); ++g) state.groups[g].flags |= CLOD_GROUP_FLAG_USED_WITH_NEXT;
			localStats.memberSets += set.parent != UINT32_MAX && !pass.voxel ? 1u : 0u;
			if (set.parent == UINT32_MAX && entities[set.members[0]].leaf && pass.voxel) localStats.voxelBranchTops += 1u;
			if (set.parent == UINT32_MAX && entities[set.members[0]].leaf) (pass.voxel ? localStats.voxelBranchTopPortals : localStats.topPortals) += 1u;
		}
		for (const Entity& e : entities) {
			if (e.leaf) {
				localStats.foldedItems += !pass.voxel && !hasPortal(e) ? 1u : 0u;
				continue;
			}
			if (e.absorbed) continue;
			if (pass.voxel) {
				localStats.voxelBranchNodes++;
				localStats.voxelBranchTops += e.parent == UINT32_MAX ? 1u : 0u;
				localStats.voxelBranchNodeTriangles += e.rep.indices.size() / 3u;
				localStats.voxelNodes += e.voxels.empty() ? 0u : 1u;
				localStats.thinnedVoxelNodes += !e.voxels.empty() && e.voxelTriangles > settings.nodeVoxelSourceTriangles ? 1u : 0u;
			} else {
				localStats.nodes++;
				localStats.foldedNodes += e.folded ? 1u : 0u;
				localStats.topNodes += e.parent == UINT32_MAX ? 1u : 0u;
				localStats.nodeTriangles += e.rep.indices.size() / 3u;
				localStats.nodeClusters += e.clusters.size();
			}
		}

		// The traversal hierarchy needs every depth up to the largest: number the ones in use.
		{
			std::vector<int32_t> depths;
			for (uint32_t g = passFirstGroup; g < state.groups.size(); ++g) {
				if (state.traversalGroupMask[g] != 0u) depths.push_back(state.groups[g].depth);
			}
			std::sort(depths.begin(), depths.end());
			depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
			for (uint32_t g = passFirstGroup; g < state.groups.size(); ++g) {
				state.groups[g].depth = static_cast<int32_t>(std::lower_bound(depths.begin(), depths.end(), state.groups[g].depth) - depths.begin());
			}
		}
		// The top: every node with no parent (one root, uncapped).
		if (!pass.voxel) {
			for (const Entity& e : entities) {
				if (e.leaf || e.absorbed || e.parent != UINT32_MAX) continue;
				localStats.rootTriangles += static_cast<uint32_t>(e.rep.indices.size() / 3u);
				localStats.rootError = (std::max)(localStats.rootError, e.rep.error);
			}
		}
	}

	state.voxelGroupMapping.groupToPayloadIndex.resize(state.groups.size(), -1);
	state.voxelGroupMapping.groupToPackedMetadataIndex.resize(state.groups.size(), -1);
	clod_detail::BuildClusterLODTraversalHierarchy(state, settings.traversalNodeWidth, true);
	// The traversal hierarchy derives parents from refinement, and knows neither the order in a set nor members that nothing refines
	// into: their node kept none of their triangles.
	for (size_t p = 0; p < passes.size(); ++p) {
		std::vector<uint8_t> refinedInto(state.groups.size(), 0u);
		for (const HeldSet& set : setsByPass[p]) {
			for (uint32_t g = set.firstGroup; g <= set.Lead(); ++g) {
				const ClusterLODGroup& group = state.groups[g];
				for (uint32_t s = 0; s < group.segmentCount; ++s) {
					if (const int32_t refined = state.segments[group.firstSegment + s].refinedGroup; refined >= 0) refinedInto[static_cast<uint32_t>(refined)] = 1u;
				}
			}
		}
		for (const HeldSet& set : setsByPass[p]) {
			int32_t parentGroup = set.parent == UINT32_MAX ? -1 : static_cast<int32_t>(setsByPass[p][passes[p].entities[set.parent].heldBy].Lead());
			const float parentError = parentGroup < 0 ? (std::numeric_limits<float>::max)() : state.groups[static_cast<uint32_t>(parentGroup)].bounds.error;
			for (uint32_t g = set.firstGroup; g <= set.Lead(); ++g) {
				state.groups[g].parentGroupId = parentGroup;
				state.groups[g].maxParentError = parentError;
				if (set.parent != UINT32_MAX && refinedInto[set.Lead()] == 0u) state.groups[g].flags |= CLOD_GROUP_FLAG_NO_STAND_IN;
				parentGroup = static_cast<int32_t>(g);
			}
			localStats.setsWithoutStandIn += set.parent != UINT32_MAX && refinedInto[set.Lead()] == 0u ? 1u : 0u;
		}
	}

	// Embedded merged meshes, copied after the root's own hierarchy (which never sees their groups): one copy per item
	// that still draws through one, shared by its triangle and voxel branch instances.
	{
		std::vector<uint32_t> copyRoot(items.size(), UINT32_MAX);
		for (const auto& [instanceIndex, itemIndex] : embeddedInstances) {
			uint32_t& root = copyRoot[itemIndex];
			if (root == UINT32_MAX) {
				const ClusterLODMergeItem& item = items[itemIndex];
				const uint32_t groupsBefore = static_cast<uint32_t>(state.groups.size());
				root = EmbedMergedMesh(state, tables, item, embedded[item.embeddedMesh], embeddedPartOrdinals[item.embeddedMesh]);
				localStats.embeddedItems++;
				localStats.embeddedGroups += static_cast<uint32_t>(state.groups.size()) - groupsBefore;
			}
			instances[instanceIndex].targetNode = root;
		}
		state.voxelGroupMapping.groupToPayloadIndex.resize(state.groups.size(), -1);
		state.voxelGroupMapping.groupToPackedMetadataIndex.resize(state.groups.size(), -1);
	}

	uint32_t partDepth = 0u;
	for (const ClusterLODMergeItem& item : items) partDepth = (std::max)(partDepth, item.partTraversalDepth);
	state.maxTraversalDepth = clod_detail::ComputeCLodTraversalDepth(state.nodes, state.topNode) + partDepth;

	std::vector<ClusterLODNodeSkinningInfo> nodeSkinningInfos;
	std::vector<uint32_t> nodeBoneIndices;
	clod_detail::BuildNodeSkinningSidecar(state, nodeBoneLimit, nodeSkinningInfos, nodeBoneIndices);
	for (const ClusterLODNodeSkinningInfo& info : nodeSkinningInfos) localStats.boneOverflowNodes += (info.flags & CLOD_NODE_SKINNING_FLAG_OVERFLOW) != 0u ? 1u : 0u;

	std::vector<std::vector<std::byte>> meshPageBlobs;
	std::vector<uint32_t> groupPageReferences, groupPageReferenceOffsets;
	uint32_t trianglePageCount = 0u, voxelPageBase = 0u, voxelPageCount = 0u;
	clod_detail::FinalizeMeshWidePagePacking(state, meshPageBlobs, groupPageReferences, groupPageReferenceOffsets,
		trianglePageCount, voxelPageBase, voxelPageCount);

	ClusterLODPrebuildArtifacts out{};
	auto& data = out.prebuiltData;
	data.groups = std::move(state.groups);
	data.segments = std::move(state.segments);
	data.segmentBounds = std::move(state.segmentBounds);
	data.objectBoundingSphere = clod_detail::BuildObjectBoundingSphereFromTopNode(state.nodes, state.topNode);
	data.groupChunks = std::move(state.groupChunks);
	data.groupPageReferences = std::move(groupPageReferences);
	data.groupPageReferenceOffsets = std::move(groupPageReferenceOffsets);
	data.trianglePageCount = trianglePageCount;
	data.voxelPageBase = voxelPageBase;
	data.voxelPageCount = voxelPageCount;
	data.nodes = std::move(state.nodes);
	data.nodeSkinningInfos = std::move(nodeSkinningInfos);
	data.nodeBoneIndices = std::move(nodeBoneIndices);
	data.nodeBoneLimit = nodeBoneLimit;
	data.assemblyTransforms = std::move(transforms);
	data.assemblyTransformMaterialBases = std::move(materialBases);
	data.assemblyInstances = std::move(instances);
	data.portalEntryErrors = std::move(tables.entryErrors);
	data.maxDepth = state.maxDepth;
	data.maxTraversalDepth = state.maxTraversalDepth;
	data.materialSlotCount = (std::max)(materialSlotCount, 1u);
	data.externalParts = std::move(externalParts);
	data.paletteParts = std::move(paletteParts);
	clod_detail::AssignSingleRootPartRecord(data, state.topNode);
	if (settings.assembly) {
		if (!tables.boneRemapIndices.empty()) {
			data.assemblyBoneRemaps = std::move(tables.boneRemaps);
			data.assemblyBoneRemapIndices = std::move(tables.boneRemapIndices);
		}
		if (data.materialSlotCount <= 1u) data.assemblyTransformMaterialBases.clear(); // one material
	}
	data.uvRemapClusters = state.uvRemapClustersWritten;
	data.uvRemapBytes = state.uvRemapBytesWritten;
	data.normalSpreadClusters = state.normalSpreadClustersWritten;
	data.normalSpreadBytes = state.normalSpreadBytesWritten;
	out.cacheBuildData.groupPageBlobs = std::move(state.groupPageBlobs);
	out.cacheBuildData.voxelGroupMapping = std::move(state.voxelGroupMapping);
	out.cacheBuildData.meshPageBlobs = std::move(meshPageBlobs);
	std::string representationError;
	if (!ValidateClusterLODPageRepresentations(data, &out.cacheBuildData.meshPageBlobs, &representationError)) {
		throw std::runtime_error("merge hierarchy page validation failed: " + representationError);
	}
	if (stats) *stats = localStats;
	return out;
}

ClusterLODPrebuildArtifacts JoinClusterLODMeshes(std::span<const ClusterLODPrebuildArtifacts* const> meshes)
{
	const auto fail = [](std::string_view problem) { throw std::runtime_error(std::format("joined mesh: {}", problem)); };
	if (meshes.empty()) fail("there is nothing to join");
	if (meshes.size() > 0xFFFFu) fail("too many material slots");
	ClusterLODBuildState state{};
	BuildTables tables;
	uint32_t nodeBoneLimit = 1u;
	bool channels = true;
	for (uint32_t slot = 0; slot < meshes.size(); ++slot) {
		const ClusterLODPrebuiltData& mesh = meshes[slot]->prebuiltData;
		const VoxelGroupMapping& voxels = meshes[slot]->cacheBuildData.voxelGroupMapping;
		if (!mesh.externalParts.empty() || !mesh.assemblyInstances.empty() || !mesh.assemblyTransforms.empty() || mesh.materialSlotCount > 1u) {
			fail("a mesh has placements, parts or material slots of its own");
		}
		const ClusterLODPrebuiltData& first = meshes[0]->prebuiltData;
		if ((mesh.vertexFlags & kVertexSkinned) != (first.vertexFlags & kVertexSkinned)) fail("some of the meshes are skinned, and some are not");
		nodeBoneLimit = (std::max)(nodeBoneLimit, mesh.nodeBoneLimit);

		// A forked mesh's shadow records are the tail of its groups. The traversal hierarchy makes them again.
		uint32_t groupCount = static_cast<uint32_t>(mesh.groups.size());
		while (groupCount != 0u && (mesh.groups[groupCount - 1u].flags & CLOD_GROUP_FLAG_BRANCH_SHADOW) != 0u) --groupCount;
		const uint32_t groupBase = static_cast<uint32_t>(state.groups.size());
		if (static_cast<uint64_t>(groupBase) + groupCount > clod_detail::kMaxTriangleRefinedGroup) fail("the meshes have more groups than a cluster can name");
		std::vector<std::vector<std::byte>> pages = meshes[slot]->cacheBuildData.meshPageBlobs;
		for (std::vector<std::byte>& page : pages) {
			if (slot != 0u && !page.empty()) clod_detail::SetPageMaterialSlot(page, slot);
		}
		(void)CopyGroups(state, tables, mesh, pages, groupCount, "a mesh to join");

		state.forkVoxelBounds.resize(state.groups.size());
		state.forkHasVoxelBounds.resize(state.groups.size(), 0u);
		const int32_t firstMetadata = static_cast<int32_t>(state.voxelGroupMapping.packedGroupMetadata.size());
		const uint32_t firstCube = static_cast<uint32_t>(state.voxelGroupMapping.packedCubeRecords.size());
		for (uint32_t g = 0; g < groupCount; ++g) {
			ClusterLODGroup& group = state.groups[groupBase + g];
			if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) != 0u) group.flags |= slot << CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT;
			if (group.branchGroupId >= 0) {
				const clodBounds& voxelBounds = mesh.groups[static_cast<uint32_t>(mesh.groups[g].branchGroupId)].bounds;
				if (std::memcmp(&voxelBounds, &group.bounds, sizeof(clodBounds)) != 0) {
					state.forkVoxelBounds[groupBase + g] = voxelBounds;
					state.forkHasVoxelBounds[groupBase + g] = 1u;
				}
				group.branchGroupId = -1;
			}
			// The bones of its cubes, for the nodes' bone sets.
			const int32_t metadata = g < voxels.groupToPackedMetadataIndex.size() ? voxels.groupToPackedMetadataIndex[g] : -1;
			state.voxelGroupMapping.groupToPackedMetadataIndex.push_back(metadata < 0 ? -1 : metadata + firstMetadata);
		}
		for (VoxelGroupPackedMetadata metadata : voxels.packedGroupMetadata) {
			metadata.firstCube += firstCube;
			state.voxelGroupMapping.packedGroupMetadata.push_back(metadata);
		}
		state.voxelGroupMapping.packedCubeRecords.insert(state.voxelGroupMapping.packedCubeRecords.end(), voxels.packedCubeRecords.begin(), voxels.packedCubeRecords.end());

		// The groups' error channels are only in the nodes.
		state.errorChannels.resize(state.groups.size());
		for (const ClusterLODNode& node : mesh.nodes) {
			if (node.range.kind == CLOD_NODE_INTERNAL || node.range.ownerGroupId >= groupCount) continue;
			channels = channels && (node.traversalMetric.channelFlags & CLOD_NODE_CHANNELS_PRESENT) != 0u;
			state.errorChannels[groupBase + node.range.ownerGroupId] = { node.traversalMetric.maxMeasuredGeometricError, node.traversalMetric.maxAppearanceError };
		}
	}
	state.traversalGroupMask.clear(); // every group
	if (!channels) state.errorChannels.clear();
	if (std::ranges::none_of(state.forkHasVoxelBounds, [](uint8_t has) { return has != 0u; })) {
		state.forkVoxelBounds.clear();
		state.forkHasVoxelBounds.clear();
	}
	clod_detail::BuildClusterLODTraversalHierarchy(state, ClusterLODMergeSettings{}.traversalNodeWidth);
	state.maxTraversalDepth = clod_detail::ComputeCLodTraversalDepth(state.nodes, state.topNode);

	ClusterLODPrebuildArtifacts out{};
	ClusterLODPrebuiltData& data = out.prebuiltData;
	clod_detail::BuildNodeSkinningSidecar(state, nodeBoneLimit, data.nodeSkinningInfos, data.nodeBoneIndices);
	// The copied pages are all that is left to read.
	state.voxelGroupMapping = {};
	state.voxelGroupMapping.groupToPayloadIndex.resize(state.groups.size(), -1);
	state.voxelGroupMapping.groupToPackedMetadataIndex.resize(state.groups.size(), -1);
	clod_detail::FinalizeMeshWidePagePacking(state, out.cacheBuildData.meshPageBlobs, data.groupPageReferences, data.groupPageReferenceOffsets,
		data.trianglePageCount, data.voxelPageBase, data.voxelPageCount);

	// Each page has its own streams: a material may need fewer.
	for (const ClusterLODPrebuildArtifacts* mesh : meshes) {
		data.vertexFlags |= mesh->prebuiltData.vertexFlags;
		data.vertexByteSize = (std::max)(data.vertexByteSize, mesh->prebuiltData.vertexByteSize);
		data.skinningVertexByteSize = (std::max)(data.skinningVertexByteSize, mesh->prebuiltData.skinningVertexByteSize);
	}
	data.materialSlotCount = static_cast<uint32_t>(meshes.size());
	data.nodeBoneLimit = nodeBoneLimit;
	data.objectBoundingSphere = clod_detail::BuildObjectBoundingSphereFromTopNode(state.nodes, state.topNode);
	data.groups = std::move(state.groups);
	data.segments = std::move(state.segments);
	data.segmentBounds = std::move(state.segmentBounds);
	data.groupChunks = std::move(state.groupChunks);
	data.nodes = std::move(state.nodes);
	data.maxDepth = state.maxDepth;
	data.maxTraversalDepth = state.maxTraversalDepth;
	data.uvRemapClusters = state.uvRemapClustersWritten;
	data.uvRemapBytes = state.uvRemapBytesWritten;
	data.normalSpreadClusters = state.normalSpreadClustersWritten;
	data.normalSpreadBytes = state.normalSpreadBytesWritten;
	clod_detail::AssignSingleRootPartRecord(data, state.topNode);
	out.cacheBuildData.groupPageBlobs = std::move(state.groupPageBlobs);
	out.cacheBuildData.voxelGroupMapping = std::move(state.voxelGroupMapping);
	std::string reason;
	if (!ValidateClusterLODPageRepresentations(data, &out.cacheBuildData.meshPageBlobs, &reason)) fail("page validation failed: " + reason);
	return out;
}

} // namespace org::clod
