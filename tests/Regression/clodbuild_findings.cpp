// Review 2026-12-26, area clodbuild: one check per functional finding (build/handoff_2026-12-26_review/agents/clodbuild.md).
//
//   clodbuild_findings <finding>
//
// Every check runs a control that works today first. Exit code: 0 pass, 1 the bug is there, 2 a control or the setup failed.
// CPU only. Without a task runner installed, CLod's loops run on the calling thread, so nothing here depends on a scheduler.

#include <ORGClusterLOD/CLodBuildHost.h>
#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodCacheStore.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodSourceTypes.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/CachePaths.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>
#include <ORGClusterLOD/ClusterLODMergedMesh.h>
#include <ORGClusterLOD/ClusterLODPiecewiseBuild.h>
#include <ORGClusterLOD/CLodMeshAsset.h>
#include <ORGClusterLOD/CLodPartView.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/SGGX.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include <DirectXMath.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace org::clod;
using DirectX::XMFLOAT2;
using DirectX::XMFLOAT3;
using DirectX::XMFLOAT4;

constexpr int kPass = 0;
constexpr int kBug = 1;
constexpr int kBroken = 2;

fs::path g_root;

int Broken(const char* what)
{
	std::printf("CONTROL FAILED: %s\n", what);
	return kBroken;
}

struct SourceMesh {
	std::vector<std::byte> vertices;
	std::vector<uint32_t> indices;
	uint32_t flags = 0;
	uint32_t stride = 0;
};

// A (columns x rows) quad grid. position(u, v) gives the point, uv(u, v) the texture coordinate; normals are +z.
SourceMesh MakeGrid(uint32_t columns, uint32_t rows, uint32_t flags, const std::function<XMFLOAT3(float, float)>& position,
	const std::function<XMFLOAT2(float, float)>& uv)
{
	SourceMesh mesh;
	mesh.flags = flags;
	mesh.stride = VertexLayout::VertexSize(flags);
	for (uint32_t row = 0; row <= rows; ++row) {
		for (uint32_t column = 0; column <= columns; ++column) {
			const float u = static_cast<float>(column) / static_cast<float>(columns);
			const float v = static_cast<float>(row) / static_cast<float>(rows);
			const size_t offset = mesh.vertices.size();
			mesh.vertices.resize(offset + mesh.stride);
			std::byte* vertex = mesh.vertices.data() + offset;
			const XMFLOAT3 p = position(u, v);
			const XMFLOAT3 n{ 0.0f, 0.0f, 1.0f };
			std::memcpy(vertex + VertexLayout::PositionOffset, &p, sizeof(p));
			std::memcpy(vertex + VertexLayout::NormalOffset, &n, sizeof(n));
			if ((flags & kVertexTangents) != 0u) {
				const XMFLOAT4 t{ 1.0f, 0.0f, 0.0f, 1.0f };
				std::memcpy(vertex + VertexLayout::TangentOffset(flags), &t, sizeof(t));
			}
			if ((flags & kVertexTexcoords) != 0u) {
				const XMFLOAT2 t = uv(u, v);
				std::memcpy(vertex + VertexLayout::TexcoordOffset(flags), &t, sizeof(t));
			}
		}
	}
	const uint32_t rowStride = columns + 1u;
	for (uint32_t row = 0; row < rows; ++row) {
		for (uint32_t column = 0; column < columns; ++column) {
			const uint32_t a = row * rowStride + column, b = a + 1u, c = a + rowStride, d = c + 1u;
			mesh.indices.insert(mesh.indices.end(), { a, b, d, a, d, c });
		}
	}
	return mesh;
}

XMFLOAT3 Bumpy(float u, float v)
{
	return { u, v, 0.08f * std::sin(u * 17.0f) * std::cos(v * 13.0f) + 0.02f * std::sin(u * 51.0f + v * 43.0f) };
}

XMFLOAT2 PlainUv(float u, float v) { return { u, v }; }

ClusterLODPrebuildArtifacts Build(const SourceMesh& mesh, const ClusterLODBuilderSettings& settings, const std::vector<AttributeSetData>& sets = {})
{
	return BuildClusterLODArtifactsFromGeometry(mesh.vertices, mesh.stride, nullptr, 0u, mesh.indices, sets, mesh.flags, settings);
}

SourceMesh SmallSheet() { return MakeGrid(48u, 48u, kVertexNormals, Bumpy, PlainUv); }

XMFLOAT3 Transform(const ClusterLODAssemblyTransform& t, XMFLOAT3 p)
{
	return { t.row0.x * p.x + t.row0.y * p.y + t.row0.z * p.z + t.row0.w, t.row1.x * p.x + t.row1.y * p.y + t.row1.z * p.z + t.row1.w,
		t.row2.x * p.x + t.row2.y * p.y + t.row2.z * p.z + t.row2.w };
}

float Distance(XMFLOAT3 p, XMFLOAT4 sphere)
{
	const float x = p.x - sphere.x, y = p.y - sphere.y, z = p.z - sphere.z;
	return std::sqrt(x * x + y * y + z * z);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// assembly-bounds: an assembly's bounding sphere holds every vertex of every instance (what the runtime culls by). The reference is
// the source's own vertices under the instance transform.
int AssemblyBounds()
{
	// A ribbon along local x, 2 long and 0.02 wide.
	const SourceMesh ribbon = MakeGrid(
		64u, 1u, kVertexNormals, [](float u, float v) { return XMFLOAT3{ 2.0f * u - 1.0f, 0.02f * (v - 0.5f), 0.0f }; }, PlainUv);
	const ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
	const ClusterLODPrebuildArtifacts part = Build(ribbon, settings);
	const float partRadius = part.prebuiltData.objectBoundingSphere.sphere.w;
	if (!(partRadius >= 0.99f && partRadius < 1.2f)) {
		std::printf("part radius %g\n", partRadius);
		return Broken("the ribbon's own sphere has radius 1");
	}
	const CLodCacheLoader::MeshCacheIdentity identity{ "clodbuild", "/ribbon", "", false };
	ClusterLODPrebuiltData saved;
	if (!CLodCacheLoader::SavePrebuiltLocked(identity, part.prebuiltData, part.cacheBuildData.AsPayload(), &saved)) return Broken("the part is saved");
	const ClusterLODCacheSource& source = saved.cacheSource;
	const std::array parts{ ClusterLODExternalPart{
		.sourceIdentifier = source.sourceIdentifier, .primPath = source.primPath, .subsetName = source.subsetName, .buildConfigHash = source.buildConfigHash } };

	// How far the farthest instanced vertex lies outside the assembly's sphere (<= 0: inside).
	const auto outside = [&](const ClusterLODAssemblyTransform& transform, XMFLOAT4& sphere) {
		std::vector<ClusterLODAssemblyInstanceSpec> instances(1);
		instances[0].transform = transform;
		const ClusterLODPrebuildArtifacts assembly = BuildClusterLODAssembly(parts, instances);
		sphere = assembly.prebuiltData.objectBoundingSphere.sphere;
		float worst = -1.0e30f;
		for (size_t offset = 0; offset < ribbon.vertices.size(); offset += ribbon.stride) {
			XMFLOAT3 p{};
			std::memcpy(&p, ribbon.vertices.data() + offset, sizeof(p));
			worst = (std::max)(worst, Distance(Transform(transform, p), sphere) - sphere.w);
		}
		return worst;
	};

	const float c = std::sqrt(0.5f);
	ClusterLODAssemblyTransform scaled{}; // scale (10, 1, 1), no rotation
	scaled.row0 = { 10.0f, 0.0f, 0.0f, 3.0f };
	ClusterLODAssemblyTransform turned{}; // scale 10 on every axis, then 45 degrees about z
	turned.row0 = { 10.0f * c, -10.0f * c, 0.0f, 3.0f };
	turned.row1 = { 10.0f * c, 10.0f * c, 0.0f, 0.0f };
	turned.row2 = { 0.0f, 0.0f, 10.0f, 0.0f };
	XMFLOAT4 sphere{};
	if (outside(scaled, sphere) > 0.05f) return Broken("a non-uniform scale without rotation is inside the sphere");
	if (outside(turned, sphere) > 0.05f) return Broken("a uniform scale with rotation is inside the sphere");
	std::printf("CONTROL ok\n");

	ClusterLODAssemblyTransform both{}; // scale (10, 1, 1), then 45 degrees about z: column vectors, p' = R S p
	both.row0 = { 10.0f * c, -c, 0.0f, 3.0f };
	both.row1 = { 10.0f * c, c, 0.0f, 0.0f };
	const float worst = outside(both, sphere);
	if (worst > 0.05f) {
		std::printf("BUG assembly-bounds: expected every vertex inside the assembly's sphere (radius >= 10), got radius %g with a vertex %g outside\n",
			sphere.w, worst);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// tangent-uv: the simplifier's tangents come from the texture coordinates, so an authored tangent stream beside the same positions,
// normals and texture coordinates does not change the hierarchy (the authored tangents are only stored in the pages).
int TangentUv()
{
	const auto swirl = [](float u, float v) {
		return XMFLOAT2{ u + 0.35f * std::sin(9.0f * v), v + 0.35f * std::sin(7.0f * u) };
	};
	ClusterLODBuilderSettings settings = GetDefaultBuilderSettings();
	settings.voxelFork = ClusterLODVoxelForkMode::Off;
	settings.simplifyUpdate = false; // the path that reads only the attribute stream under test
	settings.simplifyTopology = false;
	settings.simplifyOptimal = false;
	settings.sloppyLastResortFit = false;
	settings.lodErrorChannels = false;
	settings.simplifyTangentWeight = 0.5f; // the default 0.01 makes the same mistake with a smaller effect
	const auto errors = [&](const SourceMesh& mesh) {
		std::vector<float> result;
		for (const ClusterLODGroup& group : Build(mesh, settings).prebuiltData.groups) result.push_back(group.bounds.error);
		return result;
	};
	constexpr uint32_t kPlain = kVertexNormals | kVertexTexcoords;
	const std::vector<float> plain = errors(MakeGrid(48u, 48u, kPlain, Bumpy, swirl));
	if (plain.size() < 3u) return Broken("the sheet has several groups");
	if (plain != errors(MakeGrid(48u, 48u, kPlain, Bumpy, swirl))) return Broken("a build repeats exactly");
	// What the builder reads instead: the authored tangent's xy, (1, 0) at every vertex.
	const std::vector<float> constantUv = errors(MakeGrid(48u, 48u, kPlain, Bumpy, [](float, float) { return XMFLOAT2{ 1.0f, 0.0f }; }));
	if (plain == constantUv) return Broken("other texture coordinates give other errors");
	std::printf("CONTROL ok\n");

	const std::vector<float> withTangents = errors(MakeGrid(48u, 48u, kPlain | kVertexTangents, Bumpy, swirl));
	if (withTangents != plain) {
		std::printf("BUG tangent-uv: expected the group errors of the mesh without a tangent stream (%zu groups), got others (%zu groups); "
					"equal to a build whose texture coordinates are the tangents' xy: %s\n",
			plain.size(), withTangents.size(), withTangents == constantUv ? "yes" : "no");
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// corrupt-replaced: metadata that does not load is a miss, and a rebuild's save replaces it.
int CorruptReplaced()
{
	const ClusterLODPrebuildArtifacts built = Build(SmallSheet(), GetDefaultBuilderSettings());
	const uint64_t hash = CLodCache::ComputeBuildConfigHash("clodbuild.source");
	const CLodCache::CacheKey good{ "clodbuild.source", "/good", "s" };
	const CLodCache::CacheKey bad{ "clodbuild.source", "/bad", "s" };
	if (!CLodCache::Save(good, hash, built.prebuiltData, built.cacheBuildData.AsPayload()) || !CLodCache::TryLoad(good, hash)) {
		return Broken("an entry saves and loads");
	}
	std::printf("CONTROL ok\n");

	// Half of a real metadata file: what a disk error, a full disk or a partial copy of a cache leaves.
	std::ifstream in(fs::path(CLodCache::BuildCacheLookup(good, hash).metadataPath), std::ios::binary);
	const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	const fs::path path = CLodCache::BuildCacheLookup(bad, hash).metadataPath;
	fs::create_directories(path.parent_path());
	{
		std::ofstream out(path, std::ios::binary | std::ios::trunc);
		out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2u));
		if (bytes.size() < 64u || !out.good()) return Broken("the truncated file was written");
	}
	if (CLodCache::TryLoad(bad, hash)) return Broken("a truncated entry is a miss");
	const bool saved = CLodCache::Save(bad, hash, built.prebuiltData, built.cacheBuildData.AsPayload());
	const bool loads = CLodCache::TryLoad(bad, hash).has_value();
	if (!saved || !loads) {
		std::printf("BUG corrupt-replaced: expected the save to replace the unreadable entry and load, got saved=%d loads=%d\n", saved, loads);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// stale-skeleton: once an entry was evicted for its skeleton, saving it again writes its files.
bool g_skeletonValid = true;
bool ValidateSkeleton(const SkeletonReference&, std::string* error)
{
	if (!g_skeletonValid && error != nullptr) *error = "missing";
	return g_skeletonValid;
}

int StaleSkeleton()
{
	SetSkeletonReferenceValidator(&ValidateSkeleton);
	ClusterLODPrebuildArtifacts built = Build(SmallSheet(), GetDefaultBuilderSettings());
	built.prebuiltData.skeletonSlots.resize(1u);
	built.prebuiltData.skeletonSlots[0].skeleton.id.digest[0] = 1u;
	built.prebuiltData.skeletonSlots[0].skeleton.jointCount = 1u;
	CLodCacheLoader::MeshCacheIdentity identity;
	identity.sourceIdentifier = "clodbuild.source";
	identity.primPath = "/skeleton";
	if (!CLodCacheLoader::SavePrebuiltLocked(identity, built.prebuiltData, built.cacheBuildData.AsPayload())) return Broken("the entry saves");
	const auto first = CLodCacheLoader::TryLoadPrebuilt(identity);
	if (!first) return Broken("the entry loads");
	const fs::path container = CLodCache::ResolveContainerPath(first->cacheSource);
	if (!fs::exists(container)) return Broken("the entry has a container");
	g_skeletonValid = false; // its skeleton artifact was deleted
	if (CLodCacheLoader::TryLoadPrebuilt(identity) || fs::exists(container)) return Broken("an entry with an invalid skeleton is evicted");
	std::printf("CONTROL ok\n");

	// The importer rebuilds: it writes the skeleton first (USDAssetAssembly.cpp), then the assembly.
	g_skeletonValid = true;
	const bool saved = CLodCacheLoader::SavePrebuiltLocked(identity, built.prebuiltData, built.cacheBuildData.AsPayload());
	const bool exists = fs::exists(container);
	if (!saved || !exists) {
		std::printf("BUG stale-skeleton: expected the save to write the pages again, got saved=%d container on disk=%d\n", saved, exists);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// corrupt-count: OpenMetadataFile reports a damaged file as Corrupt (CLodCache.h, OpenMetadataStatus); it does not throw.
int CorruptCount()
{
	const ClusterLODPrebuildArtifacts built = Build(SmallSheet(), GetDefaultBuilderSettings());
	const uint64_t hash = CLodCache::ComputeBuildConfigHash("clodbuild.source");
	const CLodCache::CacheKey key{ "clodbuild.source", "/count", "s" };
	if (!CLodCache::Save(key, hash, built.prebuiltData, built.cacheBuildData.AsPayload())) return Broken("the entry saves");
	std::ifstream in(fs::path(CLodCache::BuildCacheLookup(key, hash).metadataPath), std::ios::binary);
	std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
	// File prefix (magic, version, u64 size), then the blob: u32 schema, u64 build hash, u64 group count.
	constexpr size_t kGroupCountOffset = 16u + 4u + 8u;
	uint64_t count = 0;
	if (bytes.size() < kGroupCountOffset + sizeof(count)) return Broken("the file has a group count");
	std::memcpy(&count, bytes.data() + kGroupCountOffset, sizeof(count));
	if (count != built.prebuiltData.groups.size()) return Broken("the group count is where this test expects it");

	const fs::path copy = g_root / "copy.clodmeta";
	const auto open = [&](uint64_t groupCount) {
		std::memcpy(bytes.data() + kGroupCountOffset, &groupCount, sizeof(groupCount));
		{
			std::ofstream out(copy, std::ios::binary | std::ios::trunc);
			out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
		}
		return CLodCache::OpenMetadataFile(copy).status;
	};
	if (open(count) != CLodCache::OpenMetadataStatus::Ok) return Broken("an unchanged copy opens");
	if (open(count + (uint64_t{ 1 } << 32u)) != CLodCache::OpenMetadataStatus::Corrupt) return Broken("a count past the file is Corrupt");
	std::printf("CONTROL ok\n");

	try {
		const CLodCache::OpenMetadataStatus status = open(uint64_t{ 1 } << 63u); // times the record size: 0 modulo 2^64
		if (status == CLodCache::OpenMetadataStatus::Corrupt) return kPass;
		std::printf("BUG corrupt-count: expected Corrupt, got status %d\n", static_cast<int>(status));
	} catch (const std::exception& error) {
		std::printf("BUG corrupt-count: expected Corrupt, got an exception: %s\n", error.what());
	}
	return kBug;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// merge-cutout: a merged node's voxels are made from what each palette slot's material lets through, read at the UV set it names. The set
// 1 of these cards is u + 0.5, so the material of slot 1, which lets the same half of the texture through, shows the other half of them.
int MergeCutout()
{
	constexpr uint32_t kCards = 300;
	const auto cards = [](uint16_t slot) {
		ClusterLODMergeGeometry made;
		made.moreUvSets = 1u;
		made.error = 0.01f;
		uint32_t state = 7u + slot;
		const auto random = [&] {
			state = state * 1664525u + 1013904223u;
			return static_cast<float>(state >> 16u) / 65535.0f * 2.0f - 1.0f;
		};
		for (uint32_t card = 0; card < kCards; ++card) {
			const DirectX::XMVECTOR centre = DirectX::XMVectorSet(random(), random(), random(), 0.0f);
			const DirectX::XMVECTOR u = DirectX::XMVector3Normalize(DirectX::XMVectorSet(random(), random(), random() + 0.01f, 0.0f));
			const DirectX::XMVECTOR n = DirectX::XMVector3Normalize(DirectX::XMVector3Cross(u, DirectX::XMVectorSet(random(), random() + 0.01f, random(), 0.0f)));
			const DirectX::XMVECTOR v = DirectX::XMVector3Cross(n, u);
			const uint32_t base = card * 4u;
			for (const auto& [a, b] : { std::pair{ 0.0f, 0.0f }, std::pair{ 1.0f, 0.0f }, std::pair{ 1.0f, 1.0f }, std::pair{ 0.0f, 1.0f } }) {
				XMFLOAT3 position, normal;
				DirectX::XMStoreFloat3(&position, DirectX::XMVectorAdd(centre, DirectX::XMVectorAdd(DirectX::XMVectorScale(u, (a - 0.5f) * 0.5f), DirectX::XMVectorScale(v, (b - 0.5f) * 0.5f))));
				DirectX::XMStoreFloat3(&normal, n);
				made.positions.push_back(position);
				made.normals.push_back(normal);
				made.uvs.push_back({ a, b });
				made.moreUvs.push_back({ a + 0.5f, b });
			}
			made.indices.insert(made.indices.end(), { base, base + 1u, base + 2u, base, base + 2u, base + 3u });
		}
		return made;
	};
	const std::vector<ClusterLODMergeGeometry> geometries{ cards(0), cards(1) };
	std::vector<ClusterLODMergeItem> items(16);
	for (uint32_t i = 0; i < items.size(); ++i) {
		items[i].geometry = items[i].voxelGeometry = items[i].materialBase = i % 2u;
		items[i].partLodSphere = { 0.0f, 0.0f, 0.0f, 2.1f };
		DirectX::XMStoreFloat4x4(&items[i].partToHierarchy, DirectX::XMMatrixTranslation(2.5f * static_cast<float>(i % 4u), 2.5f * static_cast<float>(i / 4u), 0.0f));
	}
	const auto rightHalf = [](const VoxelCoverageHit& hit) { return VoxelCoverageMaterialSample{ .accepted = hit.uv.x - std::floor(hit.uv.x) >= 0.5f }; };
	const std::array coverage{ VoxelCoverageMaterial{ rightHalf, 0u, "right" }, VoxelCoverageMaterial{ rightHalf, 1u, "left" } };

	// Of each slot, the cells of the merged nodes, those whose own texture coordinate is in the half that is cut out, and their cover.
	struct Cells {
		std::array<uint32_t, 2> all{}, hidden{};
		std::array<double, 2> cover{};
	};
	const auto build = [&](std::span<const VoxelCoverageMaterial> slots) {
		ClusterLODMergeSettings settings;
		settings.materialSlotCount = 2u;
		settings.slotCoverage = slots;
		const ClusterLODPrebuildArtifacts built = BuildClusterLODMergeHierarchy(geometries, items, settings);
		Cells cells;
		const CLodPartView view(built.prebuiltData);
		for (uint32_t g = 0; g < built.prebuiltData.groups.size(); ++g) {
			const ClusterLODGroup& group = built.prebuiltData.groups[g];
			if ((group.flags & CLOD_GROUP_FLAG_IS_VOXEL) == 0u) continue;
			const uint32_t slot = group.flags >> CLOD_GROUP_VOXEL_MATERIAL_SLOT_SHIFT;
			for (uint32_t s = 0; s < group.segmentCount; ++s) {
				const ClusterLODGroupSegment& segment = built.prebuiltData.segments[group.firstSegment + s];
				uint32_t meshPage = 0;
				CLodCache::VoxelPage page;
				if (!CLodCache::ResolveSegmentMeshPage(view, g, segment, meshPage) || !CLodCache::VoxelPage::Parse(built.cacheBuildData.meshPageBlobs[meshPage], page)) continue;
				for (uint32_t c = 0; c < segment.meshletCount; ++c) {
					const CLodVoxelClusterRecord cluster = page.Cluster(segment.firstMeshletInPage + c);
					for (uint32_t k = 0; k < cluster.cubeCount; ++k) {
						const CLodVoxelCubeRecord cube = page.Cube(cluster.firstCube + k);
						const uint32_t occupied = static_cast<uint32_t>(std::popcount(cube.occupancyMask));
						for (uint32_t a = 0; a < occupied; ++a) {
							const CLodVoxelAttributeSample cell = page.Attribute(cube.firstAttribute + a);
							++cells.all[slot];
							cells.hidden[slot] += (cell.uv.x < 0.5f) == (slot == 0u) ? 1u : 0u;
							cells.cover[slot] += cell.opacity * cluster.aabbMinAndVoxelWidth.w * cluster.aabbMinAndVoxelWidth.w;
						}
					}
				}
			}
		}
		return cells;
	};
	const Cells whole = build({});
	for (uint32_t slot = 0; slot < 2u; ++slot) {
		if (whole.all[slot] < 100u || whole.hidden[slot] * 4u < whole.all[slot]) return Broken("whole cards have cells in both halves of the texture");
	}
	std::printf("CONTROL ok\n");
	const Cells cut = build(coverage);
	for (uint32_t slot = 0; slot < 2u; ++slot) {
		std::printf("slot %u: cells %u -> %u, hidden %u -> %u, cover %.2f -> %.2f\n", slot, whole.all[slot], cut.all[slot], whole.hidden[slot], cut.hidden[slot], whole.cover[slot], cut.cover[slot]);
		if (cut.all[slot] == 0u || cut.hidden[slot] != 0u || cut.cover[slot] > 0.75 * whole.cover[slot]) {
			std::printf("BUG merge-cutout: expected cells in the half that slot %u's material draws alone, with about half the cover\n", slot);
			return kBug;
		}
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// merge-thinned: a merged node with more source triangles than ClusterLODMergeSettings::nodeVoxelSourceTriangles voxelizes simplified surfaces
// and a share of the leaves, grown to the same area. Its voxels cover what those of all triangles cover, for every bone and material,
// and what a material cuts out stays hidden, whichever UV set it reads. Leaves are smaller than a voxel; surfaces, flat and closed, are wider.
// The builder keeps one cell for each voxel width squared of cover, so cells count what is covered. Surfaces keep the way they face, also
// next to hard edges (boxes).
struct ThinnedNode {
	uint32_t nodes = 0;
	float width = 0.0f;
	// By material slot and bone name. A place that several draw counts once, divided between them: in a node one of them draws it, but two nodes may overlap,
	// and how many do differs with how a width is divided into nodes.
	std::map<std::pair<uint32_t, uint32_t>, double> cells;
	std::map<std::array<uint32_t, 3>, std::vector<std::pair<uint32_t, uint32_t>>> drawnBy; // by place
	uint32_t strays = 0; // with no source triangle near
	uint32_t hidden = 0; // with a texture coordinate that is cut out
	std::map<std::array<uint32_t, 4>, std::array<float, 3>> facing; // by material slot and place: the share of the normals along x, y and z
};

enum class ThinnedShape { Leaves, Surfaces, Boxes };

int MergeThinned(bool cutout, ThinnedShape shape)
{
	const bool surfaces = shape != ThinnedShape::Leaves;
	constexpr uint32_t kClumps = 60, kLeaves = 400, kItems = 8;
	// Clumps of leaves far smaller than a voxel; the even clumps follow the first of the geometry's two bones, the others the second.
	// Surfaces instead: squares and spheres of as many triangles, half of each following either bone.
	const auto foliage = [shape](uint32_t seed) {
		ClusterLODMergeGeometry made;
		made.error = 0.1f;
		made.moreUvSets = 1u;
		std::mt19937 state(seed);
		const auto random = [&] { return static_cast<float>(state() >> 8u) * 0x1p-23f - 1.0f; }; // -1 to 1
		const auto somewhere = [&] { const float x = random(), y = random(), z = random(); return DirectX::XMVectorSet(x, y, z, 0.0f); };
		for (uint32_t clump = 0; clump < kClumps; ++clump) {
			const DirectX::XMVECTOR middle = somewhere();
			if (shape == ThinnedShape::Boxes) { // the sides share places and texture coordinates at their edges, and nothing else
				constexpr uint32_t kSide = 8;
				for (uint32_t side = 0; side < 6u; ++side) {
					const uint32_t base = static_cast<uint32_t>(made.positions.size());
					for (uint32_t i = 0; i < (kSide + 1u) * (kSide + 1u); ++i) {
						const float out = side % 2u == 0u ? 1.0f : -1.0f;
						const float at[3]{ out, 2.0f * static_cast<float>(i % (kSide + 1u)) / kSide - 1.0f, out * (2.0f * static_cast<float>(i / (kSide + 1u)) / kSide - 1.0f) };
						float place[3]{}, normal[3]{};
						for (uint32_t k = 0; k < 3u; ++k) place[(side / 2u + k) % 3u] = 0.4f * at[k];
						normal[side / 2u] = out;
						DirectX::XMStoreFloat3(&made.positions.emplace_back(), DirectX::XMVectorAdd(middle, DirectX::XMVectorSet(place[0], place[1], place[2], 0.0f)));
						made.normals.push_back({ normal[0], normal[1], normal[2] });
						made.uvs.push_back({ 0.75f, 0.5f });
						made.moreUvs.push_back({ 0.25f, 0.5f });
						ClusterLODMergeInfluences& of = made.influences.emplace_back();
						of.joints[0] = clump % 2u;
						of.weights[0] = 1.0f;
					}
					for (uint32_t i = 0; i < kSide * kSide; ++i) {
						const uint32_t corner = base + i / kSide * (kSide + 1u) + i % kSide;
						made.indices.insert(made.indices.end(), { corner, corner + 1u, corner + kSide + 2u, corner, corner + kSide + 2u, corner + kSide + 1u });
					}
				}
				continue;
			}
			if (shape == ThinnedShape::Surfaces) {
				constexpr uint32_t kSide = 20;
				static_assert(kSide * kSide == kLeaves);
				const DirectX::XMVECTOR u = DirectX::XMVector3Normalize(somewhere()), n = DirectX::XMVector3Normalize(DirectX::XMVector3Cross(u, somewhere()));
				const DirectX::XMVECTOR v = DirectX::XMVector3Cross(n, u);
				const uint32_t base = static_cast<uint32_t>(made.positions.size());
				for (uint32_t i = 0; i < (kSide + 1u) * (kSide + 1u); ++i) {
					const float a = static_cast<float>(i % (kSide + 1u)) / kSide, b = static_cast<float>(i / (kSide + 1u)) / kSide;
					DirectX::XMVECTOR normal = n, place = DirectX::XMVectorAdd(DirectX::XMVectorScale(u, (a - 0.5f) * 0.5f), DirectX::XMVectorScale(v, (b - 0.5f) * 0.5f));
					if (clump % 2u != 0u) {
						const float round = DirectX::XM_2PI * a, up = DirectX::XM_PI * b;
						normal = DirectX::XMVectorAdd(DirectX::XMVectorScale(n, -std::cos(up)),
							DirectX::XMVectorScale(DirectX::XMVectorAdd(DirectX::XMVectorScale(u, std::cos(round)), DirectX::XMVectorScale(v, std::sin(round))), std::sin(up)));
						place = DirectX::XMVectorScale(normal, 0.25f);
					}
					DirectX::XMStoreFloat3(&made.positions.emplace_back(), DirectX::XMVectorAdd(middle, place));
					DirectX::XMStoreFloat3(&made.normals.emplace_back(), normal);
					made.uvs.push_back({ a, b });
					made.moreUvs.push_back({ a + 0.5f, b });
					ClusterLODMergeInfluences& of = made.influences.emplace_back();
					of.joints[0] = b < 0.5f ? 0u : 1u;
					of.weights[0] = 1.0f;
				}
				for (uint32_t i = 0; i < kSide * kSide; ++i) {
					const uint32_t at = base + i / kSide * (kSide + 1u) + i % kSide;
					made.indices.insert(made.indices.end(), { at, at + 1u, at + kSide + 2u, at, at + kSide + 2u, at + kSide + 1u });
				}
				continue;
			}
			for (uint32_t leaf = 0; leaf < kLeaves; ++leaf) {
				const DirectX::XMVECTOR centre = DirectX::XMVectorAdd(middle, DirectX::XMVectorScale(somewhere(), 0.2f));
				const DirectX::XMVECTOR u = DirectX::XMVector3Normalize(somewhere()), n = DirectX::XMVector3Normalize(DirectX::XMVector3Cross(u, somewhere()));
				const DirectX::XMVECTOR v = DirectX::XMVector3Cross(n, u);
				const uint32_t base = static_cast<uint32_t>(made.positions.size());
				for (const auto& [a, b] : { std::pair{ 0.0f, 0.0f }, std::pair{ 1.0f, 0.0f }, std::pair{ 1.0f, 1.0f }, std::pair{ 0.0f, 1.0f } }) {
					DirectX::XMStoreFloat3(&made.positions.emplace_back(), DirectX::XMVectorAdd(centre, DirectX::XMVectorAdd(DirectX::XMVectorScale(u, (a - 0.5f) * 0.02f), DirectX::XMVectorScale(v, (b - 0.5f) * 0.02f))));
					DirectX::XMStoreFloat3(&made.normals.emplace_back(), n);
					made.uvs.push_back({ a, b });
					made.moreUvs.push_back({ a + 0.5f, b });
					ClusterLODMergeInfluences& of = made.influences.emplace_back();
					of.joints[0] = clump % 2u;
					of.weights[0] = 1.0f;
				}
				made.indices.insert(made.indices.end(), { base, base + 1u, base + 2u, base, base + 2u, base + 3u });
			}
		}
		return made;
	};
	const std::vector<ClusterLODMergeGeometry> geometries{ foliage(7u), foliage(8u) };
	// Two skeletons of four items each: a root, and two joints for each item.
	std::vector<ClusterLODMergeItem> items(kItems);
	std::array<std::vector<ClusterLODMergeJoint>, 2> joints{ std::vector<ClusterLODMergeJoint>(1u), std::vector<ClusterLODMergeJoint>(1u) };
	std::vector<std::array<uint32_t, 2>> bones(kItems);
	std::set<std::pair<uint32_t, uint32_t>> expected; // material slot and bone name
	for (uint32_t i = 0; i < kItems; ++i) {
		const uint32_t skeleton = i / 4u;
		const XMFLOAT3 at{ 1.5f * static_cast<float>(i % 4u), 3.0f * static_cast<float>(skeleton), 0.0f };
		items[i].geometry = items[i].voxelGeometry = items[i].materialBase = i % 2u;
		items[i].partLodSphere = { 0.0f, 0.0f, 0.0f, 2.1f };
		items[i].boneRemap = i;
		items[i].skinBase = skeleton;
		DirectX::XMStoreFloat4x4(&items[i].partToHierarchy, DirectX::XMMatrixTranslation(at.x, at.y, at.z));
		for (uint32_t& bone : bones[i]) {
			bone = static_cast<uint32_t>(joints[skeleton].size());
			joints[skeleton].push_back({ .parent = 0u, .pivot = at });
			expected.emplace(i % 2u, CLodPackJointName(bone, skeleton));
		}
	}
	const std::vector<std::span<const uint32_t>> remaps(bones.begin(), bones.end());
	const std::array<std::span<const ClusterLODMergeJoint>, 2> skeletons{ joints[0], joints[1] };

	// Both draw the right half of the texture alone. Set 1 is u + 0.5, so the second material draws the left half of the leaves.
	const auto rightHalf = [](const VoxelCoverageHit& hit) { return VoxelCoverageMaterialSample{ .accepted = hit.uv.x - std::floor(hit.uv.x) >= 0.5f }; };
	const std::array coverage{ VoxelCoverageMaterial{ rightHalf, 0u, "right" }, VoxelCoverageMaterial{ rightHalf, 1u, "left", true } };

	ClusterLODMergeStats stats{};
	const auto build = [&](uint32_t most) {
		std::vector<ThinnedNode> nodes;
		ClusterLODMergeSettings settings;
		settings.assembly = true;
		settings.materialSlotCount = 2u;
		settings.boneRemaps = remaps;
		settings.skeletons = skeletons;
		settings.nodeVoxelSourceTriangles = most;
		// The same nodes from either source, whatever they cost, with every cell on its own bone.
		settings.voxelMergeGain = 1e-3f;
		settings.voxelMergeBytes = 1e9f;
		settings.voxelBoneStray = 0.0f;
		settings.voxelCellsPerCube = 1u;
		if (cutout) settings.slotCoverage = coverage;
		settings.onNode = [&](const ClusterLODMergeNodeView& view) {
			if (!view.voxelBranch || view.voxels.size() != 2u) return; // both materials, in the order of their slots
			// All nodes of a width are one here: a limit on their source triangles also divides them. Normals are compared where both are divided the same,
			// since where two nodes overlap each has a cell with a part of the surface.
			const float width = view.voxels[0].payload->voxelWidth;
			const auto known = std::ranges::find(nodes, width, &ThinnedNode::width);
			ThinnedNode& node = known != nodes.end() ? *known : nodes.emplace_back();
			++node.nodes;
			for (uint32_t slot = 0; slot < 2u; ++slot) {
				const VoxelGroupPayload& voxels = *view.voxels[slot].payload;
				node.width = voxels.voxelWidth;
				for (const VoxelCell& cell : voxels.activeCells) {
					const auto normals = org::clod::sggx::DecodeAxialSGGX(cell.sggxAxisAndSigmas);
					const float sum = normals.xx + normals.yy + normals.zz;
					const auto onGrid = [&](float low, uint32_t index) { return static_cast<uint32_t>(std::lround(low / voxels.voxelWidth) + 4096) + index; };
					const std::array<uint32_t, 3> place{ onGrid(voxels.aabbMin.x, cell.x), onGrid(voxels.aabbMin.y, cell.y), onGrid(voxels.aabbMin.z, cell.z) };
					node.drawnBy[place].emplace_back(slot, cell.dominantBoneIndex);
					node.facing[{ slot, place[0], place[1], place[2] }] = { normals.xx / sum, normals.yy / sum, normals.zz / sum };
					// With the materials a cell keeps the coordinate of the set its material reads, where the right half is drawn; else that of the first set.
					node.hidden += (cutout ? cell.uv.x < 0.499f || cell.uv.x > 1.001f : slot == 0u ? cell.uv.x < 0.499f : cell.uv.x > 0.501f) ? 1u : 0u;
					const auto beside = [&](float at, float low, uint32_t index) { return std::fabs(at - low - (static_cast<float>(index) + 0.5f) * voxels.voxelWidth) <= voxels.voxelWidth; };
					node.strays += std::ranges::any_of(view.items.positions, [&](const XMFLOAT3& p) {
						return beside(p.x, voxels.aabbMin.x, cell.x) && beside(p.y, voxels.aabbMin.y, cell.y) && beside(p.z, voxels.aabbMin.z, cell.z);
					}) ? 0u : 1u;
				}
			}
		};
		stats = {};
		(void)BuildClusterLODMergeHierarchy(geometries, items, settings, &stats);
		for (ThinnedNode& node : nodes) {
			for (const auto& [place, by] : node.drawnBy) for (const auto& bone : by) node.cells[bone] += 1.0 / static_cast<double>(by.size());
		}
		return nodes;
	};
	const uint32_t itemTriangles = static_cast<uint32_t>(geometries[0].indices.size() / 3u);
	const std::vector<ThinnedNode> whole = build(UINT32_MAX);
	if (whole.empty() || stats.thinnedVoxelNodes != 0u) return Broken("nodes with voxels of both materials, none thinned");
	std::set<std::pair<uint32_t, uint32_t>> seen;
	for (const ThinnedNode& node : whole) {
		for (const auto& [of, cells] : node.cells) seen.insert(of);
	}
	if (seen != expected) return Broken("the voxels of all triangles name every bone, with its material");
	if ((whole[0].hidden == 0u) != cutout) return Broken("the voxels of all triangles show the cut out half only without the materials");
	std::printf("CONTROL ok\n");

	// Of the four items' triangles in a node. Leaves keep more: the limit divides nodes, and a lower one leaves only widths where a bone has too few cells.
	const std::vector<ThinnedNode> nodes = build(surfaces ? itemTriangles : itemTriangles * 8u / 10u);
	// Those of the same width, where each bone has enough cells to count.
	std::vector<ThinnedNode> of, thinned;
	for (const ThinnedNode& node : whole) {
		if (std::ranges::any_of(node.cells, [&](const auto& bone) { return bone.second < (surfaces ? 20.0 : 40.0); })) continue;
		const auto same = std::ranges::find(nodes, node.width, &ThinnedNode::width);
		if (same == nodes.end()) continue;
		of.push_back(node);
		thinned.push_back(*same);
	}
	std::printf("%u of %u nodes are thinned, %zu of %zu and %zu compared\n", stats.thinnedVoxelNodes, stats.voxelNodes, of.size(), whole.size(), nodes.size());
	if (stats.thinnedVoxelNodes != stats.voxelNodes || of.empty()) {
		std::printf("BUG merge-thinned: expected thinned nodes, and some to compare\n");
		return kBug;
	}
	bool ok = true;
	for (size_t n = 0; n < of.size(); ++n) {
		// Which cells stay is chance in part, since the rays of two builds fall elsewhere. So a bone of n cells is off by about 1 / sqrt(n) of them, over ten
		// seeds by 0.5 to 1.35 and no bone by 4.9. In those units: the bones together, the worst one, and all cells.
		double squares = 0.0, worst = 0.0;
		for (const auto& [bone, cells] : of[n].cells) {
			const auto found = thinned[n].cells.find(bone);
			const double off = found == thinned[n].cells.end() ? 1e3 : std::fabs(found->second / cells - 1.0) * std::sqrt(cells);
			squares += off * off;
			worst = (std::max)(worst, off);
		}
		const double spread = std::sqrt(squares / static_cast<double>(of[n].cells.size()));
		const double all = static_cast<double>(of[n].drawnBy.size()), allThinned = static_cast<double>(thinned[n].drawnBy.size());
		const double allOff = std::fabs(allThinned / all - 1.0) * std::sqrt(all);
		// Between 0 and 1, where both have a cell.
		double turned = 0.0, both = 0.0;
		for (const auto& [place, is] : thinned[n].facing) {
			const auto was = of[n].facing.find(place);
			if (was == of[n].facing.end()) continue;
			for (uint32_t k = 0; k < 3u; ++k) turned += 0.5 * std::fabs(is[k] - was->second[k]);
			both += 1.0;
		}
		turned /= (std::max)(both, 1.0);
		std::printf("node %zu: width %.3f and %.3f, cells %.0f and %.0f, off by %.2f, the bones by %.2f and the worst by %.2f / sqrt(cells), %u strays, %u hidden, normals off by %.3f\n", n, of[n].width, thinned[n].width, all, allThinned, allOff, spread, worst, thinned[n].strays, thinned[n].hidden, turned);
		ok &= of[n].width == thinned[n].width && allOff < 4.0 && spread < 2.0 && worst < 5.4 && thinned[n].strays == 0u && (!cutout || thinned[n].hidden == 0u) && (!surfaces || turned < (of[n].nodes == thinned[n].nodes ? 0.04 : 0.13));
	}
	if (!ok) std::printf("BUG merge-thinned: expected voxels that cover what those of all triangles do, bone by bone\n");
	return ok ? kPass : kBug;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// merge-mirror: a mirrored item's triangles keep facing outwards in a merged node. The runtime flips the winding of a mirroring
// portal transform (clodAssemblyTransforms.hlsli); a merged node is drawn without one, so its baked triangles must be turned.
int MergeMirror()
{
	// An axis-aligned box, two triangles a face, wound counter-clockwise from outside.
	ClusterLODMergeGeometry box;
	const auto component = [](XMFLOAT3& v, int axis) -> float& { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; };
	for (int axis = 0; axis < 3; ++axis) {
		for (const float side : { -1.0f, 1.0f }) {
			const auto base = static_cast<uint32_t>(box.positions.size());
			for (const auto& [a, b] : { std::pair{ -1.0f, -1.0f }, std::pair{ 1.0f, -1.0f }, std::pair{ 1.0f, 1.0f }, std::pair{ -1.0f, 1.0f } }) {
				XMFLOAT3 p{}, n{};
				component(p, axis) = side;
				component(p, (axis + 1) % 3) = a;
				component(p, (axis + 2) % 3) = b;
				component(n, axis) = side;
				box.positions.push_back(p);
				box.normals.push_back(n);
				box.uvs.push_back({ a, b });
			}
			if (side > 0.0f) box.indices.insert(box.indices.end(), { base, base + 1u, base + 2u, base, base + 2u, base + 3u });
			else box.indices.insert(box.indices.end(), { base, base + 2u, base + 1u, base, base + 3u, base + 2u });
		}
	}
	const std::vector<ClusterLODMergeGeometry> geometries{ box };

	// Triangles of the merged pages facing with and against their vertices' normals.
	struct Facing {
		uint32_t with = 0, against = 0;
	};
	const auto merge = [&](const DirectX::XMMATRIX& second) {
		std::vector<ClusterLODMergeItem> items(2);
		items[0].partLodSphere = items[1].partLodSphere = { 0.0f, 0.0f, 0.0f, 1.7321f };
		DirectX::XMStoreFloat4x4(&items[0].partToHierarchy, DirectX::XMMatrixIdentity());
		DirectX::XMStoreFloat4x4(&items[1].partToHierarchy, second);
		const ClusterLODPrebuildArtifacts built = BuildClusterLODMergeHierarchy(geometries, items, ClusterLODMergeSettings{});
		Facing facing;
		for (const auto& bytes : built.cacheBuildData.meshPageBlobs) {
			CLodCache::TrianglePage page;
			if (!CLodCache::TrianglePage::Parse(bytes, page)) continue;
			for (uint32_t m = 0; m < page.MeshletCount(); ++m) {
				const CLodCache::TriangleMeshlet meshlet = page.Meshlet(m);
				for (uint32_t t = 0; t < meshlet.triangleCount; ++t) {
					const auto triangle = page.Triangle(meshlet, t);
					const XMFLOAT3 pa = page.Position(meshlet, triangle[0]), pb = page.Position(meshlet, triangle[1]), pc = page.Position(meshlet, triangle[2]);
					const XMFLOAT3 na = page.Normal(meshlet, triangle[0]);
					using namespace DirectX;
					const XMVECTOR a = XMLoadFloat3(&pa);
					const XMVECTOR n = XMVector3Cross(XMVectorSubtract(XMLoadFloat3(&pb), a), XMVectorSubtract(XMLoadFloat3(&pc), a));
					(XMVectorGetX(XMVector3Dot(n, XMLoadFloat3(&na))) > 0.0f ? facing.with : facing.against) += 1u;
				}
			}
		}
		return facing;
	};
	const Facing plain = merge(DirectX::XMMatrixTranslation(4.0f, 0.0f, 0.0f));
	if (plain.with < 24u || plain.against != 0u) {
		std::printf("with %u against %u\n", plain.with, plain.against);
		return Broken("two boxes merge with every triangle outward");
	}
	std::printf("CONTROL ok\n");

	const Facing mirrored = merge(DirectX::XMMatrixScaling(-1.0f, 1.0f, 1.0f) * DirectX::XMMatrixTranslation(4.0f, 0.0f, 0.0f));
	if (mirrored.with != plain.with || mirrored.against != 0u) {
		std::printf("BUG merge-mirror: expected %u outward triangles, got %u outward and %u inward\n", plain.with, mirrored.with, mirrored.against);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// voxel-wrap: a cube coordinate has 10 bits, so a grid wider than 4096 cells must be refused (as VoxelizeMergeTriangles refuses it)
// or stored without moving cells. It must not fold far cells onto near ones.
int VoxelWrap()
{
	// The occupied cells' cubes along x, for one cell at 0 and one at `farCell`. Empty when the build refuses the grid.
	const auto cubes = [](uint32_t resolution, uint32_t farCell) {
		VoxelGroupPayload payload;
		payload.resolution = resolution;
		payload.voxelWidth = 1.0f;
		payload.aabbMax = { static_cast<float>(resolution), static_cast<float>(resolution), static_cast<float>(resolution) };
		for (const uint32_t x : { 0u, farCell }) {
			VoxelCell cell;
			cell.x = x;
			cell.opacity = 1.0f;
			payload.activeCells.push_back(cell);
		}
		std::multiset<uint32_t> result;
		const ClusterLODPrebuildArtifacts built = BuildVoxelOnlyClusterLODArtifactsFromPayload(payload, GetDefaultBuilderSettings(), CLOD_VOXEL_MAX_CUBES_PER_CLUSTER);
		for (const auto& bytes : built.cacheBuildData.meshPageBlobs) {
			CLodCache::VoxelPage page;
			if (!CLodCache::VoxelPage::Parse(bytes, page)) continue;
			for (uint32_t cube = 0; cube < page.CubeCount(); ++cube) result.insert(page.Cube(cube).cubeCoord & 1023u);
		}
		return result;
	};
	if (cubes(4096u, 4092u) != std::multiset<uint32_t>{ 0u, 1023u }) return Broken("a 4096-cell grid keeps its two cells apart");
	std::printf("CONTROL ok\n");

	std::multiset<uint32_t> wide;
	try {
		wide = cubes(8192u, 4096u);
	} catch (const std::exception& error) {
		std::printf("refused: %s\n", error.what());
		return kPass;
	}
	if (!wide.empty() && wide.size() != 2u) {
		std::printf("BUG voxel-wrap: expected two cubes 4096 cells apart or a refused grid, got %zu cube(s), the first at %u\n", wide.size(), *wide.begin());
		return kBug;
	}
	if (wide.size() == 2u && *wide.begin() == *wide.rbegin()) {
		std::printf("BUG voxel-wrap: expected two cubes 4096 cells apart or a refused grid, got both at %u\n", *wide.begin());
		return kBug;
	}
	return kPass;
}
// ---------------------------------------------------------------------------------------------------------------------------------
// shared-borders: tiles of one surface stay closed at any mix of levels, their own and the merged ones above them, when the tiles
// lock their outer edges (lockExteriorEdges) and the merge keeps the borders they share (sharedItemBorders). A point both sides draw has
// one normal too, or displacement along it would open the border.
int SharedBorders()
{
	using Position = std::array<uint32_t, 3>;
	constexpr uint32_t kTiles = 8u, kQuads = 32u; // tiles and quads a side
	const auto key = [](const XMFLOAT3& p) { return Position{ std::bit_cast<uint32_t>(p.x + 0.0f), std::bit_cast<uint32_t>(p.y + 0.0f), std::bit_cast<uint32_t>(p.z + 0.0f) }; };

	// The edges of the surface's cuts that one triangle has, but for the surface's own outline; summed over eyes and thresholds.
	struct Result {
		uint32_t open = 0, bent = 0, cuts = 0, mixed = 0; // bent: points with two normals; mixed: cuts with merged triangles and opened tiles
		uint64_t least = UINT64_MAX;
	};
	const auto measure = [&](bool lock) -> std::optional<Result> {
		ClusterLODBuilderSettings build = GetDefaultBuilderSettings();
		build.lockExteriorEdges = lock;
		ClusterLODMergeSettings merge;
		merge.fanout = 4u;
		merge.nodeTriangleBudget = 512u;
		merge.entryErrorRadiusFraction = 0.02f;
		merge.sharedItemBorders = lock;
		merge.paletteParts = { 0u };
		std::vector<ClusterLODMergeGeometry> geometries;
		std::vector<ClusterLODMergeItem> items;
		std::vector<ClusterLODPrebuildArtifacts> parts;
		for (uint32_t t = 0; t < kTiles * kTiles; ++t) {
			// Corners from whole numbers, so that neighbours compute the same ones.
			SourceMesh tile = MakeGrid(kQuads, kQuads, kVertexNormals, [&](float u, float v) {
				const auto at = [](uint32_t index, float w) { return static_cast<float>(index * kQuads + static_cast<uint32_t>(w * kQuads + 0.5f)) / static_cast<float>(kQuads); };
				return Bumpy(at(t % kTiles, u), at(t / kTiles, v));
			}, PlainUv);
			for (size_t offset = 0; offset < tile.vertices.size(); offset += tile.stride) {
				XMFLOAT3 p, n;
				std::memcpy(&p, tile.vertices.data() + offset + VertexLayout::PositionOffset, sizeof(p));
				const float d = 0.001f, z = Bumpy(p.x, p.y).z;
				DirectX::XMStoreFloat3(&n, DirectX::XMVector3Normalize(DirectX::XMVectorSet(z - Bumpy(p.x + d, p.y).z, z - Bumpy(p.x, p.y + d).z, d, 0.0f)));
				std::memcpy(tile.vertices.data() + offset + VertexLayout::NormalOffset, &n, sizeof(n));
			}
			parts.push_back(Build(tile, build));
			CLodCacheLoader::MeshCacheIdentity identity;
			identity.sourceIdentifier = "clodbuild.tile";
			identity.primPath = "/tile" + std::to_string(t) + (lock ? "l" : "f");
			if (!CLodCacheLoader::SavePrebuiltLocked(identity, parts.back().prebuiltData, parts.back().cacheBuildData.AsPayload())) return std::nullopt;
			const CLodMeshAsset asset(CLodCacheLoader::TryLoadPrebuilt(identity));
			const auto info = DescribeClusterLODMergePart(asset, false);
			if (!info.valid) return std::nullopt;
			ClusterLODMergeItem item;
			DirectX::XMStoreFloat4x4(&item.partToHierarchy, DirectX::XMMatrixIdentity());
			item.geometry = item.part = t;
			item.partNode = info.topNode;
			item.partTraversalDepth = info.traversalDepth;
			item.partLodSphere = info.lodSphere;
			auto cut = ExtractClusterLODMergeCut(asset, CLOD_BRANCH_TRIANGLE, ClusterLODMergeEntryError(merge, info.radius, item.partToHierarchy), {});
			if (!cut.valid) return std::nullopt;
			geometries.push_back(std::move(cut.geometry));
			items.push_back(item);
			merge.externalParts.push_back(DescribeClusterLODExternalPart(asset));
		}
		const ClusterLODPrebuildArtifacts merged = BuildClusterLODMergeHierarchy(geometries, items, merge);

		Result result;
		for (const float threshold : { 1e-4f, 1e-3f, 3e-3f, 5e-3f, 7e-3f, 1e-2f, 1.4e-2f, 2e-2f, 3e-2f, 5e-2f, 0.1f }) {
			for (const XMFLOAT3 eye : { XMFLOAT3{ 0, 0, 0 }, XMFLOAT3{ 2.1f, 1.7f, 0.3f }, XMFLOAT3{ -3.0f, 2.0f, 1.0f }, XMFLOAT3{ 4.0f, 4.0f, 40.0f } }) {
				std::map<std::pair<Position, Position>, uint32_t> edges;
				std::map<Position, std::set<Position>> normals;
				uint64_t triangles = 0;
				uint32_t opened = 0;
				const auto add = [&](const ClusterLODPrebuildArtifacts& artifacts) {
					const CLodPartView view(artifacts.prebuiltData);
					std::vector<uint8_t> wanted(view.Groups().size());
					for (uint32_t g = 0; g < wanted.size(); ++g) {
						const clodBounds b = view.Groups()[g].bounds;
						wanted[g] = b.error > threshold * (std::max)(Distance(eye, { b.center[0], b.center[1], b.center[2], 0.0f }) - b.radius, 0.01f);
					}
					for (uint32_t g = 0; g < wanted.size(); ++g) {
						if (!wanted[g]) continue;
						const ClusterLODGroup group = view.Groups()[g];
						for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
							const ClusterLODGroupSegment segment = view.Segments()[s];
							if (segment.meshletCount == 0u || (segment.refinedGroup >= 0 && wanted[static_cast<uint32_t>(segment.refinedGroup)])) continue;
							uint32_t blob = 0;
							CLodCache::TrianglePage page;
							if (!CLodCache::ResolveSegmentMeshPage(view, g, segment, blob) || !CLodCache::TrianglePage::Parse(artifacts.cacheBuildData.meshPageBlobs[blob], page)) continue;
							for (uint32_t m = 0; m < segment.meshletCount; ++m) {
								const CLodCache::TriangleMeshlet meshlet = page.Meshlet(segment.firstMeshletInPage + m);
								triangles += meshlet.triangleCount;
								for (uint32_t i = 0; i < meshlet.triangleCount; ++i) {
									const auto corners = page.Triangle(meshlet, i);
									for (uint32_t k = 0; k < 3u; ++k) {
										Position a = key(page.Position(meshlet, corners[k])), b = key(page.Position(meshlet, corners[(k + 1u) % 3u]));
										if (b < a) std::swap(a, b);
										++edges[{ a, b }];
										normals[key(page.Position(meshlet, corners[k]))].insert(key(page.Normal(meshlet, corners[k])));
									}
								}
							}
						}
					}
					return wanted;
				};
				const auto wanted = add(merged);
				const bool mergedDraws = triangles != 0u;
				const CLodPartView view(merged.prebuiltData);
				for (const auto& [group, portal] : view.GroupPortals()) {
					if (!wanted[group]) continue;
					++opened;
					add(parts[view.Portals()[portal].stackDepth]);
				}
				for (const auto& [edge, count] : edges) {
					if (count != 1u) continue;
					// A merged node may cut the outline's corners, so an edge between two points of the outline is the outline.
					const auto onOutline = [](const Position& p) {
						return std::ranges::any_of(std::array{ p[0], p[1] }, [](uint32_t bits) {
							const float w = std::bit_cast<float>(bits);
							return w == 0.0f || w == static_cast<float>(kTiles);
						});
					};
					if (!onOutline(edge.first) || !onOutline(edge.second)) ++result.open;
				}
				result.bent += static_cast<uint32_t>(std::ranges::count_if(normals, [](const auto& point) { return point.second.size() > 1u; }));
				++result.cuts;
				result.mixed += mergedDraws && opened != 0u ? 1u : 0u;
				if (triangles != 0u) result.least = (std::min)(result.least, triangles);
			}
		}
		return result;
	};

	const auto free = measure(false);
	const auto shared = measure(true);
	if (!free || !shared) return Broken("the tiles build and describe themselves");
	std::printf("free: %u open edges, fewest triangles %llu; shared: %u open edges, %u points with two normals, fewest %llu, %u of %u cuts mixed\n", free->open,
		static_cast<unsigned long long>(free->least), shared->open, shared->bent, static_cast<unsigned long long>(shared->least), shared->mixed, shared->cuts);
	if (free->open == 0u) return Broken("tiles that simplify their borders freely come apart");
	if (shared->mixed == 0u || shared->least * 8u > uint64_t{ kTiles * kTiles * kQuads * kQuads * 2u }) return Broken("cuts reach the merged nodes, and mix them with tiles");
	std::printf("CONTROL ok\n");
	if (shared->open != 0u || shared->bent != 0u) {
		std::printf("BUG shared-borders: expected no open edges and one normal a point, got %u open edges and %u points\n", shared->open, shared->bent);
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// several-parents: the clusters of a group can be simplified in several coarser groups. Whatever groups are missing, a cut of an ordinary
// mesh covers it exactly once, given that a group is there only with all the parents its runtime summary names.

int SeveralParents()
{
	using Position = std::array<uint32_t, 3>;
	const auto key = [](const XMFLOAT3& p) { return Position{ std::bit_cast<uint32_t>(p.x + 0.0f), std::bit_cast<uint32_t>(p.y + 0.0f), std::bit_cast<uint32_t>(p.z + 0.0f) }; };
	const SourceMesh mesh = MakeGrid(448u, 448u, kVertexNormals, Bumpy, PlainUv);
	const ClusterLODPrebuildArtifacts built = Build(mesh, ClusterLODBuilderSettings{});
	const CLodMeshAsset asset{ std::optional<ClusterLODPrebuiltData>(built.prebuiltData) };
	const ClusterLODGroupRelation& parents = asset.RuntimeSummary().parents;
	const CLodPartView view(built.prebuiltData);
	const uint32_t groupCount = static_cast<uint32_t>(view.Groups().size());

	// What each segment draws, read once.
	struct Piece {
		std::vector<std::array<Position, 3>> triangles;
		double area = 0.0; // seen from above
	};
	std::map<uint32_t, Piece> pieces;
	for (uint32_t g = 0; g < groupCount; ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			const ClusterLODGroupSegment segment = view.Segments()[s];
			if (segment.meshletCount == 0u) continue;
			uint32_t blob = 0;
			CLodCache::TrianglePage page;
			if (!CLodCache::ResolveSegmentMeshPage(view, g, segment, blob) || !CLodCache::TrianglePage::Parse(built.cacheBuildData.meshPageBlobs[blob], page)) return Broken("every segment has its page");
			Piece& piece = pieces[s];
			for (uint32_t m = 0; m < segment.meshletCount; ++m) {
				const CLodCache::TriangleMeshlet meshlet = page.Meshlet(segment.firstMeshletInPage + m);
				for (uint32_t i = 0; i < meshlet.triangleCount; ++i) {
					const auto corners = page.Triangle(meshlet, i);
					std::array<XMFLOAT3, 3> p;
					for (uint32_t k = 0; k < 3u; ++k) p[k] = page.Position(meshlet, corners[k]);
					piece.triangles.push_back({ key(p[0]), key(p[1]), key(p[2]) });
					piece.area += 0.5 * ((p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y));
				}
			}
		}
	}

	struct Result {
		uint32_t cuts = 0, partial = 0, open = 0;
		double least = 1.0e9, most = 0.0; // the area drawn; the sheet's is 1
	};
	const auto measure = [&](bool allParents) {
		Result result;
		for (const uint32_t missing : { 0u, 10u, 25u, 50u }) {
			for (const float threshold : { 0.0f, 1e-4f, 4e-4f, 1.5e-3f, 6e-3f }) {
				for (const XMFLOAT3 eye : { XMFLOAT3{ 0, 0, 0 }, XMFLOAT3{ 0.4f, 0.7f, 0.3f }, XMFLOAT3{ -3.0f, 2.0f, 1.0f } }) {
					std::vector<int8_t> there(groupCount, -1);
					const auto arrive = [&](const auto& self, uint32_t g) -> bool {
						if (there[g] >= 0) return there[g] != 0;
						const auto of = parents.Of(g);
						uint32_t dice = g * 73856093u ^ result.cuts * 19349663u;
						dice = (dice ^ dice >> 13u) * 0x5BD1E995u;
						// The last levels are one group each: without one of them there is nothing to see.
						bool in = view.Groups()[g].depth > 3 || (dice ^ dice >> 15u) % 100u >= missing;
						if (allParents) {
							for (const uint32_t parent : of) in = self(self, parent) && in;
						} else if (!of.empty()) {
							in = self(self, of.back()) && in;
						}
						there[g] = in ? 1 : 0;
						return in;
					};
					std::vector<uint8_t> usable(groupCount);
					for (uint32_t g = 0; g < groupCount; ++g) {
						const clodBounds b = view.Groups()[g].bounds;
						usable[g] = arrive(arrive, g) && b.error > threshold * (std::max)(Distance(eye, { b.center[0], b.center[1], b.center[2], 0.0f }) - b.radius, 0.01f);
					}
					std::map<std::pair<Position, Position>, uint32_t> edges;
					double area = 0.0;
					for (uint32_t g = 0; g < groupCount; ++g) {
						if (!usable[g]) continue;
						const ClusterLODGroup group = view.Groups()[g];
						for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
							const int32_t refined = view.Segments()[s].refinedGroup;
							const auto piece = pieces.find(s);
							if (piece == pieces.end() || (refined >= 0 && usable[static_cast<uint32_t>(refined)])) continue;
							area += piece->second.area;
							for (const auto& triangle : piece->second.triangles) {
								for (uint32_t k = 0; k < 3u; ++k) ++edges[{ triangle[k], triangle[(k + 1u) % 3u] }];
							}
						}
					}
					for (const auto& [edge, count] : edges) {
						const auto onOutline = [](const Position& p) {
							// Pages quantize positions: 1 may come out a little less.
							return std::ranges::any_of(std::array{ p[0], p[1] }, [](uint32_t bits) { return std::abs(std::abs(std::bit_cast<float>(bits) - 0.5f) - 0.5f) < 1e-4f; });
						};
						const auto back = edges.find({ edge.second, edge.first });
						if (count != (back == edges.end() ? 0u : back->second) && (!onOutline(edge.first) || !onOutline(edge.second))) ++result.open;
					}
					result.least = (std::min)(result.least, area);
					result.most = (std::max)(result.most, area);
					result.partial += std::ranges::count(there, 0) != 0 ? 1u : 0u;
					++result.cuts;
				}
			}
		}
		return result;
	};

	uint32_t several = 0, most = 0;
	for (uint32_t g = 0; g < groupCount; ++g) {
		several += parents.Of(g).size() > 1u ? 1u : 0u;
		most = (std::max)(most, static_cast<uint32_t>(parents.Of(g).size()));
	}
	const Result all = measure(true), one = measure(false);
	std::printf("%u of %u groups have several parents, at most %u; %u cuts, %u with groups missing\n", several, groupCount, most, all.cuts, all.partial);
	std::printf("waiting for all parents: %u open edges, %.4f to %.4f of the surface; for one: %u open edges, %.4f to %.4f\n", all.open, all.least, all.most, one.open, one.least, one.most);
	if (several * 4u < groupCount || all.partial < 20u) return Broken("groups have several parents, and some are missing");
	if (one.open == 0u || one.most < 1.05) return Broken("a group that waits for one parent is drawn over what the other still draws");
	std::printf("CONTROL ok\n");
	if (all.open != 0u || all.least < 0.98 || all.most > 1.02) {
		std::printf("BUG several-parents: expected every cut to draw the surface once\n");
		return kBug;
	}
	return kPass;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// piecewise-surface: a surface built in pieces (ClusterLODPiecewiseBuild.h) is one mesh whose every cut covers it exactly once: every edge
// drawn as often in one direction as in the other but for the outline, no triangle turned over, the area seen from above right, and one normal a point, at any mix of levels and with any groups missing. (A group is
// of use when its pages and every group that refines into it are.) The result does not depend on threads, on storing the pieces, or on whether an
// unchanged piece was built again.
struct ThreadedRunner final : ITaskRunner {
	void ParallelFor(std::string_view, std::size_t count, const std::function<void(std::size_t)>& body) override
	{
		std::atomic<std::size_t> next{ 0 };
		std::vector<std::jthread> threads;
		for (uint32_t t = 0; t < 4u; ++t) {
			threads.emplace_back([&] {
				for (std::size_t i; (i = next++) < count;) body(i);
			});
		}
	}
};

int PiecewiseSurface()
{
	using Position = std::array<uint32_t, 3>;
	constexpr uint32_t kTiles = 6u, kQuads = 32u; // tiles and quads a side
	const auto key = [](const XMFLOAT3& p) { return Position{ std::bit_cast<uint32_t>(p.x + 0.0f), std::bit_cast<uint32_t>(p.y + 0.0f), std::bit_cast<uint32_t>(p.z + 0.0f) }; };
	const auto normalAt = [](float x, float y, float d) {
		XMFLOAT3 n;
		const float z = Bumpy(x, y).z;
		DirectX::XMStoreFloat3(&n, DirectX::XMVector3Normalize(DirectX::XMVectorSet(z - Bumpy(x + d, y).z, z - Bumpy(x, y + d).z, d, 0.0f)));
		return n;
	};

	ClusterLODPiecewiseSettings settings;
	settings.pieceLevels = 2u;
	settings.groupTriangles = 1024u;
	settings.heightAxis = { 0.0f, 0.0f, 1.0f };
	settings.positionExponent = 14u;
	std::atomic<uint32_t> refitted{ 0 };
	settings.refitVertex = [&](std::span<std::byte> vertex, float spacing) {
		XMFLOAT3 p;
		std::memcpy(&p, vertex.data() + VertexLayout::PositionOffset, sizeof(p));
		const XMFLOAT3 n = normalAt(p.x, p.y, 0.25f * spacing);
		std::memcpy(vertex.data() + VertexLayout::NormalOffset, &n, sizeof(n));
		++refitted;
	};
	// Tile t, with one vertex inside tile `changed` higher.
	const auto piece = [&](uint32_t t, uint32_t changed) {
		SourceMesh tile = MakeGrid(kQuads, kQuads, kVertexNormals, [&](float u, float v) {
			const auto at = [](uint32_t index, float w) { return static_cast<float>(index * kQuads + static_cast<uint32_t>(w * kQuads + 0.5f)) / static_cast<float>(kQuads); };
			return Bumpy(at(t % kTiles, u), at(t / kTiles, v));
		}, PlainUv);
		for (size_t offset = 0; offset < tile.vertices.size(); offset += tile.stride) {
			XMFLOAT3 p;
			std::memcpy(&p, tile.vertices.data() + offset + VertexLayout::PositionOffset, sizeof(p));
			const XMFLOAT3 n = normalAt(p.x, p.y, 0.001f);
			std::memcpy(tile.vertices.data() + offset + VertexLayout::NormalOffset, &n, sizeof(n));
			if (t == changed && offset / tile.stride == (kQuads + 1u) * (kQuads / 2u) + kQuads / 2u) {
				p.z += 0.05f;
				std::memcpy(tile.vertices.data() + offset + VertexLayout::PositionOffset, &p, sizeof(p));
			}
		}
		return BuildClusterLODPiece(tile.vertices, tile.stride, tile.flags, tile.indices, settings);
	};
	const auto pieces = [&](uint32_t changed) {
		std::vector<ClusterLODBuiltPiece> all;
		for (uint32_t t = 0; t < kTiles * kTiles; ++t) all.push_back(piece(t, changed));
		return all;
	};
	const auto same = [](const ClusterLODPrebuildArtifacts& a, const ClusterLODPrebuildArtifacts& b) {
		const auto bytes = [](const auto& x, const auto& y) { return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(x[0])) == 0; };
		return bytes(a.prebuiltData.groups, b.prebuiltData.groups) && bytes(a.prebuiltData.segments, b.prebuiltData.segments) &&
			bytes(a.prebuiltData.nodes, b.prebuiltData.nodes) && a.cacheBuildData.meshPageBlobs == b.cacheBuildData.meshPageBlobs;
	};

	const std::vector<ClusterLODBuiltPiece> built = pieces(UINT32_MAX);
	ClusterLODPiecewiseStats stats;
	const ClusterLODPrebuildArtifacts whole = FinishClusterLODPieces(std::vector(built), settings, &stats);
	std::printf("%u pieces, %u groups, %u levels, %llu triangles in all, %u at the top, %u vertices refitted\n", stats.pieces, stats.groups, stats.levels,
		static_cast<unsigned long long>(stats.triangles), stats.rootTriangles, refitted.load());
	if (stats.pieces != kTiles * kTiles || stats.levels < 6u || refitted == 0u) return Broken("the pieces build and go on above them");
	if (stats.rootTriangles == 0u || stats.rootTriangles > settings.groupTriangles / 2u) return Broken("the surface ends in one small group");

	// Cuts, by the rule the runtime draws by.
	const CLodPartView view(whole.prebuiltData);
	std::vector<std::vector<uint32_t>> parents(view.Groups().size());
	for (uint32_t g = 0; g < parents.size(); ++g) {
		const ClusterLODGroup group = view.Groups()[g];
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			if (const int32_t refined = view.Segments()[s].refinedGroup; refined >= 0) parents[static_cast<uint32_t>(refined)].push_back(g);
		}
	}
	if (std::ranges::none_of(parents, [](const auto& p) { return std::set(p.begin(), p.end()).size() > 1u; })) return Broken("some groups have several parents");
	double smallest = 1.0;
	uint32_t open = 0, wrongArea = 0, turned = 0, bent = 0, cuts = 0, mixed = 0;
	uint64_t least = UINT64_MAX, most = 0;
	for (const uint32_t missing : { 0u, 5u, 30u }) {
		for (const float threshold : { 1e-4f, 1e-3f, 3e-3f, 7e-3f, 1.4e-2f, 3e-2f, 0.1f, 1.0f }) {
			for (const XMFLOAT3 eye : { XMFLOAT3{ 0, 0, 0 }, XMFLOAT3{ 2.1f, 1.7f, 0.3f }, XMFLOAT3{ -3.0f, 2.0f, 1.0f }, XMFLOAT3{ 3.0f, 3.0f, 30.0f } }) {
				std::vector<uint8_t> wanted(parents.size());
				for (uint32_t g = static_cast<uint32_t>(wanted.size()); g-- > 0u;) { // coarse groups come last
					const clodBounds b = view.Groups()[g].bounds;
					wanted[g] = b.error > threshold * (std::max)(Distance(eye, { b.center[0], b.center[1], b.center[2], 0.0f }) - b.radius, 0.01f);
					if (!parents[g].empty() && (g * 2654435761u + cuts * 40503u) % 100u < missing) wanted[g] = 0u;
					for (const uint32_t parent : parents[g]) wanted[g] &= wanted[parent];
				}
				std::map<std::pair<Position, Position>, uint32_t> edges;
				std::map<Position, std::set<Position>> normals;
				std::set<int32_t> depths;
				uint64_t triangles = 0;
				double area = 0.0;
				for (uint32_t g = 0; g < wanted.size(); ++g) {
					if (!wanted[g]) continue;
					const ClusterLODGroup group = view.Groups()[g];
					for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
						const ClusterLODGroupSegment segment = view.Segments()[s];
						if (segment.meshletCount == 0u || (segment.refinedGroup >= 0 && wanted[static_cast<uint32_t>(segment.refinedGroup)])) continue;
						uint32_t blob = 0;
						CLodCache::TrianglePage page;
						if (!CLodCache::ResolveSegmentMeshPage(view, g, segment, blob) || !CLodCache::TrianglePage::Parse(whole.cacheBuildData.meshPageBlobs[blob], page)) return Broken("every segment has its page");
						depths.insert(group.depth);
						for (uint32_t m = 0; m < segment.meshletCount; ++m) {
							const CLodCache::TriangleMeshlet meshlet = page.Meshlet(segment.firstMeshletInPage + m);
							triangles += meshlet.triangleCount;
							for (uint32_t i = 0; i < meshlet.triangleCount; ++i) {
								const auto corners = page.Triangle(meshlet, i);
								std::array<XMFLOAT3, 3> p;
								for (uint32_t k = 0; k < 3u; ++k) {
									p[k] = page.Position(meshlet, corners[k]);
									normals[key(p[k])].insert(key(page.Normal(meshlet, corners[k])));
								}
								for (uint32_t k = 0; k < 3u; ++k) ++edges[{ key(p[k]), key(p[(k + 1u) % 3u]) }];
								const float above = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y);
								turned += above < 0.0f ? 1u : 0u;
								area += 0.5 * above;
							}
						}
					}
				}
				for (const auto& [edge, count] : edges) {
					// The outline's corners may be cut, so an edge between two points of the outline is the outline.
					const auto onOutline = [](const Position& p) {
						return std::ranges::any_of(std::array{ p[0], p[1] }, [](uint32_t bits) {
							const float w = std::bit_cast<float>(bits);
							return w == 0.0f || w == static_cast<float>(kTiles);
						});
					};
					const auto back = edges.find({ edge.second, edge.first });
					const uint32_t other = back == edges.end() ? 0u : back->second;
					// An upright triangle on a border repeats an edge in both directions.
					if (count > other && (count != other + 1u || !onOutline(edge.first) || !onOutline(edge.second))) ++open;
				}
				bent += static_cast<uint32_t>(std::ranges::count_if(normals, [](const auto& point) { return point.second.size() > 1u; }));
				// Coarse levels may cut the outline's corners off.
				const double all = double{ kTiles } * kTiles;
				wrongArea += area > all * 1.0001 || area < all * 0.9 ? 1u : 0u;
				smallest = (std::min)(smallest, area / all);
				++cuts;
				mixed += depths.size() > 2u ? 1u : 0u;
				least = (std::min)(least, triangles);
				most = (std::max)(most, triangles);
			}
		}
	}
	std::printf("%u cuts, %u of more than two levels, %llu to %llu triangles: %u open edges, %u cuts of another area (the smallest %.3f of it), %u triangles turned, %u points with two normals\n", cuts, mixed,
		static_cast<unsigned long long>(least), static_cast<unsigned long long>(most), open, wrongArea, smallest, turned, bent);
	if (mixed < 10u || most != uint64_t{ kTiles * kTiles * kQuads * kQuads * 2u } || least > settings.groupTriangles / 2u) return Broken("cuts go from the source to the top, through mixed levels");

	const std::vector<ClusterLODBuiltPiece> changedPieces = pieces(7u);
	const ClusterLODPrebuildArtifacts changed = FinishClusterLODPieces(std::vector(changedPieces), settings);
	if (same(whole, changed)) return Broken("a changed piece changes the surface");
	std::printf("CONTROL ok\n");

	int result = kPass;
	const auto bug = [&](const char* what) {
		std::printf("BUG piecewise-surface: %s\n", what);
		result = kBug;
	};
	if (open != 0u || wrongArea != 0u || turned != 0u || bent != 0u) bug("a cut does not cover the surface exactly once");
	{
		std::vector<ClusterLODBuiltPiece> stored(built.size());
		for (size_t p = 0; p < stored.size(); ++p) {
			if (p == 7u) {
				stored[p] = changedPieces[p];
				continue;
			}
			const std::vector<std::byte> bytes = SerializeClusterLODPiece(built[p]);
			if (!DeserializeClusterLODPiece(bytes, stored[p])) bug("a stored piece does not read back");
			ClusterLODBuiltPiece damaged;
			if (DeserializeClusterLODPiece(std::span(bytes).first(bytes.size() - 1u), damaged)) bug("a cut-off piece reads back");
		}
		if (!same(changed, FinishClusterLODPieces(std::move(stored), settings))) bug("building only the changed piece again gives another surface");
	}
	{
		ThreadedRunner runner;
		SetTaskRunner(&runner);
		const ClusterLODPrebuildArtifacts threaded = FinishClusterLODPieces(pieces(UINT32_MAX), settings);
		SetTaskRunner(nullptr);
		if (!same(whole, threaded)) bug("threads change the surface");
	}
	return result;
}
}

int main(int argc, char** argv)
{
	struct Finding {
		const char* name;
		int (*run)();
	};
	constexpr Finding kFindings[] = {
		{ "assembly-bounds", &AssemblyBounds },
		{ "tangent-uv", &TangentUv },
		{ "corrupt-replaced", &CorruptReplaced },
		{ "stale-skeleton", &StaleSkeleton },
		{ "corrupt-count", &CorruptCount },
		{ "merge-mirror", &MergeMirror },
		{ "merge-cutout", &MergeCutout },
		{ "merge-thinned", [] { return MergeThinned(false, ThinnedShape::Leaves); } },
		{ "merge-thinned-cutout", [] { return MergeThinned(true, ThinnedShape::Leaves); } },
		{ "merge-thinned-surface", [] { return MergeThinned(false, ThinnedShape::Surfaces); } },
		{ "merge-thinned-edges", [] { return MergeThinned(false, ThinnedShape::Boxes); } },
		{ "merge-thinned-surface-cutout", [] { return MergeThinned(true, ThinnedShape::Surfaces); } },
		{ "voxel-wrap", &VoxelWrap },
		{ "shared-borders", &SharedBorders },
		{ "several-parents", &SeveralParents },
		{ "piecewise-surface", &PiecewiseSurface },
	};
	const std::string name = argc == 2 ? argv[1] : "";
	const auto finding = std::find_if(std::begin(kFindings), std::end(kFindings), [&](const Finding& f) { return name == f.name; });
	if (finding == std::end(kFindings)) {
		std::printf("usage: clodbuild_findings <finding>\n");
		return kBroken;
	}

	// A cache root of this run's own, chosen before anything resolves the process's; no cache pack.
	const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
	g_root = fs::temp_directory_path() / ("clodbuild_regression_" + name + "_" + std::to_string(stamp));
	std::error_code ec;
	fs::create_directories(g_root, ec);
	_putenv_s("ORGCLOD_CACHE_PACK", "0");
	if (!SetCacheRootPath(g_root)) {
		std::printf("the cache root was already chosen\n");
		return kBroken;
	}

	int result = kBroken;
	try {
		result = finding->run();
	} catch (const std::exception& error) {
		std::printf("unexpected exception: %s\n", error.what());
	}
	fs::remove_all(g_root, ec);
	return result;
}
