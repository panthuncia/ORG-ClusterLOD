// Review 2026-12-26 round 4, area pclod: CLod's builder over random and degenerate meshes, against simple references.
//
//   pclod_builder_random <property> [seed] [count]
//
//   cuts         every cut (a fixed threshold, and a perspective one) of a closed mesh is closed: no crack where groups meet
//   hierarchy    errors grow towards the roots, a group's sphere holds its children's, a sphere holds its triangles
//   traversal    descending from node 0 by the nodes' own metrics finds exactly the segments a brute-force scan selects
//   terminal     the terminal clusters are the source's triangles, once each, with the source's attributes
//   attributes   every level's normals, texture coordinates, colours and positions are finite and in range
//   determinism  the same input gives the same bytes at any thread count and in any order of a loop's calls
//   degenerate   empty, tiny, coincident, duplicate and sliver inputs build something that passes the checks above
//
// Exit code: 0 pass, 1 bug, 2 broken control or setup. CPU only.

#include <ORGClusterLOD/CLodBuildHost.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodSourceTypes.h>
#include <ORGClusterLOD/CLodVertexFormat.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/ClusterLODUtilities.h>
#include <ORGClusterLOD/DefaultCLodSettings.h>
#include <ORGClusterLOD/clodPageFormat.h>

#include <DirectXMath.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
using namespace org::clod;
using DirectX::XMFLOAT2;
using DirectX::XMFLOAT3;
using DirectX::XMFLOAT4;

constexpr int kPass = 0, kBug = 1, kBroken = 2;
constexpr int kMaxFailures = 10;
constexpr double kSecondsPerProperty = 14.0; // stops early on a slow machine; the count reached is printed

struct Random {
	uint64_t state;
	explicit Random(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
	uint64_t Next()
	{
		state += 0x9E3779B97F4A7C15ull;
		uint64_t z = state;
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31u);
	}
	uint32_t Below(uint32_t n) { return n == 0u ? 0u : static_cast<uint32_t>(Next() % n); }
	uint32_t Range(uint32_t low, uint32_t high) { return low + Below(high - low + 1u); }
	float Unit() { return static_cast<float>(Next() >> 40u) / 16777216.0f; }
	float Signed() { return Unit() * 2.0f - 1.0f; }
	bool Chance(uint32_t percent) { return Below(100u) < percent; }
};

float Dot(XMFLOAT3 a, XMFLOAT3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
XMFLOAT3 Sub(XMFLOAT3 a, XMFLOAT3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
XMFLOAT3 Cross(XMFLOAT3 a, XMFLOAT3 b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
float Length(XMFLOAT3 a) { return std::sqrt(Dot(a, a)); }
XMFLOAT3 Normalize(XMFLOAT3 a)
{
	const float length = Length(a);
	return length > 1.0e-20f ? XMFLOAT3{ a.x / length, a.y / length, a.z / length } : XMFLOAT3{ 0.0f, 0.0f, 1.0f };
}
bool Finite(XMFLOAT3 a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

struct Vertex {
	XMFLOAT3 position{};
	XMFLOAT3 normal{ 0.0f, 0.0f, 1.0f };
	XMFLOAT4 tangent{ 1.0f, 0.0f, 0.0f, 1.0f };
	XMFLOAT2 uv{};
	XMFLOAT3 color{};
	float scalar = 0.0f; // the one-component set
};

struct Mesh {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	bool closed = false;
	std::string text;
};

// ---- Shapes. A closed shape's vertices on both sides of a texture seam get their position from the same integers, so the same bits.

using Warp = std::function<XMFLOAT3(XMFLOAT3)>;

void SetFrame(Vertex& v, Random& random)
{
	const XMFLOAT3 axis = std::fabs(v.normal.x) < 0.8f ? XMFLOAT3{ 1.0f, 0.0f, 0.0f } : XMFLOAT3{ 0.0f, 1.0f, 0.0f };
	const XMFLOAT3 t = Normalize(Cross(v.normal, axis));
	const XMFLOAT3 b = Cross(v.normal, t);
	const float angle = 6.2831853f * random.Unit();
	const float c = std::cos(angle), s = std::sin(angle);
	const XMFLOAT3 turned = Normalize({ t.x * c + b.x * s, t.y * c + b.y * s, t.z * c + b.z * s });
	v.tangent = { turned.x, turned.y, turned.z, random.Chance(50) ? 1.0f : -1.0f };
	v.color = { random.Unit(), random.Unit(), random.Unit() };
	v.scalar = random.Signed() * 3.0f;
}

void AddTorus(Mesh& mesh, uint32_t n, uint32_t m, const Warp& warp, Random& random)
{
	const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
	for (uint32_t i = 0; i <= n; ++i) {
		for (uint32_t j = 0; j <= m; ++j) {
			const double a = 6.283185307179586 * (i % n) / n, b = 6.283185307179586 * (j % m) / m;
			const float ring = static_cast<float>(1.0 + 0.35 * std::cos(b));
			Vertex v;
			v.normal = Normalize({ static_cast<float>(std::cos(a) * std::cos(b)), static_cast<float>(std::sin(a) * std::cos(b)), static_cast<float>(std::sin(b)) });
			v.position = warp({ ring * static_cast<float>(std::cos(a)), ring * static_cast<float>(std::sin(a)), static_cast<float>(0.35 * std::sin(b)) });
			v.uv = { 4.0f * static_cast<float>(i) / static_cast<float>(n), -1.0f * static_cast<float>(j) / static_cast<float>(m) };
			SetFrame(v, random);
			mesh.vertices.push_back(v);
		}
	}
	for (uint32_t i = 0; i < n; ++i) {
		for (uint32_t j = 0; j < m; ++j) {
			const uint32_t a = base + i * (m + 1u) + j, b = a + m + 1u, c = b + 1u, d = a + 1u;
			mesh.indices.insert(mesh.indices.end(), { a, b, c, a, c, d });
		}
	}
}

// A cube's surface of n x n quads a side, blown towards a sphere by `round`; each side has its own vertices.
void AddCube(Mesh& mesh, uint32_t n, float round, const Warp& warp, Random& random)
{
	for (uint32_t axis = 0; axis < 3u; ++axis) {
		for (uint32_t side = 0; side < 2u; ++side) {
			const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
			for (uint32_t i = 0; i <= n; ++i) {
				for (uint32_t j = 0; j <= n; ++j) {
					std::array<uint32_t, 3> lattice{};
					lattice[axis] = side * n;
					lattice[(axis + 1u) % 3u] = i;
					lattice[(axis + 2u) % 3u] = j;
					const auto coordinate = [&](uint32_t k) { return 2.0f * static_cast<float>(lattice[k]) / static_cast<float>(n) - 1.0f; };
					const XMFLOAT3 cube{ coordinate(0), coordinate(1), coordinate(2) };
					const XMFLOAT3 ball = Normalize(cube);
					Vertex v;
					v.position = warp({ cube.x + (ball.x - cube.x) * round, cube.y + (ball.y - cube.y) * round, cube.z + (ball.z - cube.z) * round });
					v.normal = ball;
					v.uv = { static_cast<float>(i) / static_cast<float>(n) + static_cast<float>(axis), static_cast<float>(j) / static_cast<float>(n) + static_cast<float>(side) };
					SetFrame(v, random);
					mesh.vertices.push_back(v);
				}
			}
			for (uint32_t i = 0; i < n; ++i) {
				for (uint32_t j = 0; j < n; ++j) {
					const uint32_t a = base + i * (n + 1u) + j, b = a + n + 1u, c = b + 1u, d = a + 1u;
					if (side == 1u) mesh.indices.insert(mesh.indices.end(), { a, b, c, a, c, d });
					else mesh.indices.insert(mesh.indices.end(), { a, c, b, a, d, c });
				}
			}
		}
	}
}

void AddTetrahedron(Mesh& mesh, XMFLOAT3 center, float size, const Warp& warp, Random& random)
{
	const uint32_t base = static_cast<uint32_t>(mesh.vertices.size());
	constexpr float kCorners[4][3] = { { 1, 1, 1 }, { -1, -1, 1 }, { -1, 1, -1 }, { 1, -1, -1 } };
	for (const auto& corner : kCorners) {
		Vertex v;
		v.position = warp({ center.x + size * corner[0], center.y + size * corner[1], center.z + size * corner[2] });
		v.normal = Normalize({ corner[0], corner[1], corner[2] });
		v.uv = { random.Unit(), random.Unit() };
		SetFrame(v, random);
		mesh.vertices.push_back(v);
	}
	for (const uint32_t i : { 0u, 1u, 3u, 0u, 2u, 1u, 0u, 3u, 2u, 1u, 2u, 3u }) mesh.indices.push_back(base + i);
}

struct Case {
	uint64_t seed = 0;
	uint32_t resolution = 0; // the shrinking parameter
};

// A closed mesh of the case's seed. resolution bounds the triangle count: about 12 * resolution^2 for one body.
Mesh ClosedMesh(const Case& c)
{
	Random random(c.seed);
	Mesh mesh;
	mesh.closed = true;
	const uint32_t kind = random.Below(5u);
	const float scale = std::pow(10.0f, random.Signed() * 4.0f);
	const bool flat = random.Chance(20);
	const XMFLOAT3 axis{ scale * (random.Chance(25) ? 0.01f + random.Unit() : 1.0f), scale * (random.Chance(25) ? 0.01f + random.Unit() : 1.0f),
		scale * (flat ? 1.0e-3f : 1.0f) };
	const float amplitude = random.Chance(30) ? 0.0f : 0.12f * random.Unit();
	const float fx = 3.0f + 20.0f * random.Unit(), fy = 3.0f + 20.0f * random.Unit(), fz = 3.0f + 20.0f * random.Unit();
	const XMFLOAT3 offset = random.Chance(30) ? XMFLOAT3{ 50.0f * scale * random.Signed(), 50.0f * scale * random.Signed(), 0.0f } : XMFLOAT3{};
	const Warp warp = [=](XMFLOAT3 p) {
		const float bump = 1.0f + amplitude * std::sin(fx * p.x + 1.0f) * std::cos(fy * p.y) * std::sin(fz * p.z + 2.0f);
		// + 0.0f: a source with both zeros would make one point two.
		return XMFLOAT3{ p.x * bump * axis.x + offset.x + 0.0f, p.y * bump * axis.y + offset.y + 0.0f, p.z * bump * axis.z + offset.z + 0.0f };
	};
	const uint32_t n = (std::max)(1u, c.resolution);
	switch (kind) {
	case 0: AddTorus(mesh, (std::max)(3u, 3u * n), (std::max)(3u, n), warp, random); break;
	case 1: AddCube(mesh, n, random.Unit(), warp, random); break;
	case 2: AddCube(mesh, n, 0.0f, warp, random); break;
	case 3: // two bodies, one inside the other
		AddCube(mesh, (std::max)(1u, n * 2u / 3u), 1.0f, warp, random);
		AddTorus(mesh, (std::max)(3u, 2u * n), (std::max)(3u, n / 2u), [&](XMFLOAT3 p) { return warp({ p.x * 0.4f, p.y * 0.4f, p.z * 0.4f }); }, random);
		break;
	default: // many small bodies
		for (uint32_t i = 0; i < n * n; ++i) {
			AddTetrahedron(mesh, { random.Signed(), random.Signed(), random.Signed() }, 0.01f + 0.2f * random.Unit() * random.Unit(), warp, random);
		}
		break;
	}
	char text[200];
	std::snprintf(text, sizeof(text), "seed %llu resolution %u kind %u scale (%.3g %.3g %.3g) bump %.3g: %zu vertices %zu triangles",
		static_cast<unsigned long long>(c.seed), c.resolution, kind, axis.x, axis.y, axis.z, amplitude, mesh.vertices.size(), mesh.indices.size() / 3u);
	mesh.text = text;
	return mesh;
}

// ---- Building and reading back

struct Options {
	uint32_t flags = kVertexNormals;
	ClusterLODBuilderSettings settings;
	bool sloppy = false; // some simplification may drop a duplicate triangle
	std::string text;
};

Options RandomOptions(uint64_t seed)
{
	Random random(seed ^ 0xA5A5A5A5ull);
	Options options;
	options.settings = GetDefaultBuilderSettings();
	options.settings.voxelFork = ClusterLODVoxelForkMode::Off;
	const uint32_t mode = random.Below(5u);
	options.sloppy = true;
	switch (mode) {
	case 0: break; // the defaults
	case 1:
		options.settings.sloppyLastResort = false;
		options.sloppy = false;
		break;
	case 2: options.settings.disableSloppyFallback = false; break;
	case 3:
		options.settings.sloppyLastResort = false;
		options.settings.simplifyTopology = false;
		options.settings.simplifyUpdate = false;
		options.settings.simplifyPermissive = random.Chance(50);
		options.sloppy = false;
		break;
	default:
		options.settings.coveragePreservationMode = ClusterLODCoveragePreservationMode::None;
		options.settings.lodErrorChannels = false;
		break;
	}
	if (random.Chance(60)) options.flags |= kVertexTexcoords;
	if (random.Chance(40)) options.flags |= kVertexTangents;
	if (random.Chance(40)) options.flags |= kVertexColors;
	options.text = " mode " + std::to_string(mode) + " flags " + std::to_string(options.flags);
	return options;
}

ClusterLODPrebuildArtifacts Build(const Mesh& mesh, const Options& options)
{
	const uint32_t flags = options.flags, stride = VertexLayout::VertexSize(flags);
	std::vector<std::byte> bytes(mesh.vertices.size() * stride);
	std::vector<AttributeSetData> sets;
	if ((flags & kVertexTexcoords) != 0u) {
		sets.push_back({ .name = "uv", .components = 2u });
		sets.push_back({ .name = "scalar", .components = 1u });
	}
	for (size_t i = 0; i < mesh.vertices.size(); ++i) {
		const Vertex& v = mesh.vertices[i];
		std::byte* at = bytes.data() + i * stride;
		std::memcpy(at + VertexLayout::PositionOffset, &v.position, 12u);
		std::memcpy(at + VertexLayout::NormalOffset, &v.normal, 12u);
		if ((flags & kVertexTangents) != 0u) std::memcpy(at + VertexLayout::TangentOffset(flags), &v.tangent, 16u);
		if ((flags & kVertexTexcoords) != 0u) std::memcpy(at + VertexLayout::TexcoordOffset(flags), &v.uv, 8u);
		if ((flags & kVertexColors) != 0u) {
			const XMFLOAT4 color{ v.color.x, v.color.y, v.color.z, 1.0f };
			std::memcpy(at + VertexLayout::ColorOffset(flags), &color, 16u);
		}
		if (!sets.empty()) {
			sets[0].values.push_back(v.uv);
			sets[1].values.push_back({ v.scalar, 0.0f });
		}
	}
	return BuildClusterLODArtifactsFromGeometry(bytes, stride, nullptr, 0u, mesh.indices, sets, flags, options.settings);
}

struct Cluster {
	uint32_t group = 0;
	uint32_t segment = 0;
	int32_t refined = -1;
	XMFLOAT4 bounds{};
	std::vector<Vertex> vertices;
	std::vector<std::array<uint8_t, 3>> triangles;
};

struct Decoded {
	std::vector<Cluster> clusters;
	bool hasNormals = false, hasTangents = false, hasColors = false;
	std::string error; // not empty: the build is not readable
};

Decoded Decode(const ClusterLODPrebuildArtifacts& built)
{
	Decoded result;
	const ClusterLODPrebuiltData& data = built.prebuiltData;
	const auto& blobs = built.cacheBuildData.meshPageBlobs;
	const auto fail = [&](std::string text) {
		result.error = std::move(text);
		return result;
	};
	std::string why;
	if (!data.groups.empty() && !ValidateClusterLODPageRepresentations(data, &blobs, &why)) return fail("validation: " + why);
	std::vector<CLodCache::TrianglePage> pages(blobs.size());
	for (size_t i = 0; i < blobs.size(); ++i) {
		if (blobs[i].size() > CLOD_PAGE_SIZE) return fail("page " + std::to_string(i) + " of " + std::to_string(blobs[i].size()) + " bytes");
		if (!CLodCache::TrianglePage::Parse(blobs[i], pages[i], &why)) return fail("page " + std::to_string(i) + ": " + why);
	}
	std::vector<std::vector<uint8_t>> used(pages.size());
	for (size_t i = 0; i < pages.size(); ++i) used[i].resize(pages[i].MeshletCount());
	for (uint32_t g = 0; g < data.groups.size(); ++g) {
		const ClusterLODGroup& group = data.groups[g];
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			if (s >= data.segments.size()) return fail("group " + std::to_string(g) + " names segment " + std::to_string(s));
			const ClusterLODGroupSegment& segment = data.segments[s];
			if (segment.meshletCount == 0u) continue;
			uint32_t page = 0;
			if (!CLodCache::ResolveSegmentMeshPage(data, g, segment, page) || page >= pages.size()) return fail("segment " + std::to_string(s) + " has no page");
			for (uint32_t m = segment.firstMeshletInPage; m < segment.firstMeshletInPage + segment.meshletCount; ++m) {
				if (m >= pages[page].MeshletCount() || used[page][m]++ != 0u) return fail("cluster " + std::to_string(m) + " of page " + std::to_string(page) + " missing or used twice");
				const CLodCache::TriangleMeshlet meshlet = pages[page].Meshlet(m);
				if (meshlet.vertexCount > MS_MESHLET_SIZE || meshlet.triangleCount > MS_MESHLET_SIZE || meshlet.triangleCount == 0u) {
					return fail("cluster of " + std::to_string(meshlet.vertexCount) + " vertices " + std::to_string(meshlet.triangleCount) + " triangles");
				}
				if (meshlet.refinedGroup != segment.refinedGroup) return fail("cluster and segment differ in refined group");
				Cluster cluster;
				cluster.group = g;
				cluster.segment = s;
				cluster.refined = segment.refinedGroup;
				cluster.bounds = meshlet.descriptor.bounds;
				result.hasNormals = pages[page].HasNormals();
				result.hasTangents = pages[page].HasTangentFrames();
				result.hasColors = pages[page].HasColors();
				for (uint32_t v = 0; v < meshlet.vertexCount; ++v) {
					Vertex vertex;
					vertex.position = pages[page].Position(meshlet, v);
					if (result.hasNormals) vertex.normal = pages[page].Normal(meshlet, v);
					if (result.hasTangents) vertex.tangent = pages[page].Tangent(meshlet, v);
					if (result.hasColors) vertex.color = pages[page].Color(meshlet, v);
					if (pages[page].AttributeSetCount() > 0u) vertex.uv = pages[page].Attribute(m, meshlet, 0u, v);
					if (pages[page].AttributeSetCount() > 1u) vertex.scalar = pages[page].Attribute(m, meshlet, 1u, v).x;
					cluster.vertices.push_back(vertex);
				}
				for (uint32_t t = 0; t < meshlet.triangleCount; ++t) {
					const auto triangle = pages[page].Triangle(meshlet, t);
					for (const uint8_t corner : triangle) {
						if (corner >= meshlet.vertexCount) return fail("a triangle names vertex " + std::to_string(corner) + " of " + std::to_string(meshlet.vertexCount));
					}
					cluster.triangles.push_back(triangle);
				}
				result.clusters.push_back(std::move(cluster));
			}
		}
	}
	for (size_t i = 0; i < used.size(); ++i) {
		if (std::count(used[i].begin(), used[i].end(), uint8_t{ 0 }) != 0) return fail("page " + std::to_string(i) + " has a cluster no segment draws");
	}
	return result;
}

using PointKey = std::array<uint32_t, 3>;
PointKey KeyOf(XMFLOAT3 p) { return { std::bit_cast<uint32_t>(p.x + 0.0f), std::bit_cast<uint32_t>(p.y + 0.0f), std::bit_cast<uint32_t>(p.z + 0.0f) }; }
struct PointHash {
	size_t operator()(const PointKey& k) const { return static_cast<size_t>((k[0] * 0x9E3779B97F4A7C15ull ^ k[1]) * 0xBF58476D1CE4E5B9ull ^ k[2] * 0x94D049BB133111EBull); }
};

struct Points {
	std::unordered_map<PointKey, uint32_t, PointHash> ids;
	uint32_t Id(XMFLOAT3 p) { return ids.try_emplace(KeyOf(p), static_cast<uint32_t>(ids.size())).first->second; }
};

using PointTriangle = std::array<uint32_t, 3>;

// The first directed edge without its reverse. counts: as many of one as of the other, else only that both exist.
bool FindOpenEdge(const std::vector<const std::vector<PointTriangle>*>& surfaces, bool counts, std::pair<uint32_t, uint32_t>& edge, int& balance)
{
	std::unordered_map<uint64_t, int> edges;
	for (const auto* triangles : surfaces) {
		for (const PointTriangle& t : *triangles) {
			for (uint32_t k = 0; k < 3u; ++k) ++edges[static_cast<uint64_t>(t[k]) << 32u | t[(k + 1u) % 3u]];
		}
	}
	for (const auto& [key, count] : edges) {
		const auto reverse = edges.find(key << 32u | key >> 32u);
		const int other = reverse == edges.end() ? 0 : reverse->second;
		if (counts ? other != count : other == 0) {
			edge = { static_cast<uint32_t>(key >> 32u), static_cast<uint32_t>(key) };
			balance = count - other;
			return true;
		}
	}
	return false;
}

struct View {
	bool perspective = false;
	XMFLOAT3 eye{}, forward{ 0.0f, 0.0f, 1.0f };
	float scale = 1.0f, zNear = 0.01f, threshold = 0.0f;

	float Projected(XMFLOAT3 center, float radius, float error) const
	{
		if (!perspective) return error;
		return error * scale / (std::max)(Dot(Sub(center, eye), forward) - radius, zNear);
	}
	bool TooCoarse(const ClusterLODGroup& group) const // the group's simplified form errs too much: draw its clusters or finer ones
	{
		return Projected({ group.bounds.center[0], group.bounds.center[1], group.bounds.center[2] }, group.bounds.radius, group.bounds.error) > threshold;
	}
	bool Draws(const ClusterLODPrebuiltData& data, uint32_t group, int32_t refined) const
	{
		return TooCoarse(data.groups[group]) && (refined < 0 || !TooCoarse(data.groups[refined]));
	}
};

std::vector<View> Views(const ClusterLODPrebuiltData& data, const Mesh& mesh, Random& random)
{
	std::set<float> errors;
	for (const ClusterLODGroup& group : data.groups) {
		if (group.bounds.error < 1.0e19f) errors.insert(group.bounds.error);
	}
	const std::vector<float> sorted(errors.begin(), errors.end());
	std::vector<View> views(1);
	views[0].threshold = -1.0f; // the source
	const auto some = [&] {
		if (sorted.empty()) return 0.0f;
		return sorted[random.Below(static_cast<uint32_t>(sorted.size()))] * (random.Chance(50) ? 1.0f : 0.5f + random.Unit());
	};
	for (int i = 0; i < 10; ++i) views.push_back({ .threshold = some() });
	if (!sorted.empty()) views.push_back({ .threshold = sorted.back() }); // the roots
	const XMFLOAT4 sphere = data.objectBoundingSphere.sphere;
	for (int i = 0; i < 6 && !mesh.vertices.empty(); ++i) {
		View view;
		view.perspective = true;
		const XMFLOAT3 at = mesh.vertices[random.Below(static_cast<uint32_t>(mesh.vertices.size()))].position;
		const XMFLOAT3 direction = Normalize({ random.Signed(), random.Signed(), random.Signed() });
		const float distance = sphere.w * 2.0f * random.Unit();
		view.eye = { at.x - direction.x * distance, at.y - direction.y * distance, at.z - direction.z * distance };
		view.forward = direction;
		view.zNear = (std::max)(sphere.w * 1.0e-3f, 1.0e-20f);
		view.scale = (std::max)(sphere.w, 1.0e-20f);
		view.threshold = some();
		views.push_back(view);
	}
	return views;
}

std::string Describe(const View& view)
{
	char text[160];
	std::snprintf(text, sizeof(text), "%s threshold %.9g eye (%g %g %g)", view.perspective ? "perspective" : "fixed", view.threshold, view.eye.x, view.eye.y, view.eye.z);
	return text;
}

// ---- Properties: each returns an empty string, or what is wrong.

struct Built {
	Mesh mesh;
	Options options;
	ClusterLODPrebuildArtifacts artifacts;
	Decoded decoded;
};

std::string CheckCuts(const Built& b, uint64_t seed)
{
	const ClusterLODPrebuiltData& data = b.artifacts.prebuiltData;
	Points points;
	std::vector<std::vector<PointTriangle>> triangles(b.decoded.clusters.size());
	for (size_t c = 0; c < triangles.size(); ++c) {
		const Cluster& cluster = b.decoded.clusters[c];
		std::vector<uint32_t> ids;
		for (const Vertex& v : cluster.vertices) ids.push_back(points.Id(v.position));
		for (const auto& t : cluster.triangles) {
			const PointTriangle p{ ids[t[0]], ids[t[1]], ids[t[2]] };
			if (p[0] != p[1] && p[1] != p[2] && p[2] != p[0]) triangles[c].push_back(p);
		}
	}
	Random random(seed ^ 0x77u);
	for (const View& view : Views(data, b.mesh, random)) {
		std::vector<const std::vector<PointTriangle>*> drawn;
		for (size_t c = 0; c < triangles.size(); ++c) {
			if (view.Draws(data, b.decoded.clusters[c].group, b.decoded.clusters[c].refined)) drawn.push_back(&triangles[c]);
		}
		std::pair<uint32_t, uint32_t> edge;
		int balance = 0;
		if (FindOpenEdge(drawn, !b.options.sloppy, edge, balance)) {
			PointKey from{};
			for (const auto& [key, id] : points.ids) if (id == edge.first) from = key;
			char text[400];
			std::snprintf(text, sizeof(text), "expected a closed cut, got a directed edge with %d more uses than its reverse, at (%g %g %g), %zu clusters drawn, %s",
				balance, std::bit_cast<float>(from[0]), std::bit_cast<float>(from[1]), std::bit_cast<float>(from[2]), drawn.size(), Describe(view).c_str());
			return text;
		}
	}
	return {};
}

float Outside(XMFLOAT3 p, XMFLOAT4 sphere) { return Length(Sub(p, { sphere.x, sphere.y, sphere.z })) - sphere.w; }
// What single precision loses around such a sphere.
float Slack(XMFLOAT4 sphere) { return 2.0e-4f * sphere.w + 2.0e-6f * (std::fabs(sphere.x) + std::fabs(sphere.y) + std::fabs(sphere.z)); }

// The vertices of the cluster's triangles that cover something. The builder's spheres (meshopt_computeClusterBounds) promise nothing of
// a cluster whose triangles all have no area: it gets a sphere of radius 0 at the origin. That can cull what draws nothing anyway, and
// the spheres above it only grow by it.
std::vector<uint8_t> CoveringVertices(const Cluster& cluster)
{
	std::vector<uint8_t> covering(cluster.vertices.size(), 0u);
	for (const auto& t : cluster.triangles) {
		const XMFLOAT3 a = cluster.vertices[t[0]].position, ab = Sub(cluster.vertices[t[1]].position, a), ac = Sub(cluster.vertices[t[2]].position, a);
		const float edge = (std::max)({ Dot(ab, ab), Dot(ac, ac), Dot(Sub(ab, ac), Sub(ab, ac)) });
		// Above what rounding makes of three points on a line.
		if (Length(Cross(ab, ac)) > 1.0e-5f * edge) covering[t[0]] = covering[t[1]] = covering[t[2]] = 1u;
	}
	return covering;
}

std::string CheckHierarchy(const Built& b)
{
	const ClusterLODPrebuiltData& data = b.artifacts.prebuiltData;
	char text[400];
	std::vector<float> parentError(data.groups.size(), -1.0f);
	const auto sphereOf = [&](uint32_t g) {
		const auto& bounds = data.groups[g].bounds;
		return XMFLOAT4{ bounds.center[0], bounds.center[1], bounds.center[2], bounds.radius };
	};
	for (uint32_t g = 0; g < data.groups.size(); ++g) {
		const ClusterLODGroup& group = data.groups[g];
		const XMFLOAT4 sphere = sphereOf(g);
		if (!Finite({ sphere.x, sphere.y, sphere.z }) || !std::isfinite(sphere.w) || sphere.w < 0.0f || std::isnan(group.bounds.error) || group.bounds.error < 0.0f) {
			std::snprintf(text, sizeof(text), "expected group %u finite, got radius %g error %g", g, sphere.w, group.bounds.error);
			return text;
		}
		for (uint32_t s = group.firstSegment; s < group.firstSegment + group.segmentCount; ++s) {
			const int32_t r = data.segments[s].refinedGroup;
			if (r < 0) continue;
			if (static_cast<uint32_t>(r) >= data.groups.size() || data.groups[r].depth >= group.depth) {
				std::snprintf(text, sizeof(text), "expected group %u's finer group %d at a smaller depth", g, r);
				return text;
			}
			parentError[r] = (std::max)(parentError[r], group.bounds.error);
			if (group.bounds.error < data.groups[r].bounds.error) {
				std::snprintf(text, sizeof(text), "expected group %u's error at least its finer group %d's %.9g, got %.9g", g, r, data.groups[r].bounds.error, group.bounds.error);
				return text;
			}
			const XMFLOAT4 inner = sphereOf(static_cast<uint32_t>(r));
			const float out = Outside({ inner.x, inner.y, inner.z }, sphere) + inner.w;
			if (out > Slack(sphere)) {
				std::snprintf(text, sizeof(text), "expected group %u's sphere (radius %g) to hold its finer group %d's, got %g outside", g, sphere.w, r, out);
				return text;
			}
		}
	}
	for (uint32_t g = 0; g < data.groups.size(); ++g) {
		const float expected = parentError[g] < 0.0f ? FLT_MAX : parentError[g];
		if (data.groups[g].maxParentError != expected) {
			std::snprintf(text, sizeof(text), "expected group %u's largest parent error %.9g, got %.9g", g, expected, data.groups[g].maxParentError);
			return text;
		}
		if (parentError[g] < 0.0f && data.groups[g].bounds.error < 1.0e19f) {
			std::snprintf(text, sizeof(text), "group %u has error %g and no group draws its simplified form", g, data.groups[g].bounds.error);
			return text;
		}
	}
	for (const Cluster& cluster : b.decoded.clusters) {
		const XMFLOAT4 group = sphereOf(cluster.group);
		const std::vector<uint8_t> covering = CoveringVertices(cluster);
		for (size_t i = 0; i < cluster.vertices.size(); ++i) {
			if (covering[i] == 0u) continue;
			const Vertex& v = cluster.vertices[i];
			struct { const char* name; XMFLOAT4 sphere; bool applies; } holders[] = {
				{ "cluster", cluster.bounds, true },
				{ "segment", data.segmentBounds[cluster.segment].sphere, true },
				{ "object", data.objectBoundingSphere.sphere, true },
				{ "group", group, cluster.refined < 0 }, // a coarser cluster's error sphere is its finer groups', not its own
			};
			for (const auto& holder : holders) {
				const float out = Outside(v.position, holder.sphere);
				if (holder.applies && !(out <= Slack(holder.sphere))) {
					std::snprintf(text, sizeof(text), "expected the %s sphere (radius %g) of a cluster in group %u segment %u to hold its vertices, got one %g outside", holder.name,
						holder.sphere.w, cluster.group, cluster.segment, out);
					return text;
				}
			}
		}
	}
	return {};
}

std::string CheckTraversal(const Built& b, uint64_t seed)
{
	const ClusterLODPrebuiltData& data = b.artifacts.prebuiltData;
	char text[400];
	if (data.nodes.empty()) return "expected a traversal tree, got no nodes";
	// Every node is reached once, and the culling spheres above a segment hold its vertices.
	std::vector<uint32_t> segmentLeaves(data.segments.size(), 0u), visits(data.nodes.size(), 0u);
	std::vector<std::vector<uint32_t>> paths(data.segments.size());
	std::vector<std::vector<uint32_t>> stack{ { 0u } };
	while (!stack.empty()) {
		std::vector<uint32_t> path = std::move(stack.back());
		stack.pop_back();
		const uint32_t index = path.back();
		if (index >= data.nodes.size() || visits[index]++ != 0u) {
			std::snprintf(text, sizeof(text), "expected a tree, got node %u of %zu out of range or reached twice", index, data.nodes.size());
			return text;
		}
		const ClusterLODNode& node = data.nodes[index];
		if (node.range.isGroup == 0u) {
			for (uint32_t child = 0; child <= node.range.countMinusOne; ++child) {
				stack.push_back(path);
				stack.back().push_back(node.range.indexOrOffset + child);
			}
		} else if (node.range.isGroup == 2u && node.range.indexOrOffset < data.segments.size()) {
			++segmentLeaves[node.range.indexOrOffset];
			paths[node.range.indexOrOffset] = path;
		}
	}
	for (const Cluster& cluster : b.decoded.clusters) {
		if (segmentLeaves[cluster.segment] != 1u) {
			std::snprintf(text, sizeof(text), "expected one leaf for segment %u, got %u", cluster.segment, segmentLeaves[cluster.segment]);
			return text;
		}
		const std::vector<uint8_t> covering = CoveringVertices(cluster);
		for (const uint32_t n : paths[cluster.segment]) {
			const XMFLOAT4 sphere = data.nodes[n].traversalMetric.cullingSphere;
			for (size_t i = 0; i < cluster.vertices.size(); ++i) {
				if (covering[i] == 0u) continue;
				const Vertex& v = cluster.vertices[i];
				if (!(Outside(v.position, sphere) <= Slack(sphere))) {
					std::snprintf(text, sizeof(text), "expected node %u's culling sphere (radius %g) to hold segment %u, got a vertex %g outside", n, sphere.w, cluster.segment,
						Outside(v.position, sphere));
					return text;
				}
			}
		}
	}
	Random random(seed ^ 0x99u);
	for (const View& view : Views(data, b.mesh, random)) {
		std::vector<uint8_t> found(data.segments.size(), 0u);
		std::vector<uint32_t> open{ 0u };
		while (!open.empty()) {
			const ClusterLODNode& node = data.nodes[open.back()];
			open.pop_back();
			const XMFLOAT4 sphere = node.traversalMetric.lodBoundingSphere;
			if (!(view.Projected({ sphere.x, sphere.y, sphere.z }, sphere.w, node.traversalMetric.maxQuadricError) > view.threshold)) continue;
			if (node.range.isGroup == 0u) {
				for (uint32_t child = 0; child <= node.range.countMinusOne; ++child) open.push_back(node.range.indexOrOffset + child);
			} else if (node.range.isGroup == 2u) {
				const int32_t refined = data.segments[node.range.indexOrOffset].refinedGroup;
				if (refined < 0 || !view.TooCoarse(data.groups[refined])) found[node.range.indexOrOffset] = 1u;
			}
		}
		for (const Cluster& cluster : b.decoded.clusters) {
			const bool expected = view.Draws(data, cluster.group, cluster.refined);
			if (expected != (found[cluster.segment] != 0u)) {
				std::snprintf(text, sizeof(text), "expected segment %u of group %u %s, traversal says the opposite, %s", cluster.segment, cluster.group, expected ? "drawn" : "not drawn",
					Describe(view).c_str());
				return text;
			}
		}
	}
	return {};
}

// Whether two vertices match within what the page formats state: normals of 16 bits an axis, UVs of 1/65535, 8-bit colours.
const char* Differs(const Vertex& source, const Vertex& page, const Built& b)
{
	if (b.decoded.hasNormals && Length(Sub(Normalize(source.normal), page.normal)) > 1.0e-3f) return "normal";
	if ((b.options.flags & kVertexTangents) != 0u && b.decoded.hasTangents) {
		if (Length(Sub({ source.tangent.x, source.tangent.y, source.tangent.z }, { page.tangent.x, page.tangent.y, page.tangent.z })) > 3.0e-3f) return "tangent";
		if ((source.tangent.w < 0.0f) != (page.tangent.w < 0.0f)) return "tangent sign";
	}
	if ((b.options.flags & kVertexTexcoords) != 0u) {
		if (std::fabs(source.uv.x - page.uv.x) > 2.0e-5f || std::fabs(source.uv.y - page.uv.y) > 2.0e-5f) return "texture coordinate";
		if (std::fabs(source.scalar - page.scalar) > 2.0e-5f) return "one-component attribute";
	}
	if ((b.options.flags & kVertexColors) != 0u) {
		if (std::fabs(source.color.x - page.color.x) > 0.0021f || std::fabs(source.color.y - page.color.y) > 0.0021f || std::fabs(source.color.z - page.color.z) > 0.0021f) return "colour";
	}
	return nullptr;
}

std::string CheckTerminal(const Built& b)
{
	char text[400];
	using Key = std::array<PointKey, 3>;
	const auto rotated = [](std::array<const Vertex*, 3> v) {
		Key best{};
		std::array<const Vertex*, 3> order{};
		for (uint32_t r = 0; r < 3u; ++r) {
			const std::array<const Vertex*, 3> turned{ v[r], v[(r + 1u) % 3u], v[(r + 2u) % 3u] };
			const Key key{ KeyOf(turned[0]->position), KeyOf(turned[1]->position), KeyOf(turned[2]->position) };
			if (r == 0u || key < best) {
				best = key;
				order = turned;
			}
		}
		return std::pair(best, order);
	};
	std::map<Key, std::vector<std::array<const Vertex*, 3>>> source;
	size_t expected = 0, got = 0;
	const auto degenerate = [](const Key& k) { return k[0] == k[1] || k[1] == k[2] || k[0] == k[2]; };
	for (size_t i = 0; i + 2u < b.mesh.indices.size(); i += 3u) {
		const auto [key, corners] = rotated({ &b.mesh.vertices[b.mesh.indices[i]], &b.mesh.vertices[b.mesh.indices[i + 1u]], &b.mesh.vertices[b.mesh.indices[i + 2u]] });
		if (degenerate(key)) continue;
		source[key].push_back(corners);
		++expected;
	}
	for (const Cluster& cluster : b.decoded.clusters) {
		if (cluster.refined >= 0) continue;
		for (const auto& t : cluster.triangles) {
			const auto [key, corners] = rotated({ &cluster.vertices[t[0]], &cluster.vertices[t[1]], &cluster.vertices[t[2]] });
			if (degenerate(key)) continue;
			++got;
			const auto found = source.find(key);
			if (found == source.end() || found->second.empty()) {
				std::snprintf(text, sizeof(text), "expected the source's triangles, got one at (%g %g %g) that is not left in it", corners[0]->position.x, corners[0]->position.y,
					corners[0]->position.z);
				return text;
			}
			const char* why = nullptr;
			auto match = found->second.end();
			for (auto it = found->second.begin(); it != found->second.end() && match == found->second.end(); ++it) {
				const char* difference = nullptr;
				for (uint32_t k = 0; k < 3u && !difference; ++k) difference = Differs(*(*it)[k], *corners[k], b);
				if (!difference) match = it;
				else why = difference;
			}
			if (match == found->second.end()) {
				const Vertex& s = *found->second.front()[0];
				const Vertex& p = *corners[0];
				std::snprintf(text, sizeof(text), "expected the source's %s at (%g %g %g); first corner: normal (%g %g %g) / (%g %g %g), uv (%.7g %.7g) / (%.7g %.7g), scalar %.7g / %.7g", why,
					p.position.x, p.position.y, p.position.z, s.normal.x, s.normal.y, s.normal.z, p.normal.x, p.normal.y, p.normal.z, s.uv.x, s.uv.y, p.uv.x, p.uv.y, s.scalar, p.scalar);
				return text;
			}
			found->second.erase(match);
		}
	}
	if (got != expected) {
		std::snprintf(text, sizeof(text), "expected %zu terminal triangles, got %zu", expected, got);
		return text;
	}
	return {};
}

std::string CheckAttributes(const Built& b)
{
	char text[300];
	constexpr float kInfinity = (std::numeric_limits<float>::max)();
	float low[6], high[6];
	std::fill(std::begin(low), std::end(low), kInfinity);
	std::fill(std::begin(high), std::end(high), -kInfinity);
	const auto values = [](const Vertex& v) { return std::array<float, 6>{ v.position.x, v.position.y, v.position.z, v.uv.x, v.uv.y, v.scalar }; };
	for (const uint32_t index : b.mesh.indices) {
		const auto v = values(b.mesh.vertices[index]);
		for (uint32_t k = 0; k < 6u; ++k) {
			low[k] = (std::min)(low[k], v[k]);
			high[k] = (std::max)(high[k], v[k]);
		}
	}
	constexpr const char* kNames[6] = { "position x", "position y", "position z", "u", "v", "scalar" };
	float diagonal = 0.0f, largest = 0.0f;
	for (uint32_t k = 0; k < 3u; ++k) {
		diagonal += (high[k] - low[k]) * (high[k] - low[k]);
		largest = (std::max)({ largest, std::fabs(low[k]), std::fabs(high[k]) });
	}
	diagonal = std::sqrt(diagonal);
	for (const Cluster& cluster : b.decoded.clusters) {
		for (const Vertex& v : cluster.vertices) {
			const auto value = values(v);
			for (uint32_t k = 0; k < 6u; ++k) {
				if (k >= 3u && (b.options.flags & kVertexTexcoords) == 0u) break;
				// Moved vertices may leave the source's box a little; by a quarter of the mesh they no longer stand for it.
				const float room = k < 3u ? 0.25f * diagonal + 1.0e-6f * largest : 1.0f * (high[k] - low[k]) + 1.0e-4f;
				if (!std::isfinite(value[k]) || value[k] < low[k] - room || value[k] > high[k] + room) {
					std::snprintf(text, sizeof(text), "expected %s in [%g, %g], got %g in a cluster of group %u refining %d", kNames[k], low[k], high[k], value[k], cluster.group, cluster.refined);
					return text;
				}
			}
			const float normal = Length(v.normal);
			if (b.decoded.hasNormals && !(normal > 0.98f && normal < 1.02f)) {
				std::snprintf(text, sizeof(text), "expected a unit normal, got length %g in group %u", normal, cluster.group);
				return text;
			}
			const float tangent = Length({ v.tangent.x, v.tangent.y, v.tangent.z });
			if (b.decoded.hasTangents && !(tangent > 0.98f && tangent < 1.02f && std::fabs(v.tangent.w) == 1.0f)) {
				std::snprintf(text, sizeof(text), "expected a unit tangent, got length %g sign %g in group %u", tangent, v.tangent.w, cluster.group);
				return text;
			}
			if (b.decoded.hasColors && !(v.color.x >= 0.0f && v.color.x <= 1.0f && v.color.y >= 0.0f && v.color.y <= 1.0f && v.color.z >= 0.0f && v.color.z <= 1.0f)) {
				return "expected colours in [0, 1]";
			}
		}
	}
	return {};
}

// ---- Task runners

class ThreadRunner final : public ITaskRunner {
public:
	explicit ThreadRunner(uint32_t threads) : m_threads(threads) {}
	void ParallelFor(std::string_view, std::size_t count, const std::function<void(std::size_t)>& body) override
	{
		std::atomic<std::size_t> next{ 0 };
		std::exception_ptr error;
		std::atomic<bool> failed{ false };
		const auto work = [&] {
			for (std::size_t i = next.fetch_add(1); i < count; i = next.fetch_add(1)) {
				try {
					body(i);
				} catch (...) {
					if (!failed.exchange(true)) error = std::current_exception();
				}
			}
		};
		// Nested loops run where they are: the threads stay bounded.
		thread_local bool inside = false;
		if (inside || count < 2u) {
			work();
		} else {
			std::vector<std::thread> threads;
			for (uint32_t t = 0; t < m_threads; ++t) {
				threads.emplace_back([&] {
					inside = true;
					work();
				});
			}
			for (std::thread& thread : threads) thread.join();
		}
		if (error) std::rethrow_exception(error);
	}

private:
	uint32_t m_threads;
};

class BackwardsRunner final : public ITaskRunner {
public:
	void ParallelFor(std::string_view, std::size_t count, const std::function<void(std::size_t)>& body) override
	{
		for (std::size_t i = count; i-- > 0;) body(i);
	}
};

struct ScopedRunner {
	explicit ScopedRunner(ITaskRunner* runner) { SetTaskRunner(runner); }
	~ScopedRunner() { SetTaskRunner(nullptr); }
};

template <typename T>
bool SameBytes(const std::vector<T>& a, const std::vector<T>& b)
{
	return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

std::string Compare(const ClusterLODPrebuildArtifacts& a, const ClusterLODPrebuildArtifacts& b)
{
	const ClusterLODPrebuiltData &x = a.prebuiltData, &y = b.prebuiltData;
	if (!SameBytes(x.groups, y.groups)) return "groups (" + std::to_string(x.groups.size()) + " / " + std::to_string(y.groups.size()) + ")";
	if (!SameBytes(x.segments, y.segments)) return "segments";
	if (!SameBytes(x.segmentBounds, y.segmentBounds)) return "segment bounds";
	if (!SameBytes(x.nodes, y.nodes)) return "nodes";
	if (!SameBytes(x.groupPageReferences, y.groupPageReferences) || !SameBytes(x.groupPageReferenceOffsets, y.groupPageReferenceOffsets)) return "page references";
	if (std::memcmp(&x.objectBoundingSphere, &y.objectBoundingSphere, sizeof(x.objectBoundingSphere)) != 0) return "object sphere";
	if (a.cacheBuildData.meshPageBlobs != b.cacheBuildData.meshPageBlobs) return "page bytes";
	return {};
}

std::string CheckDeterminism(const Built& b)
{
	ThreadRunner two(2u), many(7u);
	BackwardsRunner backwards;
	const std::pair<const char*, ITaskRunner*> runners[] = { { "again", nullptr }, { "2 threads", &two }, { "7 threads", &many }, { "backwards", &backwards } };
	for (const auto& [name, runner] : runners) {
		const ScopedRunner scope(runner);
		const std::string difference = Compare(b.artifacts, Build(b.mesh, b.options));
		if (!difference.empty()) return "expected the bytes of the build on one thread, got other " + difference + " from the build '" + name + "'";
	}
	return {};
}

// ---- Degenerate inputs

constexpr uint32_t kDegenerateKinds = 14u;

Mesh DegenerateMesh(uint64_t seed)
{
	Random random(seed);
	Mesh mesh;
	const uint32_t kind = static_cast<uint32_t>(seed % kDegenerateKinds);
	const auto add = [&](XMFLOAT3 p) {
		Vertex v;
		v.position = p;
		v.normal = Normalize({ random.Signed(), random.Signed(), 1.0f });
		v.uv = { random.Signed() * 8.0f, random.Signed() * 8.0f };
		SetFrame(v, random);
		mesh.vertices.push_back(v);
		return static_cast<uint32_t>(mesh.vertices.size() - 1u);
	};
	const auto point = [&] { return XMFLOAT3{ random.Signed(), random.Signed(), random.Signed() }; };
	const char* name = "";
	switch (kind) {
	case 0: name = "no triangles, some vertices"; for (int i = 0; i < 3; ++i) add(point()); break;
	case 1: name = "one triangle"; mesh.indices = { add(point()), add(point()), add(point()) }; break;
	case 2: name = "one triangle of one vertex"; mesh.indices = { add(point()), 0u, 0u }; break;
	case 3: {
		name = "one triangle many times";
		add(point()), add(point()), add(point());
		const uint32_t copies = random.Range(2u, 700u);
		for (uint32_t i = 0; i < copies; ++i) mesh.indices.insert(mesh.indices.end(), { 0u, 1u, 2u });
		break;
	}
	case 4: {
		name = "both sides of the same triangles";
		const uint32_t count = random.Range(1u, 400u);
		for (uint32_t i = 0; i < count; ++i) {
			const uint32_t a = add(point()), b = add(point()), c = add(point());
			mesh.indices.insert(mesh.indices.end(), { a, b, c, a, c, b });
		}
		break;
	}
	case 5: {
		name = "every vertex at one point";
		const XMFLOAT3 p = point();
		const uint32_t count = random.Range(3u, 600u);
		for (uint32_t i = 0; i < count; ++i) mesh.indices.push_back(add(p));
		mesh.indices.resize(count / 3u * 3u);
		break;
	}
	case 6: {
		name = "every vertex on one line";
		const uint32_t count = random.Range(1u, 300u) * 3u;
		for (uint32_t i = 0; i < count; ++i) mesh.indices.push_back(add({ random.Signed(), 0.0f, 0.0f }));
		break;
	}
	case 7: {
		name = "a fan around one vertex";
		const uint32_t count = random.Range(130u, 900u);
		add({});
		for (uint32_t i = 0; i <= count; ++i) {
			const float angle = 6.28f * static_cast<float>(i) / static_cast<float>(count);
			add({ std::cos(angle), std::sin(angle), 0.0f });
			if (i > 0u) mesh.indices.insert(mesh.indices.end(), { 0u, i, i + 1u });
		}
		break;
	}
	case 8: {
		name = "slivers";
		const uint32_t count = random.Range(1u, 500u);
		for (uint32_t i = 0; i < count; ++i) {
			const XMFLOAT3 p = point();
			mesh.indices.insert(mesh.indices.end(), { add(p), add({ p.x + 1.0f, p.y, p.z }), add({ p.x + random.Unit(), p.y + 1.0e-7f, p.z }) });
		}
		break;
	}
	case 9: {
		name = "separate triangles";
		const uint32_t count = random.Range(1u, 900u);
		for (uint32_t i = 0; i < count; ++i) {
			const XMFLOAT3 p = point();
			for (int k = 0; k < 3; ++k) mesh.indices.push_back(add({ p.x + 0.05f * random.Signed(), p.y + 0.05f * random.Signed(), p.z + 0.05f * random.Signed() }));
		}
		break;
	}
	case 10: {
		name = "random indices, some repeated within a triangle, some vertices unused";
		const uint32_t vertices = random.Range(3u, 200u), triangles = random.Range(1u, 700u);
		for (uint32_t i = 0; i < vertices; ++i) add(point());
		for (uint32_t i = 0; i < triangles * 3u; ++i) mesh.indices.push_back(random.Below((std::max)(1u, vertices * 3u / 4u)));
		break;
	}
	case 11: {
		name = "one tiny body far from a large one";
		AddCube(mesh, 6u, 1.0f, [](XMFLOAT3 p) { return XMFLOAT3{ p.x * 1000.0f, p.y * 1000.0f, p.z * 1000.0f }; }, random);
		AddCube(mesh, 6u, 1.0f, [](XMFLOAT3 p) { return XMFLOAT3{ p.x * 0.01f + 4000.0f, p.y * 0.01f, p.z * 0.01f }; }, random);
		break;
	}
	case 12: {
		name = "around the cluster size";
		const uint32_t triangles = random.Range(MS_MESHLET_SIZE - 2u, MS_MESHLET_SIZE + 2u);
		add({ 0.0f, 0.0f, 0.0f }), add({ 0.0f, 1.0f, 0.0f });
		for (uint32_t i = 0; i < triangles; ++i) {
			add({ static_cast<float>(i / 2u + 1u), static_cast<float>(i % 2u), 0.0f });
			if (i % 2u == 0u) mesh.indices.insert(mesh.indices.end(), { i, i + 2u, i + 1u });
			else mesh.indices.insert(mesh.indices.end(), { i, i + 1u, i + 2u });
		}
		break;
	}
	default: {
		name = "very large and very small coordinates";
		const float scale = random.Chance(50) ? 1.0e6f : 1.0e-6f;
		AddCube(mesh, random.Range(1u, 10u), 0.5f, [=](XMFLOAT3 p) { return XMFLOAT3{ p.x * scale + 0.0f, p.y * scale + 0.0f, p.z * scale + 0.0f }; }, random);
		break;
	}
	}
	mesh.text = "seed " + std::to_string(seed) + " '" + name + "': " + std::to_string(mesh.vertices.size()) + " vertices " + std::to_string(mesh.indices.size() / 3u) + " triangles";
	return mesh;
}

std::string CheckDegenerate(const Built& b, uint64_t seed)
{
	if (b.mesh.indices.empty()) {
		return b.decoded.clusters.empty() ? std::string() : "expected no clusters from no triangles, got " + std::to_string(b.decoded.clusters.size());
	}
	// "Every triangle has no area" may build nothing or something; what it builds is held to the same rules, but for the spheres of
	// triangles without area (CoveringVertices).
	if (std::string error = CheckTerminal(b); !error.empty()) return error;
	if (b.decoded.clusters.empty()) return {};
	if (std::string error = CheckHierarchy(b); !error.empty()) return error;
	if (std::string error = CheckTraversal(b, seed); !error.empty()) return error;
	return CheckAttributes(b);
}

// ---- Running

struct Property {
	const char* id;
	uint32_t count;
	uint32_t resolution; // of the largest closed mesh
	std::function<std::string(const Built&, uint64_t)> check;
};

std::string RunCase(const Property& property, const Case& c, std::string* text)
{
	Built b;
	const bool degenerate = std::string_view(property.id) == "degenerate";
	b.mesh = degenerate ? DegenerateMesh(c.seed) : ClosedMesh(c);
	b.options = RandomOptions(c.seed);
	if (text) *text = b.mesh.text + b.options.text;
	try {
		b.artifacts = Build(b.mesh, b.options);
		b.decoded = Decode(b.artifacts);
		if (!b.decoded.error.empty()) return "expected readable pages, got " + b.decoded.error;
		return property.check(b, c.seed);
	} catch (const std::exception& error) {
		return std::string("expected a build, got the exception ") + error.what();
	}
}

// The checks see what they are made to see.
int Control()
{
	Built b;
	Case c;
	for (c.seed = 1; c.seed < 200u; ++c.seed) {
		c.resolution = 16u;
		b.mesh = ClosedMesh(c);
		b.options = RandomOptions(c.seed);
		if (b.mesh.text.find("kind 0") != std::string::npos && !b.options.sloppy) break;
	}
	b.artifacts = Build(b.mesh, b.options);
	b.decoded = Decode(b.artifacts);
	if (!b.decoded.error.empty() || b.artifacts.prebuiltData.groups.size() < 3u) {
		std::printf("CONTROL FAILED: a torus builds several groups: %s (%zu groups)\n", b.decoded.error.c_str(), b.artifacts.prebuiltData.groups.size());
		return kBroken;
	}
	Built missing = b;
	const auto terminal = std::find_if(missing.decoded.clusters.begin(), missing.decoded.clusters.end(), [](const Cluster& cluster) { return cluster.refined < 0; });
	terminal->triangles.pop_back();
	Built moved = b;
	for (Cluster& cluster : moved.decoded.clusters) cluster.bounds.w *= 0.5f;
	Built stale = b;
	for (ClusterLODGroup& group : stale.artifacts.prebuiltData.groups) if (group.bounds.error < 1.0e19f) group.bounds.error = 1.0f / (1.0f + group.bounds.error);
	if (CheckCuts(missing, 1u).empty() || CheckTerminal(missing).empty() || CheckHierarchy(moved).empty() || CheckHierarchy(stale).empty()) {
		std::puts("CONTROL FAILED: a removed triangle, a halved sphere or reversed errors are not noticed");
		return kBroken;
	}
	std::puts("CONTROL ok");
	return kPass;
}

int Run(int argc, char** argv)
{
	const Property properties[] = {
		{ "cuts", 60u, 26u, CheckCuts },
		{ "hierarchy", 60u, 26u, [](const Built& b, uint64_t) { return CheckHierarchy(b); } },
		{ "traversal", 60u, 26u, CheckTraversal },
		{ "terminal", 60u, 26u, [](const Built& b, uint64_t) { return CheckTerminal(b); } },
		{ "attributes", 60u, 26u, [](const Built& b, uint64_t) { return CheckAttributes(b); } },
		{ "determinism", 12u, 22u, [](const Built& b, uint64_t) { return CheckDeterminism(b); } },
		{ "degenerate", 112u, 0u, CheckDegenerate },
	};
	const std::string_view id = argc > 1 ? argv[1] : "";
	const auto property = std::find_if(std::begin(properties), std::end(properties), [&](const Property& p) { return id == p.id; });
	if (property == std::end(properties)) {
		std::puts("usage: pclod_builder_random cuts|hierarchy|traversal|terminal|attributes|determinism|degenerate [seed] [count]");
		return kBroken;
	}
	const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000u;
	const uint32_t count = argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : property->count;
	if (const int control = Control(); control != kPass) return control;

	const auto start = std::chrono::steady_clock::now();
	int failures = 0;
	uint32_t step = 0;
	for (; step < count && failures < kMaxFailures; ++step) {
		if (argc <= 3 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > kSecondsPerProperty) break;
		Case c{ seed + step, 0u };
		Random size(c.seed ^ 0x5151u);
		c.resolution = property->resolution == 0u ? 0u : size.Chance(20) ? size.Range(1u, 4u) : size.Range(5u, property->resolution);
		std::string text;
		std::string error = RunCase(*property, c, &text);
		if (error.empty()) continue;
		// The same seed at the smallest size that still fails.
		for (uint32_t smaller = 1u; smaller < c.resolution; smaller = smaller < 4u ? smaller + 1u : smaller * 3u / 2u) {
			std::string smallText;
			const std::string smallError = RunCase(*property, { c.seed, smaller }, &smallText);
			if (!smallError.empty()) {
				error = smallError;
				text = smallText;
				break;
			}
		}
		std::printf("BUG %s: %s [step %u, %s]\n", property->id, error.c_str(), step, text.c_str());
		++failures;
	}
	std::printf("%s: %u of %u cases, %d failures, first seed %llu\n", property->id, step, count, failures, static_cast<unsigned long long>(seed));
	return failures != 0 ? kBug : kPass;
}

} // namespace

int main(int argc, char** argv)
{
	int result = kBroken;
	try {
		result = Run(argc, argv);
	} catch (const std::exception& error) {
		std::printf("unexpected exception: %s\n", error.what());
	}
	std::fflush(stdout);
	return result;
}
