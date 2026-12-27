#pragma once

// A large surface built from pieces: one ordinary CLod mesh, whose finest levels are built piece by piece and whose coarser levels go on
// over the clusters of all pieces.
//
//   BuildClusterLODPiece     a piece alone: its clusters and its first levels, with its open edges kept. Pieces build in parallel, and a
//                            built piece can be stored (SerializeClusterLODPiece): a changed piece is built again alone.
//   FinishClusterLODPieces   the rest. Every level groups the clusters by neighbourhood anew, across pieces, so a border is kept for one
//                            level and is inside a group at the next.
//
// Pieces meet at vertices with bit-equal positions and attributes, and every open edge of a piece keeps its vertices while the piece is
// built. All cuts of the result are closed where the source is, with any groups missing: it is the ordinary cluster hierarchy, with
// ordinary groups and links. No portals and no merged parts.
//
// The result depends on the pieces and their order only, not on threads. Triangles of one material; no skinning, no voxels.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <directxmath.h>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod {

struct ClusterLODPiecewiseSettings
{
	uint32_t pieceLevels = 3;            // levels built inside a piece; each about halves its triangles
	uint32_t groupTriangles = 4096;      // about how many triangles simplify together
	float simplifyRatio = 0.5f;
	// How much a normal's change counts as distance, as a share of the group's largest side, and the least it counts for in mesh units: a
	// share alone makes the normals of small groups cheap, and the levels uneven.
	float normalWeight = 1.0f;
	float normalWeightDistance = 0.0f;
	// A level's error is the simplifier's, scaled, and at least errorGrowth times the error of what it was made from.
	float errorScale = 1.0f;
	float errorGrowth = 1.5f;
	// For a surface that never overhangs along this axis (zero: any surface): no level turns a triangle over, seen along it. The simplifier
	// allows it now and then, and the turned triangle is culled as a back face, which looks like a hole.
	DirectX::XMFLOAT3 heightAxis{ 0.0f, 0.0f, 0.0f };
	// The page format's position grid (2^-exponent mesh units), the same for every piece.
	uint32_t positionExponent = 8;
	uint32_t traversalNodeWidth = 8;
	// Finish only: rewrites a vertex a level keeps, given how far apart the vertices around it now are (its mean edge length), so that its
	// attributes can stand for that much of the surface. Leave the position as it is. Called on several threads at once. The vertices two
	// groups share are left out, and get their turn at the level that has them inside a group.
	std::function<void(std::span<std::byte> vertex, float spacing)> refitVertex;
};

// A piece's levels. Treat as opaque.
struct ClusterLODBuiltPiece
{
	struct Cluster
	{
		int32_t refinedGroup = -1; // into groups
		uint32_t firstIndex = 0;
		uint32_t indexCount = 0;
		uint32_t vertexCount = 0;
		DirectX::XMFLOAT4 sphere{};
		float error = 0.0f;
	};
	struct Group
	{
		ClusterLODGroup group{};
		ClusterLODGroupChunk chunk{};
		std::vector<ClusterLODGroupSegment> segments;
		std::vector<BoundingSphere> segmentBounds;
		std::vector<std::vector<std::byte>> pages;
	};
	uint32_t vertexFlags = 0;
	uint32_t vertexByteSize = 0;
	uint32_t levels = 0;
	uint32_t keptGroups = 0; // ClusterLODPiecewiseStats
	std::vector<Group> groups;
	// What the next level starts from.
	std::vector<std::byte> vertices;
	std::vector<uint32_t> indices;
	std::vector<Cluster> clusters;
};

struct ClusterLODPiecewiseStats
{
	uint32_t pieces = 0;
	uint32_t groups = 0;
	uint32_t levels = 0;
	uint32_t keptGroups = 0;    // groups that could not be simplified without turning triangles over, and repeat their input
	uint64_t clusters = 0;
	uint64_t triangles = 0;     // of all levels
	uint32_t rootTriangles = 0;
	double levelsMs = 0.0;      // FinishClusterLODPieces: the levels, the hierarchy, the pages
	double hierarchyMs = 0.0;
	double pagesMs = 0.0;
};

// vertices: interleaved (CLodVertexFormat.h), one per position and attributes; indices: triangles.
[[nodiscard]] ClusterLODBuiltPiece BuildClusterLODPiece(std::span<const std::byte> vertices, uint32_t vertexByteSize, uint32_t vertexFlags,
	std::span<const uint32_t> indices, const ClusterLODPiecewiseSettings& settings);

// Takes the pieces apart as it goes. Throws for no pieces, and for pieces of different vertex formats.
[[nodiscard]] ClusterLODPrebuildArtifacts FinishClusterLODPieces(std::vector<ClusterLODBuiltPiece>&& pieces,
	const ClusterLODPiecewiseSettings& settings, ClusterLODPiecewiseStats* stats = nullptr);

[[nodiscard]] std::vector<std::byte> SerializeClusterLODPiece(const ClusterLODBuiltPiece& piece);
// False for bytes that are not a whole piece of this version.
[[nodiscard]] bool DeserializeClusterLODPiece(std::span<const std::byte> bytes, ClusterLODBuiltPiece& out);

} // namespace org::clod
