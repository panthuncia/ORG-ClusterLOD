#pragma once
// The scene that the walks of clodwalk_combined_test.cpp go through, and what they give.
#include <array>
#include <cstdint>
#include <vector>

#include "clodwalk_hlsl.h"

namespace clodwalk_test {

// Places in the descriptor heap. 0 is no resource.
enum Heap : uint32_t {
	kNone, kFrame, kMetadata, kRootPages, kUsedPages, kRequests, kRequestKeys, kRequestCounter, kRuntimeState, kSlab0, kSlab1, kCameras, kDepths,
	kDraws, kLateDraws, kGenerations, kReplay, kReplayState, kNodesA, kNodesB, kLeaves, kNodeCountA, kNodeCountB, kLeafCount,
	kRuns, kRunCount, kVoxelLeaves, kVoxelLeafCount, kCoarseCut, kCutGroups, kHeapSize
};

struct Draw {
	uint32_t part = 0;
	float4x4 model;
	bool covered = false; // rays draw it
	bool displaced = false;
	uint32_t late = 0; // its materials: 0 all write depth, 1 none does, 2 some do not (Test::Late says whose clusters)
};

// Everything a camera is asked, as far as it is not in the shaders' text.
enum class Test : uint32_t { ObjectFrustum, ObjectDepth, NodeFrustum, NodeDepth, NodeNewDepth, ClusterFrustum, ClusterDepth, ClusterNewDepth, Displaced, Late };

struct World {
	std::vector<std::vector<uint32_t>> heap = std::vector<std::vector<uint32_t>>(kHeapSize);
	std::vector<Draw> draws; // by draw record
	uint32_t rasterDraws = 0; // rows of kDraws
	uint32_t lateDraws = 0; // of kLateDraws: what has materials that do not write depth
	uint32_t seed = 0;
	uint32_t percent[10] = {}; // how often each Test says yes
	float errorThreshold = 1.0f;
	uint32_t errorChannel = 0;
	float appearanceWeight = 0.0f;
	uint32_t forcedLevel = 0xFFFFFFFFu;
	uint32_t capacity = 0; // of each list
	uint32_t levels = 0;
	uint32_t expansion = 1;
	bool raysKeepPages = false;

	// The same answer for the same question, in any walk.
	bool clusterDepth = true; // false: depth hides no cluster by itself

	bool Says(Test test, uint32_t a, uint32_t b, uint32_t c, uint32_t d) const
	{
		if (!clusterDepth && (test == Test::ClusterDepth || test == Test::ClusterNewDepth)) return false;
		uint64_t h = seed * 0x9E3779B97F4A7C15ull + static_cast<uint32_t>(test);
		for (const uint32_t v : { a, b, c, d }) {
			h = (h ^ v) * 0xBF58476D1CE4E5B9ull;
			h ^= h >> 29u;
		}
		return (h * 0x94D049BB133111EBull >> 33u) % 100u < percent[static_cast<uint32_t>(test)];
	}
};

using Row = std::array<uint32_t, 5>;

struct Lists {
	std::vector<Row> raster;   // triangle clusters
	std::vector<Row> late;     // triangle clusters that do not write depth
	std::vector<Row> voxels;   // voxel leaves
	std::vector<Row> rays;     // triangle clusters
	std::vector<Row> coarse;   // instances with another's clusters: draw and placement, the other's, their part
	std::vector<Row> replayed; // nodes and clusters that phase 1 gave to phase 2
	std::vector<Row> requests;
	std::vector<uint32_t> used; // the bits of kUsedPages
	uint32_t dropped = 0;
	uint32_t rasterTests = 0; // frustum and depth tests of objects, nodes and clusters
	uint32_t nodes = 0;       // nodes and leaves read
	uint32_t levelsWalked = 0; // the last level with a record, and one
	uint32_t raysAsked = 0;
};

struct Walk {
	const char* name;
	uint32_t fault; // of kFaults, 0 for none
	void (*phase1)(World&, Lists&);
	void (*phase2)(World&, Lists&); // raster's
};
std::vector<Walk>& Walks();

} // namespace clodwalk_test
