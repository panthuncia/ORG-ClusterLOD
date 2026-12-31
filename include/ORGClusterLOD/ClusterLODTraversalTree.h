#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod
{
	// The node of a leaf or portal, and the branches (CLOD_BRANCH_*) its group is in.
	struct ClusterLODTraversalLeaf
	{
		ClusterLODNode node;
		uint32_t branches = 0;
	};

	struct ClusterLODTraversalTree
	{
		std::vector<ClusterLODNode> nodes;  // [0] is the top node, an internal one
		std::vector<uint8_t> branches;      // by node, those of all that is below it
	};

	// Errors at or over this are of nodes that every view opens.
	inline constexpr float kClusterLODOpenError = 1.0e8f;

	// The tree over all leaves of a mesh, whatever their level. A walk visits a node of which nothing is wanted for nothing, so what is wanted
	// alike comes together: leaves with the same sphere and errors have a node of their own, whose test is then theirs, only the
	// nodes at the top are over both branches or over portals and clusters, and the rest is split where that leaves the fewest nodes to visit, by place and
	// by error. structuralError: the least error of the top node.
	ClusterLODTraversalTree BuildClusterLODTraversalTree(
		std::span<const ClusterLODTraversalLeaf> leaves, uint32_t width, float structuralError);
}
