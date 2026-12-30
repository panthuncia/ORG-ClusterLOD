#pragma once

// Bones through a merge (ClusterLODMergeSettings::joints): the joints a node's vertices name, and what a node loses when it gives some up.

#include <cstdint>
#include <span>
#include <vector>

#include <directxmath.h>

#include <ORGClusterLOD/ClusterLODMergeHierarchy.h>

namespace org::clod::clod_detail {

class MergeSkeleton
{
public:
	// Throws when a parent is out of range or the joints have a cycle.
	explicit MergeSkeleton(std::span<const ClusterLODMergeJoint> joints);

	// How far a point of the bind pose can move against the joint's parent: what it loses at most when it follows the parent instead.
	// Infinite for a joint without a bound or without a parent.
	float LostMotion(uint32_t joint, const DirectX::XMFLOAT3& point) const;

	// Gives up joints, deepest first, while no vertex loses more than the budget: vertices of a joint that is given up follow its parent.
	// Then drops the weights whose loss still fits. Returns the most that a vertex lost.
	float Simplify(std::span<const DirectX::XMFLOAT3> positions, std::span<ClusterLODMergeInfluences> influences, float budget, uint32_t& collapsedJoints) const;

	// Poses that stand for the motion in the simplifier: each joint turned to its bound about an axis of its own (0.25 rad without a bound).
	static constexpr uint32_t kPoses = 2;
	DirectX::XMFLOAT3 PosedDisplacement(uint32_t pose, const DirectX::XMFLOAT3& position, const ClusterLODMergeInfluences& influences) const;

private:
	float RelativeMotion(uint32_t a, uint32_t b, const DirectX::XMFLOAT3& point) const;

	std::span<const ClusterLODMergeJoint> m_joints;
	std::vector<uint32_t> m_depths;
	std::vector<DirectX::XMFLOAT4X4> m_poses[kPoses]; // by joint: from the bind pose, in hierarchy space
};

}
