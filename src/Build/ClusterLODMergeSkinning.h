#pragma once

// Bones through a merge (ClusterLODMergeSettings::skeletons): how a node's simplifier sees them move.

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

	// Poses that stand for the motion in the simplifier: each joint turned by kPoseAngle against its parent, about an axis of its own.
	static constexpr uint32_t kPoses = 2;
	static constexpr float kPoseAngle = 0.25f; // radians
	DirectX::XMFLOAT3 PosedDisplacement(uint32_t pose, const DirectX::XMFLOAT3& position, const ClusterLODMergeInfluences& influences) const;
	static constexpr uint32_t kNoJoint = UINT32_MAX; // stays where it is
	// How far the poses put a place apart that follows one joint or the other.
	float Stray(const DirectX::XMFLOAT3& position, uint32_t joint, uint32_t other) const;

private:
	std::vector<DirectX::XMFLOAT4X4> m_poses[kPoses]; // by joint: from the bind pose, in hierarchy space
};

}
