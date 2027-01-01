#include "Build/ClusterLODMergeSkinning.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace org::clod::clod_detail {

using namespace DirectX;

MergeSkeleton::MergeSkeleton(std::span<const ClusterLODMergeJoint> joints)
{
	std::vector<uint32_t> depths(joints.size(), UINT32_MAX);
	std::vector<uint32_t> order;
	order.reserve(joints.size());
	std::vector<uint32_t> chain;
	for (uint32_t j = 0; j < joints.size(); ++j) {
		chain.clear();
		uint32_t at = j;
		while (at != UINT32_MAX && depths[at] == UINT32_MAX) {
			chain.push_back(at);
			if (chain.size() > joints.size()) throw std::runtime_error("merge hierarchy: the skeleton has a cycle");
			at = joints[at].parent;
			if (at != UINT32_MAX && at >= joints.size()) throw std::runtime_error("merge hierarchy: a joint's parent is out of range");
		}
		uint32_t depth = at == UINT32_MAX ? 0u : depths[at] + 1u;
		for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
			depths[*it] = depth++;
			order.push_back(*it);
		}
	}
	for (uint32_t pose = 0; pose < kPoses; ++pose) {
		m_poses[pose].resize(joints.size());
		for (const uint32_t j : order) {
			const ClusterLODMergeJoint& joint = joints[j];
			// Axes spread over the sphere by the golden angle.
			const float index = static_cast<float>(j * kPoses + pose);
			const float y = 1.0f - 2.0f * std::fmod(index * 0.618034f, 1.0f);
			const float turn = index * 2.399963f, r = std::sqrt((std::max)(1.0f - y * y, 0.0f));
			const XMVECTOR pivot = XMLoadFloat3(&joint.pivot);
			XMMATRIX local = XMMatrixTranslationFromVector(XMVectorNegate(pivot)) *
				XMMatrixRotationAxis(XMVectorSet(r * std::cos(turn), y, r * std::sin(turn), 0.0f), kPoseAngle) * XMMatrixTranslationFromVector(pivot);
			if (joint.parent != UINT32_MAX) local = local * XMLoadFloat4x4(&m_poses[pose][joint.parent]);
			XMStoreFloat4x4(&m_poses[pose][j], local);
		}
	}
}

float MergeSkeleton::Stray(const XMFLOAT3& position, uint32_t joint, uint32_t other) const
{
	const XMVECTOR p = XMLoadFloat3(&position);
	float most = 0.0f;
	for (const std::vector<XMFLOAT4X4>& pose : m_poses) {
		const auto posed = [&](uint32_t j) { return j == kNoJoint ? p : XMVector3TransformCoord(p, XMLoadFloat4x4(&pose[j])); };
		most = (std::max)(most, XMVectorGetX(XMVector3Length(XMVectorSubtract(posed(joint), posed(other)))));
	}
	return most;
}

XMFLOAT3 MergeSkeleton::PosedDisplacement(uint32_t pose, const XMFLOAT3& position, const ClusterLODMergeInfluences& influences) const
{
	const XMVECTOR p = XMLoadFloat3(&position);
	XMVECTOR moved = XMVectorZero();
	for (uint32_t k = 0; k < 8u; ++k) {
		if (influences.weights[k] <= 0.0f) continue;
		const XMVECTOR posed = XMVector3TransformCoord(p, XMLoadFloat4x4(&m_poses[pose][influences.joints[k]]));
		moved = XMVectorAdd(moved, XMVectorScale(XMVectorSubtract(posed, p), influences.weights[k]));
	}
	XMFLOAT3 out;
	XMStoreFloat3(&out, moved);
	return out;
}

}
