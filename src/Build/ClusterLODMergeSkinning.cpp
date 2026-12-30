#include "Build/ClusterLODMergeSkinning.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numbers>
#include <stdexcept>

namespace org::clod::clod_detail {

using namespace DirectX;

MergeSkeleton::MergeSkeleton(std::span<const ClusterLODMergeJoint> joints) : m_joints(joints), m_depths(joints.size(), UINT32_MAX)
{
	std::vector<uint32_t> order;
	order.reserve(joints.size());
	std::vector<uint32_t> chain;
	for (uint32_t j = 0; j < joints.size(); ++j) {
		chain.clear();
		uint32_t at = j;
		while (at != UINT32_MAX && m_depths[at] == UINT32_MAX) {
			chain.push_back(at);
			if (chain.size() > joints.size()) throw std::runtime_error("merge hierarchy: the skeleton has a cycle");
			at = joints[at].parent;
			if (at != UINT32_MAX && at >= joints.size()) throw std::runtime_error("merge hierarchy: a joint's parent is out of range");
		}
		uint32_t depth = at == UINT32_MAX ? 0u : m_depths[at] + 1u;
		for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
			m_depths[*it] = depth++;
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
			const float angle = std::isfinite(joint.maxAngle) ? (std::min)(joint.maxAngle, std::numbers::pi_v<float>) : 0.25f;
			const XMVECTOR pivot = XMLoadFloat3(&joint.pivot);
			XMMATRIX local = XMMatrixTranslationFromVector(XMVectorNegate(pivot)) *
				XMMatrixRotationAxis(XMVectorSet(r * std::cos(turn), y, r * std::sin(turn), 0.0f), angle) * XMMatrixTranslationFromVector(pivot);
			if (joint.parent != UINT32_MAX) local = local * XMLoadFloat4x4(&m_poses[pose][joint.parent]);
			XMStoreFloat4x4(&m_poses[pose][j], local);
		}
	}
}

float MergeSkeleton::LostMotion(uint32_t joint, const XMFLOAT3& point) const
{
	const ClusterLODMergeJoint& j = m_joints[joint];
	if (j.parent == UINT32_MAX || !std::isfinite(j.maxAngle) || !std::isfinite(j.maxMove)) return std::numeric_limits<float>::infinity();
	const float arm = XMVectorGetX(XMVector3Length(XMVectorSubtract(XMLoadFloat3(&point), XMLoadFloat3(&j.pivot))));
	return 2.0f * std::sin(0.5f * (std::min)(j.maxAngle, std::numbers::pi_v<float>)) * arm + j.maxMove;
}

float MergeSkeleton::RelativeMotion(uint32_t a, uint32_t b, const XMFLOAT3& point) const
{
	float motion = 0.0f;
	while (a != b) {
		uint32_t& deeper = m_depths[a] >= m_depths[b] ? a : b;
		motion += LostMotion(deeper, point);
		if (!std::isfinite(motion)) return motion;
		deeper = m_joints[deeper].parent;
	}
	return motion;
}

float MergeSkeleton::Simplify(std::span<const XMFLOAT3> positions, std::span<ClusterLODMergeInfluences> influences, float budget, uint32_t& collapsedJoints) const
{
	std::vector<float> lost(influences.size(), 0.0f);
	std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>, std::greater<>> users; // by (depth, joint): the vertices
	for (uint32_t v = 0; v < influences.size(); ++v) {
		ClusterLODMergeInfluences& of = influences[v];
		for (uint32_t k = 0; k < 8u; ++k) {
			if (of.weights[k] <= 0.0f) {
				of.weights[k] = 0.0f;
				continue;
			}
			for (uint32_t other = 0; other < k; ++other) {
				if (of.weights[other] > 0.0f && of.joints[other] == of.joints[k]) {
					of.weights[other] += of.weights[k];
					of.weights[k] = 0.0f;
					break;
				}
			}
			if (of.weights[k] > 0.0f) users[{ m_depths[of.joints[k]], of.joints[k] }].push_back(v);
		}
	}
	const auto slotOf = [&](uint32_t v, uint32_t joint) {
		uint32_t k = 0;
		while (k < 8u && !(influences[v].weights[k] > 0.0f && influences[v].joints[k] == joint)) ++k;
		return k;
	};
	while (!users.empty()) {
		const auto entry = users.extract(users.begin());
		const uint32_t joint = entry.key().second, parent = m_joints[joint].parent;
		if (parent == UINT32_MAX) continue;
		const std::vector<uint32_t>& vertices = entry.mapped();
		const auto loss = [&](uint32_t v) { return influences[v].weights[slotOf(v, joint)] * LostMotion(joint, positions[v]); };
		if (!std::ranges::all_of(vertices, [&](uint32_t v) { return lost[v] + loss(v) <= budget; })) continue;
		++collapsedJoints;
		std::vector<uint32_t>& parentUsers = users[{ m_depths[parent], parent }];
		for (const uint32_t v : vertices) {
			lost[v] += loss(v);
			ClusterLODMergeInfluences& of = influences[v];
			const uint32_t from = slotOf(v, joint), to = slotOf(v, parent);
			if (to < 8u) {
				of.weights[to] += of.weights[from];
				of.weights[from] = 0.0f;
			} else {
				of.joints[from] = parent;
				parentUsers.push_back(v);
			}
		}
	}
	float most = 0.0f;
	for (uint32_t v = 0; v < influences.size(); ++v) {
		ClusterLODMergeInfluences& of = influences[v];
		std::array<uint32_t, 8> order{ 0, 1, 2, 3, 4, 5, 6, 7 };
		std::ranges::stable_sort(order, std::greater<>{}, [&](uint32_t k) { return of.weights[k]; });
		float left = 1.0f;
		for (uint32_t i = 7u; i > 0u; --i) {
			const float weight = of.weights[order[i]];
			if (weight <= 0.0f) continue;
			const float loss = weight * RelativeMotion(of.joints[order[i]], of.joints[order[0]], positions[v]);
			if (!(lost[v] + loss <= budget)) break;
			lost[v] += loss;
			left -= weight;
			of.weights[order[i]] = 0.0f;
		}
		ClusterLODMergeInfluences packed;
		for (uint32_t i = 0, k = 0; i < 8u; ++i) {
			if (of.weights[order[i]] <= 0.0f) continue;
			packed.joints[k] = of.joints[order[i]];
			packed.weights[k++] = left > 0.0f ? of.weights[order[i]] / left : of.weights[order[i]];
		}
		of = packed;
		most = (std::max)(most, lost[v]);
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
