#pragma once

#include "Build/ClusterLODBuildState.h"
#include <algorithm>
#include <span>
#include <stdexcept>
#include <unordered_map>

namespace org::clod::clod_detail {

// Without bones and flags, the node is static. CLOD_NODE_SKINNING_FLAG_STATIC_PARTS goes with bones only.
struct NodeBoneSet {
    std::vector<uint32_t> bones;
    uint16_t flags = 0u;
};

// The skeleton slot of the bones (CLodJointName) that a cluster names, 0 for none. The shaders find a cluster's pose once, so all are
// of one skeleton; throws otherwise.
inline uint32_t SkeletonSlotOfBones(std::span<const uint32_t> bones)
{
    const uint32_t slot = bones.empty() ? 0u : CLodJointNameSlot({ bones[0] });
    if (std::ranges::any_of(bones, [&](uint32_t bone) { return CLodJointNameSlot({ bone }) != slot; })) {
        throw std::runtime_error("ClusterLOD: a cluster names bones of several skeletons");
    }
    return slot;
}

void BuildNodeSkinningSidecar(
    const ClusterLODBuildState& state, uint32_t requestedLimit,
    std::vector<ClusterLODNodeSkinningInfo>& outInfos,
    std::vector<uint32_t>& outBoneIndices);

}
