#pragma once

#include "Build/ClusterLODBuildState.h"
#include <unordered_map>

namespace org::clod::clod_detail {

// Without bones and flags, the node is static. CLOD_NODE_SKINNING_FLAG_STATIC_PARTS goes with bones only.
struct NodeBoneSet {
    std::vector<uint32_t> bones;
    uint16_t flags = 0u;
};

void BuildNodeSkinningSidecar(
    const ClusterLODBuildState& state, uint32_t requestedLimit,
    std::vector<ClusterLODNodeSkinningInfo>& outInfos,
    std::vector<uint32_t>& outBoneIndices,
    const std::unordered_map<uint32_t, NodeBoneSet>* preservedSets = nullptr);

}
