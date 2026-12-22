#ifndef CLOD_FETCH_ROOT_CONSTANTS_H
#define CLOD_FETCH_ROOT_CONSTANTS_H

#ifdef __cplusplus
#include <cstdint>
#include "clodRootConstantSlots.h"
#endif

// Root constants read by the CLod visibility fetch (include/clod/clodFetch.hlsli and its helpers): the visible
// cluster list and the REYES dice queue / tessellation tables that decode patch pixels. A pass that fetches CLod
// visibility sets these slots; visUtilRootConstants.h includes this file, so its names and indices are unchanged.
#define VISBUF_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX UintRootConstant4
#define VISBUF_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX UintRootConstant5
#define VISBUF_REYES_DICE_QUEUE_DESCRIPTOR_INDEX UintRootConstant7
#define VISBUF_REYES_PATCH_INDEX_BASE UintRootConstant8
#define VISBUF_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX UintRootConstant9
#define VISBUF_REYES_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX UintRootConstant10
#define VISBUF_REYES_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX UintRootConstant11
#define VISBUF_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX UintRootConstant17

#ifdef __cplusplus
namespace org::clod {

// The slots above, for a host that places its own constants beside them (BasicRenderer static_asserts the overlap).
inline constexpr std::uint32_t kCLodFetchRootConstantMask = (1u << VISBUF_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX)
	| (1u << VISBUF_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX) | (1u << VISBUF_REYES_DICE_QUEUE_DESCRIPTOR_INDEX)
	| (1u << VISBUF_REYES_PATCH_INDEX_BASE) | (1u << VISBUF_REYES_TESS_TABLE_CONFIGS_DESCRIPTOR_INDEX)
	| (1u << VISBUF_REYES_TESS_TABLE_VERTICES_DESCRIPTOR_INDEX) | (1u << VISBUF_REYES_TESS_TABLE_TRIANGLES_DESCRIPTOR_INDEX)
	| (1u << VISBUF_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX);

} // namespace org::clod
#endif

#endif // CLOD_FETCH_ROOT_CONSTANTS_H
