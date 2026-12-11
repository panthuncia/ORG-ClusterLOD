#ifndef CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H
#define CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H

#ifdef __cplusplus
#include <cstdint>
#include "clodRootConstantSlots.h"
#endif

// The material resolve options a CLod pass that resolves materials (the deep visibility resolve) passes to the host's
// implementation of clod.material, beside the fetch constants (clodFetchRootConstants.h). The host's resolve reads them
// by these names. Slot 12 is left to the host.
#define VISBUF_REYES_USE_NORMAL_MAPS UintRootConstant13
#define VISBUF_REYES_TERRAIN_NORMAL_BLEND_AS_UINT UintRootConstant14
#define VISBUF_REYES_TERRAIN_NORMAL_MIP_BIAS UintRootConstant15
#define VISBUF_REYES_OBJECT_NORMAL_MAP_BLEND_AS_UINT UintRootConstant16

#ifdef __cplusplus
// The slots above, for a host that places its own constants beside them (BasicRenderer static_asserts the overlap).
inline constexpr std::uint32_t kCLodMaterialResolveRootConstantMask = (1u << VISBUF_REYES_USE_NORMAL_MAPS)
	| (1u << VISBUF_REYES_TERRAIN_NORMAL_BLEND_AS_UINT) | (1u << VISBUF_REYES_TERRAIN_NORMAL_MIP_BIAS)
	| (1u << VISBUF_REYES_OBJECT_NORMAL_MAP_BLEND_AS_UINT);
#endif

#endif // CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H
