#ifndef CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H
#define CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H

#ifdef __cplusplus
#include <cstdint>
#include "clodRootConstantSlots.h"
#endif

// The material resolve options a CLod pass that resolves materials (the deep visibility resolve) passes to the host's
// implementation of clod.material, beside the fetch constants (clodFetchRootConstants.h). The host's resolve reads them
// by these names. Slots 12, 14 and 15 are left to the host.
#define VISBUF_REYES_USE_NORMAL_MAPS UintRootConstant13
#define VISBUF_REYES_OBJECT_NORMAL_MAP_BLEND_AS_UINT UintRootConstant16

#ifdef __cplusplus
namespace org::clod {

// The slots above, for a host that places its own constants beside them (BasicRenderer static_asserts the overlap).
inline constexpr std::uint32_t kCLodMaterialResolveRootConstantMask = (1u << VISBUF_REYES_USE_NORMAL_MAPS)
	| (1u << VISBUF_REYES_OBJECT_NORMAL_MAP_BLEND_AS_UINT);

} // namespace org::clod
#endif

#endif // CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H
