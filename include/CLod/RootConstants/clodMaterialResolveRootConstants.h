#ifndef CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H
#define CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H

#ifdef __cplusplus
#include "clodRootConstantSlots.h"
#endif

// The material resolve options a CLod pass that resolves materials (the deep visibility resolve) passes to the host's
// implementation of clod.material.v1, beside the fetch constants (clodFetchRootConstants.h). The host's resolve reads them
// by these names.
#define VISBUF_VOXEL_MATERIAL_BIN_INDEX UintRootConstant12
#define VISBUF_REYES_USE_NORMAL_MAPS UintRootConstant13
#define VISBUF_REYES_TERRAIN_NORMAL_BLEND_AS_UINT UintRootConstant14
#define VISBUF_REYES_TERRAIN_NORMAL_MIP_BIAS UintRootConstant15
#define VISBUF_REYES_OBJECT_NORMAL_MAP_BLEND_AS_UINT UintRootConstant16

#endif // CLOD_MATERIAL_RESOLVE_ROOT_CONSTANTS_H
