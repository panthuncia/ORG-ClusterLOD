#ifndef CLOD_SKINNING_HLSLI
#define CLOD_SKINNING_HLSLI

// CLod skinning: assembly bone remaps, linear blend skinning and assembly-local skin matrices, written against the
// host deformation interface (CLodHost/clod_deformation.hlsli) and the host scene interface (CLodHost/clod_scene.hlsli, for
// assembly transforms). The code lives in two parts, clodSkinningRemap.hlsli and clodSkinningBlend.hlsli.

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/vertex.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_deformation.hlsli"
#include "CLodShaders/include/clodSkinningRemap.hlsli"
#include "CLodShaders/include/clodSkinningBlend.hlsli"

#endif // CLOD_SKINNING_HLSLI
