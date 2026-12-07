#ifndef CLOD_ASSEMBLY_HLSLI
#define CLOD_ASSEMBLY_HLSLI

// CLod's merge-hierarchy assembly code (docs/merge_hierarchies.md): material palettes (clodMaterialPalette.hlsli) and
// assembly transform composition (clodAssemblyTransforms.hlsli). Both read CLod's own tables and reach host data only
// through CLodHost/clod_scene.hlsli. clodScene.hlsli includes both parts, so including this after it adds nothing; it names
// the unit CLod owns.

#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodMaterialPalette.hlsli"
#include "CLodShaders/include/clodAssemblyTransforms.hlsli"

#endif // CLOD_ASSEMBLY_HLSLI
