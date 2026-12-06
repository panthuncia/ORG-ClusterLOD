#pragma once

#include <cstdint>
#include <vector>

#include <ORGModuleServices/Modules/ModulePipelineService.h>

// What CLod needs to know about a raster bucket. A bucket's key is the host's raster flags (BasicRenderer's
// MaterialRasterFlags), which CLod treats as opaque: the host turns them into raster PSO defines, and into these traits for
// the PSO state and the passes CLod builds per bucket. The shader side of the same boundary is shaders/host/clod_material.hlsli.
enum CLodRasterBucketTrait : uint32_t {
	CLodRasterBucketTraitNone = 0,
	CLodRasterBucketTraitAlphaTest = 1u << 0,   // Pixels alpha test (ClodHostAlphaTest*).
	CLodRasterBucketTraitDoubleSided = 1u << 1, // No face culling.
	CLodRasterBucketTraitDisplaced = 1u << 2,   // Geometric displacement.
	CLodRasterBucketTraitSkinned = 1u << 3,     // Deforming geometry: the dynamic shadow layer's clusters.
};

// Supplied by the host (BasicRenderer: src/Materials/CLodHostRasterBucketTraits.cpp): the traits of the bucket keyed by
// hostRasterFlags, as CLodRasterBucketTrait bits.
uint32_t CLodHostRasterBucketTraits(uint32_t hostRasterFlags);

// Supplied by the host (same file): the defines its implementation of clod.material.v1 compiles with for the bucket keyed by
// hostRasterFlags, beyond the traits' (CLod adds PSO_ALPHA_TEST, PSO_DOUBLE_SIDED, PSO_GEOMETRIC_DISPLACEMENT and PSO_SKINNED
// itself). They are part of the raster pipelines' keys, so they must depend on nothing but the flags.
std::vector<org::modules::PipelineShaderDefine> CLodHostRasterBucketDefines(uint32_t hostRasterFlags);

inline bool CLodRasterBucketHasTrait(uint32_t hostRasterFlags, CLodRasterBucketTrait trait)
{
	return (CLodHostRasterBucketTraits(hostRasterFlags) & static_cast<uint32_t>(trait)) != 0u;
}
