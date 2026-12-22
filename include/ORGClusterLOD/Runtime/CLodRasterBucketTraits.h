#pragma once

#include <cstdint>
#include <vector>

#include <ORGModuleServices/Modules/ModulePipelineService.h>

namespace org::clod {

// What CLod needs to know about a raster bucket. A bucket's key is the host's raster flags (BasicRenderer's
// MaterialRasterFlags), which CLod treats as opaque: the host turns them into raster PSO defines, and into these traits for
// the PSO state and the passes CLod builds per bucket. The shader side of the same boundary is shaders/host/clod/clod_material.hlsli.
enum CLodRasterBucketTrait : uint32_t {
	CLodRasterBucketTraitNone = 0,
	CLodRasterBucketTraitAlphaTest = 1u << 0,   // Pixels test coverage (ClodHostRasterCoverage, ClodHostAlphaTestFailed).
	CLodRasterBucketTraitDoubleSided = 1u << 1, // No face culling.
	CLodRasterBucketTraitDisplaced = 1u << 2,   // Geometric displacement.
	CLodRasterBucketTraitSkinned = 1u << 3,     // Deforming geometry: the dynamic shadow layer's clusters.
	// The bucket differs from the one its geometry flags key (CLodHostRasterBucketGeometryFlags) only in how AVBOIT shades it:
	// every other pass draws it with those flags' pipelines.
	CLodRasterBucketTraitShadingVariant = 1u << 4,
	// The host has no surface for the bucket's fragments in the rasters that shade through it (AVBOIT and deep visibility):
	// those skip the bucket, and build no pipeline for it.
	CLodRasterBucketTraitNoTransparentSurface = 1u << 5,
	// The bucket's fragments write the visibility buffer at an offset view depth (PSO_DEPTH_OFFSET; clodScene.hlsli
	// ClodRasterDepthOffset, CLodFrameConstants::depthOffset): pushed back near the camera, so geometry up to the offset behind
	// them stays visible. Hardware and software visibility rasters only: shadow, Reyes, voxel and traced visibility are unchanged.
	CLodRasterBucketTraitDepthOffset = 1u << 6,
};

// The installed host services' rasterBucketTraits (ORGClusterLOD/Runtime/CLodHost.h): the traits of the bucket keyed by hostRasterFlags,
// as CLodRasterBucketTrait bits. Throws when no services are installed.
uint32_t CLodHostRasterBucketTraits(uint32_t hostRasterFlags);

// The installed host services' rasterBucketDefines: the defines the host's implementation of clod.material compiles with for
// the bucket keyed by hostRasterFlags, beyond the traits'; empty without a provider.
std::vector<org::modules::PipelineShaderDefine> CLodHostRasterBucketDefines(uint32_t hostRasterFlags);

// The installed host services' rasterBucketGeometryFlags: the host raster flags whose pipelines draw the bucket's geometry
// in passes that do not shade it (the flags themselves without a provider).
uint32_t CLodHostRasterBucketGeometryFlags(uint32_t hostRasterFlags);

inline bool CLodRasterBucketHasTrait(uint32_t hostRasterFlags, CLodRasterBucketTrait trait)
{
	return (CLodHostRasterBucketTraits(hostRasterFlags) & static_cast<uint32_t>(trait)) != 0u;
}

} // namespace org::clod
