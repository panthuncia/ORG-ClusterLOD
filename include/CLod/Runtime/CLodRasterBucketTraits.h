#pragma once

#include <cstdint>
#include <vector>

#include <ORGModuleServices/Modules/ModulePipelineService.h>

// What CLod needs to know about a raster bucket. A bucket's key is the host's raster flags (BasicRenderer's
// MaterialRasterFlags), which CLod treats as opaque: the host turns them into raster PSO defines, and into these traits for
// the PSO state and the passes CLod builds per bucket. The shader side of the same boundary is shaders/host/clod/clod_material.hlsli.
enum CLodRasterBucketTrait : uint32_t {
	CLodRasterBucketTraitNone = 0,
	CLodRasterBucketTraitAlphaTest = 1u << 0,   // Pixels alpha test (ClodHostAlphaTest*).
	CLodRasterBucketTraitDoubleSided = 1u << 1, // No face culling.
	CLodRasterBucketTraitDisplaced = 1u << 2,   // Geometric displacement.
	CLodRasterBucketTraitSkinned = 1u << 3,     // Deforming geometry: the dynamic shadow layer's clusters.
	// AVBOIT's passes fetch the fragment's triangle and hand it to the host's ClodHostEvaluateSurface (CLOD_AVBOIT_SURFACE_FETCH)
	// instead of evaluating the surface from interpolants (CLOD_AVBOIT_FORWARD_TRANSPARENT). Every other pass draws the bucket
	// with the pipelines of its geometry flags (CLodHostRasterBucketGeometryFlags).
	CLodRasterBucketTraitSurfaceFetch = 1u << 4,
};

// The installed host services' rasterBucketTraits (CLod/Runtime/CLodHost.h): the traits of the bucket keyed by hostRasterFlags,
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
