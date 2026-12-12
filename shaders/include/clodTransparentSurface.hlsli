#ifndef CLOD_TRANSPARENT_SURFACE_HLSLI
#define CLOD_TRANSPARENT_SURFACE_HLSLI

// The surface behind a transparent CLod fragment, for the host's shading of it (CLodHost/clod_material_shade.hlsli). AVBOIT's
// passes resolve the fragment's visibility key against their own cluster list (clodRasterSurfaceFetch.hlsli), as the deep
// visibility resolve does against the visible cluster list; the surface is the host's (ClodHostEvaluateSurface), or only its
// throughput (ClodHostEvaluateThroughput) for the passes that need no more.

#include "CLodShaders/include/clodSurface.hlsli"

// The visibility variant's function keeps its old name, LoadAVBOITShadingSample: DXC records inlined function names in the
// DXIL's alias-scope metadata, so renaming it changes the compiled shader. Call sites use ClodLoadTransparentSurface.
#define ClodLoadTransparentSurface LoadAVBOITShadingSample
bool LoadAVBOITShadingSample(VisBufferPSInput input, uint2 pixel, bool isBackface, uint primID, out ClodHostSurface sample)
{
    return ClodResolveSurfaceFromVisKey(
        PackVisKey(input.linearDepth, input.visibleClusterIndex, primID),
        pixel,
        isBackface,
        sample);
}

// The throughput alone behind a transparent fragment, with its linear depth (AVBOIT's occupancy and capture).
bool ClodLoadTransparentThroughput(VisBufferPSInput input, uint2 pixel, bool isBackface, uint primID, out ClodHostThroughput throughput,
    out float linearDepth)
{
    return ClodResolveThroughputFromVisKey(PackVisKey(input.linearDepth, input.visibleClusterIndex, primID), pixel, isBackface,
        throughput, linearDepth);
}

#endif // CLOD_TRANSPARENT_SURFACE_HLSLI
