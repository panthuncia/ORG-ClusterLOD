#ifndef CLOD_SURFACE_HLSLI
#define CLOD_SURFACE_HLSLI

// The host's surface at a visibility key, for CLod's passes that shade what its visibility found (the deep visibility resolve,
// AVBOIT). CLod fetches the geometry the key names (ClodFetchVisKey, under the main camera); the host evaluates its material
// on it (ClodHostEvaluateSurface, clod.material.resolve), finishing the fetch as its material needs.

#include "CLodShaders/include/clodFetch.hlsli"
#include "CLodHost/clod_material_resolve.hlsli"

bool ClodResolveSurfaceFromVisKey(uint64_t visKey, uint2 pixel, bool isBackface, out ClodHostSurface surface)
{
    surface = (ClodHostSurface)0;
    if (visKey == 0xFFFFFFFFFFFFFFFF)
    {
        return false;
    }

    ConstantBuffer<ClodFrameConstants> frame = ClodFrame();
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera cam = cameras[frame.mainCameraIndex];
    ClodGeometrySample geo;
    if (!ClodFetchVisKey(visKey, pixel, isBackface, cam, geo))
    {
        return false;
    }
    return ClodHostEvaluateSurface(geo, cam, surface);
}

// The throughput alone at a visibility key (the host's ClodHostEvaluateThroughput), with the surface's linear depth: for passes
// that need only how much light the surface lets through.
bool ClodResolveThroughputFromVisKey(uint64_t visKey, uint2 pixel, bool isBackface, out ClodHostThroughput throughput, out float linearDepth)
{
    throughput = (ClodHostThroughput)0;
    linearDepth = 0.0f;
    if (visKey == 0xFFFFFFFFFFFFFFFF)
    {
        return false;
    }

    ConstantBuffer<ClodFrameConstants> frame = ClodFrame();
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    const ClodCamera cam = cameras[frame.mainCameraIndex];
    ClodGeometrySample geo;
    if (!ClodFetchVisKey(visKey, pixel, isBackface, cam, geo) || !ClodHostEvaluateThroughput(geo, cam, throughput))
    {
        return false;
    }
    linearDepth = geo.linearDepth;
    return true;
}

#endif // CLOD_SURFACE_HLSLI
