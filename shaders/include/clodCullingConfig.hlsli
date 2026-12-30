#ifndef CLOD_CULLING_CONFIG_HLSLI
#define CLOD_CULLING_CONFIG_HLSLI

// What every culling backend compiles with: the culling permutation defines and their defaults, and the pass flags they read.

#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "ORGModuleServices/Modules/orgWaveIntrinsics.hlsli"
#include "CLodShaders/include/clodOcclusionCulling.hlsli"
#include "CLodShaders/CLod/RootConstants/clodWorkGraphRootConstants.h"
#ifdef CLOD_COMPUTE_INCLUDE_ONLY
#include "CLodShaders/CLod/RootConstants/clodPureComputeCullingRootConstants.h"
#endif
#include "VsmShaders/vsmClipmap.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"
#include "CLodShaders/include/vertex.hlsli"
#include "CLodShaders/include/clodSkinning.hlsli"
#include "CLodShaders/include/clodReyesSourceTriangle.hlsli"
#include "CLodShaders/include/clodReyesTransition.hlsli"
#include "CLodHost/clod_material_displacement.hlsli"
#include "CLodShaders/include/clodDrawMesh.hlsli"
#include "CLodShaders/include/clodRayTracingCoverage.hlsli"

#ifndef CLOD_WG_VOXEL_RASTER_QUEUE_DESCRIPTOR_BUFFER_ID
#define CLOD_WG_VOXEL_RASTER_QUEUE_DESCRIPTOR_BUFFER_ID "CLod::VoxelRasterQueueDescriptors"
#endif


#ifndef CLOD_WG_ENABLE_SW_CLASSIFICATION
#define CLOD_WG_ENABLE_SW_CLASSIFICATION 1
#endif

#ifndef CLOD_WG_ENABLE_SW_NODE_OUTPUT
#define CLOD_WG_ENABLE_SW_NODE_OUTPUT CLOD_WG_ENABLE_SW_CLASSIFICATION
#endif

#ifndef CLOD_WG_SPLIT_LEAF_NODE
#define CLOD_WG_SPLIT_LEAF_NODE 0
#endif

#ifndef CLOD_WG_ENABLE_REYES_VISIBILITY
#define CLOD_WG_ENABLE_REYES_VISIBILITY 0
#endif

#ifndef CLOD_WG_ENABLE_VOXEL_OUTPUT
#define CLOD_WG_ENABLE_VOXEL_OUTPUT 1
#endif
#ifndef CLOD_FORCE_VIEW_BRANCH
#define CLOD_FORCE_VIEW_BRANCH 0
#endif
// Forked DAGs (CLOD_GROUP_FLAG_BRANCH_*): a raster view with voxel output takes the voxel branch, every other view the
// triangle branch. CLOD_FORCE_VIEW_BRANCH (1 triangle, 2 voxel) overrides it for raster views.
#ifndef CLOD_UNIFIED_RT
#define CLOD_UNIFIED_RT 0
#endif
// The unified main view: one traversal for raster and the ray tracing view (docs/clod_raytracing.md, "Unified culling").
// Each purpose is asked with its own branch, metric and tests, and its list is what a walk of its own would give. A record goes
// on while either has a use for it (CLOD_WALK_RASTER_DONE and CLOD_WALK_RAYS_DONE, clodPageWalk.hlsli). CLOD_VIEW_BRANCH_VOXEL
// is raster's branch; rays always take the triangles.
#if CLOD_RT_VIEW
#define CLOD_VIEW_BRANCH_VOXEL 0
#elif CLOD_FORCE_VIEW_BRANCH == 1
#define CLOD_VIEW_BRANCH_VOXEL 0
#elif CLOD_FORCE_VIEW_BRANCH == 2
#define CLOD_VIEW_BRANCH_VOXEL 1
#else
#define CLOD_VIEW_BRANCH_VOXEL CLOD_WG_ENABLE_VOXEL_OUTPUT
#endif

#ifndef CLOD_WG_RIGID_ONLY
#define CLOD_WG_RIGID_ONLY 0
#endif

// Set to 1 to enable occlusion culling for VSM / shadow cameras (ortho).
// Defaults to 0 (off): ortho cameras skip occlusion culling entirely.
#ifndef CLOD_VSM_OCCLUSION_CULLING
#define CLOD_VSM_OCCLUSION_CULLING 0
#endif

bool CLodWorkGraphTelemetryEnabled()
{
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_TELEMETRY_ENABLED) != 0u;
}

bool CLodWorkGraphOcclusionEnabled()
{
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_OCCLUSION_ENABLED) != 0u;
}

bool CLodWorkGraphFrustumCullingEnabled()
{
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_DISABLE_FRUSTUM_CULLING) == 0u;
}

bool CLodWorkGraphSWRasterEnabled()
{
#if CLOD_WG_ENABLE_SW_CLASSIFICATION
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_SW_RASTER_ENABLED) != 0u;
#else
    return false;
#endif
}

bool CLodWorkGraphIsPhase2()
{
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_PHASE2) != 0u;
}

// The depth pyramid is this frame's: in the second phase, and in a first phase that runs after it (the transparent variant). Occlusion
// tests then take this frame's bounds and camera, and nothing that they reject is tested again. Else it is the last frame's.
bool CLodOcclusionDepthIsCurrent()
{
    return (CLOD_WG_FLAGS & (CLOD_WG_FLAG_PHASE2 | CLOD_WG_FLAG_DEPTH_IS_CURRENT)) != 0u;
}

// Shadow work culling could not carry this frame: a record past a full queue or buffer, or a page not resident. An
// admitted page that received no depth is empty only if every caster that could reach it was rasterized, so the
// shadow map completes such pages only in frames with none of this (VsmStampRenderedPageGenerationsCSMain).
// The node, meshlet and Reyes queues count their own drops in the replay state.
void CLodNoteVirtualShadowWorkDropped(uint count)
{
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    if (count != 0u)
    {
        RWStructuredBuffer<CLodReplayBufferState> replayState =
            ResourceDescriptorHeap[CLOD_WG_OCCLUSION_REPLAY_STATE_DESCRIPTOR_INDEX];
        InterlockedAdd(replayState[0].shadowWorkDropped, count);
    }
#else
    (void)count;
#endif
}

bool CLodWorkGraphUseComputeSWRaster()
{
#if CLOD_WG_ENABLE_SW_CLASSIFICATION
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_COMPUTE_SW_RASTER) != 0u;
#else
    return false;
#endif
}

bool CLodWorkGraphShadowDirtyPageCullingEnabled()
{
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_DISABLE_SHADOW_DIRTY_PAGE_CULLING) == 0u;
#else
    return false;
#endif
}

bool CLodWorkGraphVirtualShadowPredictiveLodInvalidationEnabled()
{
#if CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
    return (CLOD_WG_FLAGS & CLOD_WG_FLAG_VSM_PREDICTIVE_LOD_INVALIDATION) != 0u;
#else
    return false;
#endif
}

float CLodSWRasterDiameterThreshold()
{
#if CLOD_WG_ENABLE_SW_CLASSIFICATION
    return float(CLOD_WG_FLAGS >> CLOD_WG_SW_RASTER_THRESHOLD_SHIFT);
#else
    return 0.0f;
#endif
}

float CLodProjectedDiameterPixels(float radiusWorld, float projY, float viewportHeightPixels, float viewSpaceZ, float zNear, bool isOrtho)
{
    const float diameterScale = 2.0f * abs(projY) * max(viewportHeightPixels, 1.0f);
    const float projectedDiameter = radiusWorld * diameterScale;

    if (isOrtho) {
        return projectedDiameter;
    }

    return projectedDiameter / max(-viewSpaceZ, zNear);
}

uint CLodBitMask(uint key)
{
    return 1u << (key & 31u);
}

uint CLodBitWordAddress(uint key)
{
    return (key >> 5u) * 4u;
}

bool CLodTrySetBit(RWByteAddressBuffer bits, uint key)
{
    uint oldPacked = 0;
    bits.InterlockedOr(CLodBitWordAddress(key), CLodBitMask(key), oldPacked);
    return (oldPacked & CLodBitMask(key)) == 0u;
}

#endif // CLOD_CULLING_CONFIG_HLSLI
