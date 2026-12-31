#ifndef CLOD_RAY_TRACING_COVERAGE_HLSLI
#define CLOD_RAY_TRACING_COVERAGE_HLSLI

#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/vertexFlags.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodDrawMesh.hlsli"

// Draws the ray tracing view can represent with rigid CLAS at their page positions. Everything else keeps
// rasterizing. Must depend only on the draw and, in a hierarchy root, on the cluster's material, so the two views agree: the RT
// view keeps exactly what raster drops when raytraced primary visibility is on.
// Assemblies trace: a merge hierarchy root's placements and a part-library asset's in-asset instances alike, each
// (draw, assembly transform) its own instance (rayTracingSceneBuild.hlsl CLodRtInstanceKey).
bool CLodMeshAssemblyTraceable(CLodMeshMetadata clodMeshMetadata)
{
    return true;
}

// The BVH holds stored positions: right for a rigid mesh, near enough for one that only sways about them. Of a mesh that plays
// animation clips they are right for the clusters without bones (CLodMeshPosedByClips). Any other skinned mesh is left out whole.
bool CLodMeshPoseTraceable(CLodMeshMetadata clodMeshMetadata)
{
    return (clodMeshMetadata.vertexFlags & (VERTEX_SKINNED)) == 0u ||
        (clodMeshMetadata.vertexFlags & (VERTEX_TRACED_AT_REST | VERTEX_POSED_BY_CLIPS)) != 0u;
}

// Whether raster keeps clusters of the mesh that have bones when rays draw the others (CLodClusterPosedByClips).
bool CLodMeshPosedByClips(uint vertexFlags)
{
    return (vertexFlags & (VERTEX_TRACED_AT_REST | VERTEX_POSED_BY_CLIPS)) == VERTEX_POSED_BY_CLIPS;
}

// Whether raster keeps a cluster with bones. A mesh can have skeletons that play clips beside others that only sway: the row of the
// cluster's own skeleton tells.
bool CLodClusterPosedByClips(uint vertexFlags, uint skinningRow)
{
    return CLodMeshPosedByClips(vertexFlags) && ClodHostSkinningRowLeavesRest(skinningRow);
}

bool CLodDrawIsRayTracingCovered(ClodMeshTemplate meshTemplate, CLodMeshMetadata clodMeshMetadata)
{
    if (!CLodMeshPoseTraceable(clodMeshMetadata) || !CLodMeshAssemblyTraceable(clodMeshMetadata))
    {
        return false;
    }
    return CLodTemplateHasPalette(meshTemplate) ||
        !ClodHostHasMeaningfulDisplacement(CLodTemplateDisplacementMaterial(meshTemplate));
}

// Whether a draw has a material that does not write depth.
bool CLodDrawHasLateRoute(ClodMeshTemplate meshTemplate)
{
    return (CLodTemplateRoutes(meshTemplate) & CLOD_ROUTE_LATE_MASK) != 0u;
}

// Whether a covered draw may still have clusters raster keeps: a mesh that plays animation clips, a hierarchy root with a displaced
// palette row, or (CLOD_ROUTES) a draw with a late route. Its clusters are told apart one by one, by their bones and by what their own
// material does (ClusterCullBody in clodClusterCull.hlsli).
bool CLodDrawMixesRayTracingCoverage(ClodMeshTemplate meshTemplate, CLodMeshMetadata clodMeshMetadata)
{
    if (CLodMeshPosedByClips(clodMeshMetadata.vertexFlags))
    {
        return true;
    }
#if CLOD_ROUTES
    if (CLodDrawHasLateRoute(meshTemplate))
    {
        return true;
    }
#endif
    return CLodTemplateHasPalette(meshTemplate) &&
        ClodHostHasMeaningfulDisplacement(CLodTemplateDisplacementMaterial(meshTemplate));
}

// Path tracing has no raster to agree with: displaced materials trace their base mesh, and what clips move its stored positions,
// rather than disappear.
bool CLodDrawIsPathTraced(CLodMeshMetadata clodMeshMetadata)
{
    return CLodMeshPoseTraceable(clodMeshMetadata) && CLodMeshAssemblyTraceable(clodMeshMetadata);
}

#endif // CLOD_RAY_TRACING_COVERAGE_HLSLI
