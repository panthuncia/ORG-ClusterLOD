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

// The BVH holds stored positions: right for a rigid mesh, near enough for one that only sways about them, and wrong for any other
// skinned mesh.
bool CLodMeshPoseTraceable(CLodMeshMetadata clodMeshMetadata)
{
    return (clodMeshMetadata.vertexFlags & (VERTEX_SKINNED)) == 0u || (clodMeshMetadata.vertexFlags & VERTEX_TRACED_AT_REST) != 0u;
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

// Whether a covered draw may still have clusters raster keeps: a hierarchy root with a displaced palette row, or (CLOD_ROUTES) a draw
// with a late route. Its clusters are told apart one by one, by what their own material does (ClusterCullBody in clodClusterCull.hlsli).
bool CLodDrawMixesRayTracingCoverage(ClodMeshTemplate meshTemplate)
{
#if CLOD_ROUTES
    if (CLodDrawHasLateRoute(meshTemplate))
    {
        return true;
    }
#endif
    return CLodTemplateHasPalette(meshTemplate) &&
        ClodHostHasMeaningfulDisplacement(CLodTemplateDisplacementMaterial(meshTemplate));
}

// Path tracing has no raster to agree with: displaced materials trace their base mesh rather than disappear.
bool CLodDrawIsPathTraced(CLodMeshMetadata clodMeshMetadata)
{
    return CLodMeshPoseTraceable(clodMeshMetadata) && CLodMeshAssemblyTraceable(clodMeshMetadata);
}

#endif // CLOD_RAY_TRACING_COVERAGE_HLSLI
