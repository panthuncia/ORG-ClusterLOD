#ifndef CLOD_MATERIAL_SLOT_HLSLI
#define CLOD_MATERIAL_SLOT_HLSLI

// CLod's half of the material boundary. CLod resolves which material a cluster draws with as an opaque material slot, and
// what its geometry is as a feature mask, and hands both to the host's CLodHost/clod_material.hlsli. It never reads what a slot
// names: material ids, compile flags, evaluation bins and raster buckets are host tables indexed by the slot.
//
// A slot is a row of the host's material record table. A template names its first (ClodMeshTemplate.materialSlotBase): its
// mesh's own record, or a hierarchy root's palette, whose materialSlotCount rows follow. Which row a cluster takes is CLod's
// (palettes are its merge-hierarchy mechanism, clodMaterialPalette.hlsli); what the record holds is the host's.

static const uint CLOD_MATERIAL_SLOT_INVALID = 0xFFFFFFFFu; // No material: a voxel cluster asking only for its bin.

// The geometry feature mask (ClodGeometrySample::featureFlags, and the featureMask CLodHost/clod_material.hlsli takes). A caller
// passes the bits it knows; binning passes know only VOXEL and REYES_PATCH, which are per pixel. Per-mesh geometry (skinning,
// vertex colours) is part of the host's per-slot record, since a host interns that record per drawing mesh.
static const uint CLOD_GEOMETRY_FEATURE_SKINNED = 1u << 0u;       // Skinning was applied to the triangle (PSO_CLOD_SKINNING).
static const uint CLOD_GEOMETRY_FEATURE_VERTEX_COLOR = 1u << 1u;  // vertexColor was decoded rather than defaulted to white.
static const uint CLOD_GEOMETRY_FEATURE_TANGENT_FRAME = 1u << 2u; // tangentWS was decoded from the page.
static const uint CLOD_GEOMETRY_FEATURE_VOXEL = 1u << 3u;
static const uint CLOD_GEOMETRY_FEATURE_REYES_PATCH = 1u << 4u;

// A raster material is the opaque per-cluster handle the host gives a slot for raster-time questions
// (ClodHostRasterMaterial in CLodHost/clod_material.hlsli). CLod carries it from cluster setup to its pixels, its Reyes queues and
// its ray hits without reading it. The raster flags (ClodHostRasterFlags) are what CLod itself decides by: which faces it
// keeps, whether it alpha tests. Which hit group a ray tracing instance takes is the host's (ClodHostRayHitGroupContribution).
static const uint CLOD_RASTER_FLAG_ALPHA_TEST = 1u << 0u;   // Coverage comes from the host's hooks (ClodHostRasterCoverage, ClodHostAlphaTestFailed).
static const uint CLOD_RASTER_FLAG_DOUBLE_SIDED = 1u << 1u; // Back faces draw.
// Rays see partly through it (blended coverage, or a surface that transmits): its ray tracing instances are not opaque and keep
// both faces, and each hit asks the host what it lets through (ClodHostRayThrough, CLodRtTranslucency below).
static const uint CLOD_RASTER_FLAG_RAY_TRANSLUCENT = 1u << 2u;

// A slot's routes (ClodHostMaterialRoutes): where its clusters go, by what the material does. 0: it writes depth. The culling walk sends a
// cluster with a late bit to that late list, which is tested once against the finished depth (lateClusterCull.hlsl), instead of the
// visibility buffer's. CLodGpuTypes.h has the same bits.
static const uint CLOD_ROUTE_LATE_TRANSPARENT = 1u << 0u; // The late list of blended surfaces.
static const uint CLOD_ROUTE_LATE_MASK = 0xFFu;           // One bit for each late list.
static const uint CLOD_ROUTE_NO_SHADOW_MAP = 1u << 8u;    // Casts no shadow map shadow.

// What a ray hit on a CLOD_RASTER_FLAG_RAY_TRANSLUCENT material lets through (ClodHostRayThrough).
struct CLodRtTranslucency
{
    float opacity;       // The covered share of the hit (blending's alpha); the rest passes untouched.
    float3 transmission; // What a ray keeps crossing the covered share, per face crossed (0: the surface stops it).
    float3 sigmaA;       // With thick: the absorption per unit length inside, between an entering and a leaving face.
    bool thick;
    bool straight;       // The transmission is the surface's unscattered light, which its shading leaves out: shadow rays carry it,
                         // the path tracer's too.
};

#endif // CLOD_MATERIAL_SLOT_HLSLI
