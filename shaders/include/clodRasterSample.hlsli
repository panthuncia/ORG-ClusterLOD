#ifndef CLOD_RASTER_SAMPLE_HLSLI
#define CLOD_RASTER_SAMPLE_HLSLI

// The raster sample (clod.material.raster, Materials_Overhaul_Plan.md OP6.3): what the rasterizers hand the host's coverage
// hooks in buckets that test coverage (PSO_ALPHA_TEST): the hardware rasterizer's pixel shaders call ClodHostRasterCoverage,
// the software rasterizer calls ClodHostAlphaTestFailed per covered sample. CLod knows no material: the sample is geometry, and
// the host decides what it means.
//
// Always present: the host's raster material for the cluster's slot, and the UV set the host names for it
// (ClodHostCoverageUvSet) at the pixel. The rest is on demand: the host's bucket defines (CLodHostRasterBucketDefines) set
// CLOD_HOST_RASTER_SAMPLE_REQUIREMENTS to the bits below, and the rasterizers produce only what they ask for, so a bucket that
// asks for nothing rasterizes as it did before the sample existed.
//
//   CLOD_RASTER_SAMPLE_POSITION   the pixel's position in the cluster's local (model) space, after skinning
//   CLOD_RASTER_SAMPLE_INSTANCE   the cluster's draw record and assembly transform index (the instance the host loads its
//                                 transform and per-instance data by)
//   CLOD_RASTER_SAMPLE_UV_SET(n)  UV set n (n < 4) besides the coverage set; a set the cluster lacks decodes to zero
//   CLOD_RASTER_SAMPLE_COLOR      the vertex colour stream, interpolated (white where the cluster has none), as the shading
//                                 fetch decodes it (clodFetch.hlsli)
//   CLOD_RASTER_SAMPLE_NORMAL     the interpolated vertex normal in the cluster's local (model) space, after skinning, as the
//                                 pixel's front face orients it: turned over where the rasterized side is the back
//                                 (SV_IsFrontFace, the software rasterizer's winding, a ray's hit face). With the position and
//                                 a UV set's gradients the host builds a tangent frame the way the shading does.
//
// Per-frame values (time) are the host's own. Gradients: the hardware rasterizer's pixel shaders leave them to the host
// (gradients 0: ddx and ddy of the fields), the software rasterizer, which has no pixel quads, fills them (gradients 1) with
// the triangle's steps per pixel.

#define CLOD_RASTER_SAMPLE_POSITION 0x1u
#define CLOD_RASTER_SAMPLE_INSTANCE 0x2u
#define CLOD_RASTER_SAMPLE_COLOR 0x4u
#define CLOD_RASTER_SAMPLE_NORMAL 0x8u
#define CLOD_RASTER_SAMPLE_UV_SET(n) (0x10u << (n))
#define CLOD_RASTER_SAMPLE_UV_SETS 0xF0u
#define CLOD_RASTER_SAMPLE_MAX_UV_SETS 4u

#ifndef CLOD_HOST_RASTER_SAMPLE_REQUIREMENTS
#define CLOD_HOST_RASTER_SAMPLE_REQUIREMENTS 0u
#endif

#define CLOD_RASTER_SAMPLE_WANTS(bits) ((CLOD_HOST_RASTER_SAMPLE_REQUIREMENTS & (bits)) != 0u)

struct CLodRasterSample
{
    uint rasterMaterial;
    float2 uv; // the coverage UV set (ClodHostCoverageUvSet)
    float3 position;           // CLOD_RASTER_SAMPLE_POSITION, else 0
    uint drawRecordIndex;      // CLOD_RASTER_SAMPLE_INSTANCE, else 0
    uint assemblyTransformIndex;
    float2 uvSets[CLOD_RASTER_SAMPLE_MAX_UV_SETS]; // CLOD_RASTER_SAMPLE_UV_SET(n), else 0
    float3 color;              // CLOD_RASTER_SAMPLE_COLOR, else 0 (no gradients: the host reads its screen derivatives as 0)
    float3 normal;             // CLOD_RASTER_SAMPLE_NORMAL, else 0; unit length, turned toward the rasterized side
    // The screen gradients of the fields above, when gradients is 1 (software raster); 0: the host takes ddx and ddy.
    uint gradients;
    float2 uvDx;
    float2 uvDy;
    float3 positionDx;
    float3 positionDy;
    float2 uvSetsDx[CLOD_RASTER_SAMPLE_MAX_UV_SETS];
    float2 uvSetsDy[CLOD_RASTER_SAMPLE_MAX_UV_SETS];
};

#endif // CLOD_RASTER_SAMPLE_HLSLI
