#ifndef CLOD_RAY_TRACING_HITS_HLSLI
#define CLOD_RAY_TRACING_HITS_HLSLI

// Tracing the CLod BVH from compute shaders, with the same alpha test raster uses.

#include "CLodShaders/include/clodRayTracingScene.hlsli"
#include "CLodShaders/include/clodRasterCluster.hlsli"
#include "CLodHost/clod_material_ray.hlsli"
// After the host's interface, which may set the sample's requirements (CLOD_HOST_RASTER_SAMPLE_REQUIREMENTS).
#include "CLodShaders/include/clodRasterSample.hlsli"
#include "CLodShaders/include/clodScene.hlsli"

// RAYQUERY_FLAG_ALLOW_CLUSTERED_GEOMETRY. The current preview DXC has the behaviour but not the name, and a query
// must opt in to touch clusters.
#define CLOD_RT_RAYQUERY_FLAGS 2

struct CLodRtHit
{
    bool hit;
    uint drawRecord;
    uint transformIndex; // The part portal occurrence's assembly transform, or sentinel.
    uint clasSlot;
    uint primitive;
    float2 barycentrics;
    float t;
    bool frontFace;
};

// The visible cluster record a CLAS slot stands for, as raster's culling would have written it.
uint4 CLodRtPackHitCluster(uint viewID, uint drawRecord, CLodRtClasInfo info)
{
    return CLodPackVisibleCluster(
        viewID,
        drawRecord,
        info.localMeshlet,
        CLodRtClasGroup(info),
        info.slabDescriptor,
        info.pageOffsetUnits << CLOD_PACKED_VISIBLE_CLUSTER_PAGE_OFFSET_SHIFT,
        CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX);
}

// Ray barycentrics are perspective correct already, so unlike raster nothing needs converting.
//
// The mip comes from a ray cone. Hardware raster samples alpha with screen derivatives, and at a distance those pick
// coarser, denser mips of a foliage texture; testing mip 0 instead would leave trees full of holes raster does not have.
//
// The host's hook takes the raster sample (clodRasterSample.hlsli) at the hit, with what the material asks for at run time
// (ClodHostRaySampleRequirements: the same bits a raster bucket's defines carry). Its gradients are the ray cone's: the UV
// footprint along both axes, and the triangle's object-space edges scaled to the cone's width.
bool CLodRtTriangleIsTransparentAt(CLodRtClasInfo info, uint drawRecord, uint transformIndex, uint primitive, float2 barycentrics, float3 rayDirection, float t, float coneSpread)
{
    CLodRasterClusterSource source = (CLodRasterClusterSource)0;
    source.packedCluster = CLodRtPackHitCluster(0u, drawRecord, info);
    source.assemblyTransformIndex = transformIndex;
    source.paletteIndex = CLOD_PALETTE_INDEX_FROM_PAGE;
    CLodRasterCluster cluster;
    if (CLodLoadRasterCluster(source, cluster) != CLOD_RASTER_CLUSTER_OK) {
        return true;
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(cluster.slabDescriptorIndex)];
    const uint triangleAddress = CLodRasterTriangleStreamAddress(cluster) + primitive * 3u;
    const uint word = slab.Load(triangleAddress & ~3u);
    const uint nextWord = slab.Load((triangleAddress & ~3u) + 4u);
    const uint shift = (triangleAddress & 3u) * 8u;
    const uint packedIndices = shift == 0u ? word : ((word >> shift) | (nextWord << (32u - shift)));
    const uint3 indices = uint3(packedIndices & 0xFFu, (packedIndices >> 8u) & 0xFFu, (packedIndices >> 16u) & 0xFFu);

    const CLodUvStream uvStream = CLodRasterLoadUvStream(cluster, ClodHostCoverageUvSet(cluster.rasterMaterial));
    const float2 uv0 = CLodDecodeUv(slab, uvStream, indices.x);
    const float2 uv1 = CLodDecodeUv(slab, uvStream, indices.y);
    const float2 uv2 = CLodDecodeUv(slab, uvStream, indices.z);
    const float3 weights = float3(1.0f - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
    const float2 uv = uv0 * weights.x + uv1 * weights.y + uv2 * weights.z;

    const row_major matrix model = ClodLoadAssemblyInstanceTransform(
        ClodHostLoadDrawRecord(drawRecord), transformIndex).model;
    const float3 q0 = CLodRasterLoadPosition(cluster, slab, indices.x);
    const float3 q1 = CLodRasterLoadPosition(cluster, slab, indices.y);
    const float3 q2 = CLodRasterLoadPosition(cluster, slab, indices.z);
    const float3 p0 = mul(float4(q0, 1.0f), model).xyz;
    const float3 edge1 = mul(float4(q1, 1.0f), model).xyz - p0;
    const float3 edge2 = mul(float4(q2, 1.0f), model).xyz - p0;
    const float3 areaVector = cross(edge1, edge2);
    const float worldArea = max(length(areaVector), 1e-12f);
    const float2 uvEdge1 = uv1 - uv0;
    const float2 uvEdge2 = uv2 - uv0;
    const float uvArea = abs(uvEdge1.x * uvEdge2.y - uvEdge1.y * uvEdge2.x);
    const float facing = max(abs(dot(areaVector / worldArea, rayDirection)), 0.05f);
    const float footprintUv = t * coneSpread * sqrt(uvArea / worldArea) / facing;

    CLodRasterSample sample = (CLodRasterSample)0;
    sample.rasterMaterial = cluster.rasterMaterial;
    sample.uv = uv;
    sample.gradients = 1u;
    sample.uvDx = float2(footprintUv, 0.0f);
    sample.uvDy = float2(0.0f, footprintUv);
    const uint wants = ClodHostRaySampleRequirements(cluster.rasterMaterial);
    if ((wants & CLOD_RASTER_SAMPLE_POSITION) != 0u) {
        sample.position = q0 * weights.x + q1 * weights.y + q2 * weights.z;
        // The cone's width at the hit across the triangle, in object space.
        const float edgeScale = t * coneSpread / facing / sqrt(worldArea);
        sample.positionDx = (q1 - q0) * edgeScale;
        sample.positionDy = (q2 - q0) * edgeScale;
    }
    if ((wants & CLOD_RASTER_SAMPLE_INSTANCE) != 0u) {
        sample.drawRecordIndex = drawRecord;
        sample.assemblyTransformIndex = transformIndex;
    }
    [unroll]
    for (uint set = 0u; set < CLOD_RASTER_SAMPLE_MAX_UV_SETS; ++set) {
        if ((wants & CLOD_RASTER_SAMPLE_UV_SET(set)) != 0u) {
            const CLodUvStream stream = CLodRasterLoadUvStream(cluster, set);
            const float2 a = CLodDecodeUv(slab, stream, indices.x);
            const float2 b = CLodDecodeUv(slab, stream, indices.y);
            const float2 c = CLodDecodeUv(slab, stream, indices.z);
            sample.uvSets[set] = a * weights.x + b * weights.y + c * weights.z;
            const float2 edgeA = b - a;
            const float2 edgeB = c - a;
            const float setFootprint = t * coneSpread * sqrt(abs(edgeA.x * edgeB.y - edgeA.y * edgeB.x) / worldArea) / facing;
            sample.uvSetsDx[set] = float2(setFootprint, 0.0f);
            sample.uvSetsDy[set] = float2(0.0f, setFootprint);
        }
    }
    if ((wants & CLOD_RASTER_SAMPLE_COLOR) != 0u) {
        sample.color = CLodRasterLoadColor(cluster, slab, indices.x) * weights.x + CLodRasterLoadColor(cluster, slab, indices.y) * weights.y
            + CLodRasterLoadColor(cluster, slab, indices.z) * weights.z;
    }
    if ((wants & CLOD_RASTER_SAMPLE_NORMAL) != 0u) {
        const float3 n = CLodRasterLoadNormal(cluster, slab, indices.x) * weights.x + CLodRasterLoadNormal(cluster, slab, indices.y) * weights.y
            + CLodRasterLoadNormal(cluster, slab, indices.z) * weights.z;
        const float nLength = length(n);
        // The raster's front face (counter-clockwise on the target in a right-handed world, CLodRasterPipelines frontCCW): the
        // world winding's normal faces the ray's origin; a cluster the rasterizers rewind (a mirroring transform) the other way.
        const bool frontFace = (dot(areaVector, rayDirection) < 0.0f) != (cluster.reverseWinding != 0u);
        sample.normal = nLength > 0.0f ? (frontFace ? n : -n) / nLength : 0.0f.xxx;
    }
    return ClodHostRayAlphaTransparent(sample, footprintUv, CLodRtClasHasMicromaps(info));
}

// coneSpread: how fast the ray footprint grows with distance, in radians.
// instanceID and instanceIndex are the candidate's InstanceID() and InstanceIndex().
bool CLodRtCandidateIsTransparent(StructuredBuffer<CLodRtClasInfo> clasInfo, uint instanceID, uint instanceIndex, uint slot, uint primitive, float2 barycentrics, float3 rayDirection, float t, float coneSpread)
{
    return CLodRtTriangleIsTransparentAt(clasInfo[slot], CLodRtInstanceDraw(instanceID), CLodRtInstanceTransform(instanceID, instanceIndex),
        primitive, barycentrics, rayDirection, t, coneSpread);
}

CLodRtHit CLodRtTrace(RaytracingAccelerationStructure scene, StructuredBuffer<CLodRtClasInfo> clasInfo, RayDesc ray, uint rayFlags, uint instanceMask, float coneSpread)
{
    RayQuery<RAY_FLAG_NONE, CLOD_RT_RAYQUERY_FLAGS> query;
    query.TraceRayInline(scene, rayFlags, instanceMask, ray);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE
            && !CLodRtCandidateIsTransparent(clasInfo, query.CandidateInstanceID(), query.CandidateInstanceIndex(), query.CandidateClusterID(),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), ray.Direction, query.CandidateTriangleRayT(), coneSpread)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }

    CLodRtHit hit = (CLodRtHit)0;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (hit.hit) {
        hit.drawRecord = CLodRtInstanceDraw(query.CommittedInstanceID());
        hit.transformIndex = CLodRtInstanceTransform(query.CommittedInstanceID(), query.CommittedInstanceIndex());
        hit.clasSlot = query.CommittedClusterID();
        hit.primitive = query.CommittedPrimitiveIndex();
        hit.barycentrics = query.CommittedTriangleBarycentrics();
        hit.t = query.CommittedRayT();
        hit.frontFace = query.CommittedTriangleFrontFace();
    }
    return hit;
}

// The angular size of one pixel, from the focal length of the projection.
float CLodRtPixelConeSpread(ClodCamera camera, float screenHeight)
{
    return 2.0f / max(abs(camera.projection[1][1]) * screenHeight, 1e-3f);
}

// A camera ray through a pixel center, consistent with how the resolve projects triangles: same jittered matrices,
// same Y flip. TMin is the near plane, as raster clips there.
RayDesc CLodRtCameraRayAt(ClodCamera camera, float2 pixelPosition, float2 resolution)
{
    const float2 uv = pixelPosition / resolution;
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 viewPoint = mul(float4(ndc, 1.0f, 1.0f), camera.projectionInverse);
    viewPoint.xyz /= max(abs(viewPoint.w), 1e-6f);
    const float3 direction = normalize(mul(float4(viewPoint.xyz, 0.0f), camera.viewInverse).xyz);
    const float3 forward = -camera.viewInverse[2].xyz;

    RayDesc ray;
    ray.Origin = camera.positionWorldSpace.xyz;
    ray.Direction = direction;
    ray.TMin = camera.zNear / max(dot(direction, forward), 1e-3f);
    ray.TMax = 1e20f;
    return ray;
}

RayDesc CLodRtCameraRay(ClodCamera camera, uint2 pixel, float2 resolution)
{
    return CLodRtCameraRayAt(camera, float2(pixel) + 0.5f, resolution);
}

#endif // CLOD_RAY_TRACING_HITS_HLSLI
