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
    uint transformIndex; // The placement's assembly transform, or sentinel.
    uint clasSlot;
    uint primitive;
    float2 barycentrics;
    float t;
    bool frontFace;
    // What the light the surface itself sends along the ray counts for (CLodRtTakenWeight): 1, more where the ray could also
    // have crossed the surface's covered share.
    float surfaceWeight;
};

// The visible cluster record a CLAS slot stands for, as raster's culling would have written it.
uint4 CLodRtPackHitCluster(uint viewID, uint drawRecord, CLodRtClasInfo info)
{
    return CLodPackVisibleCluster(
        viewID,
        drawRecord,
        info.localMeshlet,
        info.pageAddress,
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
//
// The raster sample at a hit, with the ray cone's footprint in its UV space, whether the ray meets the raster's front face and the
// ray's cosine to the triangle.
// False when the cluster does not load (the hit counts as transparent).
bool CLodRtLoadHitSample(CLodRtClasInfo info, uint drawRecord, uint transformIndex, uint primitive, float2 barycentrics, float3 rayDirection, float t,
    float coneSpread, out CLodRasterSample sample, out float footprintUv, out float facing)
{
    sample = (CLodRasterSample)0;
    footprintUv = 0.0f;
    facing = 1.0f;
    CLodRasterClusterSource source = (CLodRasterClusterSource)0;
    source.packedCluster = CLodRtPackHitCluster(0u, drawRecord, info);
    source.assemblyTransformIndex = transformIndex;
    source.paletteIndex = CLOD_PALETTE_INDEX_FROM_PAGE;
    CLodRasterCluster cluster;
    if (CLodLoadRasterCluster(source, cluster) != CLOD_RASTER_CLUSTER_OK) {
        return false;
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(cluster.slabDescriptorIndex)];
    const uint triangleAddress = CLodRasterTriangleStreamAddress(cluster) + primitive * 3u;
    const uint word = slab.Load(triangleAddress & ~3u);
    const uint nextWord = slab.Load((triangleAddress & ~3u) + 4u);
    const uint shift = (triangleAddress & 3u) * 8u;
    const uint packedIndices = shift == 0u ? word : ((word >> shift) | (nextWord << (32u - shift)));
    const uint3 indices = uint3(packedIndices & 0xFFu, (packedIndices >> 8u) & 0xFFu, (packedIndices >> 16u) & 0xFFu);

    const CLodAttributeStream uvStream = CLodRasterLoadAttributeStream(cluster, ClodHostCoverageUvSet(cluster.rasterMaterial));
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
    facing = max(abs(dot(areaVector / worldArea, rayDirection)), 0.05f);
    footprintUv = t * coneSpread * sqrt(uvArea / worldArea) / facing;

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
            const CLodAttributeStream stream = CLodRasterLoadAttributeStream(cluster, set);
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
    return true;
}

// What a candidate hit lets through. Alpha-tested materials answer by their test (transparent or not); a
// CLOD_RASTER_FLAG_RAY_TRANSLUCENT material by the host's translucency (ClodHostRayThrough), which the caller weighs: a
// shadow ray multiplies it in (CLodRtTraceTransmittance), a ray that must take one hit passes it at random (CLodRtThroughPasses).
struct CLodRtCandidateThrough
{
    bool transparent; // the alpha test let it through, or the cluster does not load
    bool translucent; // translucency holds the answer
    CLodRtTranslucency translucency;
};

// culledFace: the ray culls back faces, and this is one. An instance keeps both faces when any of its materials needs them, so the
// clusters of its other materials are culled here, as they are in an instance of their own.
CLodRtCandidateThrough CLodRtTriangleThroughAt(CLodRtClasInfo info, uint drawRecord, uint transformIndex, uint primitive, float2 barycentrics, float3 rayDirection,
    float t, float coneSpread, bool culledFace)
{
    CLodRtCandidateThrough through = (CLodRtCandidateThrough)0;
    CLodRasterSample sample;
    float footprintUv;
    float facing;
    if (!CLodRtLoadHitSample(info, drawRecord, transformIndex, primitive, barycentrics, rayDirection, t, coneSpread, sample, footprintUv, facing)) {
        through.transparent = true;
        return through;
    }
    through.transparent = ClodHostRayThrough(sample, footprintUv, facing, CLodRtClasHasMicromaps(info), through.translucent, through.translucency);
    [branch]
    if (culledFace && !through.transparent && !through.translucent) {
        through.transparent = !ClodHostRayDoubleSided(sample.rasterMaterial);
    }
    return through;
}

// coneSpread: how fast the ray footprint grows with distance, in radians.
// instanceID and instanceIndex are the candidate's InstanceID() and InstanceIndex().
CLodRtCandidateThrough CLodRtCandidateThroughOf(StructuredBuffer<CLodRtClasInfo> clasInfo, uint instanceID, uint instanceIndex, uint slot, uint primitive,
    float2 barycentrics, float3 rayDirection, float t, float coneSpread, bool culledFace)
{
    return CLodRtTriangleThroughAt(clasInfo[slot], CLodRtInstanceDraw(instanceID), CLodRtInstanceTransform(instanceID, instanceIndex),
        primitive, barycentrics, rayDirection, t, coneSpread, culledFace);
}

float CLodRtLuminance(float3 c)
{
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

// What a translucent hit keeps of a ray crossing it, without the volume's absorption: the uncovered share, and the covered
// share's transmission.
float3 CLodRtTranslucencyThrough(CLodRtTranslucency translucency)
{
    return (1.0f - translucency.opacity).xxx + translucency.opacity * translucency.transmission;
}

// Whether a ray that takes one hit (visibility, reflections) passes a candidate, with u uniform in [0, 1): a translucent one
// with the probability of what it lets through (coverageOnly: its uncovered share alone, for a caller that shades the
// surface's own transmission, the path tracer).
bool CLodRtThroughPasses(CLodRtCandidateThrough through, float u, bool coverageOnly)
{
    if (!through.translucent) {
        return through.transparent;
    }
    const float pass = coverageOnly ? 1.0f - through.translucency.opacity : CLodRtLuminance(CLodRtTranslucencyThrough(through.translucency));
    return u < pass;
}

// What a candidate CLodRtThroughPasses (without coverageOnly) did not pass counts for. It is taken with probability
// opacity (1 - T), T the luminance of its transmission; its own light (reflected and emitted) counts by its opacity alone,
// whatever it transmits, so a taken one weighs 1 / (1 - T).
float CLodRtTakenWeight(CLodRtCandidateThrough through)
{
    return through.translucent ? 1.0f / max(1.0f - CLodRtLuminance(through.translucency.transmission), 1e-3f) : 1.0f;
}

uint CLodRtHashUint(uint value)
{
    const uint state = value * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// A number in [0, 1) for a candidate of a ray that brings no random numbers: from the ray and the hit, so it differs per
// pixel and, for rays drawn anew each frame, per frame.
float CLodRtCandidateRandom(float3 rayOrigin, float3 rayDirection, float t, uint primitive)
{
    uint h = CLodRtHashUint(asuint(rayOrigin.x) ^ CLodRtHashUint(asuint(rayOrigin.y) ^ CLodRtHashUint(asuint(rayOrigin.z))));
    h = CLodRtHashUint(h ^ asuint(rayDirection.x) ^ (asuint(rayDirection.y) * 3u) ^ (asuint(rayDirection.z) * 7u));
    h = CLodRtHashUint(h ^ asuint(t) ^ (primitive * 0x9E3779B9u));
    return float(h >> 8u) * (1.0f / 16777216.0f);
}

// takenWeight: CLodRtTakenWeight, for a candidate that is not passed.
bool CLodRtCandidateIsTransparent(StructuredBuffer<CLodRtClasInfo> clasInfo, uint instanceID, uint instanceIndex, uint slot, uint primitive, float2 barycentrics,
    float3 rayOrigin, float3 rayDirection, float t, float coneSpread, bool culledFace, out float takenWeight)
{
    const CLodRtCandidateThrough through = CLodRtCandidateThroughOf(clasInfo, instanceID, instanceIndex, slot, primitive, barycentrics, rayDirection, t, coneSpread, culledFace);
    takenWeight = CLodRtTakenWeight(through);
    return CLodRtThroughPasses(through, through.translucent ? CLodRtCandidateRandom(rayOrigin, rayDirection, t, primitive) : 0.0f, false);
}

CLodRtHit CLodRtTrace(RaytracingAccelerationStructure scene, StructuredBuffer<CLodRtClasInfo> clasInfo, RayDesc ray, uint rayFlags, uint instanceMask, float coneSpread)
{
    RayQuery<RAY_FLAG_NONE, CLOD_RT_RAYQUERY_FLAGS> query;
    query.TraceRayInline(scene, rayFlags, instanceMask, ray);
    // The last weighed candidate taken. Opaque hits commit without a candidate, so the weight holds only if the ray ends there.
    float weighedT = -1.0f;
    float weight = 1.0f;
    while (query.Proceed()) {
        float takenWeight = 1.0f;
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE
            && !CLodRtCandidateIsTransparent(clasInfo, query.CandidateInstanceID(), query.CandidateInstanceIndex(), query.CandidateClusterID(),
                query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), ray.Origin, ray.Direction, query.CandidateTriangleRayT(), coneSpread,
                (rayFlags & RAY_FLAG_CULL_BACK_FACING_TRIANGLES) != 0u && !query.CandidateTriangleFrontFace(), takenWeight)) {
            if (takenWeight != 1.0f) {
                weighedT = query.CandidateTriangleRayT();
                weight = takenWeight;
            }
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
        hit.surfaceWeight = hit.t == weighedT ? weight : 1.0f;
    }
    return hit;
}

// A shadow ray's transmittance: 0 where an opaque hit stops it, else the product of what each translucent hit lets through
// (CLodRtTranslucencyThrough), with Beer-Lambert absorption between the faces of thick ones. Each candidate is reported once
// (RTAS_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT), in no order, so the absorption is summed as sigma_a t over the leaving faces less the
// entering ones; it applies only when they pair up (a ray that starts or ends inside, or a mirrored instance's swapped facing,
// counts the difference's size or nothing). Translucent instances keep both faces (rayTracingSceneBuild.hlsl), so a back-face
// culling ray still meets where it leaves.
float3 CLodRtTraceTransmittance(RaytracingAccelerationStructure scene, StructuredBuffer<CLodRtClasInfo> clasInfo, RayDesc ray, uint rayFlags, uint instanceMask, float coneSpread)
{
    RayQuery<RAY_FLAG_NONE, CLOD_RT_RAYQUERY_FLAGS> query;
    query.TraceRayInline(scene, rayFlags, instanceMask, ray);
    float3 transmittance = 1.0f.xxx;
    float3 absorbed = 0.0f.xxx;
    int faces = 0;
    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
            continue;
        }
        const CLodRtCandidateThrough through = CLodRtCandidateThroughOf(clasInfo, query.CandidateInstanceID(), query.CandidateInstanceIndex(),
            query.CandidateClusterID(), query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), ray.Direction,
            query.CandidateTriangleRayT(), coneSpread, (rayFlags & RAY_FLAG_CULL_BACK_FACING_TRIANGLES) != 0u && !query.CandidateTriangleFrontFace());
        if (!through.translucent) {
            if (!through.transparent) {
                query.CommitNonOpaqueTriangleHit();
            }
            continue;
        }
        transmittance *= CLodRtTranslucencyThrough(through.translucency);
        if (through.translucency.thick) {
            const float3 path = through.translucency.opacity * through.translucency.sigmaA * query.CandidateTriangleRayT();
            const bool entering = query.CandidateTriangleFrontFace();
            absorbed += entering ? -path : path;
            faces += entering ? 1 : -1;
        }
        if (all(transmittance <= 0.0f)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    if (query.CommittedStatus() != COMMITTED_NOTHING) {
        return 0.0f.xxx;
    }
    if (faces == 0) {
        transmittance *= exp(-abs(absorbed));
    }
    return transmittance;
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
