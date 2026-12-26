#ifndef CLOD_REYES_TRANSITION_HLSLI
#define CLOD_REYES_TRANSITION_HLSLI

#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodSkinning.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"
#include "CLodShaders/include/vertexFlags.hlsli"

float CLodReyesFadeStartDistance(float fadeStartDistance)
{
    return max(fadeStartDistance, 0.0f);
}

float CLodReyesFadeEndDistance(float fadeEndDistance)
{
    return max(fadeEndDistance, 0.0f);
}

bool CLodReyesDisplacementFadeEnabled(float fadeStartDistance, float fadeEndDistance)
{
    return CLodReyesFadeEndDistance(fadeEndDistance) > CLodReyesFadeStartDistance(fadeStartDistance);
}

// The distance displacement fades by. A perspective view: the point's distance from the eye. An orthographic view (a sun's
// shadow clip) has no such distance: its eye stands far outside the clip, wherever the light puts it. The clip has one
// distance for all its points, that of the surfaces looked up in it, so they cast the shape they are seen with. It depends on
// the clip's size alone: following the main camera would leave cached pages with the fade they were drawn with.
// Receivers read a clip of half extent h from h / 2^(1 + b) to h / 2^b away (VsmContinuousClipmapLevel, b the directional LOD
// bias); the factor is the middle of that, 2^-(0.5 + b), at the default bias of 1.2.
static const float CLOD_REYES_ORTHO_VIEW_DISTANCE_PER_HALF_EXTENT = 0.308f;

float CLodReyesFadeDistance(ClodCullingCamera camera, float3 positionWorld)
{
    if (camera.isOrtho != 0u)
    {
        return CLOD_REYES_ORTHO_VIEW_DISTANCE_PER_HALF_EXTENT / max(abs(camera.projX), 1.0e-12f);
    }
    return distance(positionWorld, camera.positionWorldSpace.xyz);
}

float CLodReyesDisplacementFade(float fadeStartDistance, float fadeEndDistance, ClodCullingCamera camera, float3 positionWorld)
{
    const float fadeStart = CLodReyesFadeStartDistance(fadeStartDistance);
    const float fadeEnd = CLodReyesFadeEndDistance(fadeEndDistance);
    if (fadeEnd <= fadeStart)
    {
        return 1.0f;
    }

    const float t = saturate((CLodReyesFadeDistance(camera, positionWorld) - fadeStart) / max(fadeEnd - fadeStart, 1.0e-6f));
    return 1.0f - (t * t * (3.0f - 2.0f * t));
}

bool CLodReyesSphereFullyBeyondCutoff(
    float fadeStartDistance,
    float fadeEndDistance,
    ClodCullingCamera camera,
    float3 centerWorld,
    float radiusWorld)
{
    if (!CLodReyesDisplacementFadeEnabled(fadeStartDistance, fadeEndDistance))
    {
        return false;
    }

    // Every point of an orthographic view has the same fade distance, so the radius brings none nearer.
    const float nearestDistance = CLodReyesFadeDistance(camera, centerWorld) - (camera.isOrtho != 0u ? 0.0f : max(radiusWorld, 0.0f));
    return nearestDistance >= CLodReyesFadeEndDistance(fadeEndDistance);
}

float VsmMaxAxisScale_RowVector(row_major matrix m)
{
    const float3 row0 = float3(m._11, m._12, m._13);
    const float3 row1 = float3(m._21, m._22, m._23);
    const float3 row2 = float3(m._31, m._32, m._33);
    return sqrt(max(dot(row0, row0), max(dot(row1, row1), dot(row2, row2))));
}

void CLodMergeBoundingSphere(
    inout float3 mergedCenter,
    inout float mergedRadius,
    float3 candidateCenter,
    float candidateRadius)
{
    const float3 delta = candidateCenter - mergedCenter;
    const float dist = length(delta);
    if (dist + candidateRadius <= mergedRadius)
    {
        return;
    }
    if (dist + mergedRadius <= candidateRadius)
    {
        mergedCenter = candidateCenter;
        mergedRadius = candidateRadius;
        return;
    }

    const float newRadius = 0.5f * (dist + mergedRadius + candidateRadius);
    const float t = (newRadius - mergedRadius) / max(dist, 1.0e-12f);
    mergedCenter += delta * t;
    mergedRadius = newRadius;
}

ClodBoundingSphere CLodComputeSkinnedMeshletBoundsForPose(
    CLodMeshletDescriptor desc,
    CLodPageHeader pageHeader,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint skinningInstanceSlot,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex,
    bool previousPose)
{
    ClodBoundingSphere staticBounds = { desc.bounds };
    if (!ClodHostIsValidSkinningSlot(skinningInstanceSlot) || CLodDescBoneCount(desc) == 0u)
    {
        return staticBounds;
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(pageSlabDescriptorIndex)];
    const uint boneListBase = pageSlabByteOffset + pageHeader.boneIndexStreamOffset + desc.boneListOffset * 4u;

    // A skinned cluster has one current-pose sphere: the union of its valid
    // palette transforms. Fall back to bind pose only when no palette entry can
    // be evaluated; do not permanently inflate every animated bound with bind
    // pose geometry. A cluster with vertices or cubes that follow no bone says
    // so, and only its sphere takes in the bind pose too.
    float3 mergedCenter = 0.0f.xxx;
    float mergedRadius = 0.0f;
    bool hasValidBone = false;
    const ClodSkinningInfo skinningInfo = ClodHostLoadSkinningInfo(skinningInstanceSlot);

    [loop]
    for (uint boneIndex = 0; boneIndex < CLodDescBoneCount(desc); ++boneIndex)
    {
        const uint jointIndex = ResolveAssemblyBoneIndex(
            slab.Load(boneListBase + boneIndex * 4u),
            metadata,
            assemblyTransformIndex);
        if (jointIndex >= ClodHostSkinSourceBoneCount(skinningInfo))
        {
            continue;
        }
        const float4x4 boneSkinMatrix = previousPose
            ? LoadPreviousAssemblyLocalBoneSkinMatrix(
                skinningInstanceSlot, jointIndex, assemblyTransformIndex)
            : LoadAssemblyLocalBoneSkinMatrix(
                skinningInstanceSlot, jointIndex, assemblyTransformIndex);
        const float3 transformedCenter = mul(float4(staticBounds.sphere.xyz, 1.0f), boneSkinMatrix).xyz;
        const float transformedRadius = staticBounds.sphere.w * SkinningMaxAxisScale_RowVector(boneSkinMatrix);

        if (!hasValidBone)
        {
            mergedCenter = transformedCenter;
            mergedRadius = transformedRadius;
            hasValidBone = true;
        }
        else
        {
            CLodMergeBoundingSphere(
                mergedCenter,
                mergedRadius,
                transformedCenter,
                transformedRadius);
        }
    }

    if (!hasValidBone)
    {
        return staticBounds;
    }
    if ((((desc.kindFlagsAndBoneCount >> 8u) & 0xFFu) & CLOD_CLUSTER_CULL_FLAG_RIGID_COMPONENT) != 0u)
    {
        CLodMergeBoundingSphere(mergedCenter, mergedRadius, staticBounds.sphere.xyz, staticBounds.sphere.w);
    }

    ClodBoundingSphere result = { float4(mergedCenter, mergedRadius * (1.0f + 1.0e-5f)) };
    return result;
}

ClodBoundingSphere CLodComputeSkinnedMeshletBounds(
    CLodMeshletDescriptor desc,
    CLodPageHeader pageHeader,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint skinningInstanceSlot,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex)
{
    return CLodComputeSkinnedMeshletBoundsForPose(
        desc,
        pageHeader,
        pageSlabDescriptorIndex,
        pageSlabByteOffset,
        skinningInstanceSlot,
        metadata,
        assemblyTransformIndex,
        false);
}

ClodBoundingSphere CLodComputePreviousMeshletBounds(
    CLodMeshletDescriptor desc,
    CLodPageHeader pageHeader,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint vertexFlags,
    uint skinningInstanceSlot,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex)
{
    if ((vertexFlags & VERTEX_SKINNED) != 0u)
    {
        return CLodComputeSkinnedMeshletBoundsForPose(
            desc,
            pageHeader,
            pageSlabDescriptorIndex,
            pageSlabByteOffset,
            skinningInstanceSlot,
            metadata,
            assemblyTransformIndex,
            true);
    }

    ClodBoundingSphere bounds = { desc.bounds };
    return bounds;
}

ClodBoundingSphere CLodComputeMeshletBounds(
    CLodMeshletDescriptor desc,
    CLodPageHeader pageHeader,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint vertexFlags,
    uint skinningInstanceSlot,
    CLodMeshMetadata metadata,
    uint assemblyTransformIndex)
{
    if ((vertexFlags & VERTEX_SKINNED) != 0u)
    {
        return CLodComputeSkinnedMeshletBounds(
            desc,
            pageHeader,
            pageSlabDescriptorIndex,
            pageSlabByteOffset,
            skinningInstanceSlot,
            metadata,
            assemblyTransformIndex);
    }

    ClodBoundingSphere bounds = { desc.bounds };
    return bounds;
}

#endif // CLOD_REYES_TRANSITION_HLSLI
