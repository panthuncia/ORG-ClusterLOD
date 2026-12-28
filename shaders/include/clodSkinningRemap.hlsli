#ifndef CLOD_SKINNING_REMAP_HLSLI
#define CLOD_SKINNING_REMAP_HLSLI

// Part of CLod skinning (see clodSkinning.hlsli): assembly bone remaps and the conservative bone scale bound. It relies
// on the types clodSkinning.hlsli includes first.

#include "CLodHost/clod_deformation.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"

uint ResolveAssemblyBoneIndex(uint localJointId, uint assemblyTransformIndex)
{
    const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
    return localJointId < placement.boneRemapCount
        ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + localJointId)
        : localJointId;
}

SkinningInfluences ResolveAssemblySkinningInfluences(SkinningInfluences skinning, uint assemblyTransformIndex)
{
    const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
    if (placement.boneRemapCount == 0u)
    {
        return skinning;
    }

    skinning.joints0.x = skinning.joints0.x < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints0.x) : skinning.joints0.x;
    skinning.joints0.y = skinning.joints0.y < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints0.y) : skinning.joints0.y;
    skinning.joints0.z = skinning.joints0.z < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints0.z) : skinning.joints0.z;
    skinning.joints0.w = skinning.joints0.w < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints0.w) : skinning.joints0.w;
    skinning.joints1.x = skinning.joints1.x < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints1.x) : skinning.joints1.x;
    skinning.joints1.y = skinning.joints1.y < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints1.y) : skinning.joints1.y;
    skinning.joints1.z = skinning.joints1.z < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints1.z) : skinning.joints1.z;
    skinning.joints1.w = skinning.joints1.w < placement.boneRemapCount ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + skinning.joints1.w) : skinning.joints1.w;
    return skinning;
}

float SkinningMaxAxisScale_RowVector(ClodSkinMatrix M)
{
    // Conservative upper bound for the spectral norm of the affine linear
    // part. Max row length is not conservative when assembly conjugation
    // introduces shear. Gershgorin on A*A^T is exact for orthogonal rows and
    // remains conservative for the general case.
    const float3 r0 = M[0].xyz;
    const float3 r1 = M[1].xyz;
    const float3 r2 = M[2].xyz;
    const float d0 = dot(r0, r0);
    const float d1 = dot(r1, r1);
    const float d2 = dot(r2, r2);
    const float o01 = abs(dot(r0, r1));
    const float o02 = abs(dot(r0, r2));
    const float o12 = abs(dot(r1, r2));
    return sqrt(max(
        d0 + o01 + o02,
        max(d1 + o01 + o12, d2 + o02 + o12)));
}

#endif // CLOD_SKINNING_REMAP_HLSLI
