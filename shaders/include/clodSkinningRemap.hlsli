#ifndef CLOD_SKINNING_REMAP_HLSLI
#define CLOD_SKINNING_REMAP_HLSLI

// Part of CLod skinning (see clodSkinning.hlsli): assembly bone remaps and the conservative bone scale bound. It relies
// on the types clodSkinning.hlsli includes first.

#include "CLodHost/clod_deformation.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"

// The joint of a bone's name (CLodJointName), without the skeleton's slot.
uint CLodJointOfName(uint boneName)
{
    return CLodJointNameJoint((CLodJointName)boneName);
}

// The skinning row of the bones that a cluster names: that of one of the object's skeletons, by the placement's skin base and
// the cluster's skeleton slot. All names of a cluster have the same slot.
uint CLodClusterSkinningRow(uint drawRecordIndex, uint sourceSkinningSlot, uint assemblyTransformIndex, uint clusterSkeletonSlot)
{
    const uint firstRow = ClodHostFirstSkinningRow(drawRecordIndex, sourceSkinningSlot);
    if (!ClodHostIsValidSkinningSlot(firstRow))
    {
        return firstRow;
    }
    return ClodHostSkinningRow(firstRow, CLodLoadPlacementSkinBase(assemblyTransformIndex) + clusterSkeletonSlot);
}

// CLodClusterSkinningRow for one of many clusters with the same draw and placement: slotZeroRow is the row of those with slot 0.
uint CLodClusterSkinningRowInBatch(
    uint slotZeroRow, uint drawRecordIndex, uint sourceSkinningSlot, uint assemblyTransformIndex, uint clusterSkeletonSlot)
{
    [branch]
    if (clusterSkeletonSlot == 0u)
    {
        return slotZeroRow;
    }
    return CLodClusterSkinningRow(drawRecordIndex, sourceSkinningSlot, assemblyTransformIndex, clusterSkeletonSlot);
}

// Whether the caches of posed clusters may hold those of a skinning row: the wind evaluated it this frame for a view that draws it.
// An entry holds one row's pose and has the row in its key.
bool CLodDynamicWindRowIsVisible(uint skinningRow, uint visibleMembershipDescriptorIndex)
{
    if (!ClodHostSkinningRowIsDynamicWind(skinningRow))
    {
        return false;
    }
    StructuredBuffer<uint> visibleMembership = ResourceDescriptorHeap[visibleMembershipDescriptorIndex];
    return visibleMembership[ClodHostDynamicWindRowIndex(skinningRow)] != 0u;
}

// The joint in the skeleton of CLodClusterSkinningRow.
uint ResolveAssemblyBoneIndex(uint boneName, uint assemblyTransformIndex)
{
    // A part with a remap has one skeleton, so its names are joints.
    const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
    return boneName < placement.boneRemapCount
        ? CLodLoadAssemblyBoneRemapIndex(placement.boneRemapBase + boneName)
        : CLodJointOfName(boneName);
}

SkinningInfluences ResolveAssemblySkinningInfluences(SkinningInfluences skinning, uint assemblyTransformIndex)
{
    const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
    if (placement.boneRemapCount == 0u)
    {
        skinning.joints0 = uint4(CLodJointOfName(skinning.joints0.x), CLodJointOfName(skinning.joints0.y), CLodJointOfName(skinning.joints0.z), CLodJointOfName(skinning.joints0.w));
        skinning.joints1 = uint4(CLodJointOfName(skinning.joints1.x), CLodJointOfName(skinning.joints1.y), CLodJointOfName(skinning.joints1.z), CLodJointOfName(skinning.joints1.w));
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
