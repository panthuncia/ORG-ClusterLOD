#ifndef CLOD_CULLING_BOUNDS_HLSLI
#define CLOD_CULLING_BOUNDS_HLSLI

// Bounds of nodes and clusters as drawn (skinned, displaced), and their frustum and occlusion tests.

#include "CLodShaders/include/clodCullingTelemetry.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#if CLOD_PAGE_WALK
#include "CLodShaders/include/clodPartPages.hlsli"
#endif

static const uint CLOD_NODE_CULL_STATIC_BIND_POSE = 0u;
static const uint CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS = 1u;
static const uint CLOD_NODE_CULL_OVERFLOW_FALLBACK = 2u;
static const uint CLOD_NODE_CULL_ASSEMBLY_FALLBACK = 3u;
static const uint CLOD_NODE_CULL_INVALID_FALLBACK = 4u;

static const uint CLOD_MESHLET_BOUNDS_STATIC = 0u;
static const uint CLOD_MESHLET_BOUNDS_SKINNED_LIVE = 1u;
static const uint CLOD_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACK = 2u;
static const uint CLOD_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACK = 3u;

// Whether a cluster's sphere holds it as posed. The fallbacks carry the bind pose's sphere, by which no test may reject it.
bool CLodMeshletBoundsHoldPose(uint classification)
{
    return classification != CLOD_MESHLET_BOUNDS_SKINNED_INVALID_SLOT_FALLBACK &&
        classification != CLOD_MESHLET_BOUNDS_SKINNED_NO_VALID_BONE_FALLBACK;
}

void CLodTelemetryExplicitNodeBoneCount(uint boneCount)
{
    if (!CLodWorkGraphTelemetryEnabled())
    {
        return;
    }

    WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT, boneCount);
    const uint histogramCounter =
        boneCount == 1u ? WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_1 :
        boneCount == 2u ? WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_2 :
        boneCount <= 4u ? WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_3_TO_4 :
        boneCount <= 8u ? WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_5_TO_8 :
        WG_COUNTER_NODE_BOUNDS_EXPLICIT_BONE_COUNT_9_PLUS;
    WGTelemetryAdd(histogramCounter, 1u);
}

void CLodTelemetryNodeCullClassification(uint classification)
{
    if (classification == CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS)
        WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_EXPLICIT_EVALUATIONS, 1u);
    else if (classification == CLOD_NODE_CULL_OVERFLOW_FALLBACK)
        WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_OVERFLOW_FALLBACKS, 1u);
    else if (classification == CLOD_NODE_CULL_ASSEMBLY_FALLBACK)
        WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_ASSEMBLY_FALLBACKS, 1u);
    else if (classification == CLOD_NODE_CULL_INVALID_FALLBACK)
        WGTelemetryAdd(WG_COUNTER_NODE_BOUNDS_INVALID_FALLBACKS, 1u);
}

uint CLodResolveAnimatedNodeCullSphereForPose(
    uint nodeLocalId,
    float4 bindSphere,
    CLodMeshMetadata metadata,
    uint drawRecordIndex,
    uint sourceSkinningInstanceSlot,
    uint assemblyTransformIndex,
    bool previousPose,
    out ClodBoundingSphere resolvedBounds)
{
    resolvedBounds.sphere = bindSphere;
#if CLOD_PAGE_WALK
    // nodeLocalId is the node's name (CLodNodeName).
    CLodNodeBones nodeBones;
    if (!CLodTryFindPageNodeBones(nodeLocalId, nodeBones))
        return CLOD_NODE_CULL_INVALID_FALLBACK;
    const uint boneCount = nodeBones.count;
    const uint flags = nodeBones.flags;
#else
    ClusterLODNodeSkinningInfo nodeInfo;
    if (!CLodTryLoadNodeSkinningInfo(metadata, nodeLocalId, nodeInfo))
        return CLOD_NODE_CULL_INVALID_FALLBACK;
    const uint boneCount = CLodNodeBoneCount(nodeInfo);
    const uint flags = CLodNodeSkinningFlags(nodeInfo);
#endif
	const uint fallbackFlags = CLOD_NODE_SKINNING_FLAG_OVERFLOW | CLOD_NODE_SKINNING_FLAG_COARSE_FALLBACK;
	const bool hasStaticParts = flags == CLOD_NODE_SKINNING_FLAG_STATIC_PARTS;
	if (!hasStaticParts && ((flags & ~fallbackFlags) != 0u || flags == fallbackFlags || (flags != 0u && boneCount != 0u)))
		return CLOD_NODE_CULL_INVALID_FALLBACK;
    if ((flags & CLOD_NODE_SKINNING_FLAG_COARSE_FALLBACK) != 0u)
        return CLOD_NODE_CULL_ASSEMBLY_FALLBACK;
    if ((flags & CLOD_NODE_SKINNING_FLAG_OVERFLOW) != 0u)
        return CLOD_NODE_CULL_OVERFLOW_FALLBACK;
    if (boneCount == 0u)
        return CLOD_NODE_CULL_STATIC_BIND_POSE;
    const uint skinningInstanceSlot =
        ClodHostResolveAssemblySkinningSlot(
            drawRecordIndex, sourceSkinningInstanceSlot, assemblyTransformIndex);
#if CLOD_PAGE_WALK
    if (!ClodHostIsValidSkinningSlot(skinningInstanceSlot) || boneCount > CLOD_NODE_BONE_LIMIT_HARD_MAX)
        return CLOD_NODE_CULL_INVALID_FALLBACK;
#else
    if (!ClodHostIsValidSkinningSlot(skinningInstanceSlot) ||
        boneCount > min(metadata.nodeBoneLimit, CLOD_NODE_BONE_LIMIT_HARD_MAX) ||
        nodeInfo.boneListOffset > metadata.nodeBoneIndexCount ||
        boneCount > metadata.nodeBoneIndexCount - nodeInfo.boneListOffset)
        return CLOD_NODE_CULL_INVALID_FALLBACK;

	uint firstNodeBone = 0u;
	if (!CLodTryFindNodeBones(metadata, nodeInfo, boneCount, firstNodeBone))
		return CLOD_NODE_CULL_INVALID_FALLBACK;
#endif
	if (skinningInstanceSlot >= ClodHostSkinningInstanceCount())
		return CLOD_NODE_CULL_INVALID_FALLBACK;
    const ClodSkinningInfo skinningInfo = ClodHostLoadSkinningInfo(skinningInstanceSlot);
	const uint boneMatrixDimension = ClodHostBoneMatrixCount();
#if !CLOD_PAGE_WALK
	if (assemblyTransformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL &&
		(assemblyTransformIndex < metadata.assemblyTransformBase ||
		 assemblyTransformIndex - metadata.assemblyTransformBase >= metadata.assemblyTransformCount))
		return CLOD_NODE_CULL_INVALID_FALLBACK;
	const uint assemblyBoneRemapIndexDimension = CLodAssemblyBoneRemapIndexCount();
#endif
	const CLodAssemblyPlacement placement = CLodLoadAssemblyPlacement(assemblyTransformIndex);
    CLodTelemetryExplicitNodeBoneCount(boneCount);
    float3 mergedCenter = 0.0f.xxx;
    float mergedRadius = 0.0f;
    bool hasValidBone = false;
    [loop]
    for (uint bone = 0u; bone < boneCount; ++bone)
    {
#if CLOD_PAGE_WALK
		const uint localJoint = CLodLoadPageNodeBone(nodeBones, bone);
#else
		const uint localJoint = CLodLoadNodeBone(firstNodeBone + bone);
#endif
		uint jointIndex = localJoint;
		if (placement.boneRemapCount != 0u)
		{
			const uint remapIndex = placement.boneRemapBase + localJoint;
			if (localJoint >= placement.boneRemapCount
#if !CLOD_PAGE_WALK
				|| remapIndex < placement.boneRemapBase || remapIndex >= assemblyBoneRemapIndexDimension
#endif
			)
				return CLOD_NODE_CULL_INVALID_FALLBACK;
			jointIndex = CLodLoadAssemblyBoneRemapIndex(remapIndex);
		}
		const uint compactJointIndex = ClodHostSkinBoneIndex(skinningInfo, jointIndex);
        const uint matrixBase = previousPose
            ? ClodHostSkinPrevMatrixOffset(skinningInfo)
            : ClodHostSkinMatrixOffset(skinningInfo);
		const uint matrixIndex = matrixBase + compactJointIndex;
		if (compactJointIndex == 0xFFFFFFFFu || jointIndex >= ClodHostSkinSourceBoneCount(skinningInfo) || matrixIndex < matrixBase ||
			matrixIndex >= boneMatrixDimension)
            return CLOD_NODE_CULL_INVALID_FALLBACK;
        const float4x4 boneSkinMatrix = ConvertExpandedSkinMatrixToAssemblyLocal(
            ClodHostLoadBoneMatrix(matrixIndex),
            assemblyTransformIndex);
        const float3 transformedCenter = mul(float4(bindSphere.xyz, 1.0f), boneSkinMatrix).xyz;
        const float transformedRadius = bindSphere.w * SkinningMaxAxisScale_RowVector(boneSkinMatrix);
        if (!all(isfinite(transformedCenter)) || !isfinite(transformedRadius))
            return CLOD_NODE_CULL_INVALID_FALLBACK;
        if (!hasValidBone)
        {
            mergedCenter = transformedCenter;
            mergedRadius = transformedRadius;
            hasValidBone = true;
        }
        else
        {
            CLodMergeBoundingSphere(mergedCenter, mergedRadius, transformedCenter, transformedRadius);
        }
    }
    if (!hasValidBone) return CLOD_NODE_CULL_INVALID_FALLBACK;
    if (hasStaticParts)
        CLodMergeBoundingSphere(mergedCenter, mergedRadius, bindSphere.xyz, bindSphere.w);
    resolvedBounds.sphere = float4(mergedCenter, mergedRadius * (1.0f + 1.0e-5f));
    return CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS;
}

uint CLodResolveAnimatedNodeCullSphere(
    uint nodeLocalId,
    float4 bindSphere,
    CLodMeshMetadata metadata,
    uint drawRecordIndex,
    uint sourceSkinningInstanceSlot,
    uint assemblyTransformIndex,
    out ClodBoundingSphere resolvedBounds)
{
    return CLodResolveAnimatedNodeCullSphereForPose(
        nodeLocalId,
        bindSphere,
        metadata,
        drawRecordIndex,
        sourceSkinningInstanceSlot,
        assemblyTransformIndex,
        false,
        resolvedBounds);
}

bool CLodNodeBoundsSupportOcclusion(uint classification)
{
    return classification == CLOD_NODE_CULL_STATIC_BIND_POSE ||
        classification == CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS;
}

ClodBoundingSphere CLodNodeOcclusionSphere(
    float4 bindSphere,
    ClodBoundingSphere resolvedBounds,
    uint classification)
{
    if (classification == CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS)
    {
        float3 mergedCenter = resolvedBounds.sphere.xyz;
        float mergedRadius = resolvedBounds.sphere.w;
        CLodMergeBoundingSphere(
            mergedCenter,
            mergedRadius,
            bindSphere.xyz,
            bindSphere.w);
        resolvedBounds.sphere = float4(
            mergedCenter,
            mergedRadius * (1.0f + 1.0e-5f));
    }
    return resolvedBounds;
}

static const uint CLOD_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_STRIDE = 48u;
static const uint CLOD_DYNAMIC_WIND_BOUNDS_CACHE_MAX_PROBES = 8u;

uint CLodDynamicWindBoundsCacheHash(
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint localMeshletIndex,
    uint skinningInstanceSlot)
{
    uint hash = 0x811C9DC5u;
    hash = (hash ^ drawRecordIndex) * 0x01000193u;
    hash = (hash ^ assemblyTransformIndex) * 0x01000193u;
    hash = (hash ^ pageSlabDescriptorIndex) * 0x01000193u;
    hash = (hash ^ pageSlabByteOffset) * 0x01000193u;
    hash = (hash ^ localMeshletIndex) * 0x01000193u;
    hash = (hash ^ skinningInstanceSlot) * 0x01000193u;
    hash ^= hash >> 16u;
    hash *= 0x7FEB352Du;
    hash ^= hash >> 15u;
    return hash;
}

bool CLodDynamicWindBoundsCacheKeyMatches(
    RWByteAddressBuffer cache,
    uint byteOffset,
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint localMeshletIndex,
    uint skinningInstanceSlot)
{
    return cache.Load(byteOffset + 4u) == drawRecordIndex &&
        cache.Load(byteOffset + 8u) == assemblyTransformIndex &&
        cache.Load(byteOffset + 12u) == pageSlabDescriptorIndex &&
        cache.Load(byteOffset + 16u) == pageSlabByteOffset &&
        cache.Load(byteOffset + 20u) == localMeshletIndex &&
        cache.Load(byteOffset + 24u) == skinningInstanceSlot;
}

bool CLodTryLoadDynamicWindMeshletBounds(
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint localMeshletIndex,
    uint skinningInstanceSlot,
    out ClodBoundingSphere bounds)
{
    bounds.sphere = 0.0f.xxxx;
    const uint entryCount = CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_COUNT;
    if (entryCount == 0u || CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_DESCRIPTOR_INDEX == 0u)
        return false;
    RWByteAddressBuffer cache =
        ResourceDescriptorHeap[CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_DESCRIPTOR_INDEX];
    const uint hash = CLodDynamicWindBoundsCacheHash(
        drawRecordIndex, assemblyTransformIndex, pageSlabDescriptorIndex,
        pageSlabByteOffset, localMeshletIndex, skinningInstanceSlot);
    const uint readyState = (CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_GENERATION << 1u) | 1u;
    [unroll]
    for (uint probe = 0u; probe < CLOD_DYNAMIC_WIND_BOUNDS_CACHE_MAX_PROBES; ++probe)
    {
        const uint entryIndex = (hash + probe) % entryCount;
        const uint byteOffset = entryIndex * CLOD_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_STRIDE;
        if (cache.Load(byteOffset) == readyState &&
            CLodDynamicWindBoundsCacheKeyMatches(
                cache, byteOffset, drawRecordIndex, assemblyTransformIndex,
                pageSlabDescriptorIndex, pageSlabByteOffset, localMeshletIndex,
                skinningInstanceSlot))
        {
            bounds.sphere = asfloat(cache.Load4(byteOffset + 32u));
            return true;
        }
    }
    return false;
}

bool CLodTryInsertDynamicWindMeshletBounds(
    uint drawRecordIndex,
    uint assemblyTransformIndex,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint localMeshletIndex,
    uint skinningInstanceSlot,
    ClodBoundingSphere bounds)
{
    const uint entryCount = CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_COUNT;
    if (entryCount == 0u || CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_DESCRIPTOR_INDEX == 0u)
        return false;
    RWByteAddressBuffer cache =
        ResourceDescriptorHeap[CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_DESCRIPTOR_INDEX];
    const uint hash = CLodDynamicWindBoundsCacheHash(
        drawRecordIndex, assemblyTransformIndex, pageSlabDescriptorIndex,
        pageSlabByteOffset, localMeshletIndex, skinningInstanceSlot);
    const uint writingState = CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_GENERATION << 1u;
    const uint readyState = writingState | 1u;
    [unroll]
    for (uint probe = 0u; probe < CLOD_DYNAMIC_WIND_BOUNDS_CACHE_MAX_PROBES; ++probe)
    {
        const uint entryIndex = (hash + probe) % entryCount;
        const uint byteOffset = entryIndex * CLOD_DYNAMIC_WIND_BOUNDS_CACHE_ENTRY_STRIDE;
        const uint oldState = cache.Load(byteOffset);
        if (oldState == readyState &&
            CLodDynamicWindBoundsCacheKeyMatches(
                cache, byteOffset, drawRecordIndex, assemblyTransformIndex,
                pageSlabDescriptorIndex, pageSlabByteOffset, localMeshletIndex,
                skinningInstanceSlot))
        {
            WGTelemetryAdd(WG_COUNTER_DYNAMIC_WIND_BOUNDS_CACHE_RACES, 1u);
            return true;
        }
        if ((oldState >> 1u) == CLOD_WG_DYNAMIC_WIND_BOUNDS_CACHE_GENERATION)
            continue;
        uint observedState = 0u;
        cache.InterlockedCompareExchange(byteOffset, oldState, writingState, observedState);
        if (observedState != oldState)
            continue;
        cache.Store(byteOffset + 4u, drawRecordIndex);
        cache.Store(byteOffset + 8u, assemblyTransformIndex);
        cache.Store(byteOffset + 12u, pageSlabDescriptorIndex);
        cache.Store(byteOffset + 16u, pageSlabByteOffset);
        cache.Store(byteOffset + 20u, localMeshletIndex);
        cache.Store(byteOffset + 24u, skinningInstanceSlot);
        cache.Store(byteOffset + 28u, hash);
        cache.Store4(byteOffset + 32u, asuint(bounds.sphere));
        DeviceMemoryBarrier();
        uint replacedState = 0u;
        cache.InterlockedExchange(byteOffset, readyState, replacedState);
        return true;
    }
    return false;
}

// Conservative max-axis scale from a row-vector local->world
float MaxAxisScale_RowVector(float4x4 M)
{
    float3 ax = float3(M[0][0], M[0][1], M[0][2]);
    float3 ay = float3(M[1][0], M[1][1], M[1][2]);
    float3 az = float3(M[2][0], M[2][1], M[2][2]);
    return max(length(ax), max(length(ay), length(az)));
}

ClodBoundingSphere ComputeSkinnedMeshletBounds(
    CLodMeshletDescriptor desc,
    CLodPageHeader pageHeader,
    uint pageSlabDescriptorIndex,
    uint pageSlabByteOffset,
    uint skinningInstanceSlot)
{
    ClodBoundingSphere staticBounds = { desc.bounds };
    if (!ClodHostIsValidSkinningSlot(skinningInstanceSlot) || CLodDescBoneCount(desc) == 0u)
    {
        return staticBounds;
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[pageSlabDescriptorIndex];
    const uint boneListBase = pageSlabByteOffset + pageHeader.boneIndexStreamOffset + desc.boneListOffset * 4u;

    float3 mergedCenter = float3(0.0f, 0.0f, 0.0f);
    float mergedRadius = 0.0f;
    bool mergedInitialized = false;

    [loop]
    for (uint boneIndex = 0; boneIndex < CLodDescBoneCount(desc); ++boneIndex)
    {
        const uint jointIndex = slab.Load(boneListBase + boneIndex * 4u);
        const float4x4 boneSkinMatrix = ClodHostLoadSkinMatrixForSlot(skinningInstanceSlot, jointIndex);
        const float3 transformedCenter = mul(float4(staticBounds.sphere.xyz, 1.0f), boneSkinMatrix).xyz;
        const float transformedRadius = staticBounds.sphere.w * SkinningMaxAxisScale_RowVector(boneSkinMatrix);

        if (!mergedInitialized)
        {
            mergedCenter = transformedCenter;
            mergedRadius = transformedRadius;
            mergedInitialized = true;
            continue;
        }

        const float3 delta = transformedCenter - mergedCenter;
        const float dist = length(delta);
        if (dist + transformedRadius <= mergedRadius)
        {
            continue;
        }
        if (dist + mergedRadius <= transformedRadius)
        {
            mergedCenter = transformedCenter;
            mergedRadius = transformedRadius;
            continue;
        }

        const float newRadius = 0.5f * (dist + mergedRadius + transformedRadius);
        const float t = (newRadius - mergedRadius) / max(dist, 1e-12f);
        mergedCenter += delta * t;
        mergedRadius = newRadius;
    }

    if (!mergedInitialized)
    {
        return staticBounds;
    }

    ClodBoundingSphere result = { float4(mergedCenter, mergedRadius * (1.0f + 1e-5f)) };
    return result;
}

float3 ToViewSpace(float3 objectCenter, row_major matrix objectModelMatrix, row_major matrix viewMatrix)
{
    float4 worldSpaceCenter = mul(float4(objectCenter, 1.0f), objectModelMatrix);
    return mul(worldSpaceCenter, viewMatrix).xyz;
}

bool SphereOutsideFrustumViewSpace(float3 viewSpaceCenter, float radius, ClodCamera camera)
{
    [unroll]
    for (uint i = 0; i < 6; ++i)
    {
        float4 plane = camera.clippingPlanes[i].plane;
        float distanceToPlane = dot(plane.xyz, viewSpaceCenter) + plane.w;
        if (distanceToPlane < -radius)
        {
            return true;
        }
    }

    return false;
}

// The frustum test of a draw's object sphere, with the draw's displacement bound added.
bool CLodDrawSphereOutsideFrustum(
    ClodMeshTemplate meshTemplate,
    ClodCamera camera,
    float3 viewSpaceCenter,
    float radiusWorld,
    float uniformScale)
{
    return SphereOutsideFrustumViewSpace(viewSpaceCenter, radiusWorld + meshTemplate.displacementBound * uniformScale, camera);
}

// displacementBound: the draw's (ClodMeshTemplate). The spheres hold the undisplaced mesh.
bool CLodNodeBoundsOutsideFrustum(
    uint classification,
    float4 bindSphere,
    ClodBoundingSphere resolvedSphere,
    row_major matrix objectModelMatrix,
    float uniformScale,
    float displacementBound,
    ClodCamera camera)
{
    if (classification == CLOD_NODE_CULL_OVERFLOW_FALLBACK ||
        classification == CLOD_NODE_CULL_ASSEMBLY_FALLBACK ||
        classification == CLOD_NODE_CULL_INVALID_FALLBACK)
    {
        return false;
    }

    const float3 resolvedCenterView = ToViewSpace(
        resolvedSphere.sphere.xyz,
        objectModelMatrix,
        camera.view);
    const bool resolvedOutside = SphereOutsideFrustumViewSpace(
        resolvedCenterView,
        (resolvedSphere.sphere.w + displacementBound) * uniformScale,
        camera);
    if (classification != CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS)
    {
        return resolvedOutside;
    }

    // Animated voxel leaves can contain rigid static-sentinel cubes alongside
    // skinned cubes. The accepted node bound must cover both copies because it
    // authorizes inline emission without a second per-cluster frustum test.
    const float3 bindCenterView = ToViewSpace(bindSphere.xyz, objectModelMatrix, camera.view);
    const bool bindOutside = SphereOutsideFrustumViewSpace(
        bindCenterView,
        (bindSphere.w + displacementBound) * uniformScale,
        camera);
    return bindOutside && resolvedOutside;
}

bool SphereOutsideFrustumViewSpace(float3 viewSpaceCenter, float radius, float4 planes[6])
{
    [unroll]
    for (uint i = 0; i < 6; ++i)
    {
        float distanceToPlane = dot(planes[i].xyz, viewSpaceCenter) + planes[i].w;
        if (distanceToPlane < -radius)
        {
            return true;
        }
    }

    return false;
}

// The occlusion test of a draw's object or node sphere. The sphere holds the undisplaced mesh, but Reyes draws it displaced, so
// it is tested with the draw's displacement bound added.
bool CLodDrawSphereOccluded(
    ClodMeshTemplate meshTemplate,
    ClodCamera camera,
    float3 viewSpaceCenter,
    float radiusWorld,
    float uniformScale,
    uint depthMapDescriptorIndex,
    row_major matrix projection)
{
    bool occluded = false;
    OcclusionCullingPerspectiveTexture2D(
        occluded, camera, viewSpaceCenter, -viewSpaceCenter.z, radiusWorld + meshTemplate.displacementBound * uniformScale,
        depthMapDescriptorIndex, projection);
    return occluded;
}

#endif // CLOD_CULLING_BOUNDS_HLSLI
