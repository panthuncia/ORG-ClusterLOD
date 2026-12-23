// Hardware rasterizer for CLod clusters: a mesh shader, dispatched per raster bucket, that pairs
// with one of the output pixel shaders (visibility, deep visibility, virtual shadow, AVBOIT).
//
//   CLodLoadRasterCluster   shared with softwareRaster.hlsl
//   MSBuildVertex           fetch, skin and project one vertex
//   MSEmitTriangles         decode triangles and their primitive IDs
//
// Virtual shadow variants add a step ahead of SetMeshOutputCounts: project the vertices into
// groupshared memory and keep only the triangles that touch a page needing render.

#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/CLod/clodPageFormat.h"

// The mesh shader's group: one wave.
#define CLOD_MESH_SHADER_GROUP_SIZE 32
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"

#ifndef CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
#define CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW 0
#endif
#define CLOD_RASTER_CLUSTER_VIRTUAL_SHADOW CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW

#include "CLodShaders/include/clodRasterCluster.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodClusterFormat.hlsli"
#if defined(PSO_ALPHA_TEST)
// The UV set the host's alpha test samples (ClodHostCoverageUvSet): the mesh shader decodes that stream for the pixel shader.
#include "CLodHost/clod_material_raster.hlsli"
#endif

#ifndef CLOD_ENABLE_SOURCE_GROUP_VALIDATION
#define CLOD_ENABLE_SOURCE_GROUP_VALIDATION 0
#endif
#if CLOD_ENABLE_SOURCE_GROUP_VALIDATION
#include "CLodShaders/include/clodSourceGroupValidation.hlsli"
#endif

#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
#include "CLodShaders/include/clodRasterVirtualShadow.hlsli"
#endif

static const uint WG_COUNTER_RASTER_MESH_SHADER_GROUPS = 88u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_IN_RANGE = 89u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED = 90u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_OUTPUT_TRIANGLES = 91u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_ZERO_TRIANGLE_OUTPUTS = 92u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_ZERO_PAGE_SLAB = 93u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_MESHLET_OOB = 94u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_INVALID_OUTPUT_COUNTS = 95u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_SOURCE_GROUP_MISMATCH = 103u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_SKINNED_GROUPS = 235u;
static const uint WG_COUNTER_RASTER_MESH_SHADER_SKINNED_OUTPUT_TRIANGLES = 237u;

void MSTelemetryAdd(uint counterIndex, uint value)
{
    if (CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX == 0xFFFFFFFFu || value == 0u)
    {
        return;
    }

    RWStructuredBuffer<uint> telemetryCounters = ResourceDescriptorHeap[CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX];
    InterlockedAdd(telemetryCounters[counterIndex], value);
}

void MSRecordClusterTelemetry(uint loadResult)
{
#if defined(PSO_SKINNED)
    MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_SKINNED_GROUPS, 1u);
#endif
    MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_IN_RANGE, 1u);
    if (loadResult == CLOD_RASTER_CLUSTER_OK)
    {
        return;
    }

    MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED, 1u);
#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
    // The cluster's pages are not complete this frame: none may be taken as empty.
    RWStructuredBuffer<VsmStats> vsmStats =
        ResourceDescriptorHeap[ResourceDescriptorIndex(Vsm::Stats)];
    InterlockedAdd(vsmStats[0].rasterWorkDroppedCount, 1u);
#endif
    if (loadResult == CLOD_RASTER_CLUSTER_ZERO_PAGE_SLAB)
    {
        MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_ZERO_PAGE_SLAB, 1u);
    }
    else if (loadResult == CLOD_RASTER_CLUSTER_MESHLET_OOB)
    {
        MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_MESHLET_OOB, 1u);
    }
    else
    {
        MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_INIT_FAILED_INVALID_OUTPUT_COUNTS, 1u);
    }
}

void MSRecordOutputTelemetry(uint outputTriangleCount)
{
    MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_OUTPUT_TRIANGLES, outputTriangleCount);
#if defined(PSO_SKINNED)
    MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_SKINNED_OUTPUT_TRIANGLES, outputTriangleCount);
#endif
    if (outputTriangleCount == 0u)
    {
        MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_ZERO_TRIANGLE_OUTPUTS, 1u);
    }
}

// ---------------------------------------------------------------------------------------------
// Vertices
// ---------------------------------------------------------------------------------------------

// Per-cluster state each lane needs while building vertices.
struct MSVertexContext
{
    uint visibleClusterIndex; // Written to the visibility buffer, so unsorted.
    uint shadowVsmPayload;
    float2 viewportScale;
    // Where the view's [-1, 1] lands in the target, in units of its width: a local light face's mip is a
    // rectangle of its slice's 16K canvas (VsmLocalMipPageOrigin).
    float2 viewportOffset;
#if defined(PSO_ALPHA_TEST)
    CLodAttributeStream coverageUvStream; // the UV set the host's coverage hook samples (ClodHostCoverageUvSet)
    CLodAttributeStream sampleUvStreams[CLOD_RASTER_SAMPLE_MAX_UV_SETS]; // the raster sample's UV sets on demand (clodRasterSample.hlsli)
#endif
};

#if defined(PSO_ALPHA_TEST)
// The raster sample's per-vertex fields the host asks for (clodRasterSample.hlsli), into the vertex output.
void MSWriteRasterSample(inout VisBufferPSInput result, CLodRasterCluster cluster, MSVertexContext context, ByteAddressBuffer slab,
    uint vertexIndex, float3 position)
{
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_POSITION)
    result.samplePosition = position;
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_INSTANCE)
    result.sampleInstance = uint2(cluster.drawRecordIndex, cluster.assemblyTransformIndex);
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(0))
    result.sampleUv0 = CLodDecodeUv(slab, context.sampleUvStreams[0], vertexIndex);
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(1))
    result.sampleUv1 = CLodDecodeUv(slab, context.sampleUvStreams[1], vertexIndex);
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(2))
    result.sampleUv2 = CLodDecodeUv(slab, context.sampleUvStreams[2], vertexIndex);
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(3))
    result.sampleUv3 = CLodDecodeUv(slab, context.sampleUvStreams[3], vertexIndex);
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_COLOR)
    result.sampleColor = CLodRasterLoadColor(cluster, slab, vertexIndex);
#endif
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_NORMAL)
    result.sampleNormal = CLodRasterLoadNormal(cluster, slab, vertexIndex);
#endif
}
#endif

// Maps the view's [-1, 1] onto [offset, offset + scale] of the target (in target widths, y down).
float4 MSApplyViewportScale(float4 clipPosition, float2 viewportScale, float2 viewportOffset)
{
    clipPosition.x = clipPosition.x * viewportScale.x + clipPosition.w * (viewportScale.x - 1.0f + 2.0f * viewportOffset.x);
    clipPosition.y = clipPosition.y * viewportScale.y + clipPosition.w * (1.0f - viewportScale.y - 2.0f * viewportOffset.y);
    return clipPosition;
}

VisBufferPSInput MSBuildVertex(CLodRasterCluster cluster, MSVertexContext context, ByteAddressBuffer slab, uint vertexIndex)
{
    float3 position = CLodRasterLoadPosition(cluster, slab, vertexIndex);
#if defined(PSO_SKINNED)
    position = CLodRasterSkinPosition(cluster, slab, vertexIndex, position);
#endif

    VisBufferPSInput result = (VisBufferPSInput)0;
    result.position = MSApplyViewportScale(CLodRasterClipPosition(cluster, position), context.viewportScale, context.viewportOffset);
    result.linearDepth = CLodRasterLinearDepth(cluster, position);
#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
#if CLOD_VSM_RASTER_BLOCK_CLIP_DISTANCES
    result.virtualShadowClipDistances = CLodVirtualShadowBuildBlockClipDistances(result.position, context.shadowVsmPayload);
#endif
    result.shadowClipmapIndex = context.shadowVsmPayload;
#else
    result.visibleClusterIndex = context.visibleClusterIndex;
#endif
#if defined(PSO_ALPHA_TEST)
    result.texcoord = CLodDecodeUv(slab, context.coverageUvStream, vertexIndex);
    result.rasterMaterial = cluster.rasterMaterial;
    MSWriteRasterSample(result, cluster, context, slab, vertexIndex, position);
#endif
#if !defined(CLOD_RASTER_SINGLE_VIEW)
    result.viewID = cluster.viewID;
#endif
    return result;
}

MSVertexContext MSLoadVertexContext(
    CLodRasterCluster cluster,
    uint4 packedCluster,
    uint visibleClusterIndex,
    ClodViewRasterInfo viewRasterInfo)
{
    MSVertexContext context = (MSVertexContext)0;
    context.visibleClusterIndex = visibleClusterIndex;
    context.shadowVsmPayload = CLodVisibleClusterVsmPayload(packedCluster);
    context.viewportScale = float2(viewRasterInfo.viewportScaleX, viewRasterInfo.viewportScaleY);
#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
    const uint localMip = CLodVisibleClusterVsmLocalMipFromPayload(context.shadowVsmPayload);
    if (localMip < kVsmLocalMipCount)
    {
        const float canvasPages = (float)kVsmMaxPageTableResolution;
        context.viewportScale = ((float)VsmLocalMipPagesPerAxis(localMip) / canvasPages).xx;
        context.viewportOffset = (float2)VsmLocalMipPageOrigin(localMip) / canvasPages;
    }
#endif
#if defined(PSO_ALPHA_TEST)
    context.coverageUvStream = CLodRasterLoadAttributeStream(cluster, ClodHostCoverageUvSet(cluster.rasterMaterial));
    [unroll]
    for (uint set = 0u; set < CLOD_RASTER_SAMPLE_MAX_UV_SETS; ++set)
    {
        if (CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_UV_SET(set)))
        {
            context.sampleUvStreams[set] = CLodRasterLoadAttributeStream(cluster, set);
        }
    }
#endif
    return context;
}

// ---------------------------------------------------------------------------------------------
// Virtual shadow triangle filter
// ---------------------------------------------------------------------------------------------

#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
static const uint kMSInvalidTriangleOutputIndex = 0xFFFFFFFFu;

// Only what varies per vertex. Groupshared comes out of the same SM memory as the mesh shader's outputs, so the full
// output vertex is rebuilt from these and the cluster's constants (MSVirtualShadowOutputVertex).
groupshared float4 gs_positions[MS_MESHLET_SIZE];
groupshared float gs_linearDepths[MS_MESHLET_SIZE];
#if defined(PSO_ALPHA_TEST)
groupshared float2 gs_texcoords[MS_MESHLET_SIZE];
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_POSITION)
groupshared float3 gs_samplePositions[MS_MESHLET_SIZE];
#endif
#endif
groupshared uint gs_triangleOutputIndex[MS_MESHLET_SIZE];
groupshared uint gs_keptTriangleCount;

VisBufferPSInput MSVirtualShadowOutputVertex(CLodRasterCluster cluster, MSVertexContext context, ByteAddressBuffer slab, uint vertexIndex)
{
    VisBufferPSInput result = (VisBufferPSInput)0;
    result.position = gs_positions[vertexIndex];
    result.linearDepth = gs_linearDepths[vertexIndex];
#if CLOD_VSM_RASTER_BLOCK_CLIP_DISTANCES
    result.virtualShadowClipDistances = CLodVirtualShadowBuildBlockClipDistances(result.position, context.shadowVsmPayload);
#endif
    result.shadowClipmapIndex = context.shadowVsmPayload;
#if defined(PSO_ALPHA_TEST)
    result.texcoord = gs_texcoords[vertexIndex];
    result.rasterMaterial = cluster.rasterMaterial;
    // The raster sample: the position from groupshared, the rest decoded again (UV sets) or per cluster.
    MSWriteRasterSample(result, cluster, context, slab, vertexIndex, 0.0f.xxx);
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_POSITION)
    result.samplePosition = gs_samplePositions[vertexIndex];
#endif
#endif
#if !defined(CLOD_RASTER_SINGLE_VIEW)
    result.viewID = cluster.viewID;
#endif
    return result;
}

// Projects the vertices into groupshared memory, then decides which triangles to keep. Returns
// how many were kept. All lanes of a group call this together, since they share a cluster.
uint MSFilterVirtualShadowTriangles(
    CLodRasterCluster cluster,
    MSVertexContext context,
    ClodViewRasterInfo viewRasterInfo,
    uint4 packedCluster,
    ByteAddressBuffer slab,
    uint laneIndex)
{
    if (laneIndex == 0u)
    {
        gs_keptTriangleCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint vertexIndex = laneIndex; vertexIndex < cluster.vertexCount; vertexIndex += CLOD_MESH_SHADER_GROUP_SIZE)
    {
        const VisBufferPSInput vertex = MSBuildVertex(cluster, context, slab, vertexIndex);
        gs_positions[vertexIndex] = vertex.position;
        gs_linearDepths[vertexIndex] = vertex.linearDepth;
#if defined(PSO_ALPHA_TEST)
        gs_texcoords[vertexIndex] = vertex.texcoord;
#if CLOD_RASTER_SAMPLE_WANTS(CLOD_RASTER_SAMPLE_POSITION)
        gs_samplePositions[vertexIndex] = vertex.samplePosition;
#endif
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    VsmClipmapInfo clipmapInfo = (VsmClipmapInfo)0;
    bool hasClipmapInfo = false;
    StructuredBuffer<VsmClipmapInfo> clipmapInfos =
        VsmSlicesBuffer();
    StructuredBuffer<uint> viewSlices = VsmViewSlicesBuffer();
    const uint clipmapIndex = CLodVisibleClusterVsmSliceFromPayload(
        CLodVisibleClusterVsmPayload(packedCluster), cluster.viewID, viewSlices);
    if (clipmapIndex < kVsmMaxSliceCount)
    {
        clipmapInfo = clipmapInfos[clipmapIndex];
        hasClipmapInfo = VsmClipmapIsValid(clipmapInfo) && VsmViewRendersSlice(cluster.viewID, clipmapIndex, clipmapInfo, viewSlices);
    }

    RWTexture2DArray<uint> pageTable = ResourceDescriptorHeap[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX];
    const uint triangleStreamAddress = CLodRasterTriangleStreamAddress(cluster);
    for (uint triangleIndex = laneIndex; triangleIndex < cluster.triangleCount; triangleIndex += CLOD_MESH_SHADER_GROUP_SIZE)
    {
        gs_triangleOutputIndex[triangleIndex] = kMSInvalidTriangleOutputIndex;

        uint3 vertices = CLodDecodeTriangle(slab, triangleStreamAddress, triangleIndex);
        if (cluster.reverseWinding != 0u)
        {
            vertices = vertices.xzy;
        }

        if (hasClipmapInfo &&
            CLodTriangleTouchesRenderableVirtualShadowPages(
                gs_positions[vertices.x],
                gs_positions[vertices.y],
                gs_positions[vertices.z],
                viewRasterInfo,
                context.shadowVsmPayload,
                clipmapInfo,
                pageTable))
        {
            uint outputIndex = 0u;
            InterlockedAdd(gs_keptTriangleCount, 1u, outputIndex);
            gs_triangleOutputIndex[triangleIndex] = outputIndex;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    return gs_keptTriangleCount;
}
#endif

// ---------------------------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------------------------

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(CLOD_MESH_SHADER_GROUP_SIZE, 1, 1)]
void ClusterLODBucketMSMain(
    const uint laneIndex : SV_GroupThreadID,
    const uint3 groupID : SV_GroupID,
    out vertices VisBufferPSInput outputVertices[MS_MESHLET_SIZE],
    out indices uint3 outputTriangles[MS_MESHLET_SIZE]
#if !CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
    // The virtual shadow pixel shader needs no primitive ID, so its variant outputs no primitive attributes.
    , out primitives VisibilityPerPrimitive primitiveInfo[MS_MESHLET_SIZE]
#endif
    )
{
    if (laneIndex == 0u)
    {
        // Ahead of every frame-data read, to tell missing ExecuteIndirect work from invalid bindings.
        MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_GROUPS, 1u);
    }

    // From the command signature.
    const uint bucketBaseOffset = IndirectCommandSignatureRootConstant0;
    const uint dispatchX = IndirectCommandSignatureRootConstant1;
    const uint bucketIndex = IndirectCommandSignatureRootConstant2;
    const uint bucketMeshletIndex = groupID.x + groupID.y * dispatchX;

    StructuredBuffer<uint> histogram = ResourceDescriptorHeap[CLOD_RASTER_RASTER_BUCKETS_HISTOGRAM_DESCRIPTOR_INDEX];
    const uint bucketCount = histogram[bucketIndex];
    const bool inRange = bucketMeshletIndex < bucketCount;
    const uint sortedClusterIndex = bucketBaseOffset + bucketMeshletIndex;

    CLodRasterCluster cluster = (CLodRasterCluster)0;
    uint4 packedCluster = uint4(0, 0, 0, CLOD_PACKED_VISIBLE_CLUSTER_INVALID_SHADOW_CLIPMAP_INDEX);
    uint unsortedClusterIndex = 0u;
    uint loadResult = CLOD_RASTER_CLUSTER_ZERO_PAGE_SLAB;
    if (inRange)
    {
        ByteAddressBuffer compactedClusters = ResourceDescriptorHeap[CLOD_RASTER_COMPACTED_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX];
        StructuredBuffer<uint2> compactedClusterTransformIndices =
            ResourceDescriptorHeap[CLOD_RASTER_COMPACTED_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX];
        StructuredBuffer<uint> sortedToUnsortedMapping = ResourceDescriptorHeap[CLOD_RASTER_SORTED_TO_UNSORTED_MAPPING_DESCRIPTOR_INDEX];
        packedCluster = CLodLoadVisibleClusterPacked(compactedClusters, sortedClusterIndex);
        unsortedClusterIndex = sortedToUnsortedMapping[sortedClusterIndex];

        CLodRasterClusterSource source;
        source.packedCluster = packedCluster;
        source.assemblyTransformIndex = compactedClusterTransformIndices[sortedClusterIndex].x;
        source.paletteIndex = compactedClusterTransformIndices[sortedClusterIndex].y;
        source.hasResolvedSkinningSlot = false;
        source.resolvedSkinningSlot = 0xFFFFFFFFu;
        loadResult = CLodLoadRasterCluster(source, cluster);
    }
    const bool draw = inRange && loadResult == CLOD_RASTER_CLUSTER_OK;

    if (laneIndex == 0u && inRange)
    {
        MSRecordClusterTelemetry(loadResult);
#if CLOD_ENABLE_SOURCE_GROUP_VALIDATION
        if (draw && CLodValidateSourceGroup(packedCluster, sortedClusterIndex, unsortedClusterIndex, bucketMeshletIndex, bucketCount))
        {
            MSTelemetryAdd(WG_COUNTER_RASTER_MESH_SHADER_SOURCE_GROUP_MISMATCH, 1u);
        }
#endif
    }

    ClodViewRasterInfo viewRasterInfo = (ClodViewRasterInfo)0;
    MSVertexContext context = (MSVertexContext)0;
    if (draw)
    {
#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
        const bool usesViewRasterInfo = true;
#else
        const bool usesViewRasterInfo = CLOD_RASTER_SINGLE_VIEW_VISIBILITY_UAV_DESCRIPTOR_INDEX == 0xFFFFFFFFu;
#endif
        if (usesViewRasterInfo)
        {
            StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer =
                ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
            viewRasterInfo = viewRasterInfoBuffer[cluster.viewID];
        }
        else
        {
            viewRasterInfo.viewportScaleX = 1.0f;
            viewRasterInfo.viewportScaleY = 1.0f;
        }
#if defined(CLOD_AVBOIT_SURFACE_FETCH)
        // AVBOIT: its pixel shaders fetch the triangle from this pass's compacted list (clodRasterSurfaceFetch.hlsli), so they
        // get the sorted index.
        context = MSLoadVertexContext(cluster, packedCluster, sortedClusterIndex, viewRasterInfo);
#else
        context = MSLoadVertexContext(cluster, packedCluster, unsortedClusterIndex, viewRasterInfo);
#endif
    }

    ByteAddressBuffer slab = ResourceDescriptorHeap[cluster.slabDescriptorIndex];
    const uint triangleStreamAddress = CLodRasterTriangleStreamAddress(cluster);
    const bool reverseWinding = cluster.reverseWinding != 0u;

#if CLOD_RASTER_OUTPUT_VIRTUAL_SHADOW
    uint outputTriangleCount = 0u;
    if (draw)
    {
        outputTriangleCount = MSFilterVirtualShadowTriangles(cluster, context, viewRasterInfo, packedCluster, slab, laneIndex);
    }
    const uint outputVertexCount = outputTriangleCount > 0u ? cluster.vertexCount : 0u;

    SetMeshOutputCounts(outputVertexCount, outputTriangleCount);
    if (laneIndex == 0u && draw)
    {
        MSRecordOutputTelemetry(outputTriangleCount);
    }

    for (uint vertexIndex = laneIndex; vertexIndex < outputVertexCount; vertexIndex += CLOD_MESH_SHADER_GROUP_SIZE)
    {
        outputVertices[vertexIndex] = MSVirtualShadowOutputVertex(cluster, context, slab, vertexIndex);
    }
    if (draw)
    {
        for (uint triangleIndex = laneIndex; triangleIndex < cluster.triangleCount; triangleIndex += CLOD_MESH_SHADER_GROUP_SIZE)
        {
            const uint outputIndex = gs_triangleOutputIndex[triangleIndex];
            if (outputIndex != kMSInvalidTriangleOutputIndex)
            {
                const uint3 vertices = CLodDecodeTriangle(slab, triangleStreamAddress, triangleIndex);
                outputTriangles[outputIndex] = reverseWinding ? vertices.xzy : vertices;
            }
        }
    }
#else
    const uint outputVertexCount = draw ? cluster.vertexCount : 0u;
    const uint outputTriangleCount = draw ? cluster.triangleCount : 0u;

    SetMeshOutputCounts(outputVertexCount, outputTriangleCount);
    if (laneIndex == 0u && draw)
    {
        MSRecordOutputTelemetry(outputTriangleCount);
    }

    for (uint vertexIndex = laneIndex; vertexIndex < outputVertexCount; vertexIndex += CLOD_MESH_SHADER_GROUP_SIZE)
    {
        outputVertices[vertexIndex] = MSBuildVertex(cluster, context, slab, vertexIndex);
    }
    for (uint triangleIndex = laneIndex; triangleIndex < outputTriangleCount; triangleIndex += CLOD_MESH_SHADER_GROUP_SIZE)
    {
        const uint3 vertices = CLodDecodeTriangle(slab, triangleStreamAddress, triangleIndex);
        outputTriangles[triangleIndex] = reverseWinding ? vertices.xzy : vertices;
        primitiveInfo[triangleIndex].triangleIndex = triangleIndex;
    }
#endif
}
