#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "VsmShaders/vsmClipmap.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "VsmShaders/vsmDepth.hlsli"
#include "VsmShaders/vsmWriter.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "ORGModuleServices/Modules/orgWaveIntrinsics.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRasterizationRootConstants.h"

static const uint CLOD_TELEMETRY_DISABLED_DESCRIPTOR = 0xFFFFFFFFu;
static const uint WG_COUNTER_RASTER_PIXEL_SHADER_INVOCATIONS = 96u;
static const uint WG_COUNTER_RASTER_PIXEL_SCISSOR_REJECTED = 97u;
static const uint WG_COUNTER_RASTER_PIXEL_VSM_CLIPMAP_REJECTED = 100u;
static const uint WG_COUNTER_RASTER_PIXEL_VSM_PAGE_REJECTED = 101u;
static const uint WG_COUNTER_RASTER_PIXEL_VSM_WRITES = 102u;

void CLodRasterPixelTelemetryAdd(uint counterIndex, uint value)
{
    if (CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX == CLOD_TELEMETRY_DISABLED_DESCRIPTOR || value == 0u)
    {
        return;
    }

    // Pixel-frequency global atomics can dominate the very raster pass that
    // this instrumentation is intended to diagnose.  Aggregate each
    // divergent call over its active wave lanes and issue one atomic.
    const uint waveValue = WaveActiveSum(value);
    if (WaveIsFirstLane())
    {
        RWStructuredBuffer<uint> telemetryCounters = ResourceDescriptorHeap[CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX];
        InterlockedAdd(telemetryCounters[counterIndex], waveValue);
    }
}

ClodViewRasterInfo WaveLoadClodViewRasterInfo(StructuredBuffer<ClodViewRasterInfo> buffer, uint viewID)
{
    const uint4 matchMask = WaveMatch(viewID);
    const uint leaderLane = WaveFirstLaneFromMask(matchMask);

    ClodViewRasterInfo result = (ClodViewRasterInfo)0;
    if (WaveGetLaneIndex() == leaderLane)
    {
        result = buffer[viewID];
    }

    result.visibilityUAVDescriptorIndex = WaveReadLaneAt(result.visibilityUAVDescriptorIndex, leaderLane);
    result.opaqueVisibilitySRVDescriptorIndex = WaveReadLaneAt(result.opaqueVisibilitySRVDescriptorIndex, leaderLane);
    result.deepVisibilityHeadPointerUAVDescriptorIndex = WaveReadLaneAt(result.deepVisibilityHeadPointerUAVDescriptorIndex, leaderLane);
    result.scissorMinX = WaveReadLaneAt(result.scissorMinX, leaderLane);
    result.scissorMinY = WaveReadLaneAt(result.scissorMinY, leaderLane);
    result.scissorMaxX = WaveReadLaneAt(result.scissorMaxX, leaderLane);
    result.scissorMaxY = WaveReadLaneAt(result.scissorMaxY, leaderLane);
    result.viewportScaleX = WaveReadLaneAt(result.viewportScaleX, leaderLane);
    result.viewportScaleY = WaveReadLaneAt(result.viewportScaleY, leaderLane);
    result.pad0 = WaveReadLaneAt(result.pad0, leaderLane);
    result.pad1 = WaveReadLaneAt(result.pad1, leaderLane);
    result.pad2 = WaveReadLaneAt(result.pad2, leaderLane);
    return result;
}

VsmClipmapInfo WaveLoadVirtualShadowClipmapInfo(
    StructuredBuffer<VsmClipmapInfo> buffer,
    uint clipmapIndex)
{
    const uint4 matchMask = WaveMatch(clipmapIndex);
    const uint leaderLane = WaveFirstLaneFromMask(matchMask);

    VsmClipmapInfo result = (VsmClipmapInfo)0;
    if (WaveGetLaneIndex() == leaderLane)
    {
        result = buffer[clipmapIndex];
    }

    result.worldOriginX = WaveReadLaneAt(result.worldOriginX, leaderLane);
    result.worldOriginY = WaveReadLaneAt(result.worldOriginY, leaderLane);
    result.worldOriginZ = WaveReadLaneAt(result.worldOriginZ, leaderLane);
    result.texelWorldSize = WaveReadLaneAt(result.texelWorldSize, leaderLane);
    result.pageOffsetX = WaveReadLaneAt(result.pageOffsetX, leaderLane);
    result.pageOffsetY = WaveReadLaneAt(result.pageOffsetY, leaderLane);
    result.pageTableLayer = WaveReadLaneAt(result.pageTableLayer, leaderLane);
    result.clipLevel = WaveReadLaneAt(result.clipLevel, leaderLane);
    result.flags = WaveReadLaneAt(result.flags, leaderLane);
    result.clearOffsetX = WaveReadLaneAt(result.clearOffsetX, leaderLane);
    result.clearOffsetY = WaveReadLaneAt(result.clearOffsetY, leaderLane);
    result.directionalLodBias = WaveReadLaneAt(result.directionalLodBias, leaderLane);
    result.unwrappedPageOffsetX = WaveReadLaneAt(result.unwrappedPageOffsetX, leaderLane);
    result.unwrappedPageOffsetY = WaveReadLaneAt(result.unwrappedPageOffsetY, leaderLane);
    result.depthNear = WaveReadLaneAt(result.depthNear, leaderLane);
    result.depthRange = WaveReadLaneAt(result.depthRange, leaderLane);
    return result;
}

[shader("pixel")]
void VirtualShadowBufferPSMain(VisBufferPSInput input, bool isFrontFace : SV_IsFrontFace)
{
    (void)isFrontFace;
    CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_SHADER_INVOCATIONS, 1u);

    StructuredBuffer<ClodViewRasterInfo> viewRasterInfoBuffer = ResourceDescriptorHeap[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX];
    const ClodViewRasterInfo viewRasterInfo = WaveLoadClodViewRasterInfo(viewRasterInfoBuffer, input.viewID);

    uint2 pixel = uint2(input.position.xy);
    if (pixel.x < viewRasterInfo.scissorMinX ||
        pixel.y < viewRasterInfo.scissorMinY ||
        pixel.x >= viewRasterInfo.scissorMaxX ||
        pixel.y >= viewRasterInfo.scissorMaxY)
    {
        CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_SCISSOR_REJECTED, 1u);
        return;
    }

#if defined(PSO_ALPHA_TEST)
    ClodHostRasterCoverage(CLodRasterSampleFromInput(input, isFrontFace));
#endif

    const uint shadowVsmPayload = input.shadowClipmapIndex;
    StructuredBuffer<VsmClipmapInfo> clipmapInfos = VsmSlicesBuffer();
    StructuredBuffer<uint> viewSlices = VsmViewSlicesBuffer();
    const uint clipmapIndex = CLodVisibleClusterVsmSliceFromPayload(shadowVsmPayload, input.viewID, viewSlices);
    if (clipmapIndex >= kVsmMaxSliceCount)
    {
        CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_VSM_CLIPMAP_REJECTED, 1u);
        return;
    }

    const VsmClipmapInfo clipmapInfo = WaveLoadVirtualShadowClipmapInfo(clipmapInfos, clipmapIndex);
    if (!VsmClipmapIsValid(clipmapInfo) || !VsmViewRendersSlice(input.viewID, clipmapIndex, clipmapInfo, viewSlices))
    {
        CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_VSM_CLIPMAP_REJECTED, 1u);
        return;
    }

    const float virtualResolution = max((float)CLOD_RASTER_VIRTUAL_SHADOW_VIRTUAL_RESOLUTION, 1.0f);
    const float2 shadowUv = saturate((float2(pixel) + 0.5f) / virtualResolution);
    const uint2 virtualPageCoords = VsmVirtualPageCoordsFromUv(shadowUv, clipmapInfo);

    if (CLodVisibleClusterHasVsmBlockDataFromPayload(shadowVsmPayload))
    {
        const uint2 blockCoord = CLodVisibleClusterVsmBlockCoordFromPayload(shadowVsmPayload);
        if (any(VsmBlockCoordFromPageCoord(virtualPageCoords) != blockCoord))
        {
            CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_VSM_PAGE_REJECTED, 1u);
            return;
        }

        const uint packedActiveRect = CLodVisibleClusterVsmActiveRectFromPayload(shadowVsmPayload);
        const uint2 localPageCoord = virtualPageCoords - CLodVisibleClusterVsmBlockOriginPageCoordFromPayload(shadowVsmPayload);
        if (!VsmBlockActiveRectContainsPage(packedActiveRect, localPageCoord))
        {
            CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_VSM_PAGE_REJECTED, 1u);
            return;
        }
    }

    const bool dynamicLayer =
        CLodVisibleClusterUsesDynamicShadowLayerFromPayload(shadowVsmPayload);
    if (!VsmWriterWriteDepth(
            shadowUv,
            input.linearDepth,
            clipmapInfo,
            dynamicLayer,
            CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX,
            CLOD_RASTER_VIRTUAL_SHADOW_PHYSICAL_PAGES_DESCRIPTOR_INDEX,
            CLOD_RASTER_VIRTUAL_SHADOW_DYNAMIC_PAGES_DESCRIPTOR_INDEX))
    {
        CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_VSM_PAGE_REJECTED, 1u);
        return;
    }
    CLodRasterPixelTelemetryAdd(WG_COUNTER_RASTER_PIXEL_VSM_WRITES, 1u);
}
