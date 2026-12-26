// CLod's shadow writer kernels: the pages under moved instances invalidated, and its completion reported to the virtual
// shadow map (VirtualShadows/CLodWriter).
#include "CLodShaders/CLod/RootConstants/clodVirtualShadowReportCompletionRootConstants.h"
#include "VsmShaders/VSM/RootConstants/vsmInvalidateRootConstants.h"
#include "CLodShaders/include/clodScene.hlsli"
#include "VsmShaders/vsmPageManagement.hlsli"

// One moved instance whose shadow pages are invalidated (CLodVirtualShadowInvalidateMovedInstancesPass.h).
struct CLodMovedInstanceInvalidationInput
{
    uint perMeshInstanceBufferIndex;
    uint flags;
    uint clipmapMask;
    float boundsPadding; // object units: how far displacement can take the surface out of the mesh's bounds
};

// The CLod writer's part of the above: no culling queue or buffer dropped a record and no Reyes queue or raster work
// buffer overflowed. Runs once, after CLod's last shadow raster pass; sets the VSM's writers-incomplete flag when CLod's
// shadow work did not all run.
[shader("compute")]
[numthreads(1, 1, 1)]
void CLodVirtualShadowReportWriterCompletionCSMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    StructuredBuffer<CLodReplayBufferState> replayState =
        ResourceDescriptorHeap[CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REPLAY_STATE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> writersIncomplete =
        ResourceDescriptorHeap[CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_WRITERS_INCOMPLETE_DESCRIPTOR_INDEX];
    const CLodReplayBufferState replay = replayState[0];
    const bool complete = replay.nodeDropped == 0u &&
        replay.meshletDropped == 0u &&
        replay.reyesSplitDropped == 0u &&
        replay.reyesDiceDropped == 0u &&
        replay.shadowWorkDropped == 0u &&
        VsmLoadOptionalCounter(CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_SPLIT_OVERFLOW_A_DESCRIPTOR_INDEX) == 0u &&
        VsmLoadOptionalCounter(CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_SPLIT_OVERFLOW_B_DESCRIPTOR_INDEX) == 0u &&
        VsmLoadOptionalCounter(CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_DICE_OVERFLOW_DESCRIPTOR_INDEX) == 0u &&
        VsmLoadOptionalCounter(CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_RASTER_WORK_COUNTER_DESCRIPTOR_INDEX) <=
            CLOD_VIRTUAL_SHADOW_REPORT_COMPLETION_REYES_RASTER_WORK_CAPACITY;
    if (!complete) {
        writersIncomplete[0] = 1u;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void CLodVirtualShadowInvalidatePagesCSMain(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    ConstantBuffer<ClodFrameConstants> perFrameBuffer = ClodFrame();
    StructuredBuffer<VsmSliceCamera>
        sliceCameraBuffer =
            ResourceDescriptorHeap[ResourceDescriptorIndex(
                Vsm::SliceCameras)];
    StructuredBuffer<CLodMovedInstanceInvalidationInput> invalidationInputs = ResourceDescriptorHeap[VSM_INVALIDATE_INPUTS_DESCRIPTOR_INDEX];
    StructuredBuffer<uint> invalidationCountBuffer = ResourceDescriptorHeap[VSM_INVALIDATE_INPUT_COUNT_DESCRIPTOR_INDEX];
    StructuredBuffer<VsmClipmapInfo> clipmapInfos = ResourceDescriptorHeap[VSM_INVALIDATE_CLIPMAP_INFO_DESCRIPTOR_INDEX];
    RWTexture2DArray<uint> pageTable = ResourceDescriptorHeap[VSM_INVALIDATE_PAGE_TABLE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> dirtyFlags = ResourceDescriptorHeap[VSM_INVALIDATE_DIRTY_FLAGS_DESCRIPTOR_INDEX];
    RWStructuredBuffer<VsmPhysicalPageInfo> pageMetadata = ResourceDescriptorHeap[VSM_INVALIDATE_PAGE_METADATA_DESCRIPTOR_INDEX];
    RWStructuredBuffer<VsmStats> statsBuffer = ResourceDescriptorHeap[VSM_INVALIDATE_STATS_DESCRIPTOR_INDEX];

    const uint inputIndex = dispatchThreadId.x;
    const uint inputCount = invalidationCountBuffer.Load(0);
    if (inputIndex >= inputCount)
    {
        return;
    }

    const CLodMovedInstanceInvalidationInput input = invalidationInputs[inputIndex];
    const ClodMeshTemplate instanceData = ClodLoadMeshTemplateForDraw(input.perMeshInstanceBufferIndex);
    const ClodInstanceTransform objectData = ClodLoadInstanceTransformForDraw(input.perMeshInstanceBufferIndex);
    const float baseRadius = instanceData.boundingSphere.sphere.w + input.boundsPadding;
    const uint clipmapCount = min(VSM_INVALIDATE_CLIPMAP_COUNT, kVsmClipmapCount);
    // CasterMobility::Rigid (VsmTypes.h) for every caster: the input does not say which are skinned, and rigid always invalidates.
    const uint kCLodInvalidationMobility = 0u;

    if ((input.flags & kVsmInvalidationFlagUseCurrentBounds) != 0u)
    {
        const float currentScale = VsmMaxAxisScale_RowVector(objectData.model);
        const float3 currentCenter = mul(float4(instanceData.boundingSphere.sphere.xyz, 1.0f), objectData.model).xyz;
        VsmInvalidateVirtualShadowSphere(
            currentCenter,
            baseRadius * currentScale,
            kCLodInvalidationMobility,
            clipmapCount,
            input.clipmapMask,
            perFrameBuffer.frameIndex,
            kVsmInvalidationStatsReasonCurrentBounds,
            sliceCameraBuffer,
            clipmapInfos,
            pageTable,
            dirtyFlags,
            pageMetadata,
            statsBuffer);
    }

    if ((input.flags & kVsmInvalidationFlagUsePreviousBounds) != 0u)
    {
        const float previousScale = VsmMaxAxisScale_RowVector(objectData.prevModel);
        const float3 previousCenter = mul(float4(instanceData.boundingSphere.sphere.xyz, 1.0f), objectData.prevModel).xyz;
        VsmInvalidateVirtualShadowSphere(
            previousCenter,
            baseRadius * previousScale,
            kCLodInvalidationMobility,
            clipmapCount,
            input.clipmapMask,
            perFrameBuffer.frameIndex,
            kVsmInvalidationStatsReasonPreviousBounds,
            sliceCameraBuffer,
            clipmapInfos,
            pageTable,
            dirtyFlags,
            pageMetadata,
            statsBuffer);
    }
}
