#include "VirtualGeometry/Streaming/RenderPasses/CLodStreamingBeginFramePass.h"

#include <algorithm>
#include <cmath>
#include <tracy/Tracy.hpp>

#include <CLod/Runtime/CLodCommon.h>
#include <CLod/Runtime/CLodHost.h>
#include <CLod/Runtime/CLodFrame.h>
#include <CLod/Runtime/CLodSceneInput.h>
#include <CLod/Runtime/CLodSceneLayouts.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include "Render/PassBuilders.h"
#include "Render/Runtime/UploadTypes.h"
#include "Managers/UploadInstance.h"
#include <CLod/RootConstants/clodClearUintBufferRootConstants.h>

namespace {
    // CLod::Frame's contents: the frame's scalars, the primary view's camera row and CLod's frame-wide LOD settings.
    clod::CLodFrameConstants BuildFrameConstants(const clod::CLodFrame& frame) {
        clod::CLodFrameConstants constants{};
        const clod::CLodViewInput* mainView = frame.views.size() ? frame.views.begin() : nullptr;
        if (frame.scalars.hasPrimaryView) {
            for (const clod::CLodViewInput& view : frame.views) {
                if (view.id == frame.scalars.primaryViewId) {
                    mainView = &view;
                    break;
                }
            }
        }
        constants.mainCameraIndex = mainView ? mainView->cameraBufferIndex : 0u;
        constants.frameIndex = static_cast<uint32_t>(frame.scalars.frameNumber);
        constants.screenResX = frame.scalars.renderSize.width;
        constants.screenResY = frame.scalars.renderSize.height;
        constants.debugMode = frame.debugMode;
        constants.lodErrorPixels = static_cast<float>(clod::CLodTryGetFloatSetting(CLodLodErrorPixelsSettingName).value_or(1.0));
        constants.lodAppearanceWeight =
            (std::max)(0.0f, static_cast<float>(clod::CLodTryGetFloatSetting(CLodLodAppearanceWeightSettingName).value_or(0.0)));
        constants.lodGeometricChannel = static_cast<uint32_t>((std::min<int64_t>)(
            (std::max<int64_t>)(clod::CLodTryGetIntSetting(CLodLodGeometricChannelSettingName).value_or(0), 0), CLodLodGeometricChannelMax));
        constants.reyesDiceRatePixels = CLodReyesDiceRatePixels();
        const double depthOffset = clod::CLodTryGetFloatSetting(CLodRasterDepthOffsetSettingName).value_or(0.0);
        const double depthOffsetNear = clod::CLodTryGetFloatSetting(CLodRasterDepthOffsetNearSettingName).value_or(1024.0);
        constants.depthOffset = std::isfinite(depthOffset) && depthOffset > 0.0 ? static_cast<float>(depthOffset) : 0.0f;
        constants.depthOffsetNear = std::isfinite(depthOffsetNear) && depthOffsetNear > 0.0 ? static_cast<float>(depthOffsetNear) : 0.0f;
        return constants;
    }
}

CLodStreamingBeginFramePass::CLodStreamingBeginFramePass(
    std::function<org::UploadInstance*()> getUploadInstance,
    std::shared_ptr<org::Buffer> loadCounter,
    std::shared_ptr<org::Buffer> loadRequestKeys,
    std::shared_ptr<org::Buffer> usedGroupsCounter,
    std::shared_ptr<org::Buffer> usedGroupsBits,
    std::shared_ptr<org::Buffer> sourceGroupMismatchCounter,
    std::shared_ptr<org::Buffer> runtimeState,
    std::shared_ptr<org::Buffer> frameConstants,
    std::function<bool(std::vector<uint32_t>&, uint32_t&, org::UploadInstance*)> queueNonResidentBitsUpload,
    std::function<uint32_t(const clod::CLodFrame&)> getActiveGroupScanCount,
    std::function<void()> scheduleStreamingReadbacks,
    std::function<void()> processStreamingRequests)
    : m_loadCounter(std::move(loadCounter))
    , m_loadRequestKeys(std::move(loadRequestKeys))
    , m_usedGroupsCounter(std::move(usedGroupsCounter))
    , m_usedGroupsBits(std::move(usedGroupsBits))
    , m_sourceGroupMismatchCounter(std::move(sourceGroupMismatchCounter))
    , m_runtimeState(std::move(runtimeState))
    , m_frameConstants(std::move(frameConstants))
    , m_queueNonResidentBitsUpload(std::move(queueNonResidentBitsUpload))
    , m_getActiveGroupScanCount(std::move(getActiveGroupScanCount))
    , m_scheduleStreamingReadbacks(std::move(scheduleStreamingReadbacks))
    , m_processStreamingRequests(std::move(processStreamingRequests))
    , m_getUploadInstance(std::move(getUploadInstance))
{
}

CLodStreamingBeginFrameBindings CLodStreamingBeginFramePass::Declare(org::PassBuilder& builder) {
    builder.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    CLodStreamingBeginFrameBindings bindings{
        clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
            L"ClearUintStructuredBufferCSMain", "CLodStreamingBeginFrameClearUint")),
        builder.UnorderedAccess(m_loadCounter),
        builder.UnorderedAccess(m_loadRequestKeys), builder.UnorderedAccess(m_usedGroupsCounter),
        builder.UnorderedAccess(m_usedGroupsBits)};
    builder.UnorderedAccess(m_runtimeState);
    builder.ConstantBuffer(m_frameConstants);
    if (m_sourceGroupMismatchCounter) {
        bindings.sourceMismatchCounter = builder.UnorderedAccess(m_sourceGroupMismatchCounter);
        bindings.hasSourceMismatchCounter = true;
    }
    m_clearUint = bindings.clearUint;
    return bindings;
}

void CLodStreamingBeginFramePass::Update(const org::UpdateExecutionContext& executionContext) {
    ZoneScopedN("CLodStreamingBeginFramePass::Update");

    const auto frame = clod::ReadCLodFrame(executionContext.hostData);
    if (!frame) {
        return;
    }

    // Retire upload-heap pages from completed frames.
    org::UploadInstance* uploadInstance = m_getUploadInstance ? m_getUploadInstance() : nullptr;
    if (uploadInstance) {
        ZoneScopedN("CLodStreamingBeginFramePass::ProcessDeferredReleases");
        uploadInstance->ProcessDeferredReleases(static_cast<uint8_t>(executionContext.frameIndex));
    }

    if (m_scheduleStreamingReadbacks) {
        ZoneScopedN("CLodStreamingBeginFramePass::PollReadbacks");
        m_scheduleStreamingReadbacks();
    }
    if (m_processStreamingRequests) {
        ZoneScopedN("CLodStreamingBeginFramePass::ProcessStreamingRequests");
        m_processStreamingRequests();
    }

    // Bounded by the capacity of the residency bitset this frame's published
    // state binds, so the scan never reaches past it.
    const uint32_t activeGroupScanCount = m_getActiveGroupScanCount ? m_getActiveGroupScanCount(*frame) : 0u;

    {
        ZoneScopedN("CLodStreamingBeginFramePass::UploadRuntimeState");
        CLodStreamingRuntimeState state{};
        state.activeGroupScanCount = activeGroupScanCount;
        state.unloadAfterFrames = 0u;
        state.activeGroupsBitsetWordCount = CLodBitsetWordCount(activeGroupScanCount);
        UploadBufferData(
            &state,
            sizeof(CLodStreamingRuntimeState),
            org::runtime::UploadTarget::FromShared(m_runtimeState),
            0);
    }

    {
        ZoneScopedN("CLodStreamingBeginFramePass::UploadFrameConstants");
        const clod::CLodFrameConstants constants = BuildFrameConstants(*frame);
        UploadBufferData(&constants, sizeof(clod::CLodFrameConstants),
            org::runtime::UploadTarget::FromShared(m_frameConstants), 0);
    }

    // nonResidentBits stays on UploadInstance so it arrives in the same copy
    // batch as slab page data — residency is never advertised before data lands.
    if (!uploadInstance) return;

    uint32_t nonResidentFirstWord = 0u;
    {
        ZoneScopedN("CLodStreamingBeginFramePass::UploadNonResidentBits");
        bool hasNonResidentBitsUpload = false;
        {
            ZoneScopedN("CLodStreamingBeginFramePass::UploadNonResidentBits::Consume");
            hasNonResidentBitsUpload = m_queueNonResidentBitsUpload
                && m_queueNonResidentBitsUpload(
                    m_nonResidentBitsUploadScratch,
                    nonResidentFirstWord,
                    uploadInstance);
        }
        TracyPlot(
            "CLodBeginFrame.NonResidentBits.UploadWords",
            static_cast<int64_t>(hasNonResidentBitsUpload ? m_nonResidentBitsUploadScratch.size() : 0u));
    }
}

void CLodStreamingBeginFramePass::Record(const CLodStreamingBeginFrameBindings& bindings,
    org::PassRecordContext& context) {
    context.BindComputePipeline(bindings.clearUint);
    const auto clear = [&](const org::DeclaredViewToken& token, uint32_t value, uint32_t count) {
        org::modules::record::MiscConstants constants{};
        constants[CLOD_CLEAR_UINT_BUFFER_DESCRIPTOR_INDEX] = context.Index(token);
        constants[CLOD_CLEAR_UINT_BUFFER_VALUE] = value;
        constants[CLOD_CLEAR_UINT_BUFFER_COUNT] = count;
        org::modules::record::PushMiscConstants(context, constants);
        context.Commands().Dispatch((count + 63u) / 64u, 1, 1);
    };
    clear(bindings.loadCounter, 0u, 1u);
    clear(bindings.usedGroupsCounter, 0u, 1u);
    clear(bindings.usedGroupsBits, 0u, CLodTouchedGroupBitsWordCount);
    if (bindings.hasSourceMismatchCounter) clear(bindings.sourceMismatchCounter, 0u, 1u);
    clear(bindings.loadRequestKeys, 0xffffffffu, CLodStreamingRequestCapacity);
}
