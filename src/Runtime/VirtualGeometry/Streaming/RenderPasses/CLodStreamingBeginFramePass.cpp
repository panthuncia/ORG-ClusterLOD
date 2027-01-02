#include "VirtualGeometry/Streaming/RenderPasses/CLodStreamingBeginFramePass.h"

#include <algorithm>
#include <cmath>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodListDemand.h>
#include <ORGClusterLOD/Runtime/CLodVoxelRasterMetrics.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodSceneInput.h>
#include <ORGClusterLOD/Runtime/CLodSceneLayouts.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include "Render/PassBuilders.h"
#include "Render/Runtime/UploadTypes.h"
#include <ORGClusterLOD/RootConstants/clodClearUintBufferRootConstants.h>

namespace org::clod {

namespace {
    // CLod::Frame's contents: the frame's scalars, the primary view's camera row and CLod's frame-wide LOD settings.
    org::clod::CLodFrameConstants BuildFrameConstants(const org::clod::CLodFrame& frame, uint32_t pagePoolDescriptorBase) {
        org::clod::CLodFrameConstants constants{};
        const org::clod::CLodViewInput* mainView = frame.views.size() ? frame.views.begin() : nullptr;
        if (frame.scalars.hasPrimaryView) {
            for (const org::clod::CLodViewInput& view : frame.views) {
                if (view.id == frame.scalars.primaryViewId) {
                    mainView = &view;
                    break;
                }
            }
        }
        constants.pagePoolDescriptorBase = pagePoolDescriptorBase;
        constants.mainCameraIndex = mainView ? mainView->cameraBufferIndex : 0u;
        constants.frameIndex = static_cast<uint32_t>(frame.scalars.frameNumber);
        constants.screenResX = frame.scalars.renderSize.width;
        constants.screenResY = frame.scalars.renderSize.height;
        constants.debugMode = frame.debugMode;
        constants.lodErrorPixels = static_cast<float>(org::clod::CLodFloatSetting(CLodLodErrorPixelsSettingName));
        constants.lodAppearanceWeight =
            (std::max)(0.0f, static_cast<float>(org::clod::CLodFloatSetting(CLodLodAppearanceWeightSettingName)));
        constants.lodGeometricChannel = static_cast<uint32_t>((std::min<int64_t>)(
            (std::max<int64_t>)(org::clod::CLodIntSetting(CLodLodGeometricChannelSettingName), 0), CLodLodGeometricChannelMax));
        constants.reyesDiceRatePixels = CLodReyesDiceRatePixels();
        const double depthOffset = org::clod::CLodFloatSetting(CLodRasterDepthOffsetSettingName);
        const double depthOffsetNear = org::clod::CLodFloatSetting(CLodRasterDepthOffsetNearSettingName);
        constants.depthOffset = std::isfinite(depthOffset) && depthOffset > 0.0 ? static_cast<float>(depthOffset) : 0.0f;
        constants.depthOffsetNear = std::isfinite(depthOffsetNear) && depthOffsetNear > 0.0 ? static_cast<float>(depthOffsetNear) : 0.0f;
        // Receivers read a clip from half its reach up to all of it; this is the middle of that octave.
        constants.sunClipViewDistance = org::vsm::VsmClipReadReach(
            CLodVirtualShadowBuildRuntimeResolutionConfig().directionalLodBias) * std::exp2(-0.5f);
        return constants;
    }
}

CLodStreamingBeginFramePass::CLodStreamingBeginFramePass(
    std::shared_ptr<org::Buffer> loadCounter,
    std::shared_ptr<org::Buffer> loadRequestKeys,
    std::shared_ptr<org::Buffer> usedPageBits,
    std::shared_ptr<org::Buffer> runtimeState,
    std::shared_ptr<org::Buffer> frameConstants,
    uint32_t pagePoolDescriptorBase,
    std::function<void()> scheduleStreamingReadbacks,
    std::function<void()> processStreamingRequests,
    std::function<uint32_t()> getUseRestart)
    : m_loadCounter(std::move(loadCounter))
    , m_loadRequestKeys(std::move(loadRequestKeys))
    , m_usedPageBits(std::move(usedPageBits))
    , m_runtimeState(std::move(runtimeState))
    , m_frameConstants(std::move(frameConstants))
    , m_pagePoolDescriptorBase(pagePoolDescriptorBase)
    , m_scheduleStreamingReadbacks(std::move(scheduleStreamingReadbacks))
    , m_processStreamingRequests(std::move(processStreamingRequests))
    , m_getUseRestart(std::move(getUseRestart))
{
}

CLodStreamingBeginFrameBindings CLodStreamingBeginFramePass::Declare(org::PassBuilder& builder) {
    builder.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    CLodStreamingBeginFrameBindings bindings{
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodUtil.hlsl",
            L"ClearUintStructuredBufferCSMain", "CLodStreamingBeginFrameClearUint")),
        builder.UnorderedAccess(m_loadCounter),
        builder.UnorderedAccess(m_loadRequestKeys),
        builder.UnorderedAccess(m_usedPageBits)};
    builder.UnorderedAccess(m_runtimeState);
    builder.ConstantBuffer(m_frameConstants);
    m_clearUint = bindings.clearUint;
    return bindings;
}

void CLodStreamingBeginFramePass::Update(const org::UpdateExecutionContext& executionContext) {
    ZoneScopedN("CLodStreamingBeginFramePass::Update");

    const auto frame = org::clod::ReadCLodFrame(executionContext.hostData);
    if (!frame) {
        return;
    }

    if (m_scheduleStreamingReadbacks) {
        ZoneScopedN("CLodStreamingBeginFramePass::PollReadbacks");
        m_scheduleStreamingReadbacks();
    }
    if (m_processStreamingRequests) {
        ZoneScopedN("CLodStreamingBeginFramePass::ProcessStreamingRequests");
        m_processStreamingRequests();
    }

    {
        ZoneScopedN("CLodStreamingBeginFramePass::UploadRuntimeState");
        CLodStreamingRuntimeState state{};
        state.useRestart = m_getUseRestart ? m_getUseRestart() : 0u;
        UploadBufferData(
            &state,
            sizeof(CLodStreamingRuntimeState),
            org::runtime::UploadTarget::FromShared(m_runtimeState),
            0);
    }

    {
        ZoneScopedN("CLodStreamingBeginFramePass::UploadFrameConstants");
        const org::clod::CLodFrameConstants constants = BuildFrameConstants(*frame, m_pagePoolDescriptorBase);
        UploadBufferData(&constants, sizeof(org::clod::CLodFrameConstants),
            org::runtime::UploadTarget::FromShared(m_frameConstants), 0);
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
    clear(bindings.loadCounter, 0u, org::clod::CLodStreamingCounterWords());
    clear(bindings.usedPageBits, 0u, CLodUsedPageBitsWordCount);
    clear(bindings.loadRequestKeys, 0xffffffffu, CLodStreamingRequestCapacity);
}

} // namespace org::clod
