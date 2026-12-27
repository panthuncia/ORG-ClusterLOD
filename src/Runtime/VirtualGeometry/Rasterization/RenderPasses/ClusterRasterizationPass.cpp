#include "VirtualGeometry/Rasterization/RenderPasses/ClusterRasterizationPass.h"
#include "Render/PassBuilders.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

#include <BasicTelemetry/Telemetry.h>
#include <BasicTelemetry/Tracy.h>
#include <ORGModuleServices/Modules/PassRevision.h>

#include <ORGClusterLOD/Runtime/CLodRasterBucketTraits.h>
#include <ORGClusterLOD/Runtime/CLodRasterPipelines.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/Runtime/UploadTypes.h"
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#if CLOD_WITH_TRANSPARENCY
#include <ORGTransparency/OitAvboitTypes.h>
#include <ORGTransparency/OitPhase.h>
#include <ORGTransparency/OitResourceNames.h>
#endif
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include "VirtualGeometry/GraphIntegration/CLodViewTables.h"
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/RootConstants/clodRasterizationRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodFetchRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodMaterialResolveRootConstants.h>

namespace org::clod {

namespace {
constexpr uint32_t kDeepVisibilityAverageFragmentsPerPixel = 5u;
}

ClusterRasterizationPass::ClusterRasterizationPass(
    ClusterRasterizationPassInputs inputs,
    std::shared_ptr<org::Buffer> compactedVisibleClustersBuffer,
    std::shared_ptr<org::Buffer> compactedVisibleClusterTransformIndicesBuffer,
    std::shared_ptr<org::Buffer> rasterBucketsHistogramBuffer,
    std::shared_ptr<org::Buffer> rasterBucketsIndirectArgsBuffer,
    std::shared_ptr<org::Buffer> sortedToUnsortedMappingBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityNodesBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityCounterBuffer,
    std::shared_ptr<org::Buffer> deepVisibilityOverflowCounterBuffer,
    std::shared_ptr<org::Buffer> visibleClustersResolveBuffer,
    std::shared_ptr<org::ResourceGroup> slabResourceGroup,
    std::shared_ptr<org::PixelBuffer> virtualShadowPageTableTexture,
    std::shared_ptr<org::PixelBuffer> virtualShadowPhysicalPagesTexture,
    std::shared_ptr<org::Buffer> telemetryBuffer,
    std::shared_ptr<org::Buffer> sourceGroupMismatchCounterBuffer,
    std::shared_ptr<org::Buffer> sourceGroupMismatchDetailsBuffer,
    std::shared_ptr<org::PixelBuffer> virtualShadowDynamicPagesTexture)
    : m_compactedVisibleClustersBuffer(std::move(compactedVisibleClustersBuffer))
    , m_compactedVisibleClusterTransformIndicesBuffer(std::move(compactedVisibleClusterTransformIndicesBuffer))
    , m_rasterBucketsHistogramBuffer(std::move(rasterBucketsHistogramBuffer))
    , m_rasterBucketsIndirectArgsBuffer(std::move(rasterBucketsIndirectArgsBuffer))
    , m_sortedToUnsortedMappingBuffer(std::move(sortedToUnsortedMappingBuffer))
    , m_deepVisibilityNodesBuffer(std::move(deepVisibilityNodesBuffer))
    , m_deepVisibilityCounterBuffer(std::move(deepVisibilityCounterBuffer))
    , m_deepVisibilityOverflowCounterBuffer(std::move(deepVisibilityOverflowCounterBuffer))
    , m_visibleClustersResolveBuffer(std::move(visibleClustersResolveBuffer))
    , m_virtualShadowPageTableTexture(std::move(virtualShadowPageTableTexture))
    , m_virtualShadowPhysicalPagesTexture(std::move(virtualShadowPhysicalPagesTexture))
    , m_virtualShadowDynamicPagesTexture(std::move(virtualShadowDynamicPagesTexture))
    , m_telemetryBuffer(std::move(telemetryBuffer))
    , m_sourceGroupMismatchCounterBuffer(std::move(sourceGroupMismatchCounterBuffer))
    , m_sourceGroupMismatchDetailsBuffer(std::move(sourceGroupMismatchDetailsBuffer))
    , m_slabResourceGroup(std::move(slabResourceGroup)) {
    m_wireframe = inputs.wireframe;
    m_clearGbuffer = inputs.clearGbuffer;
    m_renderPhase = std::move(inputs.renderPhase);
    m_outputKind = inputs.outputKind;
    m_readsVirtualShadowMap = inputs.readsVirtualShadowMap;
}

ClusterRasterizationPass::~ClusterRasterizationPass() = default;

ClusterRasterBindings ClusterRasterizationPass::Declare(org::PassBuilder& builder) {
    // A new graph's first declaration: from the views its build started with, as the first Update will see them.
    if (const auto seed = org::clod::ReadCLodBuildSeed()) (void)UpdateViews(*seed);
    builder.ShaderResource(
        org::clod::res::AssemblyMaterialBases,
        org::clod::res::MeshTemplates,
        org::clod::in::view::Cameras,
        org::clod::res::Groups,
        org::clod::res::GroupPageMap,
        org::clod::res::Segments,
        org::clod::res::MeshMetadata,
        org::clod::res::AssemblyTransforms,
        org::clod::res::AssemblyBoneRemaps,
        org::clod::res::AssemblyBoneRemapIndices);
    org::clod::DeclareCLodSceneImports(builder);
    org::clod::DeclareCLodDeformationImports(builder);
    // The alpha tests', and the visibility output's material reads (utilities.hlsli).
    org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialRaster, org::clod::kShaderInterfaceMaterialResolve });
    builder.IsGeometryPass();
    ClusterRasterBindings bindings;
    {
        org::modules::CommandSignatureDesc signature;
        signature.args = {
            {.kind = rhi::IndirectArgKind::Constant, .u = {.rootConstants = { org::modules::abi::IndirectCommandSignatureRootSignatureIndex, 0, 3 } } },
            {.kind = rhi::IndirectArgKind::DispatchMesh }
        };
        signature.byteStride = sizeof(RasterizeClustersCommand);
        signature.layout = org::modules::abi::ModuleLayoutKind::Graphics;
        signature.name = "CLod.ClusterRasterization.Signature";
        bindings.commandSignature = org::clod::CLodPipelineService().DeclareCommandSignature(signature);
    }
    bindings.histogram = builder.ShaderResource(m_rasterBucketsHistogramBuffer);
    bindings.visible = builder.ShaderResource(m_compactedVisibleClustersBuffer);
    bindings.transforms = builder.ShaderResource(m_compactedVisibleClusterTransformIndicesBuffer);
    bindings.mapping = builder.ShaderResource(m_sortedToUnsortedMappingBuffer);
    bindings.indirectArgs = builder.IndirectArguments(m_rasterBucketsIndirectArgsBuffer);
    bindings.viewTable.layout = org::DeclaredTableLayout<CLodViewRasterInfo>(m_viewRasterInfos.size());
    bindings.viewTable.rows = m_viewRasterInfos.size();
    bindings.viewTable.routesVisibility = m_outputKind != CLodRasterOutputKind::VirtualShadow;
    bindings.viewTable.visibilityCameras = ViewInputCameras();
    for (const auto& view : m_viewInputs) {
        if (m_outputKind == CLodRasterOutputKind::VisibilityBuffer) {
            bindings.visibilityBuffers.push_back(builder.UnorderedAccess(view.visibility, {},
                bindings.viewTable.layout.Field(view.camera, &CLodViewRasterInfo::visibilityUAVDescriptorIndex)));
        } else {
            bindings.visibilityBuffers.push_back(builder.ShaderResource(view.visibility, {},
                bindings.viewTable.layout.Field(view.camera, &CLodViewRasterInfo::opaqueVisibilitySRVDescriptorIndex)));
            if (m_outputKind == CLodRasterOutputKind::DeepVisibility)
                builder.UnorderedAccess(view.headPointers, {},
                    bindings.viewTable.layout.Field(view.camera, &CLodViewRasterInfo::deepVisibilityHeadPointerUAVDescriptorIndex));
        }
    }
    if (m_telemetryBuffer) {
        bindings.telemetry = builder.UnorderedAccess(m_telemetryBuffer);
        bindings.hasTelemetry = true;
    }
    if (m_sourceGroupMismatchCounterBuffer) bindings.mismatchCounter = builder.UnorderedAccess(m_sourceGroupMismatchCounterBuffer);
    if (m_sourceGroupMismatchDetailsBuffer) bindings.mismatchDetails = builder.UnorderedAccess(m_sourceGroupMismatchDetailsBuffer);
    bindings.hasMismatch = m_sourceGroupMismatchCounterBuffer && m_sourceGroupMismatchDetailsBuffer;
    if (m_outputKind == CLodRasterOutputKind::DeepVisibility) {
        bindings.deepVisibility = true;
        bindings.deepNodes = builder.UnorderedAccess(m_deepVisibilityNodesBuffer);
        bindings.deepCounter = builder.UnorderedAccess(m_deepVisibilityCounterBuffer);
        bindings.deepOverflow = builder.UnorderedAccess(m_deepVisibilityOverflowCounterBuffer);
    }
    // Deep visibility's capture fetches its fragments' surfaces as AVBOIT's passes do (DeepVisibilityOutput.hlsl).
    if (m_outputKind == CLodRasterOutputKind::AVBOITOccupancy || m_outputKind == CLodRasterOutputKind::AVBOIT
        || m_outputKind == CLodRasterOutputKind::AVBOITShading || m_outputKind == CLodRasterOutputKind::DeepVisibility) {
        bindings.avboit = true;
        if (m_visibleClustersResolveBuffer) {
            bindings.visibleResolve = builder.ShaderResource(m_visibleClustersResolveBuffer);
            bindings.hasVisibleResolve = true;
        }
    }
#if CLOD_WITH_TRANSPARENCY
    // Every AVBOIT phase declares the host's clod.material.shade: the occupancy and capture rasters take the surface's
    // throughput alone (ClodHostEvaluateThroughput in AVBOITCapture.hlsl), which a host evaluates with what it lists there
    // (a slab host's closure tables and program resources); the shading raster lights the surface (AVBOITShade.hlsl's
    // ClodHostShadeSurface, premultiplied radiance).
    if (m_outputKind == CLodRasterOutputKind::AVBOITOccupancy || m_outputKind == CLodRasterOutputKind::AVBOIT
        || m_outputKind == CLodRasterOutputKind::AVBOITShading || m_outputKind == CLodRasterOutputKind::DeepVisibility)
        org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialShade });
    if (m_outputKind == CLodRasterOutputKind::AVBOITOccupancy) {
        org::oit::DeclarePhase(builder, org::oit::Phase::Occupancy);
    } else if (m_outputKind == CLodRasterOutputKind::AVBOIT) {
        org::oit::DeclarePhase(builder, org::oit::Phase::Capture);
    } else if (m_outputKind == CLodRasterOutputKind::AVBOITShading) {
        const org::oit::PhaseDeclaration phase = org::oit::DeclarePhase(builder, org::oit::Phase::Shade);
        bindings.colors = phase.colors;
        bindings.hasColors = true;
#if CLOD_WITH_VIRTUAL_SHADOWS
        if (m_declaredShadowsEnabled) {
            builder.ConstantBuffer(org::vsm::res::Frame);
            builder.ShaderResource(org::vsm::res::ClipmapInfo, org::vsm::res::PhysicalPageInfo, org::vsm::res::PhysicalPages, org::vsm::res::SliceCameras);
            builder.ShaderResource(org::vsm::res::PageTable, {static_cast<uint32_t>(org::SRVViewType::Texture2DArrayFull)});
            // The fragments' depths, from which the next frame marks the pages they read (vsmReceiverRequests.hlsli).
            builder.UnorderedAccess(org::vsm::res::ReceiverRequests);
        }
#endif
        bindings.depth = phase.depth;
        bindings.hasDepth = true;
    }
#if CLOD_WITH_VIRTUAL_SHADOWS
    // Deep visibility's capture lights its fragments (DeepVisibilityOutput.hlsl).
    if (m_outputKind == CLodRasterOutputKind::DeepVisibility && m_declaredShadowsEnabled) {
        builder.ConstantBuffer(org::vsm::res::Frame);
        builder.ShaderResource(org::vsm::res::ClipmapInfo, org::vsm::res::PhysicalPageInfo, org::vsm::res::PhysicalPages, org::vsm::res::SliceCameras);
        builder.ShaderResource(org::vsm::res::PageTable, {static_cast<uint32_t>(org::SRVViewType::Texture2DArrayFull)});
        builder.UnorderedAccess(org::vsm::res::ReceiverRequests);
    }
#endif
#endif
#if CLOD_WITH_VIRTUAL_SHADOWS
    if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
        bindings.virtualShadow = true;
        bindings.pageTable = builder.UnorderedAccess(m_virtualShadowPageTableTexture, {static_cast<uint32_t>(org::UAVViewType::Texture2DArrayFull)});
        bindings.physicalPages = builder.UnorderedAccess(m_virtualShadowPhysicalPagesTexture);
        bindings.dynamicPages = builder.UnorderedAccess(m_virtualShadowDynamicPagesTexture);
        builder.ShaderResource(org::vsm::res::ClipmapInfo, org::vsm::res::PhysicalPageInfo, org::vsm::res::ViewSlices);
        builder.UnorderedAccess(org::vsm::res::Stats);
    }
#endif
    if (m_slabResourceGroup) builder.ShaderResource(static_cast<const org::IResourceResolver&>(org::modules::ResourceGroupResolver(m_slabResourceGroup)));
    builder.ConstantBuffer(org::clod::res::Frame);
    bindings.avboitShading = m_outputKind == CLodRasterOutputKind::AVBOITShading;
    bindings.singleViewVisibility = m_outputKind == CLodRasterOutputKind::VisibilityBuffer && m_viewInputs.size() == 1u;
    m_declaredSingleViewVisibility = bindings.singleViewVisibility;
    return bindings;
}

void ClusterRasterizationPass::Initialize() {}

void ClusterRasterizationPass::Update(const org::UpdateExecutionContext& executionContext) {
    m_declaredResourcesChanged = UpdateViews(*org::clod::ReadCLodFrame(executionContext.hostData));
}

bool ClusterRasterizationPass::UpdateViews(const org::clod::CLodFrame& frame) {
    const auto virtualShadowConfig = CLodVirtualShadowBuildRuntimeResolutionConfig();

    auto numViews = frame.viewCameraBufferSize;
    const auto& views = frame.views;

    uint32_t maxViewWidth = 1;
    uint32_t maxViewHeight = 1;
    uint64_t totalViewPixels = 0;
    const bool lowResolutionAVBOITRaster =
        m_outputKind == CLodRasterOutputKind::AVBOITOccupancy ||
        m_outputKind == CLodRasterOutputKind::AVBOIT;
    const auto rasterDimension = [&](uint32_t dimension) {
#if CLOD_WITH_TRANSPARENCY
        return lowResolutionAVBOITRaster
            ? (dimension + org::oit::AvboitDefaultDownsampleFactor - 1u) / org::oit::AvboitDefaultDownsampleFactor
            : dimension;
#else
        (void)lowResolutionAVBOITRaster;
        return dimension;
#endif
    };

    if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
        maxViewWidth = virtualShadowConfig.virtualResolution;
        maxViewHeight = maxViewWidth;
    }

    for (const auto& viewInfo : views) {

        if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
            if (viewInfo.IsShadow()) {
                totalViewPixels += static_cast<uint64_t>(maxViewWidth) * static_cast<uint64_t>(maxViewHeight);
            }
            continue;
        }

        if (!viewInfo.visibility) continue;

        if (m_outputKind == CLodRasterOutputKind::VisibilityBuffer) {
            maxViewWidth = std::max(maxViewWidth, viewInfo.visibility->GetWidth());
            maxViewHeight = std::max(maxViewHeight, viewInfo.visibility->GetHeight());
        }
        else if (m_outputKind == CLodRasterOutputKind::DeepVisibility) {
            auto headPointers = viewInfo.deepVisibilityHeads;
            if (!headPointers) {
                continue;
            }

            maxViewWidth = std::max(maxViewWidth, headPointers->GetWidth());
            maxViewHeight = std::max(maxViewHeight, headPointers->GetHeight());
            totalViewPixels += static_cast<uint64_t>(headPointers->GetWidth()) *
                static_cast<uint64_t>(headPointers->GetHeight());
        }
        else {
            maxViewWidth = std::max(maxViewWidth, rasterDimension(viewInfo.visibility->GetWidth()));
            maxViewHeight = std::max(maxViewHeight, rasterDimension(viewInfo.visibility->GetHeight()));
        }
    }

    std::vector<CLodViewRasterInfo> table(numViews);
    std::vector<ViewInput> viewInputs;
    for (const auto& viewInfo : views) {
        auto cameraIndex = viewInfo.cameraBufferIndex;
        if (cameraIndex >= table.size()) continue;
        CLodViewRasterInfo info{};
        info.scissorMinX = 0;
        info.scissorMinY = 0;

        if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
            if (viewInfo.IsShadow()) {
                info.scissorMaxX = maxViewWidth;
                info.scissorMaxY = maxViewHeight;
                info.viewportScaleX = 1.0f;
                info.viewportScaleY = 1.0f;
            }
            table[cameraIndex] = info;
            continue;
        }

        if (!viewInfo.visibility) continue;

        if (m_outputKind == CLodRasterOutputKind::VisibilityBuffer) {
            info.scissorMaxX = viewInfo.visibility->GetWidth();
            info.scissorMaxY = viewInfo.visibility->GetHeight();
        }
        else if (m_outputKind == CLodRasterOutputKind::DeepVisibility) {
            auto headPointers = viewInfo.deepVisibilityHeads;
            if (!headPointers) {
                table[cameraIndex] = info;
                continue;
            }

            info.scissorMaxX = headPointers->GetWidth();
            info.scissorMaxY = headPointers->GetHeight();
        }
        else {
            info.scissorMaxX = rasterDimension(viewInfo.visibility->GetWidth());
            info.scissorMaxY = rasterDimension(viewInfo.visibility->GetHeight());
        }

        viewInputs.push_back({cameraIndex, viewInfo.visibility,
            m_outputKind == CLodRasterOutputKind::DeepVisibility ? viewInfo.deepVisibilityHeads : nullptr});
        info.viewportScaleX = static_cast<float>(info.scissorMaxX) / static_cast<float>(maxViewWidth);
        info.viewportScaleY = static_cast<float>(info.scissorMaxY) / static_cast<float>(maxViewHeight);
        table[cameraIndex] = info;
    }

    m_passWidth = maxViewWidth;
    m_passHeight = maxViewHeight;
    if (m_outputKind == CLodRasterOutputKind::DeepVisibility) {
        const uint64_t maxNodes = totalViewPixels * kDeepVisibilityAverageFragmentsPerPixel;
        m_deepVisibilityNodeCapacity = std::max<uint32_t>(
            1u,
            static_cast<uint32_t>(std::min<uint64_t>(maxNodes, std::numeric_limits<uint32_t>::max())));
        if (m_deepVisibilityNodesBuffer) {
            m_deepVisibilityNodesBuffer->ResizeStructured(m_deepVisibilityNodeCapacity);
        }
    }
    else {
        m_deepVisibilityNodeCapacity = 1u;
    }

    const bool shadowsEnabled = (m_outputKind == CLodRasterOutputKind::AVBOITShading || m_outputKind == CLodRasterOutputKind::DeepVisibility)
        && m_readsVirtualShadowMap;
    const bool resourcesChanged = m_declaredShadowsEnabled != shadowsEnabled;
    m_declaredShadowsEnabled = shadowsEnabled;

    // Rows carry no descriptors: those are resolved when Prepare publishes
    // the table, so a resource moving to a new backing needs no redeclaration.
    // The row count is part of the declaration. It grows in powers of two, so a new camera only rarely redeclares.
    table.resize((std::max<size_t>)(16u, std::bit_ceil(table.size())));
    const bool changed = resourcesChanged || m_viewInputs != viewInputs || m_viewRasterInfos.size() != table.size();
    m_viewInputs = std::move(viewInputs);
    m_viewRasterInfos = std::move(table);
    return changed;
}

std::vector<uint32_t> ClusterRasterizationPass::ViewInputCameras() const {
    std::vector<uint32_t> cameras;
    for (const auto& view : m_viewInputs) cameras.push_back(view.camera);
    std::sort(cameras.begin(), cameras.end());
    return cameras;
}

bool ClusterRasterizationPass::DeclaredResourcesChanged() const {
    return m_declaredResourcesChanged;
}

bool ClusterRasterFrame::operator==(const ClusterRasterFrame& other) const {
    return steps == other.steps
        && std::memcmp(colorClears.data(), other.colorClears.data(), sizeof(colorClears)) == 0
        && std::memcmp(&depthClear, &other.depthClear, sizeof(depthClear)) == 0
        && width == other.width && height == other.height && viewRasterInfoTable == other.viewRasterInfoTable
        && deepVisibilityNodeCapacity == other.deepVisibilityNodeCapacity
        && virtualShadowPageTableResolution == other.virtualShadowPageTableResolution
        && virtualShadowVirtualResolution == other.virtualShadowVirtualResolution
        && shadows == other.shadows && punctualLights == other.punctualLights
        && telemetryEnabled == other.telemetryEnabled && phase1VisibilityDiagnostics == other.phase1VisibilityDiagnostics;
}

void ClusterRasterizationPass::TakeFrameValues(const org::UpdateExecutionContext& execution) {
    m_taken = {};
    const auto frame = org::clod::ReadCLodFrame(execution.hostData);
    if (!frame) return;
    m_taken.disabled = m_outputKind == CLodRasterOutputKind::VisibilityBuffer &&
        org::clod::CLodBoolSetting(CLodDisableNonVoxelVisibilitySettingName);
    if (m_taken.disabled) return;
    m_taken.telemetryEnabled = IsCLodWorkGraphTelemetryEnabled();
    if (m_outputKind == CLodRasterOutputKind::VirtualShadow) {
        const auto config = CLodVirtualShadowBuildRuntimeResolutionConfig();
        m_taken.virtualShadowPageTableResolution = config.pageTableResolution;
        m_taken.virtualShadowVirtualResolution = config.virtualResolution;
    }
    m_taken.shadowingMode = frame->shadowingMode;
    m_taken.punctualLights = frame->punctualLights;
    m_taken.globalPSOFlags = frame->hostPipelineFlags;
    // One step per bucket whose pipeline exists: an asynchronous build landing adds a step (a new revision).
    const auto numBuckets = frame->rasterBucketCount;
    m_taken.bucketCount = numBuckets;
    // The arguments buffer is sized by the compaction pass, whose values (and Update, in a run) come before this pass's. A
    // buffer already placed grows only in its Update, which a staged recording (RecordStagedCopy) does not run: there it can
    // still be short. Only the buckets it holds are recorded, and its capacity is in the revision, so the first run after it
    // grows records again (BF-43; as ClusterSoftwareRasterizationPass). Before, the steps past it read arguments past the
    // buffer's end, which the RHI skipped with a warning, frame after frame while the recording was kept.
    m_taken.argumentCapacity = static_cast<uint32_t>(m_rasterBucketsIndirectArgsBuffer->GetSize() / sizeof(RasterizeClustersCommand));
    const uint32_t recordedBuckets = (std::min)(numBuckets, m_taken.argumentCapacity);
    m_taken.steps.reserve(recordedBuckets);
    // AVBOIT's passes and deep visibility's capture skip the buckets the host has no transparent surface for
    // (CLodRasterBucketTraitNoTransparentSurface): their fragments would shade nothing.
    const bool transparent = m_outputKind == CLodRasterOutputKind::AVBOITOccupancy || m_outputKind == CLodRasterOutputKind::AVBOIT ||
        m_outputKind == CLodRasterOutputKind::AVBOITShading || m_outputKind == CLodRasterOutputKind::DeepVisibility;
    for (uint32_t i = 0; i < recordedBuckets; ++i) {
        // The host's flag list may be shorter than its bucket count: indexing past it throws, as a checked read always has.
        if (i >= frame->rasterBucketFlags.size()) throw std::out_of_range("CLod raster bucket has no flags");
        const auto flags = frame->rasterBucketFlags[i];
        if (transparent && CLodRasterBucketHasTrait(flags, CLodRasterBucketTraitNoTransparentSurface)) continue;
        auto pipeline = org::clod::CLodRequestHardwareRasterPipeline(m_outputKind, flags, m_wireframe,
            m_declaredSingleViewVisibility, static_cast<uint32_t>(frame->hostPipelineFlags));
        const bool ready = pipeline.Ready();
        if (m_outputKind == CLodRasterOutputKind::VirtualShadow) CLodVirtualShadowNoteBucket(flags, false, ready);
        if (!ready) {
            ++m_taken.missingPrograms;
            continue;
        }
        m_taken.steps.push_back({std::move(pipeline), static_cast<uint64_t>(i) * sizeof(RasterizeClustersCommand)});
    }
}

void ClusterRasterizationPass::Revision(std::vector<uint64_t>& out) const {
    out.push_back(m_taken.disabled ? 1u : 0u);
    if (m_taken.disabled) return;
    out.push_back(m_taken.bucketCount | (uint64_t{m_taken.missingPrograms} << 32));
    out.push_back(m_taken.argumentCapacity);
    for (const auto& step : m_taken.steps) {
        org::modules::AppendPipelineRevision(out, step.pipeline);
        out.push_back(step.argumentsOffset);
    }
    out.push_back(m_taken.virtualShadowPageTableResolution | (uint64_t{m_taken.virtualShadowVirtualResolution} << 32));
    out.push_back(m_taken.globalPSOFlags | (uint64_t{static_cast<uint32_t>(m_taken.shadowingMode)} << 32));
    out.push_back((m_taken.punctualLights ? 1u : 0u) | (m_taken.telemetryEnabled ? 2u : 0u) | (m_declaredShadowsEnabled ? 4u : 0u));
    // Taken by Update: the pass size, the deep visibility capacity and the view rows Prepare publishes.
    out.push_back(m_passWidth | (uint64_t{m_passHeight} << 32));
    out.push_back(m_deepVisibilityNodeCapacity);
    org::modules::AppendRevisionRows(out, m_viewRasterInfos.data(), m_viewRasterInfos.size());
    for (const auto& view : m_viewInputs) {
        out.push_back(view.camera);
        out.push_back(reinterpret_cast<uintptr_t>(view.visibility.get()));
        out.push_back(reinterpret_cast<uintptr_t>(view.headPointers.get()));
    }
}

ClusterRasterFrame ClusterRasterizationPass::Prepare(
    const ClusterRasterBindings& bindings, const org::PassPrepareContext& preparation) const {
    if (m_taken.disabled) return {};
    const auto hostFrame = org::clod::ReadCLodFrame(preparation.preparationData);
    if (!hostFrame) throw std::logic_error("CLod raster preparation requires the owned render snapshot");
    ClusterRasterFrame frame{};
    const bool phase1 = m_rasterBucketsIndirectArgsBuffer->GetName().find("HW phase1") != std::string::npos;
    frame.phase1VisibilityDiagnostics = phase1;
    const auto argumentHandle =
        preparation.ResolveCapturedResource(preparation.CaptureResource(bindings.indirectArgs)).GetHandle();
    BT_PLOT("CLod.RasterArgs.ConsumerResourceIndex", static_cast<int64_t>(argumentHandle.index));
    BT_PLOT("CLod.RasterArgs.ConsumerResourceGeneration", static_cast<int64_t>(argumentHandle.generation));
    if (phase1) {
        org::clod::CLodSetGauge("CLod.Phase1Args.ConsumerResourceIndex",
            static_cast<int64_t>(argumentHandle.index));
        org::clod::CLodSetGauge("CLod.Phase1Args.ConsumerResourceGeneration",
            static_cast<int64_t>(argumentHandle.generation));
        BT_PLOT("CLod.RasterArgs.PrimaryConsumerResourceIndex", static_cast<int64_t>(argumentHandle.index));
        BT_PLOT("CLod.RasterArgs.PrimaryConsumerResourceGeneration", static_cast<int64_t>(argumentHandle.generation));
    }
    frame.width = m_passWidth;
    frame.height = m_passHeight;
    if (bindings.hasColors) {
        for (uint32_t i = 0; i < 3; ++i) frame.colorClears[i] = preparation.ClearValue(bindings.colors[i].Resource());
        if (bindings.hasDepth) frame.depthClear = preparation.ClearValue(bindings.depth.Resource());
    }
    if (bindings.avboitShading) {
        // Only with the shadow map's resources declared: in stochastic mode it doesn't exist, and lights are unshadowed here.
        frame.shadows = m_declaredShadowsEnabled && m_taken.shadowingMode == org::clod::CLodShadowingMode::VirtualShadowMaps;
        frame.punctualLights = m_taken.punctualLights;
    }
    // The view table and the single-view visibility UAV are resolved against
    // this frame's bindings (see CLodViewTables.h).
    // Through the bindings' declaration: a newer one may still be building on a worker (PreparesOnlyDeclaredWork).
    frame.viewRasterInfoTable = bindings.viewTable.Publish(preparation, m_viewRasterInfoPublisher, m_viewRasterInfos,
        ViewInputCameras());
    if (phase1) {
        const auto validView = std::ranges::find_if(m_viewRasterInfos,
            [](const CLodViewRasterInfo& info) { return info.scissorMaxX != 0u; });
        if (validView != m_viewRasterInfos.end()) {
            if (!bindings.visibilityBuffers.empty())
                org::clod::CLodSetGauge("CLod.Phase1.PrimaryVisibilityDescriptorIndex",
                    static_cast<int64_t>(preparation.Resolve(bindings.visibilityBuffers.front()).index));
            org::clod::CLodSetGauge("CLod.Phase1.PrimaryVisibilityWidth",
                static_cast<int64_t>(validView->scissorMaxX));
            org::clod::CLodSetGauge("CLod.Phase1.PrimaryVisibilityHeight",
                static_cast<int64_t>(validView->scissorMaxY));
        }
        if (bindings.visibilityBuffers.size() == 1u) {
            const auto frozenVisibility = bindings.singleViewVisibility
                ? preparation.Resolve(bindings.visibilityBuffers.front()).index : 0xFFFFFFFFu;
            const auto& resourceHeap = hostFrame->hostResourceHeap;
            org::clod::CLodSetGauge("CLod.Phase1.View.Visibility.Frozen",
                static_cast<int64_t>(frozenVisibility));
            org::clod::CLodSetGauge("CLod.Phase1.PreparedResourceHeapIndex",
                static_cast<int64_t>(resourceHeap.index));
            org::clod::CLodSetGauge("CLod.Phase1.PreparedResourceHeapGeneration",
                static_cast<int64_t>(resourceHeap.generation));
        }
    }
    frame.telemetryEnabled = m_taken.telemetryEnabled;
    if (bindings.virtualShadow) {
        frame.virtualShadowPageTableResolution = m_taken.virtualShadowPageTableResolution;
        frame.virtualShadowVirtualResolution = m_taken.virtualShadowVirtualResolution;
    }
    frame.deepVisibilityNodeCapacity = m_deepVisibilityNodeCapacity;
    const auto numBuckets = m_taken.bucketCount;
    BT_PLOT("CLod.RasterArgs.PreparedBucketCount", static_cast<int64_t>(numBuckets));
    BT_PLOT("CLod.RasterArgs.PreparedBackingBytes", static_cast<int64_t>(m_rasterBucketsIndirectArgsBuffer->GetSize()));
    // The pipelines TakeFrameValues found (the pass's revision names them).
    frame.steps = m_taken.steps;
    const uint32_t missingPrograms = m_taken.missingPrograms;
    uint32_t commandLayoutMismatches = 0u;
    // Every step binds the command signature's layout, the graphics one: the first step's stands for it.
    const auto* firstPayload = frame.steps.empty() ? nullptr : frame.steps.front().pipeline.PeekPayload();
    const auto commandLayout = firstPayload ? firstPayload->layout : rhi::PipelineLayoutHandle{};
    for (const auto& step : frame.steps) {
        if (const auto* payload = step.pipeline.PeekPayload()) {
            if (payload->layout.index != commandLayout.index ||
                payload->layout.generation != commandLayout.generation) {
                ++commandLayoutMismatches;
            }
            if (phase1) {
                org::clod::CLodSetGauge("CLod.Phase1Args.CommandLayoutIndex",
                    static_cast<int64_t>(commandLayout.index));
                org::clod::CLodSetGauge("CLod.Phase1Args.CommandLayoutGeneration",
                    static_cast<int64_t>(commandLayout.generation));
                org::clod::CLodSetGauge("CLod.Phase1Args.PipelineLayoutIndex",
                    static_cast<int64_t>(payload->layout.index));
                org::clod::CLodSetGauge("CLod.Phase1Args.PipelineLayoutGeneration",
                    static_cast<int64_t>(payload->layout.generation));
            }
        }
    }
    BT_PLOT("CLod.RasterArgs.PreparedHardwareSteps",
        static_cast<int64_t>(frame.steps.size()));
    BT_PLOT("CLod.RasterArgs.MissingHardwarePrograms",
        static_cast<int64_t>(missingPrograms));
    if (phase1) {
        org::clod::CLodSetGauge("CLod.Phase1Args.CommandLayoutMismatches",
            static_cast<int64_t>(commandLayoutMismatches));
    }
    return frame;
}

void ClusterRasterizationPass::Record(const ClusterRasterBindings& bindings, const ClusterRasterFrame& frame,
    org::PassRecordContext& context) {
    // Preparation may legitimately produce no draws (for example an empty
    // culling result). Graph-owned barriers still execute around this pass,
    // but it emits no render-pass or root-signature commands.
    if (frame.steps.empty()) return;
    if (frame.phase1VisibilityDiagnostics) {
        const auto arguments = context.Resolve(bindings.indirectArgs).GetHandle();
        org::clod::CLodSetGauge("CLod.Phase1.RecordedSteps",
            static_cast<int64_t>(frame.steps.size()));
        org::clod::CLodSetGauge("CLod.Phase1.RecordedArgumentResourceIndex",
            static_cast<int64_t>(arguments.index));
        org::clod::CLodSetGauge("CLod.Phase1.RecordedArgumentResourceGeneration",
            static_cast<int64_t>(arguments.generation));
        if (const auto* payload = frame.steps.front().pipeline.PeekPayload()) {
            const auto firstPipeline = payload->pso->GetHandle();
            org::clod::CLodSetGauge("CLod.Phase1.RecordedFirstPipelineIndex",
                static_cast<int64_t>(firstPipeline.index));
            org::clod::CLodSetGauge("CLod.Phase1.RecordedFirstPipelineGeneration",
                static_cast<int64_t>(firstPipeline.generation));
        }
    }

    org::modules::record::MiscConstants misc{};
    if (bindings.avboitShading) {
        misc[CLOD_RASTER_SHADING_FLAGS] = (frame.shadows ? CLOD_SHADING_FLAG_SHADOW_MAP : 0u) | (frame.punctualLights ? CLOD_SHADING_FLAG_PUNCTUAL_LIGHTS : 0u);
    }
    misc[CLOD_RASTER_RASTER_BUCKETS_HISTOGRAM_DESCRIPTOR_INDEX] = context.Index(bindings.histogram);
    misc[CLOD_RASTER_COMPACTED_VISIBLE_CLUSTERS_DESCRIPTOR_INDEX] = context.Index(bindings.visible);
    misc[CLOD_RASTER_COMPACTED_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = context.Index(bindings.transforms);
    misc[CLOD_RASTER_VIEW_RASTER_INFO_BUFFER_DESCRIPTOR_INDEX] = frame.viewRasterInfoTable;
    misc[CLOD_RASTER_SORTED_TO_UNSORTED_MAPPING_DESCRIPTOR_INDEX] = context.Index(bindings.mapping);
    misc[CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX] = 0xFFFFFFFFu;
    misc[CLOD_RASTER_SINGLE_VIEW_VISIBILITY_UAV_DESCRIPTOR_INDEX] = 0xFFFFFFFFu;
    misc[CLOD_RASTER_SOURCE_GROUP_MISMATCH_COUNTER_DESCRIPTOR_INDEX] = 0xFFFFFFFFu;
    misc[CLOD_RASTER_SOURCE_GROUP_MISMATCH_DETAILS_DESCRIPTOR_INDEX] = 0xFFFFFFFFu;
    if (bindings.singleViewVisibility)
        misc[CLOD_RASTER_SINGLE_VIEW_VISIBILITY_UAV_DESCRIPTOR_INDEX] = context.Index(bindings.visibilityBuffers.front());
    if (bindings.hasTelemetry && frame.telemetryEnabled)
        misc[CLOD_RASTER_TELEMETRY_DESCRIPTOR_INDEX] = context.Index(bindings.telemetry);
    if (bindings.hasMismatch) {
        misc[CLOD_RASTER_SOURCE_GROUP_MISMATCH_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.mismatchCounter);
        misc[CLOD_RASTER_SOURCE_GROUP_MISMATCH_DETAILS_DESCRIPTOR_INDEX] = context.Index(bindings.mismatchDetails);
    }
    if (bindings.virtualShadow) {
        misc[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_DESCRIPTOR_INDEX] = context.Index(bindings.pageTable);
        misc[CLOD_RASTER_VIRTUAL_SHADOW_PHYSICAL_PAGES_DESCRIPTOR_INDEX] = context.Index(bindings.physicalPages);
        misc[CLOD_RASTER_VIRTUAL_SHADOW_DYNAMIC_PAGES_DESCRIPTOR_INDEX] = context.Index(bindings.dynamicPages);
        misc[CLOD_RASTER_VIRTUAL_SHADOW_PAGE_TABLE_RESOLUTION] = frame.virtualShadowPageTableResolution;
        misc[CLOD_RASTER_VIRTUAL_SHADOW_CLIPMAP_COUNT] = CLodVirtualShadowClipmapCount;
        misc[CLOD_RASTER_VIRTUAL_SHADOW_VIRTUAL_RESOLUTION] = frame.virtualShadowVirtualResolution;
    }
    if (bindings.deepVisibility) {
        misc[CLOD_RASTER_DEEP_VISIBILITY_NODE_BUFFER_DESCRIPTOR_INDEX] = context.Index(bindings.deepNodes);
        misc[CLOD_RASTER_DEEP_VISIBILITY_NODE_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.deepCounter);
        misc[CLOD_RASTER_DEEP_VISIBILITY_OVERFLOW_COUNTER_DESCRIPTOR_INDEX] = context.Index(bindings.deepOverflow);
        misc[CLOD_RASTER_DEEP_VISIBILITY_NODE_CAPACITY] = frame.deepVisibilityNodeCapacity;
    }
    if (bindings.avboit) {
        misc[VISBUF_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = bindings.hasVisibleResolve
            ? context.Index(bindings.visibleResolve) : 0xFFFFFFFFu;
        misc[VISBUF_REYES_DICE_QUEUE_DESCRIPTOR_INDEX] = 0xFFFFFFFFu;
    }

    std::array<rhi::ColorAttachment, 3> colors{};
    rhi::DepthAttachment depth{};
    rhi::PassBeginInfo pass{};
    if (bindings.hasColors) {
        for (uint32_t i = 0; i < 3; ++i) {
            colors[i].rtv = context.View(bindings.colors[i]);
            colors[i].loadOp = rhi::LoadOp::Load;
            colors[i].storeOp = rhi::StoreOp::Store;
            colors[i].clear = frame.colorClears[i];
        }
        pass.colors = {colors.data(), static_cast<uint32_t>(colors.size())};
        if (bindings.hasDepth) {
            depth.dsv = context.View(bindings.depth);
            depth.depthLoad = rhi::LoadOp::Load; depth.depthStore = rhi::StoreOp::Store;
            depth.stencilLoad = rhi::LoadOp::DontCare; depth.stencilStore = rhi::StoreOp::DontCare;
            depth.clear = frame.depthClear; depth.readOnly = true;
            pass.depth = &depth;
        }
    }
    pass.width = frame.width; pass.height = frame.height; pass.debugName = "CLod raster pass";
    auto& commands = context.Commands();
    commands.BeginPass(pass);
    commands.SetPrimitiveTopology(rhi::PrimitiveTopology::TriangleList);
    for (const auto& step : frame.steps) {
        // Root arguments belong to the bound layout: push them after every bind.
        context.BindGraphicsPipeline(step.pipeline);
        org::modules::record::PushMiscConstants(context, misc);
        context.ExecuteIndirect(bindings.commandSignature, bindings.indirectArgs, step.argumentsOffset);
    }
    commands.EndPass();
}

} // namespace org::clod
