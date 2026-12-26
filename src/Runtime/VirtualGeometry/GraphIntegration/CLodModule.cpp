#include <ORGClusterLOD/Runtime/CLodModule.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodRasterPipelines.h>

#include <stdexcept>

#include "Render/RenderGraph/RenderGraphExtension.h"
#if CLOD_WITH_TRANSPARENCY
#include "Transparency/GraphIntegration/CLodAlphaVariant.h"
#endif
#include "VirtualGeometry/Culling/RenderPasses/WorkGraphCullingPass.h"
#include "VirtualGeometry/GraphIntegration/CLodExtension.h"
#include "VirtualGeometry/GraphIntegration/CLodExtensionShared.h"
#include "VirtualGeometry/GraphIntegration/CLodRayTracingVariant.h"
#include "VirtualGeometry/Streaming/CLodStreamingSystem.h"
#if CLOD_WITH_VIRTUAL_SHADOWS
#include "VirtualShadows/GraphIntegration/CLodShadowVariant.h"
#include <ORGVirtualShadowMaps/VsmExtension.h>
#endif

namespace org::clod {

    std::unique_ptr<org::IRenderGraphExtension> MakeCLodExtension(CLodExtensionType type, uint32_t maxVisibleClusters, const CLodExtensionOptions& options) {
        switch (type) {
        case CLodExtensionType::AlphaBlend:
#if CLOD_WITH_TRANSPARENCY
            return std::make_unique<CLodAlphaVariant>(maxVisibleClusters, options);
#else
            throw std::invalid_argument("MakeCLodExtension: CLod was built without its transparent output (CLOD_WITH_TRANSPARENCY)");
#endif
        case CLodExtensionType::Shadow:
#if CLOD_WITH_VIRTUAL_SHADOWS
            return std::make_unique<CLodShadowVariant>(maxVisibleClusters, options);
#else
            throw std::invalid_argument("MakeCLodExtension: CLod was built without its virtual shadow map writer (CLOD_WITH_VIRTUAL_SHADOWS)");
#endif
        case CLodExtensionType::RayTracing:
            return std::make_unique<CLodRayTracingVariant>(maxVisibleClusters, options);
        default:
            return std::make_unique<CLodExtension>(maxVisibleClusters, options);
        }
    }

    std::unique_ptr<org::IRenderGraphExtension> MakeCLodRayTracingOverCoreCulling(const CLodExtensionOptions& options) {
        return CLodRayTracingVariant::OverCoreCulling(options);
    }

    std::unique_ptr<org::IRenderGraphExtension> MakeCLodStreamingTailExtension(std::shared_ptr<CLodStreamingSystem> streaming,
        std::shared_ptr<org::clod::CLodBuildContext> buildContext) {
        return std::make_unique<CLodStreamingTailExtension>(std::move(streaming), std::move(buildContext));
    }

#if CLOD_WITH_VIRTUAL_SHADOWS
    org::vsm::Anchors CLodVirtualShadowAnchors() { return org::vsm::Build::Anchors(); }
    std::shared_ptr<org::vsm::Build> MakeVirtualShadowMapBuild(VirtualShadowMapBuildOptions options)
    {
        return std::make_shared<org::vsm::Build>(std::move(options));
    }
    org::vsm::PublishResource CLodVsmDiagnosticsPublisher(std::shared_ptr<org::clod::CLodBuildContext> buildContext)
    {
        return [buildContext = std::move(buildContext)](const std::shared_ptr<org::Resource>& resource, org::vsm::DiagnosticBuffer buffer) {
            const auto& traits = GetVariantTraits(CLodExtensionType::Shadow);
            switch (buffer) {
            case org::vsm::DiagnosticBuffer::Stats: PublishCLodResource<CLodVirtualShadowStatsTag>(buildContext.get(), traits, resource); break;
            case org::vsm::DiagnosticBuffer::Frame: PublishCLodResource<CLodVirtualShadowFrameTag>(buildContext.get(), traits, resource); break;
            default: PublishCLodResource(buildContext.get(), traits, resource); break;
            }
        };
    }
    std::unique_ptr<org::IRenderGraphExtension> MakeVirtualShadowMapExtension(std::shared_ptr<org::vsm::Build> build)
    {
        return std::make_unique<org::vsm::Extension>(std::move(build));
    }
    org::vsm::UpgradeQueue CLodVirtualShadowUpgrades(const std::shared_ptr<CLodStreamingSystem>& streamingSystem)
    {
        return streamingSystem ? streamingSystem->GetVirtualShadowUpgradeQueue() : org::vsm::UpgradeQueue{};
    }
#endif

    void PublishCLodVariantResource(org::clod::CLodBuildContext* context, CLodExtensionType type, const std::shared_ptr<org::Resource>& resource) {
        PublishCLodResource(context, GetVariantTraits(type), resource);
    }

    std::size_t ReloadCLodWorkGraphs() { return WorkGraphCullingPass::ReloadAllWorkGraphs(); }

    void ReleaseCLodPipelines() {
        ReleaseCLodRasterPipelines();
        WorkGraphCullingPass::ReleaseWorkGraphs();
    }

    std::shared_ptr<CLodStreamingSystem> CreateCLodStreamingSystem(ICLodGeometryStorage* storage) {
        auto streaming = std::make_shared<CLodStreamingSystem>();
        streaming->SetGeometryStorage(storage);
        return streaming;
    }

    void AttachCLodStreamingGraph(CLodStreamingSystem& streaming, std::shared_ptr<CLodStreamingGraphBinding> binding) {
        streaming.AttachGraph(std::move(binding));
    }

    void DetachCLodStreamingGraph(CLodStreamingSystem& streaming) { streaming.DetachGraph(); }

    bool CLodStreamingBindingHasVirtualShadowResources(const CLodStreamingGraphBinding& binding) { return binding.HasVirtualShadowResources(); }

    bool CLodStreamingBindingsShareBuffers(const CLodStreamingGraphBinding& a, const CLodStreamingGraphBinding& b) { return a.SharesBuffersWith(b); }

} // namespace org::clod
