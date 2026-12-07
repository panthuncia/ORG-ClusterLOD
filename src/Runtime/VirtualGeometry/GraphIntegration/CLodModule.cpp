#include <CLod/Runtime/CLodModule.h>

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
#include <VSM/VsmExtension.h>
#endif

namespace clod {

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
        std::shared_ptr<clod::CLodBuildContext> buildContext) {
        return std::make_unique<CLodStreamingTailExtension>(std::move(streaming), std::move(buildContext));
    }

#if CLOD_WITH_TRANSPARENCY
    org::ExternalInsertPoint CLodTransparentTailInsertPoint() { return CLodAlphaVariant::TransparentTailInsertPoint(); }
    org::ExternalInsertPoint CLodTransparentCompositeInsertPoint() { return CLodAlphaVariant::TransparentCompositeInsertPoint(); }
#endif

#if CLOD_WITH_VIRTUAL_SHADOWS
    vsm::Anchors CLodVirtualShadowAnchors() { return vsm::Build::Anchors(); }
    std::shared_ptr<vsm::Build> MakeVirtualShadowMapBuild(VirtualShadowMapBuildOptions options)
    {
        return std::make_shared<vsm::Build>(std::move(options));
    }
    vsm::PublishResource CLodVsmDiagnosticsPublisher(std::shared_ptr<clod::CLodBuildContext> buildContext)
    {
        return [buildContext = std::move(buildContext)](const std::shared_ptr<org::Resource>& resource, vsm::DiagnosticBuffer buffer) {
            const auto& traits = GetVariantTraits(CLodExtensionType::Shadow);
            switch (buffer) {
            case vsm::DiagnosticBuffer::Stats: PublishCLodResource<CLodVirtualShadowStatsTag>(buildContext.get(), traits, resource); break;
            case vsm::DiagnosticBuffer::Frame: PublishCLodResource<CLodVirtualShadowFrameTag>(buildContext.get(), traits, resource); break;
            default: PublishCLodResource(buildContext.get(), traits, resource); break;
            }
        };
    }
    std::unique_ptr<org::IRenderGraphExtension> MakeVirtualShadowMapExtension(std::shared_ptr<vsm::Build> build)
    {
        return std::make_unique<vsm::Extension>(std::move(build));
    }
    vsm::UpgradeQueue CLodVirtualShadowUpgrades(const std::shared_ptr<CLodStreamingSystem>& streamingSystem)
    {
        return streamingSystem ? streamingSystem->GetVirtualShadowUpgradeQueue() : vsm::UpgradeQueue{};
    }
#endif

    void PublishCLodVariantResource(clod::CLodBuildContext* context, CLodExtensionType type, const std::shared_ptr<org::Resource>& resource) {
        PublishCLodResource(context, GetVariantTraits(type), resource);
    }

    std::size_t ReloadCLodWorkGraphs() { return WorkGraphCullingPass::ReloadAllWorkGraphs(); }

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

} // namespace clod
