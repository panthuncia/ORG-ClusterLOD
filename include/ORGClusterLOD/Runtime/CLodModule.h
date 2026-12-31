#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodFeatures.h>
#include "Render/RenderGraph/RenderGraphExtension.h"
#if CLOD_WITH_VIRTUAL_SHADOWS
#include <ORGVirtualShadowMaps/VsmFrame.h>
#include <ORGVirtualShadowMaps/VsmBuildOptions.h>
#include <ORGVirtualShadowMaps/VsmUpgrades.h>
#endif

// What a host needs to stand CLod up in its frame graphs: the extensions it makes per build, the streaming system it keeps and the
// build context's diagnostics. CLod's implementation is under src/Runtime: VirtualGeometry, and the optional VirtualShadows
// (CLOD_WITH_VIRTUAL_SHADOWS) and Transparency (CLOD_WITH_TRANSPARENCY, ORGClusterLOD/Runtime/CLodFeatures.h); a host reaches it only
// through this header and the other public CLod headers beside it.
namespace org { class Buffer; class IRenderGraphExtension; class PixelBuffer; class Resource; class ResourceGroup; }

namespace org::clod {

class ICLodRayTracingSystem;
class CLodBuildContext;
class CLodStreamingSystem;
class CLodStreamingGraphBinding;
class ICLodGeometryStorage;

} // namespace org::clod

#if CLOD_WITH_VIRTUAL_SHADOWS
namespace org::vsm { class WriterRegistry; class State; struct Anchors; class Build; }

namespace org::clod {

// What one frame build's virtual shadow map is made from (ORGVirtualShadowMaps/VsmBuildOptions.h).
using VirtualShadowMapBuildOptions = org::vsm::BuildOptions;

} // namespace org::clod
#endif

namespace org::clod {

// The CLod variants, each its own extension over the shared CLod pipeline. AlphaBlend needs CLOD_WITH_TRANSPARENCY and Shadow
// CLOD_WITH_VIRTUAL_SHADOWS: without them MakeCLodExtension throws std::invalid_argument.
enum class CLodExtensionType {
    VisiblityBuffer, // The core (the host's "CLodOpaque").
    AlphaBlend,      // clod-transparency.
    Shadow,          // clod-vsm.
    RayTracing,      // clod-rt: the ray tracing view and scene build.
};

struct CLodExtensionOptions {
    bool enableReyes = true;
    // Whether culling tests against the depth of the views' previous frame, with a second phase that replays what the first
    // rejected. It decides which passes the graph has: the host rebuilds the graph to change it.
    bool occlusionCulling = true;
    // The build has a virtual shadow map (the shadow variant and the VSM extension run), so the alpha variant's shading passes
    // read it. Not the same as CLodFrame::shadowingMode: stochastic lighting replaces the map without changing that mode's
    // meaning for raster. False without CLOD_WITH_VIRTUAL_SHADOWS.
    bool shadeWithVirtualShadowMap = false;
    bool enableVoxelRasterization = false;
    uint32_t voxelRasterWorkCapacity = 0u;
    std::shared_ptr<CLodStreamingSystem> streamingSystem;
    // The scene may have materials that do not write depth or cast no shadow map shadow (ClodHostMaterialRoutes), on every variant.
    // False: no material's route is read, and the culling programs are those of a renderer without routes.
    bool materialRoutes = false;
    // On the visibility buffer's variant and those that draw the late list: how many clusters it holds (CLodLateClusterCapacity), and
    // the counter that the host registers as res::LateClustersCounter. The host makes the list with CreateCLodLateClusters and
    // CreateCLodLateClusterSideBand. 0: there is none, and nothing draws the clusters that do not write depth.
    uint32_t lateClusterCapacity = 0u;
    std::shared_ptr<org::Buffer> lateClustersCounter;
    // On the variant that owns streaming: the CLOD_BRANCH_* its graph's views take, applied when the graph is attached.
    uint32_t streamingActiveBranches = 0u;
#if CLOD_WITH_VIRTUAL_SHADOWS
    // The build's caster set (FrameBuildOutputs::virtualShadowCasters): the shadow variant gathers their passes.
    std::shared_ptr<org::vsm::WriterRegistry> virtualShadowCasters;
    // On the shadow variant: the build's virtual shadow map (MakeVirtualShadowMapBuild), whose resources it draws into. The VSM
    // extension over the same build (MakeVirtualShadowMapExtension) runs the page management.
    std::shared_ptr<org::vsm::Build> virtualShadowMap;
#endif
    std::shared_ptr<org::ResourceGroup> slabResourceGroup;
    std::shared_ptr<org::clod::ICLodRayTracingSystem> rayTracingSystem;
    // Raster leaves the draws the BVH represents to RayTracedVisibilityPass.
    bool rayTracedPrimaryVisibility = false;
    // Path tracing replaces raster: the primary variant schedules streaming only, and the RT view drives it instead.
    bool pathTraced = false;
    // On the RT view, the mode RayTracedVisibilityPass runs in, or none.
    bool scheduleRayTracedVisibility = false;
    uint32_t rayTracedVisibilityMode = 0u;
    // On the primary raster variant, with rayTracingSystem: its culling is also the ray tracing view's (CLOD_UNIFIED_RT).
    // Phase 1 writes the ray tracing view's cluster list, and the scene build follows it. No RT view variant is registered.
    bool unifiedRayTracingCulling = false;
    // The build's CLod context (CLodBuildContext.h), shared by every CLod extension of the build: the streaming binding, the core's
    // exports, the primary buffers the host reads and the diagnostics records. Null: no build (nothing is recorded, publications
    // are made at once and there is no streaming binding).
    std::shared_ptr<org::clod::CLodBuildContext> buildContext;
    // On the alpha variant: where the host's frame takes the transparent tail (the AVBOIT shading, else the deep visibility
    // passes) and the transparent composite (the deep visibility resolve). The host names its own passes here; a transparency
    // module takes the same points (OitAvboitOptions::tailInsertPoint, compositeInsertPoint).
    org::ExternalInsertPoint transparentTailInsertPoint;
    org::ExternalInsertPoint transparentCompositeInsertPoint;
    // On the ray tracing variants: further constraints for the ray tracing scene build's passes, which already follow CLod's
    // culling. The host names its passes that trace the scene in the same graph here (BasicRenderer: the path tracer's).
    org::ExternalInsertPoint rayTracingSceneInsertPoint;
};

// The visibility buffer CLod rasterizes into, at a resolution.
std::shared_ptr<org::PixelBuffer> CreateCLodVisibilityBuffer(uint32_t width, uint32_t height);

// The late list for a variant with room for maxVisibleClusters, and for the variants that draw it: a quarter of that.
constexpr uint32_t CLodLateClusterCapacity(uint32_t maxVisibleClusters) { return maxVisibleClusters < 4u ? 1u : maxVisibleClusters / 4u; }
// Its two buffers, unmaterialized transients (res::LateClusters, res::LateClusterSideBand), and its counter, which is materialized: the
// walk's first phase clears it by an upload.
std::shared_ptr<org::Buffer> CreateCLodLateClusters(uint32_t capacity);
std::shared_ptr<org::Buffer> CreateCLodLateClusterSideBand(uint32_t capacity);
std::shared_ptr<org::Buffer> CreateCLodLateClustersCounter();

    // ---- Extensions, one set per graph build.

    // The variant `type` over a pipeline with room for maxVisibleClusters (the ray tracing view's: CLodRayTracingLimits::maxClustersInBvh).
    std::unique_ptr<org::IRenderGraphExtension> MakeCLodExtension(CLodExtensionType type, uint32_t maxVisibleClusters, const CLodExtensionOptions& options);
    // Unified culling: clod-rt building the BVH over the core extension's phase-1 culling, with no view of its own.
    std::unique_ptr<org::IRenderGraphExtension> MakeCLodRayTracingOverCoreCulling(const CLodExtensionOptions& options);
    // Streaming's frame tail, in the last graph that writes the feedback, after every CLod variant's passes of its graph.
    std::unique_ptr<org::IRenderGraphExtension> MakeCLodStreamingTailExtension(std::shared_ptr<CLodStreamingSystem> streaming,
        std::shared_ptr<org::clod::CLodBuildContext> buildContext);
#if CLOD_WITH_VIRTUAL_SHADOWS
    // The passes of the VSM that the VSM's anchors stand for (org::vsm::Anchors), for its writers.
    org::vsm::Anchors CLodVirtualShadowAnchors();
    // One frame build's virtual shadow map, shared by the shadow variant (CLodExtensionOptions::virtualShadowMap) and the VSM
    // extension over it. Register the VSM extension after the shadow variant, in the same epoch.
    std::shared_ptr<org::vsm::Build> MakeVirtualShadowMapBuild(VirtualShadowMapBuildOptions options);
    // Lists the VSM's resources in CLod's diagnostics directory, under the shadow variant (VirtualShadowMapBuildOptions::
    // publishResource), recorded in the build's context.
    org::vsm::PublishResource CLodVsmDiagnosticsPublisher(std::shared_ptr<org::clod::CLodBuildContext> buildContext);
    std::unique_ptr<org::IRenderGraphExtension> MakeVirtualShadowMapExtension(std::shared_ptr<org::vsm::Build> build);
    // CLod streaming's page upgrade requests, for the VSM (VirtualShadowMapBuildOptions::upgrades). Empty without a system.
    org::vsm::UpgradeQueue CLodVirtualShadowUpgrades(const std::shared_ptr<CLodStreamingSystem>& streamingSystem);
#endif
    // Lists a resource another module made for a CLod variant in CLod's diagnostics directory, under that variant.
    void PublishCLodVariantResource(org::clod::CLodBuildContext* context, CLodExtensionType type, const std::shared_ptr<org::Resource>& resource);
    // Recompiles every live work graph culling pass's work graph (shader hot reload). Returns how many.
    std::size_t ReloadCLodWorkGraphs();

    // ---- Streaming: one system per renderer, attached to each build's binding (CLodBuildContext::Streaming).

    std::shared_ptr<CLodStreamingSystem> CreateCLodStreamingSystem(ICLodGeometryStorage* storage);
    // Streaming runs with the binding's graph from now; a null binding stops it.
    void AttachCLodStreamingGraph(CLodStreamingSystem& streaming, std::shared_ptr<CLodStreamingGraphBinding> binding);
    void DetachCLodStreamingGraph(CLodStreamingSystem& streaming);
    // Whether a binding has the shadow variant's buffers, and whether two bindings use the same buffers (a Visibility rebuild that
    // shares them leaves Shading's graph working).
    bool CLodStreamingBindingHasVirtualShadowResources(const CLodStreamingGraphBinding& binding);
    bool CLodStreamingBindingsShareBuffers(const CLodStreamingGraphBinding& a, const CLodStreamingGraphBinding& b);

} // namespace org::clod