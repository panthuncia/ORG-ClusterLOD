#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "Interfaces/IDynamicDeclaredResources.h"
#include "Render/PreparedTablePublisher.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include "VirtualGeometry/GraphIntegration/CLodViewTables.h"
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/PassRevision.h>

namespace org { class Buffer; class ResourceGroup; }

namespace org::clod {

// What a variant that draws the late list's clusters gives the pass. The list itself is found by name (res::LateClusters).
struct LateClusterCullInputs {
    uint32_t route = 0u;            // CLOD_ROUTE_LATE_*: the clusters this variant draws
    uint32_t lateCapacity = 0u;     // clusters the late list holds
    uint32_t visibleCapacity = 0u;  // clusters the variant's lists hold
    bool occlusionCulling = false;
    // The variant's own, which its raster bucket passes read. RasterBucketCreateCommandPass follows with their arguments.
    std::shared_ptr<org::Buffer> visibleClusters, visibleClusterTransformIndices, visibleClustersCounter;
    std::shared_ptr<org::ResourceGroup> pagePoolSlabs;
};

struct LateClusterCullBindings {
    org::modules::ModulePipeline argumentsPipeline, cullPipeline;
    org::modules::ModuleCommandSignature dispatchSignature;
    org::DeclaredViewToken list, listSideBand, listCounter;
    org::DeclaredViewToken visible, visibleSideBand, visibleCounter, arguments;
    org::DeclaredTableLayout<CLodViewDepthSRVIndex> viewDepthLayout;
    uint32_t route = 0u, lateCapacity = 0u, visibleCapacity = 0u;
    bool occlusionCulling = false;
};

struct LateClusterCullFrame {
    bool active = false;
    uint32_t viewDepthTable = 0u;
};

// The clusters that do not write depth, tested once: the culling walk of the variant that writes depth lists them after its frustum and
// level tests (CLodAppendLateCluster), and this pass, which follows the last depth pyramid, keeps those that this frame's depth does not
// hide (lateClusterCull.hlsl). It takes the place of a walk of its own in the variants that draw such surfaces.
class LateClusterCullPass
    : public org::TypedRenderGraphPass<LateClusterCullPass, LateClusterCullFrame, LateClusterCullBindings>
    , public org::IDynamicDeclaredResources {
public:
    explicit LateClusterCullPass(LateClusterCullInputs inputs);

    LateClusterCullBindings Declare(org::PassBuilder& builder);
    LateClusterCullFrame Prepare(const LateClusterCullBindings& bindings, const org::PassPrepareContext& preparation) const;
    static void Record(const LateClusterCullBindings& bindings, const LateClusterCullFrame& frame, org::PassRecordContext& context);
    void Update(const org::UpdateExecutionContext& execution) override;
    bool DeclaredResourcesChanged() const override { return m_declaredResourcesChanged; }
    void TakeFrameValues(const org::UpdateExecutionContext& execution) override;
    void Revision(std::vector<uint64_t>& out) const;

private:
    LateClusterCullInputs m_inputs;
    std::shared_ptr<org::Buffer> m_arguments;
    CLodDeclaredViewDepthTable m_viewDepthLayout;
    org::PreparedTablePublisher m_viewDepthTable;
    org::modules::PipelineRevisionSet m_pipelines;
    bool m_declaredResourcesChanged = false;
    bool m_hasFrame = false;
};

} // namespace org::clod
