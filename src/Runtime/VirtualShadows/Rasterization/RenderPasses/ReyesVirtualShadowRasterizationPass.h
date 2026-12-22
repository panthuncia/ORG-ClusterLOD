#pragma once

#include <memory>
#include <vector>

#include <rhi.h>

#include "Interfaces/IDynamicDeclaredResources.h"
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodDisplacementVariants.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include "Resources/PixelBuffer.h"

namespace org { class Buffer; }
namespace org { class ResourceGroup; }

namespace org::clod {

struct ReyesVirtualShadowRasterBindings {
    org::clod::CLodDisplacingPipeline pipeline; // displaces through the host: one pipeline per host displacement variant
    org::modules::ModuleCommandSignature commandSignature;
    org::DeclaredViewToken visible, transforms, diceQueue, diceCounter, work, workCounter;
    org::DeclaredViewToken tessConfigs, tessVertices, tessTriangles;
    org::ResourceBindingToken indirectArgs;
    org::DeclaredViewToken telemetry, viewInfo;
    org::DeclaredViewToken pageTable, physicalPages, dynamicPages;
    uint32_t phase = 0;
};
struct ReyesVirtualShadowRasterFrame {
    uint32_t pageTableResolution = 0, virtualResolution = 0;
    org::modules::ModulePipeline pipeline; // the active displacement variant's, taken in Prepare
};

class ReyesVirtualShadowRasterizationPass final : public org::TypedRenderGraphPass<ReyesVirtualShadowRasterizationPass,
    ReyesVirtualShadowRasterFrame, ReyesVirtualShadowRasterBindings>, public org::IDynamicDeclaredResources {
public:
    ReyesVirtualShadowRasterizationPass(
        std::shared_ptr<org::Buffer> visibleClustersBuffer,
        std::shared_ptr<org::Buffer> visibleClusterTransformIndicesBuffer,
        std::shared_ptr<org::Buffer> diceQueueBuffer,
        std::shared_ptr<org::Buffer> diceQueueCounterBuffer,
        std::shared_ptr<org::Buffer> rasterWorkBuffer,
        std::shared_ptr<org::Buffer> rasterWorkCounterBuffer,
        std::shared_ptr<org::Buffer> tessTableConfigsBuffer,
        std::shared_ptr<org::Buffer> tessTableVerticesBuffer,
        std::shared_ptr<org::Buffer> tessTableTrianglesBuffer,
        std::shared_ptr<org::Buffer> indirectArgsBuffer,
        std::shared_ptr<org::Buffer> telemetryBuffer,
        std::shared_ptr<org::PixelBuffer> virtualShadowPageTableTexture,
        std::shared_ptr<org::PixelBuffer> virtualShadowPhysicalPagesTexture,
        std::shared_ptr<org::PixelBuffer> virtualShadowDynamicPagesTexture,
        std::shared_ptr<org::ResourceGroup> slabResourceGroup,
        std::string_view resourceName,
        uint32_t phaseIndex);

    ReyesVirtualShadowRasterBindings Declare(org::PassBuilder& builder);
    void Update(const org::UpdateExecutionContext& executionContext) override;
    bool DeclaredResourcesChanged() const override;
    ReyesVirtualShadowRasterFrame Prepare(const ReyesVirtualShadowRasterBindings&,
        const org::PassPrepareContext& preparation) const;
    static void Record(const ReyesVirtualShadowRasterBindings& bindings, const ReyesVirtualShadowRasterFrame& frame,
        org::PassRecordContext& recording);

private:
    std::shared_ptr<org::Buffer> m_visibleClustersBuffer;
    std::shared_ptr<org::Buffer> m_visibleClusterTransformIndicesBuffer;
    std::shared_ptr<org::Buffer> m_diceQueueBuffer;
    std::shared_ptr<org::Buffer> m_diceQueueCounterBuffer;
    std::shared_ptr<org::Buffer> m_rasterWorkBuffer;
    std::shared_ptr<org::Buffer> m_rasterWorkCounterBuffer;
    std::shared_ptr<org::Buffer> m_tessTableConfigsBuffer;
    std::shared_ptr<org::Buffer> m_tessTableVerticesBuffer;
    std::shared_ptr<org::Buffer> m_tessTableTrianglesBuffer;
    std::shared_ptr<org::Buffer> m_indirectArgsBuffer;
    std::shared_ptr<org::Buffer> m_telemetryBuffer;
    std::shared_ptr<org::PixelBuffer> m_virtualShadowPageTableTexture;
    std::shared_ptr<org::PixelBuffer> m_virtualShadowPhysicalPagesTexture;
    std::shared_ptr<org::PixelBuffer> m_virtualShadowDynamicPagesTexture;
    std::shared_ptr<org::ResourceGroup> m_slabResourceGroup;
    std::shared_ptr<org::Buffer> m_viewRasterInfoBuffer;

    uint32_t m_phaseIndex = 0u;
    std::vector<CLodViewRasterInfo> m_viewRasterInfos;
    bool m_declaredResourcesChanged = true;
    org::vsm::VsmResolutionConfig m_shadowConfig{};
};

} // namespace org::clod
