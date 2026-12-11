#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "Interfaces/IDynamicDeclaredResources.h"
#include "RenderPasses/Base/TypedRenderGraphPass.h"
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>

namespace org { class Buffer; }
namespace org { class PixelBuffer; }

struct DeepVisibilityResolveBindings {
    org::modules::ModulePipeline pipeline;
    org::DeclaredViewToken headPointers, nodes, counter, overflow, visibleClusters, stats;
    org::DeclaredViewToken diceQueue, tessConfigs, tessVertices, tessTriangles;
    uint32_t patchIndexBase = 0, width = 0, height = 0;
    bool ready = false, shadows = false;
    bool hasDiceQueue = false, hasTessTables = false;
    bool useNormalMaps = false;
    float terrainNormalBlend = 0, terrainNormalMipBias = 0, objectNormalMapBlend = 0;
};
struct DeepVisibilityResolveFrame {
    bool ready = false;
    bool punctualLights = false;  // CLodFrame::punctualLights
};

class DeepVisibilityResolvePass final : public org::TypedRenderGraphPass<DeepVisibilityResolvePass,
    DeepVisibilityResolveFrame, DeepVisibilityResolveBindings>, public org::IDynamicDeclaredResources {
public:
    DeepVisibilityResolvePass(
        std::shared_ptr<org::Buffer> visibleClustersBuffer,
        std::shared_ptr<org::Buffer> reyesDiceQueueBuffer,
        std::shared_ptr<org::Buffer> reyesTessTableConfigsBuffer,
        std::shared_ptr<org::Buffer> reyesTessTableVerticesBuffer,
        std::shared_ptr<org::Buffer> reyesTessTableTrianglesBuffer,
        std::shared_ptr<org::Buffer> deepVisibilityNodesBuffer,
        std::shared_ptr<org::Buffer> deepVisibilityCounterBuffer,
        std::shared_ptr<org::Buffer> deepVisibilityOverflowCounterBuffer,
        std::shared_ptr<org::Buffer> deepVisibilityStatsBuffer,
        uint32_t patchVisibilityIndexBase,
        bool readsVirtualShadowMap);  // CLodExtensionOptions::shadeWithVirtualShadowMap

    DeepVisibilityResolveBindings Declare(org::PassBuilder& builder);
    void Initialize();
    void Update(const org::UpdateExecutionContext& executionContext) override;
    bool DeclaredResourcesChanged() const override;
    // A head-pointer texture recreated (a resize, or a graph build's own frame interface) is a new declaration, as in the
    // capture raster (ClusterRasterizationPass). Rebinding it in place failed every graph rebuild in deep visibility: the
    // build's texture had no admitted layout (Materials_Cutover.md D14).
    DeepVisibilityResolveFrame Prepare(const DeepVisibilityResolveBindings&,
        const org::PassPrepareContext& preparation) const;
    static void Record(const DeepVisibilityResolveBindings& bindings, const DeepVisibilityResolveFrame& frame,
        org::PassRecordContext& context);

private:
    std::shared_ptr<org::Buffer> m_visibleClustersBuffer;
    std::shared_ptr<org::Buffer> m_reyesDiceQueueBuffer;
    std::shared_ptr<org::Buffer> m_reyesTessTableConfigsBuffer;
    std::shared_ptr<org::Buffer> m_reyesTessTableVerticesBuffer;
    std::shared_ptr<org::Buffer> m_reyesTessTableTrianglesBuffer;
    std::shared_ptr<org::Buffer> m_deepVisibilityNodesBuffer;
    std::shared_ptr<org::Buffer> m_deepVisibilityCounterBuffer;
    std::shared_ptr<org::Buffer> m_deepVisibilityOverflowCounterBuffer;
    std::shared_ptr<org::Buffer> m_deepVisibilityStatsBuffer;
    uint32_t m_patchVisibilityIndexBase = 0u;
    std::shared_ptr<org::PixelBuffer> m_primaryHeadPointerTexture;

    org::PixelBuffer* m_pHDRTarget = nullptr;
    bool m_declaredResourcesChanged = true;

    bool m_readsVirtualShadowMap = false;
    bool m_punctualLights = false;
    uint32_t m_renderWidth = 0, m_renderHeight = 0, m_globalPsoFlags = 0;
};
