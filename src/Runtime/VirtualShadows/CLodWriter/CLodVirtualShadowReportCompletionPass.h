#pragma once

#include <array>
#include <memory>

#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>

#include "RenderPasses/Base/TypedRenderGraphPass.h"

namespace org { class Buffer; }

namespace org::clod {

struct CLodVirtualShadowReportCompletionBindings {
    org::modules::ModulePipeline pipeline;
    org::DeclaredViewToken replayState, writersIncomplete;
    std::array<org::DeclaredViewToken, 3> reyesOverflows{};
    org::DeclaredViewToken reyesRasterWorkCounter;
    uint32_t reyesRasterWorkCapacity = 0;
    bool hasReyesOverflows = false, hasReyesRasterWorkCounter = false;
};

// The CLod writer's completion report, after its last shadow raster pass: when a culling queue or buffer dropped a record, or a
// Reyes queue or the raster work buffer overflowed, CLod did not draw every caster this frame, and it sets the VSM's
// writers-incomplete flag. The VSM then keeps pages that received no depth dirty instead of taking them as empty.
class CLodVirtualShadowReportCompletionPass final
    : public org::TypedRenderGraphPass<CLodVirtualShadowReportCompletionPass, org::EmptyPassFrameData, CLodVirtualShadowReportCompletionBindings> {
public:
    CLodVirtualShadowReportCompletionPass(
        std::shared_ptr<org::Buffer> replayStateBuffer,
        // Split A, split B and dice queue overflow counters; null where the variant does not reset them each frame.
        std::array<std::shared_ptr<org::Buffer>, 3> reyesOverflowBuffers,
        // The raster work batches asked for this frame (null as above), and how many the buffer holds.
        std::shared_ptr<org::Buffer> reyesRasterWorkCounterBuffer,
        uint32_t reyesRasterWorkCapacity,
        std::shared_ptr<org::Buffer> writersIncompleteBuffer);

    CLodVirtualShadowReportCompletionBindings Declare(org::PassBuilder& builder);
    static void Record(const CLodVirtualShadowReportCompletionBindings&, org::PassRecordContext&);

private:
    std::shared_ptr<org::Buffer> m_replayStateBuffer;
    std::array<std::shared_ptr<org::Buffer>, 3> m_reyesOverflowBuffers;
    std::shared_ptr<org::Buffer> m_reyesRasterWorkCounterBuffer;
    uint32_t m_reyesRasterWorkCapacity = 0;
    std::shared_ptr<org::Buffer> m_writersIncompleteBuffer;
};

} // namespace org::clod
