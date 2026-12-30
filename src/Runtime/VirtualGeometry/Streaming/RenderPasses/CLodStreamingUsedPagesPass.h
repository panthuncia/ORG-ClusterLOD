#pragma once

#include <array>
#include <memory>
#include <vector>

#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include "RenderPasses/Base/TypedRenderGraphPass.h"

namespace org { class Buffer; class ResourceGroup; }

namespace org::clod {

struct CLodStreamingUsedPagesBindings {
    std::array<org::modules::ModulePipeline, 3> pipelines; // in the order they run
    org::DeclaredViewToken state, report, groups;
};

// What the CPU is told of the pages that this frame used: which came into use, and which went out of it (shaders/clodUsedPages.hlsl).
class CLodStreamingUsedPagesPass final : public org::TypedRenderGraphPass<CLodStreamingUsedPagesPass,
    org::EmptyPassFrameData, CLodStreamingUsedPagesBindings> {
public:
    CLodStreamingUsedPagesPass(std::shared_ptr<org::Buffer> state, std::shared_ptr<org::Buffer> report, std::shared_ptr<org::Buffer> groups,
        std::shared_ptr<org::ResourceGroup> slabs);

    CLodStreamingUsedPagesBindings Declare(org::PassBuilder& builder);
    // Kept recordings (M6 step 5): always the same dispatches; only the pipelines' builds name the recording.
    void Revision(std::vector<uint64_t>& out) const;
    static void Record(const CLodStreamingUsedPagesBindings& bindings, org::PassRecordContext& context);

private:
    std::shared_ptr<org::Buffer> m_state, m_report, m_groups;
    std::shared_ptr<org::ResourceGroup> m_slabs; // the root pages have the directories
    std::array<org::modules::ModulePipeline, 3> m_pipelines;
};

} // namespace org::clod
