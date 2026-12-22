#include "VirtualGeometry/Rasterization/RenderPasses/PerViewLinearDepthCopyPass.h"
#include "Render/PassBuilders.h"

#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodFrame.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include "Resources/PixelBuffer.h"
#include <bit>
#include <ORGClusterLOD/RootConstants/clodRootConstantSlots.h>
#include "VirtualGeometry/GraphIntegration/CLodViewTables.h"

#include <algorithm>
#include <tuple>

namespace org::clod {

PerViewLinearDepthCopyPass::PerViewLinearDepthCopyPass(bool writeProjectedDepth)
    : m_writeProjectedDepth(writeProjectedDepth) {
}

PerViewLinearDepthCopyBindings PerViewLinearDepthCopyPass::Declare(org::PassBuilder& builder) {
    // A new graph's first declaration: from the views its build started with, as the first Update will see them.
    if (const auto seed = org::clod::ReadCLodBuildSeed()) (void)UpdateViews(*seed);
    PerViewLinearDepthCopyBindings bindings{};
    bindings.pipeline = org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(
        L"shaders/primaryDepthCopy.hlsl", L"PerViewPrimaryDepthCopyCS", "PerViewPrimaryDepthCopyPSO"));
    bindings.views.reserve(m_views.size());
    for (const auto& view : m_views) {
        bindings.views.push_back({builder.ShaderResource(view.visibility),
            builder.UnorderedAccess(view.linearDepth), view.visibility, view.primary});
    }
    if (m_writeProjectedDepth) {
        bindings.projectedDepth = builder.UnorderedAccess(
            org::clod::in::outputs::ProjectedDepth);
        bindings.hasProjectedDepth = true;
        bindings.canonicalDeviceDepth = builder.UnorderedAccess(org::clod::in::outputs::DeviceDepth);
        bindings.hasCanonicalDeviceDepth = true;
    }
    builder.ConstantBuffer(org::clod::res::Frame);
    m_pipeline = bindings.pipeline;
    return bindings;
}

void PerViewLinearDepthCopyPass::Initialize() {
}

void PerViewLinearDepthCopyPass::Update(const org::UpdateExecutionContext& executionContext) {
    m_declaredResourcesChanged = UpdateViews(*org::clod::ReadCLodFrame(executionContext.hostData));
}

bool PerViewLinearDepthCopyPass::UpdateViews(const org::clod::CLodFrame& frame) {
    std::vector<ViewSnapshot> views;
    for (const auto& view : frame.views) {
        if (!view.visibility || !view.linearDepth) continue;
        const auto& projection = view.camera.unjitteredProjection;
        views.push_back({view.visibility, view.linearDepth,
            view.visibility->GetWidth(), view.visibility->GetHeight(),
            view.IsPrimary(),
            {std::bit_cast<uint32_t>(projection.m[2][2]),
                std::bit_cast<uint32_t>(projection.m[3][2])}});
    }
    // Only what the declaration depends on: which buffers, and which view is primary. Size and projection go in frame
    // data.
    const auto declares = [](const std::vector<ViewSnapshot>& list) {
        std::vector<std::tuple<org::PixelBuffer*, org::PixelBuffer*, bool>> keys;
        for (const auto& view : list) keys.emplace_back(view.visibility.get(), view.linearDepth.get(), view.primary);
        return keys;
    };
    const bool changed = declares(views) != declares(m_views);
    m_views = std::move(views);
    return changed;
}

PerViewLinearDepthCopyFrame PerViewLinearDepthCopyPass::Prepare(const PerViewLinearDepthCopyBindings& bindings,
    const org::PassPrepareContext&) const {
    PerViewLinearDepthCopyFrame frame;
    frame.views.resize(bindings.views.size());
    for (size_t i = 0; i < bindings.views.size(); ++i) {
        const auto found = std::find_if(m_views.begin(), m_views.end(),
            [&](const ViewSnapshot& view) { return view.visibility == bindings.views[i].source; });
        if (found == m_views.end()) continue;
        frame.views[i] = {found->width, found->height, found->projection};
    }
    return frame;
}

void PerViewLinearDepthCopyPass::Revision(std::vector<uint64_t>& out) const {
    org::modules::AppendPipelineRevision(out, m_pipeline);
    for (const auto& view : m_views) {
        out.push_back(reinterpret_cast<uintptr_t>(view.visibility.get()));
        out.push_back(view.width | (uint64_t{view.height} << 32));
        out.push_back(view.projection[0] | (uint64_t{view.projection[1]} << 32));
    }
}

bool PerViewLinearDepthCopyPass::DeclaredResourcesChanged() const {
    return m_declaredResourcesChanged;
}

void PerViewLinearDepthCopyPass::Record(const PerViewLinearDepthCopyBindings& bindings,
    const PerViewLinearDepthCopyFrame& frame, org::PassRecordContext& context) {
    context.BindComputePipeline(bindings.pipeline);
    for (size_t i = 0; i < bindings.views.size(); ++i) {
        const auto& view = bindings.views[i];
        const auto& now = frame.views[i];
        if (!now.width || !now.height) continue;
        org::modules::record::MiscConstants c{};
        c[UintRootConstant0] = context.Index(view.visibility);
        c[UintRootConstant1] = context.Index(view.linearDepth);
        c[UintRootConstant2] = now.width;
        c[UintRootConstant3] = now.height;
        if (view.primary && bindings.hasProjectedDepth) {
            c[UintRootConstant4] = context.Index(bindings.projectedDepth);
            c[UintRootConstant7] = bindings.hasCanonicalDeviceDepth
                ? context.Index(bindings.canonicalDeviceDepth) : 0xFFFFFFFFu;
            c[UintRootConstant5] = now.projection[0];
            c[UintRootConstant6] = now.projection[1];
        } else c[UintRootConstant4] = c[UintRootConstant7] = 0xFFFFFFFFu;
        org::modules::record::PushMiscConstants(context, c);
        context.Commands().Dispatch((now.width + 7u) / 8u, (now.height + 7u) / 8u, 1);
    }
}

} // namespace org::clod
