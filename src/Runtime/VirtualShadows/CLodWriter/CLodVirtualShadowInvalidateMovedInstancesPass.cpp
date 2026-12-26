#include "VirtualShadows/CLodWriter/CLodVirtualShadowInvalidateMovedInstancesPass.h"
#include "Render/PassBuilders.h"

#include <algorithm>
#include <vector>

#include <spdlog/spdlog.h>

#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "Render/Runtime/UploadTypes.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/PixelBuffer.h"
#include <ORGVirtualShadowMaps/VsmRootConstants.h>
#include <ORGVirtualShadowMaps/VsmTypes.h>
#include <ORGVirtualShadowMaps/RootConstants/vsmInvalidateRootConstants.h>

namespace org::clod {

CLodVirtualShadowInvalidateMovedInstancesPass::CLodVirtualShadowInvalidateMovedInstancesPass(
    std::shared_ptr<org::Buffer> invalidationInputsBuffer,
    std::shared_ptr<org::Buffer> invalidationCountBuffer,
    std::shared_ptr<org::Buffer> invalidatedInstancesBitsetBuffer,
    std::shared_ptr<org::Buffer> clipmapInfoBuffer,
    std::shared_ptr<org::PixelBuffer> pageTableTexture,
    std::shared_ptr<org::Buffer> dirtyPageFlagsBuffer,
    std::shared_ptr<org::Buffer> pageMetadataBuffer,
    std::shared_ptr<org::Buffer> statsBuffer,
    std::shared_ptr<const org::clod::ICLodInstanceChanges> instanceChanges,
    std::shared_ptr<org::vsm::InvalidationQueue> invalidationQueue)
    : m_invalidationInputsBuffer(std::move(invalidationInputsBuffer))
    , m_invalidationCountBuffer(std::move(invalidationCountBuffer))
    , m_invalidatedInstancesBitsetBuffer(std::move(invalidatedInstancesBitsetBuffer))
    , m_clipmapInfoBuffer(std::move(clipmapInfoBuffer))
    , m_pageTableTexture(std::move(pageTableTexture))
    , m_dirtyPageFlagsBuffer(std::move(dirtyPageFlagsBuffer))
    , m_pageMetadataBuffer(std::move(pageMetadataBuffer))
    , m_statsBuffer(std::move(statsBuffer))
    , m_instanceChanges(std::move(instanceChanges))
    , m_invalidationQueue(std::move(invalidationQueue))
    , m_invalidatedInstancesBitset(CLodVirtualShadowMovedInstanceBitWordCount(), 0u)
    , m_bitsetWordsToClear(CLodVirtualShadowMovedInstanceBitWordCount())
{
}

CLodVirtualShadowInvalidateMovedInstancesBindings CLodVirtualShadowInvalidateMovedInstancesPass::Declare(org::PassBuilder& builder)
{
    builder.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    builder.ShaderResource(
        org::vsm::res::SliceCameras,
        org::clod::res::MeshTemplates);
    org::clod::DeclareCLodSceneImports(builder);
    builder.ConstantBuffer(org::clod::res::Frame);
    return {org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/clodVsmWriter.hlsl",
                L"CLodVirtualShadowInvalidatePagesCSMain", "CLod.VirtualShadow.InvalidatePages.PSO")),
        builder.ShaderResource(m_invalidationInputsBuffer), builder.ShaderResource(m_invalidationCountBuffer),
        builder.ShaderResource(m_clipmapInfoBuffer),
        builder.UnorderedAccess(m_pageTableTexture, {static_cast<uint32_t>(org::UAVViewType::Texture2DArrayFull)}), builder.UnorderedAccess(m_dirtyPageFlagsBuffer),
        builder.UnorderedAccess(m_pageMetadataBuffer),
        builder.UnorderedAccess(m_statsBuffer)};
}

void CLodVirtualShadowInvalidateMovedInstancesPass::Update(const org::UpdateExecutionContext&)
{
    std::vector<CLodMovedInstanceInvalidationInput> inputs;
    inputs.reserve(1024);
    uint32_t markedWords = 0u; // the marks lie in the bitset's first markedWords words
    bool overflowed = false;

    auto markInvalidatedInstance = [&](uint32_t drawRecordIndex) {
        if (drawRecordIndex >= CLodVirtualShadowMovedInstanceBitCapacity) {
            return;
        }

        m_invalidatedInstancesBitset[drawRecordIndex >> 5u] |= 1u << (drawRecordIndex & 31u);
        markedWords = (std::max)(markedWords, (drawRecordIndex >> 5u) + 1u);
    };

    auto invalidateMovedCaster = [&](const org::clod::CLodInstanceChange& change) {
        const bool skinned = (change.flags & org::clod::CLodInstanceSkinned) != 0u;
        const uint32_t dynamicSkinnedClipmapCount =
            g_clodSkinnedShadowEffectiveDynamicClipmapCount.load(std::memory_order_relaxed);
        const uint32_t clipmapMask = skinned
            ? (dynamicSkinnedClipmapCount >= 32u
                ? 0u
                : (0xFFFFFFFFu << dynamicSkinnedClipmapCount))
            : 0xFFFFFFFFu;
        if (clipmapMask == 0u) {
            return;
        }
        // A moved caster: the pages under where it was and where it is, and it is marked, so the culling draws it into the dynamic
        // layer this frame. A settled one: the pages under where it is, unmarked, so they are rerendered with it in the static
        // layer. Marked, it would be left out of that layer for good.
        const bool settled = (change.flags & org::clod::CLodInstanceSettled) != 0u;
        const uint32_t flags = settled
            ? org::vsm::VsmInvalidationFlagUseCurrentBounds
            : org::vsm::VsmInvalidationFlagUsePreviousBounds | org::vsm::VsmInvalidationFlagUseCurrentBounds;

        for (uint32_t drawRecordIndex : change.instances) {
            // Marked past the list's end too: the culling must still draw a moved caster into the dynamic layer.
            if (!settled) markInvalidatedInstance(drawRecordIndex);
            if (inputs.size() >= org::vsm::VsmMaxInvalidationInputs) {
                overflowed = true;
                continue;
            }

            CLodMovedInstanceInvalidationInput input{};
            input.perMeshInstanceBufferIndex = drawRecordIndex;
            input.flags = flags;
            input.clipmapMask = clipmapMask;
            input.boundsPadding = change.boundsPadding;
            inputs.push_back(input);
        }
    };
    if (m_instanceChanges) {
        m_instanceChanges->ForEachMovedShadowCaster(invalidateMovedCaster);
    }
    if (overflowed) {
        // The VSM's own invalidation, which runs after this pass, then drops every page instead.
        inputs.clear();
        if (m_invalidationQueue) m_invalidationQueue->InvalidateAll();
        if (!m_overflowed) {
            spdlog::warn("Virtual shadows: more than {} moved casters in a frame; every shadow page is invalidated instead",
                org::vsm::VsmMaxInvalidationInputs);
        }
    }
    m_overflowed = overflowed;

    m_pendingInputCount = static_cast<uint32_t>(inputs.size());
    if (!inputs.empty()) {
        UploadBufferData(
            inputs.data(),
            static_cast<uint32_t>(inputs.size() * sizeof(CLodMovedInstanceInvalidationInput)),
            org::runtime::UploadTarget::FromShared(m_invalidationInputsBuffer),
            0);
    }

    UploadBufferData(
        &m_pendingInputCount,
        sizeof(m_pendingInputCount),
        org::runtime::UploadTarget::FromShared(m_invalidationCountBuffer),
        0);

    // The buffer keeps its content: only this frame's marks and the words the last upload marked are written.
    if (const uint32_t words = (std::max)(markedWords, m_bitsetWordsToClear); words != 0u) {
        UploadBufferData(
            m_invalidatedInstancesBitset.data(),
            static_cast<uint32_t>(words * sizeof(uint32_t)),
            org::runtime::UploadTarget::FromShared(m_invalidatedInstancesBitsetBuffer),
            0);
    }
    m_bitsetWordsToClear = markedWords;
    std::fill_n(m_invalidatedInstancesBitset.begin(), markedWords, 0u);
}

CLodVirtualShadowInvalidateMovedInstancesFrame CLodVirtualShadowInvalidateMovedInstancesPass::Prepare(
    const CLodVirtualShadowInvalidateMovedInstancesBindings&, const org::PassPrepareContext&) const
{
    return {CLodVirtualShadowBuildRuntimeResolutionConfig().pageTableResolution, m_pendingInputCount};
}

void CLodVirtualShadowInvalidateMovedInstancesPass::Record(const CLodVirtualShadowInvalidateMovedInstancesBindings& bindings,
    const CLodVirtualShadowInvalidateMovedInstancesFrame& frame, org::PassRecordContext& recording) {
    if (frame.pendingInputCount == 0u) {
        return;
    }
    org::modules::record::MiscConstants constants{};
    constants[VSM_INVALIDATE_INPUTS_DESCRIPTOR_INDEX] = recording.Index(bindings.inputs);
    constants[VSM_INVALIDATE_INPUT_COUNT_DESCRIPTOR_INDEX] = recording.Index(bindings.inputCount);
    constants[VSM_INVALIDATE_CLIPMAP_INFO_DESCRIPTOR_INDEX] = recording.Index(bindings.clipmapInfo);
    constants[VSM_INVALIDATE_PAGE_TABLE_DESCRIPTOR_INDEX] = recording.Index(bindings.pageTable);
    constants[VSM_INVALIDATE_DIRTY_FLAGS_DESCRIPTOR_INDEX] = recording.Index(bindings.dirtyFlags);
    constants[VSM_INVALIDATE_PAGE_METADATA_DESCRIPTOR_INDEX] = recording.Index(bindings.pageMetadata);
    constants[VSM_INVALIDATE_CLIPMAP_COUNT] = org::vsm::VsmMaxSupportedClipmapCount;
    constants[VSM_INVALIDATE_LOCAL_FACE_COUNT] =
        g_vsmActiveLocalFaceCount.load(std::memory_order_relaxed);
    constants[VSM_INVALIDATE_PAGE_TABLE_RESOLUTION] = frame.pageTableResolution;
    constants[VSM_INVALIDATE_STATS_DESCRIPTOR_INDEX] = recording.Index(bindings.stats);
    org::modules::record::DispatchCompute(recording, bindings.pipeline, constants, (frame.pendingInputCount + 63u) / 64u);
}

} // namespace org::clod
