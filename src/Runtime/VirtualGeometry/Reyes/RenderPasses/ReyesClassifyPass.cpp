#include "VirtualGeometry/Reyes/RenderPasses/ReyesClassifyPass.h"
#include "Render/PassBuilders.h"

#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGClusterLOD/Runtime/CLodShaderInterfaces.h>
#include <ORGClusterLOD/RootConstants/clodReyesRootConstants.h>
#include "Resources/Buffers/Buffer.h"

namespace org::clod {

ReyesClassifyPass::ReyesClassifyPass(
    std::shared_ptr<org::Buffer> visibleClustersBuffer,
    std::shared_ptr<org::Buffer> visibleClusterTransformIndicesBuffer,
    std::shared_ptr<org::Buffer> visibleClustersCounterBuffer,
    std::shared_ptr<org::Buffer> visibleClustersReadBaseCounterBuffer,
    std::shared_ptr<org::Buffer> fullClusterOutputsBuffer,
    std::shared_ptr<org::Buffer> fullClusterCounterBuffer,
    uint32_t fullClusterOutputCapacity,
    std::shared_ptr<org::Buffer> ownedClustersBuffer,
    std::shared_ptr<org::Buffer> ownedClustersCounterBuffer,
    uint32_t ownedClusterCapacity,
    std::shared_ptr<org::Buffer> ownershipBitsetBuffer,
    std::shared_ptr<org::Buffer> indirectArgsBuffer,
    std::shared_ptr<org::Buffer> telemetryBuffer,
    uint32_t phaseIndex,
    ReyesClassifyMode classifyMode,
    std::shared_ptr<org::ResourceGroup> slabs)
    : m_visibleClustersBuffer(std::move(visibleClustersBuffer))
    , m_visibleClusterTransformIndicesBuffer(std::move(visibleClusterTransformIndicesBuffer))
    , m_visibleClustersCounterBuffer(std::move(visibleClustersCounterBuffer))
    , m_visibleClustersReadBaseCounterBuffer(std::move(visibleClustersReadBaseCounterBuffer))
    , m_fullClusterOutputsBuffer(std::move(fullClusterOutputsBuffer))
    , m_fullClusterCounterBuffer(std::move(fullClusterCounterBuffer))
    , m_fullClusterOutputCapacity(fullClusterOutputCapacity)
    , m_ownedClustersBuffer(std::move(ownedClustersBuffer))
    , m_ownedClustersCounterBuffer(std::move(ownedClustersCounterBuffer))
    , m_ownedClusterCapacity(ownedClusterCapacity)
    , m_ownershipBitsetBuffer(std::move(ownershipBitsetBuffer))
    , m_indirectArgsBuffer(std::move(indirectArgsBuffer))
    , m_telemetryBuffer(std::move(telemetryBuffer))
    , m_phaseIndex(phaseIndex)
    , m_classifyMode(classifyMode)
    , m_slabs(std::move(slabs)) {
}

ReyesClassifyBindings ReyesClassifyPass::Declare(org::PassBuilder& builder)
{
    builder.PreferQueue(org::QueueKind::Compute).AutomaticQueueAssignment();
    builder.ShaderResource(
        org::clod::res::AssemblyPlacements,
        org::clod::res::MeshTemplates,
        org::clod::res::AssemblyTransforms,
        org::clod::res::AssemblyBoneRemapIndices,
        org::clod::in::view::Cameras);
    if (m_slabs) builder.ShaderResource(org::modules::ResourceGroupResolver(m_slabs)); // Assembly transforms are in the parts' pages.
    org::clod::DeclareCLodSceneImports(builder);
    org::clod::DeclareCLodDeformationImports(builder);
    builder.ConstantBuffer(org::clod::res::Frame);
    org::clod::DeclareCLodShaderInterfaces(builder, { org::clod::kShaderInterfaceMaterialRaster });
    ReyesClassifyBindings bindings{
        org::clod::CLodPipelineService().DeclarePipeline(org::modules::ComputePipeline(L"CLodShaders/reyesClassify.hlsl",
            L"ReyesClassifyCS", "CLod.ReyesClassify.PSO")),
        org::clod::CLodPipelineService().DeclareCommandSignature(org::modules::RawDispatchCommandSignature()),
        builder.ShaderResource(m_visibleClustersBuffer).View(),
        builder.ShaderResource(m_visibleClustersCounterBuffer).View()};
    bindings.visibleTransforms = builder.ShaderResource(m_visibleClusterTransformIndicesBuffer).View();
    bindings.fullClusters = builder.UnorderedAccess(m_fullClusterOutputsBuffer).View();
    bindings.fullCounter = builder.UnorderedAccess(m_fullClusterCounterBuffer).View();
    bindings.ownedClusters = builder.UnorderedAccess(m_ownedClustersBuffer).View();
    bindings.ownedCounter = builder.UnorderedAccess(m_ownedClustersCounterBuffer).View();
    bindings.indirectArgs = builder.IndirectArguments(m_indirectArgsBuffer);
    bindings.telemetry = builder.UnorderedAccess(m_telemetryBuffer).View();
    if (m_ownershipBitsetBuffer) {
        bindings.ownershipBitset = builder.UnorderedAccess(m_ownershipBitsetBuffer).View();
        bindings.hasOwnershipBitset = true;
    }
    if (m_visibleClustersReadBaseCounterBuffer) {
        bindings.readBaseCounter = builder.ShaderResource(m_visibleClustersReadBaseCounterBuffer).View();
        bindings.hasReadBaseCounter = true;
    }
    bindings.fullCapacity = m_fullClusterOutputCapacity;
    bindings.ownedCapacity = m_ownedClusterCapacity;
    bindings.phase = m_phaseIndex;
    bindings.mode = static_cast<uint32_t>(m_classifyMode);
    m_pipelines.Clear();
    m_pipelines.Add(bindings.pipeline);
    return bindings;
}

void ReyesClassifyPass::Record(const ReyesClassifyBindings& bindings, org::PassRecordContext& recording) {
    org::modules::record::MiscConstants constants{};
    const auto srv = [&](const org::DeclaredViewToken& token) { return recording.Index(token); };
    const auto uav = [&](const org::DeclaredViewToken& token) { return recording.Index(token); };
    constants[CLOD_REYES_CLASSIFY_VISIBLE_CLUSTERS_READ_BASE_COUNTER_DESCRIPTOR_INDEX] = bindings.hasReadBaseCounter ? srv(bindings.readBaseCounter) : 0xFFFFFFFFu;
    constants[CLOD_REYES_CLASSIFY_VISIBLE_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = srv(bindings.visible);
    constants[CLOD_REYES_CLASSIFY_VISIBLE_CLUSTER_TRANSFORM_INDICES_DESCRIPTOR_INDEX] = srv(bindings.visibleTransforms);
    constants[CLOD_REYES_CLASSIFY_VISIBLE_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = srv(bindings.visibleCounter);
    constants[CLOD_REYES_CLASSIFY_FULL_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = uav(bindings.fullClusters);
    constants[CLOD_REYES_CLASSIFY_FULL_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = uav(bindings.fullCounter);
    constants[CLOD_REYES_CLASSIFY_FULL_CLUSTERS_CAPACITY] = bindings.fullCapacity;
    constants[CLOD_REYES_CLASSIFY_OWNED_CLUSTERS_BUFFER_DESCRIPTOR_INDEX] = uav(bindings.ownedClusters);
    constants[CLOD_REYES_CLASSIFY_OWNED_CLUSTERS_COUNTER_DESCRIPTOR_INDEX] = uav(bindings.ownedCounter);
    constants[CLOD_REYES_CLASSIFY_OWNED_CLUSTERS_CAPACITY] = bindings.ownedCapacity;
    constants[CLOD_REYES_CLASSIFY_TELEMETRY_DESCRIPTOR_INDEX] = uav(bindings.telemetry);
    constants[CLOD_REYES_CLASSIFY_PHASE_INDEX] = bindings.phase;
    constants[CLOD_REYES_CLASSIFY_OWNERSHIP_BITSET_DESCRIPTOR_INDEX] = bindings.hasOwnershipBitset ? uav(bindings.ownershipBitset) : 0xFFFFFFFFu;
    constants[CLOD_REYES_CLASSIFY_MODE] = bindings.mode;
    org::modules::record::DispatchComputeIndirect(recording, bindings.pipeline, constants, bindings.commandSignature,
        bindings.indirectArgs);
}

} // namespace org::clod
