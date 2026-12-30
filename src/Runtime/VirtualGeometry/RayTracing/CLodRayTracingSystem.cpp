#include "VirtualGeometry/RayTracing/CLodRayTracingSystem.h"

#include <algorithm>
#include <bit>
#include <format>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>

#include <spdlog/spdlog.h>
#include <BasicTelemetry/Tracy.h>

#include "ORGClusterLOD/CachePaths.h"
#include "ORGClusterLOD/CLodOpacityMicromapCache.h"
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include <ORGClusterLOD/Runtime/CLodCommon.h>
#include "Render/MemoryIntrospectionAPI.h"
#include "Render/PassBuilders.h"
#include "Render/RenderGraph/RenderGraph.h"
#include "Resources/Buffers/Buffer.h"
#include "Resources/ResourceGroup.h"
#include <ORGModuleServices/Modules/ResourceGroupResolver.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <Render/Runtime/IDescriptorService.h>
#include <ORGClusterLOD/Runtime/CLodGeometryStore.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>
#include <ORGClusterLOD/clodPageFormat.h>
#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>
#include <rhi_helpers.h>

namespace org::clod {

namespace {

constexpr uint32_t kMaxClusterTriangles = MS_MESHLET_SIZE;
constexpr uint32_t kMaxClusterVertices = MS_MESHLET_SIZE;
constexpr uint32_t kCountersBytes = CLOD_RT_COUNTER_WORDS * 4u;
static_assert(kCountersBytes % 8u == 0u, "the readback slice resolves 8-byte query data after the counters");
constexpr uint32_t kStatsBytes = CLOD_RT_STAT_WORDS * 4u;
constexpr uint32_t kCtrlBytes = CLOD_RT_CTRL_WORDS * 4u;
static_assert(kCtrlBytes % 8u == 0u, "the readback slice resolves 8-byte query data after the cache's control words");
constexpr uint32_t kUavClearDispatchWidth = 256u;
constexpr uint32_t kSceneTimers = 8u;
constexpr uint32_t kRequestBytes = 8u; // [run's row, the asking alpha-tested draw's material identity or zero]
constexpr uint32_t kOmmScratchAlignment = 256u;
constexpr uint32_t kOmmUploadAlignment = 256u;
constexpr uint32_t kReleaseBytes = CLOD_RT_OMM_RETIRE_WINDOW_MAX * 16u; // [slot, part + 1, group, content stamp] each.
constexpr uint32_t kOmmWantedBytes = 32u;
constexpr uint32_t kOmmRebuildBytes = 16u; // Each, and the list's header.
constexpr uint64_t kPageBytes = uint64_t(CLOD_RT_CACHE_PAGE_UNITS) * CLOD_RT_CACHE_UNIT_BYTES;
// The scene build's readback slice: counters, control words, timers, then micromap requests (the build budget's) and releases.
// The slabs of the CLAS pool: small enough that a part-filled one costs little, large enough that a burst needs few.
constexpr uint32_t kClasSlabBytes = 16u << 20u;
// The slabs of the BLAS cache: each size class has its own, so they are small. The classes from 16384 clusters on take runs.
constexpr uint32_t kBlasSlabBytes = 1u << 20u;
constexpr double kIdleSeconds = 60.0; // How long what nothing uses stays while there is memory. ORGCLOD_RT_IDLE_SECONDS.
constexpr uint32_t kIdleFramesEvery = 256u; // The frame rate is looked at this often.
constexpr uint32_t kOmmSlabBytes = 4u << 20u; // Of each micromap pool.
constexpr uint32_t kOmmSweepFrames = 512u; // Between two looks for micromaps nothing uses.
constexpr uint32_t kStressSlabBytes = 2u << 20u; // With ORGCLOD_RT_SLAB_VALIDATE=2
// The frames of builds the cache has room for ahead of demand: the GPU's counts come back after the frames in flight, a new slab
// is there by the frame after, and the GPU sees it in the one after that, when it may have taken a budget of its own already.
constexpr uint32_t kSlabRoomFrames = 3u; // Besides the frames in flight.
constexpr uint64_t kReadbackCtrl = kCountersBytes;
constexpr uint64_t kReadbackTimers = kReadbackCtrl + kCtrlBytes;
constexpr uint64_t kReadbackOmmWanted = kReadbackTimers + kSceneTimers * 8u;
// The visibility comparison's and pixel watch's own readback slices.
constexpr uint32_t kStatsSliceBytes = (kStatsBytes + 255u) & ~255u;
constexpr uint32_t kWatchSliceBytes = (CLOD_RT_WATCH_WORDS * 4u + 255u) & ~255u;
static_assert(CLOD_RT_OMM_INDEX_UNIT_BYTES == CLodCache::kOpacityMicromapIndexUnitBytes, "a baked group's index units are the pool's");
static_assert(sizeof(CLodCache::OpacityMicromapDesc) % 4u == 0u);

uint32_t OmmHash(uint32_t partPlusOne, uint32_t group, uint32_t stamp, uint32_t identity) noexcept {
    // rayTracingSceneBuild.hlsl's CLodRtOmmHash.
    uint32_t h = partPlusOne * 0x9E3779B1u;
    h = (h ^ (h >> 15u) ^ group) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u) ^ stamp) * 0xC2B2AE35u;
    h = (h ^ (h >> 16u) ^ identity) * 0x9E3779B1u;
    return (h ^ (h >> 15u)) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u);
}

constexpr uint64_t AlignUp(uint64_t value, uint64_t alignment) noexcept {
    return alignment == 0u ? value : ((value + alignment - 1u) & ~(alignment - 1u));
}

constexpr uint32_t Low(uint64_t value) noexcept { return static_cast<uint32_t>(value); }
constexpr uint32_t High(uint64_t value) noexcept { return static_cast<uint32_t>(value >> 32u); }

// Between dispatches of one pass that write and read the same buffers.
void GlobalUavBarrier(rhi::CommandList& commands) {
    rhi::GlobalBarrier barrier{
        .beforeSync = rhi::ResourceSyncState::All,
        .afterSync = rhi::ResourceSyncState::All,
        .beforeAccess = rhi::ResourceAccessType::UnorderedAccess,
        .afterAccess = rhi::ResourceAccessType::UnorderedAccess,
    };
    rhi::BarrierBatch batch{};
    batch.globals = { &barrier, 1u };
    commands.Barriers(batch);
}

// A buffer's use within a pass. The graph puts a buffer in the state its pass declares it in (Uav, BuildInput,
// BuildOutput, AsBuild, AsRead, CopyDest); the pass moves it between these, and back, or declares where it leaves it.
struct Use {
    rhi::ResourceAccessType access;
    rhi::ResourceSyncState sync;
};
constexpr Use kUav{ rhi::ResourceAccessType::UnorderedAccess, rhi::ResourceSyncState::AllShading };
constexpr Use kBuildInput{ rhi::ResourceAccessType::ShaderResource, org::kAccelerationStructureBuildStageSync };
constexpr Use kBuildOutput{ rhi::ResourceAccessType::UnorderedAccess, org::kAccelerationStructureBuildStageSync };
constexpr Use kAsWritten{ rhi::ResourceAccessType::RaytracingAccelerationStructureWrite, rhi::ResourceSyncState::BuildRaytracingAccelerationStructure };
constexpr Use kAsRead{ rhi::ResourceAccessType::RaytracingAccelerationStructureRead, rhi::ResourceSyncState::BuildRaytracingAccelerationStructure };
constexpr Use kCopySource{ rhi::ResourceAccessType::CopySource, rhi::ResourceSyncState::Copy };
constexpr Use kCopyDest{ rhi::ResourceAccessType::CopyDest, rhi::ResourceSyncState::Copy };

void Transition(rhi::CommandList& commands, std::initializer_list<rhi::ResourceHandle> buffers, Use before, Use after) {
    std::vector<rhi::BufferBarrier> barriers;
    barriers.reserve(buffers.size());
    for (const rhi::ResourceHandle buffer : buffers) {
        rhi::BufferBarrier barrier{};
        barrier.buffer = buffer;
        barrier.beforeSync = before.sync;
        barrier.beforeAccess = before.access;
        barrier.afterSync = after.sync;
        barrier.afterAccess = after.access;
        barriers.push_back(barrier);
    }
    rhi::BarrierBatch batch{};
    batch.buffers = { barriers.data(), static_cast<uint32_t>(barriers.size()) };
    commands.Barriers(batch);
}

// States a pass leaves a buffer in, for its internal transition declarations.
const org::ResourceState kLeftAsBuildInput = org::kAccelerationStructureBuildInputState;
const org::ResourceState kLeftAsCopySource{ rhi::ResourceAccessType::CopySource, rhi::AccessToLayout(rhi::ResourceAccessType::CopySource, true),
    rhi::RenderSyncFromAccess(rhi::ResourceAccessType::CopySource) };

constexpr rhi::ResourceFlags AsStorageFlags() noexcept {
    return static_cast<rhi::ResourceFlags>(rhi::RF_AllowUnorderedAccess | rhi::RF_RaytracingAccelerationStructure);
}

} // namespace

CLodRayTracingSystem::CLodRayTracingSystem() {
    const auto read = [](const char* name) -> unsigned long long {
        char* value = nullptr;
        size_t length = 0;
        unsigned long long result = 0;
        if (_dupenv_s(&value, &length, name) == 0 && value) result = std::strtoull(value, nullptr, 10);
        std::free(value);
        return result;
    };
    if (const auto clusters = read("ORGCLOD_RT_MAX_LIST_CLUSTERS"))
        m_limits.maxClustersInBvh = static_cast<uint32_t>(std::min<unsigned long long>(clusters, 1ull << 24));
    if (const auto references = read("ORGCLOD_RT_MAX_CLUSTER_REFERENCES"))
        m_limits.maxClusterReferences = static_cast<uint32_t>(std::clamp<unsigned long long>(references, 1ull << 16, 1ull << 24));
    if (const auto instances = read("ORGCLOD_RT_MAX_INSTANCES"))
        m_limits.maxInstances = static_cast<uint32_t>(std::min<unsigned long long>(instances, 1ull << 24));
    if (const auto mib = read("ORGCLOD_RT_CLAS_POOL_MB")) m_limits.clasPoolBytes = std::min<unsigned long long>(mib, 1ull << 16) << 20u;
    m_idleSeconds = kIdleSeconds;
    if (const auto idle = read("ORGCLOD_RT_IDLE_SECONDS")) m_idleSeconds = double(idle);
    if (const auto mib = read("ORGCLOD_RT_OMM_POOL_MB")) {
        const uint64_t defaultBytes = m_limits.ommArrayPoolBytes;
        m_limits.ommArrayPoolBytes = std::clamp<unsigned long long>(mib, 1ull, 4096ull) << 20u;
        m_limits.ommIndexUnits = static_cast<uint32_t>(std::max<uint64_t>(1024u, uint64_t(m_limits.ommIndexUnits) * m_limits.ommArrayPoolBytes / defaultBytes));
    }
    if (const auto budget = read("ORGCLOD_RT_BUILD_BUDGET"))
        m_limits.clusterBuildBudget = static_cast<uint32_t>(std::clamp<unsigned long long>(budget, CLOD_RT_CACHE_MAX_RUN_CLUSTERS, 1ull << 15));
    if (const auto budget = read("ORGCLOD_RT_TRANSIENT_BUDGET"))
        m_limits.transientBuildBudget = static_cast<uint32_t>(std::clamp<unsigned long long>(budget, CLOD_RT_CACHE_MAX_RUN_CLUSTERS, 1ull << 15));
    char* csvPath = nullptr;
    size_t csvLength = 0;
    if (_dupenv_s(&csvPath, &csvLength, "ORGCLOD_RT_FRAME_CSV") == 0 && csvPath && csvPath[0] != '\0') {
        std::FILE* file = nullptr;
        if (fopen_s(&file, csvPath, "w") == 0 && file) {
            m_frameCsv.reset(file);
            std::fputs("ms,frame,instances,coarse,clusters,requests,persistent,transient,transient_clusters,refused,evicted,stale,"
                "admitted,not_built,discarded,discarded_clusters,missing,cached_groups,cached_pages,free_pages,builds,"
                "ms_count,ms_cache,ms_allocate,ms_place,ms_blas,ms_instances,ms_tlas,"
                "watch_bright,watch_bad_material,watch_resolve_failed,watch_primary_ended,watch_max_luminance,watch_non_finite,"
                "clas_mapped_mb,clas_idle_mb,pages_taken,drained\n", file);
            m_frameCsvStartTicks = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        }
        else {
            spdlog::warn("CLod RT: could not open ORGCLOD_RT_FRAME_CSV '{}'", csvPath);
        }
    }
    std::free(csvPath);

    if (const char* watch = std::getenv("ORGCLOD_RT_PIXEL_WATCH"); watch && watch[0] != '\0') {
        m_watchBright = std::strtof(watch, nullptr);
        if (!(m_watchBright > 0.0f)) m_watchBright = 0.0f;
    }
    char* watchCsvPath = nullptr;
    size_t watchCsvLength = 0;
    if (m_watchBright > 0.0f && _dupenv_s(&watchCsvPath, &watchCsvLength, "ORGCLOD_RT_PIXEL_WATCH_CSV") == 0 && watchCsvPath && watchCsvPath[0] != '\0') {
        std::FILE* file = nullptr;
        if (fopen_s(&file, watchCsvPath, "w") == 0 && file) {
            m_watchCsv.reset(file);
            // Words as the GPU wrote them (see pathTracingWatch.hlsli); a, b and c are floats or uints by kind.
            std::fputs("frame,kind,bounce,flags,x,y,instance_id,instance_index,cluster,primitive,misc,a0,a1,a2,b0,b1,b2,c0,c1,c2\n", file);
        }
    }
    std::free(watchCsvPath);
}

CLodRayTracingSystem::~CLodRayTracingSystem() {
    Shutdown();
}

void CLodRayTracingSystem::Shutdown() {
    if (m_ommScope) m_ommScope->CancelAndWait();
}

bool CLodRayTracingSystem::EnsureOmmPools() {
    if (m_ommPoolsReady || m_ommPoolsFailed) return m_ommPoolsReady;
    using org::services::memory::SlabRanges;
    const auto make = [&](std::unique_ptr<SlabRanges>& slabs, GraphBuffer& pool, const char* name, uint64_t limit, org::SlabUse use, uint32_t unitBytes) {
        org::services::memory::SlabPool::Desc desc{};
        desc.buffer = { .name = name, .limitBytes = AlignUp(std::max<uint64_t>(limit, kOmmSlabBytes), kOmmSlabBytes), .slabBytes = kOmmSlabBytes, .use = use };
        if (const char* keep = std::getenv("ORGCLOD_RT_SLAB_KEEP"); keep && keep[0] == '1') desc.settleTicks = ~0u;
        if (m_slabStress) desc.settleTicks = 10u;
        slabs = std::make_unique<SlabRanges>(desc, unitBytes);
        pool.buffer = slabs->Buffer().Resource();
        pool.bytes = desc.buffer.limitBytes;
        pool.address = m_device.GetBufferDeviceAddress({ pool.Handle(), 0u });
        org::memory::SetResourceUsageHint(*pool.buffer, "Cluster LOD ray tracing");
    };
    try {
        make(m_ommArraySlabs, m_ommArrayPool, "CLod RT micromap arrays", m_limits.ommArrayPoolBytes, org::SlabUse::AccelerationStructure, CLOD_RT_OMM_ARRAY_ALIGNMENT);
        make(m_ommIndexSlabs, m_ommIndexPool, "CLod RT micromap indices", uint64_t(m_limits.ommIndexUnits) * CLOD_RT_OMM_INDEX_UNIT_BYTES,
            org::SlabUse::Buffer, CLOD_RT_OMM_INDEX_UNIT_BYTES);
    }
    catch (const std::exception& error) {
        m_ommPoolsFailed = true;
        spdlog::warn("CLod RT: could not make the micromap pools ({}); alpha tests stay in any-hit", error.what());
        return false;
    }
    // The passes that use them declare these groups, so the graph picks them up when it next lowers.
    m_ommArrays->AddResource(m_ommArrayPool.buffer);
    m_ommIndices->AddResource(m_ommIndexPool.buffer);
    m_ommPoolsReady = true;
    spdlog::info("CLod RT: micromap pools made on first use, at most {} MiB of arrays, {} MiB of indices",
        m_ommArrayPool.bytes >> 20u, m_ommIndexPool.bytes >> 20u);
    return true;
}

rhi::ResourceHandle CLodRayTracingSystem::GraphBuffer::Handle() const {
    return buffer->GetAPIResource().GetHandle();
}

bool CLodRayTracingSystem::CreateBuffer(GraphBuffer& out, uint64_t bytes, rhi::HeapType heap, rhi::ResourceFlags flags, const char* name, View view, uint32_t stride,
    bool highPriority) {
    const bool unorderedAccess = (static_cast<uint32_t>(flags) & rhi::RF_AllowUnorderedAccess) != 0u;
    std::shared_ptr<org::Buffer> buffer;
    if (view == View::Structured) {
        buffer = org::Buffer::CreateUnmaterializedStructuredBuffer(rhi::ContentLifetime::Persistent, static_cast<uint32_t>(bytes / stride), stride, unorderedAccess, false, false, heap);
    }
    else if (view == View::Raw) {
        buffer = CreateAliasedUnmaterializedRawBuffer(bytes, unorderedAccess, false, false);
    }
    else {
        buffer = org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Persistent, heap, bytes, unorderedAccess);
    }
    // Persistent: the GPU keeps addresses into these, and their contents carry over between frames.
    buffer->SetAllowAlias(false);
    buffer->SetAccelerationStructureStorage((static_cast<uint32_t>(flags) & rhi::RF_RaytracingAccelerationStructure) != 0u);
    buffer->SetName(name);
    org::memory::SetResourceUsageHint(*buffer, "Cluster LOD ray tracing");
    if (highPriority) buffer->SetResidencyPriority(rhi::ResidencyPriorityHigh);
    try {
        buffer->Materialize();
    }
    catch (const std::exception& error) {
        spdlog::error("CLod RT: failed to allocate '{}' ({} MiB): {}", name, bytes >> 20u, error.what());
        return false;
    }
    out.buffer = std::move(buffer);
    out.bytes = bytes;
    out.stride = view == View::Structured ? stride : 0u;
    out.address = m_device.GetBufferDeviceAddress({ out.Handle(), 0u });
    m_stats.totalMemoryBytes += bytes;
    m_allocations.emplace_back(name, bytes, heap);
    if (heap == rhi::HeapType::Upload || heap == rhi::HeapType::Readback) {
        void* mapped = nullptr;
        out.buffer->GetAPIResource().Map(&mapped, 0u, bytes);
        out.mapped = static_cast<uint8_t*>(mapped);
    }
    if (view != View::None) {
        out.srv = out.buffer->GetSRVInfo(0).slot.index;
        if (unorderedAccess) out.uav = out.buffer->GetUAVShaderVisibleInfo(0).slot.index;
    }
    return true;
}

bool CLodRayTracingSystem::EnsureInitialized(rhi::Device device, const RayTracingFeatureInfo& features) {
    if (m_stats.initialized) return true;
    if (!device || !features.clusterAccelerationStructure || !features.rayQuery) return false;
    m_device = device;
    m_framesInFlight = org::clod::CLodFramesInFlight();
    m_sliceHasReadback.assign(m_framesInFlight, 0u);
    m_sliceHasStats.assign(m_framesInFlight, 0u);
    m_sliceHasWatch.assign(m_framesInFlight, 0u);
    const bool dxr2 = features.backendTier == RayTracingBackendTier::DXR_2_0;
    m_ommEnabled = m_ommRequested && features.opacityMicromap && dxr2;
    if (m_ommRequested && !m_ommEnabled) {
        spdlog::warn("CLod RT: opacity micromaps requested, but this device has none; alpha tests stay in any-hit");
    }
    m_stats.ommEnabled = m_ommEnabled;
    {
        char* value = nullptr;
        size_t length = 0;
        // Opt-in: on Zorah with a moving camera the classic TLAS builds in 0.16 ms against 0.30 ms and traces faster (the
        // stochastic sample pass 2.08 ms against 2.65 ms): partitions are grid cells of instance origins, and the meshes
        // reach far past their cells, so the partitions overlap (4 m cells: 11.6 ms).
        const bool wantPartitioned = _dupenv_s(&value, &length, "ORGCLOD_RT_PARTITIONED_TLAS") == 0 && value && value[0] == '1';
        std::free(value);
        m_partitionedTlas = features.partitionedAccelerationStructure && features.gpuRtasOperations && wantPartitioned;
        const auto readEnv = [](const char* key) -> std::string {
            char* text = nullptr;
            size_t size = 0;
            std::string result;
            if (_dupenv_s(&text, &size, key) == 0 && text) result = text;
            std::free(text);
            return result;
        };
        if (const std::string v = readEnv("ORGCLOD_RT_PTLAS_PARTITIONS"); !v.empty())
            m_ptlasPartitions = std::bit_ceil(std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)), 16u, 1u << 20));
        if (const std::string v = readEnv("ORGCLOD_RT_PTLAS_PARTITION_INSTANCES"); !v.empty())
            m_ptlasPartitionCapacity = std::clamp<uint32_t>(static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)), 1u, 65535u);
        if (const std::string v = readEnv("ORGCLOD_RT_PTLAS_CELL"); !v.empty()) {
            const float cell = std::strtof(v.c_str(), nullptr);
            if (cell > 0.0f) m_ptlasCellSize = cell;
        }
    }
    m_clusterInfoStride = dxr2
        ? sizeof(rhi::PackedDxr2ClusterBuildTriangleInfo)
        : sizeof(rhi::PackedRayTracingClusterBuildTriangleInfo);
    const uint32_t budget = m_limits.clusterBuildBudget;

    // The build arena: an implicit-destination build of a frame's budget, at the largest a cluster can be. A transient
    // arena holds the transient budget the same way, plus a unit of rounding per cluster, as it is placed by real size.
    const auto clasPrebuild = [&](uint32_t clusters, rhi::RayTracingRtasPrebuildInfo& prebuild) {
        rhi::RayTracingClusterTriangleInputsDesc buildBatch{};
        buildBatch.vertexFormat = rhi::RayTracingClusterVertexFormat::Float32x3;
        buildBatch.indexFormat = rhi::RayTracingClusterIndexFormat::Uint8;
        buildBatch.maxClusterTriangleCount = kMaxClusterTriangles;
        buildBatch.maxClusterVertexCount = kMaxClusterVertices;
        buildBatch.maxTotalTriangleCount = kMaxClusterTriangles * clusters;
        buildBatch.maxTotalVertexCount = kMaxClusterVertices * clusters;
        if (m_ommEnabled) {
            buildBatch.opacityMicromapIndexFormat = rhi::RayTracingClusterIndexFormat::Uint32;
            buildBatch.maxOpacityMicromapIndicesPerCluster = kMaxClusterTriangles;
        }
        rhi::RayTracingRtasOperationInputs clasInputs{};
        clasInputs.allowOpacityMicromaps = m_ommEnabled;
        clasInputs.operationType = rhi::RayTracingRtasOperationType::BuildTriangleCluster;
        clasInputs.operationMode = rhi::RayTracingRtasOperationMode::ImplicitDestinations;
        clasInputs.flags = rhi::RTASBuild_PreferFastTrace;
        clasInputs.maxAccelerationStructureCount = clusters;
        clasInputs.triangleClusters = &buildBatch;
        return rhi::IsOk(device.GetRayTracingAccelerationStructureOperationPrebuildInfo(clasInputs, prebuild));
    };
    rhi::RayTracingRtasPrebuildInfo buildPrebuild{};
    rhi::RayTracingRtasPrebuildInfo transientPrebuild{};
    if (!clasPrebuild(budget, buildPrebuild) || !clasPrebuild(m_limits.transientBuildBudget, transientPrebuild)) return false;
    m_arenaBytes = buildPrebuild.resultDataMaxSizeInBytes;
    m_transientSliceBytes = AlignUp(transientPrebuild.resultDataMaxSizeInBytes + uint64_t(m_limits.transientBuildBudget) * CLOD_RT_CACHE_UNIT_BYTES, kPageBytes);

    rhi::RayTracingClusterMovesDesc moves{};
    moves.type = rhi::RayTracingClusterAccelerationStructureType::TriangleCluster;
    moves.noMoveOverlap = true;
    moves.maxMovedBytes = m_arenaBytes;
    rhi::RayTracingRtasOperationInputs moveInputs{};
    moveInputs.operationType = rhi::RayTracingRtasOperationType::MoveObjects;
    moveInputs.operationMode = rhi::RayTracingRtasOperationMode::ExplicitDestinations;
    moveInputs.maxAccelerationStructureCount = budget;
    moveInputs.moveObjects = &moves;
    moveInputs.allowOpacityMicromaps = m_ommEnabled;
    rhi::RayTracingRtasPrebuildInfo movePrebuild{};
    if (!rhi::IsOk(device.GetRayTracingAccelerationStructureOperationPrebuildInfo(moveInputs, movePrebuild))) return false;

    rhi::RayTracingClusterBottomLevelInputsDesc blasBatch{ m_limits.maxClusterReferences, m_limits.maxClustersPerInstance };
    rhi::RayTracingRtasOperationInputs blasInputs{};
    blasInputs.operationType = rhi::RayTracingRtasOperationType::BuildClustersBottomLevel;
    blasInputs.flags = rhi::RTASBuild_PreferFastBuild;
    blasInputs.maxAccelerationStructureCount = m_limits.maxBlases;
    blasInputs.clustersBottomLevel = &blasBatch;
    blasInputs.allowOpacityMicromaps = m_ommEnabled;
    rhi::RayTracingRtasPrebuildInfo blasPrebuild{};
    if (!rhi::IsOk(device.GetRayTracingAccelerationStructureOperationPrebuildInfo(blasInputs, blasPrebuild))) return false;
    m_stats.blasResultBytes = blasPrebuild.resultDataMaxSizeInBytes;


    // Pages, CLAS ID chunks and entries; after the cached IDs, a region of IDs per transient arena.
    m_protectedFrames = std::min<uint32_t>(std::max(m_limits.protectedFrames, m_framesInFlight), CLOD_RT_CACHE_HISTORY - 1u);
    if (m_limits.clasPoolBytes == 0u) {
        rhi::VideoMemoryInfo memory{};
        const uint64_t budget = rhi::IsOk(device.QueryVideoMemoryInfo(0u, rhi::MemorySegmentGroup::Local, memory)) ? memory.budgetBytes : 0u;
        m_limits.clasPoolBytes = AlignUp(std::clamp<uint64_t>(budget / 6u, 768ull << 20u, 2048ull << 20u), 1ull << 20u);
    }
    m_chunkCount = m_limits.maxClasSlots / CLOD_RT_CACHE_CHUNK_IDS;
    m_transientSlices = m_protectedFrames + 1u;
    // The transient arenas, then the cache's pages. The arenas' slabs are always there, and what they leave of the last holds pages.
    const uint64_t transientBytes = uint64_t(m_transientSlices) * m_transientSliceBytes;
    if (const char* validate = std::getenv("ORGCLOD_RT_SLAB_VALIDATE")) {
        m_slabValidation = validate[0] == '1' || validate[0] == '2';
        m_slabStress = validate[0] == '2';
    }
    uint32_t slabBytes = m_slabStress ? kStressSlabBytes : kClasSlabBytes; // Small ones drain more often.
    if (m_slabStress) m_limits.clasPoolBytes = std::min<uint64_t>(m_limits.clasPoolBytes, 128ull * kStressSlabBytes);
    while ((transientBytes + m_limits.clasPoolBytes) / slabBytes + 2u > CLOD_RT_SLABS_MAX) slabBytes *= 2u;
    const uint64_t poolBytes = AlignUp(transientBytes + std::max<uint64_t>(m_limits.clasPoolBytes, slabBytes), slabBytes);
    m_firstCachePage = static_cast<uint32_t>(transientBytes / kPageBytes);
    m_pageCount = static_cast<uint32_t>(poolBytes / kPageBytes);
    const uint64_t clasIds = uint64_t(m_chunkCount) * CLOD_RT_CACHE_CHUNK_IDS + uint64_t(m_transientSlices) * budget;
    if (clasIds >= (1ull << CLOD_RT_VIS_KEY_SLOT_BITS) || m_limits.maxDrawRecords > (1u << CLOD_RT_VIS_KEY_DRAW_BITS)) {
        spdlog::error("CLod RT: {} CLAS IDs and {} draw records do not fit CLOD_RT_VIS_KEY; ray tracing stays off", clasIds, m_limits.maxDrawRecords);
        return false;
    }

    const rhi::ResourceFlags uavFlag = rhi::RF_AllowUnorderedAccess;
    constexpr rhi::HeapType local = rhi::HeapType::DeviceLocal;
    m_stats.totalMemoryBytes = 0u;
    m_allocations.clear();
    m_ommArrays = std::make_shared<org::ResourceGroup>("CLod RT micromap arrays");
    m_ommIndices = std::make_shared<org::ResourceGroup>("CLod RT micromap indices");
    bool ok = true;
    m_stats.clasPoolBytes = m_limits.clasPoolBytes;
    try {
        org::services::memory::SlabPool::Desc slabs{};
        slabs.buffer = { .name = "CLod RT CLAS pages and transient arenas", .limitBytes = poolBytes, .slabBytes = slabBytes,
            .use = org::SlabUse::AccelerationStructure, .residencyPriority = rhi::ResidencyPriorityHigh };
        slabs.groups = { { 1u, slabBytes / kPageBytes } };
        slabs.quietTicks = m_protectedFrames + 1u;
        // Building a run again costs little of an idle frame's budget, so a slab up to half full is worth emptying.
        slabs.drainBelow = 0.5f;
        // Diagnostic: memory only comes, as a first run of a new cache should.
        if (const char* keep = std::getenv("ORGCLOD_RT_SLAB_KEEP"); keep && keep[0] == '1') slabs.settleTicks = ~0u;
        if (m_slabStress) {
            slabs.settleTicks = 10u;
            slabs.drainBelow = 1.0f;
        }
        m_clasSlabs = std::make_unique<org::services::memory::SlabPool>(slabs);
    }
    catch (const std::exception& error) {
        spdlog::error("CLod RT: no CLAS pool: {}", error.what());
        return false;
    }
    m_clasPool.buffer = m_clasSlabs->Buffer().Resource();
    m_clasPool.bytes = poolBytes;
    m_clasPool.address = m_device.GetBufferDeviceAddress({ m_clasPool.Handle(), 0u });
    org::memory::SetResourceUsageHint(*m_clasPool.buffer, "Cluster LOD ray tracing");
    m_clasSlabs->Keep(static_cast<uint32_t>((transientBytes + slabBytes - 1u) / slabBytes));
    ok = ok && CreateBuffer(m_slabTable, sizeof(m_slabWords), local, uavFlag, "CLod RT slab table", View::Raw);
    ok = ok && CreateBuffer(m_slabUpload, uint64_t(m_framesInFlight) * sizeof(m_slabWords), rhi::HeapType::Upload, {}, "CLod RT slab table upload");
    ok = ok && CreateBuffer(m_clasInfo, clasIds * 16u, local, uavFlag, "CLod RT CLAS info", View::Structured, 16u, true);
    ok = ok && CreateBuffer(m_clasAddresses, clasIds * 8u, local, uavFlag, "CLod RT CLAS addresses", View::Structured, 8u, true);
    ok = ok && CreateBuffer(m_slotOmmKeys, clasIds * 4u, local, uavFlag, "CLod RT CLAS micromap keys", View::Structured, 4u, true);
    ok = ok && CreateBuffer(m_runRows, 2ull * CLOD_RT_RUN_ROWS * CLOD_RT_RUN_ROW_BYTES, local, uavFlag, "CLod RT runs", View::Raw, 0u, true);
    ok = ok && CreateBuffer(m_clusterRows, uint64_t(m_limits.maxClustersInBvh) * 4u, local, uavFlag, "CLod RT listed clusters' runs", View::Structured, 4u, true);
    ok = ok && CreateBuffer(m_cacheCtrl, kCtrlBytes, local, uavFlag, "CLod RT cache control", View::Raw);
    ok = ok && CreateBuffer(m_cacheEntries, uint64_t(m_limits.maxEntries) * CLOD_RT_CACHE_ENTRY_BYTES, local, uavFlag, "CLod RT cache entries", View::Raw);
    ok = ok && CreateBuffer(m_pageNext, uint64_t(m_pageCount) * 4u, local, uavFlag, "CLod RT cache page chains", View::Structured, 4u);
    ok = ok && CreateBuffer(m_pageRefs, uint64_t(m_pageCount) * 4u, local, uavFlag, "CLod RT cache page users", View::Structured, 4u);
    ok = ok && CreateBuffer(m_cacheQueues, (uint64_t(m_pageCount) + m_chunkCount + m_limits.maxEntries) * 4u, local, uavFlag, "CLod RT cache free queues", View::Raw);
    ok = ok && CreateBuffer(m_cacheRanges, uint64_t(budget) * CLOD_RT_CACHE_RANGE_BYTES, local, uavFlag, "CLod RT cache ranges", View::Raw);
    ok = ok && CreateBuffer(m_cachePending, uint64_t(budget) * 4u, local, uavFlag, "CLod RT cache pending clusters", View::Structured, 4u);
    ok = ok && CreateBuffer(m_buildArgs, uint64_t(budget) * m_clusterInfoStride, local, uavFlag, "CLod RT CLAS build args", View::Structured, m_clusterInfoStride);
    const auto makeScratch = [&](uint64_t bytes, const char* name) {
        auto buffer = CreateAliasedUnmaterializedRawBuffer(AlignUp(std::max<uint64_t>(bytes, 256u), 256u), true);
        buffer->SetName(name);
        org::memory::SetResourceUsageHint(*buffer, "Cluster LOD ray tracing scratch");
        return buffer;
    };
    m_buildScratch = makeScratch(std::max(buildPrebuild.scratchDataSizeInBytes, movePrebuild.scratchDataSizeInBytes), "CLod RT CLAS scratch");
    m_buildArena = org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, AlignUp(m_arenaBytes, 256u), true);
    m_buildArena->SetAccelerationStructureStorage(true);
    m_buildArena->SetAllowAlias(true);
    m_buildArena->SetName("CLod RT CLAS build arena");
    org::memory::SetResourceUsageHint(*m_buildArena, "Cluster LOD ray tracing scratch");
    ok = ok && CreateBuffer(m_arenaAddresses, uint64_t(budget) * 8u, local, uavFlag, "CLod RT arena addresses", View::Structured, 8u);
    ok = ok && CreateBuffer(m_arenaSizes, uint64_t(budget) * 8u, local, uavFlag, "CLod RT arena sizes", View::Raw);
    ok = ok && CreateBuffer(m_moveArgs, uint64_t(budget) * 8u, local, uavFlag, "CLod RT move args", View::Structured, 8u);
    ok = ok && CreateBuffer(m_moveDestinations, uint64_t(budget) * 8u, local, uavFlag, "CLod RT move destinations", View::Structured, 8u);
    ok = ok && CreateBuffer(m_packScratch, uint64_t(budget) * 8u, local, uavFlag, "CLod RT cache pack scratch", View::Structured, 4u);
    ok = ok && CreateBuffer(m_slabAddresses, uint64_t(PagePool::kMaxBuffers) * 8u, rhi::HeapType::Upload, {}, "CLod RT slab addresses", View::Structured, 8u);
    ok = ok && CreateBuffer(m_requests, uint64_t(m_limits.requestCapacity) * kRequestBytes, local, uavFlag, "CLod RT CLAS requests", View::Structured, kRequestBytes);
    ok = ok && CreateBuffer(m_demand, CLOD_RT_DEMAND_BYTES, local, uavFlag, "CLod RT CLAS demand", View::Raw);
    ok = ok && CreateBuffer(m_blasOmmKeys, uint64_t(m_limits.maxBlases) * 4u, local, uavFlag, "CLod RT BLAS micromap keys", View::Structured, 4u, true);
    // The entries (16 B per key), then the placement table's owners (8 B per placement slot, rayTracingSceneBuild.hlsl
    // CLodRtInstanceKey).
    ok = ok && CreateBuffer(m_drawTable, (uint64_t(m_limits.maxDrawRecords) + m_limits.maxPlacements) * 16u + uint64_t(m_limits.maxPlacements) * 8u,
        local, uavFlag, "CLod RT draw table", View::Raw, 0u, true);
    ok = ok && CreateBuffer(m_instanceBlas, uint64_t(m_limits.maxInstances) * 4u, local, uavFlag, "CLod RT instance BLAS index", View::Structured, 4u, true);
    ok = ok && CreateBuffer(m_shareTable, uint64_t(m_limits.blasShareEntries) * 16u, local, uavFlag, "CLod RT BLAS sharing", View::Raw, 0u, true);
    ok = ok && CreateBuffer(m_instanceList, uint64_t(m_limits.maxInstances) * 4u, local, uavFlag, "CLod RT instance list", View::Structured, 4u, true);
    ok = ok && CreateBuffer(m_instanceRows, uint64_t(m_limits.maxInstances) * 16u, local, uavFlag, "CLod RT instance rows", View::Structured, 16u, true);
    ok = ok && CreateBuffer(m_coarseCut, CLOD_RT_COARSE_BUFFER_BYTES, local, uavFlag, "CLod RT coarse cut", View::Raw);
    ok = ok && CreateBuffer(m_counters, kCountersBytes, local, uavFlag, "CLod RT counters", View::Raw, 0u, true);
    ok = ok && CreateBuffer(m_blasArgs, uint64_t(m_limits.maxBlases) * sizeof(rhi::PackedRayTracingClusterBuildBottomLevelInfo), local, uavFlag, "CLod RT BLAS args", View::Structured, sizeof(rhi::PackedRayTracingClusterBuildBottomLevelInfo), true);
    ok = ok && CreateBuffer(m_blasAddressArray, uint64_t(m_limits.maxClusterReferences) * 8u, local, uavFlag, "CLod RT BLAS CLAS references", View::Structured, 8u, true);
    m_blasResult = org::Buffer::CreateSharedUnmaterialized(rhi::ContentLifetime::Transient, rhi::HeapType::DeviceLocal, AlignUp(blasPrebuild.resultDataMaxSizeInBytes, 256u), true);
    m_blasResult->SetAccelerationStructureStorage(true);
    m_blasResult->SetAllowAlias(true);
    m_blasResult->SetName("CLod RT BLAS data");
    org::memory::SetResourceUsageHint(*m_blasResult, "Cluster LOD ray tracing");
    // ---- The BLAS cache's size classes: a block holds the largest BLAS of its class, as an explicit-destination build of
    // one BLAS of that many clusters sizes it. The classes share the pool, each taking slabs as it needs them.
    {
        char* text = nullptr;
        size_t size = 0;
        if (_dupenv_s(&text, &size, "ORGCLOD_RT_BLAS_CACHE_MB") == 0 && text && text[0] != '\0') m_bcPoolBytes = std::strtoull(text, nullptr, 10) << 20u;
        std::free(text);
        text = nullptr;
        if (_dupenv_s(&text, &size, "ORGCLOD_RT_BLAS_CACHE_KEEP") == 0 && text && text[0] != '\0') m_bcKeepFrames = std::max(2u, static_cast<uint32_t>(std::strtoul(text, nullptr, 10)));
        std::free(text);
    }
    uint64_t explicitScratchBytes = 0u;
    m_bcEnabled = m_bcPoolBytes != 0u;
    if (m_bcEnabled) {
        const uint32_t classes = static_cast<uint32_t>(m_bcClassBytes.size());
        const uint32_t blasSlabBytes = std::max(kBlasSlabBytes, std::bit_ceil(static_cast<uint32_t>((m_bcPoolBytes + CLOD_RT_SLABS_MAX - 1u) / CLOD_RT_SLABS_MAX)));
        org::services::memory::SlabPool::Desc slabs{};
        for (uint32_t c = 0; c < classes; ++c) {
            const uint32_t clusters = 1u << c;
            rhi::RayTracingClusterBottomLevelInputsDesc one{ clusters, clusters };
            rhi::RayTracingRtasOperationInputs oneInputs = blasInputs;
            oneInputs.operationMode = rhi::RayTracingRtasOperationMode::ExplicitDestinations;
            oneInputs.maxAccelerationStructureCount = 1u;
            oneInputs.clustersBottomLevel = &one;
            rhi::RayTracingRtasPrebuildInfo onePrebuild{};
            if (!rhi::IsOk(device.GetRayTracingAccelerationStructureOperationPrebuildInfo(oneInputs, onePrebuild)) || onePrebuild.resultDataMaxSizeInBytes == 0u) {
                m_bcEnabled = false;
                break;
            }
            m_bcClassBytes[c] = AlignUp(onePrebuild.resultDataMaxSizeInBytes, 256u);
            const uint32_t run = static_cast<uint32_t>((m_bcClassBytes[c] + blasSlabBytes - 1u) / blasSlabBytes);
            m_bcClassBlocks[c] = static_cast<uint32_t>(std::min<uint64_t>(uint64_t(run) * blasSlabBytes / m_bcClassBytes[c], CLOD_RT_BC_SLAB_BLOCK_WORDS * 32u));
            slabs.groups.push_back({ run, m_bcClassBlocks[c] });
        }
        if (m_bcEnabled) {
            rhi::RayTracingRtasOperationInputs explicitInputs = blasInputs;
            explicitInputs.operationMode = rhi::RayTracingRtasOperationMode::ExplicitDestinations;
            rhi::RayTracingRtasPrebuildInfo explicitPrebuild{};
            if (!rhi::IsOk(device.GetRayTracingAccelerationStructureOperationPrebuildInfo(explicitInputs, explicitPrebuild))) return false;
            explicitScratchBytes = explicitPrebuild.scratchDataSizeInBytes;
            slabs.buffer = { .name = "CLod RT BLAS cache", .limitBytes = AlignUp(m_bcPoolBytes, blasSlabBytes), .slabBytes = blasSlabBytes,
                .use = org::SlabUse::AccelerationStructure, .residencyPriority = rhi::ResidencyPriorityHigh };
            slabs.quietTicks = m_protectedFrames + 1u;
            slabs.reopens = false; // Its BLASes are gone from the table the frame after it closed.
            if (const char* keep = std::getenv("ORGCLOD_RT_SLAB_KEEP"); keep && keep[0] == '1') slabs.settleTicks = ~0u;
            if (m_slabStress) {
                slabs.settleTicks = 10u;
                slabs.drainBelow = 1.0f;
            }
            try {
                m_bcSlabs = std::make_unique<org::services::memory::SlabPool>(slabs);
            }
            catch (const std::exception& error) {
                spdlog::error("CLod RT: no BLAS cache pool: {}", error.what());
                return false;
            }
            m_bcPool.buffer = m_bcSlabs->Buffer().Resource();
            m_bcPool.bytes = slabs.buffer.limitBytes;
            m_bcPool.address = m_device.GetBufferDeviceAddress({ m_bcPool.Handle(), 0u });
            org::memory::SetResourceUsageHint(*m_bcPool.buffer, "Cluster LOD ray tracing");
            ok = ok && CreateBuffer(m_bcBlocks, uint64_t(CLOD_RT_SLABS_MAX) * CLOD_RT_BC_SLAB_BLOCK_WORDS * 4u, local, uavFlag, "CLod RT BLAS cache blocks in use", View::Structured, 4u);
            ok = ok && CreateBuffer(m_bcEntryTable, uint64_t(m_bcEntries) * CLOD_RT_BC_ENTRY_BYTES, local, uavFlag, "CLod RT BLAS cache entries", View::Raw, 0u, true);
            ok = ok && CreateBuffer(m_bcIndex, uint64_t(m_bcEntries) * 2u * 4u, local, uavFlag, "CLod RT BLAS cache index", View::Structured, 4u);
            ok = ok && CreateBuffer(m_bcRings, (uint64_t(classes) * CLOD_RT_BC_LIST_BLOCKS + m_bcEntries) * 4u, local, uavFlag, "CLod RT BLAS cache rings", View::Structured, 4u);
            ok = ok && CreateBuffer(m_bcCtrl, CLOD_RT_BC_CTRL_BYTES, local, uavFlag, "CLod RT BLAS cache control", View::Raw, 0u, true);
            ok = ok && CreateBuffer(m_bcClasses, uint64_t(classes) * 16u, rhi::HeapType::Upload, {}, "CLod RT BLAS cache classes", View::Structured, 16u);
            const uint64_t argBytes = sizeof(rhi::PackedRayTracingClusterBuildBottomLevelInfo);
            ok = ok && CreateBuffer(m_bcExplicitArgs, uint64_t(m_limits.maxBlases) * argBytes, local, uavFlag, "CLod RT BLAS cache build args", View::Structured, static_cast<uint32_t>(argBytes));
            ok = ok && CreateBuffer(m_bcExplicitDst, uint64_t(m_limits.maxBlases) * 8u, local, uavFlag, "CLod RT BLAS cache destinations", View::Structured, 8u);
            ok = ok && CreateBuffer(m_bcBatchArgs, uint64_t(m_limits.maxBlases) * argBytes, local, uavFlag, "CLod RT BLAS batch args", View::Structured, static_cast<uint32_t>(argBytes));
            ok = ok && CreateBuffer(m_bcBatchMap, uint64_t(m_limits.maxBlases) * 4u, local, uavFlag, "CLod RT BLAS batch map", View::Structured, 4u);
            ok = ok && CreateBuffer(m_bcBatchAddresses, uint64_t(m_limits.maxBlases) * 8u, local, uavFlag, "CLod RT BLAS batch addresses", View::Structured, 8u);
            if (ok) {
                auto* rows = reinterpret_cast<uint32_t*>(m_bcClasses.mapped);
                for (uint32_t c = 0; c < classes; ++c) {
                    rows[c * 4u + 0u] = static_cast<uint32_t>(m_bcClassBytes[c]);
                    rows[c * 4u + 1u] = m_bcClassBlocks[c];
                    rows[c * 4u + 2u] = 0u;
                    rows[c * 4u + 3u] = 0u;
                }
                spdlog::info("CLod RT BLAS cache: at most {} MiB in slabs of {}, {} entries, keep {} frames; blocks in a slab (or run) per class (1..65536 clusters): {}", slabs.buffer.limitBytes >> 20u, blasSlabBytes >> 20u, m_bcEntries,
                    m_bcKeepFrames, [&] { std::string t; for (uint32_t c = 0; c < classes; ++c) t += std::to_string(m_bcClassBlocks[c]) + "x" + std::to_string(m_bcClassBytes[c] >> 10u) + "K "; return t; }());
            }
        }
    }
    if (!m_bcEnabled) { // Tracing passes declare the pool by name either way.
        ok = ok && CreateBuffer(m_bcPool, 256u, local, AsStorageFlags(), "CLod RT BLAS cache (off)", View::None, 0u, false);
    }
    // Allocate and Place write the cache's keys whether or not it is on.
    ok = ok && CreateBuffer(m_bcKeys, uint64_t(m_limits.maxBlases) * CLOD_RT_BC_KEY_BYTES, local, uavFlag, "CLod RT BLAS keys", View::Raw, 0u, true);
    m_blasScratch = makeScratch(std::max(blasPrebuild.scratchDataSizeInBytes, explicitScratchBytes), "CLod RT BLAS scratch"); // Both builds, in turn.
    ok = ok && CreateBuffer(m_blasAddresses, uint64_t(m_limits.maxBlases) * 8u, local, uavFlag, "CLod RT BLAS addresses", View::Structured, 8u, true);
    ok = ok && CreateBuffer(m_blasSizes, uint64_t(m_limits.maxBlases) * 8u, local, uavFlag, "CLod RT BLAS sizes");
    // A partitioned TLAS reads WRITE_INSTANCE arguments, a classic one instance descs. Both backends' write layouts are 104 B.
    static_assert(sizeof(rhi::PackedDxr2PartitionedTlasWriteInstanceData) == sizeof(rhi::PackedRayTracingPartitionedTlasWriteInstanceData));
    const uint32_t tlasRowBytes = m_partitionedTlas ? uint32_t(sizeof(rhi::PackedDxr2PartitionedTlasWriteInstanceData)) : uint32_t(sizeof(rhi::PackedRayTracingInstanceDesc));
    if (m_partitionedTlas) {
        // Write arguments, then update arguments, each up to the instance capacity (clodRayTracingSetupRootConstants.h).
        m_tlasInstances = CreateAliasedUnmaterializedRawBuffer(uint64_t(m_limits.maxInstances) * (tlasRowBytes + sizeof(rhi::PackedRayTracingPartitionedTlasUpdateInstanceData)), true);
        ok = ok && CreateBuffer(m_tlasOps, CLOD_RT_PTLAS_CTRL_BYTES, local, uavFlag, "CLod RT TLAS operations", View::Raw, 0u, true);
        const uint64_t keys = uint64_t(m_limits.maxDrawRecords) + m_limits.maxPlacements;
        ok = ok && CreateBuffer(m_ptlasKeySlots, keys * 4u, local, uavFlag, "CLod RT TLAS key slots", View::Structured, 4u, true);
        ok = ok && CreateBuffer(m_ptlasSlots, uint64_t(m_limits.maxInstances) * CLOD_RT_PTLAS_SLOT_BYTES, local, uavFlag, "CLod RT TLAS slots", View::Raw, 0u, true);
        ok = ok && CreateBuffer(m_ptlasSlotRows, uint64_t(m_limits.maxInstances) * 16u, local, uavFlag, "CLod RT TLAS slot rows", View::Structured, 16u, true);
        ok = ok && CreateBuffer(m_ptlasRing, uint64_t(m_limits.maxInstances) * 4u, local, uavFlag, "CLod RT TLAS free slots", View::Structured, 4u);
        ok = ok && CreateBuffer(m_ptlasCells, uint64_t(m_ptlasPartitions) * 2u * CLOD_RT_PTLAS_CELL_BYTES, local, uavFlag, "CLod RT TLAS cells", View::Raw);
        ok = ok && CreateBuffer(m_ptlasFill, uint64_t(m_ptlasPartitions) * 4u, local, uavFlag, "CLod RT TLAS partition fill", View::Structured, 4u);
    }
    else {
        m_tlasInstances = CreateAliasedUnmaterializedStructuredBuffer(m_limits.maxInstances, tlasRowBytes, true);
    }
    m_tlasInstances->SetName("CLod RT TLAS instances");
    org::memory::SetResourceUsageHint(*m_tlasInstances, "Cluster LOD ray tracing scratch");
    ok = ok && CreateBuffer(m_visibilityHash, uint64_t(m_limits.visibilityHashEntries) * 8u, local, uavFlag, "CLod RT visible cluster hash", View::Raw);
    ok = ok && CreateBuffer(m_visibilityStats, kStatsBytes, local, uavFlag, "CLod RT visibility comparison", View::Raw);
    if (m_watchBright > 0.0f) {
        ok = ok && CreateBuffer(m_pixelWatch, CLOD_RT_WATCH_WORDS * 4u, local, uavFlag, "CLod RT pixel watch", View::Raw);
        spdlog::info("CLod RT: pixel watch on, bright above luminance {}", m_watchBright);
    }

    // Opacity micromaps: what the GPU found missing, what the CPU loaded, the groups to build again.
    ok = ok && CreateBuffer(m_ommTable, uint64_t(CLOD_RT_OMM_TABLE_ENTRIES) * CLOD_RT_OMM_SLOT_BYTES, local, uavFlag, "CLod RT micromap table", View::Structured, 16u);
    ok = ok && CreateBuffer(m_ommUsed, uint64_t(CLOD_RT_OMM_TABLE_ENTRIES) * 4u, local, uavFlag, "CLod RT micromap use", View::Structured, 4u);
    ok = ok && CreateBuffer(m_ommWanted, uint64_t(budget) * kOmmWantedBytes, local, uavFlag, "CLod RT micromap requests", View::Structured, 16u);
    ok = ok && CreateBuffer(m_ommRebuild, (1u + uint64_t(m_limits.ommRebuildsPerFrame)) * kOmmRebuildBytes, local, uavFlag, "CLod RT micromap rebuilds", View::Raw);
    ok = ok && CreateBuffer(m_ommRelease, kReleaseBytes, local, uavFlag, "CLod RT micromap releases", View::Structured, 16u);
    m_ommTableCpu.assign(CLOD_RT_OMM_TABLE_ENTRIES, {});
    m_ommSlotAllocations.assign(CLOD_RT_OMM_TABLE_ENTRIES, {});
    if (m_ommEnabled) {
        // Per frame in flight: baked micromaps, which array builds read straight from here, then table writes, then
        // the rebuild list.
        m_ommUploadSliceBytes = AlignUp(m_limits.ommUploadBytesPerFrame + uint64_t(m_limits.ommTableWritesPerFrame) * CLOD_RT_OMM_SLOT_BYTES, kOmmUploadAlignment);
        ok = ok && CreateBuffer(m_ommUpload, m_ommUploadSliceBytes * m_framesInFlight, rhi::HeapType::Upload, {}, "CLod RT baked micromaps");
        m_ommScratch = makeScratch(AlignUp(m_limits.ommScratchBytes, kOmmScratchAlignment), "CLod RT micromap scratch");
        m_ommScope = org::clod::CLodTaskRunner().CreateScope("CLodRayTracingMicromaps");
    }

    // The scene build's slice: counters, the cache's control words, timers, micromap requests and releases.
    // ..., then the partitioned TLAS's control words.
    m_readbackPtlasOffset = kReadbackOmmWanted + uint64_t(budget) * kOmmWantedBytes + kReleaseBytes;
    m_readbackBcOffset = m_readbackPtlasOffset + CLOD_RT_PTLAS_CTRL_BYTES;
    m_readbackSliceBytes = AlignUp(m_readbackBcOffset + CLOD_RT_BC_CTRL_BYTES, 256u);
    ok = ok && CreateBuffer(m_readback, m_readbackSliceBytes * m_framesInFlight, rhi::HeapType::Readback, {}, "CLod RT readback");
    ok = ok && CreateBuffer(m_statsReadback, uint64_t(kStatsSliceBytes) * m_framesInFlight, rhi::HeapType::Readback, {}, "CLod RT visibility comparison readback");
    if (m_watchBright > 0.0f) {
        ok = ok && CreateBuffer(m_watchReadback, uint64_t(kWatchSliceBytes) * m_framesInFlight, rhi::HeapType::Readback, {}, "CLod RT pixel watch readback");
    }
    if (!ok) return false;
    std::memset(m_slabAddresses.mapped, 0, m_slabAddresses.bytes);

    uint64_t tlasBytes = 0u;
    if (m_partitionedTlas) {
        // Kept from frame to frame: static instances in partitions by grid cell, moving ones and overflow in the global
        // partition, which can take every instance.
        m_ptlasInputs = {};
        m_ptlasInputs.flags = rhi::RTASBuild_PreferFastTrace;
        m_ptlasInputs.instanceCount = m_limits.maxInstances;
        m_ptlasInputs.maxInstancePerPartitionCount = m_ptlasPartitionCapacity;
        m_ptlasInputs.partitionCount = m_ptlasPartitions;
        m_ptlasInputs.maxInstanceInGlobalPartitionCount = m_limits.maxInstances;
        rhi::RayTracingRtasOperationInputs ptlasOperation{};
        ptlasOperation.operationType = rhi::RayTracingRtasOperationType::BuildPartitionedTopLevel;
        ptlasOperation.partitionedTopLevel = &m_ptlasInputs;
        rhi::RayTracingRtasPrebuildInfo ptlasPrebuild{};
        if (!rhi::IsOk(device.GetRayTracingAccelerationStructureOperationPrebuildInfo(ptlasOperation, ptlasPrebuild))) return false;
        tlasBytes = AlignUp(ptlasPrebuild.resultDataMaxSizeInBytes, 256u);
        m_stats.tlasBytes = tlasBytes;
        ok = ok && CreateBuffer(m_tlasStorage, tlasBytes, local, AsStorageFlags(), "CLod RT TLAS", View::None, 0u, true);
        m_tlasScratch = makeScratch(ptlasPrebuild.scratchDataSizeInBytes, "CLod RT TLAS scratch");
        if (!ok) return false;
    }
    else {
        rhi::RayTracingGeometryDesc tlasGeometry{};
        tlasGeometry.type = rhi::RayTracingGeometryType::Instances;
        // Sizing reads no instances, but wants a buffer: the rows the TLAS pass writes into are placed by the graph, not made yet.
        tlasGeometry.instances.instanceBuffer = { m_instanceRows.Handle(), 0u, m_instanceRows.bytes };
        tlasGeometry.instances.stride = sizeof(rhi::PackedRayTracingInstanceDesc);
        tlasGeometry.instances.count = m_limits.maxInstances;
        rhi::AccelerationStructureBuildInputs tlasInputs{};
        tlasInputs.type = rhi::RayTracingAccelerationStructureType::TopLevel;
        tlasInputs.flags = rhi::RTASBuild_PreferFastBuild;
        tlasInputs.geometries = { &tlasGeometry, 1u };
        rhi::AccelerationStructurePrebuildInfo tlasPrebuild{};
        if (!rhi::IsOk(device.GetAccelerationStructurePrebuildInfo(tlasInputs, tlasPrebuild))) return false;
        m_stats.tlasBytes = tlasPrebuild.resultDataMaxSizeInBytes;
        ok = ok && CreateBuffer(m_tlasStorage, tlasPrebuild.resultDataMaxSizeInBytes, local, AsStorageFlags(), "CLod RT TLAS", View::None, 0u, true);
        m_tlasScratch = makeScratch(tlasPrebuild.scratchDataSizeInBytes, "CLod RT TLAS scratch");
        if (!ok) return false;

        rhi::AccelerationStructureDesc tlasDesc{};
        tlasDesc.type = rhi::RayTracingAccelerationStructureType::TopLevel;
        tlasDesc.storage = m_tlasStorage.Handle();
        tlasDesc.sizeBytes = tlasPrebuild.resultDataMaxSizeInBytes;
        tlasDesc.flags = rhi::RTASBuild_PreferFastBuild;
        tlasDesc.debugName = "CLod RT TLAS";
        if (!rhi::IsOk(device.CreateAccelerationStructure(tlasDesc, m_tlas)) || !m_tlas) return false;
        tlasBytes = tlasPrebuild.resultDataMaxSizeInBytes;
    }

    const rhi::DescriptorSlot tlasSlot = org::clod::CLodDescriptorService().AllocateDescriptorSlot(rhi::DescriptorHeapType::CbvSrvUav, true);
    m_tlasSrv = tlasSlot.index;
    rhi::SrvDesc tlasSrv{};
    tlasSrv.dimension = rhi::SrvDim::AccelerationStruct;
    // A union member: SrvDesc{} leaves these fields unset.
    tlasSrv.accel.deviceAddress = 0u;
    tlasSrv.accel.address = {};
    tlasSrv.accel.partitioned = m_partitionedTlas;
    tlasSrv.accel.accelerationStructure = {};
    if (m_partitionedTlas) tlasSrv.accel.deviceAddress = m_tlasStorage.address;
    else tlasSrv.accel.accelerationStructure = m_tlas->GetHandle();
    tlasSrv.accel.sizeBytes = tlasBytes;
    if (!rhi::IsOk(device.CreateShaderResourceView(tlasSlot, {}, tlasSrv))) return false;

    rhi::QueryPoolDesc timerDesc{};
    timerDesc.type = rhi::QueryType::Timestamp;
    timerDesc.count = kSceneTimers * m_framesInFlight;
    if (rhi::IsOk(device.CreateQueryPool(timerDesc, m_timers)) && m_timers) {
        m_timerTicksPerSecond = device.GetTimestampCalibration(rhi::QueueKind::Compute).ticksPerSecond;
    }

    m_tlasInstanceCount = m_limits.maxInstances;
    m_tlasBuildCount = m_tlasInstanceCount; // Until a count has been read back.
    m_tlasCountRead = false;
    m_sliceTlasBuildCount.assign(m_framesInFlight, m_tlasBuildCount);
    m_stats.initialized = true;
    UpdateSlabs(); // Asks for the first slabs now: the scene's first frames come later.
    if (m_ommEnabled) {
        spdlog::info("CLod RT: baked opacity micromaps, {} MiB of arrays, {} clusters of indices, {} MiB uploaded a frame at most",
            m_limits.ommArrayPoolBytes >> 20u, m_limits.ommIndexUnits, m_limits.ommUploadBytesPerFrame >> 20u);
    }
    spdlog::info(
        "CLod RT: at most {} MiB CLAS cache in {} pages of {} KiB, {} CLAS IDs, {} entries, {} clusters built a frame into a {} MiB arena, {} of them transient in {} arenas of {} MiB, BLAS batch {} MiB + {} MiB scratch, {} TLAS {} MiB + {} MiB scratch, total {} MiB",
        (uint64_t(m_pageCount - m_firstCachePage) * kPageBytes) >> 20u, m_pageCount - m_firstCachePage, kPageBytes >> 10u, uint64_t(m_chunkCount) * CLOD_RT_CACHE_CHUNK_IDS, m_limits.maxEntries, budget, m_arenaBytes >> 20u,
        m_limits.transientBuildBudget, m_transientSlices, m_transientSliceBytes >> 20u,
        blasPrebuild.resultDataMaxSizeInBytes >> 20u, blasPrebuild.scratchDataSizeInBytes >> 20u, m_partitionedTlas ? "partitioned" : "classic",
        tlasBytes >> 20u, m_tlasScratch->GetSize() >> 20u, m_stats.totalMemoryBytes >> 20u);
    // The render graph's memory introspection does not see these buffers: name the large ones here.
    std::sort(m_allocations.begin(), m_allocations.end(), [](const auto& a, const auto& b) { return std::get<1>(a) > std::get<1>(b); });
    std::string largest;
    uint64_t smallBytes = 0;
    for (const auto& [name, bytes, heap] : m_allocations) {
        if (bytes < (4ull << 20u)) { smallBytes += bytes; continue; }
        largest += std::format("{}{} {:.1f}{}", largest.empty() ? "" : "; ", name, double(bytes) / 1048576.0,
            heap == rhi::HeapType::DeviceLocal ? "" : " (host)");
    }
    spdlog::info("CLod RT buffers (MiB): {}; {:.1f} in smaller ones", largest, double(smallBytes) / 1048576.0);
    return true;
}

std::shared_ptr<org::Buffer> CLodRayTracingSystem::GetCoarseCut() const {
    return m_coarseCut.buffer;
}

void CLodRayTracingSystem::RegisterGraphResources(org::RenderGraph& graph) {
    graph.RegisterResource(org::clod::rt::Tlas, m_tlasStorage.buffer);
    graph.RegisterResource(org::clod::rt::BlasData, m_blasResult);
    graph.RegisterResource(org::clod::rt::BlasCache, m_bcPool.buffer);
    graph.RegisterResource(org::clod::rt::ClasPool, m_clasPool.buffer);
    graph.RegisterResource(org::clod::rt::ClasInfo, m_clasInfo.buffer);
    graph.RegisterResource(org::clod::rt::InstanceRows, m_partitionedTlas ? m_ptlasSlotRows.buffer : m_instanceRows.buffer);
    graph.RegisterResolver(org::clod::rt::MicromapArrays, std::make_shared<org::modules::ResourceGroupResolver>(m_ommArrays));
}

std::shared_ptr<ICLodRayTracingSystem> CreateCLodRayTracingSystem() { return std::make_shared<CLodRayTracingSystem>(); }

void DeclareCLodRayTracing(org::RenderPassBuilder& builder) {
    // Rays reach the BLAS batch through the TLAS, the CLAS in the pool through the BLASes, and micromaps through those.
    builder.AccelerationStructureRead(org::clod::rt::Tlas);
    builder.AccelerationStructureRead(org::clod::rt::BlasData);
    builder.AccelerationStructureRead(org::clod::rt::BlasCache); // A placeholder when the cache is off.
    builder.AccelerationStructureRead(org::clod::rt::ClasPool);
    builder.AccelerationStructureRead(org::clod::rt::MicromapArrays);
    builder.ShaderResource(org::clod::rt::ClasInfo);
    builder.ShaderResource(org::clod::rt::InstanceRows);
    // What the host's hit test reads beyond clod.material.ray (CLodHostServices::declareRayHits).
    if (CLodHostServicesInstalled()) {
        if (const auto& declare = InstalledCLodHostServices().declareRayHits) declare(builder);
    }
}

void CLodRayTracingSystem::DeclareSceneClas(org::RenderPassBuilder& builder, SceneTransients& transients) const {
    // The first frame's clears, last frame's cleanup, count, and the cache's passes.
    for (const GraphBuffer* buffer : { &m_runRows, &m_clusterRows, &m_cacheCtrl, &m_cacheEntries, &m_pageNext, &m_pageRefs, &m_cacheQueues, &m_cacheRanges,
             &m_cachePending, &m_buildArgs, &m_moveArgs, &m_moveDestinations, &m_packScratch, &m_requests, &m_demand, &m_clasInfo, &m_clasAddresses,
             &m_slotOmmKeys, &m_blasOmmKeys, &m_drawTable, &m_instanceList, &m_instanceRows, &m_shareTable, &m_counters, &m_ommTable, &m_ommUsed, &m_ommWanted,
             &m_ommRebuild, &m_ommRelease, &m_slabTable }) {
        builder.UnorderedAccess(buffer->buffer);
    }
    builder.ShaderResource(m_slabAddresses.buffer);
    // The CLAS build and move.
    transients.buildArena = builder.AccelerationStructureBuild(m_buildArena).Resource();
    builder.AccelerationStructureBuild(m_clasPool.buffer);
    transients.buildScratch = builder.AccelerationStructureBuildOutput(m_buildScratch).Resource();
    builder.AccelerationStructureBuildOutput(m_arenaAddresses.buffer);
    builder.AccelerationStructureBuildOutput(m_arenaSizes.buffer);
    // Micromap arrays are built from the upload heap at the start of the pass, and the CLAS built reference them.
    builder.AccelerationStructureBuild(org::modules::ResourceGroupResolver(m_ommArrays));
    builder.AccelerationStructureBuildInput(org::modules::ResourceGroupResolver(m_ommIndices));
    if (m_ommUpload) {
        builder.CopySource(m_ommUpload.buffer);
        transients.ommScratch = builder.AccelerationStructureBuildOutput(m_ommScratch).Resource();
    }
    // As RecordCache leaves them.
    for (const GraphBuffer* buffer : { &m_buildArgs, &m_moveArgs, &m_moveDestinations, &m_cacheCtrl, &m_arenaAddresses, &m_arenaSizes }) {
        builder.InternalTransition(buffer->buffer, kLeftAsBuildInput);
    }
}

void CLodRayTracingSystem::DeclareSceneBlas(org::RenderPassBuilder& builder, SceneTransients& transients) const {
    // Allocate, coarse consumers, place.
    for (const GraphBuffer* buffer : { &m_counters, &m_drawTable, &m_instanceList, &m_instanceBlas, &m_shareTable, &m_instanceRows, &m_coarseCut,
             &m_cacheCtrl, &m_cacheEntries, &m_runRows, &m_clusterRows, &m_clasInfo, &m_clasAddresses, &m_slotOmmKeys, &m_blasOmmKeys, &m_blasArgs,
             &m_blasAddressArray, &m_bcKeys }) {
        builder.UnorderedAccess(buffer->buffer);
    }
    if (m_slabValidation && !m_bcEnabled) builder.UnorderedAccess(m_slabTable.buffer);
    // The BLAS build, from the CLAS in the pool.
    builder.AccelerationStructureRead(m_clasPool.buffer);
    transients.blasResult = builder.AccelerationStructureBuild(m_blasResult).Resource();
    transients.blasScratch = builder.AccelerationStructureBuildOutput(m_blasScratch).Resource();
    builder.AccelerationStructureBuildOutput(m_blasSizes.buffer);
    if (m_bcEnabled) {
        // The cache: its tables, then two builds, into its blocks and into the batch; then where the batch's BLASes went.
        for (const GraphBuffer* buffer : { &m_bcEntryTable, &m_bcIndex, &m_bcRings, &m_bcCtrl, &m_bcBlocks, &m_slabTable, &m_blasAddresses }) {
            builder.UnorderedAccess(buffer->buffer);
        }
        builder.ShaderResource(m_bcClasses.buffer);
        builder.AccelerationStructureBuild(m_bcPool.buffer);
        builder.AccelerationStructureBuildOutput(m_bcBatchAddresses.buffer);
        for (const GraphBuffer* buffer : { &m_bcExplicitArgs, &m_bcExplicitDst, &m_bcBatchArgs, &m_bcBatchMap }) {
            builder.UnorderedAccess(buffer->buffer);
        }
        for (const GraphBuffer* buffer : { &m_blasAddressArray, &m_bcExplicitArgs, &m_bcExplicitDst, &m_bcBatchArgs }) {
            builder.InternalTransition(buffer->buffer, kLeftAsBuildInput);
        }
    }
    else {
        builder.AccelerationStructureBuildOutput(m_blasAddresses.buffer);
        for (const GraphBuffer* buffer : { &m_blasArgs, &m_blasAddressArray, &m_counters }) {
            builder.InternalTransition(buffer->buffer, kLeftAsBuildInput);
        }
    }
}

org::DeclaredViewToken CLodRayTracingSystem::DeclareSceneTlas(org::RenderPassBuilder& builder, bool kept, SceneTransients& transients) const {
    // Write instances; unless kept, the readback, the coarse cut's clear and the end of frame too (DeclareSceneEnd).
    for (const GraphBuffer* buffer : { &m_counters, &m_instanceBlas, &m_instanceRows, &m_shareTable, &m_blasOmmKeys, &m_cacheCtrl }) {
        builder.UnorderedAccess(buffer->buffer);
    }
    if (!kept) {
        for (const GraphBuffer* buffer : { &m_ommWanted, &m_ommRelease, &m_ommRebuild, &m_coarseCut, &m_slabTable }) builder.UnorderedAccess(buffer->buffer);
        builder.CopySource(m_slabUpload.buffer);
    }
    builder.ShaderResource(m_blasAddresses.buffer);
    const org::DeclaredViewToken rows = builder.UnorderedAccess(m_tlasInstances).View();
    transients.tlasInstances = rows.Resource();
    // The TLAS build.
    builder.AccelerationStructureRead(m_blasResult);
    builder.AccelerationStructureBuild(m_tlasStorage.buffer);
    transients.tlasScratch = builder.AccelerationStructureBuildOutput(m_tlasScratch).Resource();
    if (!kept) builder.CopyDestination(m_readback.buffer);
    builder.InternalTransition(m_tlasInstances, kLeftAsBuildInput);
    if (m_tlasOps) { // Written by the instance passes, then read by the build.
        builder.UnorderedAccess(m_tlasOps.buffer);
        // Read by the build, then copied for the stats (here, or by the end pass, which takes it as the build left it).
        builder.InternalTransition(m_tlasOps.buffer, kept ? kLeftAsBuildInput : kLeftAsCopySource);
        for (const GraphBuffer* buffer : { &m_ptlasKeySlots, &m_ptlasSlots, &m_ptlasSlotRows, &m_ptlasRing, &m_ptlasCells, &m_ptlasFill }) {
            builder.UnorderedAccess(buffer->buffer);
        }
    }
    if (kept) return rows;
    if (m_bcEnabled) { // Copied for the stats.
        builder.UnorderedAccess(m_bcCtrl.buffer);
        builder.InternalTransition(m_bcCtrl.buffer, kLeftAsCopySource);
    }
    for (const GraphBuffer* buffer : { &m_counters, &m_ommWanted, &m_ommRelease }) {
        builder.InternalTransition(buffer->buffer, kLeftAsCopySource);
    }
    return rows;
}

void CLodRayTracingSystem::DeclareSceneOmm(org::RenderPassBuilder& builder, SceneTransients& transients) const {
    // As the CLAS pass declares them (RecordOmmUploads copies into the table and the index pool, and builds
    // micromap arrays from the upload heap).
    builder.UnorderedAccess(m_ommTable.buffer);
    builder.AccelerationStructureBuild(org::modules::ResourceGroupResolver(m_ommArrays));
    builder.AccelerationStructureBuildInput(org::modules::ResourceGroupResolver(m_ommIndices));
    if (m_ommUpload) {
        builder.CopySource(m_ommUpload.buffer);
        transients.ommScratch = builder.AccelerationStructureBuildOutput(m_ommScratch).Resource();
    }
}

void CLodRayTracingSystem::DeclareSceneEnd(org::RenderPassBuilder& builder) const {
    // The readback, the coarse cut's clear, the end of frame: what the TLAS pass declares for them when not kept.
    for (const GraphBuffer* buffer : { &m_counters, &m_cacheCtrl, &m_ommWanted, &m_ommRelease, &m_ommRebuild, &m_coarseCut, &m_slabTable }) {
        builder.UnorderedAccess(buffer->buffer);
    }
    builder.CopySource(m_slabUpload.buffer);
    builder.CopyDestination(m_readback.buffer);
    if (m_tlasOps) {
        builder.AccelerationStructureBuildInput(m_tlasOps.buffer); // As the TLAS pass left it.
        builder.InternalTransition(m_tlasOps.buffer, kLeftAsCopySource);
    }
    if (m_bcEnabled) {
        builder.UnorderedAccess(m_bcCtrl.buffer);
        builder.InternalTransition(m_bcCtrl.buffer, kLeftAsCopySource);
    }
    for (const GraphBuffer* buffer : { &m_counters, &m_ommWanted, &m_ommRelease }) {
        builder.InternalTransition(buffer->buffer, kLeftAsCopySource);
    }
}

void CLodRayTracingSystem::DeclareVisibility(org::RenderPassBuilder& builder, bool readStats) const {
    builder.UnorderedAccess(m_visibilityHash.buffer);
    builder.UnorderedAccess(m_visibilityStats.buffer);
    if (readStats) builder.CopyDestination(m_statsReadback.buffer);
}

void CLodRayTracingSystem::DeclarePixelWatch(org::RenderPassBuilder& builder) const {
    if (!m_pixelWatch) return;
    builder.UnorderedAccess(m_pixelWatch.buffer);
    builder.CopyDestination(m_watchReadback.buffer);
}

CLodRayTracingSystem::VisibilityDescriptors CLodRayTracingSystem::GetVisibilityDescriptors() const noexcept {
    return { m_tlasSrv, m_clasInfo.srv, GetInstanceRowsSrv(), m_visibilityHash.uav, m_limits.visibilityHashEntries, m_visibilityStats.uav };
}

void CLodRayTracingSystem::BeginFrame(org::clod::CLodGeometryStore& store) {
    if (!m_stats.initialized) return;
    BT_ZONE_SCOPE("CLodRT::BeginFrame");

    // The page pool's buffers: the GPU builds CLAS from their device addresses, which stay while their slabs come and go.
    if (PagePool* pool = store.GetCLodPagePool()) {
        const uint32_t buffers = pool->GetBufferCount();
        for (; m_knownPoolBuffers < buffers; ++m_knownPoolBuffers) {
            const auto buffer = pool->GetBuffer(m_knownPoolBuffers);
            const uint64_t address = m_device.GetBufferDeviceAddress({ buffer->GetAPIResource().GetHandle(), 0u });
            std::memcpy(m_slabAddresses.mapped + uint64_t(m_knownPoolBuffers) * 8u, &address, 8u);
        }
    }

    // This slice was last written framesInFlight frames ago, so its readback has landed.
    const uint32_t sliceIndex = m_frame % m_framesInFlight;
    if (m_sliceHasReadback[sliceIndex] == 0u) {
        UpdateSlabs();
        if (OpacityMicromapsActive()) StageOmmLoads();
        return;
    }
    m_sliceHasReadback[sliceIndex] = 0u;
    const uint8_t* base = m_readback.mapped + SliceOffset(m_readbackSliceBytes, sliceIndex);
    uint32_t counters[CLOD_RT_COUNTER_WORDS]{};
    std::memcpy(counters, base, sizeof(counters));
    m_stats.instances = std::min(counters[CLOD_RT_COUNTER_INSTANCES], m_limits.maxInstances);
    if (m_bcEnabled) {
        uint32_t bc[CLOD_RT_BC_CTRL_BYTES / 4u]{};
        std::memcpy(bc, base + m_readbackBcOffset, sizeof(bc));
        const auto last = [&](uint32_t word) { return bc[word + CLOD_RT_BC_LAST_OFFSET]; };
        m_stats.bcHits = last(CLOD_RT_BC_HITS);
        m_stats.bcBuilt = last(CLOD_RT_BC_EXPLICIT_COUNT);
        m_stats.bcBatch = last(CLOD_RT_BC_IMPLICIT_COUNT);
        m_stats.bcUncacheable = last(CLOD_RT_BC_UNCACHEABLE);
        m_stats.bcNoRoom = last(CLOD_RT_BC_NO_ROOM);
        m_stats.bcEvicted = last(CLOD_RT_BC_EVICTED);
        m_stats.bcLive = last(CLOD_RT_BC_LIVE);
        for (uint32_t c = 0; c < m_bcAsked.size(); ++c) {
            m_bcAsked[c] = std::max(bc[c * 2u], m_bcAsked[c] - (m_bcAsked[c] + 63u) / 64u); // Forgotten within some hundred frames.
        }
        for (uint32_t slab = 0u; slab < m_bcSlabs->SlabCount(); ++slab) m_bcSlabs->SetLive(slab, bc[CLOD_RT_BC_SLAB_LIVE + slab]);
        m_bcCountedAt = uint64_t(bc[CLOD_RT_BC_SLAB_TICK]) + 1u;
    }
    if (m_partitionedTlas) {
        uint32_t ptlas[CLOD_RT_PTLAS_CTRL_BYTES / 4u]{};
        std::memcpy(ptlas, base + m_readbackPtlasOffset, sizeof(ptlas));
        m_stats.ptlasWrites = ptlas[CLOD_RT_PTLAS_LAST_WRITES];
        m_stats.ptlasUpdates = ptlas[CLOD_RT_PTLAS_LAST_UPDATES];
        m_stats.ptlasRetired = ptlas[CLOD_RT_PTLAS_LAST_RETIRED];
        m_stats.ptlasDropped = ptlas[CLOD_RT_PTLAS_LAST_DROPPED];
        m_stats.ptlasPartitions = std::min(ptlas[CLOD_RT_PTLAS_PARTITIONS], m_ptlasPartitions);
        m_stats.ptlasGlobal = ptlas[CLOD_RT_PTLAS_GLOBAL];
        m_stats.ptlasFreeSlots = ptlas[CLOD_RT_PTLAS_TAIL] - ptlas[CLOD_RT_PTLAS_HEAD];
    }
    {
        // The next TLAS covers what this slice counted with a quarter more and 4k rows of headroom, rounded to 4k. It grows at
        // once, to at least twice its rows, and shrinks only after it has been twice too large for 1200 frames in a row. The
        // row count is in the scene passes' revision, so every change records Visibility's scene batch again: an orbiting camera's
        // instance count (about 150 to 6500 here) moved it every few seconds. The first count read back sets it. A count past the
        // bound the slice was built with lost the rows past it for that frame.
        const uint32_t built = m_sliceTlasBuildCount[sliceIndex];
        if (m_stats.instances > built) m_stats.clippedInstancesTotal += m_stats.instances - built;
        const uint64_t wanted = ((uint64_t(m_stats.instances) * 5u / 4u + 4096u + 4095u) / 4096u) * 4096u;
        const uint32_t target = static_cast<uint32_t>(std::min<uint64_t>(wanted, m_tlasInstanceCount));
        if (!m_tlasCountRead) {
            m_tlasCountRead = true;
            m_tlasBuildCount = target;
            m_tlasShrinkFrames = 0;
        }
        else if (target > m_tlasBuildCount) {
            m_tlasBuildCount = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(target, uint64_t(m_tlasBuildCount) * 2u),
                m_tlasInstanceCount));
            m_tlasShrinkFrames = 0;
        }
        else if (target * 2u < m_tlasBuildCount) {
            if (++m_tlasShrinkFrames >= 1200u) {
                m_tlasBuildCount = target;
                m_tlasShrinkFrames = 0;
            }
        }
        else {
            m_tlasShrinkFrames = 0;
        }
    }
    m_stats.clustersInBvh = counters[CLOD_RT_COUNTER_CLUSTERS];
    m_stats.distinctBlases = counters[CLOD_RT_COUNTER_BLAS_ARGS];
    m_stats.droppedInstances = counters[CLOD_RT_COUNTER_DROPPED_INSTANCES];
    m_stats.droppedClusters = counters[CLOD_RT_COUNTER_DROPPED_CLUSTERS];
    m_stats.droppedBlases = counters[CLOD_RT_COUNTER_DROPPED_BLASES];
    m_stats.listClusters = counters[CLOD_RT_COUNTER_LIST_CLUSTERS];
    m_stats.coarseConsumers = counters[CLOD_RT_COUNTER_COARSE_CONSUMERS];
    m_stats.alphaInstances = counters[CLOD_RT_COUNTER_ALPHA_INSTANCES];
    m_stats.ommInstances = counters[CLOD_RT_COUNTER_OMM_INSTANCES];
    m_stats.ommDisabledInstances = counters[CLOD_RT_COUNTER_OMM_DISABLED_INSTANCES];
    if (counters[CLOD_RT_COUNTER_REJECTED_CLAS_ARGS] != m_stats.rejectedClasArgs) {
        spdlog::warn("CLod RT: {} cluster(s) had build arguments outside the batch limits and were built empty ({} in all)",
            counters[CLOD_RT_COUNTER_REJECTED_CLAS_ARGS] - m_stats.rejectedClasArgs, counters[CLOD_RT_COUNTER_REJECTED_CLAS_ARGS]);
        m_stats.rejectedClasArgs = counters[CLOD_RT_COUNTER_REJECTED_CLAS_ARGS];
    }
    m_stats.validationChecked = counters[CLOD_RT_COUNTER_VALIDATION_CHECKED];
    if (counters[CLOD_RT_COUNTER_VALIDATION_LIST] != m_stats.validationListMismatches || counters[CLOD_RT_COUNTER_VALIDATION_CLAS] != m_stats.validationClasMismatches) {
        spdlog::error("CLod RT: {} listed cluster(s) whose page and group tables disagree, {} whose CLAS is not of what the page holds",
            counters[CLOD_RT_COUNTER_VALIDATION_LIST] - m_stats.validationListMismatches, counters[CLOD_RT_COUNTER_VALIDATION_CLAS] - m_stats.validationClasMismatches);
        m_stats.validationListMismatches = counters[CLOD_RT_COUNTER_VALIDATION_LIST];
        m_stats.validationClasMismatches = counters[CLOD_RT_COUNTER_VALIDATION_CLAS];
    }

    if (m_sliceHasStats[sliceIndex] != 0u) {
        std::memcpy(m_stats.comparison.data(), m_statsReadback.mapped + SliceOffset(kStatsSliceBytes, sliceIndex), kStatsBytes);
        m_stats.comparisonValid = true;
    }
    std::array<uint32_t, CLOD_RT_WATCH_HEADER_WORDS> watchCounts{};
    if (m_sliceHasWatch[sliceIndex] != 0u) {
        m_sliceHasWatch[sliceIndex] = 0u;
        const auto* words = reinterpret_cast<const uint32_t*>(m_watchReadback.mapped + SliceOffset(kWatchSliceBytes, sliceIndex));
        std::memcpy(watchCounts.data(), words, sizeof(watchCounts));
        ReadPixelWatch(words, store);
    }

    uint32_t ctrl[CLOD_RT_CTRL_WORDS]{};
    std::memcpy(ctrl, base + kReadbackCtrl, sizeof(ctrl));
    m_stats.requestsLastFrame = ctrl[CLOD_RT_CTRL_REQUESTS];
    m_stats.persistentLastFrame = ctrl[CLOD_RT_CTRL_PERSISTENT];
    m_stats.transientLastFrame = ctrl[CLOD_RT_CTRL_TRANSIENT];
    m_stats.transientClustersLastFrame = ctrl[CLOD_RT_CTRL_TRANSIENT_CLUSTERS];
    m_stats.refusedLastFrame = ctrl[CLOD_RT_CTRL_REFUSED];
    m_stats.evictedLastFrame = ctrl[CLOD_RT_CTRL_EVICTED];
    m_stats.staleLastFrame = ctrl[CLOD_RT_CTRL_STALE];
    m_stats.clasBuildsLastFrame = ctrl[CLOD_RT_CTRL_BUILD_ARG_COUNT];
    m_stats.clasBuildsTotal = ctrl[CLOD_RT_CTRL_BUILT_TOTAL];
    m_stats.clasFreedTotal = ctrl[CLOD_RT_CTRL_FREED_TOTAL];
    m_stats.evictedTotal = ctrl[CLOD_RT_CTRL_EVICTED_TOTAL];
    m_stats.transientClustersTotal = ctrl[CLOD_RT_CTRL_TRANSIENT_TOTAL];
    m_stats.admittedLastFrame = ctrl[CLOD_RT_CTRL_ADMITTED];
    m_stats.notBuiltLastFrame = ctrl[CLOD_RT_CTRL_NOT_BUILT];
    m_stats.discardedLastFrame = ctrl[CLOD_RT_CTRL_DISCARDED];
    m_stats.discardedClustersLastFrame = ctrl[CLOD_RT_CTRL_DISCARDED_CLUSTERS];
    m_stats.notBuiltTotal = ctrl[CLOD_RT_CTRL_NOT_BUILT_TOTAL];
    m_stats.discardedTotal = ctrl[CLOD_RT_CTRL_DISCARDED_TOTAL];
    m_stats.missingClustersLastFrame = ctrl[CLOD_RT_CTRL_MISSING_TOTAL] - static_cast<uint32_t>(m_stats.missingClustersTotal);
    m_stats.missingClustersTotal = ctrl[CLOD_RT_CTRL_MISSING_TOTAL];
    m_stats.cachedGroups = ctrl[CLOD_RT_CTRL_CACHED_GROUPS];
    m_stats.cachedPages = ctrl[CLOD_RT_CTRL_CACHED_PAGES];
    m_stats.cachedClusters = ctrl[CLOD_RT_CTRL_CACHED_CLUSTERS];
    m_stats.clasBytesUsed = uint64_t(m_stats.cachedPages) * kPageBytes;
    m_stats.packingWaste = m_stats.cachedPages == 0u ? 0.0f
        : 1.0f - float(ctrl[CLOD_RT_CTRL_CACHED_UNITS]) / (float(m_stats.cachedPages) * float(CLOD_RT_CACHE_PAGE_UNITS));
    m_stats.freePages = ctrl[CLOD_RT_CTRL_PAGE_TAIL] - ctrl[CLOD_RT_CTRL_PAGE_HEAD];
    m_stats.freeChunks = ctrl[CLOD_RT_CTRL_CHUNK_TAIL] - ctrl[CLOD_RT_CTRL_CHUNK_HEAD];
    m_stats.freeEntries = ctrl[CLOD_RT_CTRL_ENTRY_TAIL] - ctrl[CLOD_RT_CTRL_ENTRY_HEAD];
    m_stats.keepAge = ctrl[CLOD_RT_CTRL_KEEP_AGE];
    m_stats.clasPagesTakenLastFrame = ctrl[CLOD_RT_CTRL_PAGE_HEAD];
    m_stats.clasIdleBytes = uint64_t(ctrl[CLOD_RT_CTRL_IDLE_PAGES]) * 16u * kPageBytes;
    m_stats.drainedLastFrame = ctrl[CLOD_RT_CTRL_DRAINED];
    if (ctrl[CLOD_RT_CTRL_UNMAPPED_TOTAL] != m_stats.unmappedClasTotal) {
        spdlog::error("CLod RT: {} CLAS address(es) in slabs without memory, dropped ({} in all)",
            ctrl[CLOD_RT_CTRL_UNMAPPED_TOTAL] - m_stats.unmappedClasTotal, ctrl[CLOD_RT_CTRL_UNMAPPED_TOTAL]);
        m_stats.unmappedClasTotal = ctrl[CLOD_RT_CTRL_UNMAPPED_TOTAL];
    }
    for (uint32_t slab = 0u; slab < m_clasSlabs->SlabCount(); ++slab) m_clasSlabs->SetLive(slab, ctrl[CLOD_RT_CTRL_SLAB_LIVE + slab]);
    m_slabsCountedAt = uint64_t(ctrl[CLOD_RT_CTRL_SLAB_TICK]) + 1u;
    UpdateSlabs();
    if (ctrl[CLOD_RT_CTRL_OVERSIZE] != m_stats.oversizeClusters) {
        spdlog::warn("CLod RT: {} cluster(s) had a CLAS larger than a {} B page and stay transient ({} in all)",
            ctrl[CLOD_RT_CTRL_OVERSIZE] - m_stats.oversizeClusters, kPageBytes, ctrl[CLOD_RT_CTRL_OVERSIZE]);
        m_stats.oversizeClusters = ctrl[CLOD_RT_CTRL_OVERSIZE];
    }
    m_stats.rebuiltLastFrame = ctrl[CLOD_RT_CTRL_REBUILT];
    if (m_ommEnabled) {
        // Releases first: a run's retired and asked for again in one frame loads again.
        const auto* released = reinterpret_cast<const uint32_t*>(base + kReadbackOmmWanted + uint64_t(m_limits.clusterBuildBudget) * kOmmWantedBytes);
        ReleaseOmmEntries(released, std::min<uint32_t>(ctrl[CLOD_RT_CTRL_OMM_RELEASED], CLOD_RT_OMM_RETIRE_WINDOW_MAX));
    }
    if (OpacityMicromapsActive()) {
        const auto* wanted = reinterpret_cast<const uint32_t*>(base + kReadbackOmmWanted);
        RequestOmmLoads(store, wanted, std::min(ctrl[CLOD_RT_CTRL_OMM_WANTED], m_limits.clusterBuildBudget));
        StageOmmLoads();
    }
    if (m_timerTicksPerSecond != 0u) {
        uint64_t ticks[kSceneTimers]{};
        std::memcpy(ticks, base + kReadbackTimers, sizeof(ticks));
        const double msPerTick = 1000.0 / static_cast<double>(m_timerTicksPerSecond);
        const auto stage = [&](uint32_t index) { return static_cast<float>(static_cast<double>(ticks[index + 1u] - ticks[index]) * msPerTick); };
        m_stats.msCount = stage(0u);
        m_stats.msClasBuild = stage(1u);
        m_stats.msAllocate = stage(2u);
        m_stats.msPlace = stage(3u);
        m_stats.msBlasBuild = stage(4u);
        m_stats.msWriteInstances = stage(5u);
        m_stats.msTlasBuild = stage(6u);
    }

    if (m_frameCsv) {
        const Stats& c = m_stats;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::duration(
            static_cast<int64_t>(static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) - m_frameCsvStartTicks))).count();
        float maxLuminance = 0.0f;
        std::memcpy(&maxLuminance, &watchCounts[CLOD_RT_WATCH_MAX_LUMINANCE], 4u);
        std::fprintf(m_frameCsv.get(), "%.1f,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%u,%u,%u,%.1f,%u,%.0f,%.0f,%u,%u\n",
            ms, m_frame, c.instances, c.coarseConsumers, c.clustersInBvh, c.requestsLastFrame, c.persistentLastFrame, c.transientLastFrame,
            c.transientClustersLastFrame, c.refusedLastFrame, c.evictedLastFrame, c.staleLastFrame,
            c.admittedLastFrame, c.notBuiltLastFrame, c.discardedLastFrame, c.discardedClustersLastFrame, c.missingClustersLastFrame,
            c.cachedGroups, c.cachedPages, c.freePages, c.clasBuildsLastFrame,
            c.msCount, c.msClasBuild, c.msAllocate, c.msPlace, c.msBlasBuild, c.msWriteInstances, c.msTlasBuild,
            watchCounts[CLOD_RT_WATCH_BRIGHT_PIXEL], watchCounts[CLOD_RT_WATCH_BAD_MATERIAL], watchCounts[CLOD_RT_WATCH_RESOLVE_FAILED],
            watchCounts[CLOD_RT_WATCH_PRIMARY_ENDED],
            maxLuminance, watchCounts[CLOD_RT_WATCH_NON_FINITE],
            double(c.clasMappedBytes) / 1048576.0, double(c.clasIdleBytes) / 1048576.0, c.clasPagesTakenLastFrame, c.drainedLastFrame);
    }

    if ((m_frame % 120u) == 0u) LogStats();
}

void CLodRayTracingSystem::UpdateSlabs() {
    BT_ZONE_SCOPE("CLodRT::UpdateSlabs");
    using Pool = org::services::memory::SlabPool;
    const uint64_t tick = uint64_t(m_frame) + 1u; // 0 is a table never written.
    if (!m_shares && CLodHostServicesInstalled() && InstalledCLodHostServices().memoryShares) {
        m_shares = InstalledCLodHostServices().memoryShares;
        m_clasClient = m_shares->Register({ .name = "ray tracing clusters" });
        m_blasClient = m_shares->Register({ .name = "BLAS cache" });
        m_ommClient = m_shares->Register({ .name = "micromaps" });
    }
    // The budget moves slowly, and asking for it costs a call into the driver.
    if (m_slabMemoryQueried == 0u || tick - m_slabMemoryQueried >= 30u) {
        m_slabMemoryQueried = tick;
        rhi::VideoMemoryInfo memory{};
        m_slabMemoryShort = m_shares ? m_shares->Short() : rhi::IsOk(m_device.QueryVideoMemoryInfo(0u, rhi::MemorySegmentGroup::Local, memory)) && memory.budgetBytes != 0u
            && memory.currentUsageBytes > memory.budgetBytes / 20u * 19u;
    }
    // What the frames until a new slab arrives can build, at the size this scene's CLAS have, and what the counted frame took itself.
    const uint64_t clusterBytes = m_stats.cachedClusters < 1024u ? 1843u : std::clamp<uint64_t>(m_stats.clasBytesUsed / m_stats.cachedClusters, 512u, kPageBytes);
    uint64_t room = uint64_t(m_framesInFlight + kSlabRoomFrames) * m_limits.clusterBuildBudget * clusterBytes / kPageBytes + m_stats.clasPagesTakenLastFrame;
    // The room comes and goes and idle clusters leave early, so slabs open and drain all the time.
    if (m_slabStress && tick > 200u) room = (tick / 90u) % 2u != 0u ? room / 2u : 0u;
    m_clasSlabs->Update({ &room, 1u }, tick, m_slabsCountedAt, m_slabMemoryShort);

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (m_idleFrames == 0u || tick - m_idleFramesFromTick >= kIdleFramesEvery) {
        m_frameRate = m_idleFrames == 0u ? 60.0 : double(tick - m_idleFramesFromTick) / std::max(seconds - m_idleFramesFrom, 1e-3);
        m_idleFramesFrom = seconds;
        m_idleFramesFromTick = tick;
    }
    // Sooner than the setting when the shares say so, in finer steps and down to about a second.
    const double idleSeconds = m_shares ? std::min(m_idleSeconds, double(m_shares->IdleMs()) / 1000.0) : m_idleSeconds;
    const uint32_t step = idleSeconds < m_idleSeconds ? 64u : kIdleFramesEvery;
    m_idleFrames = std::clamp(static_cast<uint32_t>(idleSeconds * m_frameRate), 2u * step, 30000u) / step * step;

    m_slabWords.fill(0u);
    m_slabWords[CLOD_RT_SLAB_IDLE_FRAMES] = m_idleFrames;
    m_slabWords[CLOD_RT_SLAB_TICK] = static_cast<uint32_t>(tick);
    m_slabWords[CLOD_RT_SLAB_FLAGS] = (m_clasSlabs->StateOf(0u) == Pool::State::Kept ? CLOD_RT_SLAB_FLAG_TRANSIENT : 0u)
        | (m_clasSlabs->Full() ? CLOD_RT_SLAB_FLAG_FULL : 0u) | ((m_slabMemoryShort && !m_shares) || m_slabStress ? CLOD_RT_SLAB_FLAG_SHORT : 0u)
        | (m_clasSlabs->Draining() ? CLOD_RT_SLAB_FLAG_DRAINING : 0u);
    m_slabWords[CLOD_RT_SLAB_CLAS_PAGES] = static_cast<uint32_t>(m_clasSlabs->SlabBytes() / kPageBytes);
    m_slabWords[CLOD_RT_SLAB_CLAS_COUNT] = m_clasSlabs->SlabCount();
    m_slabWords[CLOD_RT_SLAB_CLAS_FIRST_PAGE] = m_firstCachePage;
    for (uint32_t slab = 0u; slab < m_clasSlabs->SlabCount(); ++slab) {
        const auto state = m_clasSlabs->StateOf(slab);
        m_slabWords[CLOD_RT_SLAB_CLAS_STATES + slab] = state == Pool::State::Open ? CLOD_RT_SLAB_OPEN
            : state == Pool::State::Closing ? CLOD_RT_SLAB_CLOSING : state == Pool::State::Kept ? CLOD_RT_SLAB_KEPT : CLOD_RT_SLAB_NONE;
    }
    if (m_slabStress) {
        // One open slab after another is emptied as if it closed, so that clusters in use move, too.
        std::vector<uint32_t> open;
        for (uint32_t slab = 0u; slab < m_clasSlabs->SlabCount(); ++slab) {
            if (m_slabWords[CLOD_RT_SLAB_CLAS_STATES + slab] == CLOD_RT_SLAB_OPEN) open.push_back(slab);
        }
        if (open.size() > 1u) {
            m_slabWords[CLOD_RT_SLAB_CLAS_STATES + open[(tick / 40u) % open.size()]] = CLOD_RT_SLAB_CLOSING;
            m_slabWords[CLOD_RT_SLAB_FLAGS] |= CLOD_RT_SLAB_FLAG_DRAINING;
        }
    }
    if (const auto line = m_clasSlabs->Report(m_stats.clasBytesUsed + uint64_t(m_firstCachePage) * kPageBytes, m_stats.clasIdleBytes, seconds)) {
        spdlog::info("CLod RT CLAS memory: {}{}", *line, m_slabMemoryShort ? ", the device is short of memory" : "");
    }
    m_stats.clasMappedBytes = m_clasSlabs->Buffer().Figures().mappedBytes;
    if (m_bcSlabs) UpdateBlasSlabs(tick, seconds);
    if (m_shares) {
        const auto report = [](auto& client, const org::SlabBuffer& buffer, uint64_t idleBytes) {
            const org::SlabFigures figures = buffer.Figures();
            client->Report({ .held = figures.mappedBytes + figures.mappingBytes + figures.retiringBytes, .leaving = figures.retiringBytes, .idle = idleBytes });
        };
        report(m_clasClient, m_clasSlabs->Buffer(), m_stats.clasIdleBytes);
        // Kept for a few frames only.
        if (m_bcSlabs) report(m_blasClient, m_bcSlabs->Buffer(), 0u);
        // They go with the clusters they belong to.
        if (m_ommPoolsReady) report(m_ommClient, m_ommArraySlabs->Buffer(), 0u);
    }
}

void CLodRayTracingSystem::UpdateBlasSlabs(uint64_t tick, double seconds) {
    using Pool = org::services::memory::SlabPool;
    // Each class has room for as many new BLASes as a frame asked for of late. What finds none is built into the frame's batch.
    std::array<uint64_t, CLOD_RT_BC_CLASSES> room{};
    for (uint32_t c = 0u; c < room.size(); ++c) room[c] = m_slabStress && (tick / 90u) % 2u == 0u ? 0u : m_bcAsked[c];
    m_bcSlabs->Update(room, tick, m_bcCountedAt, m_slabMemoryShort);
    m_slabWords[CLOD_RT_SLAB_BLAS_BYTES] = m_bcSlabs->SlabBytes();
    std::vector<uint32_t> open;
    for (uint32_t slab = 0u; slab < m_bcSlabs->SlabCount(); ++slab) {
        if (m_bcSlabs->StateOf(slab) != Pool::State::Open) continue;
        m_slabWords[CLOD_RT_SLAB_BLAS_CLASSES + slab] = m_bcSlabs->GroupOf(slab) + 1u;
        if (m_slabStress) open.push_back(slab);
    }
    if (!open.empty()) m_slabWords[CLOD_RT_SLAB_BLAS_CLASSES + open[(tick / 40u) % open.size()]] = 0u;
    uint64_t used = 0u;
    for (uint32_t c = 0u; c < room.size(); ++c) used += m_bcSlabs->Figures(c).live * m_bcClassBytes[c];
    if (const auto line = m_bcSlabs->Report(used, 0u, seconds)) spdlog::info("CLod RT BLAS cache memory: {}", *line);
}

bool CLodRayTracingSystem::OmmArraySize(const std::array<uint32_t, 13>& levelCounts, uint64_t& resultBytes, uint64_t& scratchBytes) {
    if (const auto it = m_ommArraySizes.find(levelCounts); it != m_ommArraySizes.end()) {
        resultBytes = it->second.first;
        scratchBytes = it->second.second;
        return true;
    }
    std::vector<rhi::RayTracingOpacityMicromapHistogramEntry> histogram;
    for (uint32_t level = 0u; level < levelCounts.size(); ++level) {
        if (levelCounts[level] != 0u) histogram.push_back({ levelCounts[level], level, rhi::RayTracingOpacityMicromapFormat::OC1_4State });
    }
    rhi::RayTracingOpacityMicromapArrayInputs inputs{};
    inputs.flags = rhi::RTASBuild_PreferFastTrace;
    inputs.histogram = { histogram.data(), static_cast<uint32_t>(histogram.size()) };
    rhi::AccelerationStructurePrebuildInfo prebuild{};
    if (histogram.empty() || !rhi::IsOk(m_device.GetOpacityMicromapArrayPrebuildInfo(inputs, prebuild))) {
        spdlog::error("CLod RT: no prebuild information for a micromap array");
        return false;
    }
    resultBytes = AlignUp(prebuild.resultDataMaxSizeInBytes, CLOD_RT_OMM_ARRAY_ALIGNMENT);
    scratchBytes = AlignUp(std::max<uint64_t>(prebuild.scratchDataSizeInBytes, 1u), kOmmScratchAlignment);
    m_ommArraySizes.emplace(levelCounts, std::make_pair(resultBytes, scratchBytes));
    return true;
}

void CLodRayTracingSystem::RequestOmmLoads(org::clod::CLodGeometryStore& store, const uint32_t* wanted, uint32_t count) {
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t* const w = wanted + size_t(i) * (kOmmWantedBytes / 4u); // [a slot's name], [the page's entry in its part, clusters, 0, 0]
        const OmmKey key{ w[0], w[1], w[2], w[3] };
        if (!m_ommKnown.insert(key).second) continue;
        OmmSource source{ key, {} };
        if (!store.GetCLodRayTracingRun(key.partPlusOne - 1u, key.group, w[4], w[5], source.run)) {
            m_ommKnown.erase(key); // Its page has gone since. Asked for again while a run needs it.
            continue;
        }
        if (source.run.containerPath.empty()) {
            OmmLoad none{};
            none.source = std::move(source);
            m_ommWaiting.push_back(std::move(none));
            continue;
        }
        SubmitOmmOpen(std::move(source));
    }
}

void CLodRayTracingSystem::SubmitOmmOpen(OmmSource source) {
    {
        std::scoped_lock lock(m_ommMutex);
        ++m_ommOpening;
    }
    const OmmKey key = source.key;
    // Opening goes through the virtual file system and can take milliseconds: never on the frame.
    const bool submitted = org::clod::CLodTaskRunner().SubmitBlockingIo(
        m_ommScope, org::clod::CLodTaskKind::GeometryStreaming, "CLodRT::OmmOpen",
        [this, source = std::move(source)](const org::clod::CLodTaskContext& context) {
            OmmLoad load{};
            load.source = source;
            const uint32_t identity = source.key.identity;
            const std::wstring& containerPath = source.run.containerPath;
            if (!context.StopRequested()) {
                BT_ZONE_SCOPE("CLodRT::OmmOpen");
                const std::wstring path = CLodCache::OpacityMicromapPath(containerPath, identity);
                std::shared_ptr<const CLodCache::OpacityMicromapFile> file;
                bool cached = false;
                {
                    std::scoped_lock lock(m_ommMutex);
                    if (const auto it = m_ommFiles.find(path); it != m_ommFiles.end()) {
                        file = it->second.file;
                        cached = true;
                    }
                }
                if (!cached) {
                    std::string reason;
                    file = CLodCache::OpacityMicromapFile::Open(path, identity, CLodCache::ReadContainerContentHash(containerPath), &reason);
                    if (!file && reason != "no file") {
                        spdlog::warn("CLod RT: ignoring '{}': {}", org::clod::ws2s(std::filesystem::path(path).filename().native()), reason);
                    }
                    else if (!file && std::getenv("ORGCLOD_RT_OMM_LOG_MISSING") != nullptr) {
                        spdlog::info("CLod RT: no micromaps baked: '{}'", org::clod::ws2s(path));
                    }
                    std::scoped_lock lock(m_ommMutex);
                    m_ommFiles.try_emplace(path, OmmFile{ file, 0u, 0u });
                }
                CLodCache::OpacityMicromapGroupView view{};
                const bool inFile = file && file->Group(source.key.group, view);
                load.noneReason = !file ? OmmLoad::NoFile : !inFile ? OmmLoad::NoGroup : OmmLoad::ClusterMismatch;
                if (inFile && view.clusterCount == source.run.groupClusters) {
                    load.none = false;
                    load.descCount = static_cast<uint32_t>(view.descs.size());
                    load.levelCounts = view.levelCounts;
                    load.indices.reserve(source.run.groupOrdinals.size() * CLOD_RT_OMM_INDEX_UNIT_BYTES);
                    for (const uint32_t ordinal : source.run.groupOrdinals) {
                        const auto unit = view.indices.subspan(size_t{ ordinal } * CLOD_RT_OMM_INDEX_UNIT_BYTES, CLOD_RT_OMM_INDEX_UNIT_BYTES);
                        load.indices.insert(load.indices.end(), unit.begin(), unit.end());
                    }
                    const auto descBytes = std::as_bytes(view.descs);
                    load.descs.assign(descBytes.begin(), descBytes.end());
                    load.data.assign(view.data.begin(), view.data.end());
                    load.path = path;
                }
            }
            std::scoped_lock lock(m_ommMutex);
            m_ommLoaded.push_back(std::move(load));
            --m_ommOpening;
        },
        org::clod::CLodTaskLane::Background, [](const org::clod::CLodTaskContext&) {});
    if (!submitted) {
        std::scoped_lock lock(m_ommMutex);
        --m_ommOpening;
        m_ommKnown.erase(key);
    }
}

void CLodRayTracingSystem::ReleaseOmmFile(const std::wstring& path) {
    if (path.empty()) return;
    std::scoped_lock lock(m_ommMutex);
    const auto it = m_ommFiles.find(path);
    if (it == m_ommFiles.end() || it->second.entries == 0u) return;
    if (--it->second.entries == 0u) it->second.idleSince = ++m_ommFileClock;
}

void CLodRayTracingSystem::ReleaseOmmEntries(const uint32_t* released, uint32_t count) {
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t slot = released[i * 4u] & (CLOD_RT_OMM_TABLE_ENTRIES - 1u);
        auto& entry = m_ommTableCpu[slot];
        const OmmKey key{ entry[0], entry[1], entry[2], entry[3] };
        if (key.partPlusOne == 0u || key.partPlusOne == CLOD_RT_OMM_TOMBSTONE || released[i * 4u + 1u] != key.partPlusOne
            || released[i * 4u + 2u] != key.group || released[i * 4u + 3u] != key.stamp) continue; // Not what this side put there.
        OmmSlotAllocation& allocation = m_ommSlotAllocations[slot];
        if (allocation.units != 0u) m_ommIndexSlabs->Free(allocation.firstUnit, allocation.units);
        if (allocation.arrayUnits != 0u) m_ommArraySlabs->Free(allocation.arrayFirst, allocation.arrayUnits);
        ReleaseOmmFile(allocation.path);
        allocation = {};
        entry = { CLOD_RT_OMM_TOMBSTONE };
        m_ommKnown.erase(key);
        ++m_stats.ommReleasedTotal;
        m_ommFreedSinceRetry = true;
    }
}

bool CLodRayTracingSystem::InsertOmmEntry(const OmmKey& key, uint32_t indexUnit, uint32_t arrayUnit) {
    // Its own slot if it has one, else the first free or acknowledged tombstone on its probe sequence.
    uint32_t free = CLOD_RT_CACHE_INVALID;
    uint32_t slot = OmmHash(key.partPlusOne, key.group, key.stamp, key.identity);
    for (uint32_t probe = 0u; probe < CLOD_RT_OMM_TABLE_PROBES; ++probe) {
        const auto& existing = m_ommTableCpu[slot];
        if (OmmKey{ existing[0], existing[1], existing[2], existing[3] } == key) {
            free = slot;
            break;
        }
        if ((existing[0] == 0u || existing[0] == CLOD_RT_OMM_TOMBSTONE) && free == CLOD_RT_CACHE_INVALID) free = slot;
        if (existing[0] == 0u) break;
        slot = (slot + 1u) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u);
    }
    if (free != CLOD_RT_CACHE_INVALID) {
        m_ommTableCpu[free] = { key.partPlusOne, key.group, key.stamp, key.identity, indexUnit, arrayUnit, 0u, 0u };
        m_ommTableWrites.push_back(free);
        m_ommInsertedSlot = free;
        return true;
    }
    static bool logged = false;
    if (!logged) {
        spdlog::warn("CLod RT: the micromap table has no room near part {} group {}; more runs trace alpha in any-hit", key.partPlusOne - 1u, key.group);
        logged = true;
    }
    return false;
}

void CLodRayTracingSystem::StageOmmLoads() {
    if (m_ommStaged) return; // Last frame's staging was never recorded: its upload slice is still pending.
    {
        std::scoped_lock lock(m_ommMutex);
        for (OmmLoad& load : m_ommLoaded) m_ommWaiting.push_back(std::move(load));
        m_ommLoaded.clear();
        // Files no loaded group needs: the most recently used few stay open.
        uint32_t idle = 0u;
        for (const auto& [path, file] : m_ommFiles) idle += file.file && file.entries == 0u ? 1u : 0u;
        if (idle > m_limits.ommIdleFiles + m_limits.ommIdleFiles / 4u) {
            std::vector<uint64_t> ages;
            for (const auto& [path, file] : m_ommFiles) {
                if (file.file && file.entries == 0u) ages.push_back(file.idleSince);
            }
            std::nth_element(ages.begin(), ages.begin() + (idle - m_limits.ommIdleFiles), ages.end());
            const uint64_t cutoff = ages[idle - m_limits.ommIdleFiles];
            for (auto it = m_ommFiles.begin(); it != m_ommFiles.end();) {
                if (it->second.file && it->second.entries == 0u && it->second.idleSince < cutoff) it = m_ommFiles.erase(it);
                else ++it;
            }
        }
        uint32_t open = 0u;
        for (const auto& [path, file] : m_ommFiles) open += file.file ? 1u : 0u;
        m_stats.ommFilesOpen = open;
        m_stats.ommPending = m_ommOpening + static_cast<uint32_t>(m_ommWaiting.size());
    }
    if (m_ommPoolsReady) {
        const uint64_t tick = uint64_t(m_frame) + 1u;
        const bool arrays = m_ommArraySlabs->Update(tick, m_slabMemoryShort);
        const bool indices = m_ommIndexSlabs->Update(tick, m_slabMemoryShort);
        m_ommFreedSinceRetry = m_ommFreedSinceRetry || arrays || indices;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (const auto line = m_ommArraySlabs->Report(seconds)) spdlog::info("CLod RT micromap array memory: {}", *line);
        if (const auto line = m_ommIndexSlabs->Report(seconds)) spdlog::info("CLod RT micromap index memory: {}", *line);
    }
    // Loads that found no room, once something was freed or memory arrived.
    if (m_ommFreedSinceRetry && !m_ommRetries.empty()) {
        const size_t batch = std::min<size_t>(m_ommRetries.size(), 256u);
        for (size_t i = m_ommRetries.size() - batch; i < m_ommRetries.size(); ++i) {
            SubmitOmmOpen(std::move(m_ommRetries[i]));
        }
        m_ommRetries.resize(m_ommRetries.size() - batch);
        m_ommFreedSinceRetry = false;
    }
    const uint64_t sliceBase = SliceOffset(m_ommUploadSliceBytes, m_frame % m_framesInFlight);
    size_t done = 0u;
    for (; done < m_ommWaiting.size(); ++done) {
        if (m_ommTableWrites.size() >= m_limits.ommTableWritesPerFrame) break;
        OmmLoad& load = m_ommWaiting[done];
        const OmmKey key = load.source.key;
        const uint32_t clusters = static_cast<uint32_t>(load.source.run.groupOrdinals.size());
        if (!load.none && !EnsureOmmPools()) load.none = true;
        if (load.none) {
            if (!InsertOmmEntry(key, CLOD_RT_OMM_NONE, CLOD_RT_OMM_NONE)) m_ommKnown.erase(key);
            ++m_stats.ommGroupsWithout;
            ++m_stats.ommWithoutReasons[load.noneReason];
            continue;
        }
        const uint64_t indexBytes = load.indices.size();
        const uint64_t descsBytes = load.descs.size();
        const uint64_t uploadBytes = AlignUp(indexBytes, kOmmUploadAlignment) + AlignUp(descsBytes, kOmmUploadAlignment) + AlignUp(load.data.size(), kOmmUploadAlignment);
        const bool hasArray = load.descCount != 0u;
        uint64_t arrayBytes = 0u;
        uint64_t scratchBytes = 0u;
        if (uploadBytes > m_limits.ommUploadBytesPerFrame || clusters > m_ommIndexSlabs->MostUnits()
            || (hasArray && (!OmmArraySize(load.levelCounts, arrayBytes, scratchBytes) || scratchBytes > m_ommScratch->GetSize()
                || arrayBytes / CLOD_RT_OMM_ARRAY_ALIGNMENT > m_ommArraySlabs->MostUnits()))) {
            if (!InsertOmmEntry(key, CLOD_RT_OMM_NONE, CLOD_RT_OMM_NONE)) m_ommKnown.erase(key); // Never fits: any-hit instead of waiting forever.
            ++m_stats.ommGroupsWithout;
            ++m_stats.ommWithoutReasons[OmmLoad::TooLarge];
            continue;
        }
        if (m_ommUploadBytes + uploadBytes > m_limits.ommUploadBytesPerFrame || m_ommScratchUsed + scratchBytes > m_ommScratch->GetSize()) break; // Next frame.
        const uint32_t arrayUnits = static_cast<uint32_t>(arrayBytes / CLOD_RT_OMM_ARRAY_ALIGNMENT);
        const auto indexPlace = m_ommIndexSlabs->Allocate(clusters);
        const auto arrayPlace = hasArray ? m_ommArraySlabs->Allocate(arrayUnits) : std::optional<uint32_t>(0u);
        if (!indexPlace || !arrayPlace) {
            if (indexPlace) m_ommIndexSlabs->Free(*indexPlace, clusters);
            if (hasArray && arrayPlace) m_ommArraySlabs->Free(*arrayPlace, arrayUnits);
            if ((indexPlace || !m_ommIndexSlabs->Full()) && (arrayPlace || !m_ommArraySlabs->Full())) break; // Memory comes within some frames.
            // Full: the GPU retires idle groups' micromaps while this waits, and it is loaded again once some are freed.
            if (m_ommRetries.size() < m_limits.ommRetryCapacity) {
                m_ommRetries.push_back(std::move(load.source));
            }
            else {
                m_ommKnown.erase(key); // Asked for again while a run needs it.
            }
            continue;
        }
        const uint32_t firstUnit = *indexPlace;
        const uint32_t arrayFirst = *arrayPlace;
        uint8_t* upload = m_ommUpload.mapped + sliceBase;
        const uint64_t indicesOffset = m_ommUploadBytes;
        const uint64_t descsOffset = indicesOffset + AlignUp(indexBytes, kOmmUploadAlignment);
        const uint64_t dataOffset = descsOffset + AlignUp(descsBytes, kOmmUploadAlignment);
        if (!InsertOmmEntry(key, firstUnit, hasArray ? arrayFirst : CLOD_RT_OMM_NONE)) {
            m_ommIndexSlabs->Free(firstUnit, clusters);
            if (hasArray) m_ommArraySlabs->Free(arrayFirst, arrayUnits);
            m_ommKnown.erase(key);
            continue;
        }
        m_ommSlotAllocations[m_ommInsertedSlot] = { firstUnit, clusters, arrayFirst, hasArray ? arrayUnits : 0u, load.path };
        {
            std::scoped_lock lock(m_ommMutex);
            if (const auto it = m_ommFiles.find(load.path); it != m_ommFiles.end()) ++it->second.entries;
            else m_ommSlotAllocations[m_ommInsertedSlot].path.clear();
        }
        std::memcpy(upload + indicesOffset, load.indices.data(), indexBytes);
        if (hasArray) {
            std::memcpy(upload + descsOffset, load.descs.data(), descsBytes);
            std::memcpy(upload + dataOffset, load.data.data(), load.data.size());
            OmmArrayBuild build{};
            build.destination = m_ommArrayPool.address + uint64_t(arrayFirst) * CLOD_RT_OMM_ARRAY_ALIGNMENT;
            build.scratchOffset = m_ommScratchUsed;
            build.descsOffset = sliceBase + descsOffset;
            build.dataOffset = sliceBase + dataOffset;
            build.count = load.descCount;
            build.levelCounts = load.levelCounts;
            m_ommBuilds.push_back(build);
            m_ommScratchUsed += scratchBytes;
        }
        m_ommCopies.push_back({ sliceBase + indicesOffset, firstUnit, clusters });
        m_ommUploadBytes += uploadBytes;
        ++m_stats.ommGroupsLoaded;
        m_stats.ommMicromapsTotal += load.descCount;
        m_stats.ommUploadBytesTotal += uploadBytes;
    }
    m_ommWaiting.erase(m_ommWaiting.begin(), m_ommWaiting.begin() + static_cast<ptrdiff_t>(done));
    m_stats.ommArrayBytesUsed = m_ommPoolsReady ? uint64_t(m_ommArraySlabs->UsedUnits()) * CLOD_RT_OMM_ARRAY_ALIGNMENT : 0u;
    m_stats.ommIndexUnitsUsed = m_ommPoolsReady ? m_ommIndexSlabs->UsedUnits() : 0u;
    m_stats.ommRetries = static_cast<uint32_t>(m_ommRetries.size());
    // Pressure: the GPU retires idle groups' micromaps until loads find room again.
    m_ommPressure = !m_ommRetries.empty()
        || m_stats.ommArrayBytesUsed * 10u > m_limits.ommArrayPoolBytes * 9u
        || uint64_t(m_stats.ommIndexUnitsUsed) * 10u > uint64_t(m_limits.ommIndexUnits) * 9u;
    m_stats.ommPressure = m_ommPressure;
    // Now and then once around the table for those nothing has used for longer than a CLAS is ever kept.
    const uint32_t every = m_slabStress ? 64u : kOmmSweepFrames, age = m_slabStress ? 60u : m_idleFrames * 2u;
    const bool sweep = m_ommPoolsReady && m_stats.ommIndexUnitsUsed != 0u && m_frame % every < CLOD_RT_OMM_TABLE_ENTRIES / CLOD_RT_OMM_RETIRE_WINDOW_MAX;
    m_ommRetire = m_ommPressure || sweep ? CLOD_RT_OMM_RETIRE_WINDOW_MAX | (m_ommPressure ? m_protectedFrames : age) << 16u : 0u;
    m_ommStaged = true;
}

void CLodRayTracingSystem::RecordOmmUploads(rhi::CommandList& commands, rhi::Resource scratch) {
    if (!m_ommEnabled || !m_ommStaged) return;
    const uint64_t sliceBase = SliceOffset(m_ommUploadSliceBytes, m_frame % m_framesInFlight);
    uint8_t* upload = m_ommUpload.mapped + sliceBase;
    const uint64_t writesOffset = m_limits.ommUploadBytesPerFrame;

    // The table: copies, so the GPU sees an entry only once this frame has built what it names. Runs that wait for it find it there (Evict).
    for (size_t i = 0; i < m_ommTableWrites.size(); ++i) {
        std::memcpy(upload + writesOffset + i * CLOD_RT_OMM_SLOT_BYTES, m_ommTableCpu[m_ommTableWrites[i]].data(), CLOD_RT_OMM_SLOT_BYTES);
    }

    // Declared by the CLAS pass as unordered access (the table) and a build input (the index pool).
    Transition(commands, { m_ommTable.Handle() }, kUav, kCopyDest);
    if (m_ommPoolsReady) Transition(commands, { m_ommIndexPool.Handle() }, kBuildInput, kCopyDest);
    for (size_t i = 0; i < m_ommTableWrites.size(); ++i) {
        commands.CopyBufferRegion(m_ommTable.Handle(), uint64_t(m_ommTableWrites[i]) * CLOD_RT_OMM_SLOT_BYTES, m_ommUpload.Handle(),
            sliceBase + writesOffset + i * CLOD_RT_OMM_SLOT_BYTES, CLOD_RT_OMM_SLOT_BYTES);
    }
    for (const OmmIndexCopy& copy : m_ommCopies) {
        commands.CopyBufferRegion(m_ommIndexPool.Handle(), uint64_t(copy.firstUnit) * CLOD_RT_OMM_INDEX_UNIT_BYTES, m_ommUpload.Handle(),
            copy.uploadOffset, uint64_t(copy.units) * CLOD_RT_OMM_INDEX_UNIT_BYTES);
    }
    Transition(commands, { m_ommTable.Handle() }, kCopyDest, kUav);
    if (m_ommPoolsReady) Transition(commands, { m_ommIndexPool.Handle() }, kCopyDest, kBuildInput);

    if (!m_ommBuilds.empty()) {
        // Straight from the upload heap (a copy source to the graph, which leaves upload heaps as they are).
        std::vector<std::vector<rhi::RayTracingOpacityMicromapHistogramEntry>> histograms(m_ommBuilds.size());
        std::vector<rhi::RayTracingOpacityMicromapArrayBuildDesc> builds(m_ommBuilds.size());
        for (size_t i = 0; i < m_ommBuilds.size(); ++i) {
            const OmmArrayBuild& array = m_ommBuilds[i];
            for (uint32_t level = 0u; level < array.levelCounts.size(); ++level) {
                if (array.levelCounts[level] != 0u) histograms[i].push_back({ array.levelCounts[level], level, rhi::RayTracingOpacityMicromapFormat::OC1_4State });
            }
            rhi::RayTracingOpacityMicromapArrayBuildDesc& build = builds[i];
            build.inputs.flags = rhi::RTASBuild_PreferFastTrace;
            build.inputs.histogram = { histograms[i].data(), static_cast<uint32_t>(histograms[i].size()) };
            build.inputBuffer = { m_ommUpload.Handle(), array.dataOffset };
            build.perOmmDescs = { m_ommUpload.Handle(), array.descsOffset, uint64_t(array.count) * sizeof(CLodCache::OpacityMicromapDesc), sizeof(CLodCache::OpacityMicromapDesc) };
            build.destination = { m_ommArrayPool.Handle(), array.destination - m_ommArrayPool.address };
            build.scratch = { scratch.GetHandle(), array.scratchOffset };
        }
        commands.BuildOpacityMicromapArrays(builds.data(), static_cast<uint32_t>(builds.size()));
        Transition(commands, { m_ommArrayPool.Handle() }, kAsWritten, kAsRead); // This pass's CLAS builds read them.
    }
    m_ommBuilds.clear();
    m_ommCopies.clear();
    m_ommTableWrites.clear();
    m_ommUploadBytes = 0u;
    m_ommScratchUsed = 0u;
    m_ommStaged = false;
}

void CLodRayTracingSystem::LogStats() {
    BT_ZONE_SCOPE("CLodRT::LogStats");
    const Stats& s = m_stats;
    spdlog::info(
        "CLod RT: instances={} (TLAS rows {}, {} clipped in all) untraversed={} BLASes={} clusters={} list={} (dropped {} instances, {} clusters, {} BLASes) CLAS {} of {} MiB ({} groups, {} clusters, {:.0f}% of page space unused), free pages={} chunks={} entries={}, built={} freed={} | "
        "last frame: requests={} admitted={} built={} clusters, cached={} transient={} ({} clusters) refused={} evicted={} (stale {}), no CLAS: not built={} discarded={} ({} clusters) missing clusters={} | "
        "evicted {} transient clusters {} not built {} discarded {} missing clusters {} in all, keep age={} | "
        "GPU ms: count {:.2f} cache+CLAS {:.2f} allocate {:.2f} place {:.2f} BLAS {:.2f} instances {:.2f} TLAS {:.2f}",
        s.instances, s.tlasBuildRows, s.clippedInstancesTotal, s.coarseConsumers, s.distinctBlases, s.clustersInBvh, s.listClusters, s.droppedInstances, s.droppedClusters, s.droppedBlases,
        s.clasBytesUsed >> 20u, s.clasPoolBytes >> 20u, s.cachedGroups, s.cachedClusters, s.packingWaste * 100.0f, s.freePages, s.freeChunks, s.freeEntries,
        s.clasBuildsTotal, s.clasFreedTotal,
        s.requestsLastFrame, s.admittedLastFrame, s.clasBuildsLastFrame, s.persistentLastFrame, s.transientLastFrame, s.transientClustersLastFrame, s.refusedLastFrame,
        s.evictedLastFrame, s.staleLastFrame, s.notBuiltLastFrame, s.discardedLastFrame, s.discardedClustersLastFrame, s.missingClustersLastFrame,
        s.evictedTotal, s.transientClustersTotal, s.notBuiltTotal, s.discardedTotal, s.missingClustersTotal, s.keepAge,
        s.msCount, s.msClasBuild, s.msAllocate, s.msPlace, s.msBlasBuild, s.msWriteInstances, s.msTlasBuild);
    if (m_bcEnabled) {
        spdlog::info("CLod RT BLAS cache: last frame reused={} built into blocks={} built into the batch={} (can't keep {}, no room {}) evicted={} entries={}",
            s.bcHits, s.bcBuilt, s.bcBatch, s.bcUncacheable, s.bcNoRoom, s.bcEvicted, s.bcLive);
        std::string used;
        uint64_t usedBytes = 0u;
        for (uint32_t c = 0; c < m_bcClassBlocks.size(); ++c) {
            const auto& figures = m_bcSlabs->Figures(c);
            used += std::to_string(figures.live) + "/" + std::to_string(figures.capacity) + " ";
            usedBytes += figures.live * m_bcClassBytes[c];
        }
        spdlog::info("CLod RT BLAS cache blocks in use per class (1..65536 clusters), {} MiB: {}", usedBytes >> 20u, used);
    }
    if (m_partitionedTlas) {
        spdlog::info("CLod RT partitioned TLAS: last frame writes={} updates={} retired={} dropped={} | partitions {} of {} ({} instances each at most, {} m cells), global partition {}, free slots {}",
            s.ptlasWrites, s.ptlasUpdates, s.ptlasRetired, s.ptlasDropped, s.ptlasPartitions, m_ptlasPartitions, m_ptlasPartitionCapacity, m_ptlasCellSize,
            s.ptlasGlobal, s.ptlasFreeSlots);
    }
    if (s.validationChecked != 0u) {
        spdlog::info("CLod RT validation: {} listed clusters compared, {} disagree with their group, {} with their CLAS", s.validationChecked,
            s.validationListMismatches, s.validationClasMismatches);
    }
    if (m_ommEnabled) {
        spdlog::info("CLod RT micromaps: runs loaded={} without={} (no container {}, no file {}, not in file {}, cluster mismatch {}, too large {}) pending={} waiting for room={} released={} pressure={} rebuilt last frame={} micromaps={} uploaded {} MiB, arrays {} of {} MiB, index clusters {} of {}, files {} | instances alpha={} with={} disabled={}",
            s.ommGroupsLoaded, s.ommGroupsWithout, s.ommWithoutReasons[0], s.ommWithoutReasons[1], s.ommWithoutReasons[2], s.ommWithoutReasons[3],
            s.ommWithoutReasons[4], s.ommPending, s.ommRetries, s.ommReleasedTotal, s.ommPressure, s.rebuiltLastFrame, s.ommMicromapsTotal, s.ommUploadBytesTotal >> 20u,
            s.ommArrayBytesUsed >> 20u, m_limits.ommArrayPoolBytes >> 20u, s.ommIndexUnitsUsed, m_limits.ommIndexUnits, s.ommFilesOpen,
            s.alphaInstances, s.ommInstances, s.ommDisabledInstances);
    }
    if (s.comparisonValid) {
        const auto& c = s.comparison;
        spdlog::info(
            "CLod RT compare: match={} differentTriangle={} differentCluster={} differentInstance={} rayMissed={} rasterMissed={} bothMissed={} depthClose={} farther={} nearer={} notCovered={} differentInstanceAlpha={} differentInstanceDoubleSided={}",
            c[CLOD_RT_STAT_BOTH_HIT_MATCH], c[CLOD_RT_STAT_DIFFERENT_TRIANGLE], c[CLOD_RT_STAT_DIFFERENT_CLUSTER], c[CLOD_RT_STAT_DIFFERENT_INSTANCE],
            c[CLOD_RT_STAT_RAY_MISSED_RASTER_HIT], c[CLOD_RT_STAT_RAY_HIT_RASTER_MISSED], c[CLOD_RT_STAT_BOTH_MISSED], c[CLOD_RT_STAT_DEPTH_WITHIN_TOLERANCE],
            c[CLOD_RT_STAT_RAY_HIT_FARTHER], c[CLOD_RT_STAT_RAY_HIT_NEARER], c[CLOD_RT_STAT_RASTER_NOT_COVERED],
            c[CLOD_RT_STAT_DIFFERENT_INSTANCE_RASTER_ALPHA], c[CLOD_RT_STAT_DIFFERENT_INSTANCE_RASTER_DOUBLE_SIDED]);
    }
}

void CLodRayTracingSystem::RecordCache(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneTransients& transients) {
    auto& commands = recording.Commands();
    // As this pass bound them (SceneTransients), not where the objects are now.
    const rhi::Resource arena = recording.Resolve(transients.buildArena), scratch = recording.Resolve(transients.buildScratch);
    const uint32_t budget = m_limits.clusterBuildBudget;
    org::modules::record::MiscConstants cache = CacheConstants();
    const auto dispatch = [&](const org::modules::ModulePipeline& pipeline, uint32_t threads, uint32_t groupWidth) {
        recording.BindComputePipeline(pipeline);
        org::modules::record::PushMiscConstants(recording, cache);
        commands.Dispatch((threads + groupWidth - 1u) / groupWidth, 1u, 1u);
    };

    // Count's demand and marks, last frame's placing.
    GlobalUavBarrier(commands);
    dispatch(pipelines.cacheCollect, CLOD_RT_CACHE_GROUP_THREADS, CLOD_RT_CACHE_GROUP_THREADS);
    GlobalUavBarrier(commands);
    if (m_ommEnabled && cache[CLOD_RT_CACHE_OMM_RETIRE] != 0u) {
        dispatch(pipelines.cacheOmmMark, m_limits.maxEntries, 256u);
        GlobalUavBarrier(commands);
        dispatch(pipelines.cacheOmmRetire, CLOD_RT_OMM_RETIRE_WINDOW_MAX, 64u);
        GlobalUavBarrier(commands);
    }
    for (const auto& [pipeline, threads] : { std::pair{ &pipelines.cacheCountPages, m_pageCount }, std::pair{ &pipelines.cachePlacePages, 64u },
             std::pair{ &pipelines.cacheListPages, m_pageCount } }) {
        dispatch(*pipeline, threads, 64u);
        GlobalUavBarrier(commands);
    }
    dispatch(pipelines.cacheEvict, m_limits.maxEntries, 64u);
    GlobalUavBarrier(commands);
    dispatch(pipelines.cacheAdmit, CLOD_RT_CACHE_GROUP_THREADS, CLOD_RT_CACHE_GROUP_THREADS);
    GlobalUavBarrier(commands);
    dispatch(pipelines.cacheAssign, CLOD_RT_CACHE_GROUP_THREADS, CLOD_RT_CACHE_GROUP_THREADS);
    GlobalUavBarrier(commands);
    dispatch(pipelines.cacheArgs, budget, 64u);
    // The build reads its arguments and their count. The arena, scratch and destination arrays are this pass's alone.
    Transition(commands, { m_buildArgs.Handle(), m_cacheCtrl.Handle() }, kUav, kBuildInput);

    rhi::RayTracingClusterTriangleInputsDesc triangles{};
    triangles.vertexFormat = rhi::RayTracingClusterVertexFormat::Float32x3;
    triangles.indexFormat = rhi::RayTracingClusterIndexFormat::Uint8;
    triangles.maxClusterTriangleCount = kMaxClusterTriangles;
    triangles.maxClusterVertexCount = kMaxClusterVertices;
    triangles.maxTotalTriangleCount = kMaxClusterTriangles * budget;
    triangles.maxTotalVertexCount = kMaxClusterVertices * budget;
    if (m_ommEnabled) {
        triangles.opacityMicromapIndexFormat = rhi::RayTracingClusterIndexFormat::Uint32;
        triangles.maxOpacityMicromapIndicesPerCluster = kMaxClusterTriangles;
    }
    rhi::RayTracingRtasOperationDesc build{};
    build.inputs.allowOpacityMicromaps = m_ommEnabled;
    build.inputs.operationType = rhi::RayTracingRtasOperationType::BuildTriangleCluster;
    build.inputs.operationMode = rhi::RayTracingRtasOperationMode::ImplicitDestinations;
    build.inputs.flags = rhi::RTASBuild_PreferFastTrace;
    build.inputs.maxAccelerationStructureCount = budget;
    build.inputs.triangleClusters = &triangles;
    build.batched.dstImplicitData = { arena.GetHandle(), 0u };
    build.batched.scratchData = { scratch.GetHandle(), 0u };
    build.batched.dstAddressesArray = { m_arenaAddresses.Handle(), 0u, m_arenaAddresses.bytes, 8u };
    build.batched.dstSizesArray = { m_arenaSizes.Handle(), 0u, m_arenaSizes.bytes, 8u };
    build.batched.srcInfosArray = { m_buildArgs.Handle(), 0u, m_buildArgs.bytes, m_clusterInfoStride };
    build.batched.srcInfosCount = { m_cacheCtrl.Handle(), CLOD_RT_CTRL_BUILD_ARG_COUNT * 4u };
    commands.ExecuteIndirectRtasOperations(&build, 1u);
    // Pack reads where the build put each CLAS and how large it is, and writes the control words again.
    Transition(commands, { m_arenaAddresses.Handle(), m_arenaSizes.Handle() }, kBuildOutput, kBuildInput);
    Transition(commands, { m_cacheCtrl.Handle() }, kBuildInput, kUav);

    dispatch(pipelines.cachePack, CLOD_RT_CACHE_GROUP_THREADS, CLOD_RT_CACHE_GROUP_THREADS);
    // The move reads pack's arguments, destinations and count, the CLAS just built, and the scratch the build used.
    Transition(commands, { m_moveArgs.Handle(), m_moveDestinations.Handle(), m_cacheCtrl.Handle() }, kUav, kBuildInput);
    Transition(commands, { arena.GetHandle() }, kAsWritten, kAsRead);
    Transition(commands, { scratch.GetHandle() }, kBuildOutput, kBuildOutput);

    rhi::RayTracingClusterMovesDesc moves{};
    moves.type = rhi::RayTracingClusterAccelerationStructureType::TriangleCluster;
    moves.noMoveOverlap = true;
    moves.maxMovedBytes = m_arenaBytes;
    rhi::RayTracingRtasOperationDesc move{};
    move.inputs.operationType = rhi::RayTracingRtasOperationType::MoveObjects;
    move.inputs.operationMode = rhi::RayTracingRtasOperationMode::ExplicitDestinations;
    move.inputs.maxAccelerationStructureCount = budget;
    move.inputs.moveObjects = &moves;
    move.inputs.allowOpacityMicromaps = m_ommEnabled;
    move.batched.scratchData = { scratch.GetHandle(), 0u };
    move.batched.dstAddressesArray = { m_moveDestinations.Handle(), 0u, m_moveDestinations.bytes, 8u };
    move.batched.srcInfosArray = { m_moveArgs.Handle(), 0u, m_moveArgs.bytes, sizeof(rhi::PackedRayTracingClusterMoveObjectsInfo) };
    move.batched.srcInfosCount = { m_cacheCtrl.Handle(), CLOD_RT_CTRL_MOVE_COUNT * 4u };
    commands.ExecuteIndirectRtasOperations(&move, 1u);
    // Left as build inputs (DeclareSceneClas): the arguments, destinations, arena addresses and sizes, control words.
}

org::modules::record::MiscConstants CLodRayTracingSystem::CacheConstants() const {
    org::modules::record::MiscConstants cache{};
    cache[CLOD_RT_CACHE_RUN_ROWS_UAV] = m_runRows.uav;
    cache[CLOD_RT_CACHE_CTRL_UAV] = m_cacheCtrl.uav;
    cache[CLOD_RT_CACHE_ENTRIES_UAV] = m_cacheEntries.uav;
    cache[CLOD_RT_CACHE_PAGE_NEXT_UAV] = m_pageNext.uav;
    cache[CLOD_RT_CACHE_QUEUES_UAV] = m_cacheQueues.uav;
    cache[CLOD_RT_CACHE_REQUESTS_UAV] = m_requests.uav;
    cache[CLOD_RT_CACHE_DEMAND_UAV] = m_demand.uav;
    cache[CLOD_RT_CACHE_REQUEST_CAPACITY] = m_limits.requestCapacity;
    cache[CLOD_RT_CACHE_RANGES_UAV] = m_cacheRanges.uav;
    cache[CLOD_RT_CACHE_PENDING_UAV] = m_cachePending.uav;
    cache[CLOD_RT_CACHE_ARGS_UAV] = m_buildArgs.uav;
    cache[CLOD_RT_CACHE_CLAS_INFO_UAV] = m_clasInfo.uav;
    cache[CLOD_RT_CACHE_CLAS_ADDRESSES_UAV] = m_clasAddresses.uav;
    cache[CLOD_RT_CACHE_SLOT_OMM_KEYS_UAV] = m_slotOmmKeys.uav;
    cache[CLOD_RT_CACHE_ARENA_ADDRESSES_SRV] = m_arenaAddresses.srv;
    cache[CLOD_RT_CACHE_ARENA_SIZES_SRV] = m_arenaSizes.srv;
    cache[CLOD_RT_CACHE_OMM_USED_UAV] = m_ommUsed.uav;
    cache[CLOD_RT_CACHE_PACK_SCRATCH_UAV] = m_packScratch.uav;
    cache[CLOD_RT_CACHE_PAGE_REFS_UAV] = m_pageRefs.uav;
    cache[CLOD_RT_CACHE_MOVE_ARGS_UAV] = m_moveArgs.uav;
    cache[CLOD_RT_CACHE_MOVE_DESTINATIONS_UAV] = m_moveDestinations.uav;
    cache[CLOD_RT_CACHE_SLAB_ADDRESSES_SRV] = m_slabAddresses.srv;
    cache[CLOD_RT_CACHE_SLAB_TABLE_UAV] = m_slabTable.uav;
    cache[CLOD_RT_CACHE_POOL_LOW] = Low(m_clasPool.address);
    cache[CLOD_RT_CACHE_POOL_HIGH] = High(m_clasPool.address);
    cache[CLOD_RT_CACHE_BUDGET] = m_limits.clusterBuildBudget;
    // Slice 0's transient arena and CLAS IDs: a frame's slice is frame % (CLOD_RT_CACHE_PROTECTED_FRAMES + 1) of the per-frame
    // buffer's frame number, which the shaders add (rayTracingSceneBuild.hlsl), so the constants are the same every frame.
    cache[CLOD_RT_CACHE_TRANSIENT_ARENA_UNIT] = 0u;
    cache[CLOD_RT_CACHE_TRANSIENT_ARENA_UNITS] = static_cast<uint32_t>(m_transientSliceBytes / CLOD_RT_CACHE_UNIT_BYTES);
    cache[CLOD_RT_CACHE_PROTECTED_FRAMES] = m_protectedFrames;
    cache[CLOD_RT_CACHE_PAGE_COUNT] = m_pageCount;
    cache[CLOD_RT_CACHE_CHUNK_COUNT] = m_chunkCount;
    cache[CLOD_RT_CACHE_ENTRY_COUNT] = m_limits.maxEntries;
    cache[CLOD_RT_CACHE_OMM_ACTIVE] = OpacityMicromapsActive() ? 1u : 0u;
    cache[CLOD_RT_CACHE_COUNTERS_UAV] = m_counters.uav;
    cache[CLOD_RT_CACHE_OMM_TABLE_UAV] = m_ommTable.uav;
    cache[CLOD_RT_CACHE_OMM_WANTED_UAV] = m_ommWanted.uav;
    cache[CLOD_RT_CACHE_OMM_REBUILD_SRV] = m_ommRebuild.srv;
    cache[CLOD_RT_CACHE_OMM_REBUILD_CAPACITY] = m_limits.ommRebuildsPerFrame;
    cache[CLOD_RT_CACHE_OMM_INDEX_POOL_LOW] = Low(m_ommIndexPool.address);
    cache[CLOD_RT_CACHE_OMM_INDEX_POOL_HIGH] = High(m_ommIndexPool.address);
    cache[CLOD_RT_CACHE_OMM_ARRAY_POOL_LOW] = Low(m_ommArrayPool.address);
    cache[CLOD_RT_CACHE_OMM_ARRAY_POOL_HIGH] = High(m_ommArrayPool.address);
    cache[CLOD_RT_CACHE_OMM_REBUILD_UAV] = m_ommRebuild.uav;
    cache[CLOD_RT_CACHE_OMM_RELEASE_UAV] = m_ommRelease.uav;
    cache[CLOD_RT_CACHE_OMM_RETIRE] = OpacityMicromapsActive() ? m_ommRetire : 0u;
    cache[CLOD_RT_CACHE_TRANSIENT_ID_BASE] = m_chunkCount * CLOD_RT_CACHE_CHUNK_IDS;
    cache[CLOD_RT_CACHE_MAX_KEEP_AGE] = m_limits.maxKeepAge;
    // Two frames of 4,096 cluster builds at 3 KiB a cluster: a usual frame's need, not a burst's.
    cache[CLOD_RT_CACHE_WATERMARK_PAGES] = std::min<uint32_t>(m_pageCount / 4u, 4096u * 2u * 24u / CLOD_RT_CACHE_PAGE_UNITS);
    return cache;
}

org::modules::record::MiscConstants CLodRayTracingSystem::SceneConstants(const SceneInputs& inputs) const {
    org::modules::record::MiscConstants scene{};
    scene[CLOD_RT_SCENE_CLUSTERS_SRV] = inputs.clustersSrv;
    scene[CLOD_RT_SCENE_CLUSTER_COUNTER_SRV] = inputs.counterSrv;
    scene[CLOD_RT_SCENE_CLUSTER_CAPACITY] = std::min(inputs.clusterCapacity, m_limits.maxClustersInBvh);
    scene[CLOD_RT_SCENE_REFERENCE_CAPACITY] = m_limits.maxClusterReferences;
    scene[CLOD_RT_SCENE_BLAS_CAPACITY] = m_limits.maxBlases;
    scene[CLOD_RT_SCENE_DRAW_TABLE_UAV] = m_drawTable.uav;
    scene[CLOD_RT_SCENE_DRAW_TABLE_ENTRIES] = m_limits.maxDrawRecords + m_limits.maxPlacements;
    scene[CLOD_RT_SCENE_DRAW_KEYS] = m_limits.maxDrawRecords;
    scene[CLOD_RT_SCENE_CLUSTER_SIDE_BAND_SRV] = inputs.sideBandSrv;
    scene[CLOD_RT_SCENE_INSTANCE_ROWS_UAV] = m_instanceRows.uav;
    scene[CLOD_RT_SCENE_INSTANCE_LIST_UAV] = m_instanceList.uav;
    scene[CLOD_RT_SCENE_COUNTERS_UAV] = m_counters.uav;
    scene[CLOD_RT_SCENE_INSTANCE_CAPACITY] = m_limits.maxInstances;
    scene[CLOD_RT_SCENE_BLAS_ARGS_UAV] = m_blasArgs.uav;
    scene[CLOD_RT_SCENE_ADDRESS_ARRAY_UAV] = m_blasAddressArray.uav;
    scene[CLOD_RT_SCENE_ADDRESS_ARRAY_LOW] = Low(m_blasAddressArray.address);
    scene[CLOD_RT_SCENE_ADDRESS_ARRAY_HIGH] = High(m_blasAddressArray.address);
    scene[CLOD_RT_SCENE_MAX_CLUSTERS_PER_INSTANCE] = m_limits.maxClustersPerInstance;
    scene[CLOD_RT_SCENE_RUN_ROWS_UAV] = m_runRows.uav;
    scene[CLOD_RT_SCENE_CLUSTER_ROWS_UAV] = m_clusterRows.uav;
    scene[CLOD_RT_SCENE_CACHE_ENTRIES_UAV] = m_cacheEntries.uav;
    scene[CLOD_RT_SCENE_CLAS_INFO_UAV] = m_clasInfo.uav;
    scene[CLOD_RT_SCENE_DEMAND_UAV] = m_demand.uav;
    scene[CLOD_RT_SCENE_CACHE_CTRL_UAV] = m_cacheCtrl.uav;
    scene[CLOD_RT_SCENE_CLAS_ADDRESSES_UAV] = m_clasAddresses.uav;
    scene[CLOD_RT_SCENE_COARSE_CUT_UAV] = m_coarseCut.uav;
    scene[CLOD_RT_SCENE_BLAS_ADDRESSES_SRV] = m_blasAddresses.srv;
    scene[CLOD_RT_SCENE_TLAS_INSTANCES_UAV] = inputs.tlasInstancesUav;
    scene[CLOD_RT_SCENE_TLAS_INSTANCE_COUNT] = m_tlasBuildCount;
    scene[CLOD_RT_SCENE_INSTANCE_BLAS_UAV] = m_instanceBlas.uav;
    scene[CLOD_RT_SCENE_SHARE_TABLE_UAV] = m_shareTable.uav;
    scene[CLOD_RT_SCENE_SHARE_TABLE_ENTRIES] = m_limits.blasShareEntries;
    scene[CLOD_RT_SCENE_SLOT_OMM_KEYS_UAV] = m_slotOmmKeys.uav;
    scene[CLOD_RT_SCENE_BLAS_OMM_KEYS_UAV] = m_blasOmmKeys.uav;
    scene[CLOD_RT_SCENE_OMM_ACTIVE] = OpacityMicromapsActive() ? 1u : 0u;
    scene[CLOD_RT_SCENE_TLAS_PARTITIONED] = m_partitionedTlas ? 1u : 0u;
    scene[CLOD_RT_SCENE_TLAS_OPS_UAV] = m_tlasOps.uav;
    if (m_partitionedTlas) {
        scene[CLOD_RT_SCENE_PTLAS_KEY_SLOTS_UAV] = m_ptlasKeySlots.uav;
        scene[CLOD_RT_SCENE_PTLAS_SLOTS_UAV] = m_ptlasSlots.uav;
        scene[CLOD_RT_SCENE_PTLAS_SLOT_ROWS_UAV] = m_ptlasSlotRows.uav;
        scene[CLOD_RT_SCENE_PTLAS_RING_UAV] = m_ptlasRing.uav;
        scene[CLOD_RT_SCENE_PTLAS_CELLS_UAV] = m_ptlasCells.uav;
        scene[CLOD_RT_SCENE_PTLAS_FILL_UAV] = m_ptlasFill.uav;
        scene[CLOD_RT_SCENE_PTLAS_CELL_SIZE] = std::bit_cast<uint32_t>(m_ptlasCellSize);
        scene[CLOD_RT_SCENE_PTLAS_LIMITS] = (m_ptlasPartitions / 16u) | (m_ptlasPartitionCapacity << 16u);
    }
    return scene;
}

void CLodRayTracingSystem::RecordSceneClear(org::RecordingContext& recording, const ScenePipelines& pipelines, const GraphBuffer& buffer, uint64_t bytes) {
    const uint32_t words = static_cast<uint32_t>(bytes / 4u);
    org::modules::record::MiscConstants constants{};
    constants[CLOD_RT_CLEAR_UAV] = buffer.uav;
    constants[CLOD_RT_CLEAR_WORD_COUNT] = words;
    constants[CLOD_RT_CLEAR_STRIDE] = buffer.stride;
    recording.BindComputePipeline(pipelines.clear);
    org::modules::record::PushMiscConstants(recording, constants);
    recording.Commands().Dispatch((words + kUavClearDispatchWidth - 1u) / kUavClearDispatchWidth, 1u, 1u);
}

// The stamps go to the first frame's queries every frame, so a kept recording replays them: the stages and the readback that
// resolves them run in order on one queue, so a frame's stamps are resolved before the next frame writes them. Each query is
// reset just before its write: the resolve waits for all of them, and one a stage left out keeps its last value.
void CLodRayTracingSystem::SceneStamp(rhi::CommandList& commands, uint32_t index) {
    if (!m_timers) return;
    commands.ResetQueries(m_timers->GetHandle(), index, 1u);
    commands.WriteTimestamp(m_timers->GetHandle(), index, rhi::Stage::Bottom);
}

// The stages are separate passes. The graph handles the buffers it owns between them (scratch, arena, BLAS data, TLAS
// rows); the barriers here are for this class's own buffers, which it doesn't see, and for the TLAS rows between two uses
// inside the TLAS pass.
void CLodRayTracingSystem::RecordSceneClas(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneInputs& inputs) {
    auto& commands = recording.Commands();
    SceneStamp(commands, 0u);
    const auto clear = [&](const GraphBuffer& buffer, uint64_t bytes) { RecordSceneClear(recording, pipelines, buffer, bytes); };
    const org::modules::record::MiscConstants scene = SceneConstants(inputs);

    if (!m_tablesCleared) {
        // The first frame: everything starts empty, and the cache's queues full.
        clear(m_runRows, m_runRows.bytes);
        clear(m_cacheEntries, m_cacheEntries.bytes);
        clear(m_pageRefs, m_pageRefs.bytes);
        clear(m_clasAddresses, m_clasAddresses.bytes);
        clear(m_drawTable, m_drawTable.bytes);
        clear(m_slotOmmKeys, m_slotOmmKeys.bytes);
        clear(m_counters, kCountersBytes);
        clear(m_cacheCtrl, kCtrlBytes);
        clear(m_demand, m_demand.bytes);
        clear(m_ommTable, m_ommTable.bytes);
        clear(m_ommUsed, m_ommUsed.bytes);
        clear(m_ommRebuild, m_ommRebuild.bytes);
        clear(m_pageNext, m_pageNext.bytes);
        clear(m_slabTable, m_slabTable.bytes); // No slab has memory: this frame builds nothing.
        GlobalUavBarrier(commands);
        const org::modules::record::MiscConstants init = CacheConstants();
        recording.BindComputePipeline(pipelines.cacheInit);
        org::modules::record::PushMiscConstants(recording, init);
        commands.Dispatch((std::max(m_chunkCount, m_limits.maxEntries) + 255u) / 256u, 1u, 1u);
        GlobalUavBarrier(commands);
        if (!inputs.kept) m_tablesCleared = true; // Kept: RecordSceneEnd, once the frame is submitted.
    }
    else {
        // Clean up after last frame while the counters still say how much it touched.
        recording.BindComputePipeline(pipelines.resetDraws);
        org::modules::record::PushMiscConstants(recording, scene);
        commands.Dispatch((m_limits.maxInstances + 63u) / 64u, 1u, 1u);
        GlobalUavBarrier(commands);
        // A dropped instance is touched but not listed, so the reset above can't find it.
        if (m_stats.droppedInstances != 0u) {
            clear(m_drawTable, m_drawTable.bytes);
            GlobalUavBarrier(commands);
        }
        if (!inputs.kept && SceneOmmPending()) RecordOmmUploads(commands, recording.Resolve(inputs.transients.ommScratch)); // Kept: RecordSceneOmm, before this pass.
    }

    // ---- Group selected clusters by instance
    clear(m_counters, uint64_t(CLOD_RT_COUNTER_FRAME_WORDS) * 4u); // Not the cumulative words after them.
    clear(m_shareTable, m_shareTable.bytes);
    clear(m_blasOmmKeys, m_blasOmmKeys.bytes);
    GlobalUavBarrier(commands);

    // The runs with CLAS already, which count then adds the list's to.
    const org::modules::record::MiscConstants cache = CacheConstants();
    for (const auto& [pipeline, threads] : { std::pair{ &pipelines.cacheBegin, uint32_t{ CLOD_RT_RUN_ROWS } }, std::pair{ &pipelines.cacheIndex, m_limits.maxEntries } }) {
        recording.BindComputePipeline(*pipeline);
        org::modules::record::PushMiscConstants(recording, cache);
        commands.Dispatch((threads + 255u) / 256u, 1u, 1u);
        GlobalUavBarrier(commands);
    }

    // Over the whole list's capacity: sizing these from a list read back frames ago dropped every cluster past it for
    // the frames a sudden load took to show up, and threads past this frame's count only load it and leave. Count also
    // records what the list needs from the CLAS cache, which then builds it.
    const uint32_t clusterGroups = (scene[CLOD_RT_SCENE_CLUSTER_CAPACITY] + 255u) / 256u;
    recording.BindComputePipeline(pipelines.count);
    org::modules::record::PushMiscConstants(recording, scene);
    commands.Dispatch(clusterGroups, 1u, 1u);
    SceneStamp(commands, 1u);
    RecordCache(recording, pipelines, inputs.transients); // Starts by waiting for count.
    SceneStamp(commands, 2u);
}

void CLodRayTracingSystem::RecordSceneBlas(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneInputs& inputs) {
    auto& commands = recording.Commands();
    org::modules::record::MiscConstants scene = SceneConstants(inputs);
    scene[CLOD_RT_SCENE_BC_KEYS_UAV] = m_bcKeys.uav;
    scene[CLOD_RT_SCENE_SLAB_TABLE_UAV] = m_slabValidation ? m_slabTable.uav : CLOD_RT_CACHE_INVALID;
    scene[CLOD_RT_SCENE_CLAS_POOL_LOW] = Low(m_clasPool.address);
    scene[CLOD_RT_SCENE_CLAS_POOL_HIGH] = High(m_clasPool.address);
    const uint32_t clusterGroups = (scene[CLOD_RT_SCENE_CLUSTER_CAPACITY] + 255u) / 256u;

    recording.BindComputePipeline(pipelines.allocate);
    org::modules::record::PushMiscConstants(recording, scene);
    commands.Dispatch((m_limits.maxInstances + 63u) / 64u, 1u, 1u);
    GlobalUavBarrier(commands);

    recording.BindComputePipeline(pipelines.addCoarseConsumers);
    org::modules::record::PushMiscConstants(recording, scene);
    commands.Dispatch((m_limits.maxInstances + 63u) / 64u, 1u, 1u);
    GlobalUavBarrier(commands);

    recording.BindComputePipeline(pipelines.allocateFinish);
    org::modules::record::PushMiscConstants(recording, scene);
    commands.Dispatch(1u, 1u, 1u);
    GlobalUavBarrier(commands);
    SceneStamp(commands, 3u);

    recording.BindComputePipeline(pipelines.place);
    org::modules::record::PushMiscConstants(recording, scene);
    commands.Dispatch(clusterGroups, 1u, 1u);
    if (m_bcEnabled) {
        GlobalUavBarrier(commands);
        const bool initialized = m_bcInitialized;
        RecordBlasCache(recording, pipelines, inputs.transients);
        if (inputs.kept) m_bcInitialized = initialized; // Kept: RecordSceneEnd sets it, once the frame is submitted.
        return;
    }
    SceneStamp(commands, 4u);

    // ---- BLASes: the build reads the arguments, the CLAS references they point into, and their count. The pass leaves them
    // that way (DeclareSceneBlas); the BLAS data, addresses and sizes it writes are the graph's to hand on.
    Transition(commands, { m_blasArgs.Handle(), m_blasAddressArray.Handle(), m_counters.Handle() }, kUav, kBuildInput);

    rhi::RayTracingClusterBottomLevelInputsDesc blasInputs{ m_limits.maxClusterReferences, m_limits.maxClustersPerInstance };
    rhi::RayTracingRtasOperationDesc blas{};
    blas.inputs.operationType = rhi::RayTracingRtasOperationType::BuildClustersBottomLevel;
    blas.inputs.flags = rhi::RTASBuild_PreferFastBuild;
    blas.inputs.maxAccelerationStructureCount = m_limits.maxBlases;
    blas.inputs.clustersBottomLevel = &blasInputs;
    blas.inputs.allowOpacityMicromaps = m_ommEnabled;
    constexpr uint64_t blasArgStride = sizeof(rhi::PackedRayTracingClusterBuildBottomLevelInfo);
    blas.batched.dstImplicitData = { recording.Resolve(inputs.transients.blasResult).GetHandle(), 0u };
    blas.batched.scratchData = { recording.Resolve(inputs.transients.blasScratch).GetHandle(), 0u };
    blas.batched.dstAddressesArray = { m_blasAddresses.Handle(), 0u, m_blasAddresses.bytes, 8u };
    blas.batched.dstSizesArray = { m_blasSizes.Handle(), 0u, m_blasSizes.bytes, 8u };
    blas.batched.srcInfosArray = { m_blasArgs.Handle(), 0u, m_blasArgs.bytes, blasArgStride };
    blas.batched.srcInfosCount = { m_counters.Handle(), CLOD_RT_COUNTER_BLAS_ARGS * 4u };
    commands.ExecuteIndirectRtasOperations(&blas, 1u);
    SceneStamp(commands, 5u);
}

void CLodRayTracingSystem::RecordBlasCache(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneTransients& transients) {
    auto& commands = recording.Commands();
    org::modules::record::MiscConstants bc{};
    bc[CLOD_RT_BC_COUNTERS_UAV] = m_counters.uav;
    bc[CLOD_RT_BC_BLAS_ARGS_UAV] = m_blasArgs.uav;
    bc[CLOD_RT_BC_BLAS_ADDRESSES_UAV] = m_blasAddresses.uav;
    bc[CLOD_RT_BC_KEYS_UAV] = m_bcKeys.uav;
    bc[CLOD_RT_BC_ENTRIES_UAV] = m_bcEntryTable.uav;
    bc[CLOD_RT_BC_INDEX_UAV] = m_bcIndex.uav;
    bc[CLOD_RT_BC_RINGS_UAV] = m_bcRings.uav;
    bc[CLOD_RT_BC_CTRL_UAV] = m_bcCtrl.uav;
    bc[CLOD_RT_BC_EXPLICIT_ARGS_UAV] = m_bcExplicitArgs.uav;
    bc[CLOD_RT_BC_EXPLICIT_DST_UAV] = m_bcExplicitDst.uav;
    bc[CLOD_RT_BC_IMPLICIT_ARGS_UAV] = m_bcBatchArgs.uav;
    bc[CLOD_RT_BC_IMPLICIT_MAP_UAV] = m_bcBatchMap.uav;
    bc[CLOD_RT_BC_IMPLICIT_ADDRESSES_UAV] = m_bcBatchAddresses.uav;
    bc[CLOD_RT_BC_ENTRY_CAPACITY] = m_bcEntries;
    bc[CLOD_RT_BC_FRAME] = 0u; // The per-frame buffer's frame number (rayTracingSceneBuild.hlsl), so a kept recording replays.
    bc[CLOD_RT_BC_KEEP_FRAMES] = m_bcKeepFrames;
    bc[CLOD_RT_BC_BLAS_CAPACITY] = m_limits.maxBlases;
    bc[CLOD_RT_BC_POOL_LOW] = Low(m_bcPool.address);
    bc[CLOD_RT_BC_POOL_HIGH] = High(m_bcPool.address);
    bc[CLOD_RT_BC_CLASSES_SRV] = m_bcClasses.srv;
    bc[CLOD_RT_BC_ENTRY_RING_OFFSET] = CLOD_RT_BC_CLASSES * CLOD_RT_BC_LIST_BLOCKS;
    bc[CLOD_RT_BC_SLAB_TABLE_UAV] = m_slabTable.uav;
    bc[CLOD_RT_BC_BLOCKS_UAV] = m_bcBlocks.uav;
    const auto run = [&](const org::modules::ModulePipeline& pipeline, uint32_t threads, uint32_t width) {
        recording.BindComputePipeline(pipeline);
        org::modules::record::PushMiscConstants(recording, bc);
        commands.Dispatch((threads + width - 1u) / width, 1u, 1u);
        GlobalUavBarrier(commands);
    };
    if (!m_bcInitialized) {
        RecordSceneClear(recording, pipelines, m_bcEntryTable, m_bcEntryTable.bytes);
        RecordSceneClear(recording, pipelines, m_bcCtrl, m_bcCtrl.bytes);
        GlobalUavBarrier(commands);
        run(pipelines.bcInit, m_bcEntries, 64u);
        m_bcInitialized = true;
    }
    RecordSceneClear(recording, pipelines, m_bcIndex, m_bcIndex.bytes);
    RecordSceneClear(recording, pipelines, m_bcBlocks, m_bcBlocks.bytes);
    run(pipelines.bcBegin, 1u, 1u);
    run(pipelines.bcIndex, m_bcEntries, 64u);
    run(pipelines.bcFree, CLOD_RT_SLABS_MAX, 1u);
    run(pipelines.bcLookup, m_limits.maxBlases, 64u);
    run(pipelines.bcFinish, 1u, 1u);
    SceneStamp(commands, 4u);

    // Misses into their blocks, then the rest into the frame's batch. They share the scratch, so the second waits for the
    // first. Both read their counts from the cache's control words.
    Transition(commands, { m_blasAddressArray.Handle(), m_bcExplicitArgs.Handle(), m_bcExplicitDst.Handle(), m_bcBatchArgs.Handle(), m_bcCtrl.Handle() },
        kUav, kBuildInput);
    constexpr uint64_t argStride = sizeof(rhi::PackedRayTracingClusterBuildBottomLevelInfo);
    rhi::RayTracingClusterBottomLevelInputsDesc blasInputs{ m_limits.maxClusterReferences, m_limits.maxClustersPerInstance };
    rhi::RayTracingRtasOperationDesc blas{};
    blas.inputs.operationType = rhi::RayTracingRtasOperationType::BuildClustersBottomLevel;
    blas.inputs.operationMode = rhi::RayTracingRtasOperationMode::ExplicitDestinations;
    blas.inputs.flags = rhi::RTASBuild_PreferFastBuild;
    blas.inputs.maxAccelerationStructureCount = m_limits.maxBlases;
    blas.inputs.clustersBottomLevel = &blasInputs;
    blas.inputs.allowOpacityMicromaps = m_ommEnabled;
    blas.batched.scratchData = { recording.Resolve(transients.blasScratch).GetHandle(), 0u };
    blas.batched.dstAddressesArray = { m_bcExplicitDst.Handle(), 0u, m_bcExplicitDst.bytes, 8u };
    blas.batched.srcInfosArray = { m_bcExplicitArgs.Handle(), 0u, m_bcExplicitArgs.bytes, argStride };
    blas.batched.srcInfosCount = { m_bcCtrl.Handle(), CLOD_RT_BC_EXPLICIT_COUNT * 4u };
    commands.ExecuteIndirectRtasOperations(&blas, 1u);
    GlobalUavBarrier(commands);

    blas.inputs.operationMode = rhi::RayTracingRtasOperationMode::ImplicitDestinations;
    blas.batched.dstImplicitData = { recording.Resolve(transients.blasResult).GetHandle(), 0u };
    blas.batched.dstAddressesArray = { m_bcBatchAddresses.Handle(), 0u, m_bcBatchAddresses.bytes, 8u };
    blas.batched.dstSizesArray = { m_blasSizes.Handle(), 0u, m_blasSizes.bytes, 8u };
    blas.batched.srcInfosArray = { m_bcBatchArgs.Handle(), 0u, m_bcBatchArgs.bytes, argStride };
    blas.batched.srcInfosCount = { m_bcCtrl.Handle(), CLOD_RT_BC_IMPLICIT_COUNT * 4u };
    commands.ExecuteIndirectRtasOperations(&blas, 1u);
    SceneStamp(commands, 5u);

    // Where the batch's BLASes went. The arguments stay build inputs (DeclareSceneBlas); the control words go back.
    Transition(commands, { m_bcCtrl.Handle() }, kBuildInput, kUav);
    Transition(commands, { m_bcBatchAddresses.Handle() }, kBuildOutput, kUav);
    run(pipelines.bcScatter, m_limits.maxBlases, 64u);
    Transition(commands, { m_bcBatchAddresses.Handle() }, kUav, kBuildOutput);
}

void CLodRayTracingSystem::RecordSceneTlas(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneInputs& inputs) {
    auto& commands = recording.Commands();
    const org::modules::record::MiscConstants scene = SceneConstants(inputs);
    const rhi::Resource rows = recording.Resolve(inputs.transients.tlasInstances), scratch = recording.Resolve(inputs.transients.tlasScratch);

    // ---- TLAS: the rows are written, then the build's input, and stay that way (DeclareSceneTlas).
    if (m_partitionedTlas) {
        // The rows go where the graph placed them this frame; the operation the instance pass writes points there. The pass
        // covers the capacity, since only the GPU knows the count; threads past it leave at once.
        org::modules::record::MiscConstants tlasScene = scene;
        const uint64_t rowsAddress = m_device.GetBufferDeviceAddress({ rows.GetHandle(), 0u });
        tlasScene[CLOD_RT_SCENE_TLAS_ROWS_LOW] = Low(rowsAddress);
        tlasScene[CLOD_RT_SCENE_TLAS_ROWS_HIGH] = High(rowsAddress);
        tlasScene[CLOD_RT_SCENE_TLAS_INSTANCE_COUNT] = m_tlasInstanceCount;
        const uint32_t slotGroups = (m_limits.maxInstances + 63u) / 64u;
        const auto run = [&](const org::modules::ModulePipeline& pipeline, uint32_t groups) {
            recording.BindComputePipeline(pipeline);
            org::modules::record::PushMiscConstants(recording, tlasScene);
            commands.Dispatch(groups, 1u, 1u);
            GlobalUavBarrier(commands);
        };
        if (!m_ptlasBuilt) {
            for (const GraphBuffer* buffer : { &m_tlasOps, &m_ptlasKeySlots, &m_ptlasSlots, &m_ptlasSlotRows, &m_ptlasCells, &m_ptlasFill }) {
                RecordSceneClear(recording, pipelines, *buffer, buffer->bytes);
            }
            GlobalUavBarrier(commands);
            run(pipelines.ptlasInit, slotGroups);
        }
        // New keys claim their cells, new cells take partitions, listed rows write or update what changed, unlisted slots
        // are retired, and the operations are written. Every pass but the cell pass covers the capacity, since only the GPU
        // knows the counts; threads past them leave at once.
        run(pipelines.ptlasClaimCells, slotGroups);
        run(pipelines.ptlasAssignCells, (m_ptlasPartitions * 2u + 63u) / 64u);
        run(pipelines.writeInstances, slotGroups);
        run(pipelines.ptlasRetire, slotGroups);
        run(pipelines.ptlasFinish, 1u);
        Transition(commands, { rows.GetHandle(), m_tlasOps.Handle() }, kUav, kBuildInput);
        SceneStamp(commands, 6u);

        rhi::RayTracingRtasOperationDesc ptlas{};
        ptlas.inputs.operationType = rhi::RayTracingRtasOperationType::BuildPartitionedTopLevel;
        ptlas.inputs.partitionedTopLevel = &m_ptlasInputs;
        ptlas.partitionedTopLevel.input = m_ptlasInputs;
        // In place after the first build, which starts from empty: only the operations change it.
        if (m_ptlasBuilt) ptlas.partitionedTopLevel.srcAccelerationStructureData = { m_tlasStorage.Handle(), 0u };
        ptlas.partitionedTopLevel.dstAccelerationStructureData = { m_tlasStorage.Handle(), 0u };
        ptlas.partitionedTopLevel.scratchData = { scratch.GetHandle(), 0u };
        ptlas.partitionedTopLevel.srcInfos = { m_tlasOps.Handle(), 0u };
        ptlas.partitionedTopLevel.srcInfosCount = { m_tlasOps.Handle(), CLOD_RT_TLAS_OPS_COUNT_OFFSET };
        commands.ExecuteIndirectRtasOperations(&ptlas, 1u);
    }
    else {
        recording.BindComputePipeline(pipelines.writeInstances);
        org::modules::record::PushMiscConstants(recording, scene);
        const uint32_t buildRows = m_tlasBuildCount; // In the kept stages' revision.
        commands.Dispatch((buildRows + 63u) / 64u, 1u, 1u);
        Transition(commands, { rows.GetHandle() }, kUav, kBuildInput);
        SceneStamp(commands, 6u);

        rhi::RayTracingGeometryDesc geometry{};
        geometry.type = rhi::RayTracingGeometryType::Instances;
        geometry.instances.instanceBuffer = { rows.GetHandle(), 0u, uint64_t(buildRows) * sizeof(rhi::PackedRayTracingInstanceDesc) };
        geometry.instances.stride = sizeof(rhi::PackedRayTracingInstanceDesc);
        geometry.instances.count = buildRows;
        rhi::AccelerationStructureBuildDesc build{};
        build.mode = rhi::RayTracingAccelerationStructureBuildMode::Build;
        build.destination = m_tlas->GetHandle();
        build.inputs.type = rhi::RayTracingAccelerationStructureType::TopLevel;
        build.inputs.flags = rhi::RTASBuild_PreferFastBuild; // Measured: 0.2 ms cheaper, and no slower to trace.
        build.inputs.geometries = { &geometry, 1u };
        build.scratch = { scratch.GetHandle(), 0u, m_tlasScratch->GetSize() };
        commands.BuildAccelerationStructures(&build, 1u);
    }
    SceneStamp(commands, 7u);
    if (inputs.kept) return; // RecordSceneEnd, at execution.
    RecordSceneEnd(recording, pipelines);
}

void CLodRayTracingSystem::RecordSceneOmm(org::RecordingContext& recording, const SceneTransients& transients) {
    if (!SceneOmmPending()) return;
    ++m_sceneOmmSerial;
    RecordOmmUploads(recording.Commands(), recording.Resolve(transients.ommScratch));
}

void CLodRayTracingSystem::AppendSceneRevision(std::vector<uint64_t>& out) const {
    out.push_back(uint64_t(m_tablesCleared) | (uint64_t(m_bcInitialized) << 1u) | (uint64_t(m_ptlasBuilt) << 2u)
        | (uint64_t(m_stats.droppedInstances != 0u) << 3u) | (uint64_t(OpacityMicromapsActive()) << 4u)
        | (uint64_t(m_tlasBuilt) << 5u) | (uint64_t(OpacityMicromapsActive() ? m_ommRetire : 0u) << 32u));
    out.push_back((uint64_t(m_tlasBuildCount) << 32u) | m_tlasInstanceCount);
}

void CLodRayTracingSystem::RecordSceneEnd(org::RecordingContext& recording, const ScenePipelines& pipelines) {
    auto& commands = recording.Commands();
    const uint32_t sliceIndex = m_frame % m_framesInFlight;
    if (!m_partitionedTlas) m_sliceTlasBuildCount[sliceIndex] = m_tlasBuildCount;
    m_stats.tlasBuildRows = m_partitionedTlas ? m_stats.instances : m_tlasBuildCount;
    m_tlasBuilt = true;
    if (m_partitionedTlas) m_ptlasBuilt = true;
    if (m_bcEnabled) m_bcInitialized = true;
    m_tablesCleared = true;

    // ---- What the CPU reads back next time this slice comes around. Left as copy sources, but the control words, which
    // the end of frame writes.
    const uint64_t readbackBase = SliceOffset(m_readbackSliceBytes, sliceIndex);
    Transition(commands, { m_counters.Handle(), m_cacheCtrl.Handle(), m_ommWanted.Handle(), m_ommRelease.Handle() }, kUav, kCopySource);
    commands.CopyBufferRegion(m_readback.Handle(), readbackBase, m_counters.Handle(), 0u, kCountersBytes);
    commands.CopyBufferRegion(m_readback.Handle(), readbackBase + kReadbackCtrl, m_cacheCtrl.Handle(), 0u, kCtrlBytes);
    commands.CopyBufferRegion(m_readback.Handle(), readbackBase + kReadbackOmmWanted, m_ommWanted.Handle(), 0u, m_ommWanted.bytes);
    commands.CopyBufferRegion(m_readback.Handle(), readbackBase + kReadbackOmmWanted + m_ommWanted.bytes, m_ommRelease.Handle(), 0u, kReleaseBytes);
    if (m_bcEnabled) {
        Transition(commands, { m_bcCtrl.Handle() }, kUav, kCopySource);
        commands.CopyBufferRegion(m_readback.Handle(), readbackBase + m_readbackBcOffset, m_bcCtrl.Handle(), 0u, CLOD_RT_BC_CTRL_BYTES);
    }
    if (m_partitionedTlas) {
        Transition(commands, { m_tlasOps.Handle() }, kBuildInput, kCopySource);
        commands.CopyBufferRegion(m_readback.Handle(), readbackBase + m_readbackPtlasOffset, m_tlasOps.Handle(), 0u, CLOD_RT_PTLAS_CTRL_BYTES);
    }
    if (m_timers) {
        commands.ResolveQueryData(m_timers->GetHandle(), 0u, kSceneTimers, m_readback.Handle(), readbackBase + kReadbackTimers);
    }
    m_sliceHasReadback[sliceIndex] = 1u;
    m_sliceHasStats[sliceIndex] = 0u;
    Transition(commands, { m_cacheCtrl.Handle() }, kCopySource, kUav);

    // Which slabs the next frame may use, as BeginFrame left it.
    const uint64_t tableBase = SliceOffset(sizeof(m_slabWords), sliceIndex);
    std::memcpy(m_slabUpload.mapped + tableBase, m_slabWords.data(), sizeof(m_slabWords));
    Transition(commands, { m_slabTable.Handle() }, kUav, kCopyDest);
    commands.CopyBufferRegion(m_slabTable.Handle(), 0u, m_slabUpload.Handle(), tableBase, sizeof(m_slabWords));
    Transition(commands, { m_slabTable.Handle() }, kCopyDest, kUav);

    RecordSceneClear(recording, pipelines, m_coarseCut, m_coarseCut.bytes); // Culling starts with it empty next frame.
    // The next frame: the tails, its frame number, an empty request list.
    const org::modules::record::MiscConstants end = CacheConstants();
    recording.BindComputePipeline(pipelines.cacheEnd);
    org::modules::record::PushMiscConstants(recording, end);
    commands.Dispatch(1u, 1u, 1u);
}

void CLodRayTracingSystem::RecordVisibilityBegin(org::RecordingContext& recording, const org::modules::ModulePipeline& clearPipeline, bool clearStats) {
    auto& commands = recording.Commands();
    const auto clear = [&](const GraphBuffer& buffer) {
        const uint32_t words = static_cast<uint32_t>(buffer.bytes / 4u);
        org::modules::record::MiscConstants constants{};
        constants[CLOD_RT_CLEAR_UAV] = buffer.uav;
        constants[CLOD_RT_CLEAR_WORD_COUNT] = words;
        constants[CLOD_RT_CLEAR_STRIDE] = buffer.stride;
        recording.BindComputePipeline(clearPipeline);
        org::modules::record::PushMiscConstants(recording, constants);
        commands.Dispatch((words + kUavClearDispatchWidth - 1u) / kUavClearDispatchWidth, 1u, 1u);
    };
    clear(m_visibilityHash);
    if (clearStats) clear(m_visibilityStats);
    GlobalUavBarrier(commands);
}

void CLodRayTracingSystem::RecordVisibilityEnd(org::RecordingContext& recording, bool readStats) {
    if (!readStats) return;
    auto& commands = recording.Commands();
    const uint32_t sliceIndex = m_frame % m_framesInFlight;
    // Back as declared: the pass skips this when there's no TLAS yet.
    Transition(commands, { m_visibilityStats.Handle() }, kUav, kCopySource);
    commands.CopyBufferRegion(m_statsReadback.Handle(), SliceOffset(kStatsSliceBytes, sliceIndex), m_visibilityStats.Handle(), 0u, kStatsBytes);
    Transition(commands, { m_visibilityStats.Handle() }, kCopySource, kUav);
    m_sliceHasStats[sliceIndex] = 1u;
}

uint32_t CLodRayTracingSystem::GetPixelWatchUav() const noexcept {
    return m_watchBright > 0.0f && m_pixelWatch.bytes != 0u ? m_pixelWatch.uav : CLOD_RT_PT_NO_DESCRIPTOR;
}

void CLodRayTracingSystem::RecordPixelWatchBegin(org::RecordingContext& recording, const std::shared_ptr<const org::PipelineStatePayload>& clearPipeline) {
    if (GetPixelWatchUav() == CLOD_RT_PT_NO_DESCRIPTOR) return;
    auto& commands = recording.Commands();
    org::modules::record::MiscConstants constants{};
    constants[CLOD_RT_CLEAR_UAV] = m_pixelWatch.uav;
    constants[CLOD_RT_CLEAR_WORD_COUNT] = CLOD_RT_WATCH_WORDS;
    recording.BindComputePipeline(clearPipeline);
    org::modules::record::PushMiscConstants(recording, constants);
    commands.Dispatch((CLOD_RT_WATCH_WORDS + kUavClearDispatchWidth - 1u) / kUavClearDispatchWidth, 1u, 1u);
    GlobalUavBarrier(commands);
}

void CLodRayTracingSystem::RecordPixelWatchEnd(org::RecordingContext& recording) {
    if (GetPixelWatchUav() == CLOD_RT_PT_NO_DESCRIPTOR) return;
    auto& commands = recording.Commands();
    const uint32_t sliceIndex = m_frame % m_framesInFlight;
    // Back as declared: the pass skips this when there's no TLAS yet.
    Transition(commands, { m_pixelWatch.Handle() }, kUav, kCopySource);
    commands.CopyBufferRegion(m_watchReadback.Handle(), SliceOffset(kWatchSliceBytes, sliceIndex), m_pixelWatch.Handle(), 0u, CLOD_RT_WATCH_WORDS * 4u);
    Transition(commands, { m_pixelWatch.Handle() }, kCopySource, kUav);
    m_sliceHasWatch[sliceIndex] = 1u;
}

void CLodRayTracingSystem::ReadPixelWatch(const uint32_t* words, const org::clod::CLodGeometryStore& store) {
    static constexpr const char* kKindNames[CLOD_RT_WATCH_KINDS + 1u] = { "", "bright pixel", "bad material", "resolve failed",
        "primary path ended", "picked hit" };
    bool any = false;
    for (uint32_t kind = 1u; kind <= CLOD_RT_WATCH_KINDS; ++kind) {
        m_watchTotals[kind] += words[kind];
        any = any || words[kind] != 0u;
    }
    m_watchTotals[CLOD_RT_WATCH_NON_FINITE] += words[CLOD_RT_WATCH_NON_FINITE];
    any = any || words[CLOD_RT_WATCH_NON_FINITE] != 0u;
    if (!any) return;
    const auto asFloat = [](uint32_t word) { float value; std::memcpy(&value, &word, 4u); return value; };

    // Picked hits: a hit record, then its palette record.
    if (words[CLOD_RT_WATCH_PICKED_HIT] != 0u) {
        std::vector<CLodRtPickedHit> hits;
        const uint32_t records = std::min(words[CLOD_RT_WATCH_PICKED_HIT], CLOD_RT_WATCH_RECORDS);
        for (uint32_t index = 0u; index < records; ++index) {
            const uint32_t* r = words + CLOD_RT_WATCH_HEADER_WORDS + ((CLOD_RT_WATCH_PICKED_HIT - 1u) * CLOD_RT_WATCH_RECORDS + index) * CLOD_RT_WATCH_RECORD_WORDS;
            const uint32_t x = r[1] & 0xFFFFu, y = r[1] >> 16u;
            if (((r[0] >> 16u) & CLOD_RT_WATCH_PICKED_PALETTE) != 0u) {
                for (auto& hit : hits) {
                    if (hit.x != x || hit.y != y || !hit.paletteHostWords.empty()) continue;
                    for (uint32_t word = 2u; word < CLOD_RT_WATCH_RECORD_WORDS && r[word] != 0xFFFFFFFFu; ++word) hit.paletteHostWords.push_back(r[word]);
                    break;
                }
                continue;
            }
            CLodRtPickedHit hit;
            hit.frame = m_frame;
            hit.x = x;
            hit.y = y;
            hit.instanceId = r[2];
            hit.instanceIndex = r[3];
            hit.clasSlot = r[4];
            hit.primitive = r[5];
            hit.hostWord = r[6];
            hit.drawRecord = r[7];
            hit.assemblyTransform = r[8];
            // The hit knows its page's part and the group in it; the global index is what the raster pick reports.
            uint32_t groupsBase = 0u;
            hit.globalGroup = store.GetCLodPartGroupsBase(r[9], groupsBase) ? groupsBase + (r[10] >> CLOD_RT_WATCH_PICKED_GROUP_SHIFT) : UINT32_MAX;
            hit.localMeshlet = r[10] & ((1u << CLOD_RT_WATCH_PICKED_GROUP_SHIFT) - 1u);
            hit.assemblyMaterialBase = r[11];
            hit.descriptorMaterialSlot = r[12] & 0x7FFFFFFFu;
            hit.partHasMaterialSlots = (r[12] >> 31u) != 0u;
            hit.materialSlot = r[13];
            hit.paletteBase = r[14];
            hit.paletteCount = r[15];
            // Samples of one pixel agree: keep one per pixel.
            if (std::ranges::none_of(hits, [&](const CLodRtPickedHit& other) { return other.x == x && other.y == y; })) hits.push_back(std::move(hit));
        }
        std::scoped_lock lock(m_pickedHitsMutex);
        m_pickedHits = std::move(hits);
    }

    if (m_watchCsv) {
        for (uint32_t kind = 1u; kind <= CLOD_RT_WATCH_KINDS; ++kind) {
            const uint32_t records = std::min(words[kind], CLOD_RT_WATCH_RECORDS);
            for (uint32_t index = 0u; index < records; ++index) {
                const uint32_t* r = words + CLOD_RT_WATCH_HEADER_WORDS + ((kind - 1u) * CLOD_RT_WATCH_RECORDS + index) * CLOD_RT_WATCH_RECORD_WORDS;
                std::fprintf(m_watchCsv.get(), "%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u\n", m_frame, r[0] & 0xFFu, (r[0] >> 8u) & 0xFFu,
                    r[0] >> 16u, r[1] & 0xFFFFu, r[1] >> 16u, r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]);
            }
        }
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - m_watchLastLog < std::chrono::seconds(1)) return;
    m_watchLastLog = now;
    spdlog::warn("CLod RT pixel watch, frame {}: bright pixels={} (max luminance {:.0f}) bad materials={} resolve failures={} "
                 "primary paths ended={} picked hits={} non-finite={} | totals {} {} {} {} {} {}",
        m_frame, words[CLOD_RT_WATCH_BRIGHT_PIXEL], asFloat(words[CLOD_RT_WATCH_MAX_LUMINANCE]), words[CLOD_RT_WATCH_BAD_MATERIAL],
        words[CLOD_RT_WATCH_RESOLVE_FAILED], words[CLOD_RT_WATCH_PRIMARY_ENDED], words[CLOD_RT_WATCH_PICKED_HIT], words[CLOD_RT_WATCH_NON_FINITE],
        m_watchTotals[1], m_watchTotals[2], m_watchTotals[3], m_watchTotals[4], m_watchTotals[5], m_watchTotals[CLOD_RT_WATCH_NON_FINITE]);
    // Picked hits (a host's pixel pick): each record of the first few logged frames.
    if (words[CLOD_RT_WATCH_PICKED_HIT] != 0u && m_watchLogged[CLOD_RT_WATCH_PICKED_HIT] < 3u) {
        ++m_watchLogged[CLOD_RT_WATCH_PICKED_HIT];
        const uint32_t records = std::min(words[CLOD_RT_WATCH_PICKED_HIT], CLOD_RT_WATCH_RECORDS);
        for (uint32_t index = 0u; index < records; ++index) {
            const uint32_t* r = words + CLOD_RT_WATCH_HEADER_WORDS + ((CLOD_RT_WATCH_PICKED_HIT - 1u) * CLOD_RT_WATCH_RECORDS + index) * CLOD_RT_WATCH_RECORD_WORDS;
            if (((r[0] >> 16u) & CLOD_RT_WATCH_PICKED_PALETTE) != 0u) {
                std::string rows;
                for (uint32_t word = 2u; word < CLOD_RT_WATCH_RECORD_WORDS; ++word) {
                    if (r[word] == 0xFFFFFFFFu) break;
                    rows += std::format("{}{}", rows.empty() ? "" : " ", r[word]);
                }
                spdlog::warn("CLod RT pixel watch picked hit: pixel {},{} palette material data [{}]", r[1] & 0xFFFFu, r[1] >> 16u, rows);
                continue;
            }
            spdlog::warn("CLod RT pixel watch picked hit: pixel {},{} instance id {:#x} index {} clas {} primitive {} draw {} transform {:#x} part {} "
                         "group {} meshlet {} assembly material base {} descriptor slot {} (part has slots {}) material slot {} palette base {} count {} "
                         "material data {}",
                r[1] & 0xFFFFu, r[1] >> 16u, r[2], r[3], r[4], r[5], r[7], r[8], r[9],
                r[10] >> CLOD_RT_WATCH_PICKED_GROUP_SHIFT, r[10] & ((1u << CLOD_RT_WATCH_PICKED_GROUP_SHIFT) - 1u), r[11], r[12] & 0x7FFFFFFFu, r[12] >> 31u, r[13], r[14], r[15], r[6]);
        }
    }
    // One example of each kind, a few times each.
    for (uint32_t kind = 1u; kind < CLOD_RT_WATCH_PICKED_HIT; ++kind) {
        if (words[kind] == 0u || m_watchLogged[kind] >= 20u) continue;
        ++m_watchLogged[kind];
        const uint32_t* r = words + CLOD_RT_WATCH_HEADER_WORDS + (kind - 1u) * CLOD_RT_WATCH_RECORDS * CLOD_RT_WATCH_RECORD_WORDS;
        spdlog::warn("CLod RT pixel watch {}: pixel {},{} bounce {} flags {:#x} instance {} index {} cluster {} primitive {} misc {:#x} "
                     "a ({:.4g} {:.4g} {:.4g}) b ({:.4g} {:.4g} {:.4g}) c ({:.4g} {:.4g} {:.4g}) | raw a {} {} {} b {} {} {} c {} {} {}",
            kKindNames[kind], r[1] & 0xFFFFu, r[1] >> 16u, (r[0] >> 8u) & 0xFFu, r[0] >> 16u, r[2], r[3], r[4], r[5], r[6],
            asFloat(r[7]), asFloat(r[8]), asFloat(r[9]), asFloat(r[10]), asFloat(r[11]), asFloat(r[12]), asFloat(r[13]), asFloat(r[14]), asFloat(r[15]),
            r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]);
    }
}

void CLodRayTracingSystem::AdvanceFrame() noexcept {
    ++m_frame;
}

} // namespace org::clod
