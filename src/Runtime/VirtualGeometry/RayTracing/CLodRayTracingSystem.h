#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodGeometryTypes.h>
#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>
#include <ORGClusterLOD/Runtime/CLodRayTracing.h>
#include <ORGClusterLOD/Runtime/CLodResourceNames.h>
#include <ORGModuleServices/Memory/MemoryShares.h>
#include <ORGModuleServices/Memory/SlabPool.h>
#include <ORGModuleServices/Memory/SlabRanges.h>
#include <ORGModuleServices/Modules/RecordHelpers.h>
#include "Render/ResourceUseDeclaration.h"
#include <ORGModuleServices/Modules/ModulePipelineService.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include <rhi.h>

namespace org::clod {

class CLodGeometryStore;
class PagePool;
namespace CLodCache { class OpacityMicromapFile; }

} // namespace org::clod

namespace org { class Buffer; class RecordingContext; class RenderGraph; class RenderPassBuilder; class ResourceGroup; }

namespace org::clod {

// The ray tracing scene for CLod geometry.
//
// The CLAS cache is kept by the GPU, within the frame (clodRayTracingCache.hlsli):
// - What the RT view's cluster list names, by page and run, is the scene. A run with CLAS built from what its page holds now is
//   used and marked. Any other is built this frame, while the build budget lasts; one that isn't has no CLAS this frame.
// - The CLAS pass builds what was admitted into the one build arena. Runs that get an entry, CLAS ID chunks and pages
//   are moved into their pages and cached; the rest are transient: moved into this frame's transient arena, used from
//   there this frame, and built again while they are needed and don't fit. So running out of cache space costs builds,
//   never a stall, and a burst can build the whole build budget while the transient arenas stay small.
// - Chunks and entries come from FIFO queues of free items, pages from a list of the free ones made every frame. Both give
//   out an item only once the frames that might trace it are done. A run idle for the keep age goes, sooner while space
//   runs short, and never one used in the protected frames.
// - The pages' memory comes and goes in slabs (m_clasSlabs). The GPU counts each slab's pages in use. The CPU reads the
//   counts back, keeps room for what the frames until a new slab arrives can build, and closes slabs too many. The GPU
//   hands out nothing in a closing slab and builds what is used there again elsewhere, a few runs a frame. A slab is
//   released once it is empty and every queue is done with it. The slab table (CLOD_RT_SLAB_*) tells the GPU.
// The CPU reads statistics back, tells the GPU where page slabs are when the page pool adds one, and loads opacity
// micromaps: the GPU lists alpha-tested runs it built without the ones baked for the asking draw's material, the CPU
// opens their .clodomm through blocking IO and uploads them, and the GPU builds those runs again with them. A run
// keeps its CLAS until the new ones are packed. When a micromap pool runs short, the GPU retires the micromaps of idle
// runs, with the CLAS built from them, and the CPU frees them once that frame is back.
//
// A cluster's CLAS ID (slot) indexes the tables of CLAS addresses and hit information. BLASes and the TLAS are rebuilt
// from the RT view's cluster list each frame.
//
// Its buffers are render graph buffers, created once at their limits. The persistent ones keep their memory (but for the
// slab pools), address and descriptors for the system's life (the GPU stores CLAS and BLAS addresses into them); the ones rebuilt each frame are
// placed by the graph. Every pass that touches one declares it (the Declare* functions here), so the graph orders those
// passes and makes every barrier between them. Within a pass, the recording functions sync only between their own
// dispatches and acceleration structure operations, and a buffer the pass leaves in another state than it declared has
// that state declared as an internal transition.
class CLodRayTracingSystem final : public ICLodRayTracingSystem {
public:
    using Limits = CLodRayTracingLimits;
    using Stats = CLodRayTracingStats;

    struct ScenePipelines {
        org::modules::ModulePipeline clear, resetDraws, count, allocate, addCoarseConsumers, allocateFinish, place, writeInstances;
        org::modules::ModulePipeline cacheInit, cacheBegin, cacheIndex, cacheOmmMark, cacheCollect, cacheOmmRetire, cacheCountPages, cachePlacePages, cacheListPages, cacheEvict, cacheAdmit, cacheAssign, cacheArgs, cachePack, cacheEnd;
        org::modules::ModulePipeline ptlasInit, ptlasClaimCells, ptlasAssignCells, ptlasRetire, ptlasFinish; // Partitioned TLAS only.
        org::modules::ModulePipeline bcInit, bcBegin, bcIndex, bcFree, bcLookup, bcFinish, bcScatter; // The BLAS cache.
    };

    struct VisibilityDescriptors {
        uint32_t tlas = 0;
        uint32_t clasInfo = 0;
        uint32_t instanceRows = 0;
        uint32_t hash = 0;
        uint32_t hashEntries = 0;
        uint32_t stats = 0;
    };

    CLodRayTracingSystem(); // Reads the limit overrides from the environment.
    CLodRayTracingSystem(const CLodRayTracingSystem&) = delete;
    CLodRayTracingSystem& operator=(const CLodRayTracingSystem&) = delete;

    // Use the preprocessor's opacity micromaps for alpha-tested groups, only for BVH users whose alpha test is
    // clodRayTracingAlpha.hlsli's. Resources exist only if this was on before EnsureInitialized, on a device that has
    // micromaps. Turned off later, existing micromaps are disabled on every instance and no new ones load.
    void RequestOpacityMicromaps(bool enabled) noexcept override { m_ommRequested = enabled; }
    bool OpacityMicromapsEnabled() const noexcept { return m_ommEnabled; }
    bool OpacityMicromapsActive() const noexcept { return m_ommEnabled && m_ommRequested; }
    bool ValidatesSlabs() const noexcept { return m_slabValidation; } // Read when the passes are declared.

    // Creates everything at its limits. Safe to call repeatedly; false when the device can't do clusters.
    bool EnsureInitialized(rhi::Device device, const RayTracingFeatureInfo& features) override;
    bool IsInitialized() const noexcept override { return m_stats.initialized; }
    VisibilityDescriptors GetVisibilityDescriptors() const noexcept;

    // ---- Render graph declarations, one per kind of pass that uses this system's buffers.
    // What passes that trace the scene read: the TLAS, and through it the BLAS batch, the CLAS pool and micromap arrays,
    // plus the CLAS info and instance rows hits read. By name, for passes made without the system.
    static void DeclareTracing(org::RenderPassBuilder& builder) { DeclareCLodRayTracing(builder); }
    // The names DeclareTracing declares. Once the graph exists, before its passes are declared.
    void RegisterGraphResources(org::RenderGraph& graph) override;
    // The scene build's transients (its scratch buffers, the CLAS arena, the BLAS data and the TLAS rows) as a pass's
    // declaration bound them. A recording reads them through these, never through the objects: another graph may place the
    // objects anew while this one's execution still records (an attach that places its transients).
    struct SceneTransients {
        org::ResourceBindingToken buildScratch, buildArena, ommScratch, blasScratch, blasResult, tlasScratch, tlasInstances;
    };
    // The scene build's passes, in this order. Each fills the transients it declares.
    void DeclareSceneClas(org::RenderPassBuilder& builder, SceneTransients& transients) const;
    void DeclareSceneBlas(org::RenderPassBuilder& builder, SceneTransients& transients) const;
    // Returns the TLAS rows' view: a placed buffer, whose descriptor is the recording's to give. kept: the scene build is kept
    // (SceneInputs::kept), and the end pass (DeclareSceneEnd) does the readback the TLAS pass does otherwise.
    org::DeclaredViewToken DeclareSceneTlas(org::RenderPassBuilder& builder, bool kept, SceneTransients& transients) const;
    // A kept scene build's two passes recorded at execution (M6 step 9c): the micromap uploads before the CLAS pass, and after
    // the TLAS pass the readback into this frame's slice, the coarse cut's clear and the cache's end of frame.
    void DeclareSceneOmm(org::RenderPassBuilder& builder, SceneTransients& transients) const;
    void DeclareSceneEnd(org::RenderPassBuilder& builder) const;
    // Raytraced visibility, which clears the hash (and the comparison, which it then reads back when readStats).
    void DeclareVisibility(org::RenderPassBuilder& builder, bool readStats) const;
    // The path trace pass's pixel watch, when it's on.
    void DeclarePixelWatch(org::RenderPassBuilder& builder) const override;
    // The RT view's culling writes which coarse clusters stand in for others; the BLAS pass reads it, the TLAS pass clears it.
    // The culling pass declares it as unordered access.
    std::shared_ptr<org::Buffer> GetCoarseCut() const;
    uint32_t GetCoarseCutUav() const noexcept { return m_coarseCut.uav; }

    // Once per frame, before recording and after AdvanceFrame: reads back statistics, and records new page slabs in the
    // slab address table. Constant time apart from new slabs.
    void BeginFrame(org::clod::CLodGeometryStore& store) override;
    // Waits for micromap file opens. Before the mesh manager goes away.
    void Shutdown() override;
    ~CLodRayTracingSystem() override;

    // The scene build, in three passes ordered by what they write and read. Each stage's scratch is graph memory live only
    // in its pass, so the stages share it. clusters and counter are the RT view's culling output; a stage that doesn't read
    // an input leaves it 0.
    struct SceneInputs {
        uint32_t clustersSrv = 0, sideBandSrv = 0, counterSrv = 0, clusterCapacity = 0, tlasInstancesUav = 0;
        // Kept (M6 step 9c): the stages record nothing that changes per frame and change no state, so a kept recording
        // replays them. The frame's arena slice and BLAS cache frame come from the per-frame buffer (rayTracingSceneBuild.hlsl);
        // the micromap uploads, the readback and the first-frame flags are RecordSceneOmm's and RecordSceneEnd's.
        bool kept = false;
        SceneTransients transients;
    };
    // What a kept stage's recording depends on beyond its bindings: the first-frame flags, the TLAS row count, micromap state.
    // Under FrameOperationMutex.
    void AppendSceneRevision(std::vector<uint64_t>& out) const;
    // A kept scene build's micromap uploads (RecordSceneOmm), when this frame has any. Under FrameOperationMutex.
    bool SceneOmmPending() const noexcept { return m_ommEnabled && m_ommStaged && m_tablesCleared; }
    // Counts the frames RecordSceneOmm recorded uploads: the late batch keeps its list while it stays the same.
    uint64_t SceneOmmSerial() const noexcept { return m_sceneOmmSerial; }
    void RecordSceneOmm(org::RecordingContext& recording, const SceneTransients& transients);
    // A kept scene build's end of frame: the readback into this frame's slice, the coarse cut's clear, the cache's end, and
    // the flags the stages' first recordings read (set here, once the frame that used them is submitted).
    void RecordSceneEnd(org::RecordingContext& recording, const ScenePipelines& pipelines);
    // Counts what the cluster list needs and keeps the CLAS cache: builds into the arena, then moves into the pool.
    void RecordSceneClas(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneInputs& inputs);
    // Groups clusters by instance and builds the BLASes into the BLAS data.
    void RecordSceneBlas(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneInputs& inputs);
    // Writes the instance rows, builds the TLAS, and copies out what the CPU reads back.
    void RecordSceneTlas(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneInputs& inputs);
    void RecordVisibilityBegin(org::RecordingContext& recording, const org::modules::ModulePipeline& clearPipeline, bool clearStats);
    void RecordVisibilityEnd(org::RecordingContext& recording, bool readStats);
    // Pixel watch (ORGCLOD_RT_PIXEL_WATCH=<luminance>): the path trace pass clears it before tracing and reads it back after.
    // GetPixelWatchUav is CLOD_RT_PT_NO_DESCRIPTOR when it's off.
    uint32_t GetPixelWatchUav() const noexcept override;
    float GetPixelWatchBright() const noexcept override { return m_watchBright; }
    // Whether the pixel watch exists (ORGCLOD_RT_PIXEL_WATCH): its readback takes a slice per frame, so the path tracer that copies it
    // is recorded at execution.
    bool HasPixelWatch() const noexcept override { return static_cast<bool>(m_pixelWatch); }
    std::vector<CLodRtPickedHit> GetPickedHits() const override {
        std::scoped_lock lock(m_pickedHitsMutex);
        return m_pickedHits;
    }
    void RecordPixelWatchBegin(org::RecordingContext& recording, const std::shared_ptr<const org::PipelineStatePayload>& clearPipeline) override;
    void RecordPixelWatchEnd(org::RecordingContext& recording) override;
    // At the start of each frame, before BeginFrame.
    void AdvanceFrame() noexcept override;

    // Serializes BeginFrame with recording.
    std::mutex& FrameOperationMutex() noexcept override { return m_frameOperationMutex; }
    const Stats& GetStats() const noexcept override { return m_stats; }
    const Limits& GetLimits() const noexcept override { return m_limits; }
    bool HasTlas() const noexcept override { return m_tlasBuilt; }
    uint32_t GetTlasSrv() const noexcept override { return m_tlasSrv; }
    uint32_t GetClasInfoSrv() const noexcept override { return m_clasInfo.srv; }
    // Per TLAS row (InstanceIndex()): uint4(draw, assembly transform, its part's material slots or 0, 0). See CLOD_RT_INSTANCE_ID_PORTAL.
    // What hits read at InstanceIndex(): the rows by slot with a partitioned TLAS, by row with a classic one.
    uint32_t GetInstanceRowsSrv() const noexcept override { return m_partitionedTlas ? m_ptlasSlotRows.srv : m_instanceRows.srv; }
    bool UsesPartitionedTlas() const noexcept { return m_partitionedTlas; }

private:
    // A persistent render graph buffer, with what the recording needs of it: its views' descriptor indices, its address,
    // and its mapping for host-visible heaps. All fixed for the system's life.
    struct GraphBuffer {
        std::shared_ptr<org::Buffer> buffer;
        uint64_t bytes = 0;
        uint64_t address = 0;
        uint32_t srv = 0;
        uint32_t uav = 0;
        uint32_t stride = 0; // Of a structured view; 0 otherwise.
        uint8_t* mapped = nullptr;
        rhi::ResourceHandle Handle() const;
        explicit operator bool() const noexcept { return static_cast<bool>(buffer); }
    };
    // Every buffer CreateBuffer made: name, bytes and heap, for the memory log.
    std::vector<std::tuple<std::string, uint64_t, rhi::HeapType>> m_allocations;
    enum class View : uint8_t { None, Raw, Structured };
    // High: over budget, the OS demotes what it likes, and the per-instance reads here get about twenty times slower.
    bool CreateBuffer(GraphBuffer& out, uint64_t bytes, rhi::HeapType heap, rhi::ResourceFlags flags, const char* name, View view = View::None, uint32_t stride = 0,
        bool highPriority = false);
    void RecordCache(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneTransients& transients);
    org::modules::record::MiscConstants CacheConstants() const;
    org::modules::record::MiscConstants SceneConstants(const SceneInputs& inputs) const;
    void RecordBlasCache(org::RecordingContext& recording, const ScenePipelines& pipelines, const SceneTransients& transients);
    void RecordSceneClear(org::RecordingContext& recording, const ScenePipelines& pipelines, const GraphBuffer& buffer, uint64_t bytes);
    void SceneStamp(rhi::CommandList& commands, uint32_t index);
    void LogStats();

    // ---- Opacity micromaps (CPU side).
    // Whose micromaps (a table slot's name): a part's group's in a page with this content, baked for this material. Wherever its page is, and not
    // those of a part that took the number after.
    struct OmmKey {
        uint32_t partPlusOne = 0, group = 0, stamp = 0, identity = 0;
        auto operator<=>(const OmmKey&) const = default;
    };
    // Where they are baked: the group's in its container's .clodomm, and which of the group's clusters the run has.
    struct OmmSource {
        OmmKey key;
        CLodRayTracingRun run;
    };
    // A run's baked micromaps, read off the IO thread. The arrays are the whole group's, which its indices name.
    struct OmmLoad {
        OmmSource source;
        bool none = true; // Nothing baked for this material, or it doesn't match the group.
        enum NoneReason : uint8_t { NoContainer, NoFile, NoGroup, ClusterMismatch, TooLarge };
        NoneReason noneReason = NoContainer;
        uint32_t descCount = 0;
        std::array<uint32_t, 13> levelCounts{};
        std::vector<std::byte> indices, descs, data; // Indices: a unit per cluster of the run.
        std::wstring path; // The .clodomm, for its reference count.
    };
    // What a table slot holds, for freeing it.
    struct OmmSlotAllocation {
        uint32_t firstUnit = 0, units = 0;
        uint32_t arrayFirst = 0, arrayUnits = 0; // arrayUnits 0: no array.
        std::wstring path; // Empty: a "none" entry.
    };
    struct OmmArrayBuild {
        uint64_t destination = 0;
        uint64_t scratchOffset = 0;
        uint64_t descsOffset = 0; // In the micromap upload buffer.
        uint64_t dataOffset = 0;
        uint32_t count = 0;
        std::array<uint32_t, 13> levelCounts{};
    };
    struct OmmIndexCopy { uint64_t uploadOffset = 0; uint32_t firstUnit = 0; uint32_t units = 0; };
    // Requests the GPU made, opened through blocking IO.
    void RequestOmmLoads(org::clod::CLodGeometryStore& store, const uint32_t* wanted, uint32_t count);
    void SubmitOmmOpen(OmmSource source);
    // What the GPU retired, from a readback slice.
    void ReleaseOmmEntries(const uint32_t* released, uint32_t count);
    void ReleaseOmmFile(const std::wstring& path);
    // Loaded micromaps into this frame's upload, table and rebuild list.
    void StageOmmLoads();
    bool InsertOmmEntry(const OmmKey& key, uint32_t indexUnit, uint32_t arrayUnit);
    // The micromap array and index pools (192 MiB at the defaults), made when the first group with micromaps loads: a
    // scene baked without them never pays for them. Their scratch is placed by the graph.
    bool EnsureOmmPools();
    bool OmmArraySize(const std::array<uint32_t, 13>& levelCounts, uint64_t& resultBytes, uint64_t& scratchBytes);
    // scratch: the micromap scratch as the recording's pass bound it (SceneTransients::ommScratch).
    void RecordOmmUploads(rhi::CommandList& commands, rhi::Resource scratch);
    uint64_t SliceOffset(uint64_t sliceBytes, uint32_t slice) const noexcept { return sliceBytes * slice; }

    std::mutex m_frameOperationMutex;
    rhi::Device m_device{};
    Limits m_limits{};
    Stats m_stats{};
    uint32_t m_framesInFlight = 3;
    uint32_t m_frame = 0;
    bool m_tablesCleared = false;
    bool m_tlasBuilt = false;
    uint32_t m_clusterInfoStride = 0;

    GraphBuffer m_clasPool, m_clasInfo, m_clasAddresses, m_slotOmmKeys, m_blasOmmKeys;
    // The cache (clodRayTracingCache.hlsli).
    GraphBuffer m_runRows, m_clusterRows, m_cacheCtrl, m_cacheEntries, m_pageNext, m_pageRefs, m_cacheQueues, m_cacheRanges, m_cachePending;
    GraphBuffer m_buildArgs, m_arenaAddresses, m_arenaSizes, m_moveArgs, m_moveDestinations, m_packScratch;
    // The build arena: every frame's builds land here, and are moved into pages or into that frame's transient arena,
    // a slice at the start of m_clasPool, one per frame that may still be tracing it. All within the CLAS pass, so the
    // graph places it, like the scratch buffers.
    std::shared_ptr<org::Buffer> m_buildArena;
    uint32_t m_transientSlices = 1;
    uint64_t m_transientSliceBytes = 0;
    // Device addresses by slab descriptor index, in an upload heap: written as slabs appear, and slabs are only ever
    // added, so no frame the GPU still runs reads an entry that changes.
    GraphBuffer m_slabAddresses;
    GraphBuffer m_requests, m_demand; // This frame's requests, collected from the demand bitset (CLOD_RT_DEMAND_*).
    GraphBuffer m_coarseCut;
    GraphBuffer m_drawTable, m_instanceList, m_instanceRows, m_instanceBlas, m_shareTable, m_counters;
    GraphBuffer m_blasArgs, m_blasAddressArray, m_blasAddresses, m_blasSizes;
    GraphBuffer m_tlasStorage;
    // Rebuilt every frame, so placed by the graph: the BLAS batch, from the BLAS pass to the last pass that traces
    // (CLodRt::BlasData), and the TLAS rows, within the TLAS pass. The TLAS itself (m_tlasStorage) is
    // persistent: its view holds its address.
    std::shared_ptr<org::Buffer> m_blasResult, m_tlasInstances;
    // Scratch for the CLAS builds and moves, the BLAS batch, the TLAS and micromap arrays, each live only in its pass, so
    // the graph shares their memory with whatever else isn't live then (the RT view's culling frontiers, in path tracing).
    std::shared_ptr<org::Buffer> m_buildScratch, m_blasScratch, m_tlasScratch, m_ommScratch;
    GraphBuffer m_visibilityHash, m_visibilityStats;
    GraphBuffer m_pixelWatch;
    // Per frame in flight, a slice: the scene build's (counters, cache control, timers, micromap requests and releases),
    // the visibility comparison's, the pixel watch's. One buffer per pass that writes it.
    GraphBuffer m_readback, m_statsReadback, m_watchReadback;
    uint64_t m_readbackSliceBytes = 0;
    uint64_t m_arenaBytes = 0; // The build arena's size.
    uint32_t m_pageCount = 0;
    uint32_t m_chunkCount = 0;
    uint32_t m_protectedFrames = 2;
    uint32_t m_knownPoolBuffers = 0; // Slabs already in the slab address table.

    // ---- The caches' memory. The CPU decides in BeginFrame; RecordSceneEnd copies the slab table for the next frame.
    void UpdateSlabs();
    std::unique_ptr<org::services::memory::SlabPool> m_clasSlabs;
    GraphBuffer m_slabTable, m_slabUpload; // The upload: a slice per frame in flight.
    std::array<uint32_t, CLOD_RT_SLAB_TABLE_WORDS> m_slabWords{};
    uint32_t m_firstCachePage = 0; // The transient arenas are before it.
    uint64_t m_slabsCountedAt = 0; // The update whose table the last counts read back were made with, + 1.
    // What the caches hold, for the host's shares, if it has any.
    std::shared_ptr<org::services::memory::MemoryShares> m_shares;
    std::shared_ptr<org::services::memory::MemoryShares::Client> m_clasClient, m_blasClient, m_ommClient;
    double m_frameRate = 0; // Of late.
    double m_idleSeconds = 0;
    uint32_t m_idleFrames = 0; // kIdleSeconds at the frame rate of late.
    double m_idleFramesFrom = 0; // When that count began, and at which update.
    uint64_t m_idleFramesFromTick = 0;
    uint64_t m_slabMemoryQueried = 0;
    bool m_slabMemoryShort = false;
    bool m_slabValidation = false; // ORGCLOD_RT_SLAB_VALIDATE=1: the GPU checks each CLAS address it hands to a BLAS build
    bool m_slabStress = false; // ORGCLOD_RT_SLAB_VALIDATE=2: that, and slabs open and drain without pause

    rhi::AccelerationStructurePtr m_tlas;
    uint32_t m_tlasSrv = 0;
    // Every row, every frame: sized from a count read back frames ago, a load that added instances faster than that left
    // them out of the TLAS until it caught up. Rows past this frame's instances are inactive.
    uint32_t m_tlasInstanceCount = 0; // Rows the TLAS buffer holds (the instance capacity).
    // Rows the TLAS is built over: the live count read back, plus headroom. Building over all of the capacity, nearly all of it
    // inactive rows, cost 1.1 ms for 42k live instances on Zorah. Rows past this bound are left out of that frame's TLAS.
    uint32_t m_tlasBuildCount = 0;
    // Where the device has them, the TLAS is a partitioned one (DXR 2): its build reads one WRITE_INSTANCE operation, with the
    // live row count, from GPU memory (m_tlasOps), so its cost follows the frame's rows with no read back bound. The classic
    // TLAS and m_tlasBuildCount are the default; ORGCLOD_RT_PARTITIONED_TLAS=1 opts in to the partitioned one.
    bool m_partitionedTlas = false;
    GraphBuffer m_tlasOps; // The build's operations and count, then the control words (CLOD_RT_PTLAS_*).
    rhi::RayTracingPartitionedTlasInputsDesc m_ptlasInputs{};
    // Persistent partitioned TLAS state (clodRayTracingSetupRootConstants.h, "TLAS stage").
    GraphBuffer m_ptlasKeySlots, m_ptlasSlots, m_ptlasSlotRows, m_ptlasRing, m_ptlasCells, m_ptlasFill;
    uint32_t m_ptlasPartitions = 4096u; // A power of two, at least 16. ORGCLOD_RT_PTLAS_PARTITIONS.
    uint32_t m_ptlasPartitionCapacity = 4096u; // Instances per partition; a full cell chains to a new one. Fewer, larger partitions
    // rebuild less under motion (Zorah, moving camera: 0.28 ms at 4096, 0.67 ms with 4 m cells). ORGCLOD_RT_PTLAS_PARTITION_INSTANCES.
    float m_ptlasCellSize = 16.0f; // World units. ORGCLOD_RT_PTLAS_CELL.
    bool m_ptlasBuilt = false;
    // The BLAS cache (rayTracingSceneBuild.hlsl, "The BLAS cache"). ORGCLOD_RT_BLAS_CACHE_MB limits its pool (0 turns it off),
    // ORGCLOD_RT_BLAS_CACHE_KEEP how many frames an unused BLAS is kept.
    bool m_bcEnabled = false;
    bool m_bcInitialized = false;
    uint64_t m_bcPoolBytes = 256ull << 20u; // At most. Zorah keeps ~45 MiB in use.
    uint32_t m_bcEntries = 1u << 15;
    uint32_t m_bcKeepFrames = 8u;
    std::unique_ptr<org::services::memory::SlabPool> m_bcSlabs; // A group per class.
    std::array<uint32_t, CLOD_RT_BC_CLASSES> m_bcAsked{}; // Blocks a class was asked for in a frame: the most of late.
    GraphBuffer m_bcKeys, m_bcEntryTable, m_bcIndex, m_bcRings, m_bcCtrl, m_bcClasses, m_bcExplicitArgs, m_bcExplicitDst, m_bcBatchArgs, m_bcBatchMap,
        m_bcBatchAddresses, m_bcPool, m_bcBlocks;
    std::array<uint64_t, CLOD_RT_BC_CLASSES> m_bcClassBytes{};
    std::array<uint32_t, CLOD_RT_BC_CLASSES> m_bcClassBlocks{}; // In a slab, or in a run of them.
    void UpdateBlasSlabs(uint64_t tick, double seconds);
    uint64_t m_bcCountedAt = 0; // As m_slabsCountedAt.
    uint64_t m_readbackBcOffset = 0u;
    uint64_t m_readbackPtlasOffset = 0u; // The first build starts from empty; later ones update in place.
    uint32_t m_tlasShrinkFrames = 0;
    bool m_tlasCountRead = false;  // a count was read back since the TLAS rows were made
    std::vector<uint32_t> m_sliceTlasBuildCount;
    rhi::QueryPoolPtr m_timers;
    uint64_t m_timerTicksPerSecond = 0;

    bool m_ommRequested = false;
    bool m_ommEnabled = false;
    GraphBuffer m_ommArrayPool, m_ommIndexPool, m_ommUpload, m_ommTable, m_ommUsed, m_ommWanted, m_ommRebuild, m_ommRelease;
    // The pools are made on first use, so passes declare them through these, empty until then.
    std::shared_ptr<org::ResourceGroup> m_ommArrays, m_ommIndices;
    std::unique_ptr<org::services::memory::SlabRanges> m_ommArraySlabs, m_ommIndexSlabs; // In CLOD_RT_OMM_ARRAY_ALIGNMENT, and in index units.
    uint32_t m_ommRetire = 0; // This frame's CLOD_RT_CACHE_OMM_RETIRE.
    std::map<std::array<uint32_t, 13>, std::pair<uint64_t, uint64_t>> m_ommArraySizes; // Histogram -> result and scratch bytes.
    // The GPU table's contents. This side inserts; the GPU only turns entries into tombstones, which this side mirrors
    // when it reads the release back, and only then reuses.
    std::vector<std::array<uint32_t, CLOD_RT_OMM_SLOT_BYTES / 4u>> m_ommTableCpu;
    std::vector<OmmSlotAllocation> m_ommSlotAllocations;
    std::set<OmmKey> m_ommKnown; // Those in the table, loading or waiting to retry.
    std::vector<OmmSource> m_ommRetries; // To load again once the pools have room.
    bool m_ommFreedSinceRetry = false;
    uint32_t m_ommInsertedSlot = 0; // InsertOmmEntry's last slot.
    bool m_ommPressure = false;
    uint64_t m_ommUploadSliceBytes = 0;
    // This frame's staging, recorded at the start of its scene build.
    std::vector<OmmArrayBuild> m_ommBuilds;
    std::vector<OmmIndexCopy> m_ommCopies;
    std::vector<uint32_t> m_ommTableWrites; // Table slots.
    uint64_t m_ommUploadBytes = 0;
    uint64_t m_ommScratchUsed = 0;
    bool m_ommPoolsReady = false;
    bool m_ommPoolsFailed = false;
    bool m_ommStaged = false; // This frame has staging to record (BeginFrame ran for it).
    uint64_t m_sceneOmmSerial = 0; // RecordSceneOmm's recordings with uploads.
    // Shared with the IO threads.
    std::shared_ptr<org::clod::ICLodTaskScope> m_ommScope;
    std::mutex m_ommMutex;
    // Opened files: null for none. A file with no loaded group is closed once more than ommIdleFiles are idle.
    struct OmmFile {
        std::shared_ptr<const CLodCache::OpacityMicromapFile> file;
        uint32_t entries = 0; // Loaded table entries from it, and loads in flight.
        uint64_t idleSince = 0;
    };
    std::unordered_map<std::wstring, OmmFile> m_ommFiles;
    uint64_t m_ommFileClock = 0;
    std::vector<OmmLoad> m_ommLoaded;
    uint32_t m_ommOpening = 0;
    std::vector<OmmLoad> m_ommWaiting; // Loaded, no upload room yet this frame.

    // Per frame in flight: the readback slice the scene build writes and BeginFrame reads.
    std::vector<uint8_t> m_sliceHasReadback;
    std::vector<uint8_t> m_sliceHasStats;
    std::vector<uint8_t> m_sliceHasWatch;
    float m_watchBright = 0.0f; // Zero when the watch is off.
    std::array<uint64_t, 16> m_watchTotals{};
    std::array<uint64_t, 16> m_watchLogged{};
    mutable std::mutex m_pickedHitsMutex;
    std::vector<CLodRtPickedHit> m_pickedHits; // GetPickedHits; replaced by each frame that has some.
    std::chrono::steady_clock::time_point m_watchLastLog{};
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> m_watchCsv{ nullptr, &std::fclose };
    void ReadPixelWatch(const uint32_t* words, const org::clod::CLodGeometryStore& store);
    // ORGCLOD_RT_FRAME_CSV: one row of cache statistics per frame read back, for analysis. Off unless set.
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> m_frameCsv{ nullptr, &std::fclose };
    uint64_t m_frameCsvStartTicks = 0;
};

// The system behind a host's handle: CreateCLodRayTracingSystem makes only this one.
inline std::shared_ptr<CLodRayTracingSystem> AsCLodRayTracingSystem(const std::shared_ptr<ICLodRayTracingSystem>& system) {
    return std::static_pointer_cast<CLodRayTracingSystem>(system);
}

} // namespace org::clod
