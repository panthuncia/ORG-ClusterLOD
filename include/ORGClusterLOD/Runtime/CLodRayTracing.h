#pragma once

#include <array>
#include <cstdint>
#include <vector>
#include <memory>
#include <mutex>

#include <rhi.h>

// CLod's ray tracing scene, as a host sees it: the BVH over CLod geometry (CLAS, BLASes, TLAS) that the host's own passes trace
// (path tracing, ray traced shadows and reflections, stochastic lighting, lens flare ray queries), and the calls that keep it.
// The system itself is VirtualGeometry/RayTracing/CLodRayTracingSystem.h, CLod's; a host holds it through these interfaces.
namespace org { class RecordingContext; class RenderGraph; class RenderPassBuilder; struct PipelineStatePayload; }
namespace org::clod { class CLodGeometryStore; }

namespace org::clod {

// Its sizes, fixed at EnsureInitialized.
struct CLodRayTracingLimits {
    // The most the cache may hold, in 8 KiB pages: its one size setting. It takes memory as it needs it. Zero sets it from the device's memory budget, a sixth of it
    // within [768 MiB, 2 GiB]: an r100 flight's working set is about 730 MiB, Zorah's 1.6 GiB. ORGCLOD_RT_CLAS_POOL_MB
    // overrides it.
    uint64_t clasPoolBytes = 0;
    uint32_t maxClasSlots = 1u << 21; // Cached CLAS IDs, in chunks of 32.
    uint32_t maxEntries = 1u << 17; // Cached runs; r100 caches about 46k.
    // Sized from SaveLab peaks (docs/merge_hierarchies.md, "VRAM"); overflow drops work and the stats log counts it.
    // What the RT view may select. Far more than the BLASes reference, because instances with the same cut share one.
    // It also sizes the RT view's traversal frontiers and visible cluster buffers (36 B per cluster in all). Merged
    // scenes peak at 0.58M (r100), Zorah at 2.8M; an unmerged r100 scene needs 4.3M: ORGCLOD_RT_MAX_LIST_CLUSTERS overrides it.
    uint32_t maxClustersInBvh = 1u << 22;
    // Clusters across all distinct BLASes: about 160 B each with the BLAS batch and its scratch. Peak 229k (r100),
    // 770k (Zorah); past it BLASes are truncated. ORGCLOD_RT_MAX_CLUSTER_REFERENCES overrides it.
    uint32_t maxClusterReferences = 1u << 20;
    uint32_t maxBlases = 1u << 15; // Peak 16k.
    // TLAS rows: 330 B each with the TLAS and its scratch. Peak 324k merged (r100); an unmerged r100 scene needs 552k:
    // ORGCLOD_RT_MAX_INSTANCES overrides it.
    uint32_t maxInstances = 1u << 19;
    uint32_t maxClustersPerInstance = 1u << 16;
    // Clusters built per frame at most; it sizes the one build arena, at 8.4 KiB each. ORGCLOD_RT_BUILD_BUDGET overrides it.
    uint32_t clusterBuildBudget = 1u << 14;
    // Sizes each frame in flight's transient arena, which holds this frame's groups that don't fit the cache, by real
    // size: this many clusters at the largest a cluster can be. ORGCLOD_RT_TRANSIENT_BUDGET overrides it.
    uint32_t transientBuildBudget = 1u << 11;
    uint32_t maxDrawRecords = 1u << 21; // Draw record indices; the draw buffer holds 512k at r100.
    // Placement instance keys: one per (draw, assembly transform) a frame selects clusters through, open-addressed
    // (rayTracingSceneBuild.hlsl CLodRtInstanceKey; docs/merge_hierarchies.md).
    uint32_t maxPlacements = 1u << 20;
    uint32_t requestCapacity = 1u << 16;
    uint32_t visibilityHashEntries = 1u << 19;
    uint32_t blasShareEntries = 1u << 17; // A power of two, at least twice the BLASes expected.
    uint32_t protectedFrames = 2u; // Frames that may still trace what a frame frees; at least the frames in flight.
    uint32_t maxKeepAge = 600u; // Frames a group the RT view stopped using is kept, less when space runs short.
    // ORGCLOD_RT_OMM_POOL_MB overrides it; the index pool is scaled with it.
    uint64_t ommArrayPoolBytes = 128ull * 1024ull * 1024ull; // 27 MiB in use after an r100 flight.
    uint32_t ommIndexUnits = 1u << 17; // Clusters with micromap indices, at CLOD_RT_OMM_INDEX_UNIT_BYTES each; 26k at r100.
    uint64_t ommUploadBytesPerFrame = 32ull << 20; // Baked micromaps and indices uploaded per frame.
    uint64_t ommScratchBytes = 64ull << 20; // For a frame's micromap array builds.
    uint32_t ommRebuildsPerFrame = 1024u; // Cached groups built again with micromaps per frame.
    uint32_t ommTableWritesPerFrame = 4096u;
    uint32_t ommRetryCapacity = 1u << 14; // Loads waiting for micromap pool room.
    uint32_t ommIdleFiles = 64u; // Opened .clodomm files kept with no loaded group.
};

// What it reports, read back each frame.
struct CLodRayTracingStats {
    bool initialized = false;
    uint64_t clasPoolBytes = 0;
    uint64_t clasBytesUsed = 0;
    uint64_t clasMappedBytes = 0; // The memory the pool holds now, the transient arenas' included.
    uint64_t clasIdleBytes = 0; // Of the used: runs the RT view didn't use last frame, from a sample.
    uint32_t clasPagesTakenLastFrame = 0;
    uint32_t drainedLastFrame = 0; // Runs built again to leave a slab that is closing.
    uint32_t unmappedClasTotal = 0; // ORGCLOD_RT_SLAB_VALIDATE: CLAS addresses in slabs without memory.
    uint32_t cachedGroups = 0;
    uint32_t clasBuildsLastFrame = 0;
    uint32_t rejectedClasArgs = 0; // Cumulative: clusters built empty because their arguments were invalid.
    uint64_t clasBuildsTotal = 0;
    uint64_t clasFreedTotal = 0; // Clusters evicted or replaced.
    // The cache, per frame: groups the list needed without a current CLAS (requests), built, cached, transient (and
    // their clusters), that went transient for lack of room, and evicted (stale among them). Groups with no CLAS this
    // frame: over the build budget (not built), or built with no room in the cache or the transient arena (discarded).
    uint32_t requestsLastFrame = 0;
    uint32_t admittedLastFrame = 0;
    uint32_t persistentLastFrame = 0;
    uint32_t transientLastFrame = 0;
    uint32_t transientClustersLastFrame = 0;
    uint32_t refusedLastFrame = 0;
    uint32_t evictedLastFrame = 0;
    uint32_t staleLastFrame = 0;
    uint32_t notBuiltLastFrame = 0;
    uint32_t discardedLastFrame = 0;
    uint32_t discardedClustersLastFrame = 0;
    uint64_t evictedTotal = 0;
    uint64_t transientClustersTotal = 0;
    uint64_t notBuiltTotal = 0;
    uint64_t discardedTotal = 0;
    // Clusters of the list placed without a CLAS, as null references: missing from the BVH that frame.
    uint32_t missingClustersLastFrame = 0;
    uint64_t missingClustersTotal = 0;
    uint32_t keepAge = 0;
    uint32_t cachedPages = 0;
    uint32_t cachedClusters = 0;
    float packingWaste = 0.0f; // The share of cached pages' space unused.
    uint32_t oversizeClusters = 0; // Cumulative: CLAS larger than a page, which stay transient.
    // Free, including what still waits out the frames in flight.
    uint32_t freePages = 0;
    uint32_t freeChunks = 0;
    uint32_t freeEntries = 0;
    uint32_t instances = 0;
    uint32_t distinctBlases = 0;
    uint32_t clustersInBvh = 0;
    uint32_t droppedInstances = 0;
    uint32_t tlasBuildRows = 0; // Rows the last TLAS was built over.
    // Partitioned TLAS, last frame: instance writes, BLAS updates, slots retired, and work dropped for lack of room (slots
    // or argument capacity; retried next frame). Partitions handed out so far, slots in the global partition, free slots.
    uint32_t ptlasWrites = 0, ptlasUpdates = 0, ptlasRetired = 0, ptlasDropped = 0, ptlasPartitions = 0, ptlasGlobal = 0, ptlasFreeSlots = 0;
    // BLAS cache, last frame: BLASes reused, built into blocks, built into the batch because they can't be kept or found
    // no room, entries evicted, and entries kept.
    uint32_t bcHits = 0, bcBuilt = 0, bcBatch = 0, bcUncacheable = 0, bcNoRoom = 0, bcEvicted = 0, bcLive = 0;
    uint64_t clippedInstancesTotal = 0; // Live rows that fell past that bound, summed over frames.
    uint32_t droppedClusters = 0;
    uint32_t droppedBlases = 0;
    uint32_t listClusters = 0;
    uint32_t coarseConsumers = 0;
    uint64_t blasResultBytes = 0;
    uint64_t tlasBytes = 0;
    uint64_t totalMemoryBytes = 0;
    // GPU milliseconds per stage of the scene build, from the last slice to come back.
    float msCount = 0.0f; // Grouping the list by instance, and recording what it needs from the cache.
    float msClasBuild = 0.0f; // The cache's passes and the CLAS build.
    float msAllocate = 0.0f;
    float msPlace = 0.0f;
    float msBlasBuild = 0.0f;
    float msWriteInstances = 0.0f;
    float msTlasBuild = 0.0f;
    // Opacity micromaps.
    bool ommEnabled = false;
    uint64_t ommArrayBytesUsed = 0;
    uint32_t ommIndexUnitsUsed = 0;
    uint64_t ommGroupsLoaded = 0; // Loaded with their baked micromaps, since start.
    uint64_t ommGroupsWithout = 0; // Asked for, but nothing baked for the material, or no room.
    // Why, by OmmLoad::NoneReason: no pages or container, no file, the group not in it, a cluster count that doesn't
    // match, too large to load.
    std::array<uint64_t, 5> ommWithoutReasons{};
    uint64_t ommMicromapsTotal = 0; // Micromaps uploaded, since start.
    uint64_t ommUploadBytesTotal = 0;
    uint32_t ommFilesOpen = 0;
    uint32_t ommPending = 0; // Opening or waiting for upload room.
    uint32_t ommRetries = 0; // Waiting for micromap pool room.
    uint64_t ommReleasedTotal = 0; // Retired under pressure and freed, since start.
    bool ommPressure = false;
    uint32_t rebuiltLastFrame = 0; // Cached groups built again with micromaps.
    uint32_t alphaInstances = 0;
    uint32_t ommInstances = 0;
    uint32_t ommDisabledInstances = 0;
    // With ORGCLOD_SOURCE_GROUP_VALIDATION=1, over every frame: listed clusters compared, those whose page and tables disagree,
    // and those whose CLAS was not of what their page holds.
    uint32_t validationChecked = 0;
    uint32_t validationListMismatches = 0;
    uint32_t validationClasMismatches = 0;
    std::array<uint32_t, 16> comparison{};
    bool comparisonValid = false;
};

// A path traced primary hit at a picked pixel (BR_RT_PIXEL_WATCH_PICK, CLOD_RT_WATCH_PICKED_HIT): what the hit shader
// resolved its material through, the fields a raster pick reads from the visibility key, its cluster and its side band.
struct CLodRtPickedHit {
    uint64_t frame = 0;
    uint32_t x = 0, y = 0;     // render target pixel
    uint32_t instanceId = 0, instanceIndex = 0, clasSlot = 0, primitive = 0;
    uint32_t drawRecord = 0, assemblyTransform = 0, globalGroup = 0, localMeshlet = 0;
    uint32_t assemblyMaterialBase = 0, descriptorMaterialSlot = 0;
    bool partHasMaterialSlots = false;
    uint32_t materialSlot = 0, paletteBase = 0, paletteCount = 0;
    uint32_t hostWord = 0; // The word the host's hit shader recorded for the material it resolved (opaque to CLod).
    std::vector<uint32_t> paletteHostWords; // The first host word of each of the draw's first palette entries (CLodMaterialPaletteEntry::hostWords).
};

// What a host pass that traces the scene reads.
class ICLodRayTracingScene {
public:
    virtual ~ICLodRayTracingScene() = default;

    // Serializes the scene's frame work (BeginFrame) with recording: a pass that reads the descriptors below records under it.
    virtual std::mutex& FrameOperationMutex() noexcept = 0;
    virtual const CLodRayTracingStats& GetStats() const noexcept = 0;
    virtual bool HasTlas() const noexcept = 0;
    virtual uint32_t GetTlasSrv() const noexcept = 0;
    virtual uint32_t GetClasInfoSrv() const noexcept = 0;
    // Per TLAS row (InstanceIndex()): uint4(draw, assembly transform, its part's material slots or 0, 0). See CLOD_RT_INSTANCE_ID_PORTAL.
    virtual uint32_t GetInstanceRowsSrv() const noexcept = 0;

    // Pixel watch (ORGCLOD_RT_PIXEL_WATCH=<luminance>): the path trace pass clears it before tracing and reads it back after.
    // GetPixelWatchUav is CLOD_RT_PT_NO_DESCRIPTOR when it's off. Its readback takes a slice per frame, so a pass that copies
    // it is recorded at execution.
    virtual bool HasPixelWatch() const noexcept = 0;
    virtual uint32_t GetPixelWatchUav() const noexcept = 0;
    virtual float GetPixelWatchBright() const noexcept = 0;
    virtual void DeclarePixelWatch(org::RenderPassBuilder& builder) const = 0;
    // clearPipeline: the host's build of CLodShaders/rayTracingSceneBuild.hlsl's CLodRtClearCS.
    virtual void RecordPixelWatchBegin(org::RecordingContext& recording,
        const std::shared_ptr<const org::PipelineStatePayload>& clearPipeline) = 0;
    virtual void RecordPixelWatchEnd(org::RecordingContext& recording) = 0;
    // The latest picked hits the pixel watch read back, one per picked pixel; empty without BR_RT_PIXEL_WATCH_PICK.
    virtual std::vector<CLodRtPickedHit> GetPickedHits() const = 0;
};

// The host's handle on the system: what creates it, keeps it per frame and shuts it down.
class ICLodRayTracingSystem : public ICLodRayTracingScene {
public:
    // Use the preprocessor's opacity micromaps for alpha-tested groups. Set before EnsureInitialized for the resources to exist.
    virtual void RequestOpacityMicromaps(bool enabled) noexcept = 0;
    // Creates everything at its limits. Safe to call repeatedly; false when the device can't do clusters or a resource could not
    // be made. What it made before that lives as long as the system, so a host that gives up drops the system.
    virtual bool EnsureInitialized(rhi::Device device, const RayTracingFeatureInfo& features) = 0;
    virtual bool IsInitialized() const noexcept = 0;
    virtual const CLodRayTracingLimits& GetLimits() const noexcept = 0;
    // The names DeclareCLodRayTracing declares. Once the graph exists, before its passes are declared.
    virtual void RegisterGraphResources(org::RenderGraph& graph) = 0;
    // At the start of each frame, then BeginFrame, both under FrameOperationMutex.
    virtual void AdvanceFrame() noexcept = 0;
    virtual void BeginFrame(org::clod::CLodGeometryStore& store) = 0;
    // Waits for micromap file opens. Before the geometry store goes away.
    virtual void Shutdown() = 0;
};

// Reads its limit overrides from the environment.
std::shared_ptr<ICLodRayTracingSystem> CreateCLodRayTracingSystem();

// What a pass that traces the scene reads: the TLAS, and through it the BLASes, the CLAS pool and micromap arrays, plus the CLAS
// info and instance rows hits read. By name, so a pass declares it without the system.
void DeclareCLodRayTracing(org::RenderPassBuilder& builder);

} // namespace org::clod
