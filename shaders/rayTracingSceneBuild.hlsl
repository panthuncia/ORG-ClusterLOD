// Builds the ray tracing scene from the RT view's cluster list:
//   CLodRtCache*CS: the CLAS cache, which builds what culling asked for (below)
//   Count -> Allocate -> AllocateFinish -> Place: groups the unordered cluster list by instance, one CLAS address array per BLAS
//   CLodRtWriteInstancesCS: TLAS instances, once the BLAS addresses are known
#include "CLodShaders/CLod/clodPageFormat.h"
#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodRasterTypes.hlsli"
#include "CLodShaders/include/clodClusterTypes.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodHost/clod_material.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"
#include "ORGModuleServices/Modules/orgRtasArgs.hlsli"
#include "CLodShaders/include/clodRayTracingScene.hlsli"
#include "CLodShaders/include/clodRayTracingCache.hlsli"
#include "CLodHost/clod_material_raster.hlsli"
#include "CLodHost/clod_material_ray.hlsli"
#include "CLodShaders/CLod/RootConstants/clodRayTracingSetupRootConstants.h"

// The frame's transient arena slice and CLAS IDs, and the BLAS cache's frame number, from the per-frame buffer's frame number
// (M6 step 9c): the scene build is recorded once and replayed, so its root constants are the same every frame. They hold slice
// 0's arena unit and ID base; a frame takes slice frame % (CLOD_RT_CACHE_PROTECTED_FRAMES + 1), the system's transient slices.
uint CLodRtSceneFrameNumber()
{
    ConstantBuffer<ClodFrameConstants> scenePerFrame = ClodFrame();
    return scenePerFrame.frameIndex;
}
uint CLodRtSceneArenaSlot()
{
    return CLodRtSceneFrameNumber() % (CLOD_RT_CACHE_PROTECTED_FRAMES + 1u);
}
#undef CLOD_RT_CACHE_TRANSIENT_ARENA_UNIT
#define CLOD_RT_CACHE_TRANSIENT_ARENA_UNIT (UintRootConstant46 + CLodRtSceneArenaSlot() * CLOD_RT_CACHE_TRANSIENT_ARENA_UNITS)
#undef CLOD_RT_CACHE_TRANSIENT_ID_BASE
#define CLOD_RT_CACHE_TRANSIENT_ID_BASE (UintRootConstant41 + CLodRtSceneArenaSlot() * CLOD_RT_CACHE_BUDGET)
#undef CLOD_RT_BC_FRAME
#define CLOD_RT_BC_FRAME CLodRtSceneFrameNumber()

[numthreads(256, 1, 1)]
void CLodRtClearCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CLEAR_WORD_COUNT) {
        return;
    }
    // Through the kind of view the buffer has: any other is undefined.
    const uint stride = CLOD_RT_CLEAR_STRIDE;
    const uint element = id.x / max(stride / 4u, 1u);
    if (stride == 4u) {
        RWStructuredBuffer<uint> target = ResourceDescriptorHeap[CLOD_RT_CLEAR_UAV];
        target[element] = 0u;
    }
    else if (stride == 8u) {
        RWStructuredBuffer<uint2> target = ResourceDescriptorHeap[CLOD_RT_CLEAR_UAV];
        if ((id.x & 1u) == 0u) target[element] = 0u.xx;
    }
    else if (stride == 16u) {
        RWStructuredBuffer<uint4> target = ResourceDescriptorHeap[CLOD_RT_CLEAR_UAV];
        if ((id.x & 3u) == 0u) target[element] = 0u.xxxx;
    }
    else {
        RWByteAddressBuffer target = ResourceDescriptorHeap[CLOD_RT_CLEAR_UAV];
        target.Store(id.x * 4u, 0u);
    }
}

// ---- The CLAS cache (clodRayTracingCache.hlsli)
//
// Driven by the RT view's cluster list, after culling: the list is the scene, and every run it names gets a CLAS this
// frame when the build budget and memory allow. First:
//   Begin          this frame's table of runs is emptied
//   Index          every entry's run goes into it
//   OmmMark        under micromap pool pressure, the micromaps that recently used entries were built with
// Count (below, with the BLAS grouping) adds the runs the list names, marks those with a current CLAS used, and sets the
// others' bits in the demand bitset. Then:
//   Collect        the demanded runs, in ascending row order: this frame's requests
//   OmmRetire      under micromap pool pressure, micromaps no entry recently used are retired
//   Evict          entries built with retired micromaps, and while pages, chunks or entries run short, idle ones give
//                  what they hold back
//   Admit          requests within the build budget, runs usable last frame first; then cached runs to build again
//                  with their micromaps, with what is left: consecutive build arguments each, at computed offsets
//   Assign         an entry and CLAS ID chunks for each, usable-last-frame runs first, while there are; the rest are
//                  transient, with the frame's own IDs
//   Args           one argument record per cluster
//   (implicit CLAS build into the build arena)
//   Pack           each entry's clusters packed into pages while there are; then what isn't cached is placed by real
//                  size in this frame's transient arena while it has room, and has no CLAS this frame if it hasn't
//   (move into the pages and the transient arena)
//   End            the queue tails, the keep age, the frame's counters, the frame number
// Every one-group pass takes items in a fixed order with prefix sums, so what gets built, cached and placed depends only
// on the list and the cache's state, never on timing. A queue gives out only what was freed PROTECTED_FRAMES ago or
// before, so nothing a frame in flight may trace is reused, and a transient arena is moved into again only
// PROTECTED_FRAMES + 1 frames later. Nothing traces the build arena: the scene pass empties it before it ends.

// Within the batch's declared limits, and every index names one of the cluster's vertices. Anything else is undefined
// for the build; it can hang the GPU. indexByteBase is the cluster's first index byte in the slab.
bool CLodRtClusterArgumentsValid(uint slabDescriptor, uint indexByteBase, uint triangleCount, uint vertexCount)
{
    if (triangleCount > MS_MESHLET_SIZE || vertexCount > MS_MESHLET_SIZE) return false;
    if (triangleCount == 0u) return true;
    if (vertexCount == 0u) return false;
    ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(slabDescriptor)];
    const uint byteCount = triangleCount * 3u;
    const uint firstWord = indexByteBase & ~3u;
    const uint lastWord = (indexByteBase + byteCount - 1u) & ~3u;
    for (uint word = firstWord; word <= lastWord; word += 4u) {
        const uint packed = slab.Load(word);
        [unroll]
        for (uint b = 0u; b < 4u; ++b) {
            const uint byteAddress = word + b;
            if (byteAddress >= indexByteBase && byteAddress < indexByteBase + byteCount && ((packed >> (8u * b)) & 0xFFu) >= vertexCount) {
                return false;
            }
        }
    }
    return true;
}

uint CLodRtCacheFrame()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    return ctrl.Load(CLOD_RT_CTRL_FRAME * 4u);
}

void CLodRtCacheCount(uint word, uint value)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    ctrl.InterlockedAdd(word * 4u, value);
}

uint64_t CLodRtCachePoolAddress()
{
    return uint64_t(CLOD_RT_CACHE_POOL_LOW) | (uint64_t(CLOD_RT_CACHE_POOL_HIGH) << 32u);
}

// A word of the slab table (CLOD_RT_SLAB_*).
uint CLodRtSlabWord(uint word)
{
    RWByteAddressBuffer table = ResourceDescriptorHeap[CLOD_RT_CACHE_SLAB_TABLE_UAV];
    return table.Load(word * 4u);
}

uint CLodRtPageSlabState(uint page, uint pagesPerSlab)
{
    return CLodRtSlabWord(CLOD_RT_SLAB_CLAS_STATES + page / pagesPerSlab);
}

// ---- What is free: 0 pages (this frame's list), 1 chunks, 2 entries (queues).

uint CLodRtQueueCount(uint queue)
{
    return queue == 0u ? CLOD_RT_CACHE_PAGE_COUNT : (queue == 1u ? CLOD_RT_CACHE_CHUNK_COUNT : CLOD_RT_CACHE_ENTRY_COUNT);
}

uint CLodRtQueueBase(uint queue)
{
    return queue == 0u ? 0u : (queue == 1u ? CLOD_RT_CACHE_PAGE_COUNT : CLOD_RT_CACHE_PAGE_COUNT + CLOD_RT_CACHE_CHUNK_COUNT);
}

uint CLodRtQueueItem(uint queue, uint position)
{
    RWByteAddressBuffer queues = ResourceDescriptorHeap[CLOD_RT_CACHE_QUEUES_UAV];
    return queues.Load((CLodRtQueueBase(queue) + position % CLodRtQueueCount(queue)) * 4u);
}

// Reserves count places at a queue's tail and returns the first. Every item exists once, so a queue never overflows.
uint CLodRtQueuePushPlaces(uint queue, uint count)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    uint first = 0u;
    ctrl.InterlockedAdd((CLOD_RT_CTRL_PAGE_TAIL + queue * 2u) * 4u, count, first);
    return first;
}

void CLodRtQueueWrite(uint queue, uint position, uint item)
{
    RWByteAddressBuffer queues = ResourceDescriptorHeap[CLOD_RT_CACHE_QUEUES_UAV];
    queues.Store((CLodRtQueueBase(queue) + position % CLodRtQueueCount(queue)) * 4u, item);
}

// How many items a queue can give out now: those freed PROTECTED_FRAMES frames ago or before. The page list holds no others.
uint CLodRtQueueAvailable(uint queue, uint frame)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    if (queue == 0u) return ctrl.Load(CLOD_RT_CTRL_PAGE_TAIL * 4u) - ctrl.Load(CLOD_RT_CTRL_PAGE_HEAD * 4u);
    const uint safeTail = ctrl.Load((CLOD_RT_CTRL_TAIL_HISTORY + ((frame - CLOD_RT_CACHE_PROTECTED_FRAMES) % CLOD_RT_CACHE_HISTORY) * 3u + queue) * 4u);
    const uint head = ctrl.Load((CLOD_RT_CTRL_PAGE_HEAD + queue * 2u) * 4u);
    return safeTail - head <= CLodRtQueueCount(queue) ? safeTail - head : 0u;
}

// ---- Entries

// Gives back everything an entry holds. The caller has checked that it is live.
void CLodRtCacheFreeEntry(uint entry)
{
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    RWStructuredBuffer<uint> pageNext = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_NEXT_UAV];
    const uint base = entry * CLOD_RT_CACHE_ENTRY_BYTES;
    const uint4 head = entries.Load4(base); // its run's page, pages, first page, micromap slot + 1
    const uint chunks = entries.Load(base + 16u);
    const uint units = entries.Load(base + CLOD_RT_CACHE_ENTRY_UNITS_OFFSET);
    const uint clusters = entries.Load(base + CLOD_RT_CACHE_ENTRY_CLUSTERS_OFFSET) >> 16u;
    entries.Store(base, 0u);
    const uint chunkPlace = CLodRtQueuePushPlaces(1u, chunks);
    [loop]
    for (uint c = 0u; c < chunks; ++c) {
        CLodRtQueueWrite(1u, chunkPlace + c, entries.Load(base + CLOD_RT_CACHE_ENTRY_CHUNKS_OFFSET + c * 4u));
    }
    // Its own pages, then its tail's page, which other tails may share: a page is free when its last user goes. The page lists
    // from PROTECTED_FRAMES on have it.
    const uint frame = CLodRtCacheFrame();
    RWStructuredBuffer<uint> pageRefs = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_REFS_UAV];
    uint page = head.z;
    [loop]
    for (uint p = 0u; p < head.y; ++p) {
        const uint next = pageNext[page];
        uint previous = 0u;
        InterlockedAdd(pageRefs[page], 0xFFFFFFFFu, previous);
        if (previous == 1u) {
            pageNext[page] = frame;
            CLodRtCacheCount(CLOD_RT_CTRL_CACHED_PAGES, 0xFFFFFFFFu);
        }
        page = next;
    }
    CLodRtQueueWrite(2u, CLodRtQueuePushPlaces(2u, 1u), entry);
    CLodRtCacheCount(CLOD_RT_CTRL_CACHED_GROUPS, 0xFFFFFFFFu);
    CLodRtCacheCount(CLOD_RT_CTRL_CACHED_CLUSTERS, 0u - clusters);
    CLodRtCacheCount(CLOD_RT_CTRL_CACHED_UNITS, 0u - units);
    CLodRtCacheCount(CLOD_RT_CTRL_FREED_TOTAL, clusters);
}

// The entry of a row's run, if it has one.
bool CLodRtCacheRowEntry(uint frame, uint row, uint2 key, out uint entry)
{
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    return CLodRtRowEntry(entries, rows.Load(CLodRtRunRowOffset(frame, row) + CLOD_RT_RUN_ROW_ENTRY_OFFSET), key, entry);
}

// As the CPU's OmmHash (CLodRayTracingSystem.cpp).
uint CLodRtOmmHash(uint4 name)
{
    uint h = name.x * 0x9E3779B1u;
    h = (h ^ (h >> 15u) ^ name.y) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13u) ^ name.z) * 0xC2B2AE35u;
    h = (h ^ (h >> 16u) ^ name.w) * 0x9E3779B1u;
    return (h ^ (h >> 15u)) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u);
}

// The table slot of a run's micromaps for a material, or INVALID when the CPU has not loaded (or ruled out) any.
uint CLodRtOmmLookup(uint4 name)
{
    RWStructuredBuffer<uint4> table = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_TABLE_UAV];
    uint slot = CLodRtOmmHash(name);
    [loop]
    for (uint probe = 0u; probe < CLOD_RT_OMM_TABLE_PROBES; ++probe) {
        const uint4 found = table[slot * 2u];
        if (all(found == name)) return slot;
        if (found.x == 0u) return CLOD_RT_CACHE_INVALID;
        slot = (slot + 1u) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u); // Past tombstones too.
    }
    return CLOD_RT_CACHE_INVALID;
}

// A one-group exclusive prefix sum over CLOD_RT_CACHE_GROUP_THREADS threads, for the assign and pack passes.
groupshared uint gsCacheWaveSums[64];
groupshared uint gsCacheScanTotal;

uint CLodRtCacheGroupScan(uint value, uint tid, out uint total)
{
    const uint lanes = WaveGetLaneCount();
    const uint waves = CLOD_RT_CACHE_GROUP_THREADS / lanes;
    const uint prefix = WavePrefixSum(value);
    if (WaveGetLaneIndex() == lanes - 1u) gsCacheWaveSums[tid / lanes] = prefix + value;
    GroupMemoryBarrierWithGroupSync();
    if (tid < waves) {
        const uint sum = gsCacheWaveSums[tid];
        const uint before = WavePrefixSum(sum);
        gsCacheWaveSums[tid] = before;
        if (tid == waves - 1u) gsCacheScanTotal = before + sum;
    }
    GroupMemoryBarrierWithGroupSync();
    const uint result = prefix + gsCacheWaveSums[tid / lanes];
    total = gsCacheScanTotal;
    GroupMemoryBarrierWithGroupSync();
    return result;
}

// Once: the chunk and entry queues full, and their history at their tails, so all of it can be given out from the first frame.
// Frame marks start above zero, which means never used.
[numthreads(256, 1, 1)]
void CLodRtCacheInitCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    if (id.x == 0u) {
        ctrl.Store(CLOD_RT_CTRL_FRAME * 4u, CLOD_RT_CACHE_HISTORY);
        ctrl.Store(CLOD_RT_CTRL_KEEP_AGE * 4u, CLOD_RT_CACHE_MAX_KEEP_AGE);
        [unroll]
        for (uint q = 1u; q < 3u; ++q) {
            ctrl.Store((CLOD_RT_CTRL_PAGE_TAIL + q * 2u) * 4u, CLodRtQueueCount(q));
            [unroll]
            for (uint h = 0u; h < CLOD_RT_CACHE_HISTORY; ++h) ctrl.Store((CLOD_RT_CTRL_TAIL_HISTORY + h * 3u + q) * 4u, CLodRtQueueCount(q));
        }
    }
    RWByteAddressBuffer queues = ResourceDescriptorHeap[CLOD_RT_CACHE_QUEUES_UAV];
    [unroll]
    for (uint q = 1u; q < 3u; ++q) {
        if (id.x < CLodRtQueueCount(q)) queues.Store((CLodRtQueueBase(q) + id.x) * 4u, id.x);
    }
}

// This frame's half of the table of runs, emptied. It goes first: everything after finds runs through it.
[numthreads(256, 1, 1)]
void CLodRtCacheBeginCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_RUN_ROWS) return;
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    const uint offset = CLodRtRunRowOffset(CLodRtCacheFrame(), id.x);
    rows.Store4(offset, uint4(0u, 0u, 0u, 0u));
    rows.Store4(offset + 16u, uint4(0u, 0u, 0u, 0u));
}

// Per entry: its run's row. An entry whose run finds no place (its probes all taken) idles until it is evicted.
[numthreads(256, 1, 1)]
void CLodRtCacheIndexCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CACHE_ENTRY_COUNT) return;
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    const uint base = id.x * CLOD_RT_CACHE_ENTRY_BYTES;
    const uint2 key = uint2(entries.Load(base), entries.Load(base + CLOD_RT_CACHE_ENTRY_GROUP_OFFSET));
    if (key.x == 0u) return;
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    const uint frame = CLodRtCacheFrame();
    const uint row = CLodRtClaimRunRow(rows, frame, key);
    if (row == CLOD_RT_CACHE_INVALID) return;
    const uint offset = CLodRtRunRowOffset(frame, row);
    rows.Store(offset + CLOD_RT_RUN_ROW_ENTRY_OFFSET, id.x + 1u);
    rows.Store(offset + CLOD_RT_RUN_ROW_CLUSTERS_OFFSET, entries.Load(base + CLOD_RT_CACHE_ENTRY_CLUSTERS_OFFSET));
}

// ---- This frame's list of free pages, in three passes: counts per slab, a place in the list for each slab, the pages. A page
// can be given out when its slab is open, no run uses it, and the frames that might trace what was there are done. The counts
// of used pages go back to the CPU, which decides about slabs (SlabPool).

bool CLodRtPageFree(uint page, uint state, uint frame, bool used)
{
    RWStructuredBuffer<uint> pageNext = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_NEXT_UAV];
    return (state == CLOD_RT_SLAB_OPEN || state == CLOD_RT_SLAB_KEPT) && !used && frame - pageNext[page] >= CLOD_RT_CACHE_PROTECTED_FRAMES;
}

// A group's pages are of one slab.
[numthreads(64, 1, 1)]
void CLodRtCacheCountPagesCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CACHE_PAGE_COUNT || id.x < CLodRtSlabWord(CLOD_RT_SLAB_CLAS_FIRST_PAGE)) return;
    const uint slab = id.x / CLodRtSlabWord(CLOD_RT_SLAB_CLAS_PAGES);
    const uint state = CLodRtSlabWord(CLOD_RT_SLAB_CLAS_STATES + slab);
    if (state == CLOD_RT_SLAB_NONE) return;
    RWStructuredBuffer<uint> pageRefs = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_REFS_UAV];
    const bool used = pageRefs[id.x] != 0u;
    const uint live = WaveActiveCountBits(used);
    const uint free = WaveActiveCountBits(CLodRtPageFree(id.x, state, CLodRtCacheFrame(), used));
    if (!WaveIsFirstLane()) return;
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    if (live != 0u) ctrl.InterlockedAdd((CLOD_RT_CTRL_SLAB_LIVE + slab) * 4u, live);
    if (free != 0u) ctrl.InterlockedAdd((CLOD_RT_CTRL_SLAB_FREE + slab) * 4u, free);
}

// Slab by slab from the pool's start.
[numthreads(1, 1, 1)]
void CLodRtCachePlacePagesCS()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    const uint slabs = min(CLodRtSlabWord(CLOD_RT_SLAB_CLAS_COUNT), CLOD_RT_SLABS_MAX);
    uint total = 0u;
    [loop]
    for (uint slab = 0u; slab < slabs; ++slab) {
        const uint word = (CLOD_RT_CTRL_SLAB_FREE + slab) * 4u;
        const uint free = ctrl.Load(word);
        ctrl.Store(word, total);
        total += free;
    }
    ctrl.Store(CLOD_RT_CTRL_PAGE_HEAD * 4u, 0u);
    ctrl.Store(CLOD_RT_CTRL_PAGE_TAIL * 4u, total);
    ctrl.Store(CLOD_RT_CTRL_SLAB_TICK * 4u, CLodRtSlabWord(CLOD_RT_SLAB_TICK));
}

[numthreads(64, 1, 1)]
void CLodRtCacheListPagesCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CACHE_PAGE_COUNT || id.x < CLodRtSlabWord(CLOD_RT_SLAB_CLAS_FIRST_PAGE)) return;
    const uint slab = id.x / CLodRtSlabWord(CLOD_RT_SLAB_CLAS_PAGES);
    const uint state = CLodRtSlabWord(CLOD_RT_SLAB_CLAS_STATES + slab);
    if (state != CLOD_RT_SLAB_OPEN && state != CLOD_RT_SLAB_KEPT) return;
    RWStructuredBuffer<uint> pageRefs = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_REFS_UAV];
    const bool free = CLodRtPageFree(id.x, state, CLodRtCacheFrame(), pageRefs[id.x] != 0u);
    const uint count = WaveActiveCountBits(free);
    if (count == 0u) return;
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    uint place = 0u;
    if (WaveIsFirstLane()) ctrl.InterlockedAdd((CLOD_RT_CTRL_SLAB_FREE + slab) * 4u, count, place);
    place = WaveReadLaneFirst(place) + WavePrefixCountBits(free);
    if (free) CLodRtQueueWrite(0u, place, id.x);
}

// Per entry, before a frame that retires micromaps: those its CLAS were built with are in use as long as it is. Micromaps of
// transient CLAS are marked when those are admitted.
[numthreads(256, 1, 1)]
void CLodRtCacheOmmMarkCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CACHE_ENTRY_COUNT) return;
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    const uint base = id.x * CLOD_RT_CACHE_ENTRY_BYTES;
    const uint ommSlotPlusOne = entries.Load(base + CLOD_RT_CACHE_ENTRY_OMM_OFFSET);
    if (entries.Load(base) == 0u || ommSlotPlusOne == 0u) return;
    RWStructuredBuffer<uint> used = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_USED_UAV];
    InterlockedMax(used[ommSlotPlusOne - 1u], entries.Load(base + CLOD_RT_CACHE_ENTRY_USED_OFFSET));
}

// Now and then, and all the time under micromap pool pressure, a window of the table per frame: a slot no CLAS used for the given time
// is retired, and Evict takes a CLAS built with it (without pressure there is none, that time being longer than any CLAS is kept). The CPU frees what it held once this frame's readback is back, by when nothing can be
// tracing those CLAS. A slot not used yet has until the window comes round again.
[numthreads(64, 1, 1)]
void CLodRtCacheOmmRetireCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CACHE_OMM_RETIRE_WINDOW) return;
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    RWStructuredBuffer<uint4> table = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_TABLE_UAV];
    RWStructuredBuffer<uint> used = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_USED_UAV];
    const uint slot = (ctrl.Load(CLOD_RT_CTRL_OMM_RETIRE_CURSOR * 4u) + id.x) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u);
    const uint4 entry = table[slot * 2u];
    if (entry.x == 0u || entry.x == CLOD_RT_OMM_TOMBSTONE) return;
    const uint frame = CLodRtCacheFrame();
    const uint lastUsed = used[slot];
    if (lastUsed == 0u) used[slot] = frame;
    if (lastUsed == 0u || frame - lastUsed <= CLOD_RT_CACHE_OMM_RETIRE >> 16u) return;
    table[slot * 2u] = uint4(CLOD_RT_OMM_TOMBSTONE, entry.yzw);
    used[slot] = 0u;
    uint released = 0u;
    ctrl.InterlockedAdd(CLOD_RT_CTRL_OMM_RELEASED * 4u, 1u, released);
    RWStructuredBuffer<uint4> releases = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_RELEASE_UAV];
    releases[released] = uint4(slot, entry.xyz);
}

// The table slot + 1 of the micromaps the asking material was baked with, once the CPU has loaded them; until then 0, and the
// run is listed for the CPU. ruledOut: there are none to wait for.
uint CLodRtCacheRequestMicromaps(uint2 key, uint stamp, uint clusters, uint identity, uint frame, out bool ruledOut)
{
    ruledOut = identity == 0u;
    if (CLOD_RT_CACHE_OMM_ACTIVE == 0u || identity == 0u) return 0u;
    const uint4 name = uint4(CLodPageNamePart(key.x - 1u) + 1u, key.y - 1u, stamp, identity);
    const uint slot = CLodRtOmmLookup(name);
    if (slot != CLOD_RT_CACHE_INVALID) {
        RWStructuredBuffer<uint4> table = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_TABLE_UAV];
        ruledOut = table[slot * 2u + 1u].x == CLOD_RT_OMM_NONE;
        if (ruledOut) return 0u;
        RWStructuredBuffer<uint> used = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_USED_UAV];
        InterlockedMax(used[slot], frame); // What is built with them may stay transient, which no entry says.
        return slot + 1u;
    }
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    uint wanted = 0u;
    ctrl.InterlockedAdd(CLOD_RT_CTRL_OMM_WANTED * 4u, 1u, wanted);
    if (wanted < CLOD_RT_CACHE_BUDGET) {
        RWStructuredBuffer<uint4> wantedList = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_WANTED_UAV];
        wantedList[wanted * 2u] = name;
        wantedList[wanted * 2u + 1u] = uint4(CLodPageNameEntry(key.x - 1u), clusters, 0u, 0u);
    }
    return 0u;
}

// The table slot + 1 of the micromaps a used entry was built without, if they are in by now; else it asks for them again. State,
// not an event: an entry whose rebuild found no room, or whose request was lost, comes back here at its next turn. Nothing else
// brings them to a run that stays in use, and rays test its alpha at another mip until then (ClodHostRayThrough's testMip).
uint CLodRtCacheAwaitedMicromaps(uint base, uint frame)
{
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    const uint identity = entries.Load(base + CLOD_RT_CACHE_ENTRY_IDENTITY_OFFSET);
    if (CLOD_RT_CACHE_OMM_ACTIVE == 0u || identity == 0u || entries.Load(base + CLOD_RT_CACHE_ENTRY_OMM_OFFSET) != 0u) return 0u;
    const uint2 key = uint2(entries.Load(base), entries.Load(base + CLOD_RT_CACHE_ENTRY_GROUP_OFFSET));
    const uint stamp = entries.Load(base + CLOD_RT_CACHE_ENTRY_STAMP_OFFSET);
    // The list used the run this frame, but its page may have other content or another place by now: then the entry is replaced.
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    const uint row = CLodRtFindRunRow(rows, frame, key);
    if (row == CLOD_RT_CACHE_INVALID || rows.Load(CLodRtRunRowOffset(frame, row) + CLOD_RT_RUN_ROW_MARK_OFFSET) != frame) return 0u;
    bool ruledOut = false;
    const uint slotPlusOne = CLodRtCacheRequestMicromaps(key, stamp, entries.Load(base + CLOD_RT_CACHE_ENTRY_CLUSTERS_OFFSET), identity, frame, ruledOut);
    if (ruledOut) entries.Store(base + CLOD_RT_CACHE_ENTRY_IDENTITY_OFFSET, 0u);
    return slotPlusOne;
}

// Lists a run to be built again this frame, with the micromaps of a table slot + 1. At most once per entry and frame: two rebuilds
// of a run would leave it two entries. drain: it must leave a closing slab, a few a frame; until its turn the run stays where it is.
void CLodRtListRebuild(uint entry, uint ommSlotPlusOne, bool drain)
{
    RWByteAddressBuffer rebuilds = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_REBUILD_UAV];
    if (drain) {
        uint asked = 0u;
        rebuilds.InterlockedAdd(4u, 1u, asked);
        if (asked >= CLOD_RT_REBUILD_DRAINS_PER_FRAME) return;
    }
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    const uint base = entry * CLOD_RT_CACHE_ENTRY_BYTES;
    const uint2 key = uint2(entries.Load(base), entries.Load(base + CLOD_RT_CACHE_ENTRY_GROUP_OFFSET));
    uint place = 0u;
    rebuilds.InterlockedAdd(0u, 1u, place);
    if (place >= CLOD_RT_CACHE_OMM_REBUILD_CAPACITY) return;
    rebuilds.Store4(16u + place * 16u, uint4(key, entries.Load(base + CLOD_RT_CACHE_ENTRY_STAMP_OFFSET),
        (drain ? CLOD_RT_REBUILD_DRAIN : 0u) | ommSlotPlusOne));
}

// Whether any of an entry's pages is in a closing slab.
bool CLodRtEntryDrains(uint base)
{
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    RWStructuredBuffer<uint> pageNext = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_NEXT_UAV];
    const uint pagesPerSlab = CLodRtSlabWord(CLOD_RT_SLAB_CLAS_PAGES);
    const uint2 pages = entries.Load2(base + 4u); // count, first
    uint page = pages.y;
    [loop]
    for (uint p = 0u; p < pages.x; ++p) {
        if (CLodRtPageSlabState(page, pagesPerSlab) == CLOD_RT_SLAB_CLOSING) return true;
        page = pageNext[page];
    }
    return false;
}

// Per entry: one whose micromaps were retired gives back what it holds, and so does one not used for the idle time (a quarter of it
// while the device is short of memory). A sixteenth of the entries is looked at for that each frame. While chunks or entries run short, or pages with no more slabs to come, all are, and
// go by the current keep age (four times that for a part's base, which has no coarser stand-in). A run in a closing slab goes if it is idle, and is listed to be built elsewhere if it is used.
// A used one still without its micromaps asks for them at its turn, and is listed to be built with them once they are in.
// Never one this frame's list used: the frames before it that may still trace its CLAS are safe anyway, because the queues
// give what is freed out again only after them. An entry whose page holds something else now ages like any other.
[numthreads(64, 1, 1)]
void CLodRtCacheEvictCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_CACHE_ENTRY_COUNT) return;
    const uint frame = CLodRtCacheFrame();
    const uint slabFlags = CLodRtSlabWord(CLOD_RT_SLAB_FLAGS);
    const bool draining = (slabFlags & CLOD_RT_SLAB_FLAG_DRAINING) != 0u;
    const bool turn = ((id.x / 64u) & 15u) == (frame & 15u);
    const bool scarce = ((slabFlags & CLOD_RT_SLAB_FLAG_FULL) != 0u && CLodRtQueueAvailable(0u, frame) < CLOD_RT_CACHE_WATERMARK_PAGES)
        || CLodRtQueueAvailable(1u, frame) < CLOD_RT_CACHE_BUDGET / 8u
        || CLodRtQueueAvailable(2u, frame) < CLOD_RT_CACHE_BUDGET / 8u;
    if (!turn && !scarce && !draining && CLOD_RT_CACHE_OMM_RETIRE_WINDOW == 0u) return;
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    const uint base = id.x * CLOD_RT_CACHE_ENTRY_BYTES;
    if (entries.Load(base) == 0u) return;
    const uint2 use = entries.Load2(base + CLOD_RT_CACHE_ENTRY_USED_OFFSET); // last frame, flags
    if (use.x == frame) {
        const uint awaited = turn ? CLodRtCacheAwaitedMicromaps(base, frame) : 0u;
        if (draining && CLodRtEntryDrains(base)) CLodRtListRebuild(id.x, awaited != 0u ? awaited : entries.Load(base + CLOD_RT_CACHE_ENTRY_OMM_OFFSET), true);
        else if (awaited != 0u) CLodRtListRebuild(id.x, awaited, false);
        return;
    }
    if (turn) CLodRtCacheCount(CLOD_RT_CTRL_IDLE_PAGES, entries.Load(base + 4u));
    const uint idle = frame - use.x;
    const uint ages = (use.y & CLOD_RT_CACHE_ENTRY_FLAG_BASE) != 0u ? 4u : 1u;
    const uint longest = CLodRtSlabWord(CLOD_RT_SLAB_IDLE_FRAMES) / ((slabFlags & CLOD_RT_SLAB_FLAG_SHORT) != 0u ? 4u : 1u);
    bool evict = idle > longest || (draining && idle > CLOD_RT_DRAIN_IDLE_FRAMES && CLodRtEntryDrains(base));
    if (scarce) {
        RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
        evict = evict || idle > ctrl.Load(CLOD_RT_CTRL_KEEP_AGE * 4u) * ages;
    }
    const uint ommSlotPlusOne = entries.Load(base + CLOD_RT_CACHE_ENTRY_OMM_OFFSET);
    if (!evict && CLOD_RT_CACHE_OMM_RETIRE_WINDOW != 0u && ommSlotPlusOne != 0u) {
        RWStructuredBuffer<uint4> table = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_TABLE_UAV];
        evict = table[(ommSlotPlusOne - 1u) * 2u].x == CLOD_RT_OMM_TOMBSTONE;
    }
    if (!evict) return;
    CLodRtCacheFreeEntry(id.x);
    CLodRtCacheCount(CLOD_RT_CTRL_EVICTED, 1u);
    CLodRtCacheCount(CLOD_RT_CTRL_EVICTED_TOTAL, 1u);
}

// ---- Collect: the demand bitset into this frame's requests

groupshared uint gsCollectCount;

// One group: each thread takes a summary word, whose bits name the bitset words with demanded runs; a prefix sum over
// the runs they hold places them in ascending row order. Bits are cleared as they are read, so the
// bitset is empty for the next frame's Count. The work follows the words that were touched, apart from the summary.
[numthreads(CLOD_RT_CACHE_GROUP_THREADS, 1, 1)]
void CLodRtCacheCollectCS(uint tid : SV_GroupIndex)
{
    RWByteAddressBuffer demand = ResourceDescriptorHeap[CLOD_RT_CACHE_DEMAND_UAV];
    RWStructuredBuffer<uint2> requests = ResourceDescriptorHeap[CLOD_RT_CACHE_REQUESTS_UAV];
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    const uint frame = CLodRtCacheFrame();
    if (tid == 0u) gsCollectCount = 0u;
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for (uint base = 0u; base < CLOD_RT_DEMAND_SUMMARY_WORDS; base += CLOD_RT_CACHE_GROUP_THREADS) {
        const uint summaryIndex = base + tid;
        const uint summary = summaryIndex < CLOD_RT_DEMAND_SUMMARY_WORDS ? demand.Load(summaryIndex * 4u) : 0u;
        uint runs = 0u;
        uint bits = summary;
        [loop]
        while (bits != 0u) {
            const uint b = firstbitlow(bits);
            bits &= bits - 1u;
            runs += countbits(demand.Load(CLOD_RT_DEMAND_BITS_OFFSET + (summaryIndex * 32u + b) * 4u));
        }
        uint total = 0u;
        uint place = gsCollectCount + CLodRtCacheGroupScan(runs, tid, total);
        bits = summary;
        [loop]
        while (bits != 0u) {
            const uint b = firstbitlow(bits);
            bits &= bits - 1u;
            const uint wordIndex = summaryIndex * 32u + b;
            uint word = demand.Load(CLOD_RT_DEMAND_BITS_OFFSET + wordIndex * 4u);
            demand.Store(CLOD_RT_DEMAND_BITS_OFFSET + wordIndex * 4u, 0u);
            [loop]
            while (word != 0u) {
                const uint bit = firstbitlow(word);
                word &= word - 1u;
                const uint row = wordIndex * 32u + bit;
                if (place < CLOD_RT_CACHE_REQUEST_CAPACITY) {
                    requests[place] = uint2(row, rows.Load(CLodRtRunRowOffset(frame, row) + CLOD_RT_RUN_ROW_IDENTITY_OFFSET));
                }
                ++place;
            }
        }
        if (summary != 0u) demand.Store(summaryIndex * 4u, 0u);
        GroupMemoryBarrierWithGroupSync(); // Everyone has read gsCollectCount.
        if (tid == 0u) gsCollectCount += total;
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        const uint kept = min(gsCollectCount, CLOD_RT_CACHE_REQUEST_CAPACITY);
        ctrl.Store(CLOD_RT_CTRL_REQUESTS * 4u, kept);
        ctrl.InterlockedAdd(CLOD_RT_CTRL_NOT_BUILT * 4u, gsCollectCount - kept); // Past the request list: not built.
    }
}

// ---- Admit: requests within the build budget

groupshared uint gsAdmitClusters;
groupshared uint gsAdmitRanges;
groupshared uint gsAdmitFull;
groupshared uint gsAdmitClustersTaken;
groupshared uint gsAdmitRangesTaken;

// Whether CLAS can be built from a run: at most as many clusters as an entry holds, float positions, in a triangle page.
bool CLodRtRunBuildable(uint page, uint clusters)
{
    const uint count = clusters >> 16u;
    if (page == CLOD_PAGE_NONE || count == 0u || count > CLOD_RT_CACHE_MAX_RUN_CLUSTERS) return false;
    const CLodPageHeader header = LoadPageHeader(CLodPageDescriptorIndex(page), CLodPageByteOffset(page));
    return header.formatAndKind == CLOD_TRIANGLE_PAGE_MAGIC && header.positionFormat == CLOD_POSITION_FORMAT_FLOAT3;
}

// One group, three passes over a fixed order: requests for runs that were usable last frame (transient then, or cached
// and now stale), so nothing on screen loses its CLAS for a newcomer; the other requests; then the cached runs Evict listed,
// whose micromaps are in or whose slab is closing, built again (Pack replaces the old CLAS only once all the new
// ones have a place). Each takes consecutive build arguments while the budget lasts; once one doesn't fit, the rest don't either.
// A request that doesn't fit has no CLAS this frame, and asks again next frame.
[numthreads(CLOD_RT_CACHE_GROUP_THREADS, 1, 1)]
void CLodRtCacheAdmitCS(uint tid : SV_GroupIndex)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    RWByteAddressBuffer ranges = ResourceDescriptorHeap[CLOD_RT_CACHE_RANGES_UAV];
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    RWStructuredBuffer<uint> pending = ResourceDescriptorHeap[CLOD_RT_CACHE_PENDING_UAV];
    RWStructuredBuffer<uint2> requests = ResourceDescriptorHeap[CLOD_RT_CACHE_REQUESTS_UAV];
    RWByteAddressBuffer rebuilds = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_REBUILD_UAV];
    const uint frame = CLodRtCacheFrame();
    const uint requestCount = ctrl.Load(CLOD_RT_CTRL_REQUESTS * 4u);
    const uint rebuildCount = min(rebuilds.Load(0u), CLOD_RT_CACHE_OMM_REBUILD_CAPACITY);
    if (tid == 0u) {
        gsAdmitClusters = 0u;
        gsAdmitRanges = 0u;
        gsAdmitFull = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint count = pass < 2u ? requestCount : rebuildCount;
        [loop]
        for (uint base = 0u; base < count; base += CLOD_RT_CACHE_GROUP_THREADS) {
            const bool full = gsAdmitFull != 0u; // Before any thread of this chunk can set it.
            const uint r = base + tid;
            bool valid = false;
            bool owned = false; // A request this pass takes, whether or not it can be built.
            uint row = 0u;
            uint identity = 0u;
            uint replacedPlusOne = 0u;
            uint ommSlotPlusOne = 0u;
            bool drains = false;
            uint2 key = uint2(0u, 0u);
            uint page = CLOD_PAGE_NONE;
            uint stamp = 0u;
            uint runClusters = 0u;
            if (r < count) {
                if (pass < 2u) {
                    const uint2 request = requests[r];
                    row = request.x;
                    identity = request.y;
                    const uint offset = CLodRtRunRowOffset(frame, row);
                    key = rows.Load2(offset);
                    page = rows.Load(offset + CLOD_RT_RUN_ROW_PAGE_OFFSET);
                    stamp = rows.Load(offset + CLOD_RT_RUN_ROW_STAMP_OFFSET);
                    runClusters = rows.Load(offset + CLOD_RT_RUN_ROW_CLUSTERS_OFFSET);
                    uint stale = 0u;
                    bool kept = CLodRtCacheRowEntry(frame, row, key, stale);
                    if (!kept) {
                        const uint before = CLodRtFindRunRow(rows, frame - 1u, key);
                        kept = before != CLOD_RT_CACHE_INVALID && rows.Load(CLodRtRunRowOffset(frame - 1u, before) + CLOD_RT_RUN_ROW_TRANSIENT_OFFSET) != 0u;
                    }
                    owned = kept == (pass == 0u);
                    valid = owned;
                }
                else {
                    const uint4 rebuild = rebuilds.Load4(16u + r * 16u);
                    key = rebuild.xy;
                    drains = (rebuild.w & CLOD_RT_REBUILD_DRAIN) != 0u;
                    ommSlotPlusOne = CLOD_RT_CACHE_OMM_ACTIVE != 0u ? rebuild.w & ~CLOD_RT_REBUILD_DRAIN : 0u;
                    row = key.x != 0u ? CLodRtFindRunRow(rows, frame, key) : CLOD_RT_CACHE_INVALID;
                    if (row != CLOD_RT_CACHE_INVALID && (drains || ommSlotPlusOne != 0u)) {
                        const uint offset = CLodRtRunRowOffset(frame, row);
                        page = rows.Load(offset + CLOD_RT_RUN_ROW_PAGE_OFFSET);
                        stamp = rows.Load(offset + CLOD_RT_RUN_ROW_STAMP_OFFSET);
                        runClusters = rows.Load(offset + CLOD_RT_RUN_ROW_CLUSTERS_OFFSET);
                        uint cached = 0u;
                        // Cached, current, used this frame (so resident), not rebuilt this frame anyway, and still what the
                        // micromaps are of.
                        valid = CLodRtCacheRowEntry(frame, row, key, cached) && rows.Load(offset + CLOD_RT_RUN_ROW_MARK_OFFSET) == frame
                            && stamp == rebuild.z
                            && (drains || entries.Load(cached * CLOD_RT_CACHE_ENTRY_BYTES + CLOD_RT_CACHE_ENTRY_OMM_OFFSET) != ommSlotPlusOne);
                        if (valid && ommSlotPlusOne != 0u) {
                            RWStructuredBuffer<uint4> table = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_TABLE_UAV];
                            const uint4 omm = table[(ommSlotPlusOne - 1u) * 2u];
                            const bool loaded = omm.x != 0u && omm.x != CLOD_RT_OMM_TOMBSTONE && omm.z == stamp
                                && table[(ommSlotPlusOne - 1u) * 2u + 1u].x != CLOD_RT_OMM_NONE;
                            if (!loaded && drains) ommSlotPlusOne = 0u; // Without them, then: it must leave its slab.
                            valid = loaded || drains;
                        }
                        replacedPlusOne = cached + 1u;
                    }
                }
            }
            valid = valid && CLodRtRunBuildable(page, runClusters);
            const uint clusters = valid ? runClusters >> 16u : 0u;
            uint totalClusters = 0u;
            const uint clustersBefore = CLodRtCacheGroupScan(clusters, tid, totalClusters);
            uint totalRanges = 0u;
            const uint rangesBefore = CLodRtCacheGroupScan(valid ? 1u : 0u, tid, totalRanges);
            if (tid == 0u) {
                gsAdmitClustersTaken = 0u;
                gsAdmitRangesTaken = 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            const bool fits = valid && !full && gsAdmitClusters + clustersBefore + clusters <= CLOD_RT_CACHE_BUDGET;
            if (fits) {
                if (pass < 2u) {
                    bool ruledOut = false;
                    ommSlotPlusOne = CLodRtCacheRequestMicromaps(key, stamp, runClusters, identity, frame, ruledOut);
                }
                else if (ommSlotPlusOne != 0u) {
                    RWStructuredBuffer<uint> used = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_USED_UAV];
                    InterlockedMax(used[ommSlotPlusOne - 1u], frame);
                }
                const uint range = gsAdmitRanges + rangesBefore;
                const uint first = gsAdmitClusters + clustersBefore;
                const uint kind = pass < 2u ? CLOD_RT_RANGE_REQUEST : CLOD_RT_RANGE_REBUILD;
                ranges.Store4(range * CLOD_RT_CACHE_RANGE_BYTES, uint4(row, kind, first, clusters));
                ranges.Store4(range * CLOD_RT_CACHE_RANGE_BYTES + 16u, uint4(CLOD_RT_CACHE_INVALID, page, stamp, ommSlotPlusOne));
                ranges.Store4(range * CLOD_RT_CACHE_RANGE_BYTES + 32u, uint4(replacedPlusOne, pass == 0u ? 1u : 0u, runClusters & 0xFFFFu, key.y));
                [loop]
                for (uint i = 0u; i < clusters; ++i) pending[first + i] = range;
                InterlockedMax(gsAdmitClustersTaken, clustersBefore + clusters);
                InterlockedMax(gsAdmitRangesTaken, rangesBefore + 1u);
                CLodRtCacheCount(pass < 2u ? CLOD_RT_CTRL_ADMITTED : (drains ? CLOD_RT_CTRL_DRAINED : CLOD_RT_CTRL_REBUILT), 1u);
            }
            else if (valid) {
                if (pass < 2u) CLodRtCacheCount(CLOD_RT_CTRL_NOT_BUILT, 1u);
                gsAdmitFull = 1u;
            }
            else if (owned) {
                CLodRtCacheCount(CLOD_RT_CTRL_NOT_BUILT, 1u); // Can't be built at all (culling keeps those out): no CLAS.
            }
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u) {
                gsAdmitClusters += gsAdmitClustersTaken;
                gsAdmitRanges += gsAdmitRangesTaken;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (tid == 0u) {
        ctrl.Store(CLOD_RT_CTRL_RANGE_COUNT * 4u, gsAdmitRanges);
        ctrl.Store(CLOD_RT_CTRL_BUILD_COUNT * 4u, gsAdmitClusters);
    }
}

groupshared uint gsAssignEntries;
groupshared uint gsAssignChunks;
groupshared uint gsAssignEntryHead;
groupshared uint gsAssignChunkHead;
groupshared uint gsAssignEntriesTaken;
groupshared uint gsAssignChunksTaken;
groupshared uint gsAssignFull;

// One group. Runs usable last frame first, then the rest, in range order: each range takes an entry and its CLAS ID
// chunks while the queues can give them; once one can't, the rest can't either. A request that gets none is transient;
// a rebuild that gets none is discarded. A request
// for a run whose entry is stale gives that entry back: it is no use to anything this frame.
[numthreads(CLOD_RT_CACHE_GROUP_THREADS, 1, 1)]
void CLodRtCacheAssignCS(uint tid : SV_GroupIndex)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    RWByteAddressBuffer ranges = ResourceDescriptorHeap[CLOD_RT_CACHE_RANGES_UAV];
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    const uint frame = CLodRtCacheFrame();
    const uint rangeCount = ctrl.Load(CLOD_RT_CTRL_RANGE_COUNT * 4u);
    if (tid == 0u) {
        gsAssignEntries = CLodRtQueueAvailable(2u, frame);
        gsAssignChunks = CLodRtQueueAvailable(1u, frame);
        gsAssignEntryHead = ctrl.Load(CLOD_RT_CTRL_ENTRY_HEAD * 4u);
        gsAssignChunkHead = ctrl.Load(CLOD_RT_CTRL_CHUNK_HEAD * 4u);
        gsAssignFull = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for (uint pass = 0u; pass < 2u; ++pass)
    [loop]
    for (uint base = 0u; base < rangeCount; base += CLOD_RT_CACHE_GROUP_THREADS) {
        const bool full = gsAssignFull != 0u; // Before any thread of this chunk can set it.
        const uint r = base + tid;
        const bool valid = r < rangeCount && (ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 36u) != 0u) == (pass == 0u);
        const uint4 range = valid ? ranges.Load4(r * CLOD_RT_CACHE_RANGE_BYTES) : uint4(0u, 0u, 0u, 0u);
        const uint chunks = valid ? (range.w + CLOD_RT_CACHE_CHUNK_IDS - 1u) / CLOD_RT_CACHE_CHUNK_IDS : 0u;
        uint totalEntries = 0u;
        const uint entriesBefore = CLodRtCacheGroupScan(valid ? 1u : 0u, tid, totalEntries);
        uint totalChunks = 0u;
        const uint chunksBefore = CLodRtCacheGroupScan(chunks, tid, totalChunks);
        if (tid == 0u) {
            gsAssignEntriesTaken = 0u;
            gsAssignChunksTaken = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        const bool fits = valid && !full && entriesBefore + 1u <= gsAssignEntries && chunksBefore + chunks <= gsAssignChunks;
        if (valid) {
            const uint2 key = rows.Load2(CLodRtRunRowOffset(frame, range.x));
            // A stale entry: the run was asked for because it isn't usable.
            if (range.y == CLOD_RT_RANGE_REQUEST) {
                uint stale = 0u;
                if (CLodRtCacheRowEntry(frame, range.x, key, stale)) {
                    CLodRtCacheFreeEntry(stale);
                    CLodRtCacheCount(CLOD_RT_CTRL_STALE, 1u);
                }
            }
            if (fits) {
                const uint entry = CLodRtQueueItem(2u, gsAssignEntryHead + entriesBefore);
                const uint entryBase = entry * CLOD_RT_CACHE_ENTRY_BYTES;
                // Only a request's row has the identity: a rebuild keeps that of the entry it replaces.
                const uint identity = range.y == CLOD_RT_RANGE_REQUEST ? rows.Load(CLodRtRunRowOffset(frame, range.x) + CLOD_RT_RUN_ROW_IDENTITY_OFFSET)
                    : entries.Load((ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 32u) - 1u) * CLOD_RT_CACHE_ENTRY_BYTES + CLOD_RT_CACHE_ENTRY_IDENTITY_OFFSET);
                entries.Store3(entryBase + CLOD_RT_CACHE_ENTRY_GROUP_OFFSET, uint3(key.y, identity, ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 20u)));
                entries.Store4(entryBase, uint4(key.x, 0u, 0u, ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 28u)));
                entries.Store(entryBase + 16u, chunks);
                [loop]
                for (uint c = 0u; c < chunks; ++c) {
                    entries.Store(entryBase + CLOD_RT_CACHE_ENTRY_CHUNKS_OFFSET + c * 4u, CLodRtQueueItem(1u, gsAssignChunkHead + chunksBefore + c));
                }
                ranges.Store(r * CLOD_RT_CACHE_RANGE_BYTES + 4u, range.y == CLOD_RT_RANGE_REQUEST ? CLOD_RT_RANGE_PERSISTENT : CLOD_RT_RANGE_PERSISTENT_REBUILD);
                ranges.Store(r * CLOD_RT_CACHE_RANGE_BYTES + 16u, entry);
                InterlockedMax(gsAssignEntriesTaken, entriesBefore + 1u);
                InterlockedMax(gsAssignChunksTaken, chunksBefore + chunks);
            }
            else {
                ranges.Store(r * CLOD_RT_CACHE_RANGE_BYTES + 4u, range.y == CLOD_RT_RANGE_REQUEST ? CLOD_RT_RANGE_TRANSIENT : CLOD_RT_RANGE_DISCARD);
                CLodRtCacheCount(CLOD_RT_CTRL_REFUSED, 1u);
                gsAssignFull = 1u;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u) {
            gsAssignEntries -= gsAssignEntriesTaken;
            gsAssignChunks -= gsAssignChunksTaken;
            gsAssignEntryHead += gsAssignEntriesTaken;
            gsAssignChunkHead += gsAssignChunksTaken;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        ctrl.Store(CLOD_RT_CTRL_ENTRY_HEAD * 4u, gsAssignEntryHead);
        ctrl.Store(CLOD_RT_CTRL_CHUNK_HEAD * 4u, gsAssignChunkHead);
        // What the build reads as its count: a rebuild over the budget left the build count past it.
        ctrl.Store(CLOD_RT_CTRL_BUILD_ARG_COUNT * 4u, min(ctrl.Load(CLOD_RT_CTRL_BUILD_COUNT * 4u), CLOD_RT_CACHE_BUDGET));
    }
}

// The cluster a built cluster index is: its place in its run, its page and meshlet.
bool CLodRtCacheClusterSource(uint index, out uint4 range, out uint ordinal, out uint pageAddress, out uint localMeshlet)
{
    RWStructuredBuffer<uint> pending = ResourceDescriptorHeap[CLOD_RT_CACHE_PENDING_UAV];
    RWByteAddressBuffer ranges = ResourceDescriptorHeap[CLOD_RT_CACHE_RANGES_UAV];
    pageAddress = CLOD_PAGE_NONE;
    localMeshlet = 0u;
    ordinal = 0u;
    range = uint4(0u, CLOD_RT_RANGE_DISCARD, index, 1u);
    if (pending[index] == CLOD_RT_CACHE_INVALID) return false; // Builds empty, with the arena's ID.
    const uint offset = pending[index] * CLOD_RT_CACHE_RANGE_BYTES;
    range = ranges.Load4(offset);
    ordinal = index - range.z;
    pageAddress = ranges.Load(offset + 20u);
    localMeshlet = ranges.Load(offset + 40u) + ordinal;
    return pageAddress != CLOD_PAGE_NONE;
}

// A built cluster's CLAS ID: its entry's, or for what stays in the arena only (transient, discarded), the arena's.
uint CLodRtCacheBuiltId(uint index, uint kind, uint entry, uint ordinal)
{
    if (kind == CLOD_RT_RANGE_PERSISTENT || kind == CLOD_RT_RANGE_PERSISTENT_REBUILD || kind == CLOD_RT_RANGE_FALLBACK) {
        RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
        return CLodRtCacheEntryId(entries, entry, ordinal);
    }
    return CLOD_RT_CACHE_TRANSIENT_ID_BASE + index;
}

[numthreads(64, 1, 1)]
void CLodRtCacheArgsCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    if (id.x >= ctrl.Load(CLOD_RT_CTRL_BUILD_ARG_COUNT * 4u)) return;
    uint4 range;
    uint ordinal, page, localMeshlet;
    const bool found = CLodRtCacheClusterSource(id.x, range, ordinal, page, localMeshlet);
    const uint slabDescriptor = CLodPageDescriptorIndex(page);
    const uint pageByteOffset = CLodPageByteOffset(page);
    RWByteAddressBuffer ranges = ResourceDescriptorHeap[CLOD_RT_CACHE_RANGES_UAV];
    RWStructuredBuffer<uint> pendingRanges = ResourceDescriptorHeap[CLOD_RT_CACHE_PENDING_UAV];
    const uint pendingRange = pendingRanges[id.x];
    const uint4 extra = pendingRange == CLOD_RT_CACHE_INVALID ? uint4(CLOD_RT_CACHE_INVALID, 0u, 0u, 0u)
        : ranges.Load4(pendingRange * CLOD_RT_CACHE_RANGE_BYTES + 16u); // entry, page, content stamp, micromap slot + 1
    const uint slot = CLodRtCacheBuiltId(id.x, range.y, extra.x, ordinal);

    // An empty cluster is a valid CLAS, which is what anything unexpected builds.
    uint triangleCount = 0u;
    uint vertexCount = 0u;
    uint64_t vertexBuffer = 0ull;
    uint64_t indexBuffer = 0ull;
    StructuredBuffer<uint2> slabAddresses = ResourceDescriptorHeap[CLOD_RT_CACHE_SLAB_ADDRESSES_SRV];
    const uint2 slabAddressWords = found ? slabAddresses[CLodPageBufferIndex(page)] : uint2(0u, 0u);
    const uint64_t slabAddress = uint64_t(slabAddressWords.x) | (uint64_t(slabAddressWords.y) << 32u);
    if (slabAddress != 0ull && range.y != CLOD_RT_RANGE_DISCARD) {
        const CLodPageHeader header = LoadPageHeader(slabDescriptor, pageByteOffset);
        if (header.formatAndKind == CLOD_TRIANGLE_PAGE_MAGIC
            && header.positionFormat == CLOD_POSITION_FORMAT_FLOAT3
            && localMeshlet < header.meshletCount) {
            const CLodMeshletDescriptor descriptor = LoadMeshletDescriptor(slabDescriptor, pageByteOffset, header.descriptorOffset, localMeshlet);
            triangleCount = CLodDescTriangleCount(descriptor);
            vertexCount = CLodDescVertexCount(descriptor);
            const uint64_t pageAddress = slabAddress + pageByteOffset;
            vertexBuffer = pageAddress + header.positionArrayOffset + descriptor.positionByteOffset;
            indexBuffer = pageAddress + header.triangleStreamOffset + descriptor.triangleByteOffset;
            const uint indexByteBase = pageByteOffset + header.triangleStreamOffset + descriptor.triangleByteOffset;
            if (!CLodRtClusterArgumentsValid(slabDescriptor, indexByteBase, triangleCount, vertexCount)) {
                triangleCount = 0u;
                vertexCount = 0u;
                RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_CACHE_COUNTERS_UAV];
                counters.InterlockedAdd(CLOD_RT_COUNTER_REJECTED_CLAS_ARGS * 4u, 1u);
            }
        }
    }

    // Opacity is decided per instance with FORCE_OPAQUE: a page can be shared by meshes with different materials.
    // Micromaps belong to one material, so instances of any other disable them (CLodRtWriteInstancesCS).
    RtasClusterBuildTriangleInfo build = RtasMakeClusterBuildTriangleInfo(
        slot, triangleCount, vertexCount, RTAS_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT,
        CLOD_POSITION_FORMAT_FLOAT3_STRIDE_BYTES, 1u, vertexBuffer, indexBuffer);
    uint ommKey = 0u;
    if (extra.w != 0u && triangleCount != 0u) {
        RWStructuredBuffer<uint4> ommTable = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_TABLE_UAV];
        const uint2 omm = ommTable[(extra.w - 1u) * 2u + 1u].xy; // first index unit, array offset
        const uint64_t indexPool = uint64_t(CLOD_RT_CACHE_OMM_INDEX_POOL_LOW) | (uint64_t(CLOD_RT_CACHE_OMM_INDEX_POOL_HIGH) << 32u);
        const uint64_t arrayPool = uint64_t(CLOD_RT_CACHE_OMM_ARRAY_POOL_LOW) | (uint64_t(CLOD_RT_CACHE_OMM_ARRAY_POOL_HIGH) << 32u);
        const uint64_t ommIndices = indexPool + uint64_t(omm.x + ordinal) * CLOD_RT_OMM_INDEX_UNIT_BYTES;
        const uint64_t ommArray = omm.y == CLOD_RT_OMM_NONE ? 0ull : arrayPool + uint64_t(omm.y) * CLOD_RT_OMM_ARRAY_ALIGNMENT;
        RtasClusterBuildTriangleInfoSetOpacityMicromaps(build, ommArray, ommIndices, 4u, 0u, true);
        ommKey = ommTable[(extra.w - 1u) * 2u].w; // the material identity
    }

    RWStructuredBuffer<CLodRtClasInfo> clasInfo = ResourceDescriptorHeap[CLOD_RT_CACHE_CLAS_INFO_UAV];
    CLodRtClasInfo info;
    info.pageAddress = page;
    info.localMeshlet = localMeshlet;
    info.flags = ommKey != 0u ? CLOD_RT_CLAS_INFO_HAS_MICROMAPS : 0u;
    info.contentStamp = extra.z;
    clasInfo[slot] = info;
    RWStructuredBuffer<uint> slotOmmKeys = ResourceDescriptorHeap[CLOD_RT_CACHE_SLOT_OMM_KEYS_UAV];
    slotOmmKeys[slot] = ommKey;

    RWStructuredBuffer<RtasClusterBuildTriangleInfo> args = ResourceDescriptorHeap[CLOD_RT_CACHE_ARGS_UAV];
    args[id.x] = build;
}

// A built cluster's size in 128-byte units.
uint CLodRtCacheBuiltUnits(uint index)
{
    ByteAddressBuffer sizes = ResourceDescriptorHeap[CLOD_RT_CACHE_ARENA_SIZES_SRV];
    return max(1u, (sizes.Load(index * 8u) + CLOD_RT_CACHE_UNIT_BYTES - 1u) / CLOD_RT_CACHE_UNIT_BYTES);
}

// The block size class of a run's last page: blocks of 1, 2, 4 ... PAGE_UNITS units.
uint CLodRtCacheTailClass(uint units)
{
    return units <= 1u ? 0u : firstbithigh(units - 1u) + 1u;
}

uint CLodRtCacheCeilDiv(uint value, uint divisor)
{
    return (value + divisor - 1u) / divisor;
}

groupshared uint gsPackPages;
groupshared uint gsPackHead;
groupshared uint gsPackFull;
groupshared uint gsPackOwnTaken;
groupshared uint gsPackBlocks[CLOD_RT_CACHE_TAIL_CLASSES];
groupshared uint gsPackClassPage[CLOD_RT_CACHE_TAIL_CLASSES];
groupshared uint gsPackBlocksTaken[CLOD_RT_CACHE_TAIL_CLASSES];

// One group. Runs usable last frame first, then the rest, in range order: each entry's clusters are packed while the
// page queue can give the pages; once a run can't be, the rest can't either. A run's clusters fill whole pages of its
// own, first fit over its last PACK_WINDOW pages; what goes on its last page, its tail, takes a block of the smallest
// power-of-two size that holds it in a page shared with other tails of that size. A shared page counts the blocks in
// it and is given back when the last goes. A packed run is moved into its pages and replaces whatever entry it had. A
// request that isn't packed is transient with its entry's CLAS IDs, and gives the entry back; a rebuild that isn't is
// discarded, and the run keeps its CLAS. Then everything transient is placed, in the same order, by real size in this
// frame's transient arena, and moved there; once one doesn't fit, the rest have no CLAS this frame.
[numthreads(CLOD_RT_CACHE_GROUP_THREADS, 1, 1)]
void CLodRtCachePackCS(uint tid : SV_GroupIndex)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    RWByteAddressBuffer ranges = ResourceDescriptorHeap[CLOD_RT_CACHE_RANGES_UAV];
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_CACHE_ENTRIES_UAV];
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_CACHE_RUN_ROWS_UAV];
    RWStructuredBuffer<uint> pageNext = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_NEXT_UAV];
    RWStructuredBuffer<uint> pageRefs = ResourceDescriptorHeap[CLOD_RT_CACHE_PAGE_REFS_UAV];
    RWStructuredBuffer<uint> scratch = ResourceDescriptorHeap[CLOD_RT_CACHE_PACK_SCRATCH_UAV];
    RWStructuredBuffer<uint64_t> clasAddresses = ResourceDescriptorHeap[CLOD_RT_CACHE_CLAS_ADDRESSES_UAV];
    StructuredBuffer<uint64_t> arenaAddresses = ResourceDescriptorHeap[CLOD_RT_CACHE_ARENA_ADDRESSES_SRV];
    RWStructuredBuffer<uint64_t> moveArgs = ResourceDescriptorHeap[CLOD_RT_CACHE_MOVE_ARGS_UAV];
    RWStructuredBuffer<uint64_t> moveDestinations = ResourceDescriptorHeap[CLOD_RT_CACHE_MOVE_DESTINATIONS_UAV];
    const uint frame = CLodRtCacheFrame();
    const uint rangeCount = ctrl.Load(CLOD_RT_CTRL_RANGE_COUNT * 4u);
    if (tid == 0u) {
        gsPackPages = CLodRtQueueAvailable(0u, frame);
        gsPackHead = ctrl.Load(CLOD_RT_CTRL_PAGE_HEAD * 4u);
        gsPackFull = 0u;
        gsPackOwnTaken = 0u;
    }
    if (tid < CLOD_RT_CACHE_TAIL_CLASSES) {
        gsPackBlocks[tid] = 0u;
        gsPackClassPage[tid] = 0u;
        gsPackBlocksTaken[tid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    [loop]
    for (uint pass = 0u; pass < 2u; ++pass)
    [loop]
    for (uint base = 0u; base < rangeCount; base += CLOD_RT_CACHE_GROUP_THREADS) {
        const bool full = gsPackFull != 0u; // Before any thread of this chunk can set it.
        const uint r = base + tid;
        uint4 range = uint4(0u, 0u, 0u, 0u);
        uint4 extra = uint4(0u, 0u, 0u, 0u);
        bool member = false;
        if (r < rangeCount && (ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 36u) != 0u) == (pass == 0u)) {
            range = ranges.Load4(r * CLOD_RT_CACHE_RANGE_BYTES);
            extra = ranges.Load4(r * CLOD_RT_CACHE_RANGE_BYTES + 16u);
            member = range.y == CLOD_RT_RANGE_PERSISTENT || range.y == CLOD_RT_RANGE_PERSISTENT_REBUILD;
        }
        // Where each cluster goes: the first of the run's last PACK_WINDOW pages with room, else a new page. The fill of
        // the run's k-th page and each cluster's (page, offset) are kept in the scratch, at the run's clusters: a
        // run has no more pages than clusters. A CLAS larger than a page can't be packed.
        uint pages = 0u;
        bool packable = member;
        if (member) {
            [loop]
            for (uint i = range.z; i < range.z + range.w && packable; ++i) {
                const uint units = CLodRtCacheBuiltUnits(i);
                if (units > CLOD_RT_CACHE_PAGE_UNITS) {
                    packable = false;
                    CLodRtCacheCount(CLOD_RT_CTRL_OVERSIZE, 1u);
                    break;
                }
                uint page = pages;
                [loop]
                for (uint k = pages > CLOD_RT_CACHE_PACK_WINDOW ? pages - CLOD_RT_CACHE_PACK_WINDOW : 0u; k < pages; ++k) {
                    if (scratch[(range.z + k) * 2u] + units <= CLOD_RT_CACHE_PAGE_UNITS) {
                        page = k;
                        break;
                    }
                }
                if (page == pages) {
                    scratch[(range.z + page) * 2u] = 0u;
                    ++pages;
                }
                const uint offset = scratch[(range.z + page) * 2u];
                scratch[(range.z + page) * 2u] = offset + units;
                scratch[i * 2u + 1u] = (page << 8u) | offset;
            }
        }
        packable = packable && pages != 0u;
        const uint own = packable ? pages - 1u : 0u;
        const uint tailUnits = packable ? scratch[(range.z + pages - 1u) * 2u] : 0u;
        const uint tailClass = CLodRtCacheTailClass(max(tailUnits, 1u));
        uint totalOwn = 0u;
        const uint ownBefore = CLodRtCacheGroupScan(own, tid, totalOwn);
        uint blocksBefore[CLOD_RT_CACHE_TAIL_CLASSES];
        [unroll]
        for (uint c = 0u; c < CLOD_RT_CACHE_TAIL_CLASSES; ++c) {
            uint total = 0u;
            blocksBefore[c] = CLodRtCacheGroupScan(packable && tailClass == c ? 1u : 0u, tid, total);
        }
        // The pages needed up to and including this run: its own pages, and new shared pages for the blocks so far.
        uint needed = ownBefore + own;
        uint myBlock = 0u;
        [unroll]
        for (uint c2 = 0u; c2 < CLOD_RT_CACHE_TAIL_CLASSES; ++c2) {
            const uint perPage = CLOD_RT_CACHE_PAGE_UNITS >> c2;
            const uint blocks = gsPackBlocks[c2] + blocksBefore[c2] + (packable && tailClass == c2 ? 1u : 0u);
            needed += CLodRtCacheCeilDiv(blocks, perPage) - CLodRtCacheCeilDiv(gsPackBlocks[c2], perPage);
            if (tailClass == c2) myBlock = gsPackBlocks[c2] + blocksBefore[c2];
        }
        const bool fits = packable && !full && needed <= gsPackPages;
        const uint carriedPage = gsPackClassPage[tailClass]; // Before this chunk's last block can replace it.
        if (fits) {
            InterlockedMax(gsPackOwnTaken, ownBefore + own);
            InterlockedMax(gsPackBlocksTaken[tailClass], blocksBefore[tailClass] + 1u);
        }
        GroupMemoryBarrierWithGroupSync();

        if (fits) {
            // Own pages first, then each class's new shared pages, in the queue's order.
            uint classBase = gsPackHead + gsPackOwnTaken;
            [unroll]
            for (uint c3 = 0u; c3 < CLOD_RT_CACHE_TAIL_CLASSES; ++c3) {
                if (c3 < tailClass) {
                    const uint perPage = CLOD_RT_CACHE_PAGE_UNITS >> c3;
                    classBase += CLodRtCacheCeilDiv(gsPackBlocks[c3] + gsPackBlocksTaken[c3], perPage) - CLodRtCacheCeilDiv(gsPackBlocks[c3], perPage);
                }
            }
            const uint perPage = CLOD_RT_CACHE_PAGE_UNITS >> tailClass;
            const uint carried = gsPackBlocks[tailClass];
            const uint pageOfBlock = myBlock / perPage;
            const bool continued = (carried % perPage) != 0u && pageOfBlock == carried / perPage;
            const uint tailPage = continued ? carriedPage : CLodRtQueueItem(0u, classBase + pageOfBlock - CLodRtCacheCeilDiv(carried, perPage));
            const uint tailOffset = (myBlock % perPage) << tailClass;
            uint previousRefs = 0u;
            InterlockedAdd(pageRefs[tailPage], 1u, previousRefs);
            if (previousRefs == 0u) CLodRtCacheCount(CLOD_RT_CTRL_CACHED_PAGES, 1u);
            // The class's last block, if its page has room left, is where the next chunk continues.
            if (myBlock == carried + gsPackBlocksTaken[tailClass] - 1u && ((myBlock + 1u) % perPage) != 0u) gsPackClassPage[tailClass] = tailPage;

            const uint entry = extra.x;
            const uint entryBase = entry * CLOD_RT_CACHE_ENTRY_BYTES;
            [loop]
            for (uint k = 0u; k < own; ++k) {
                const uint page = CLodRtQueueItem(0u, gsPackHead + ownBefore + k);
                pageRefs[page] = 1u;
                pageNext[page] = k + 1u < own ? CLodRtQueueItem(0u, gsPackHead + ownBefore + k + 1u) : tailPage;
            }
            const uint firstPage = own != 0u ? CLodRtQueueItem(0u, gsPackHead + ownBefore) : tailPage;
            uint packedUnits = 0u;
            uint move = 0u;
            ctrl.InterlockedAdd(CLOD_RT_CTRL_MOVE_COUNT * 4u, range.w, move);
            [loop]
            for (uint i = 0u; i < range.w; ++i) {
                const uint index = range.z + i;
                const uint place = scratch[index * 2u + 1u];
                const uint k = place >> 8u;
                const uint page = k < own ? CLodRtQueueItem(0u, gsPackHead + ownBefore + k) : tailPage;
                const uint offset = (place & 0xFFu) + (k < own ? 0u : tailOffset);
                const uint64_t destination = CLodRtCachePoolAddress() + (uint64_t(page) * CLOD_RT_CACHE_PAGE_UNITS + offset) * CLOD_RT_CACHE_UNIT_BYTES;
                packedUnits += CLodRtCacheBuiltUnits(index);
                moveArgs[move + i] = arenaAddresses[index];
                moveDestinations[move + i] = destination;
                clasAddresses[CLodRtCacheBuiltId(index, range.y, entry, i)] = destination;
            }
            entries.Store2(entryBase + 4u, uint2(own + 1u, firstPage));
            entries.Store(entryBase + CLOD_RT_CACHE_ENTRY_UNITS_OFFSET, packedUnits);
            entries.Store(entryBase + CLOD_RT_CACHE_ENTRY_BUILT_OFFSET, frame); // What kept BLASes check their CLAS against.
            const uint4 last = ranges.Load4(r * CLOD_RT_CACHE_RANGE_BYTES + 32u); // replaced entry + 1, kept, first cluster, group + 1
            const uint page = extra.y;
            const bool partBase = (CLodLoadPartPageHeader(CLodPageDescriptorIndex(page), CLodPageByteOffset(page)).flags & CLOD_PAGE_FLAG_BASE_TRIANGLE) != 0u;
            entries.Store4(entryBase + CLOD_RT_CACHE_ENTRY_STAMP_OFFSET,
                uint4(extra.z, last.z | (range.w << 16u), frame, partBase ? CLOD_RT_CACHE_ENTRY_FLAG_BASE : 0u));
            // The entry a rebuild replaces goes only now, once all the new CLAS have a place.
            uint replaced = 0u;
            if (last.x != 0u && CLodRtCacheRowEntry(frame, range.x, rows.Load2(CLodRtRunRowOffset(frame, range.x)), replaced) && replaced == last.x - 1u) CLodRtCacheFreeEntry(replaced);
            const uint rowOffset = CLodRtRunRowOffset(frame, range.x);
            rows.Store(rowOffset + CLOD_RT_RUN_ROW_ENTRY_OFFSET, entry + 1u);
            rows.Store(rowOffset + CLOD_RT_RUN_ROW_MARK_OFFSET, frame);
            CLodRtCacheCount(CLOD_RT_CTRL_PERSISTENT, 1u);
            CLodRtCacheCount(CLOD_RT_CTRL_CACHED_GROUPS, 1u);
            CLodRtCacheCount(CLOD_RT_CTRL_CACHED_PAGES, own);
            CLodRtCacheCount(CLOD_RT_CTRL_CACHED_CLUSTERS, range.w);
            CLodRtCacheCount(CLOD_RT_CTRL_CACHED_UNITS, packedUnits);
            CLodRtCacheCount(CLOD_RT_CTRL_BUILT_TOTAL, range.w);
        }
        else if (member) {
            // Its CLAS IDs are in this frame's CLAS: the queue gives them out again only after the frames in flight.
            const uint entry = extra.x;
            const uint entryBase = entry * CLOD_RT_CACHE_ENTRY_BYTES;
            const uint chunks = entries.Load(entryBase + 16u);
            entries.Store(entryBase, 0u);
            const uint chunkPlace = CLodRtQueuePushPlaces(1u, chunks);
            [loop]
            for (uint c4 = 0u; c4 < chunks; ++c4) CLodRtQueueWrite(1u, chunkPlace + c4, entries.Load(entryBase + CLOD_RT_CACHE_ENTRY_CHUNKS_OFFSET + c4 * 4u));
            CLodRtQueueWrite(2u, CLodRtQueuePushPlaces(2u, 1u), entry);
            ranges.Store(r * CLOD_RT_CACHE_RANGE_BYTES + 4u, range.y == CLOD_RT_RANGE_PERSISTENT ? CLOD_RT_RANGE_FALLBACK : CLOD_RT_RANGE_DISCARD);
            CLodRtCacheCount(CLOD_RT_CTRL_REFUSED, 1u);
            if (packable) gsPackFull = 1u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u) {
            uint taken = gsPackOwnTaken;
            [unroll]
            for (uint c5 = 0u; c5 < CLOD_RT_CACHE_TAIL_CLASSES; ++c5) {
                const uint perPage = CLOD_RT_CACHE_PAGE_UNITS >> c5;
                taken += CLodRtCacheCeilDiv(gsPackBlocks[c5] + gsPackBlocksTaken[c5], perPage) - CLodRtCacheCeilDiv(gsPackBlocks[c5], perPage);
                gsPackBlocks[c5] += gsPackBlocksTaken[c5];
                gsPackBlocksTaken[c5] = 0u;
            }
            gsPackPages -= taken;
            gsPackHead += taken;
            gsPackOwnTaken = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u) {
        ctrl.Store(CLOD_RT_CTRL_PAGE_HEAD * 4u, gsPackHead);
        // From here: the transient arena's fill, in units. Full from the start until it has its memory.
        gsPackPages = (CLodRtSlabWord(CLOD_RT_SLAB_FLAGS) & CLOD_RT_SLAB_FLAG_TRANSIENT) != 0u ? 0u : CLOD_RT_CACHE_TRANSIENT_ARENA_UNITS;
        gsPackFull = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Transient placement: the requests Assign gave no entry (TRANSIENT, the frame's own IDs) and those Pack had no
    // pages for (FALLBACK, their entry's IDs), in the same order as above.
    [loop]
    for (uint tpass = 0u; tpass < 2u; ++tpass)
    [loop]
    for (uint tbase = 0u; tbase < rangeCount; tbase += CLOD_RT_CACHE_GROUP_THREADS) {
        const bool full = gsPackFull != 0u; // Before any thread of this chunk can set it.
        const uint r = tbase + tid;
        uint4 range = uint4(0u, 0u, 0u, 0u);
        uint entry = CLOD_RT_CACHE_INVALID;
        bool member = false;
        if (r < rangeCount && (ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 36u) != 0u) == (tpass == 0u)) {
            range = ranges.Load4(r * CLOD_RT_CACHE_RANGE_BYTES);
            entry = ranges.Load(r * CLOD_RT_CACHE_RANGE_BYTES + 16u);
            member = range.y == CLOD_RT_RANGE_TRANSIENT || range.y == CLOD_RT_RANGE_FALLBACK;
        }
        uint units = 0u;
        if (member) {
            [loop]
            for (uint i = range.z; i < range.z + range.w; ++i) units += CLodRtCacheBuiltUnits(i);
        }
        uint totalUnits = 0u;
        const uint unitsBefore = CLodRtCacheGroupScan(units, tid, totalUnits);
        if (tid == 0u) gsPackOwnTaken = 0u;
        GroupMemoryBarrierWithGroupSync();
        const uint fill = gsPackPages;
        const bool fits = member && !full && fill + unitsBefore + units <= CLOD_RT_CACHE_TRANSIENT_ARENA_UNITS;
        if (fits) {
            uint move = 0u;
            ctrl.InterlockedAdd(CLOD_RT_CTRL_MOVE_COUNT * 4u, range.w, move);
            uint place = CLOD_RT_CACHE_TRANSIENT_ARENA_UNIT + fill + unitsBefore;
            [loop]
            for (uint i = 0u; i < range.w; ++i) {
                const uint index = range.z + i;
                const uint64_t destination = CLodRtCachePoolAddress() + uint64_t(place) * CLOD_RT_CACHE_UNIT_BYTES;
                place += CLodRtCacheBuiltUnits(index);
                moveArgs[move + i] = arenaAddresses[index];
                moveDestinations[move + i] = destination;
                clasAddresses[CLodRtCacheBuiltId(index, range.y, entry, i)] = destination;
            }
            rows.Store(CLodRtRunRowOffset(frame, range.x) + CLOD_RT_RUN_ROW_TRANSIENT_OFFSET, range.y == CLOD_RT_RANGE_TRANSIENT
                ? (CLOD_RT_TRANSIENT_DIRECT | (CLOD_RT_CACHE_TRANSIENT_ID_BASE + range.z)) : entry + 1u);
            InterlockedMax(gsPackOwnTaken, unitsBefore + units);
            CLodRtCacheCount(CLOD_RT_CTRL_TRANSIENT, 1u);
            CLodRtCacheCount(CLOD_RT_CTRL_TRANSIENT_CLUSTERS, range.w);
            CLodRtCacheCount(CLOD_RT_CTRL_TRANSIENT_TOTAL, range.w);
            CLodRtCacheCount(CLOD_RT_CTRL_BUILT_TOTAL, range.w);
        }
        else if (member) {
            ranges.Store(r * CLOD_RT_CACHE_RANGE_BYTES + 4u, CLOD_RT_RANGE_DISCARD);
            CLodRtCacheCount(CLOD_RT_CTRL_DISCARDED, 1u);
            CLodRtCacheCount(CLOD_RT_CTRL_DISCARDED_CLUSTERS, range.w);
            gsPackFull = 1u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u) gsPackPages += gsPackOwnTaken;
        GroupMemoryBarrierWithGroupSync();
    }
}

// After the frame's last cache work and its readback: the queue tails for the frames after, the keep age, the next frame.
[numthreads(1, 1, 1)]
void CLodRtCacheEndCS()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_CACHE_CTRL_UAV];
    const uint frame = ctrl.Load(CLOD_RT_CTRL_FRAME * 4u);
    [unroll]
    for (uint q = 0u; q < 3u; ++q) {
        ctrl.Store((CLOD_RT_CTRL_TAIL_HISTORY + (frame % CLOD_RT_CACHE_HISTORY) * 3u + q) * 4u, ctrl.Load((CLOD_RT_CTRL_PAGE_TAIL + q * 2u) * 4u));
    }
    // Runs went transient for lack of room, and no slab is on its way for them: what is idle goes sooner. Otherwise the keep age
    // grows back.
    const uint keepAge = ctrl.Load(CLOD_RT_CTRL_KEEP_AGE * 4u);
    const bool tight = (CLodRtSlabWord(CLOD_RT_SLAB_FLAGS) & CLOD_RT_SLAB_FLAG_FULL) != 0u
        || CLodRtQueueAvailable(1u, frame) < CLOD_RT_CACHE_BUDGET / 8u || CLodRtQueueAvailable(2u, frame) < CLOD_RT_CACHE_BUDGET / 8u;
    ctrl.Store(CLOD_RT_CTRL_KEEP_AGE * 4u, tight && ctrl.Load(CLOD_RT_CTRL_REFUSED * 4u) != 0u
        ? max(keepAge / 2u, 1u) : min(keepAge + 2u, CLOD_RT_CACHE_MAX_KEEP_AGE));
    ctrl.Store(CLOD_RT_CTRL_OMM_RETIRE_CURSOR * 4u, (ctrl.Load(CLOD_RT_CTRL_OMM_RETIRE_CURSOR * 4u) + CLOD_RT_CACHE_OMM_RETIRE_WINDOW) & (CLOD_RT_OMM_TABLE_ENTRIES - 1u));
    ctrl.Store(CLOD_RT_CTRL_NOT_BUILT_TOTAL * 4u, ctrl.Load(CLOD_RT_CTRL_NOT_BUILT_TOTAL * 4u) + ctrl.Load(CLOD_RT_CTRL_NOT_BUILT * 4u));
    ctrl.Store(CLOD_RT_CTRL_DISCARDED_TOTAL * 4u, ctrl.Load(CLOD_RT_CTRL_DISCARDED_TOTAL * 4u) + ctrl.Load(CLOD_RT_CTRL_DISCARDED * 4u));
    [unroll]
    for (uint word = CLOD_RT_CTRL_FRAME_FIRST; word < CLOD_RT_CTRL_FRAME_END; ++word) ctrl.Store(word * 4u, 0u);
    [loop]
    for (uint slabWord = CLOD_RT_CTRL_SLAB_LIVE; slabWord < CLOD_RT_CTRL_WORDS; slabWord += 4u) ctrl.Store4(slabWord * 4u, uint4(0u, 0u, 0u, 0u));
    RWByteAddressBuffer rebuilds = ResourceDescriptorHeap[CLOD_RT_CACHE_OMM_REBUILD_UAV];
    rebuilds.Store2(0u, uint2(0u, 0u));
    ctrl.Store(CLOD_RT_CTRL_FRAME * 4u, frame + 1u);
}

// ---- Group the cluster list by instance

uint CLodRtClusterCount()
{
    StructuredBuffer<uint> counter = ResourceDescriptorHeap[CLOD_RT_SCENE_CLUSTER_COUNTER_SRV];
    return min(counter[0], CLOD_RT_SCENE_CLUSTER_CAPACITY);
}

uint4 CLodRtLoadCluster(uint index)
{
    ByteAddressBuffer clusters = ResourceDescriptorHeap[CLOD_RT_SCENE_CLUSTERS_SRV];
    return clusters.Load4(index * 16u);
}

// A selected cluster's instance key: its draw, or DRAW_KEYS + the slot of its (draw, assembly transform) placement in the
// placement table, claimed by the first cluster that reaches it. A part reached through an assembly (a merge hierarchy
// portal, or a part-library asset's in-asset instance) is one placement per drawing draw, since every draw of an asset
// shares its assembly transforms. Invalid past the table, or when its probe sequence is full.
#define CLOD_RT_INVALID_KEY 0xFFFFFFFFu
#define CLOD_RT_PLACEMENT_PROBES 64u

uint CLodRtClusterTransform(uint index)
{
    StructuredBuffer<uint2> sideBand = ResourceDescriptorHeap[CLOD_RT_SCENE_CLUSTER_SIDE_BAND_SRV];
    return sideBand[index].x;
}

uint CLodRtPlacementMix(uint value)
{
    value ^= value >> 16u;
    value *= 0x85EBCA6Bu;
    value ^= value >> 13u;
    value *= 0xC2B2AE35u;
    return value ^ (value >> 16u);
}

// The placement table's owners follow the draw table's entries: per placement slot, 8 bytes of (draw + 1, transform), 0
// when free. CLodRtResetDrawsCS frees the slots last frame listed.
uint CLodRtPlacementOwnersBase()
{
    return CLOD_RT_SCENE_DRAW_TABLE_ENTRIES * 16u;
}

// claim: false for a key that another pass claimed; INVALID when none did.
uint CLodRtInstanceKey(uint draw, uint transformIndex, bool claim)
{
    if (draw >= CLOD_RT_SCENE_DRAW_KEYS) {
        return CLOD_RT_INVALID_KEY;
    }
    if (transformIndex == CLOD_ASSEMBLY_TRANSFORM_SENTINEL) {
        return draw;
    }
    const uint placements = CLOD_RT_SCENE_DRAW_TABLE_ENTRIES - CLOD_RT_SCENE_DRAW_KEYS;
    if (placements == 0u) {
        return CLOD_RT_INVALID_KEY;
    }
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    const uint64_t owner = (uint64_t(draw + 1u) << 32u) | uint64_t(transformIndex);
    uint slot = CLodRtPlacementMix(transformIndex ^ CLodRtPlacementMix(draw + 0x9E3779B9u)) % placements;
    for (uint probe = 0u; probe < CLOD_RT_PLACEMENT_PROBES; ++probe) {
        uint64_t previous = 0ull;
        drawTable.InterlockedCompareExchange64(CLodRtPlacementOwnersBase() + slot * 8u, 0ull, claim ? owner : 0ull, previous);
        if (previous == owner || (claim && previous == 0ull)) {
            return CLOD_RT_SCENE_DRAW_KEYS + slot;
        }
        if (previous == 0ull) {
            break;
        }
        slot = slot + 1u == placements ? 0u : slot + 1u;
    }
    return CLOD_RT_INVALID_KEY;
}

// Draw table, per instance key (a draw, or a placement): a 64-bit [cluster count : 20, signature : 44] updated with one atomic per cluster, then the
// [end, cursor] of the range this draw fills in, which is empty for a draw that shares another's BLAS.
#define CLOD_RT_DRAW_ENTRY_BYTES 16u
#define CLOD_RT_DRAW_COUNT_BITS 20u

uint CLodRtMix(uint value)
{
    value ^= value >> 16u;
    value *= 0x85EBCA6Bu;
    value ^= value >> 13u;
    value *= 0xC2B2AE35u;
    return value ^ (value >> 16u);
}

uint CLodRtSceneFrame()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_CACHE_CTRL_UAV];
    return ctrl.Load(CLOD_RT_CTRL_FRAME * 4u);
}

// The micromaps an alpha-tested material of this cluster can use: their identity (CLodOpacityMicromapCache.h), else 0.
// The cluster's own material, through its palette index, as its hits and alpha tests take it. A hierarchy root's draw
// has one PerMeshBuffer material of the many in its palette: asked for with that one, a part's run named micromaps
// of a material it doesn't draw with, which were baked for another model's container if at all.
uint CLodRtClusterOmmIdentity(uint draw, uint transformIndex, uint materialSlot)
{
    const ClodMeshTemplate meshTemplate = ClodLoadMeshTemplate(ClodHostLoadDrawRecord(draw));
    const uint paletteIndex = CLodTemplateHasPalette(meshTemplate) ? CLodPaletteIndexFromDescriptor(meshTemplate, transformIndex, materialSlot) : 0u;
    const uint rasterMaterial = ClodHostRasterMaterial(CLodResolveMaterialSlot(meshTemplate, paletteIndex));
    return (ClodHostRasterFlags(rasterMaterial) & CLOD_RASTER_FLAG_ALPHA_TEST) != 0u ? ClodHostOmmIdentity(rasterMaterial) : 0u;
}

// What the list needs from the CLAS cache, per listed cluster: a run whose CLAS are current (its entry was built from the
// content its page has now) is marked used this frame, which keeps it from eviction; any other sets its bit in the demand
// bitset, which Collect turns into this frame's requests, with the largest micromap identity its clusters' materials ask
// for. Every step is idempotent, so the outcome doesn't depend on which cluster comes first. Returns the run's row, which
// Place takes the cluster's CLAS from, or INVALID when it can have none.
uint CLodRtRecordDemand(uint4 packed, uint draw, uint transformIndex)
{
    const uint page = CLodVisibleClusterPage(packed);
    const uint slab = CLodPageDescriptorIndex(page);
    const uint pageOffset = CLodPageByteOffset(page);
    const uint localMeshlet = CLodVisibleClusterLocalMeshletIndex(packed);
    if (page == CLOD_PAGE_NONE) return CLOD_RT_CACHE_INVALID;
    const CLodPageHeader header = LoadPageHeader(slab, pageOffset);
    if (header.formatAndKind != CLOD_TRIANGLE_PAGE_MAGIC || header.descriptorOffset == 0u || localMeshlet >= header.meshletCount) return CLOD_RT_CACHE_INVALID;
    const CLodMeshletDescriptor descriptor = LoadMeshletDescriptor(slab, pageOffset, header.descriptorOffset, localMeshlet);
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_SCENE_RUN_ROWS_UAV];
    const uint frame = CLodRtSceneFrame();
    const CLodPartPageHeader part = CLodLoadPartPageHeader(slab, pageOffset);
    const uint2 key = uint2(CLodPageName(part.owner, part.entry) + 1u, descriptor.sourceGroupLocalIndex + 1u);
    const uint row = CLodRtClaimRunRow(rows, frame, key);
    if (row == CLOD_RT_CACHE_INVALID) return CLOD_RT_CACHE_INVALID;
    const uint rowOffset = CLodRtRunRowOffset(frame, row);
    const uint3 state = rows.Load3(rowOffset + CLOD_RT_RUN_ROW_ENTRY_OFFSET); // entry + 1, stamp, mark
    if (state.z == frame) return row; // Current, as another cluster found.
    // Requested: every cluster still adds its material below, so the identity is the largest of all of them whichever
    // cluster came first. Clusters of one run can take different materials.
    if (state.z != (frame | CLOD_RT_CACHE_REQUESTED)) {
        if (descriptor.run >= part.runCount) return CLOD_RT_CACHE_INVALID;
        RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_SCENE_CACHE_ENTRIES_UAV];
        uint entry = 0u;
        bool current = false;
        if (CLodRtRowEntry(entries, state.x, key, entry)) {
            const uint entryBase = entry * CLOD_RT_CACHE_ENTRY_BYTES;
            entries.Store(entryBase + CLOD_RT_CACHE_ENTRY_USED_OFFSET, frame);
            current = entries.Load(entryBase + CLOD_RT_CACHE_ENTRY_STAMP_OFFSET) == part.contentStamp
                && entries.Load(entryBase + CLOD_RT_CACHE_ENTRY_PAGE_OFFSET) == page;
        }
        rows.Store(rowOffset + CLOD_RT_RUN_ROW_STAMP_OFFSET, part.contentStamp);
        rows.Store(rowOffset + CLOD_RT_RUN_ROW_PAGE_OFFSET, page);
        if (current) {
            rows.Store(rowOffset + CLOD_RT_RUN_ROW_MARK_OFFSET, frame);
            return row;
        }
        // The page's runs of the group, which are next to each other: from the first's first cluster to the last's last.
        uint firstRun = descriptor.run;
        [loop]
        while (firstRun != 0u && CLodLoadPageRun(slab, pageOffset, part.runsOffset, firstRun - 1u).group == descriptor.sourceGroupLocalIndex) --firstRun;
        const uint firstCluster = CLodRunFirstCluster(CLodLoadPageRun(slab, pageOffset, part.runsOffset, firstRun));
        uint endCluster = firstCluster;
        [loop]
        for (uint next = firstRun; next < part.runCount; ++next) {
            const CLodPageRun run = CLodLoadPageRun(slab, pageOffset, part.runsOffset, next);
            if (run.group != descriptor.sourceGroupLocalIndex) break;
            endCluster += CLodRunClusterCount(run);
        }
        rows.Store(rowOffset + CLOD_RT_RUN_ROW_CLUSTERS_OFFSET, firstCluster | ((endCluster - firstCluster) << 16u));
        rows.Store(rowOffset + CLOD_RT_RUN_ROW_MARK_OFFSET, frame | CLOD_RT_CACHE_REQUESTED);
        RWByteAddressBuffer demand = ResourceDescriptorHeap[CLOD_RT_SCENE_DEMAND_UAV];
        const uint wordIndex = row >> 5u;
        demand.InterlockedOr(CLOD_RT_DEMAND_BITS_OFFSET + wordIndex * 4u, 1u << (row & 31u));
        demand.InterlockedOr((wordIndex >> 5u) * 4u, 1u << (wordIndex & 31u));
    }
    const uint ommIdentity = CLodRtClusterOmmIdentity(draw, transformIndex, descriptor.materialSlot);
    if (ommIdentity != 0u) rows.InterlockedMax(rowOffset + CLOD_RT_RUN_ROW_IDENTITY_OFFSET, ommIdentity);
    return row;
}

// Puts last frame's touched entries back to zero, which is far cheaper than clearing a table this size.
[numthreads(64, 1, 1)]
void CLodRtResetDrawsCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    if (id.x >= min(counters.Load(CLOD_RT_COUNTER_INSTANCES * 4u), CLOD_RT_SCENE_INSTANCE_CAPACITY)) {
        return;
    }
    RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    const uint key = instanceList[id.x];
    drawTable.Store4(key * CLOD_RT_DRAW_ENTRY_BYTES, uint4(0u, 0u, 0u, 0u));
    if (key >= CLOD_RT_SCENE_DRAW_KEYS && key < CLOD_RT_SCENE_DRAW_TABLE_ENTRIES) {
        drawTable.Store2(CLodRtPlacementOwnersBase() + (key - CLOD_RT_SCENE_DRAW_KEYS) * 8u, uint2(0u, 0u));
    }
}

[numthreads(256, 1, 1)]
void CLodRtCountCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLodRtClusterCount()) {
        return;
    }
    const uint4 packed = CLodRtLoadCluster(id.x);
    const uint draw = CLodVisibleClusterInstanceID(packed);
    const uint transformIndex = CLodRtClusterTransform(id.x);
    const uint key = CLodRtInstanceKey(draw, transformIndex, true);
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    if (key == CLOD_RT_INVALID_KEY) {
        counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_CLUSTERS * 4u, 1u);
        return;
    }
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    RWStructuredBuffer<uint> clusterRows = ResourceDescriptorHeap[CLOD_RT_SCENE_CLUSTER_ROWS_UAV];
    clusterRows[id.x] = CLodRtRecordDemand(packed, draw, transformIndex);

    // A signature of which clusters this draw selected, independent of the order they were appended in. It is built
    // from the page location, so two draws agree exactly when they reference the same CLAS.
    const uint clusterKey = CLodVisibleClusterLocalMeshletIndex(packed);
    const uint mixed = CLodRtMix(clusterKey ^ CLodRtMix(CLodVisibleClusterPage(packed)));
    const uint64_t signature = (uint64_t(CLodRtMix(mixed + 0x9E3779B9u) & 0xFFFu) << 32u) | uint64_t(mixed);
    uint64_t previous = 0ull;
    drawTable.InterlockedAdd64(key * CLOD_RT_DRAW_ENTRY_BYTES, (signature << CLOD_RT_DRAW_COUNT_BITS) + 1ull, previous);
    if (previous == 0ull) {
        uint instance = 0u;
        counters.InterlockedAdd(CLOD_RT_COUNTER_INSTANCES * 4u, 1u, instance);
        if (instance < CLOD_RT_SCENE_INSTANCE_CAPACITY) {
            RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
            RWStructuredBuffer<uint4> instanceRows = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_ROWS_UAV];
            instanceList[instance] = key;
            // The page of any of the placement's clusters says how many of the palette's materials its part takes.
            const uint page = CLodVisibleClusterPage(packed);
            const uint slots = page == CLOD_PAGE_NONE ? 0u : CLodLoadPartPageHeader(CLodPageDescriptorIndex(page), CLodPageByteOffset(page)).materialSlotCount;
            instanceRows[instance] = uint4(draw, transformIndex, max(slots, 1u), 0u);
        }
        else {
            counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_INSTANCES * 4u, 1u);
        }
    }
}

// One thread per instance. The share table key is the draw's whole [signature : 44, count : 20], claimed with one atomic,
// so the slot identifies the BLAS before its index is known. Consumers record the slot and resolve it when writing instances.
[numthreads(64, 1, 1)]
void CLodRtAllocateCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    if (id.x >= min(counters.Load(CLOD_RT_COUNTER_INSTANCES * 4u), CLOD_RT_SCENE_INSTANCE_CAPACITY)) {
        return;
    }
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
    RWStructuredBuffer<RtasClusterBuildBottomLevelInfo> blasArgs = ResourceDescriptorHeap[CLOD_RT_SCENE_BLAS_ARGS_UAV];
    RWStructuredBuffer<uint> instanceBlas = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_BLAS_UAV];
    RWByteAddressBuffer shareTable = ResourceDescriptorHeap[CLOD_RT_SCENE_SHARE_TABLE_UAV];
    const uint64_t addressArray = uint64_t(CLOD_RT_SCENE_ADDRESS_ARRAY_LOW) | (uint64_t(CLOD_RT_SCENE_ADDRESS_ARRAY_HIGH) << 32u);

    const uint draws = instanceList[id.x] * CLOD_RT_DRAW_ENTRY_BYTES;
    const uint64_t key = drawTable.Load<uint64_t>(draws);
    const uint wanted = uint(key & ((1ull << CLOD_RT_DRAW_COUNT_BITS) - 1ull));
    drawTable.Store(draws, id.x + 1u); // From here on, what instances that skipped traversal need: this draw's row.

    const uint mask = CLOD_RT_SCENE_SHARE_TABLE_ENTRIES - 1u;
    uint slot = CLodRtMix(uint(key) ^ uint(key >> 32u)) & mask;
    bool claimed = false;
    for (uint probe = 0u; probe < 64u; ++probe) {
        uint64_t original = 0ull;
        shareTable.InterlockedCompareExchange64(slot * 16u, 0ull, key, original);
        if (original == 0ull) {
            claimed = true;
            break;
        }
        if (original == key) {
            instanceBlas[id.x] = CLOD_RT_INSTANCE_BLAS_SHARED | slot;
            return; // Its range stays empty: nothing for this draw to place.
        }
        slot = (slot + 1u) & mask;
    }

    // Both counters can overshoot their capacity here, and CLodRtAllocateFinishCS clamps them.
    uint blasIndex = 0u;
    counters.InterlockedAdd(CLOD_RT_COUNTER_BLAS_ARGS * 4u, 1u, blasIndex);
    if (blasIndex >= CLOD_RT_SCENE_BLAS_CAPACITY) {
        instanceBlas[id.x] = 0xFFFFFFFFu; // Inactive this frame, and so is anything sharing this slot.
        counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_BLASES * 4u, 1u);
        return;
    }
    const uint capped = min(wanted, CLOD_RT_SCENE_MAX_CLUSTERS_PER_INSTANCE);
    uint base = 0u;
    counters.InterlockedAdd(CLOD_RT_COUNTER_CLUSTERS * 4u, capped, base);
    const uint available = base < CLOD_RT_SCENE_REFERENCE_CAPACITY ? CLOD_RT_SCENE_REFERENCE_CAPACITY - base : 0u;
    const uint count = min(capped, available);
    if (count != wanted) {
        counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_BLASES * 4u, 1u);
    }
    // Every index below the final count must hold valid arguments, so this one is written even if it ended up empty.
    RtasClusterBuildBottomLevelInfo args;
    args.clusterReferencesCount = count;
    args.clusterReferencesStride = 8u;
    args.clusterReferences = addressArray + uint64_t(base) * 8ull;
    blasArgs[blasIndex] = args;
    instanceBlas[id.x] = count != 0u ? blasIndex : 0xFFFFFFFFu;
    // The BLAS cache's keys: the share key, the validity hash Place sums, and whether it can be kept (not when truncated).
    RWByteAddressBuffer cacheKeys = ResourceDescriptorHeap[CLOD_RT_SCENE_BC_KEYS_UAV];
    cacheKeys.Store4(blasIndex * CLOD_RT_BC_KEY_BYTES, uint4(uint(key), uint(key >> 32u), 0u, 0u));
    cacheKeys.Store4(blasIndex * CLOD_RT_BC_KEY_BYTES + 16u, uint4(count != wanted ? 1u : 0u, 0u, 0u, 0u));
    // Only a whole selection can be shared: a truncated one differs from what its key says.
    if (claimed && count == wanted) {
        shareTable.Store((slot * 16u) + 12u, blasIndex + 1u);
    }
    if (count != 0u) {
        drawTable.Store2(draws + 8u, uint2(base + count, base));
    }
}

// Instances, draws and placements alike, that take the cut of another of the part without being traversed.
[numthreads(64, 1, 1)]
void CLodRtAddCoarseConsumersCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer coarse = ResourceDescriptorHeap[CLOD_RT_SCENE_COARSE_CUT_UAV];
    if (id.x >= min(coarse.Load(0u), CLOD_RT_COARSE_RECORD_CAPACITY)) {
        return;
    }
    const uint3 record = coarse.Load3(CLOD_RT_COARSE_RECORDS_OFFSET + id.x * CLOD_RT_COARSE_RECORD_BYTES);
    const uint first = record.z < CLOD_RT_COARSE_TABLE_ENTRIES
        ? coarse.Load(CLOD_RT_COARSE_TABLE_OFFSET + record.z * CLOD_RT_COARSE_TABLE_ENTRY_BYTES + CLOD_RT_COARSE_TABLE_FIRST_OFFSET) : id.x;
    if (first == id.x) {
        return; // Traversed: it is in the list.
    }
    const uint2 provider = coarse.Load2(CLOD_RT_COARSE_RECORDS_OFFSET + first * CLOD_RT_COARSE_RECORD_BYTES);
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    const uint providerKey = CLodRtInstanceKey(provider.x, provider.y, false);
    const uint providerRow = providerKey == CLOD_RT_INVALID_KEY ? 0u : drawTable.Load(providerKey * CLOD_RT_DRAW_ENTRY_BYTES);
    RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
    if (providerRow == 0u) {
        return; // Nothing of this mesh was selected, which means nothing it needs has a CLAS yet.
    }
    if (providerRow > CLOD_RT_SCENE_INSTANCE_CAPACITY || instanceList[providerRow - 1u] != providerKey) {
        counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_INSTANCES * 4u, 1u); // It had no row itself: this is its key yet.
        return;
    }
    const uint key = CLodRtInstanceKey(record.x, record.y, true);
    if (key == CLOD_RT_INVALID_KEY) {
        counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_INSTANCES * 4u, 1u);
        return;
    }
    uint row = 0u;
    counters.InterlockedAdd(CLOD_RT_COUNTER_INSTANCES * 4u, 1u, row);
    if (row >= CLOD_RT_SCENE_INSTANCE_CAPACITY) {
        counters.InterlockedAdd(CLOD_RT_COUNTER_DROPPED_INSTANCES * 4u, 1u);
        return;
    }
    RWStructuredBuffer<uint> instanceBlas = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_BLAS_UAV];
    instanceList[row] = key;
    RWStructuredBuffer<uint4> instanceRows = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_ROWS_UAV];
    instanceRows[row] = uint4(record.xy, instanceRows[providerRow - 1u].z, 0u); // The same part takes as many materials.
    instanceBlas[row] = CLOD_RT_INSTANCE_BLAS_VIA_ROW | (providerRow - 1u);
    counters.InterlockedAdd(CLOD_RT_COUNTER_COARSE_CONSUMERS * 4u, 1u);
}

[numthreads(1, 1, 1)]
void CLodRtAllocateFinishCS()
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    counters.Store(CLOD_RT_COUNTER_BLAS_ARGS * 4u, min(counters.Load(CLOD_RT_COUNTER_BLAS_ARGS * 4u), CLOD_RT_SCENE_BLAS_CAPACITY));
    counters.Store(CLOD_RT_COUNTER_CLUSTERS * 4u, min(counters.Load(CLOD_RT_COUNTER_CLUSTERS * 4u), CLOD_RT_SCENE_REFERENCE_CAPACITY));
    counters.Store(CLOD_RT_COUNTER_TLAS_INSTANCES * 4u, min(counters.Load(CLOD_RT_COUNTER_INSTANCES * 4u), CLOD_RT_SCENE_INSTANCE_CAPACITY));
    StructuredBuffer<uint> rawCounter = ResourceDescriptorHeap[CLOD_RT_SCENE_CLUSTER_COUNTER_SRV]; // Culling keeps it to the capacity.
    counters.Store(CLOD_RT_COUNTER_LIST_CLUSTERS * 4u, rawCounter[0]);
}

[numthreads(256, 1, 1)]
void CLodRtPlaceCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLodRtClusterCount()) {
        return;
    }
    const uint4 packed = CLodRtLoadCluster(id.x);
    const uint key = CLodRtInstanceKey(CLodVisibleClusterInstanceID(packed), CLodRtClusterTransform(id.x), false);
    if (key == CLOD_RT_INVALID_KEY) {
        return;
    }
    RWByteAddressBuffer drawTable = ResourceDescriptorHeap[CLOD_RT_SCENE_DRAW_TABLE_UAV];
    const uint draws = key * CLOD_RT_DRAW_ENTRY_BYTES;
    const uint end = drawTable.Load(draws + 8u);
    if (end == 0u) {
        return; // Shares another draw's BLAS, which is most of them.
    }
    uint element = 0u;
    drawTable.InterlockedAdd(draws + 12u, 1u, element);
    if (element >= end) {
        return;
    }

    RWStructuredBuffer<uint> clusterRows = ResourceDescriptorHeap[CLOD_RT_SCENE_CLUSTER_ROWS_UAV];
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_SCENE_RUN_ROWS_UAV];
    RWByteAddressBuffer cacheEntries = ResourceDescriptorHeap[CLOD_RT_SCENE_CACHE_ENTRIES_UAV];
    uint stamp = 0u;
    const uint slot = CLodRtCacheFindSlot(rows, cacheEntries, CLodRtSceneFrame(), clusterRows[id.x], CLodVisibleClusterLocalMeshletIndex(packed), stamp);
#ifdef CLOD_RT_VALIDATE_SLABS
    if (slot != CLOD_RT_CACHE_INVALID) {
        RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
        counters.InterlockedAdd(CLOD_RT_COUNTER_VALIDATION_CHECKED * 4u, 1u);
        // What hits decode is this cluster, and the page still holds what the CLAS was built from.
        RWStructuredBuffer<CLodRtClasInfo> clasInfo = ResourceDescriptorHeap[CLOD_RT_SCENE_CLAS_INFO_UAV];
        const CLodRtClasInfo info = clasInfo[slot];
        const uint page = CLodVisibleClusterPage(packed);
        if (info.pageAddress != page || info.localMeshlet != CLodVisibleClusterLocalMeshletIndex(packed)
            || info.contentStamp != CLodLoadPartPageHeader(CLodPageDescriptorIndex(page), CLodPageByteOffset(page)).contentStamp) {
            counters.InterlockedAdd(CLOD_RT_COUNTER_VALIDATION_CLAS * 4u, 1u);
        }
    }
#endif

    // A run the cache built no CLAS for this frame (over the budget, or no room to keep it) leaves a null reference,
    // which the build ignores: that part of the scene is missing this frame, and it is asked for again next frame.
    uint64_t address = 0ull;
    RWStructuredBuffer<uint> placeInstanceBlas = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_BLAS_UAV];
    const uint ownBlas = placeInstanceBlas[drawTable.Load(draws) - 1u];
    if (slot == CLOD_RT_CACHE_INVALID) {
        RWByteAddressBuffer cacheCtrl = ResourceDescriptorHeap[CLOD_RT_SCENE_CACHE_CTRL_UAV];
        cacheCtrl.InterlockedAdd(CLOD_RT_CTRL_MISSING_TOTAL * 4u, 1u);
    }
    else {
        RWStructuredBuffer<uint64_t> clasAddresses = ResourceDescriptorHeap[CLOD_RT_SCENE_CLAS_ADDRESSES_UAV];
        address = clasAddresses[slot];
#ifdef CLOD_RT_VALIDATE_SLABS // A variant: as a branch never taken, this cost every dispatch 0.25 ms.
        {
            // The memory there may be gone: a build that reads it is a GPU fault. Dropped and counted.
            RWByteAddressBuffer slabTable = ResourceDescriptorHeap[CLOD_RT_SCENE_SLAB_TABLE_UAV];
            const uint64_t offset = address - (uint64_t(CLOD_RT_SCENE_CLAS_POOL_LOW) | (uint64_t(CLOD_RT_SCENE_CLAS_POOL_HIGH) << 32u));
            const uint64_t slabBytes = uint64_t(slabTable.Load(CLOD_RT_SLAB_CLAS_PAGES * 4u)) * CLOD_RT_CACHE_PAGE_UNITS * CLOD_RT_CACHE_UNIT_BYTES;
            const bool inside = slabBytes != 0ull && offset < slabBytes * slabTable.Load(CLOD_RT_SLAB_CLAS_COUNT * 4u);
            if (!inside || slabTable.Load((CLOD_RT_SLAB_CLAS_STATES + uint(offset / slabBytes)) * 4u) == CLOD_RT_SLAB_NONE) {
                address = 0ull;
                RWByteAddressBuffer validationCtrl = ResourceDescriptorHeap[CLOD_RT_SCENE_CACHE_CTRL_UAV];
                validationCtrl.InterlockedAdd(CLOD_RT_CTRL_UNMAPPED_TOTAL * 4u, 1u);
            }
        }
#endif
        // Which material the BLAS's micromaps were baked for, so instances of another can disable them.
        RWStructuredBuffer<uint> slotOmmKeys = ResourceDescriptorHeap[CLOD_RT_SCENE_SLOT_OMM_KEYS_UAV];
        const uint ommKey = slotOmmKeys[slot];
        if (ommKey != 0u) {
            RWStructuredBuffer<uint> instanceBlas = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_BLAS_UAV];
            const uint blas = instanceBlas[drawTable.Load(draws) - 1u];
            if (blas < CLOD_RT_SCENE_BLAS_CAPACITY) {
                RWStructuredBuffer<uint> blasOmmKeys = ResourceDescriptorHeap[CLOD_RT_SCENE_BLAS_OMM_KEYS_UAV];
                uint previous = 0u;
                InterlockedCompareExchange(blasOmmKeys[blas], 0u, ommKey, previous);
                if (previous != 0u && previous != ommKey) {
                    InterlockedOr(blasOmmKeys[blas], CLOD_RT_OMM_KEY_CONFLICT);
                }
            }
        }
    }
    // After the CLAS address: this block once sat between that if and its else, which took the else and left every
    // reference null (every BLAS empty, every ray missed).
    if (ownBlas < CLOD_RT_SCENE_BLAS_CAPACITY) {
        // The BLAS cache's validity hash: each CLAS's address and the frame its cache entry was built, summed, so the order
        // clusters are placed in doesn't matter. A cluster without a CLAS, or whose run is transient this frame (rebuilt
        // every frame), keeps the BLAS from being kept.
        RWByteAddressBuffer cacheKeys = ResourceDescriptorHeap[CLOD_RT_SCENE_BC_KEYS_UAV];
        const bool keepable = stamp != 0u;
        if (!keepable) {
            cacheKeys.InterlockedOr(ownBlas * CLOD_RT_BC_KEY_BYTES + 16u, 1u);
        }
        else {
            RWStructuredBuffer<uint64_t> slotAddresses = ResourceDescriptorHeap[CLOD_RT_SCENE_CLAS_ADDRESSES_UAV];
            const uint64_t clas = slotAddresses[slot];
            const uint low = CLodRtMix(uint(clas) ^ CLodRtMix(stamp + slot));
            const uint high = CLodRtMix(uint(clas >> 32u) ^ low ^ 0x85EBCA6Bu);
            uint64_t ignored = 0ull;
            cacheKeys.InterlockedAdd64(ownBlas * CLOD_RT_BC_KEY_BYTES + 8u, (uint64_t(high) << 32u) | uint64_t(low), ignored);
        }
    }
    RWStructuredBuffer<uint64_t> addressArray = ResourceDescriptorHeap[CLOD_RT_SCENE_ADDRESS_ARRAY_UAV];
    addressArray[element] = address;
}

// ---- The BLAS cache (clodRayTracingSetupRootConstants.h, "BLAS cache")
//
// A BLAS is the same as last frame's when its draw selected the same clusters (the share key: an order-independent
// signature and a count) and every one of those clusters has the same CLAS (the validity hash: each CLAS's address and the
// frame its cache entry was built). Such a BLAS is kept in a block of the cache's pool and not built again. A miss builds
// into a new block of the size class its cluster count needs (explicit destinations), and what can't be kept (a cluster
// with no CLAS, or a transient one, a truncated selection, or no room) builds into the frame's batch as before.

uint64_t CLodRtBcKey(uint4 keys)
{
    const uint64_t share = uint64_t(keys.x) | (uint64_t(keys.y) << 32u);
    const uint64_t validity = uint64_t(keys.z) | (uint64_t(keys.w) << 32u);
    const uint64_t key = share ^ (validity * 0x9E3779B97F4A7C15ull);
    return key != 0ull ? key : 1ull;
}

uint4 CLodRtBcClass(uint index)
{
    StructuredBuffer<uint4> classes = ResourceDescriptorHeap[CLOD_RT_BC_CLASSES_SRV];
    return classes[index]; // (block bytes, blocks in a slab or a run of slabs, 0, 0)
}

uint CLodRtBcSlabWord(uint word)
{
    RWByteAddressBuffer table = ResourceDescriptorHeap[CLOD_RT_BC_SLAB_TABLE_UAV];
    return table.Load(word * 4u);
}

// The first frame, after the tables are cleared: every entry free.
[numthreads(64, 1, 1)]
void CLodRtBcInitCS(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> rings = ResourceDescriptorHeap[CLOD_RT_BC_RINGS_UAV];
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    if (id.x < CLOD_RT_BC_ENTRY_CAPACITY) {
        rings[CLOD_RT_BC_ENTRY_RING_OFFSET + id.x] = id.x;
    }
    if (id.x == 0u) {
        ctrl.Store(CLOD_RT_BC_ENTRY_TAIL * 4u, CLOD_RT_BC_ENTRY_CAPACITY);
    }
}

// This frame's counts and lists of free blocks start at zero.
[numthreads(1, 1, 1)]
void CLodRtBcBeginCS()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    [loop]
    for (uint list = 0u; list < CLOD_RT_BC_CLASSES * 2u; ++list) ctrl.Store(list * 4u, 0u);
    [unroll]
    for (uint word = CLOD_RT_BC_FRAME_FIRST; word < CLOD_RT_BC_FRAME_END; ++word) ctrl.Store(word * 4u, 0u);
    [loop]
    for (uint slab = 0u; slab < CLOD_RT_SLABS_MAX; ++slab) ctrl.Store((CLOD_RT_BC_SLAB_LIVE + slab) * 4u, 0u);
    ctrl.Store(CLOD_RT_BC_SLAB_TICK * 4u, CLodRtBcSlabWord(CLOD_RT_SLAB_TICK));
}

// Per entry: one unused for longer than the keep age gives itself back, and so does one in a slab that closes, whose BLAS is
// then built again elsewhere. The others mark their block as used and are indexed by key. The index is rebuilt every frame
// (cleared before this, as the marks are), so removing an entry leaves no hole in a probe chain. The frames that may still trace
// a removed BLAS are safe: the keep age is longer than those last, and a closed slab hands out nothing and keeps its memory
// until every queue has passed them.
[numthreads(64, 1, 1)]
void CLodRtBcIndexCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    if (id.x >= CLOD_RT_BC_ENTRY_CAPACITY) {
        return;
    }
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_BC_ENTRIES_UAV];
    const uint base = id.x * CLOD_RT_BC_ENTRY_BYTES;
    const uint4 head = entries.Load4(base);      // key low, key high, address low, address high
    const uint4 tail = entries.Load4(base + 16u); // class, block, last frame used, in use
    if (tail.w == 0u) {
        return;
    }
    RWStructuredBuffer<uint> rings = ResourceDescriptorHeap[CLOD_RT_BC_RINGS_UAV];
    const bool closing = tail.y != 0xFFFFFFFFu && CLodRtBcSlabWord(CLOD_RT_SLAB_BLAS_CLASSES + (tail.y >> 16u)) != tail.x + 1u;
    if (closing || CLOD_RT_BC_FRAME - tail.z > CLOD_RT_BC_KEEP_FRAMES) {
        uint at = 0u;
        ctrl.InterlockedAdd(CLOD_RT_BC_ENTRY_TAIL * 4u, 1u, at);
        rings[CLOD_RT_BC_ENTRY_RING_OFFSET + at % CLOD_RT_BC_ENTRY_CAPACITY] = id.x;
        entries.Store4(base, uint4(0u, 0u, 0u, 0u));
        entries.Store4(base + 16u, uint4(0u, 0u, 0u, 0u));
        ctrl.InterlockedAdd(CLOD_RT_BC_EVICTED * 4u, 1u);
        return;
    }
    if (tail.y == 0xFFFFFFFFu) {
        return; // Took an entry but no block: only waits to be freed.
    }
    RWStructuredBuffer<uint> blocks = ResourceDescriptorHeap[CLOD_RT_BC_BLOCKS_UAV];
    const uint slab = tail.y >> 16u;
    const uint block = tail.y & 0xFFFFu;
    InterlockedOr(blocks[slab * CLOD_RT_BC_SLAB_BLOCK_WORDS + block / 32u], 1u << (block % 32u));
    ctrl.InterlockedAdd((CLOD_RT_BC_SLAB_LIVE + slab) * 4u, 1u);
    const uint64_t key = uint64_t(head.x) | (uint64_t(head.y) << 32u);
    RWStructuredBuffer<uint> index = ResourceDescriptorHeap[CLOD_RT_BC_INDEX_UAV];
    const uint mask = CLOD_RT_BC_ENTRY_CAPACITY * 2u - 1u;
    uint probe = CLodRtMix(head.x ^ CLodRtMix(head.y)) & mask;
    for (uint step = 0u; step < 64u; ++step) {
        uint original = 0u;
        InterlockedCompareExchange(index[probe], 0u, id.x + 1u, original);
        if (original == 0u) {
            ctrl.InterlockedAdd(CLOD_RT_BC_LIVE * 4u, 1u);
            return;
        }
        probe = (probe + 1u) & mask;
    }
}

// Per 32 blocks of a slab: those without a mark go into their class's list for this frame.
[numthreads(CLOD_RT_BC_SLAB_BLOCK_WORDS, 1, 1)]
void CLodRtBcFreeCS(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID)
{
    const uint classPlusOne = CLodRtBcSlabWord(CLOD_RT_SLAB_BLAS_CLASSES + group.x);
    if (classPlusOne == 0u) return;
    const uint cls = classPlusOne - 1u;
    const uint first = thread.x * 32u;
    const uint count = CLodRtBcClass(cls).y;
    if (first >= count) return;
    RWStructuredBuffer<uint> blocks = ResourceDescriptorHeap[CLOD_RT_BC_BLOCKS_UAV];
    uint unused = ~blocks[id.x];
    if (count - first < 32u) unused &= (1u << (count - first)) - 1u;
    if (unused == 0u) return;
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    RWStructuredBuffer<uint> lists = ResourceDescriptorHeap[CLOD_RT_BC_RINGS_UAV];
    uint at = 0u;
    ctrl.InterlockedAdd((cls * 2u + 1u) * 4u, countbits(unused), at);
    [loop]
    for (; unused != 0u && at < CLOD_RT_BC_LIST_BLOCKS; ++at) {
        const uint bit = firstbitlow(unused);
        unused &= unused - 1u;
        lists[cls * CLOD_RT_BC_LIST_BLOCKS + at] = (group.x << 16u) | (first + bit);
    }
}

uint CLodRtBcFind(uint64_t key)
{
    RWStructuredBuffer<uint> index = ResourceDescriptorHeap[CLOD_RT_BC_INDEX_UAV];
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_BC_ENTRIES_UAV];
    const uint mask = CLOD_RT_BC_ENTRY_CAPACITY * 2u - 1u;
    uint probe = CLodRtMix(uint(key) ^ CLodRtMix(uint(key >> 32u))) & mask;
    for (uint step = 0u; step < 64u; ++step) {
        const uint stored = index[probe];
        if (stored == 0u) {
            return CLOD_RT_CACHE_INVALID;
        }
        if (entries.Load<uint64_t>((stored - 1u) * CLOD_RT_BC_ENTRY_BYTES) == key) {
            return stored - 1u;
        }
        probe = (probe + 1u) & mask;
    }
    return CLOD_RT_CACHE_INVALID;
}

// Takes an item from a list or a ring; false when it is empty. The tail doesn't move in this pass, and the finish pass takes
// the head of the entries' ring back to its tail after takers that found it empty.
bool CLodRtBcTake(uint headWord, uint tailWord, uint ringOffset, uint capacity, out uint item)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    item = 0u;
    uint taken = 0u;
    ctrl.InterlockedAdd(headWord * 4u, 1u, taken);
    if (taken >= ctrl.Load(tailWord * 4u)) {
        return false;
    }
    RWStructuredBuffer<uint> rings = ResourceDescriptorHeap[CLOD_RT_BC_RINGS_UAV];
    item = rings[ringOffset + taken % capacity];
    return true;
}

// Takes a free block (slab << 16 | block) of a class. The CPU reads how many were asked for, had or not, and has room made.
bool CLodRtBcTakeBlock(uint cls, out uint block)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    block = 0u;
    uint taken = 0u;
    ctrl.InterlockedAdd(cls * 2u * 4u, 1u, taken);
    if (taken >= min(ctrl.Load((cls * 2u + 1u) * 4u), CLOD_RT_BC_LIST_BLOCKS)) return false;
    RWStructuredBuffer<uint> lists = ResourceDescriptorHeap[CLOD_RT_BC_RINGS_UAV];
    block = lists[cls * CLOD_RT_BC_LIST_BLOCKS + taken];
    return true;
}

void CLodRtBcAppendBatch(uint blas, RtasClusterBuildBottomLevelInfo args)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    uint at = 0u;
    ctrl.InterlockedAdd(CLOD_RT_BC_IMPLICIT_COUNT * 4u, 1u, at);
    RWStructuredBuffer<RtasClusterBuildBottomLevelInfo> batchArgs = ResourceDescriptorHeap[CLOD_RT_BC_IMPLICIT_ARGS_UAV];
    RWStructuredBuffer<uint> batchMap = ResourceDescriptorHeap[CLOD_RT_BC_IMPLICIT_MAP_UAV];
    batchArgs[at] = args;
    batchMap[at] = blas;
}

// Per BLAS of this frame: reuse a kept one, or decide where it builds.
[numthreads(64, 1, 1)]
void CLodRtBcLookupCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_BC_COUNTERS_UAV];
    if (id.x >= min(counters.Load(CLOD_RT_COUNTER_BLAS_ARGS * 4u), CLOD_RT_BC_BLAS_CAPACITY)) {
        return;
    }
    RWStructuredBuffer<RtasClusterBuildBottomLevelInfo> blasArgs = ResourceDescriptorHeap[CLOD_RT_BC_BLAS_ARGS_UAV];
    RWStructuredBuffer<uint64_t> blasAddresses = ResourceDescriptorHeap[CLOD_RT_BC_BLAS_ADDRESSES_UAV];
    RWByteAddressBuffer keys = ResourceDescriptorHeap[CLOD_RT_BC_KEYS_UAV];
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    const RtasClusterBuildBottomLevelInfo args = blasArgs[id.x];
    blasAddresses[id.x] = 0ull;
    if (args.clusterReferencesCount == 0u) {
        return; // Nothing references an empty BLAS.
    }
    const uint4 blasKey = keys.Load4(id.x * CLOD_RT_BC_KEY_BYTES);
    if (keys.Load(id.x * CLOD_RT_BC_KEY_BYTES + 16u) != 0u) {
        ctrl.InterlockedAdd(CLOD_RT_BC_UNCACHEABLE * 4u, 1u);
        CLodRtBcAppendBatch(id.x, args);
        return;
    }
    const uint64_t key = CLodRtBcKey(blasKey);
    RWByteAddressBuffer entries = ResourceDescriptorHeap[CLOD_RT_BC_ENTRIES_UAV];
    const uint found = CLodRtBcFind(key);
    if (found != CLOD_RT_CACHE_INVALID) {
        blasAddresses[id.x] = entries.Load<uint64_t>(found * CLOD_RT_BC_ENTRY_BYTES + 8u);
        entries.Store(found * CLOD_RT_BC_ENTRY_BYTES + 24u, CLOD_RT_BC_FRAME);
        ctrl.InterlockedAdd(CLOD_RT_BC_HITS * 4u, 1u);
        return;
    }
    // A miss: an entry, then a block of its size class.
    uint entry = 0u;
    if (!CLodRtBcTake(CLOD_RT_BC_ENTRY_HEAD, CLOD_RT_BC_ENTRY_TAIL, CLOD_RT_BC_ENTRY_RING_OFFSET, CLOD_RT_BC_ENTRY_CAPACITY, entry)) {
        ctrl.InterlockedAdd(CLOD_RT_BC_NO_ROOM * 4u, 1u);
        CLodRtBcAppendBatch(id.x, args);
        return;
    }
    const uint cls = args.clusterReferencesCount <= 1u ? 0u : firstbithigh(args.clusterReferencesCount - 1u) + 1u;
    const uint4 classInfo = CLodRtBcClass(min(cls, CLOD_RT_BC_CLASSES - 1u));
    uint block = 0u;
    if (cls >= CLOD_RT_BC_CLASSES || !CLodRtBcTakeBlock(cls, block)) {
        // The entry stays taken without a block, and the next frame's index pass gives it back.
        entries.Store4(entry * CLOD_RT_BC_ENTRY_BYTES, uint4(0u, 0u, 0u, 0u));
        entries.Store4(entry * CLOD_RT_BC_ENTRY_BYTES + 16u, uint4(0u, 0xFFFFFFFFu, CLOD_RT_BC_FRAME - CLOD_RT_BC_KEEP_FRAMES - 1u, 1u));
        ctrl.InterlockedAdd(CLOD_RT_BC_NO_ROOM * 4u, 1u);
        CLodRtBcAppendBatch(id.x, args);
        return;
    }
    const uint64_t address = (uint64_t(CLOD_RT_BC_POOL_LOW) | (uint64_t(CLOD_RT_BC_POOL_HIGH) << 32u))
        + uint64_t(block >> 16u) * uint64_t(CLodRtBcSlabWord(CLOD_RT_SLAB_BLAS_BYTES)) + uint64_t(block & 0xFFFFu) * uint64_t(classInfo.x);
    entries.Store4(entry * CLOD_RT_BC_ENTRY_BYTES, uint4(uint(key), uint(key >> 32u), uint(address), uint(address >> 32u)));
    entries.Store4(entry * CLOD_RT_BC_ENTRY_BYTES + 16u, uint4(cls, block, CLOD_RT_BC_FRAME, 1u));
    blasAddresses[id.x] = address;
    uint at = 0u;
    ctrl.InterlockedAdd(CLOD_RT_BC_EXPLICIT_COUNT * 4u, 1u, at);
    RWStructuredBuffer<RtasClusterBuildBottomLevelInfo> explicitArgs = ResourceDescriptorHeap[CLOD_RT_BC_EXPLICIT_ARGS_UAV];
    RWStructuredBuffer<uint64_t> explicitDestinations = ResourceDescriptorHeap[CLOD_RT_BC_EXPLICIT_DST_UAV];
    explicitArgs[at] = args;
    explicitDestinations[at] = address;
}

// The entry ring's head back to its tail after takers that found it empty; last frame's counts for the stats.
[numthreads(1, 1, 1)]
void CLodRtBcFinishCS()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    ctrl.Store(CLOD_RT_BC_ENTRY_HEAD * 4u, min(ctrl.Load(CLOD_RT_BC_ENTRY_HEAD * 4u), ctrl.Load(CLOD_RT_BC_ENTRY_TAIL * 4u)));
    [unroll]
    for (uint word = CLOD_RT_BC_FRAME_FIRST; word < CLOD_RT_BC_FRAME_END; ++word) {
        ctrl.Store((word + CLOD_RT_BC_LAST_OFFSET) * 4u, ctrl.Load(word * 4u));
    }
}

// The batch's BLASes, once built: their addresses where the instances look.
[numthreads(64, 1, 1)]
void CLodRtBcScatterCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_BC_CTRL_UAV];
    if (id.x >= ctrl.Load(CLOD_RT_BC_IMPLICIT_COUNT * 4u)) {
        return;
    }
    RWStructuredBuffer<uint> batchMap = ResourceDescriptorHeap[CLOD_RT_BC_IMPLICIT_MAP_UAV];
    RWStructuredBuffer<uint64_t> batchAddresses = ResourceDescriptorHeap[CLOD_RT_BC_IMPLICIT_ADDRESSES_UAV];
    RWStructuredBuffer<uint64_t> blasAddresses = ResourceDescriptorHeap[CLOD_RT_BC_BLAS_ADDRESSES_UAV];
    blasAddresses[batchMap[id.x]] = batchAddresses[id.x];
}


// ---- Partitioned TLAS: slots, partitions and the operation list (clodRayTracingSetupRootConstants.h)

uint CLodRtPtlasPartitionCount()
{
    return (CLOD_RT_SCENE_PTLAS_LIMITS & 0xFFFFu) * 16u;
}

uint CLodRtPtlasPartitionCapacity()
{
    return CLOD_RT_SCENE_PTLAS_LIMITS >> 16u;
}

uint CLodRtPtlasCellEntries()
{
    return CLodRtPtlasPartitionCount() * 2u; // A power of two: the partition count is.
}

uint CLodRtPtlasHashTransform(RtasInstanceDesc desc)
{
    uint h = 0x811C9DC5u;
    [unroll]
    for (uint row = 0u; row < 3u; ++row) {
        h = CLodRtMix(h ^ asuint(desc.transformRows[row].x));
        h = CLodRtMix(h ^ asuint(desc.transformRows[row].y));
        h = CLodRtMix(h ^ asuint(desc.transformRows[row].z));
        h = CLodRtMix(h ^ asuint(desc.transformRows[row].w));
    }
    return h;
}

uint CLodRtPtlasHashAttributes(RtasInstanceDesc desc)
{
    return CLodRtMix(desc.instanceIDAndMask ^ CLodRtMix(desc.contributionAndFlags + 0x9E3779B9u));
}

// The grid cell of an instance's origin, as a nonzero 64-bit key.
uint64_t CLodRtPtlasCellKey(RtasInstanceDesc desc)
{
    const float3 origin = float3(desc.transformRows[0].w, desc.transformRows[1].w, desc.transformRows[2].w);
    const int3 cell = clamp(int3(floor(origin / asfloat(CLOD_RT_SCENE_PTLAS_CELL_SIZE))), -(1 << 20), (1 << 20) - 1) + (1 << 20);
    return (uint64_t(uint(cell.x)) | (uint64_t(uint(cell.y)) << 21u) | (uint64_t(uint(cell.z)) << 42u)) | (1ull << 63u);
}

// The cell's table entry. With claim, an absent cell is claimed; otherwise, and when the table is full,
// CLOD_RT_CACHE_INVALID.
uint CLodRtPtlasFindCell(uint64_t key, bool claim)
{
    RWByteAddressBuffer cells = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_CELLS_UAV];
    const uint mask = CLodRtPtlasCellEntries() - 1u;
    uint entry = CLodRtMix(uint(key) ^ CLodRtMix(uint(key >> 32u))) & mask;
    for (uint probe = 0u; probe < 64u; ++probe) {
        const uint64_t stored = cells.Load<uint64_t>(entry * CLOD_RT_PTLAS_CELL_BYTES);
        if (stored == key) {
            return entry;
        }
        if (stored == 0ull) {
            if (!claim) {
                return CLOD_RT_CACHE_INVALID;
            }
            uint64_t original = 0ull;
            cells.InterlockedCompareExchange64(entry * CLOD_RT_PTLAS_CELL_BYTES, 0ull, key, original);
            if (original == 0ull || original == key) {
                return entry;
            }
        }
        entry = (entry + 1u) & mask;
    }
    return CLOD_RT_CACHE_INVALID;
}

// Appends write arguments; false past the capacity, and the caller tries again next frame.
bool CLodRtPtlasAppendWrite(RtasInstanceDesc desc, uint slot, uint partition)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
    uint index = 0u;
    ctrl.InterlockedAdd(CLOD_RT_PTLAS_WRITES * 4u, 1u, index);
    if (index >= CLOD_RT_SCENE_INSTANCE_CAPACITY) {
        ctrl.InterlockedAdd(CLOD_RT_PTLAS_DROPPED * 4u, 1u);
        return false;
    }
    RtasPartitionedTlasWriteInstance write = (RtasPartitionedTlasWriteInstance)0;
    write.transformRows = desc.transformRows;
    write.instanceID = desc.instanceIDAndMask & 0x00FFFFFFu;
    write.instanceMask = desc.instanceIDAndMask >> 24u;
    write.instanceContributionToHitGroupIndex = desc.contributionAndFlags & 0x00FFFFFFu;
    write.instanceFlags = desc.contributionAndFlags >> 24u; // The classic bits the rows use are the partitioned ones.
#if defined(BASICRENDERER_SHADER_API_VULKAN)
    write.instanceFlags &= 0xFu; // Vulkan has no partitioned micromap flags, and its bit 4 is the explicit AABB.
#endif
    write.accelerationStructure = desc.accelerationStructure; // Null leaves the instance disabled.
    write.instanceIndex = slot;
    write.partitionIndex = partition == CLOD_RT_PTLAS_GLOBAL_PARTITION ? RTAS_PTLAS_GLOBAL_PARTITION : partition;
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_INSTANCES_UAV];
    rows.Store<RtasPartitionedTlasWriteInstance>(index * 104u, write);
    return true;
}

bool CLodRtPtlasAppendUpdate(RtasInstanceDesc desc, uint slot)
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
    uint index = 0u;
    ctrl.InterlockedAdd(CLOD_RT_PTLAS_UPDATES * 4u, 1u, index);
    if (index >= CLOD_RT_SCENE_INSTANCE_CAPACITY) {
        ctrl.InterlockedAdd(CLOD_RT_PTLAS_DROPPED * 4u, 1u);
        return false;
    }
    RtasPartitionedTlasUpdateInstance update;
    update.instanceIndex = slot;
    update.instanceContributionToHitGroupIndex = desc.contributionAndFlags & 0x00FFFFFFu;
    update.accelerationStructure = desc.accelerationStructure;
    RWByteAddressBuffer rows = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_INSTANCES_UAV];
    rows.Store<RtasPartitionedTlasUpdateInstance>(CLOD_RT_SCENE_INSTANCE_CAPACITY * 104u + index * 16u, update);
    return true;
}

// A cell's chain word: first partition + 1 in the low 21 bits, the partition count above. 0 for none.
uint CLodRtPtlasChainFirst(uint chain)
{
    return chain & 0x1FFFFFu;
}

uint CLodRtPtlasChainCount(uint chain)
{
    return chain >> 21u;
}

// Takes a place in partition, false when it is full.
bool CLodRtPtlasTakePartitionPlace(uint partition)
{
    RWStructuredBuffer<uint> fill = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_FILL_UAV];
    uint before = 0u;
    InterlockedAdd(fill[partition], 1u, before);
    if (before < CLodRtPtlasPartitionCapacity()) {
        return true;
    }
    InterlockedAdd(fill[partition], 0xFFFFFFFFu);
    return false;
}

// The first frame, after the tables are cleared: every slot free.
[numthreads(64, 1, 1)]
void CLodRtPtlasInitCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_SCENE_INSTANCE_CAPACITY) {
        return;
    }
    RWStructuredBuffer<uint> ring = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_RING_UAV];
    ring[id.x] = id.x;
    if (id.x == 0u) {
        RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
        ctrl.Store(CLOD_RT_PTLAS_TAIL * 4u, CLOD_RT_SCENE_INSTANCE_CAPACITY);
    }
}

RtasInstanceDesc CLodRtPtlasRowTransform(uint4 rowInfo)
{
    const ClodInstanceTransform transform = ClodLoadAssemblyInstanceTransform(ClodHostLoadDrawRecord(rowInfo.x), rowInfo.y);
    RtasInstanceDesc desc = (RtasInstanceDesc)0;
    for (uint row = 0u; row < 3u; ++row) {
        desc.transformRows[row] = float4(transform.model[0][row], transform.model[1][row], transform.model[2][row], transform.model[3][row]);
    }
    return desc;
}

// Per listed row whose key has no slot yet: claims the grid cell it will go in, so that the next pass gives each new cell
// its partition without a race.
[numthreads(64, 1, 1)]
void CLodRtPtlasClaimCellsCS(uint3 id : SV_DispatchThreadID)
{
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    if (id.x >= counters.Load(CLOD_RT_COUNTER_TLAS_INSTANCES * 4u)) {
        return;
    }
    RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
    RWStructuredBuffer<uint> keySlots = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_KEY_SLOTS_UAV];
    if (keySlots[instanceList[id.x]] != 0u) {
        return;
    }
    RWStructuredBuffer<uint4> instanceRows = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_ROWS_UAV];
    const uint entry = CLodRtPtlasFindCell(CLodRtPtlasCellKey(CLodRtPtlasRowTransform(instanceRows[id.x])), true);
    if (entry != CLOD_RT_CACHE_INVALID) {
        RWByteAddressBuffer cells = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_CELLS_UAV];
        cells.InterlockedAdd(entry * CLOD_RT_PTLAS_CELL_BYTES + 12u, 1u);
    }
}

// Per cell table entry with rows new this frame: reserves, after what is left in the cell's current partition, just enough
// fresh partitions for them (a chain, contiguous), so that a dense cell fills partitions of its own rather than spill into
// the global partition, whose rebuild is the TLAS's cost under camera motion. Rows past the partition count go global.
// The last partition of the previous chain becomes the cell's current one first.
[numthreads(64, 1, 1)]
void CLodRtPtlasAssignCellsCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLodRtPtlasCellEntries()) {
        return;
    }
    RWByteAddressBuffer cells = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_CELLS_UAV];
    const uint base = id.x * CLOD_RT_PTLAS_CELL_BYTES;
    const uint4 entry = cells.Load4(base);
    const uint pending = entry.w;
    if ((entry.x | entry.y) == 0u || pending == 0u) {
        return;
    }
    uint current = entry.z;
    const uint previousChain = cells.Load(base + 16u);
    if (previousChain != 0u) {
        current = CLodRtPtlasChainFirst(previousChain) + CLodRtPtlasChainCount(previousChain); // The last one, plus 1.
    }
    uint room = 0u;
    if (current != 0u && current != 0xFFFFFFFFu) {
        RWStructuredBuffer<uint> fill = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_FILL_UAV];
        room = CLodRtPtlasPartitionCapacity() - min(fill[current - 1u], CLodRtPtlasPartitionCapacity());
    }
    uint chain = 0u;
    if (pending > room) {
        const uint wanted = min((pending - room + CLodRtPtlasPartitionCapacity() - 1u) / CLodRtPtlasPartitionCapacity(), 2047u);
        RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
        uint first = 0u;
        ctrl.InterlockedAdd(CLOD_RT_PTLAS_PARTITIONS * 4u, wanted, first);
        const uint count = CLodRtPtlasPartitionCount();
        const uint granted = first < count ? min(wanted, count - first) : 0u;
        chain = granted != 0u ? (first + 1u) | (granted << 21u) : 0u;
    }
    cells.Store2(base + 8u, uint2(current, 0u)); // The pending count starts again for next frame's claims.
    cells.Store(base + 16u, chain);
}

// A listed row: takes its key's slot (or a free one), and writes or updates the instance only where it changed.
void CLodRtPtlasListRow(uint row, RtasInstanceDesc desc)
{
    RWStructuredBuffer<uint> instanceList = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_LIST_UAV];
    RWStructuredBuffer<uint4> instanceRows = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_ROWS_UAV];
    RWStructuredBuffer<uint> keySlots = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_KEY_SLOTS_UAV];
    RWByteAddressBuffer slots = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_SLOTS_UAV];
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
    const uint key = instanceList[row];
    uint slot = keySlots[key];
    const bool fresh = slot == 0u;
    if (fresh) {
        // The ring's tail only grows in the retire pass, after this one, so reading it here is safe. Takers past it get no
        // slot this frame, and the finish pass takes the head back to the tail.
        uint taken = 0u;
        ctrl.InterlockedAdd(CLOD_RT_PTLAS_HEAD * 4u, 1u, taken);
        if (taken >= ctrl.Load(CLOD_RT_PTLAS_TAIL * 4u)) {
            ctrl.InterlockedAdd(CLOD_RT_PTLAS_DROPPED * 4u, 1u);
            return;
        }
        RWStructuredBuffer<uint> ring = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_RING_UAV];
        slot = ring[taken % CLOD_RT_SCENE_INSTANCE_CAPACITY];
        keySlots[key] = slot + 1u;
    }
    else {
        slot -= 1u;
    }
    RWStructuredBuffer<uint4> slotRows = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_SLOT_ROWS_UAV];
    slotRows[slot] = instanceRows[row];

    const uint base = slot * CLOD_RT_PTLAS_SLOT_BYTES;
    const uint4 state = fresh ? uint4(0u, CLOD_RT_PTLAS_GLOBAL_PARTITION, 0u, 0u) : slots.Load4(base);
    const uint4 extra = fresh ? uint4(0u, 0u, 0u, 0u) : slots.Load4(base + 16u);
    const uint transformHash = CLodRtPtlasHashTransform(desc);
    const uint attributeHash = CLodRtPtlasHashAttributes(desc);
    const uint64_t blas = desc.accelerationStructure;
    const uint64_t previousBlas = uint64_t(extra.x) | (uint64_t(extra.y) << 32u);
    uint partition = state.y;
    if (fresh) {
        // Its cell's current partition while that has room, then the chain reserved for this frame's new rows. The global
        // partition only when partitions have run out, or (rarely) when a place freed by a racing row went unused.
        const uint entry = CLodRtPtlasFindCell(CLodRtPtlasCellKey(desc), false);
        partition = CLOD_RT_PTLAS_GLOBAL_PARTITION;
        if (entry != CLOD_RT_CACHE_INVALID) {
            RWByteAddressBuffer cells = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_CELLS_UAV];
            const uint current = cells.Load(entry * CLOD_RT_PTLAS_CELL_BYTES + 8u);
            const uint chain = cells.Load(entry * CLOD_RT_PTLAS_CELL_BYTES + 16u);
            if (current != 0u && current != 0xFFFFFFFFu && CLodRtPtlasTakePartitionPlace(current - 1u)) {
                partition = current - 1u;
            }
            else {
                for (uint link = 0u; link < CLodRtPtlasChainCount(chain); ++link) {
                    const uint candidate = CLodRtPtlasChainFirst(chain) - 1u + link;
                    if (CLodRtPtlasTakePartitionPlace(candidate)) {
                        partition = candidate;
                        break;
                    }
                }
            }
        }
        if (partition == CLOD_RT_PTLAS_GLOBAL_PARTITION) {
            ctrl.InterlockedAdd(CLOD_RT_PTLAS_GLOBAL * 4u, 1u);
        }
    }
    else if (state.z != transformHash && partition != CLOD_RT_PTLAS_GLOBAL_PARTITION) {
        // It moved. Moving instances live in the global partition, where their writes rebuild no partition.
        RWStructuredBuffer<uint> fill = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_FILL_UAV];
        InterlockedAdd(fill[partition], 0xFFFFFFFFu);
        partition = CLOD_RT_PTLAS_GLOBAL_PARTITION;
        ctrl.InterlockedAdd(CLOD_RT_PTLAS_GLOBAL * 4u, 1u);
    }

    // An update can't null the BLAS, nor follow a write that nulled it.
    const bool write = fresh || state.z != transformHash || extra.z != attributeHash || ((blas == 0ull) != (previousBlas == 0ull));
    bool done = true;
    if (write) {
        done = CLodRtPtlasAppendWrite(desc, slot, partition);
    }
    else if (blas != previousBlas) {
        done = CLodRtPtlasAppendUpdate(desc, slot);
    }
    // A write or update that didn't fit is tried again next frame, since the stored state then differs from what is listed.
    slots.Store4(base, uint4(key + 1u, partition, done ? transformHash : ~transformHash, CLodRtSceneFrame()));
    slots.Store4(base + 16u, done ? uint4(uint(blas), uint(blas >> 32u), attributeHash, 0u) : uint4(extra.x, extra.y, ~attributeHash, 0u));
}

// Per slot: one whose key this frame didn't list is written disabled and freed. The ring hands it out from next frame on.
[numthreads(64, 1, 1)]
void CLodRtPtlasRetireCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_SCENE_INSTANCE_CAPACITY) {
        return;
    }
    RWByteAddressBuffer slots = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_SLOTS_UAV];
    const uint base = id.x * CLOD_RT_PTLAS_SLOT_BYTES;
    const uint4 state = slots.Load4(base);
    if (state.x == 0u || state.w == CLodRtSceneFrame()) {
        return;
    }
    RtasInstanceDesc disabled = (RtasInstanceDesc)0; // A zero transform and a null BLAS: not in the BVH.
    if (!CLodRtPtlasAppendWrite(disabled, id.x, state.y)) {
        return;
    }
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
    if (state.y != CLOD_RT_PTLAS_GLOBAL_PARTITION) {
        RWStructuredBuffer<uint> fill = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_FILL_UAV];
        InterlockedAdd(fill[state.y], 0xFFFFFFFFu);
    }
    else {
        ctrl.InterlockedAdd(CLOD_RT_PTLAS_GLOBAL * 4u, 0xFFFFFFFFu);
    }
    RWStructuredBuffer<uint> keySlots = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_KEY_SLOTS_UAV];
    keySlots[state.x - 1u] = 0u;
    slots.Store4(base, uint4(0u, 0u, 0u, 0u));
    slots.Store4(base + 16u, uint4(0u, 0u, 0u, 0u));
    uint tail = 0u;
    ctrl.InterlockedAdd(CLOD_RT_PTLAS_TAIL * 4u, 1u, tail);
    RWStructuredBuffer<uint> ring = ResourceDescriptorHeap[CLOD_RT_SCENE_PTLAS_RING_UAV];
    ring[tail % CLOD_RT_SCENE_INSTANCE_CAPACITY] = id.x;
    ctrl.InterlockedAdd(CLOD_RT_PTLAS_RETIRED * 4u, 1u);
}

// The build's operations and their count, from this frame's write and update counts.
[numthreads(1, 1, 1)]
void CLodRtPtlasFinishCS()
{
    RWByteAddressBuffer ctrl = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_OPS_UAV];
    ctrl.Store(CLOD_RT_PTLAS_HEAD * 4u, min(ctrl.Load(CLOD_RT_PTLAS_HEAD * 4u), ctrl.Load(CLOD_RT_PTLAS_TAIL * 4u)));
    const uint writes = min(ctrl.Load(CLOD_RT_PTLAS_WRITES * 4u), CLOD_RT_SCENE_INSTANCE_CAPACITY);
    const uint updates = min(ctrl.Load(CLOD_RT_PTLAS_UPDATES * 4u), CLOD_RT_SCENE_INSTANCE_CAPACITY);
    const uint64_t rows = uint64_t(CLOD_RT_SCENE_TLAS_ROWS_LOW) | (uint64_t(CLOD_RT_SCENE_TLAS_ROWS_HIGH) << 32u);
    uint count = 0u;
    if (writes != 0u) {
        RtasPartitionedTlasOperation op;
        op.type = RTAS_PTLAS_OP_WRITE_INSTANCE;
        op.argCount = writes;
        op.argAddress = rows;
        op.argStride = 104ull;
        ctrl.Store<RtasPartitionedTlasOperation>(count * 24u, op);
        ++count;
    }
    if (updates != 0u) {
        RtasPartitionedTlasOperation op;
        op.type = RTAS_PTLAS_OP_UPDATE_INSTANCE;
        op.argCount = updates;
        op.argAddress = rows + uint64_t(CLOD_RT_SCENE_INSTANCE_CAPACITY) * 104ull;
        op.argStride = 16ull;
        ctrl.Store<RtasPartitionedTlasOperation>(count * 24u, op);
        ++count;
    }
    ctrl.Store(CLOD_RT_TLAS_OPS_COUNT_OFFSET, count);
    ctrl.Store(CLOD_RT_PTLAS_LAST_WRITES * 4u, writes);
    ctrl.Store(CLOD_RT_PTLAS_LAST_UPDATES * 4u, updates);
    ctrl.Store(CLOD_RT_PTLAS_LAST_RETIRED * 4u, ctrl.Load(CLOD_RT_PTLAS_RETIRED * 4u));
    ctrl.Store(CLOD_RT_PTLAS_LAST_DROPPED * 4u, ctrl.Load(CLOD_RT_PTLAS_DROPPED * 4u));
    ctrl.Store(CLOD_RT_PTLAS_WRITES * 4u, 0u);
    ctrl.Store(CLOD_RT_PTLAS_UPDATES * 4u, 0u);
    ctrl.Store(CLOD_RT_PTLAS_RETIRED * 4u, 0u);
    ctrl.Store(CLOD_RT_PTLAS_DROPPED * 4u, 0u);
}

// ---- TLAS instances

[numthreads(64, 1, 1)]
void CLodRtWriteInstancesCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= CLOD_RT_SCENE_TLAS_INSTANCE_COUNT) {
        return;
    }
    RWByteAddressBuffer counters = ResourceDescriptorHeap[CLOD_RT_SCENE_COUNTERS_UAV];
    const uint liveRows = counters.Load(CLOD_RT_COUNTER_TLAS_INSTANCES * 4u);
    const bool partitioned = CLOD_RT_SCENE_TLAS_PARTITIONED != 0u;
    if (partitioned && id.x >= liveRows) {
        return; // A partitioned TLAS keeps what it has: rows past the count aren't written.
    }

    RtasInstanceDesc desc = (RtasInstanceDesc)0; // A null acceleration structure makes the row inactive.
    if (id.x < liveRows) {
        StructuredBuffer<uint64_t> blasAddresses = ResourceDescriptorHeap[CLOD_RT_SCENE_BLAS_ADDRESSES_SRV];
        RWStructuredBuffer<uint> instanceBlas = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_BLAS_UAV];
        RWStructuredBuffer<uint4> instanceRows = ResourceDescriptorHeap[CLOD_RT_SCENE_INSTANCE_ROWS_UAV];
        const uint4 rowInfo = instanceRows[id.x];
        const uint draw = rowInfo.x;
        const uint transformIndex = rowInfo.y;
        const ClodDrawRecord record = ClodHostLoadDrawRecord(draw);
        const ClodInstanceTransform transform = ClodLoadAssemblyInstanceTransform(record, transformIndex);
        const row_major matrix model = transform.model;

        // Row-vector model matrix to a 3x4 of column-vector rows.
        for (uint row = 0u; row < 3u; ++row) {
            desc.transformRows[row] = float4(model[0][row], model[1][row], model[2][row], model[3][row]);
        }

        const ClodMeshTemplate meshTemplate = ClodLoadMeshTemplate(record);

        // The materials this row's clusters can take: its draw's, or for a hierarchy root the palette range of the part
        // the row's clusters belong to (the root's own geometry spans its whole palette). Instance flags hold for the
        // whole range: culling off if any material is double-sided, forced opaque only if none tests alpha.
        uint rowMaterial = ClodHostRasterMaterial(meshTemplate.materialSlotBase);
        uint rowMaterialCount = 1u;
        uint paletteFirst = 0u;
        if (CLodTemplateHasPalette(meshTemplate)) {
            uint slotCount = meshTemplate.materialSlotCount;
            if (rowInfo.z != 0u) {
                slotCount = rowInfo.z;
            }
            const uint offset = min(CLodAssemblyMaterialBase(transformIndex), meshTemplate.materialSlotCount - 1u);
            paletteFirst = meshTemplate.materialSlotBase + offset;
            rowMaterialCount = min(slotCount, meshTemplate.materialSlotCount - offset);
            rowMaterial = ClodHostRasterMaterial(paletteFirst);
        }
        const uint rasterFlags = ClodHostRasterFlags(rowMaterial);
        bool anyDoubleSided = (rasterFlags & CLOD_RASTER_FLAG_DOUBLE_SIDED) != 0u;
        bool anyAlpha = (rasterFlags & CLOD_RASTER_FLAG_ALPHA_TEST) != 0u;
        bool anyTranslucent = (rasterFlags & CLOD_RASTER_FLAG_RAY_TRANSLUCENT) != 0u;
        if (rowMaterialCount > 1u) {
            for (uint k = 1u; k < min(rowMaterialCount, 64u); ++k) {
                const uint other = ClodHostRasterFlags(ClodHostRasterMaterial(paletteFirst + k));
                anyDoubleSided = anyDoubleSided || (other & CLOD_RASTER_FLAG_DOUBLE_SIDED) != 0u;
                anyAlpha = anyAlpha || (other & CLOD_RASTER_FLAG_ALPHA_TEST) != 0u;
                anyTranslucent = anyTranslucent || (other & CLOD_RASTER_FLAG_RAY_TRANSLUCENT) != 0u;
            }
        }

        // Raster's counter-clockwise front faces are clockwise here, because its projection flips Y. Unlike raster, mirrored
        // objects don't swap: DXR decides facing in object space, which the instance transform doesn't change. Swapping
        // them culled the front faces of every single-sided mirrored instance, and rays saw their insides (black stairs,
        // roofs and floors on Zorah).
        // A translucent material's instance keeps both faces too: a ray that crosses it sees where it leaves (a shadow ray's
        // absorption runs between the two, CLodRtTraceTransmittance).
        uint flags = 0u;
        if (anyDoubleSided || anyTranslucent) {
            flags |= RTAS_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
        }
        if (!anyAlpha && !anyTranslucent) {
            flags |= RTAS_INSTANCE_FLAG_FORCE_OPAQUE;
        }
        const uint portalBit = transformIndex != CLOD_ASSEMBLY_TRANSFORM_SENTINEL ? CLOD_RT_INSTANCE_ID_PORTAL : 0u;
        desc.instanceIDAndMask = (draw & CLOD_RT_INSTANCE_ID_DRAW_MASK) | portalBit | (0xFFu << 24u);
        // Selects the hit groups of pipelines that trace this BVH: the host's choice by material. Ray queries ignore it.
        const uint hitGroupContribution = ClodHostRayHitGroupContribution(rowMaterial);
        desc.contributionAndFlags = (flags << 24u) | hitGroupContribution;
        uint blas = instanceBlas[id.x];
        if (blas != CLOD_RT_INSTANCE_BLAS_NONE && (blas & CLOD_RT_INSTANCE_BLAS_VIA_ROW) != 0u) {
            blas = instanceBlas[blas & ~CLOD_RT_INSTANCE_BLAS_VIA_ROW];
        }
        if (blas != CLOD_RT_INSTANCE_BLAS_NONE && (blas & CLOD_RT_INSTANCE_BLAS_SHARED) != 0u) {
            RWByteAddressBuffer shareTable = ResourceDescriptorHeap[CLOD_RT_SCENE_SHARE_TABLE_UAV];
            const uint owner = shareTable.Load(((blas & ~CLOD_RT_INSTANCE_BLAS_SHARED) * 16u) + 12u);
            blas = owner != 0u ? owner - 1u : 0xFFFFFFFFu;
        }
        desc.accelerationStructure = blas != 0xFFFFFFFFu ? blasAddresses[blas] : 0ull;

        // Every alpha-tested instance in the BVH asks for its test mip. Without that, foliage only secondary rays reach would
        // never get there, and baked foliage would drift back down, since rays that micromaps answer run no any-hit to ask.
        if (CLOD_RT_SCENE_OMM_ACTIVE != 0u && blas != 0xFFFFFFFFu && (rasterFlags & CLOD_RASTER_FLAG_ALPHA_TEST) != 0u) {
            counters.InterlockedAdd(CLOD_RT_COUNTER_ALPHA_INSTANCES * 4u, 1u);
            ClodHostRequestRayAlphaTestMips(rowMaterial);
        }

        // Micromaps were baked offline against one material's alpha test at its test mip (the material's identity). An
        // instance drawn with any other material, or by BLAS sharing with clusters of several, tests alpha in any-hit
        // instead, which gives the same answer. Residency doesn't matter: a known micro-triangle's state is the test
        // mip's, and any-hit decides only the unknown ones, at whatever mip has streamed in.
        if (blas != 0xFFFFFFFFu) {
            RWStructuredBuffer<uint> blasOmmKeys = ResourceDescriptorHeap[CLOD_RT_SCENE_BLAS_OMM_KEYS_UAV];
            const uint ommKey = blasOmmKeys[blas];
            if (ommKey != 0u) {
                // A row whose clusters take several materials can't name the one its micromaps were baked for.
                const bool usable = CLOD_RT_SCENE_OMM_ACTIVE != 0u && (rasterFlags & CLOD_RASTER_FLAG_ALPHA_TEST) != 0u
                    && rowMaterialCount == 1u && ommKey == ClodHostOmmIdentity(rowMaterial);
                if (!usable) {
                    desc.contributionAndFlags |= RTAS_INSTANCE_FLAG_DISABLE_OMMS << 24u;
                    counters.InterlockedAdd(CLOD_RT_COUNTER_OMM_DISABLED_INSTANCES * 4u, 1u);
                }
                else {
                    counters.InterlockedAdd(CLOD_RT_COUNTER_OMM_INSTANCES * 4u, 1u);
                }
            }
        }
    }
    if (partitioned) {
        CLodRtPtlasListRow(id.x, desc);
        return;
    }
    RWStructuredBuffer<RtasInstanceDesc> instances = ResourceDescriptorHeap[CLOD_RT_SCENE_TLAS_INSTANCES_UAV];
    instances[id.x] = desc;
}
