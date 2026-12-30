#ifndef CLOD_RAY_TRACING_CACHE_HLSLI
#define CLOD_RAY_TRACING_CACHE_HLSLI

// The ray tracing CLAS cache, kept by the GPU within the frame (CLodRayTracingSystem.h, rayTracingSceneBuild.hlsl).
//
// It is driven by the RT view's cluster list, after culling: whatever runs the list references are the scene. A run here is all
// of one group's clusters in one page: a CLodPageRun, or several in a row that differ in material slot, which a CLAS has nothing
// to do with. Its key is the page's name (its part and its entry there) and the group's number in its part (+ 1 each, so neither
// word is ever 0). An entry keeps a run's CLAS with the content stamp and the place of the page they were built from, and is
// current while the page has that stamp there. A CLAS's info has the address of its cluster, which hits decode, so CLAS of a page
// that holds something else now are never used, and a page that is loaded somewhere else has its CLAS built again.
//
// Every frame has its own table of the runs it knows (CLOD_RT_RUN_ROWS): first those with an entry, then those the list adds.
// The frame mark is the frame when the list used the run, with REQUESTED when it had no current CLAS then.
//
// A run the list needs has a CLAS that frame when the build budget and memory allow it. Either it is cached: an entry
// owns a chain of 8 KiB pages its CLAS are packed in, and CLAS ID chunks of 32; or it is transient: moved from the build
// arena into that frame's transient arena, and built again next frame if it is still needed and still doesn't fit. A
// run with neither has no CLAS this frame, and its clusters are null references, which the BLAS build ignores.
//
// Free chunks and entries wait in FIFO queues. A queue holds only free items, and an item freed in one frame can be taken
// again only once the frames that might still trace it are done. Free pages are listed anew every frame, by the same rule:
// only those of slabs that have memory and are open (the slab table), the lowest slab first, so what is kept gathers there.
//
// Who keeps the address of a CLAS: CLAS_ADDRESSES by ID, read only for runs of this frame's table whose entry is live; the
// BLASes of the frames in flight, by which time no page is given out again and no slab is released; and kept BLASes, which
// are found only by a hash over the current addresses of their CLAS and the frames these were built. So a CLAS moves by
// being built again at another place: from that frame on everything finds the new one.

#include "CLodShaders/CLod/RootConstants/clodRayTracingSetupRootConstants.h"
#include "CLodShaders/include/clodPageAccess.hlsli"

// ---- The table of runs. A row's number is its place in the frame's half.

uint CLodRtRunRowOffset(uint frame, uint row)
{
    return ((frame & 1u) * CLOD_RT_RUN_ROWS + row) * CLOD_RT_RUN_ROW_BYTES;
}

uint CLodRtRunRowHash(uint2 run)
{
    uint key = run.x * 0x9E3779B1u ^ run.y;
    key ^= key >> 16u;
    key *= 0x85EBCA6Bu;
    key ^= key >> 13u;
    key *= 0xC2B2AE35u;
    return (key ^ (key >> 16u)) & (CLOD_RT_RUN_ROWS - 1u);
}

// The run's row, or INVALID when the frame doesn't know it. key: the page's name + 1 and the group + 1.
uint CLodRtFindRunRow(RWByteAddressBuffer rows, uint frame, uint2 key)
{
    uint row = CLodRtRunRowHash(key);
    [loop]
    for (uint probe = 0u; probe < CLOD_RT_RUN_ROW_PROBES; ++probe) {
        const uint2 found = rows.Load2(CLodRtRunRowOffset(frame, row));
        if (all(found == key)) return row;
        if (found.x == 0u) return CLOD_RT_CACHE_INVALID;
        row = (row + 1u) & (CLOD_RT_RUN_ROWS - 1u);
    }
    return CLOD_RT_CACHE_INVALID;
}

// The same, taking a free row for a run the frame doesn't know. INVALID when its probes are all taken.
uint CLodRtClaimRunRow(RWByteAddressBuffer rows, uint frame, uint2 key)
{
    const uint64_t wanted = uint64_t(key.x) | (uint64_t(key.y) << 32u);
    uint row = CLodRtRunRowHash(key);
    [loop]
    for (uint probe = 0u; probe < CLOD_RT_RUN_ROW_PROBES; ++probe) {
        const uint offset = CLodRtRunRowOffset(frame, row);
        const uint2 seen = rows.Load2(offset);
        if (all(seen == key)) return row;
        if (any(seen == 0u)) { // Free, or another thread's key of which this one saw half. A key once written stays.
            uint64_t found = 0ull;
            rows.InterlockedCompareExchange64(offset, 0ull, wanted, found);
            if (found == 0ull || found == wanted) return row;
        }
        row = (row + 1u) & (CLOD_RT_RUN_ROWS - 1u);
    }
    return CLOD_RT_CACHE_INVALID;
}

// The entry a row names, if it still holds the row's run.
bool CLodRtRowEntry(RWByteAddressBuffer entries, uint entryPlusOne, uint2 key, out uint entry)
{
    entry = entryPlusOne - 1u;
    const uint base = entry * CLOD_RT_CACHE_ENTRY_BYTES;
    return entryPlusOne != 0u && entries.Load(base) == key.x && entries.Load(base + CLOD_RT_CACHE_ENTRY_GROUP_OFFSET) == key.y;
}

// A cluster's CLAS ID within an entry: its chunk's, plus its place in the chunk.
uint CLodRtCacheEntryId(RWByteAddressBuffer entries, uint entry, uint ordinal)
{
    const uint chunk = entries.Load(entry * CLOD_RT_CACHE_ENTRY_BYTES + CLOD_RT_CACHE_ENTRY_CHUNKS_OFFSET + (ordinal / CLOD_RT_CACHE_CHUNK_IDS) * 4u);
    return chunk * CLOD_RT_CACHE_CHUNK_IDS + (ordinal % CLOD_RT_CACHE_CHUNK_IDS);
}

// The CLAS ID of a listed cluster: the transient one if its run was built for this frame only, else its entry's when
// that is current. INVALID when the run has no CLAS this frame. builtFrame: when the entry's CLAS were placed, 0 for transient
// ones (frames start above it), which the next frame can't use.
uint CLodRtCacheFindSlot(RWByteAddressBuffer rows, RWByteAddressBuffer entries, uint frame, uint row, uint localMeshlet, out uint builtFrame)
{
    builtFrame = 0u;
    if (row == CLOD_RT_CACHE_INVALID) return CLOD_RT_CACHE_INVALID;
    const uint offset = CLodRtRunRowOffset(frame, row);
    const uint3 state = rows.Load3(offset + CLOD_RT_RUN_ROW_MARK_OFFSET); // mark, transient, clusters
    const uint ordinal = localMeshlet - (state.z & 0xFFFFu);
    if (ordinal >= (state.z >> 16u)) return CLOD_RT_CACHE_INVALID;
    if (state.y != 0u) {
        return (state.y & CLOD_RT_TRANSIENT_DIRECT) != 0u ? (state.y & ~CLOD_RT_TRANSIENT_DIRECT) + ordinal
            : CLodRtCacheEntryId(entries, state.y - 1u, ordinal);
    }
    const uint3 run = rows.Load3(offset); // key, entry + 1
    uint entry = 0u;
    if (state.x != frame || !CLodRtRowEntry(entries, run.z, run.xy, entry)) return CLOD_RT_CACHE_INVALID;
    builtFrame = entries.Load(entry * CLOD_RT_CACHE_ENTRY_BYTES + CLOD_RT_CACHE_ENTRY_BUILT_OFFSET);
    return CLodRtCacheEntryId(entries, entry, ordinal);
}

#endif // CLOD_RAY_TRACING_CACHE_HLSLI
