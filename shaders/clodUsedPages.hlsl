// Tells the CPU which pages of the pool the GPU uses: only what changed, so that what stays in use costs the CPU nothing. Culling sets a bit
// for each group that a cut wants (CLodMarkGroupTouched), and the walk over pages one for each page (CLodMarkPageUsed); here the groups
// become their pages. CLodUseReportReader reads the report.
//
// Three dispatches, one after the other:
//   Begin     the report's header, and this frame's map to the marked pages
//   Collect   a bit in this frame's map for the page of each marked group, where it has one
//   Report    a page that the CPU does not know as used is reported at once; one that no frame of an epoch used, at the epoch's end
//
// What does not fit in a report stays as it was in the map of what the CPU knows, so the next report has it.

#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"
#include "CLodShaders/include/clodPageAccess.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodPartPages.hlsli"
#include "CLodShaders/CLod/RootConstants/clodUsedPagesRootConstants.h"

#define CLOD_USED_PAGES_THREADS 64

uint UseMapWord(uint map, uint word)
{
    return CLOD_USE_STATE_HEADER_WORDS + map * CLOD_USE_MAP_WORDS + word;
}

[numthreads(CLOD_USED_PAGES_THREADS, 1, 1)]
void BeginCSMain(uint3 thread : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> state = ResourceDescriptorHeap[CLOD_USED_PAGES_STATE_DESCRIPTOR_INDEX];
    if (thread.x < CLOD_USE_MAP_WORDS)
    {
        StructuredBuffer<uint> marked = ResourceDescriptorHeap[CLOD_USED_PAGES_GROUPS_DESCRIPTOR_INDEX];
        state[UseMapWord(CLOD_USE_MAP_NOW, thread.x)] = marked[CLOD_USED_PAGE_BITS_FIRST_WORD + thread.x];
    }
    if (thread.x != 0u)
    {
        return;
    }
    RWStructuredBuffer<uint> report = ResourceDescriptorHeap[CLOD_USED_PAGES_REPORT_DESCRIPTOR_INDEX];
    const uint wanted = CLodUseReportRestart();
    const bool restart = state[CLOD_USE_STATE_RESTART] != wanted;
    const uint sequence = restart ? 1u : state[CLOD_USE_STATE_SEQUENCE] + 1u;
    uint epochFrame = restart ? 1u : state[CLOD_USE_STATE_EPOCH_FRAME] + 1u;
    const bool epochEnds = epochFrame >= CLOD_USE_EPOCH_FRAMES;
    epochFrame = epochEnds ? 0u : epochFrame;
    state[CLOD_USE_STATE_RESTART] = wanted;
    state[CLOD_USE_STATE_SEQUENCE] = sequence;
    state[CLOD_USE_STATE_EPOCH_FRAME] = epochFrame;
    state[CLOD_USE_STATE_FLAGS] = (restart ? CLOD_USE_FLAG_RESTART : 0u) | (epochEnds ? CLOD_USE_FLAG_EPOCH_ENDS : 0u);
    report[CLOD_USE_REPORT_COUNT] = 0u;
    report[CLOD_USE_REPORT_SEQUENCE] = sequence;
    report[CLOD_USE_REPORT_RESTART] = wanted;
    report[3] = 0u;
}

[numthreads(CLOD_USED_PAGES_THREADS, 1, 1)]
void CollectCSMain(uint3 thread : SV_DispatchThreadID)
{
    const uint groupCount = CLodStreamedGroupCount();
    if (thread.x >= (groupCount + 31u) / 32u)
    {
        return;
    }
    StructuredBuffer<uint> marked = ResourceDescriptorHeap[CLOD_USED_PAGES_GROUPS_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> state = ResourceDescriptorHeap[CLOD_USED_PAGES_STATE_DESCRIPTOR_INDEX];
    const uint bits = marked[thread.x];
    if (bits == 0u)
    {
        return;
    }
    uint lastPart = 0xffffffffu, lastEntry = 0u;
    [loop]
    for (uint bit = 0u; bit < 32u; ++bit)
    {
        const uint groupIndex = thread.x * 32u + bit;
        if ((bits & (1u << bit)) == 0u || groupIndex >= groupCount)
        {
            continue;
        }
        const CLodGpuGroup group = CLodLoadGroup(groupIndex);
        // A group's neighbours are mostly in its page.
        if (group.pageCount == 0u || (group.partIndex == lastPart && CLodGroupEntry(group) == lastEntry))
        {
            continue;
        }
        lastPart = group.partIndex;
        lastEntry = CLodGroupEntry(group);
        const uint address = CLodFindPage(group.partIndex, lastEntry);
        if (address != CLOD_PAGE_NONE)
        {
            InterlockedOr(state[UseMapWord(CLOD_USE_MAP_NOW, address >> 5u)], 1u << (address & 31u));
        }
    }
}

[numthreads(CLOD_USED_PAGES_THREADS, 1, 1)]
void ReportCSMain(uint3 thread : SV_DispatchThreadID)
{
    if (thread.x >= CLOD_USE_MAP_WORDS)
    {
        return;
    }
    RWStructuredBuffer<uint> state = ResourceDescriptorHeap[CLOD_USED_PAGES_STATE_DESCRIPTOR_INDEX];
    const uint flags = state[CLOD_USE_STATE_FLAGS];
    const bool restart = (flags & CLOD_USE_FLAG_RESTART) != 0u;
    const bool epochEnds = (flags & CLOD_USE_FLAG_EPOCH_ENDS) != 0u;
    const uint now = state[UseMapWord(CLOD_USE_MAP_NOW, thread.x)];
    const uint knownBefore = restart ? 0u : state[UseMapWord(CLOD_USE_MAP_REPORTED, thread.x)];
    const uint epochBefore = restart ? 0u : state[UseMapWord(CLOD_USE_MAP_EPOCH, thread.x)];
    const uint epoch = epochBefore | now;
    const uint started = now & ~knownBefore;
    const uint ended = epochEnds ? knownBefore & ~epoch : 0u;
    uint known = knownBefore;
    const uint changes = countbits(started | ended);
    if (changes != 0u)
    {
        RWStructuredBuffer<uint> report = ResourceDescriptorHeap[CLOD_USED_PAGES_REPORT_DESCRIPTOR_INDEX];
        uint place = 0u;
        InterlockedAdd(report[CLOD_USE_REPORT_COUNT], changes, place);
        [loop]
        for (uint bit = 0u; bit < 32u; ++bit)
        {
            const uint mask = 1u << bit;
            if (((started | ended) & mask) == 0u)
            {
                continue;
            }
            if (place < CLOD_USE_REPORT_CAPACITY)
            {
                report[CLOD_USE_REPORT_HEADER_WORDS + place] = (thread.x * 32u + bit) | ((started & mask) != 0u ? CLOD_USE_REPORT_STARTED : 0u);
                known ^= mask;
            }
            ++place;
        }
    }
    if (known != knownBefore || restart)
    {
        state[UseMapWord(CLOD_USE_MAP_REPORTED, thread.x)] = known;
    }
    const uint epochAfter = epochEnds ? 0u : epoch;
    if (epochAfter != epochBefore || restart)
    {
        state[UseMapWord(CLOD_USE_MAP_EPOCH, thread.x)] = epochAfter;
    }
}
