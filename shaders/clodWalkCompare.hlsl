// Compares the cluster lists of two walks over the same frame (ORGCLOD_WALK, CLodWalkComparison.h). The first walk's lists are added up in a
// table by the hash of each entry, the second's are taken off, and what is left over is in one list alone. The order does not matter.
//
//   Hash     one list of one walk
//   Diff     the slots that are left over, with a cluster of either side that fell there
//   Finish   counts the run
//
// An entry is its cluster and what the walk found it with: view, draw, page, cluster, shadow blocks, material, and the content of its
// transform, which the two walks name differently. Its group is left out: the walk over pages does not have it.

#include "ORGModuleServices/Modules/orgModuleAbi.hlsli"
#include "CLodShaders/include/clodScene.hlsli"
#include "CLodShaders/include/clodPartAccess.hlsli"
#include "CLodShaders/include/clodPartPages.hlsli"
#include "CLodShaders/include/visibleClusterPacking.hlsli"
#include "ORGModuleServices/Modules/orgDispatch.hlsli"
#include "CLodShaders/CLod/RootConstants/clodWalkCompareRootConstants.h"

uint Mix(uint hash, uint word)
{
    hash ^= word * 0xCC9E2D51u;
    hash = ((hash << 13u) | (hash >> 19u)) * 0x1B873593u + 0xE6546B64u;
    return hash ^ (hash >> 16u);
}

uint TransformHash(uint name)
{
    if (name == CLOD_ASSEMBLY_TRANSFORM_SENTINEL)
    {
        return 1u;
    }
    const ClusterLODAssemblyTransform transform = CLodLoadAssemblyTransform(name);
    uint hash = 2u;
    for (uint i = 0u; i < 4u; ++i)
    {
        hash = Mix(Mix(Mix(hash, asuint(transform.row0[i])), asuint(transform.row1[i])), asuint(transform.row2[i]));
    }
    return Mix(hash, CLodLoadAssemblyPlacement(name).boneRemapCount);
}

[numthreads(64, 1, 1)]
void HashCSMain(uint3 thread : SV_DispatchThreadID)
{
    const uint index = OrgDispatchLinearThread(thread.xy, 64u);
    RWStructuredBuffer<uint> counter = ResourceDescriptorHeap[CLOD_WALK_COMPARE_COUNTER_DESCRIPTOR_INDEX];
    uint base = 0u;
    if (CLOD_WALK_COMPARE_BASE_COUNTER_DESCRIPTOR_INDEX != 0u)
    {
        StructuredBuffer<uint> baseCounter = ResourceDescriptorHeap[CLOD_WALK_COMPARE_BASE_COUNTER_DESCRIPTOR_INDEX];
        base = baseCounter[0];
    }
    if (index >= counter[0] || base + index >= CLOD_WALK_COMPARE_CAPACITY)
    {
        return;
    }
    uint kind = CLOD_WALK_COMPARE_KIND;
    const uint entry = kind == CLOD_WALK_COMPARE_KIND_SOFTWARE ? CLOD_WALK_COMPARE_CAPACITY - 1u - (base + index) : base + index;

    RWByteAddressBuffer clusters = ResourceDescriptorHeap[CLOD_WALK_COMPARE_CLUSTERS_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint2> sideBand = ResourceDescriptorHeap[CLOD_WALK_COMPARE_SIDE_BAND_DESCRIPTOR_INDEX];
    const uint4 packed = CLodLoadVisibleClusterPackedRW(clusters, entry);
    const uint2 transformAndMaterial = sideBand[entry];
    if ((packed.w & CLOD_PACKED_VISIBLE_CLUSTER_VOXEL_FLAG) != 0u && kind == CLOD_WALK_COMPARE_KIND_HARDWARE)
    {
        kind = CLOD_WALK_COMPARE_KIND_VOXEL;
    }
    const uint page = CLodVisibleClusterPage(packed);
    const uint cluster = CLodVisibleClusterLocalMeshletIndex(packed);
    const uint transform = TransformHash(transformAndMaterial.x);
    uint hash = Mix(Mix(Mix(kind, packed.x), page), cluster);
    hash = Mix(Mix(Mix(hash, packed.w), transform), transformAndMaterial.y);

    RWStructuredBuffer<uint> table = ResourceDescriptorHeap[CLOD_WALK_COMPARE_TABLE_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint4> samples = ResourceDescriptorHeap[CLOD_WALK_COMPARE_SAMPLES_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> result = ResourceDescriptorHeap[CLOD_WALK_COMPARE_RESULT_DESCRIPTOR_INDEX];
    const uint slot = hash & (CLOD_WALK_COMPARE_SLOTS - 1u);
    const uint value = 1u + (hash >> 20u);
    const bool second = CLOD_WALK_COMPARE_SIDE != 0u;
    InterlockedAdd(table[slot], second ? 0u - value : value);
    samples[slot * 2u + (second ? 1u : 0u)] =
        uint4(packed.x, page | (kind << 28u), cluster | (transformAndMaterial.y << 14u), transformAndMaterial.x);
    InterlockedAdd(result[CLOD_WALK_COMPARE_RESULT_COUNTS + kind * 2u + (second ? 1u : 0u)], 1u);
}

[numthreads(64, 1, 1)]
void DiffCSMain(uint3 thread : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> table = ResourceDescriptorHeap[CLOD_WALK_COMPARE_TABLE_DESCRIPTOR_INDEX];
    if (thread.x >= CLOD_WALK_COMPARE_SLOTS || table[thread.x] == 0u)
    {
        return;
    }
    RWStructuredBuffer<uint4> samples = ResourceDescriptorHeap[CLOD_WALK_COMPARE_SAMPLES_DESCRIPTOR_INDEX];
    RWStructuredBuffer<uint> result = ResourceDescriptorHeap[CLOD_WALK_COMPARE_RESULT_DESCRIPTOR_INDEX];
    InterlockedAdd(result[CLOD_WALK_COMPARE_RESULT_DIFFERENT_SLOTS], 1u);
    InterlockedAdd(result[CLOD_WALK_COMPARE_RESULT_SLOTS_THIS_RUN], 1u);
    uint detail = 0u;
    InterlockedAdd(result[CLOD_WALK_COMPARE_RESULT_DETAILS], 1u, detail);
    const uint first = CLOD_WALK_COMPARE_RESULT_FIRST_DETAIL + detail % CLOD_WALK_COMPARE_MAX_DETAILS * CLOD_WALK_COMPARE_DETAIL_WORDS;
    result[first] = result[CLOD_WALK_COMPARE_RESULT_RUNS];
    result[first + 1u] = table[thread.x];
    const uint4 left = samples[thread.x * 2u];
    const uint4 right = samples[thread.x * 2u + 1u];
    for (uint i = 0u; i < 4u; ++i)
    {
        result[first + 2u + i] = left[i];
        result[first + 6u + i] = right[i];
    }
    // The part of the draw on the side that is left over, and where its root page is.
    const uint4 odd = int(table[thread.x]) > 0 ? left : right;
    const uint part = ClodLoadMeshMetadataIndex(ClodHostLoadDrawRecord(odd.x >> 10u));
    result[first + 10u] = part;
    result[first + 11u] = CLodEnterPart(part, CLodLoadMeshMetadata(part).rootPageSlot);
}

[numthreads(1, 1, 1)]
void FinishCSMain()
{
    RWStructuredBuffer<uint> result = ResourceDescriptorHeap[CLOD_WALK_COMPARE_RESULT_DESCRIPTOR_INDEX];
    result[CLOD_WALK_COMPARE_RESULT_RUNS] += 1u;
    result[CLOD_WALK_COMPARE_RESULT_DIFFERENT_RUNS] += result[CLOD_WALK_COMPARE_RESULT_SLOTS_THIS_RUN] != 0u ? 1u : 0u;
    result[CLOD_WALK_COMPARE_RESULT_SLOTS_THIS_RUN] = 0u;
}
