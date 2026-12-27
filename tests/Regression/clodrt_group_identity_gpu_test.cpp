// Two things the ray tracing view must tell apart.
//   CLAS reuse: CLodRtGroupPages (clodRayTracingGroups.hlsli) validates cached CLAS. A group that took another group's
//   index and pages must not match what the other left in the cache.
//   Visibility records: CLOD_RT_VIS_KEY (clodRayTracingSetupRootConstants.h) must differ for every (draw, transform, CLAS ID)
//   the system can make, and never be the hash table's empty 0.
// The first compiles the function's own text, cut from the production file, over a group table and a page map. WARP with
// BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime directory (dxcompiler.dll).
// Returns 0 pass, 1 bug, 2 broken control or setup.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <vector>

#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;

constexpr char kResources[] = R"(
struct GroupPageMapEntry { uint slabDescriptorIndex; uint slabByteOffset; };
GroupPageMapEntry CLodLoadPageMapEntry(uint index)
{
    StructuredBuffer<uint2> pages = ResourceDescriptorHeap[4];
    const uint2 page = pages[index];
    GroupPageMapEntry entry = { page.x, page.y };
    return entry;
}
)";

constexpr char kSegments[] = R"(
ClusterLODGroupSegment CLodLoadGroupSegment(CLodGpuGroup group, uint segment)
{
    StructuredBuffer<ClusterLODGroupSegment> segments = ResourceDescriptorHeap[2];
    return segments[group.firstSegment + segment];
}
)";

constexpr char kEntry[] = R"(
[numthreads(1, 1, 1)]
void CSMain()
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[7];
    StructuredBuffer<CLodGpuGroup> groups = ResourceDescriptorHeap[0];
    uint count, stride;
    groups.GetDimensions(count, stride);
    for (uint g = 0u; g < count; ++g)
    {
        uint slab, offset, signature;
        const bool found = CLodRtGroupPages(groups[g], slab, offset, signature);
        results[g * 4u + 0u] = found ? 1u : 0u;
        results[g * 4u + 1u] = slab;
        results[g * 4u + 2u] = offset;
        results[g * 4u + 3u] = signature;
    }
}
)";

constexpr uint32_t kGroupWords = 20; // CLodGpuGroup, clodStructs.hlsli
constexpr uint32_t kSegmentWords = 4;

std::vector<uint32_t> Group(float x, float radius, float error, uint32_t clusters, uint32_t firstSegment, uint32_t segments) {
	std::vector<uint32_t> g(kGroupWords);
	g[0] = std::bit_cast<uint32_t>(x);
	g[3] = std::bit_cast<uint32_t>(radius);
	g[4] = std::bit_cast<uint32_t>(error);
	g[6] = clusters;
	g[10] = firstSegment;
	g[11] = segments;
	return g;
}

int Placement() {
	std::string structs = ReadText(CLOD_STRUCTS);
	std::erase(structs, '\r');
	const std::string segment = vsm_review::Block(structs, "struct ClusterLODGroupSegment");
	// Rows of the segment table below: refinedGroup, first meshlet, meshlet count, page.
	const size_t refined = segment.find("refinedGroup"), count = segment.find("meshletCount"), page = segment.find("pageIndex");
	limits_test::Require(refined != std::string::npos && refined < count && count < page, "ClusterLODGroupSegment changed its layout");
	const std::string kernel = kResources + vsm_review::Block(structs, "struct ClodBounds") + segment + vsm_review::Block(structs, "struct CLodGpuGroup") + kSegments +
		vsm_review::Block(ReadText(CLOD_RT_GROUPS), "bool CLodRtGroupPages(") + kEntry;

	std::vector<uint32_t> groups;
	const auto add = [&](const std::vector<uint32_t>& g) { groups.insert(groups.end(), g.begin(), g.end()); };
	add(Group(1.0f, 2.0f, 0.5f, 64u, 0u, 2u)); // The group the CLAS were built from.
	add(Group(1.0f, 2.0f, 0.5f, 64u, 2u, 2u)); // Itself with its segments moved: still current.
	add(Group(1.0f, 2.0f, 0.5f, 64u, 4u, 2u)); // Itself with its second page elsewhere.
	add(Group(3.0f, 2.0f, 0.5f, 64u, 0u, 2u)); // Other groups in the same pages.
	add(Group(1.0f, 2.0f, 0.25f, 64u, 0u, 2u));
	add(Group(1.0f, 2.0f, 0.5f, 63u, 0u, 2u));
	const uint32_t groupCount = static_cast<uint32_t>(groups.size()) / kGroupWords;
	const std::vector<uint32_t> segments = {
		7u, 0u, 32u, 0u, 8u, 32u, 32u, 1u,
		7u, 0u, 32u, 0u, 8u, 32u, 32u, 1u,
		7u, 0u, 32u, 0u, 8u, 32u, 32u, 2u,
	};
	const std::vector<uint32_t> pages = { 11u, 0u, 11u, 65536u, 12u, 65536u };

	Gpu gpu;
	gpu.MakeWords(0, static_cast<uint32_t>(groups.size()), kGroupWords);
	gpu.MakeWords(1, static_cast<uint32_t>(segments.size()), kSegmentWords);
	gpu.MakeWords(2, static_cast<uint32_t>(pages.size()), 2u);
	gpu.MakeWords(3, groupCount * 4u);
	gpu.Write(0, groups);
	gpu.Write(1, segments);
	gpu.Write(2, pages);
	const auto pipeline = gpu.Compile("clodrt_group_identity", "CSMain", kernel, {});
	gpu.Run(pipeline.Get(), {}, { 1u, 1u, 1u });
	const auto r = gpu.Read(3);

	for (uint32_t g = 0; g < groupCount; ++g) {
		if (r[g * 4] != 1u || r[g * 4 + 1] != 11u || r[g * 4 + 2] != 0u) {
			std::printf("CONTROL broken: group %u found %u at slab %u offset %u\n", g, r[g * 4], r[g * 4 + 1], r[g * 4 + 2]);
			return 2;
		}
	}
	int bugs = 0;
	if (r[7] != r[3]) std::printf("BUG: moving a group's segments made its CLAS stale\n"), ++bugs;
	if (r[11] == r[3]) std::printf("BUG: a page moved and the CLAS still count as current\n"), ++bugs;
	for (uint32_t g = 3; g < groupCount; ++g) {
		if (r[g * 4 + 3] == r[3]) std::printf("BUG: group %u in the same pages gets the first group's CLAS\n", g), ++bugs;
	}
	return bugs != 0 ? 1 : 0;
}

int Keys() {
	const uint64_t draws[] = { 0u, 1u, 1u << 20u, (1u << CLOD_RT_VIS_KEY_DRAW_BITS) - 1u };
	const uint32_t transforms[] = { 0u, 1u, 1u << 20u, 0xFFFFFFFFu };
	// The last IDs: the cache's 2^21, and the transient arenas after them.
	const uint32_t slots[] = { 0u, 1u, 1u << 19u, 1u << 20u, (1u << 20u) + 1u, (1u << 21u) - 1u, 1u << 21u, (1u << CLOD_RT_VIS_KEY_SLOT_BITS) - 2u };
	std::set<uint64_t> keys;
	for (const uint64_t draw : draws) {
		for (const uint32_t transform : transforms) {
			for (const uint32_t slot : slots) {
				const uint64_t key = CLOD_RT_VIS_KEY(draw, transform, slot);
				if (key == 0u || !keys.insert(key).second) {
					std::printf("BUG: draw %llu, transform %u, CLAS %u has no key of its own\n", static_cast<unsigned long long>(draw), transform, slot);
					return 1;
				}
			}
		}
	}
	return 0;
}

} // namespace

int main() {
	try {
		const int keys = Keys();
		const int placement = Placement();
		if (placement == 2) return 2;
		if (keys != 0 || placement != 0) return 1;
		std::printf("ok\n");
		return 0;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
