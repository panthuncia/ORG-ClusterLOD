// Page directories written in place while shaders read them (docs of the host: clod-unified-parts-plan.md 3.1). Frames are recorded one after
// the other into one list: what the streaming uploads write, then a lookup of every page of every part (CLodFindPage), then the three
// dispatches that report the pages in use (clodUsedPages.hlsl). Each frame must see the directories as they were left before it: pages that
// came, went, moved, or that another part has now, and a part's row that still names a page of another part or a page of zeros. A walk from
// each part's top goes through its hierarchy pages, asks for the targets of links, and enters other parts by their reference rows
// (clodPartPages.hlsli): it must visit exactly the nodes whose pages are in, and find missing exactly what is. The reports, applied in
// order, must say what the frames used. The shaders are the production files' own text. The last lines time the walk with directory names
// and with a full lookup for every page. WARP with BR_GPU_TESTS_WARP=1. Runs from the renderer's runtime directory (dxcompiler.dll).
// Returns 0 pass, 1 bug, 2 broken setup.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <ORGClusterLOD/Generated/CLodPageLayout.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>
#include <ORGClusterLOD/RootConstants/clodUsedPagesRootConstants.h>

#include "limits_args_kernel.h"
#include "vsm6_shader_text.h"

namespace {

using limits_test::Gpu;
using limits_test::ReadText;
using namespace org::clod;
using vsm_review::Block;

constexpr uint32_t kParts = 24u, kMaxEntries = 60u, kQueryEntries = 64u, kQueryParts = kParts + 2u, kQueries = kQueryParts * kQueryEntries;
constexpr uint32_t kFrames = 200u, kPagesPerBuffer = 512u, kPageWords = 1024u, kBuffers = 2u, kUnloadable = 0x80000000u;
constexpr uint32_t kPartWords = sizeof(org::clod::CLodMeshMetadata) / 4u, kGroupWords = sizeof(org::clod::CLodGpuGroup) / 4u;
constexpr uint32_t kReportWords = CLOD_USE_REPORT_HEADER_WORDS + kPagesPerBuffer * kBuffers; // that the test keeps: no report can say more
constexpr uint32_t kRestart = 0x6C0D5E01u;
constexpr uint32_t kOuter = 12u; // parts 1 to 11 have portals into part 0 and those from 12 on
constexpr uint32_t kWalkWords = 4u, kWalkSteps = 4096u, kWalkStack = 96u;
// Of a page here, in bytes: nodes from 128 on, then these. The references are right in front of the directory.
constexpr uint32_t kInstanceAt = 448u, kPortalAt = 512u, kDirectoryFrom = 768u, kLinksAt = 3584u;

// The pool's buffers come first: their views are next to each other, two apart.
enum Buffers : uint32_t { Pool0, Pool1, Parts, RootPages, Groups, Runtime, Marks, State, Report, Results, Reports, Walks, BufferCount };

std::string Source() {
	const auto file = [](const char* name) {
		std::string text = ReadText((std::string(CLOD_SHADERS) + name).c_str());
		for (size_t at = text.find("#include"); at != std::string::npos; at = text.find("#include", at)) text.erase(at, text.find('\n', at) - at);
		return text;
	};
	std::string text = R"(
#define ResourceDescriptorIndex(name) (name)
namespace CLod
{
    static const uint MeshMetadata = 4u, RootPages = 6u, Groups = 8u, StreamingRuntimeState = 10u;
}
)";
	text += file("include/generated/clodPageLayout.hlsli");
	const std::string address = file("include/clodPageAddress.hlsli");
	text += limits_test::Between(address, "static const uint CLOD_PAGE_ADDRESS_BITS", "// The pool buffer's");
	text += Block(address, "struct CLodPagePlace") + Block(address, "uint CLodPageBufferIndex(") + Block(address, "uint CLodPageByteOffset(");
	text += "uint CLodPageDescriptorIndex(uint pageAddress) { return 2u * CLodPageBufferIndex(pageAddress); }\n";
	text += Block(address, "CLodPagePlace CLodPagePlaceOf(");
	text += file("include/clodStructs.hlsli");
	const std::string page = file("include/clodPageAccess.hlsli"), part = file("include/clodPartAccess.hlsli");
	text += limits_test::Between(page, "static const uint CLOD_PART_PAGE_HEADER_OFFSET", "\n") + "\n" + Block(page, "CLodPartPageHeader CLodLoadPartPageHeader(");
	for (const char* function : { "CLodGpuGroup CLodLoadGroup(", "uint CLodStreamedGroupCount(", "uint CLodUseReportRestart(", "uint CLodGroupEntry(", "uint CLodFindPage(" })
		text += Block(part, function);
	text += file("include/clodPartPages.hlsli");
	text += ReadText((std::string(CLOD_SHADERS) + "../include/ORGClusterLOD/RootConstants/clodUsedPagesRootConstants.h").c_str()) + file("clodUsedPages.hlsl");
	text += R"(
[numthreads(64, 1, 1)]
void FindCSMain(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> results = ResourceDescriptorHeap[RESULTS];
    results[UintRootConstant3 * QUERIES + id.x] = CLodFindPage(id.x / QUERY_ENTRIES, id.x % QUERY_ENTRIES);
}

uint Mix(uint a, uint b)
{
    uint h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u);
    h = (h ^ (h >> 15u)) * 0x85EBCA77u;
    return h ^ (h >> 13u);
}

uint PageOf(uint directory, uint owner, uint entry)
{
#ifdef FullWalkCSMain
    return CLodFindPage(owner, entry);
#else
    return CLodPageInPart(directory, entry);
#endif
}

#ifdef FullWalkCSMain
#undef FullWalkCSMain
#define WalkCSMain CSMain
#endif
[numthreads(64, 1, 1)]
void WalkCSMain(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint4> walks = ResourceDescriptorHeap[WALKS];
    StructuredBuffer<CLodMeshMetadata> parts = ResourceDescriptorHeap[CLod::MeshMetadata];
    const uint part = id.x % PARTS;
    uint stack[WALK_STACK];
    uint top = 0u;
    uint4 result = 0u; // nodes, their names, those with all targets in, what is missing; all ones: something that cannot be
    const uint first = CLodEnterPart(part, parts[part].rootPageSlot);
    if (first != CLOD_DIRECTORY_NONE)
    {
        const CLodPagePlace place = CLodPagePlaceOf(first);
        const uint count = CLodLoadPartPageHeader(place.slabDescriptorIndex, place.slabByteOffset).nodeCount;
        for (uint n = 0u; n < min(count, 8u); ++n)
        {
            stack[top++] = CLodNodeName(first, CLOD_PAGE_FIRST_NODE_BLOCK + n);
        }
    }
    bool impossible = false;
    [loop]
    for (uint step = 0u; step < WALK_STEPS && top > 0u; ++step)
    {
        const uint name = stack[--top];
        const uint page = name & CLOD_PAGE_ADDRESS_MASK;
        const CLodPagePlace place = CLodPagePlaceOf(page);
        const CLodPartPageHeader header = CLodLoadPartPageHeader(place.slabDescriptorIndex, place.slabByteOffset);
        const CLodPageNode node = CLodLoadPageNode(name);
        impossible = impossible || (name >> CLOD_PAGE_ADDRESS_BITS) - CLOD_PAGE_FIRST_NODE_BLOCK >= header.nodeCount;
        const uint directory = CLodEnterPageOwner(page, header);
        const uint identity = Mix(Mix(header.owner, header.entry), node.group);
        result.x += 1u;
        result.y += identity;
        const uint kind = CLodPageNodeKind(node);
        if (kind == CLOD_PAGE_NODE_INTERNAL)
        {
            const uint entry = (node.target >> 9u) & 0x7FFFu;
            const uint target = PageOf(directory, header.owner, entry);
            if (target == CLOD_PAGE_NONE)
            {
                result.w += Mix(header.owner, entry);
                continue;
            }
            for (uint child = 0u; child < CLodPageNodeChildCount(node); ++child)
            {
                if (top >= WALK_STACK) { impossible = true; break; }
                stack[top++] = CLodNodeName(target, (node.target & 0x1FFu) + child);
            }
        }
        else if (kind == CLOD_PAGE_NODE_PORTAL)
        {
            ByteAddressBuffer slab = ResourceDescriptorHeap[NonUniformResourceIndex(place.slabDescriptorIndex)];
            const CLodPortalRecord portal = CLodPortalRecord_Load(slab, place.slabByteOffset + header.portalsOffset * CLOD_PAGE_SECTION_UNIT + node.target * CLOD_PORTAL_STRIDE);
            const CLodPartInstanceRecord instance = CLodPartInstanceRecord_Load(slab,
                place.slabByteOffset + header.instancesOffset * CLOD_PAGE_SECTION_UNIT + portal.instance * CLOD_PART_INSTANCE_STRIDE);
            const uint reference = CLodPartInstancePart(instance);
            const uint target = CLodPageInPart(CLodEnterReference(directory, reference), CLodPortalNodeEntry(portal));
            if (target == CLOD_PAGE_NONE)
            {
                result.w += Mix(CLodLoadPartReference(directory, reference).part, CLodPortalNodeEntry(portal));
            }
            else if (top >= WALK_STACK)
            {
                impossible = true;
            }
            else
            {
                stack[top++] = CLodNodeName(target, CLodPortalNodeBlock(portal));
            }
        }
        else
        {
            const uint link = CLodPageNodeRefinedLink(node);
            const uint targets = 1u + ((link >> 10u) & 0xFu);
            bool usable = true;
            for (uint t = 0u; t < targets; ++t)
            {
                const uint word = CLodLoadLinkTargetWord(page, header.linksOffset, (link & 0x3FFu) - 1u, t);
                const uint reference = CLodLinkWordPart(word);
                const uint owner = reference == 0u ? header.owner : CLodLoadPartReference(directory, reference).part;
                if (PageOf(CLodEnterReference(directory, reference), owner, CLodLinkWordEntry(word)) == CLOD_PAGE_NONE)
                {
                    usable = false;
                    result.w += Mix(owner, CLodLinkWordEntry(word));
                }
            }
            result.z += usable ? identity : 0u;
        }
    }
    walks[UintRootConstant3 * PARTS + part] = impossible || top > 0u ? 0xFFFFFFFFu : result;
}
)";
	return "#define RESULTS " + std::to_string(Gpu::Uav(Results)) + "\n#define QUERIES " + std::to_string(kQueries) + "u\n#define QUERY_ENTRIES " +
		std::to_string(kQueryEntries) + "u\n#define WALKS " + std::to_string(Gpu::Uav(Walks)) + "\n#define PARTS " + std::to_string(kParts) + "u\n#define WALK_STACK " +
		std::to_string(kWalkStack) + "u\n#define WALK_STEPS " + std::to_string(kWalkSteps) + "u\n" + text;
}

uint32_t Mix(uint32_t a, uint32_t b) {
	uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u);
	h = (h ^ (h >> 15u)) * 0x85EBCA77u;
	return h ^ (h >> 13u);
}

uint32_t Address(uint32_t place) { return (place / kPagesPerBuffer) << 18u | (place % kPagesPerBuffer); }

struct Part {
	uint32_t entries = 0;
	uint32_t directory = 0;             // its byte offset in the root page
	std::vector<uint32_t> places;       // of each entry, 0: not in
	std::vector<bool> unloadable;
	std::vector<std::vector<uint32_t>> children;                        // of each entry's page: the entries that its nodes lead to
	std::vector<std::vector<std::pair<uint32_t, uint32_t>>> targets;    // of its leaf's link: part reference, entry
	std::vector<uint32_t> portal;                                       // the reference that its portal enters, 0: it has none
	std::vector<uint32_t> references;                                   // parts
	uint32_t Nodes(uint32_t entry) const { return static_cast<uint32_t>(children[entry].size()) + 1u + (portal[entry] != 0u); }
	uint32_t staleRow = 0;              // the place that the part's row still names, though the root page is gone
};

struct Write {
	uint32_t buffer = 0, word = 0;
	std::vector<uint32_t> data;
};

struct Frame {
	std::vector<std::vector<Write>> writes; // batches, each after the one before
	std::vector<uint32_t> marks;
	std::vector<uint32_t> expected;
	std::vector<std::array<uint32_t, kWalkWords>> walks; // by part
	std::vector<bool> walked;
	std::set<uint32_t> used;
	std::vector<bool> compared;             // by part
};

int Run(uint64_t seed) {
	std::mt19937_64 random(seed);
	const auto below = [&](uint32_t n) { return static_cast<uint32_t>(random() % n); };

	const auto outer = [](uint32_t p) { return p != 0u && p < kOuter; };
	std::vector<Part> parts(kParts);
	std::vector<CLodMeshMetadata> partRows(kParts);
	std::vector<std::pair<uint32_t, uint32_t>> groups;
	for (uint32_t p = 0; p < kParts; ++p) {
		Part& part = parts[p];
		part.entries = 1u + below(kMaxEntries);
		part.directory = kDirectoryFrom + 64u + 64u * below(33u);
		part.places.assign(part.entries, 0u);
		part.unloadable.assign(part.entries, false);
		partRows[p].rootPageSlot = p == 3u ? 0u : p + 1u; // one part without pages
		for (uint32_t entry = 0; entry < part.entries; ++entry) {
			for (uint32_t g = 0, count = 1u + below(3u); g < count; ++g) groups.emplace_back(p, entry);
		}
	}
	for (uint32_t p = 0; p < kParts; ++p) {
		Part& part = parts[p];
		part.children.resize(part.entries);
		part.targets.resize(part.entries);
		part.portal.assign(part.entries, 0u);
		if (outer(p)) part.references = { 0u, kOuter + below(kParts - kOuter), kOuter + below(kParts - kOuter) };
		for (uint32_t entry = 1; entry < part.entries; ++entry) {
			uint32_t parent = below(entry);
			while (part.children[parent].size() == 3u) parent = below(entry);
			part.children[parent].push_back(entry);
		}
		for (uint32_t entry = 0; entry < part.entries; ++entry) {
			for (uint32_t t = 0, count = 1u + below(5u); t < count; ++t) {
				const uint32_t reference = outer(p) && below(3u) == 0u ? 1u + below(3u) : 0u;
				part.targets[entry].emplace_back(reference, below(parts[reference == 0u ? p : part.references[reference - 1u]].entries));
			}
		}
		if (outer(p)) for (uint32_t portal = 0; portal < 3u; ++portal) part.portal[below(part.entries)] = 1u + portal;
	}
	const uint32_t groupCount = static_cast<uint32_t>(groups.size());

	std::vector<uint32_t> owner(kPagesPerBuffer * kBuffers, UINT32_MAX), freeSince(owner.size(), 0u); // by place; 0 is no page
	std::vector<uint32_t> rootOf(owner.size(), UINT32_MAX);                                               // the part whose root page a place has or had last
	uint32_t found = 0, moved = 0, taken = 0, stale = 0, missed = 0, zeroed = 0;
	const auto take = [&](uint32_t frame, bool root) {
		for (uint32_t attempt = 0; attempt < 64u; ++attempt) {
			const uint32_t old = root || below(4u) == 0u ? parts[below(kParts)].staleRow : 0u; // often what an old row names, by another part's root page
			const uint32_t place = old != 0u ? old : 1u + below(static_cast<uint32_t>(owner.size()) - 1u);
			if (owner[place] == UINT32_MAX && (freeSince[place] == 0u || frame >= freeSince[place] + 3u)) {
				taken += freeSince[place] != 0u;
				return place;
			}
		}
		return 0u;
	};
	const auto pageWrite = [&](uint32_t p, uint32_t entry, uint32_t place) {
		const Part& part = parts[p];
		std::vector<uint32_t> words(kPageWords, 0xDEAD0000u | place);
		CLodPartPageHeader header{};
		header.owner = p;
		header.entry = static_cast<uint16_t>(entry);
		header.contentStamp = static_cast<uint32_t>(random());
		header.nodeCount = static_cast<uint16_t>(part.Nodes(entry));
		header.instancesOffset = kInstanceAt / 16u;
		header.portalsOffset = kPortalAt / 16u;
		header.linksOffset = kLinksAt / 16u;
		std::vector<CLodPageNode> nodes(header.nodeCount);
		for (uint32_t n = 0; n < nodes.size(); ++n) {
			CLodPageNode& node = nodes[n];
			node.group = n;
			if (n < part.children[entry].size()) {
				const uint32_t child = part.children[entry][n];
				node.kindAndFlags = CLodPackNodeKind(CLOD_PAGE_NODE_INTERNAL, 0u, 0u, part.Nodes(child), 0u, 0u, 0u);
				node.target = CLodPackNodeAddress(CLOD_PAGE_FIRST_NODE_BLOCK, child);
			} else if (n == part.children[entry].size()) {
				node.kindAndFlags = CLodPackNodeKind(CLOD_PAGE_NODE_TRIANGLES, 1u, 0u, 0u, 0u, 0u, 0u);
				node.links = CLodPackNodeLinks(0u, CLodPackLinkName(1u, static_cast<uint32_t>(part.targets[entry].size()) - 1u, 0u, 0u));
			} else {
				node.kindAndFlags = CLodPackNodeKind(CLOD_PAGE_NODE_PORTAL, 1u, 0u, 0u, 0u, 0u, 0u);
			}
		}
		std::memcpy(words.data() + CLOD_PAGE_FIRST_NODE_BLOCK * 16u, nodes.data(), nodes.size() * sizeof(nodes[0]));
		CLodPartInstanceRecord instance{};
		instance.partName = CLodPackPartInstanceName(part.portal[entry], 0u);
		std::memcpy(words.data() + kInstanceAt / 4u, &instance, sizeof(instance));
		CLodPortalRecord portal{};
		portal.node = CLodPackPortalNode(CLOD_PAGE_FIRST_NODE_BLOCK, 0u, 0u);
		std::memcpy(words.data() + kPortalAt / 4u, &portal, sizeof(portal));
		for (uint32_t t = 0; t < part.targets[entry].size(); ++t)
			words[kLinksAt / 4u + offsetof(CLodLink, target) / 4u + t] = CLodPackEntryName(part.targets[entry][t].second, part.targets[entry][t].first);
		if (entry == 0u) {
			header.flags = CLOD_PAGE_FLAG_ROOT;
			for (uint32_t r = 1; r <= part.references.size(); ++r) {
				const CLodPartReference row{ part.references[r - 1u], partRows[part.references[r - 1u]].rootPageSlot };
				std::memcpy(words.data() + (part.directory - r * sizeof(CLodPartReference)) / 4u, &row, sizeof(row));
			}
			header.directoryEntries = static_cast<uint16_t>(part.entries);
			header.directoryOffset = static_cast<uint16_t>(part.directory / 16u);
			for (uint32_t e = 0; e < part.entries; ++e)
				words[part.directory / 4u + e] = e == 0u ? 0u : part.places[e] ? Address(part.places[e]) : part.unloadable[e] ? kUnloadable : 0u;
		}
		std::memcpy(words.data() + 16u, &header, sizeof(header));
		return Write{ place / kPagesPerBuffer, place % kPagesPerBuffer * kPageWords, std::move(words) };
	};

	uint64_t visited = 0;
	uint32_t entered = 0;
	std::vector<Frame> frames(kFrames);
	for (uint32_t f = 0; f < kFrames; ++f) {
		Frame& frame = frames[f];
		std::vector<Write> contents, words;
		const auto word = [&](uint32_t p, uint32_t entry) {
			Part& part = parts[p];
			const uint32_t root = part.places[0];
			if (root == 0u || std::ranges::any_of(contents, [&](const Write& w) { return w.buffer == root / kPagesPerBuffer && w.word == root % kPagesPerBuffer * kPageWords; })) return;
			words.push_back({ root / kPagesPerBuffer, root % kPagesPerBuffer * kPageWords + part.directory / 4u + entry,
				{ part.places[entry] ? Address(part.places[entry]) : part.unloadable[entry] ? kUnloadable : 0u } });
		};
		std::set<std::pair<uint32_t, uint32_t>> changed; // one change of a page in a frame
		for (uint32_t change = 0, count = below(12u); change < count; ++change) {
			const uint32_t p = below(kParts);
			Part& part = parts[p];
			if (p == 3u || !changed.emplace(p, 0u).second) continue; // a root page's contents say its whole directory, so a part changes once
			const uint32_t entry = part.places[0] == 0u || below(8u) == 0u ? 0u : below(part.entries);
			const uint32_t before = part.places[entry];
			const bool leave = before != 0u && below(3u) != 0u;
			if (leave) {
				owner[before] = UINT32_MAX;
				freeSince[before] = f + 1u;
				part.places[entry] = 0u;
				if (entry == 0u) {
					// Nothing reaches the rest without it: they are gone too.
					for (uint32_t e = 1; e < part.entries; ++e) {
						if (const uint32_t place = std::exchange(part.places[e], 0u)) owner[place] = UINT32_MAX, freeSince[place] = f + 1u;
					}
					if (p == 0u || below(2u) == 0u) {
						part.staleRow = before; // as a table from before the change would say
						if (p == 0u || below(4u) == 0u) { // of part 0 above all, whose number zeros have
							contents.push_back({ before / kPagesPerBuffer, before % kPagesPerBuffer * kPageWords, std::vector<uint32_t>(kPageWords, 0u) });
							rootOf[before] = UINT32_MAX;
							++zeroed;
						}
					}
					else words.push_back({ RootPages, p, { 0u } });
				} else {
					part.unloadable[entry] = below(4u) == 0u;
					word(p, entry);
				}
				continue;
			}
			const uint32_t place = take(f, entry == 0u);
			if (place == 0u) continue;
			if (before != 0u) owner[before] = UINT32_MAX, freeSince[before] = f + 1u, ++moved;
			owner[place] = p;
			rootOf[place] = entry == 0u ? p : UINT32_MAX;
			part.places[entry] = place;
			part.unloadable[entry] = false;
			contents.push_back(pageWrite(p, entry, place));
			if (entry == 0u) part.staleRow = 0u, words.push_back({ RootPages, p, { Address(place) } });
			else word(p, entry);
		}
		frame.writes = { std::move(contents), std::move(words) };

		frame.expected.assign(kQueries, 0u);
		frame.compared.assign(kParts, true);
		for (uint32_t p = 0; p < kParts; ++p) {
			// While nothing else is there, such a row leads to what the part had. Once something is, to nothing.
			if (parts[p].staleRow != 0u) {
				frame.compared[p] = rootOf[parts[p].staleRow] != p;
				stale += frame.compared[p];
			}
			missed += parts[p].places[0] == 0u;
			for (uint32_t entry = 0; entry < parts[p].entries; ++entry) {
				if (parts[p].places[entry] == 0u) continue;
				frame.expected[p * kQueryEntries + entry] = Address(parts[p].places[entry]);
				++found;
			}
		}
		frame.walks.resize(kParts);
		frame.walked.resize(kParts);
		for (uint32_t p = 0; p < kParts; ++p) {
			frame.walked[p] = frame.compared[p] && std::ranges::all_of(parts[p].references, [&](uint32_t part) { return frame.compared[part]; });
			if (parts[p].places[0] == 0u) continue;
			auto& walk = frame.walks[p];
			std::vector<std::array<uint32_t, 3>> open; // part, entry, node
			for (uint32_t n = 0; n < parts[p].Nodes(0u); ++n) open.push_back({ p, 0u, n });
			while (!open.empty()) {
				const auto [q, entry, n] = open.back();
				open.pop_back();
				const Part& part = parts[q];
				const uint32_t identity = Mix(Mix(q, entry), n), children = static_cast<uint32_t>(part.children[entry].size());
				walk[0] += 1u;
				walk[1] += identity;
				if (n < children) {
					const uint32_t child = part.children[entry][n];
					if (part.places[child] == 0u) walk[3] += Mix(q, child);
					else for (uint32_t c = 0; c < part.Nodes(child); ++c) open.push_back({ q, child, c });
				} else if (n > children) {
					const uint32_t other = part.references[part.portal[entry] - 1u];
					if (parts[other].places[0] == 0u) walk[3] += Mix(other, 0u);
					else open.push_back({ other, 0u, 0u }), ++entered;
				} else {
					bool usable = true;
					for (const auto [reference, target] : part.targets[entry]) {
						const uint32_t owner = reference == 0u ? q : part.references[reference - 1u];
						if (parts[owner].places[0] != 0u && parts[owner].places[target] != 0u) continue;
						usable = false;
						walk[3] += Mix(owner, target);
					}
					if (usable) walk[2] += identity;
				}
			}
			visited += walk[0];
		}
		frame.marks.assign((groupCount + 31u) / 32u, 0u);
		const uint32_t share = f % 40u < 20u ? 2u : 30u; // most, then few
		for (uint32_t g = 0; g < groupCount; ++g) {
			const auto [p, entry] = groups[g];
			if (below(share) != 0u || !frame.compared[p]) continue;
			frame.marks[g / 32u] |= 1u << (g % 32u);
			if (parts[p].places[entry] != 0u) frame.used.insert(Address(parts[p].places[entry]));
		}
	}
	std::vector<CLodGpuGroup> groupRows(groupCount);
	for (uint32_t g = 0; g < groupCount; ++g) {
		groupRows[g].partIndex = groups[g].first;
		groupRows[g].entry = static_cast<uint16_t>(groups[g].second);
		groupRows[g].pageCount = 1u;
	}
	if (found == 0u || moved == 0u || taken == 0u || stale == 0u || missed == 0u || entered == 0u || zeroed == 0u) {
		std::printf("CONTROL broken: %u pages found, %u moved, %u places used again, %u old rows to a page of another, %u parts without a root page, %u portals entered, %u pages zeroed\n", found, moved, taken,
			stale, missed, entered, zeroed);
		return 2;
	}

	Gpu gpu;
	const auto words = [](const auto& rows) {
		std::vector<uint32_t> out(rows.size() * sizeof(rows[0]) / 4u);
		std::memcpy(out.data(), rows.data(), out.size() * 4u);
		return out;
	};
	for (const uint32_t pool : { Pool0, Pool1 }) gpu.MakeWords(pool, kPagesPerBuffer * kPageWords, 0u);
	gpu.MakeWords(Parts, kParts * kPartWords, kPartWords);
	gpu.MakeWords(RootPages, kParts);
	gpu.MakeWords(Groups, groupCount * kGroupWords, kGroupWords);
	gpu.MakeWords(Runtime, 4u, 4u);
	gpu.MakeWords(Marks, (groupCount + 31u) / 32u);
	gpu.MakeWords(State, CLOD_USE_STATE_WORDS);
	gpu.MakeWords(Report, CLOD_USE_REPORT_HEADER_WORDS + CLOD_USE_REPORT_CAPACITY);
	gpu.MakeWords(Results, kFrames * kQueries);
	gpu.MakeWords(Reports, kFrames * kReportWords);
	gpu.MakeWords(Walks, (kFrames + 1u) * kParts * kWalkWords, kWalkWords);
	gpu.Write(Parts, words(partRows));
	gpu.Write(Groups, words(groupRows));
	gpu.Write(Runtime, { groupCount, kRestart, 0u, 0u });
	const std::string source = Source();
	const auto find = gpu.Compile("pclod_directory", "FindCSMain", source, {});
	const std::array walking{ gpu.Compile("pclod_directory", "WalkCSMain", source, {}), gpu.Compile("pclod_directory", "FullWalkCSMain", source, {}) };
	const std::array reporting{ gpu.Compile("pclod_directory", "BeginCSMain", source, {}), gpu.Compile("pclod_directory", "CollectCSMain", source, {}),
		gpu.Compile("pclod_directory", "ReportCSMain", source, {}) };
	const std::array<uint32_t, 3> dispatches{ CLOD_USE_MAP_WORDS / 64u, 1u, CLOD_USE_MAP_WORDS / 64u };
	if (groupCount > 64u * 32u) return 2;

	std::vector<uint32_t> staged;
	for (const Frame& frame : frames) {
		for (const auto& batch : frame.writes)
			for (const Write& write : batch) staged.insert(staged.end(), write.data.begin(), write.data.end());
		staged.insert(staged.end(), frame.marks.begin(), frame.marks.end());
	}
	const auto upload = slab_gpu_test::MakeBuffer(gpu.Device(), D3D12_HEAP_TYPE_UPLOAD, staged.size() * 4u, D3D12_RESOURCE_STATE_GENERIC_READ);
	void* memory = nullptr;
	slab_gpu_test::Check(upload->Map(0, nullptr, &memory), "map upload");
	std::memcpy(memory, staged.data(), staged.size() * 4u);
	upload->Unmap(0, nullptr);

	size_t at = 0;
	gpu.Execute([&](ID3D12GraphicsCommandList* list) {
		gpu.Bind(list);
		std::array<D3D12_RESOURCE_STATES, BufferCount> states{}; // common
		const auto to = [&](std::initializer_list<uint32_t> buffers, D3D12_RESOURCE_STATES state) {
			std::vector<D3D12_RESOURCE_BARRIER> barriers;
			for (const uint32_t buffer : buffers) {
				if (states[buffer] == state) continue;
				D3D12_RESOURCE_BARRIER barrier{};
				barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
				barrier.Transition = { gpu.Buffer(buffer), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, states[buffer], state };
				barriers.push_back(barrier);
				states[buffer] = state;
			}
			if (!barriers.empty()) list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
		};
		const auto copy = [&](uint32_t buffer, uint32_t word, const std::vector<uint32_t>& data) {
			list->CopyBufferRegion(gpu.Buffer(buffer), size_t{ word } * 4u, upload.Get(), at * 4u, data.size() * 4u);
			at += data.size();
		};
		to({ Parts, Groups, Runtime }, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		to({ State, Results, Walks }, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		std::array<uint32_t, limits_test::kRootConstants> constants{};
		constants[0] = Gpu::Uav(State);
		constants[1] = Gpu::Uav(Report);
		constants[2] = Gpu::Srv(Marks);
		for (uint32_t f = 0; f < kFrames; ++f) {
			to({ Pool0, Pool1, RootPages, Marks }, D3D12_RESOURCE_STATE_COPY_DEST);
			for (const auto& batch : frames[f].writes)
				for (const Write& write : batch) copy(write.buffer, write.word, write.data);
			copy(Marks, 0u, frames[f].marks);
			to({ Pool0, Pool1, RootPages, Marks }, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			to({ Report }, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			constants[3] = f;
			list->SetComputeRoot32BitConstants(0, limits_test::kRootConstants, constants.data(), 0);
			list->SetPipelineState(find.Get());
			list->Dispatch(kQueries / 64u, 1u, 1u);
			list->SetPipelineState(walking[f % 2u].Get());
			list->Dispatch(1u, 1u, 1u);
			for (size_t pass = 0; pass < reporting.size(); ++pass) {
				D3D12_RESOURCE_BARRIER barrier{};
				barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
				list->ResourceBarrier(1u, &barrier);
				list->SetPipelineState(reporting[pass].Get());
				list->Dispatch(dispatches[pass], 1u, 1u);
			}
			to({ Report }, D3D12_RESOURCE_STATE_COPY_SOURCE);
			to({ Reports }, D3D12_RESOURCE_STATE_COPY_DEST);
			list->CopyBufferRegion(gpu.Buffer(Reports), size_t{ f } * kReportWords * 4u, gpu.Buffer(Report), 0u, size_t{ kReportWords } * 4u);
		}
	});

	const auto results = gpu.Read(Results), reports = gpu.Read(Reports), walks = gpu.Read(Walks);
	std::set<uint32_t> known, epoch;
	uint32_t entries = 0;
	for (uint32_t f = 0; f < kFrames; ++f) {
		for (uint32_t q = 0; q < kQueries; ++q) {
			const uint32_t p = q / kQueryEntries;
			if (p < kParts && !frames[f].compared[p]) continue;
			const uint32_t got = results[size_t{ f } * kQueries + q];
			if (got == frames[f].expected[q]) continue;
			std::printf("BUG: frame %u, part %u, entry %u: page %#x, expected %#x\n", f, p, q % kQueryEntries, got, frames[f].expected[q]);
			return 1;
		}
		for (uint32_t p = 0; p < kParts; ++p) {
			if (!frames[f].walked[p]) continue;
			const uint32_t* got = walks.data() + (size_t{ f } * kParts + p) * kWalkWords;
			const auto& expected = frames[f].walks[p];
			if (std::equal(expected.begin(), expected.end(), got)) continue;
			std::printf("BUG: frame %u, the walk of part %u: %u nodes %#x, usable %#x, missing %#x, expected %u nodes %#x, usable %#x, missing %#x\n", f, p, got[0], got[1],
				got[2], got[3], expected[0], expected[1], expected[2], expected[3]);
			return 1;
		}
		const uint32_t* report = reports.data() + size_t{ f } * kReportWords;
		const uint32_t count = report[CLOD_USE_REPORT_COUNT];
		if (report[CLOD_USE_REPORT_SEQUENCE] != f + 1u || report[CLOD_USE_REPORT_RESTART] != kRestart || count > kPagesPerBuffer * kBuffers) {
			std::printf("BUG: frame %u: report %u of start %#x with %u entries\n", f, report[CLOD_USE_REPORT_SEQUENCE], report[CLOD_USE_REPORT_RESTART], count);
			return 1;
		}
		epoch.insert(frames[f].used.begin(), frames[f].used.end());
		std::set<uint32_t> expected = known;
		expected.insert(frames[f].used.begin(), frames[f].used.end());
		if ((f + 1u) % CLOD_USE_EPOCH_FRAMES == 0u) {
			for (const uint32_t address : known) if (!epoch.contains(address)) expected.erase(address);
			epoch.clear();
		}
		entries += count;
		bool changes = true;
		for (uint32_t e = 0; e < count; ++e) {
			const uint32_t entry = report[CLOD_USE_REPORT_HEADER_WORDS + e], address = entry & ~CLOD_USE_REPORT_STARTED;
			changes = ((entry & CLOD_USE_REPORT_STARTED) != 0u ? known.insert(address).second : known.erase(address) == 1u) && changes;
		}
		if (known != expected || !changes) {
			std::printf("BUG: frame %u: the CPU knows %zu pages in use after the report, expected %zu; each entry a change: %d\n", f, known.size(), expected.size(), changes);
			return 1;
		}
	}
	std::printf("ok: %u pages found in %u frames, %u moved, %u places used again, %u reads of an old row, %u report entries, %llu nodes walked, %u portals entered\n", found, kFrames, moved, taken, stale,
		entries, static_cast<unsigned long long>(visited), entered);

	// What a walk costs with directory names and with full lookups, over the pages as the last frame left them.
	D3D12_QUERY_HEAP_DESC heapDesc{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 4u, 0u };
	slab_gpu_test::ComPtr<ID3D12QueryHeap> times;
	slab_gpu_test::Check(gpu.Device()->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&times)), "query heap");
	const auto readback = slab_gpu_test::MakeBuffer(gpu.Device(), D3D12_HEAP_TYPE_READBACK, 32u, D3D12_RESOURCE_STATE_COPY_DEST);
	constexpr uint32_t kTimedGroups = 256u;
	uint64_t nodes = 0;
	for (uint32_t t = 0; t < kTimedGroups * 64u; ++t) nodes += frames.back().walks[t % kParts][0];
	std::array<uint64_t, 2> best{ UINT64_MAX, UINT64_MAX };
	for (uint32_t round = 0; round < 6u; ++round) {
		gpu.Execute([&](ID3D12GraphicsCommandList* list) {
			gpu.Bind(list);
			std::array<uint32_t, limits_test::kRootConstants> constants{};
			constants[3] = kFrames;
			list->SetComputeRoot32BitConstants(0, limits_test::kRootConstants, constants.data(), 0);
			for (uint32_t way = 0; way < 2u; ++way) {
				list->SetPipelineState(walking[way].Get());
				list->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, way * 2u);
				list->Dispatch(kTimedGroups, 1u, 1u);
				D3D12_RESOURCE_BARRIER barrier{};
				barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
				list->ResourceBarrier(1u, &barrier);
				list->EndQuery(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, way * 2u + 1u);
			}
			list->ResolveQueryData(times.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0u, 4u, readback.Get(), 0u);
		});
		void* ticks = nullptr;
		slab_gpu_test::Check(readback->Map(0, nullptr, &ticks), "map times");
		std::array<uint64_t, 4> values;
		std::memcpy(values.data(), ticks, sizeof(values));
		readback->Unmap(0, nullptr);
		for (uint32_t way = 0; way < 2u; ++way) best[way] = std::min(best[way], values[way * 2u + 1u] - values[way * 2u]);
	}
	std::printf("time: %llu nodes: %llu ticks with directory names, %llu with full lookups\n", static_cast<unsigned long long>(nodes), static_cast<unsigned long long>(best[0]),
		static_cast<unsigned long long>(best[1]));
	return 0;
}

} // namespace

int main() {
	try {
		for (uint64_t seed = 1; seed <= 3u; ++seed) if (const int result = Run(seed); result != 0) return result;
		return 0;
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
