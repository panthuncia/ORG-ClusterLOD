#pragma once

// Breaks a valid part's file in one way at a time and expects ValidatePart to say so, once for each rule of the format; then damages it at
// random, which must give findings and never a read past the end of a page.

#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/CLodPageDecoder.h>
#include <ORGClusterLOD/CLodPartFile.h>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace clod_test {
using namespace org::clod;

struct PartFile {
	ClusterLODPrebuiltData tables;
	CLodCache::PartIndex index;
	std::vector<std::vector<std::byte>> pages; // by entry

	CLodCache::PartSections Sections(uint32_t entry) const
	{
		CLodCache::PartSections sections;
		CLodCache::PartSections::Parse(pages[entry], sections);
		return sections;
	}
	void Seal(uint32_t entry, bool stamp = true)
	{
		std::vector<std::byte>& page = pages[entry];
		if (stamp && page.size() >= 128u) {
			const uint32_t value = CLodCache::PageContentStamp(page);
			std::memcpy(page.data() + 64u + offsetof(CLodPartPageHeader, contentStamp), &value, sizeof(value));
		}
		index.pages[entry].checksum = CLodCache::PageChecksum(page);
		index.pages[entry].bytes = static_cast<uint32_t>(page.size());
	}
	// Changes one record of a page, and makes its stamp and checksum right again.
	template <typename T>
	void Edit(uint32_t entry, uint64_t section, uint32_t record, const std::function<void(T&)>& change)
	{
		T value{};
		std::byte* at = pages[entry].data() + section + size_t{ record } * sizeof(T);
		std::memcpy(&value, at, sizeof(T));
		change(value);
		std::memcpy(at, &value, sizeof(T));
		Seal(entry);
	}
	std::vector<std::vector<uint32_t>> Dependencies() const
	{
		std::vector<std::vector<uint32_t>> lists;
		for (const auto& page : index.pages) lists.emplace_back(index.dependencies.begin() + page.firstDependency, index.dependencies.begin() + page.firstDependency + page.dependencyCount);
		return lists;
	}
	void SetDependencies(const std::vector<std::vector<uint32_t>>& lists)
	{
		index.dependencies.clear();
		for (size_t entry = 0; entry < lists.size(); ++entry) {
			index.pages[entry].firstDependency = static_cast<uint32_t>(index.dependencies.size());
			index.pages[entry].dependencyCount = static_cast<uint16_t>(lists[entry].size());
			index.dependencies.insert(index.dependencies.end(), lists[entry].begin(), lists[entry].end());
		}
	}
	std::vector<std::string> Findings(const CLodCache::ReferencedPartSource& references, size_t most = 256) const
	{
		return CLodCache::ValidatePart(tables, index, [&](uint32_t entry) { return std::span<const std::byte>(pages[entry]); }, references, most);
	}
};

// A page's bytes right before memory that cannot be read.
class GuardedBytes {
public:
	explicit GuardedBytes(std::span<const std::byte> bytes)
	{
		constexpr size_t page = 4096;
		m_size = (bytes.size() + page - 1u) / page * page;
		m_base = static_cast<std::byte*>(VirtualAlloc(nullptr, m_size + page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
		DWORD old = 0;
		if (m_base == nullptr || !VirtualProtect(m_base + m_size, page, PAGE_NOACCESS, &old)) throw std::runtime_error("no guarded memory");
		m_bytes = { m_base + m_size - bytes.size(), bytes.size() };
		std::ranges::copy(bytes, m_bytes.begin());
	}
	~GuardedBytes() { VirtualFree(m_base, 0, MEM_RELEASE); }
	GuardedBytes(const GuardedBytes&) = delete;
	GuardedBytes& operator=(const GuardedBytes&) = delete;
	std::span<std::byte> Bytes() const { return m_bytes; }

private:
	std::byte* m_base = nullptr;
	size_t m_size = 0;
	std::span<std::byte> m_bytes;
};

class PartFileRules {
public:
	PartFileRules(PartFile valid, CLodCache::ReferencedPartSource references) : m_valid(std::move(valid)), m_references(std::move(references)) {}

	std::map<std::string, bool> rules; // and whether the part had what it takes to break them
	int failures = 0;

	void Run()
	{
		if (const auto findings = m_valid.Findings(m_references); !findings.empty()) {
			std::fprintf(stderr, "FAILED: the whole part is refused: %s\n", findings.front().c_str());
			++failures;
			return;
		}
		const uint32_t entries = static_cast<uint32_t>(m_valid.pages.size());
		constexpr uint64_t kHeader = 64u;

		Refuse("section offsets", "entry 0: ", [&](PartFile& f) { f.Edit<CLodPartPageHeader>(0u, kHeader, 0u, [](auto& h) { h.runsOffset += 1u; }); return true; });
		Refuse("section counts", "entry 0: ", [&](PartFile& f) { f.Edit<CLodPartPageHeader>(0u, kHeader, 0u, [](auto& h) { h.nodeCount += 1u; }); return true; });
		Refuse("page ends early", "entry", [&](PartFile& f) { const uint32_t e = entries - 1u; f.pages[e].resize(f.pages[e].size() / 2u); f.Seal(e); return true; });
		Refuse("checksum", "its checksum differs", [&](PartFile& f) { f.pages[0].back() ^= std::byte{ 1 }; return true; });
		Refuse("content stamp", "its content stamp differs", [&](PartFile& f) { f.pages[0][64u + offsetof(CLodPartPageHeader, contentStamp)] ^= std::byte{ 1 }; f.Seal(0u, false); return true; });
		Refuse("page names its entry", "its header is entry", [&](PartFile& f) { f.Edit<CLodPartPageHeader>(0u, kHeader, 0u, [](auto& h) { h.entry = 1u; }); return true; });
		Refuse("owner is empty in the file", "and owner 5", [&](PartFile& f) { f.Edit<CLodPartPageHeader>(0u, kHeader, 0u, [](auto& h) { h.owner = 5u; }); return true; });
		Refuse("directory is empty in the file", "its directory is not empty", [&](PartFile& f) { f.Edit<uint32_t>(0u, f.Sections(0u).Plan().directory, 0u, [](auto& w) { w = 1u; }); return true; });
		Refuse("at most 32,767 pages", "of at least 1 and at most 32767", [&](PartFile& f) { f.index.pages.resize(CLOD_PART_MAX_ENTRIES + 1u, f.index.pages.back()); return true; });
		Refuse("the root page is the first", "the root page is the first", [&](PartFile& f) { if (entries < 2u) return false; f.index.pages[1].flags |= CLOD_PAGE_FLAG_ROOT; return true; });

		Refuse("clusters of a run are contiguous", "is next of", EachRun([](PartFile& f, uint32_t e, uint32_t r) {
			if (r == 0u) return false;
			f.Edit<CLodPageRun>(e, f.Sections(e).Plan().runs, r, [](auto& run) { run.clusters = CLodPackClusterRange(CLodRunFirstCluster(run) + 1u, CLodRunClusterCount(run)); });
			return true;
		}));
		Refuse("clusters of a group are in one place", "are in two places", EachRun([](PartFile& f, uint32_t e, uint32_t r) {
			if (r < 2u || f.Sections(e).Run(r).group == f.Sections(e).Run(0u).group || f.Sections(e).Run(1u).group == f.Sections(e).Run(0u).group) return false;
			f.Edit<CLodPageRun>(e, f.Sections(e).Plan().runs, r, [&](auto& run) { run.group = f.Sections(e).Run(0u).group; });
			return true;
		}));
		Refuse("at most 8 groups a page", " groups", [&](PartFile& f) {
			for (uint32_t e = 0; e < entries; ++e) {
				const uint32_t runs = f.Sections(e).Counts().runs;
				if (runs <= CLOD_PAGE_MAX_GROUPS || f.tables.groups.size() < runs) continue;
				for (uint32_t r = 0; r < runs; ++r) f.Edit<CLodPageRun>(e, f.Sections(e).Plan().runs, r, [&](auto& run) { run.group = r; });
				return true;
			}
			return false;
		}, [](const std::string& finding) { return finding.ends_with(" groups"); });
		Refuse("a run has its leaf's error", "bounds or errors are not its leaf's", EachRun([](PartFile& f, uint32_t e, uint32_t r) {
			f.Edit<CLodPageRun>(e, f.Sections(e).Plan().runs, r, [](auto& run) { run.quadricError = Next(run.quadricError); });
			return true;
		}));
		Refuse("a run has its group's material slot", "is not its group's", EachRun([](PartFile& f, uint32_t e, uint32_t r) {
			if (CLodRunKind(f.Sections(e).Run(r)) != CLOD_CLUSTER_KIND_VOXEL || f.tables.materialSlotCount < 2u) return false;
			f.Edit<CLodPageRun>(e, f.Sections(e).Plan().runs, r, [](auto& run) { run.kindSlotAndFlags ^= 1u; });
			return true;
		}));

		Refuse("nodes are where they are named", "children in block", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind != CLOD_PAGE_NODE_INTERNAL) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.target |= 0x1FFu; });
			return true;
		}));
		Refuse("one way to a node", "two ways lead to node", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind != CLOD_PAGE_NODE_INTERNAL || n == 0u) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [&](auto& node) { node.target = CLodPackNodeAddress(CLOD_PAGE_FIRST_NODE_BLOCK, e); });
			return true;
		}));
		Refuse("no node is lost", "no way leads to node", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind != CLOD_PAGE_NODE_INTERNAL || CLodPageNodeChildCount(f.Sections(e).Node(n)) < 2u) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.kindAndFlags -= 1u << 5u; });
			return true;
		}));
		Refuse("leaves cover the clusters once", "leaves", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind != CLOD_PAGE_NODE_TRIANGLES || CLodPageNodeClusterCount(f.Sections(e).Node(n)) < 2u) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.clusters -= 1u << 16u; });
			return true;
		}));
		Refuse("leaves name a run", "clusters are not at run", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind != CLOD_PAGE_NODE_TRIANGLES) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.target |= 0xFFFFu; });
			return true;
		}));
		Refuse("nodes are the tables'", "of the tables", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t) {
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.cullingSphere.x = Next(node.cullingSphere.x); });
			return true;
		}));
		Refuse("a member of a set has its link", "link", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t) {
			if (CLodPageNodeMemberLink(f.Sections(e).Node(n)) == 0u) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.links &= ~0xFFFFu; });
			return true;
		}));
		Refuse("a leaf has the link of what replaces it", "refining node", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			// One cluster refines into one set. The clusters of a larger leaf may be left to decide for themselves.
			if (kind == CLOD_PAGE_NODE_INTERNAL || kind == CLOD_PAGE_NODE_PORTAL || CLodPageNodeClusterCount(f.Sections(e).Node(n)) != 1u || CLodPageNodeRefinedLink(f.Sections(e).Node(n)) == 0u) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.links &= 0xFFFFu; });
			return true;
		}));
		Refuse("a node says what rays can draw", "has flags", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind == CLOD_PAGE_NODE_INTERNAL) return false;
			f.Edit<CLodPageNode>(e, f.Sections(e).Plan().nodes, n, [](auto& node) { node.kindAndFlags ^= CLOD_PAGE_NODE_FLAG_TRACED << 9u; });
			return true;
		}));
		Refuse("a run says what rays can draw", "flags are not its group's", EachRun([](PartFile& f, uint32_t e, uint32_t r) {
			f.Edit<CLodPageRun>(e, f.Sections(e).Plan().runs, r, [](auto& run) { run.kindSlotAndFlags ^= CLOD_RUN_FLAG_TRACED << 17u; });
			return true;
		}));
		Refuse("a link says whether rays can follow", "is wrong about its targets' kind", EachNode([](PartFile& f, uint32_t e, uint32_t n, uint32_t kind) {
			if (kind != CLOD_PAGE_NODE_PORTAL) return false;
			f.Edit<CLodPortalRecord>(e, f.Sections(e).Plan().portals, f.Sections(e).Node(n).target, [](auto& portal) { portal.link ^= 0x8000u; });
			return true;
		}));
		Refuse("part references are empty in the file", "part references are not empty", [&](PartFile& f) {
			if (f.Sections(0u).Counts().references == 0u) return false;
			f.Edit<CLodPartReference>(0u, f.Sections(0u).Plan().references, 0u, [](auto& row) { row.rootSlot = 1u; });
			return true;
		});

		Refuse("a portal's instance is there", "is into instance", EachPortal([](PartFile& f, uint32_t e, uint32_t p) {
			f.Edit<CLodPortalRecord>(e, f.Sections(e).Plan().portals, p, [](auto& portal) { portal.instance = 0xFFFFu; });
			return true;
		}));
		Refuse("portals are the tables'", "of the tables", EachPortal([](PartFile& f, uint32_t e, uint32_t p) {
			f.Edit<CLodPortalRecord>(e, f.Sections(e).Plan().portals, p, [](auto& portal) { portal.entryError = Next(portal.entryError); });
			return true;
		}));
		Refuse("a portal's source is its parent's page", "'s source is entry", EachPortal([](PartFile& f, uint32_t e, uint32_t p) {
			f.Edit<CLodPortalRecord>(e, f.Sections(e).Plan().portals, p, [](auto& portal) { portal.sourceEntry ^= 1u; });
			return true;
		}));
		Refuse("and so is that of the voxel branch", "in the voxel branch", EachPortal([](PartFile& f, uint32_t e, uint32_t p) {
			f.Edit<CLodPortalRecord>(e, f.Sections(e).Plan().portals, p, [](auto& portal) { portal.voxelSourceEntry ^= 1u; });
			return true;
		}));
		Refuse("a part reference is there", "of part reference", [&](PartFile& f) {
			for (uint32_t e = 0; e < entries; ++e) {
				if (f.Sections(e).Counts().instances == 0u) continue;
				f.Edit<CLodPartInstanceRecord>(e, f.Sections(e).Plan().instances, 0u, [](auto& instance) { instance.partName = 1000u; });
				return true;
			}
			return false;
		});
		Refuse("links are made for the content", "part reference 0", [&](PartFile& f) {
			if (f.index.referenceContent.empty()) return false;
			f.index.referenceContent[0] ^= 1u;
			return true;
		});

		Refuse("a link has its target leaf's error", "bounds or errors are not group", EachLink([](PartFile& f, uint32_t e, uint32_t l) {
			f.Edit<CLodLink>(e, f.Sections(e).Plan().links, l, [](auto& link) { link.quadricError = Next(link.quadricError); });
			return true;
		}));
		Refuse("a link has its target leaf's bounds", "bounds or errors are not group", EachLink([](PartFile& f, uint32_t e, uint32_t l) {
			f.Edit<CLodLink>(e, f.Sections(e).Plan().links, l, [](auto& link) { link.sphere.w = Next(link.sphere.w); });
			return true;
		}));
		Refuse("a link's target is there", "names entry", EachLink([](PartFile& f, uint32_t e, uint32_t l) {
			f.Edit<CLodLink>(e, f.Sections(e).Plan().links, l, [](auto& link) { link.target |= 0x7FFFu; });
			return true;
		}));
		Refuse("a link's target part is there", "names part reference", EachLink([](PartFile& f, uint32_t e, uint32_t l) {
			f.Edit<CLodLink>(e, f.Sections(e).Plan().links, l, [](auto& link) { link.target = CLodPackEntryName(0u, 0x1FFFFu); });
			return true;
		}));
		// Of links with one target: others can bring in the first one anyway, as they may wait for it.
		Refuse("a link's targets bring in all it needs", "do not bring in", [&](PartFile& f) {
			bool any = false;
			for (uint32_t e = 0; e < entries; ++e) {
				const CLodCache::PartSections sections = f.Sections(e);
				std::set<uint32_t> names;
				for (uint32_t n = 0; n < sections.Counts().nodes; ++n) names.insert({ CLodPageNodeMemberLink(sections.Node(n)), CLodPageNodeRefinedLink(sections.Node(n)) });
				for (const uint32_t name : names) {
					if (name == 0u || CLodLinkNameMoreTargets({ name }) != 0u) continue;
					const uint32_t at = CLodLinkNameIndex({ name }) - 1u;
					if (CLodLinkTargetPart(sections.Link(at)) != 0u || CLodLinkTargetEntry(sections.Link(at)) == 0u) continue;
					f.Edit<CLodLink>(e, sections.Plan().links, at, [](auto& link) { link.target = 0u; });
					any = true;
				}
			}
			return any;
		});

		Refuse("dependencies are complete", "does not wait for", [&](PartFile& f) {
			auto lists = f.Dependencies();
			for (auto& list : lists) if (!list.empty()) { list.pop_back(); f.SetDependencies(lists); return true; }
			return false;
		});
		Refuse("dependencies are acyclic", "go in a circle", [&](PartFile& f) {
			auto lists = f.Dependencies();
			for (uint32_t e = 0; e < lists.size(); ++e) {
				for (const uint32_t dependency : lists[e]) {
					const uint32_t to = CLodCache::PartDependencyEntry(dependency);
					if (f.index.pages[e].setPlace != 0u || f.index.pages[to].setPlace != 0u) continue;
					lists[to].push_back(CLodCache::PackPartDependency(e, CLodCache::PartDependencyBranches(dependency)));
					f.SetDependencies(lists);
					return true;
				}
			}
			return false;
		});
		Refuse("no dependency on the base", "is not to be", [&](PartFile& f) {
			auto lists = f.Dependencies();
			for (auto& list : lists) if (!list.empty()) { list.push_back(CLodCache::PackPartDependency(0u, CLOD_BRANCH_ALL)); f.SetDependencies(lists); return true; }
			return false;
		});
		Refuse("no group with its parent in a page", "and its parent", [&](PartFile& f) {
			// The tables say it, or they would not agree with the page: two groups of one page, of which one is now the other's parent.
			for (uint32_t e = 0; e < entries; ++e) {
				if (CLodCache::PartPageBaseBranches(f.index.pages[e]) != 0u) continue;
				const auto page = f.Sections(e);
				for (uint32_t r = 1; r < page.Counts().runs; ++r) {
					const uint32_t a = page.Run(0u).group, b = page.Run(r).group;
					if (a == b || f.tables.groups[b].parentGroupId < 0 || (ClusterLODGroupBranches(f.tables.groups[a].flags) & ClusterLODGroupBranches(f.tables.groups[b].flags)) == 0u) continue;
					if ((f.tables.groups[f.tables.groups[b].parentGroupId].flags & CLOD_GROUP_FLAG_USED_WITH_NEXT) != 0u) continue;
					f.tables.groups[b].parentGroupId = static_cast<int32_t>(a);
					return true;
				}
			}
			return false;
		});
		Refuse("the base is what the tables say", "base", [&](PartFile& f) {
			for (uint32_t e = 1; e < entries; ++e) {
				if (CLodCache::PartPageBaseBranches(f.index.pages[e]) != 0u || f.Sections(e).Counts().runs == 0u) continue;
				f.index.pages[e].flags |= CLOD_PAGE_FLAG_BASE_TRIANGLE;
				f.Edit<CLodPartPageHeader>(e, kHeader, 0u, [](auto& h) { h.flags |= CLOD_PAGE_FLAG_BASE_TRIANGLE; });
				return true;
			}
			return false;
		});
		Refuse("a group on several pages shares none", "has others too", [&](PartFile& f) {
			for (uint32_t e = 1; e + 1u < entries; ++e) {
				if (f.index.pages[e].setCount != 1u || f.index.pages[e + 1u].setCount != 1u) continue;
				if (f.Sections(e).Counts().runs == 0u || f.Sections(e + 1u).Counts().runs == 0u) continue;
				f.index.pages[e].setCount = f.index.pages[e + 1u].setCount = 2u;
				f.index.pages[e + 1u].setPlace = 1u;
				return true;
			}
			return false;
		});
		Fuzz();
	}

private:
	using Break = std::function<bool(PartFile&)>; // false: the part has nothing to break
	PartFile m_valid;
	CLodCache::ReferencedPartSource m_references;

	static float Next(float value) { return std::bit_cast<float>(std::bit_cast<uint32_t>(value) ^ 1u); }

	void Refuse(const char* rule, const std::string& expected, const Break& breakIt, const std::function<bool(const std::string&)>& says = {})
	{
		PartFile broken = m_valid;
		if (!(rules[rule] = breakIt(broken))) return;
		const std::vector<std::string> findings = broken.Findings(m_references);
		if (std::ranges::any_of(findings, [&](const std::string& finding) { return says ? says(finding) : finding.find(expected) != std::string::npos; })) return;
		++failures;
		std::fprintf(stderr, "FAILED: '%s' is broken and the part %s: %s\n", rule, findings.empty() ? "passes" : "is refused for another reason", findings.empty() ? "" : findings.front().c_str());
	}
	template <typename Change>
	static Break Each(uint32_t CLodPartSectionsCounts::*count, Change change)
	{
		return [=](PartFile& f) {
			for (uint32_t e = 0; e < f.pages.size(); ++e) {
				for (uint32_t i = 0; i < f.Sections(e).Counts().*count; ++i) if (change(f, e, i)) return true;
			}
			return false;
		};
	}
	template <typename Change> static Break EachRun(Change change) { return Each(&CLodPartSectionsCounts::runs, change); }
	template <typename Change> static Break EachPortal(Change change) { return Each(&CLodPartSectionsCounts::portals, change); }
	template <typename Change> static Break EachNode(Change change)
	{
		return Each(&CLodPartSectionsCounts::nodes, [=](PartFile& f, uint32_t e, uint32_t n) { return change(f, e, n, CLodPageNodeKind(f.Sections(e).Node(n))); });
	}
	// The links that clusters and portals name, not their further targets.
	template <typename Change> static Break EachLink(Change change)
	{
		return [=](PartFile& f) {
			for (uint32_t e = 0; e < f.pages.size(); ++e) {
				if (f.Sections(e).Counts().links != 0u && change(f, e, 0u)) return true;
			}
			return false;
		};
	}

	void Fuzz()
	{
		std::mt19937 random(7u);
		std::vector<std::unique_ptr<GuardedBytes>> pages;
		for (const auto& page : m_valid.pages) pages.push_back(std::make_unique<GuardedBytes>(page));
		uint32_t refused = 0;
		constexpr uint32_t kRounds = 400;
		for (uint32_t round = 0; round < kRounds; ++round) {
			PartFile broken = m_valid;
			const uint32_t entry = random() % broken.pages.size();
			std::vector<std::byte>& page = broken.pages[entry];
			for (uint32_t change = 0; change < 1u + round % 3u; ++change) {
				// Mostly where the new sections are: the sections of the clusters have tests of their own.
				const size_t end = random() % 4u == 0u ? page.size() : std::min<size_t>(page.size(), broken.Sections(entry).Plan().endBytes);
				const size_t word = (64u + random() % (std::max<size_t>(end, 128u) - 64u)) / 4u * 4u;
				uint32_t value = 0;
				std::memcpy(&value, page.data() + word, 4u);
				switch (random() % 4u) {
				case 0: value ^= 1u << (random() % 32u); break;
				case 1: value = random(); break;
				case 2: value = 0xFFFFFFFFu; break;
				default: value += random() % 5u - 2u; break;
				}
				std::memcpy(page.data() + word, &value, 4u);
				if (word < 64u + sizeof(CLodPartPageHeader)) break; // the plan above reads the header
			}
			broken.Seal(entry);
			std::ranges::copy(page, pages[entry]->Bytes().begin());
			refused += CLodCache::ValidatePart(broken.tables, broken.index, [&](uint32_t e) { return std::span<const std::byte>(pages[e]->Bytes()); }, m_references).empty() ? 0u : 1u;
			ClusterLODPrebuiltData read; // what it gives does not matter: it must stay in the pages
			(void)CLodCache::ReadPart(broken.tables, broken.index, [&](uint32_t e) { return std::span<const std::byte>(pages[e]->Bytes()); }, read);
			std::ranges::copy(m_valid.pages[entry], pages[entry]->Bytes().begin());
		}
		std::fprintf(stdout, "  damaged at random: %u of %u refused\n", refused, kRounds);
		if (refused < kRounds / 2u) ++failures;
	}
};

}
