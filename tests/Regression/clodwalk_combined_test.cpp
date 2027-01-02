// One walk of the cluster hierarchy for raster and rays gives what two walks give (BasicRenderer/docs/clod-combined-culling.md).
//
//   clodwalk_combined_test agree|faults|settles|placements [seed] [count]
//
// The shaders themselves are run, turned into C++ (clodwalk_hlsl_to_cpp.cpp, clodwalk_variant.cpp): the object, node, leaf and cluster
// kernels for raster alone, for rays alone and for both, and raster's phase 2. The hierarchies are random and need not make sense: pages
// of parts with nodes, links, bounds of their own for the voxel branch, portals into other parts, pages that are not in, and tests against
// the frustum and the depth that say anything, but the same thing to the same question. So the walks have to agree by what they ask, not
// because a sane scene hides the difference.
//
//   agree   raster's and rays' clusters, voxels, instances with another's clusters, what phase 2 gets and draws, the pages asked for and
//           those kept for raster are the same. Rays keep, if they may, what a view of theirs that streams keeps, and ask for nothing. Raster asks its camera as often as alone. The walk reads no more nodes than the two together.
//           Where levels are missing, that is reported
//           With routes, the clusters that do not write depth are in the late list, and nothing else changes
//   placements  placements that select the same cut of a part list it once, for the first; the others take it from there. In parts of
//           many groups, with placements anywhere, turned, scaled and sheared, each has what it has when it is walked
//   faults  each fault of clodwalk_faults.h, put into the shaders, is noticed
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <span>
#include <string>

#define CLOD_ROOT_CONSTANT_SLOTS_H // only the layout of a buffer
#include <ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h>

#include "clodwalk_faults.h"
#include "clodwalk_world.h"

namespace clodwalk_test {

std::vector<Walk>& Walks()
{
	static std::vector<Walk> walks;
	return walks;
}

namespace {

// The pages' layout: format/clod_page.format.jsonc, in the words that the walk reads.
constexpr uint32_t kPageWords = 2048u; // two of the pool's pages
constexpr uint32_t kFirstNode = 128u, kMaxNodes = 24u, kFirstLink = 1664u, kMaxLinks = 60u, kFirstBoundary = 3584u, kMaxBoundaries = 12u;
constexpr uint32_t kFirstInstance = 3968u, kMaxInstances = 6u, kFirstPortal = 4352u, kMaxPortals = 8u, kFirstCluster = 4480u, kClusters = 16u;
constexpr uint32_t kClusterStride = 64u, kDirectory = 5568u, kReferences = 8u;
constexpr uint32_t kTriangleMagic = 0x4C435254u, kUnloadable = 0x80000000u, kNoSource = 0xFFFFu;
constexpr uint32_t kPoolBufferBits = 18u;
constexpr uint32_t kProjection = 4u + 3u * 16u; // in the camera
constexpr uint32_t kTraced = 1u, kVoxelsStandIn = 2u; // flags of a node

struct Random {
	std::mt19937 engine;
	uint32_t Below(uint32_t n) { return static_cast<uint32_t>(engine() % n); }
	bool Chance(uint32_t percent) { return Below(100u) < percent; }
	float Real(float low, float high) { return low + (high - low) * static_cast<float>(Below(1u << 16u)) / 65536.0f; }
};

struct Page {
	std::vector<uint32_t> words = std::vector<uint32_t>(kPageWords);
	uint32_t address = 0, nodes = 0, links = 0, boundaries = 0, instances = 0, portals = 0;
	uint32_t& At(uint32_t byte) { return words[byte / 4u]; }
	void Put(uint32_t byte, float v) { At(byte) = asuint(v); }
};
struct CutGroup { // a row of CLod::CutGroups
	float sphere[4] = {};
	float error = 0.0f;
};
struct Part {
	std::vector<Page> pages;
	std::vector<std::pair<uint32_t, uint32_t>> nodes; // entry and block
};

class Builder {
public:
	// `routes`: some draws have materials that do not write depth.
	Builder(World& world, uint32_t seed, bool routes) : m_world(world), m_routes(routes) { m_random.engine.seed(seed); }

	// everythingIn: no page is missing.
	void Build(uint32_t seed, bool everythingIn = false)
	{
		World& w = m_world;
		w.seed = seed;
		const uint32_t often[] = { 0u, 10u, 30u, 60u, 100u };
		for (uint32_t& percent : w.percent) percent = often[m_random.Below(4u)];
		w.percent[static_cast<uint32_t>(Test::ObjectFrustum)] = m_random.Below(50u);
		w.percent[static_cast<uint32_t>(Test::ObjectDepth)] = m_random.Below(50u);
		w.errorThreshold = 1.0f;
		w.errorChannel = m_random.Chance(60) ? 0u : 1u + m_random.Below(2u);
		w.appearanceWeight = m_random.Chance(70) ? 0.0f : 0.5f;
		w.forcedLevel = m_random.Chance(6) ? m_random.Below(4u) : 0xFFFFFFFFu;
		w.expansion = 1u << m_random.Below(7u);
		w.capacity = 1u << 16u;
		w.levels = 40u;
		w.raysKeepPages = seed % 4u != 0u;

		m_parts.resize(2u + m_random.Below(7u));
		uint32_t place = 0u;
		for (Part& part : m_parts) {
			part.pages.resize(1u + m_random.Below(6u));
			for (Page& page : part.pages) {
				++place;
				page.address = (place & 1u) << kPoolBufferBits | place * 2u;
			}
		}
		for (uint32_t part = static_cast<uint32_t>(m_parts.size()); part-- > 0u;) BuildPart(part);
		Store(place, everythingIn);
		BuildDraws();
	}

	// Each draw places one part through portals that rays take at any distance; the part is one leaf, which every view selects.
	void BuildPlacements(uint32_t draws, uint32_t placements)
	{
		World& w = m_world;
		std::ranges::fill(w.percent, 0u); // nothing is hidden
		w.percent[static_cast<uint32_t>(Test::Displaced)] = 50u; // of a displaced draw
		w.capacity = 1u << 16u;
		w.levels = 8u;
		m_parts.resize(2u);
		for (uint32_t index = 0u; index < 2u; ++index) {
			m_parts[index].pages.resize(1u);
			m_parts[index].pages[0].address = (index + 1u) * 2u;
			for (uint32_t& reference : m_references[index]) reference = 1u;
		}
		const auto node = [](Page& page, uint32_t block, uint32_t word, uint32_t content) {
			page.At(block * 64u) = word;
			page.At(block * 64u + 4u) = content;
			for (const uint32_t sphere : { 16u, 32u }) page.Put(block * 64u + sphere + 12u, 1.0f);
			for (uint32_t channel = 0u; channel < 3u; ++channel) page.Put(block * 64u + 48u + channel * 4u, 3.0e38f);
		};
		constexpr uint32_t kBothBranches = 3u << 2u;
		Page& root = m_parts[0].pages[0];
		root.nodes = 1u + placements;
		node(root, 2u, placements << 5u, 3u);
		root.At(kFirstLink + 12u) = asuint(1.0f); // one link, without an error: far away
		root.At(kFirstLink + 28u) = 1u << 15u;
		for (uint32_t i = 0u; i < placements; ++i) {
			node(root, 3u + i, 3u | kBothBranches | (kTraced | kVoxelsStandIn) << 9u, i);
			root.At(kFirstInstance + i * 64u + 48u) = 1u;
			root.At(kFirstPortal + i * 16u) = i | (1u | 1u << 15u) << 16u;
			root.At(kFirstPortal + i * 16u + 4u) = 2u;
			root.At(kFirstPortal + i * 16u + 8u) = kNoSource | kNoSource << 16u;
		}
		Page& leaf = m_parts[1].pages[0];
		leaf.nodes = 1u;
		node(leaf, 2u, 1u | kBothBranches | kTraced << 9u, 0u);
		leaf.At(2u * 64u + 8u) = kClusters << 16u;
		for (uint32_t index = 0u; index < 2u; ++index) Headers(index);
		Store(4u, true);
		w.draws.clear();
		w.heap[kDraws].clear();
		for (uint32_t i = 0u; i < draws; ++i) {
			Draw draw;
			for (uint32_t axis = 0u; axis < 3u; ++axis) (&draw.model[axis].x)[axis] = 1.0f;
			draw.model[3] = { static_cast<float>(i) * 20.0f, 0.0f, -500.0f, 1.0f };
			draw.covered = true;
			w.draws.push_back(draw);
			w.heap[kDraws].insert(w.heap[kDraws].end(), { i, 1u });
		}
		w.rasterDraws = draws;
		w.lateDraws = 0u;
		w.heap[kLateDraws].assign(2u, 0u);
		w.heap[kGenerations].assign(draws, 1u);
		SetCoarse(true);
	}
	// What the store writes for the placed part: that every view selects its one group. Without it, each placement is walked.
	void SetCoarse(bool known)
	{
		std::vector<uint32_t>& metadata = m_world.heap[kMetadata];
		m_world.heap[kCutGroups].clear();
		for (uint32_t index = 0u; index < 2u; ++index) {
			SetCutGroups(index, index == 1u && known ? std::vector<CutGroup>{ { { 0.0f, 0.0f, 0.0f, 1.0f }, 3.0e38f } } : std::vector<CutGroup>{}, 0u);
			metadata[index * 16u + 13u] = 0u;
		}
	}

	// Draws of two parts with many groups, and of one that places both, anywhere around the camera and with any matrix. A node's bounds
	// hold what is below it, and its error is the largest there. Some pages are not in. What the walk asks of a cluster's finer group is what
	// it asks of that group itself, as in a cache. leaveOut: the store leaves out groups.
	void BuildCuts(uint32_t seed, bool leaveOut)
	{
		World& w = m_world;
		w.seed = seed;
		std::ranges::fill(w.percent, 0u);
		w.errorThreshold = 1.0f;
		w.errorChannel = 0u;
		w.appearanceWeight = 0.0f;
		w.forcedLevel = 0xFFFFFFFFu;
		w.capacity = 1u << 16u;
		w.levels = 12u;
		m_parts.resize(3u);
		uint32_t place = 0u;
		for (Part& part : m_parts) {
			part.pages.resize(&part == m_parts.data() ? 1u : 4u);
			for (Page& page : part.pages) page.address = ++place * 2u;
		}
		for (uint32_t index = 0u; index < 3u; ++index) {
			for (uint32_t reference = 0u; reference < kReferences; ++reference) m_references[index][reference] = 1u + reference % 2u;
		}
		const auto node = [](Page& page, uint32_t block, uint32_t word, uint32_t content, const CutGroup& bounds) {
			const uint32_t at = block * 64u;
			page.At(at) = word;
			page.At(at + 4u) = content;
			for (uint32_t i = 0u; i < 4u; ++i) page.Put(at + 16u + i * 4u, bounds.sphere[i]), page.Put(at + 32u + i * 4u, bounds.sphere[i]);
			for (uint32_t channel = 0u; channel < 3u; ++channel) page.Put(at + 48u + channel * 4u, bounds.error);
		};
		constexpr uint32_t kBothBranches = 3u << 2u;
		const CutGroup always{ { 0.0f, 0.0f, 0.0f, 20.0f }, 3.0e38f };
		Page& root = m_parts[0].pages[0];
		root.nodes = 1u + kMaxInstances;
		node(root, 2u, kMaxInstances << 5u, 3u, always);
		root.At(kFirstLink + 12u) = asuint(1.0f); // one link, without an error: far away
		root.At(kFirstLink + 28u) = 1u << 15u;
		for (uint32_t i = 0u; i < kMaxInstances; ++i) {
			node(root, 3u + i, 3u | kBothBranches | (kTraced | kVoxelsStandIn) << 9u, i, always);
			root.At(kFirstInstance + i * 64u + 48u) = 1u + i % 2u;
			root.At(kFirstPortal + i * 16u) = i | (1u | 1u << 15u) << 16u;
			root.At(kFirstPortal + i * 16u + 4u) = 2u;
			root.At(kFirstPortal + i * 16u + 8u) = kNoSource | kNoSource << 16u;
		}
		std::vector<CutGroup> cuts[3];
		for (uint32_t index = 1u; index < 3u; ++index) {
			Part& part = m_parts[index];
			std::vector<CutGroup>& groups = cuts[index];
			const uint32_t inner = 2u + m_random.Below(5u);
			part.pages[0].nodes = 1u + inner;
			for (uint32_t i = 0u; i < inner; ++i) {
				const uint32_t leaves = 1u + m_random.Below(6u), entry = 1u + i % 3u, block = 2u + part.pages[entry].nodes;
				part.pages[entry].nodes += leaves;
				const CutGroup around{ { m_random.Real(-7.0f, 7.0f), m_random.Real(-7.0f, 7.0f), m_random.Real(-7.0f, 7.0f) } };
				CutGroup above = around;
				for (uint32_t leaf = 0u; leaf < leaves; ++leaf) {
					CutGroup group = around;
					float away = 0.0f;
					for (uint32_t axis = 0u; axis < 3u; ++axis) {
						const float by = m_random.Real(-1.0f, 1.0f);
						group.sphere[axis] += by;
						away += by * by;
					}
					group.sphere[3] = m_random.Real(0.2f, 2.0f);
					group.error = m_random.Chance(10) && !groups.empty() ? groups[m_random.Below(static_cast<uint32_t>(groups.size()))].error
						: m_random.Chance(8) ? 1.0e20f : m_random.Chance(5) ? 0.0f : Error();
					above.sphere[3] = (std::max)(above.sphere[3], (std::sqrt(away) + group.sphere[3]) * 1.00001f);
					above.error = (std::max)(above.error, group.error);
					groups.push_back(group);
					node(part.pages[entry], block + leaf, 1u | kBothBranches | kTraced << 9u, entry << 16u, group);
					part.pages[entry].At((block + leaf) * 64u + 8u) = m_random.Below(kClusters - 2u) | (1u + m_random.Below(2u)) << 16u;
				}
				node(part.pages[0], 3u + i, leaves << 5u | kBothBranches, block | entry << 9u, above);
			}
			node(part.pages[0], 2u, inner << 5u | kBothBranches, 3u, always);
		}
		for (uint32_t index = 0u; index < 3u; ++index) Headers(index);
		for (uint32_t index = 1u; index < 3u; ++index) {
			for (uint32_t entry = 1u; entry < 4u; ++entry) {
				Page& page = m_parts[index].pages[entry];
				for (uint32_t cluster = 0u; cluster < kClusters; ++cluster) {
					const uint32_t at = kFirstLink + page.links * 32u;
					page.At(kFirstCluster + cluster * kClusterStride + 28u) = 0u;
					if (m_random.Chance(20)) continue; // the most detailed
					const CutGroup& finer = cuts[index][m_random.Below(static_cast<uint32_t>(cuts[index].size()))];
					for (uint32_t i = 0u; i < 4u; ++i) page.Put(at + i * 4u, finer.sphere[i]);
					for (uint32_t channel = 0u; channel < 3u; ++channel) page.Put(at + 16u + channel * 4u, finer.error);
					page.At(at + 28u) = 1u + m_random.Below(3u);
					page.At(kFirstCluster + cluster * kClusterStride + 28u) = (++page.links | 1u << 15u) << 16u;
				}
			}
		}
		Store(place, true);
		for (uint32_t index = 1u; index < 3u; ++index) {
			for (uint32_t entry = 1u; entry < 4u; ++entry) {
				if (m_random.Chance(12)) SetIn(index, entry, false);
			}
		}

		w.draws.clear();
		w.heap[kDraws].clear();
		constexpr uint32_t kDrawCount = 300u;
		for (uint32_t i = 0u; i < kDrawCount; ++i) {
			Draw draw;
			draw.part = m_random.Below(3u);
			draw.covered = true;
			const uint32_t kind = m_random.Below(5u); // as the part is, scaled, turned, anything, or drawn out along a diagonal
			const float scale = kind == 0u ? 1.0f : std::exp2(m_random.Real(-2.0f, 2.0f)), turn = kind < 2u ? 0.0f : m_random.Real(0.0f, 6.283f);
			draw.model[0] = { scale * std::cos(turn), 0.0f, scale * std::sin(turn), 0.0f };
			draw.model[1] = { 0.0f, scale, 0.0f, 0.0f };
			draw.model[2] = { -scale * std::sin(turn), 0.0f, scale * std::cos(turn), 0.0f };
			if (kind == 4u) {
				for (uint32_t axis = 0u; axis < 3u; ++axis) draw.model[axis] = { scale * 0.57f, scale * 0.57f, scale * 0.57f, 0.0f };
			}
			if (kind >= 3u) {
				for (uint32_t axis = 0u; axis < 3u; ++axis) {
					for (uint32_t to = 0u; to < 3u; ++to) (&draw.model[axis].x)[to] += m_random.Real(-0.8f, 0.8f) * (kind == 3u ? scale : scale * 0.1f);
				}
			}
			const float range = std::exp2(m_random.Real(3.0f, 10.0f));
			draw.model[3] = { m_random.Real(-range, range), m_random.Real(-range, range), m_random.Real(-range, range * 0.3f), 1.0f };
			w.draws.push_back(draw);
			w.heap[kDraws].insert(w.heap[kDraws].end(), { i, 1u });
		}
		w.rasterDraws = kDrawCount;
		w.lateDraws = 0u;
		w.heap[kLateDraws].assign(2u, 0u);
		w.heap[kGenerations].assign(kDrawCount, 1u);

		w.heap[kCutGroups].assign(5u * m_random.Below(4u), asuint(1.0f)); // another part's
		SetCutGroups(0u, {}, 0u);
		for (uint32_t index = 1u; index < 3u; ++index) {
			SetCutGroups(index, cuts[index], leaveOut ? m_random.Below(static_cast<uint32_t>(cuts[index].size())) : 0u);
		}
	}
	// Each instance is walked.
	void ForgetCuts()
	{
		for (uint32_t index = 0u; index < m_parts.size(); ++index) m_world.heap[kMetadata][index * 16u + 5u] = 0u;
	}

	uint32_t PartCount() const { return static_cast<uint32_t>(m_parts.size()); }
	uint32_t EntryCount(uint32_t part) const { return static_cast<uint32_t>(m_parts[part].pages.size()); }
	uint32_t Address(uint32_t part, uint32_t entry) const { return m_parts[part].pages[entry].address; }
	// Not of a root page, which is not in its own directory.
	void SetIn(uint32_t part, uint32_t entry, bool in)
	{
		const uint32_t root = Address(part, 0u);
		m_world.heap[kSlab0 + (root >> kPoolBufferBits)][(root & ((1u << kPoolBufferBits) - 1u)) * 1024u + kDirectory / 4u + entry] = in ? Address(part, entry) : 0u;
	}

private:
	// The part's rows, as the store makes them (CLodCutGroups.cpp), without the leftOut smallest errors.
	void SetCutGroups(uint32_t part, std::vector<CutGroup> groups, uint32_t leftOut)
	{
		uint32_t* row = m_world.heap[kMetadata].data() + part * 16u;
		std::vector<uint32_t>& words = m_world.heap[kCutGroups];
		float low[3] = { 1.0e9f, 1.0e9f, 1.0e9f }, high[3] = { -1.0e9f, -1.0e9f, -1.0e9f }, center[3] = {}, radius = 0.0f;
		for (const CutGroup& group : groups) {
			for (uint32_t axis = 0u; axis < 3u; ++axis) low[axis] = (std::min)(low[axis], group.sphere[axis]), high[axis] = (std::max)(high[axis], group.sphere[axis]);
		}
		for (uint32_t axis = 0u; axis < 3u; ++axis) center[axis] = groups.empty() ? 0.0f : (low[axis] + high[axis]) * 0.5f;
		for (const CutGroup& group : groups) {
			const float3 away(group.sphere[0] - center[0], group.sphere[1] - center[1], group.sphere[2] - center[2]);
			radius = (std::max)(radius, length(away) + group.sphere[3]);
		}
		std::ranges::stable_sort(groups, {}, &CutGroup::error);
		for (uint32_t axis = 0u; axis < 3u; ++axis) row[axis] = asuint(center[axis]);
		row[3] = asuint(radius);
		row[4] = static_cast<uint32_t>(words.size() / 5u);
		row[5] = static_cast<uint32_t>(groups.size() - leftOut) | (leftOut != 0u ? 1u << 31u : 0u);
		for (const CutGroup& group : std::span(groups).subspan(leftOut)) {
			for (const float v : group.sphere) words.push_back(asuint(v));
			words.push_back(asuint(group.error));
		}
	}

	float Error() { return std::exp2(m_random.Real(-1.0f, 9.0f)); }

	void Bounds(Page& page, uint32_t at)
	{
		for (uint32_t axis = 0u; axis < 3u; ++axis) page.Put(at + axis * 4u, m_random.Real(-8.0f, 8.0f));
		page.Put(at + 12u, m_random.Real(0.5f, 3.0f));
	}
	void Errors(Page& page, uint32_t at)
	{
		for (uint32_t channel = 0u; channel < 3u; ++channel) page.Put(at + channel * 4u, m_random.Chance(3) ? 3.0e38f : Error());
	}

	// A link's name; 0 where the page has no room for it.
	uint32_t Link(uint32_t part, Page& page)
	{
		const uint32_t targets = m_random.Chance(70) ? 1u : 1u + m_random.Below(16u);
		const uint32_t records = 1u + (targets + 6u) / 8u;
		const bool voxels = m_random.Chance(35);
		if (page.links + records * (voxels ? 2u : 1u) > kMaxLinks) return 0u;
		const uint32_t name = (page.links + 1u) | (targets - 1u) << 10u | (voxels ? 1u << 14u : 0u) | (m_random.Chance(65) ? 1u << 15u : 0u);
		for (uint32_t branch = 0u; branch < (voxels ? 2u : 1u); ++branch) {
			const uint32_t at = kFirstLink + page.links * 32u;
			Bounds(page, at);
			Errors(page, at + 16u);
			for (uint32_t target = 0u; target < targets; ++target) {
				const uint32_t reference = m_random.Chance(75) ? 0u : 1u + m_random.Below(kReferences);
				const uint32_t other = reference == 0u ? part : m_references[part % 16u][reference - 1u];
				page.At(at + 28u + target * 4u) = m_random.Below(static_cast<uint32_t>(m_parts[other].pages.size())) | reference << 15u;
			}
			page.links += records;
		}
		return name;
	}

	bool Siblings(Part& part, uint32_t count, uint32_t& entry, uint32_t& block)
	{
		const uint32_t first = m_random.Below(static_cast<uint32_t>(part.pages.size()));
		for (uint32_t i = 0u; i < part.pages.size(); ++i) {
			entry = (first + i) % static_cast<uint32_t>(part.pages.size());
			Page& page = part.pages[entry];
			if (page.nodes + count > kMaxNodes) continue;
			block = 2u + page.nodes;
			page.nodes += count;
			return true;
		}
		return false;
	}

	// Returns the branches of what is below, which an internal node names.
	uint32_t Node(uint32_t partIndex, uint32_t entry, uint32_t block, uint32_t depth)
	{
		Part& part = m_parts[partIndex];
		Page& page = part.pages[entry];
		const uint32_t at = block * 64u;
		part.nodes.emplace_back(entry, block);
		page.At(at + 12u) = partIndex << 16u | static_cast<uint32_t>(part.nodes.size()); // the group
		Bounds(page, at + 16u);
		Bounds(page, at + 32u);
		Errors(page, at + 48u);

		const uint32_t children = 1u + m_random.Below(8u);
		uint32_t childEntry = 0u, childBlock = 0u;
		if (m_random.Chance(depth == 0u ? 90u : depth < 5u ? 45u : 0u) && Siblings(part, children, childEntry, childBlock)) {
			page.At(at) = children << 5u;
			page.At(at + 4u) = childBlock | childEntry << 9u;
			// What is above others mostly has their error or more.
			if (m_random.Chance(80)) {
				for (uint32_t channel = 0u; channel < 3u; ++channel) page.Put(at + 48u + channel * 4u, 3.0e38f);
			}
			uint32_t below = 0u;
			for (uint32_t child = 0u; child < children; ++child) below |= Node(partIndex, childEntry, childBlock + child, depth + 1u);
			page.At(at) |= below << 2u;
			return below;
		}
		uint32_t flags = 0u;
		for (const uint32_t percent : { 75u, 30u, 30u, 20u, 20u }) flags = flags << 1u | (m_random.Chance(percent) ? 1u : 0u);
		flags = (flags >> 4u & 1u) | (flags >> 3u & 1u) << 1u | (flags >> 2u & 1u) << 2u | (flags >> 1u & 1u) << 3u | (flags & 1u) << 4u;
		uint32_t boundary = 0u;
		if (m_random.Chance(35) && page.boundaries < kMaxBoundaries) {
			const uint32_t record = kFirstBoundary + page.boundaries++ * 32u;
			Bounds(page, record);
			Errors(page, record + 16u);
			boundary = page.boundaries;
		}
		const uint32_t branches = m_random.Chance(50) ? 3u : 1u + m_random.Below(2u);
		const uint32_t common = branches << 2u | flags << 9u | m_random.Below(4u) << 16u | boundary << 22u;
		if (partIndex + 1u < m_parts.size() && page.portals < kMaxPortals && page.instances < kMaxInstances && m_random.Chance(40)) {
			const uint32_t reference = 1u + m_random.Below(kReferences);
			const Part& target = m_parts[m_references[partIndex % 16u][reference - 1u]];
			const auto [nodeEntry, nodeBlock] = target.nodes[m_random.Chance(50) ? 0u : m_random.Below(static_cast<uint32_t>(target.nodes.size()))];
			page.At(kFirstInstance + page.instances * 64u + 48u) = reference;
			const uint32_t source = m_random.Chance(20) ? kNoSource : m_random.Below(static_cast<uint32_t>(part.pages.size()));
			const uint32_t voxelSource = m_random.Chance(60) ? source : m_random.Below(static_cast<uint32_t>(part.pages.size()));
			const uint32_t record = kFirstPortal + page.portals * 16u;
			page.At(record) = page.instances++ | Link(partIndex, page) << 16u;
			page.At(record + 4u) = nodeBlock | nodeEntry << 9u;
			page.At(record + 8u) = source | voxelSource << 16u;
			page.At(at) = 3u | common;
			page.At(at + 4u) = page.portals++;
			return branches;
		}
		page.At(at) = (m_random.Chance(branches == 1u ? 0u : branches == 2u ? 70u : 10u) ? 2u : 1u) | common;
		const uint32_t first = m_random.Below(kClusters);
		page.At(at + 4u) = m_random.Below(static_cast<uint32_t>(part.pages.size())) << 16u; // its run's entry
		page.At(at + 8u) = first | (1u + m_random.Below(kClusters - first)) << 16u;
		page.At(at + 60u) = (m_random.Chance(30) ? Link(partIndex, page) : 0u) | (m_random.Chance(60) ? Link(partIndex, page) : 0u) << 16u;
		return branches;
	}

	void BuildPart(uint32_t index)
	{
		Part& part = m_parts[index];
		for (uint32_t& reference : m_references[index % 16u]) {
			const uint32_t count = static_cast<uint32_t>(m_parts.size());
			reference = index + 1u < count ? index + 1u + m_random.Below(count - index - 1u) : index;
		}
		part.pages[0].nodes = 1u;
		Node(index, 0u, 2u, 0u);
		Headers(index);
	}

	void Headers(uint32_t index)
	{
		Part& part = m_parts[index];
		for (uint32_t entry = 0u; entry < part.pages.size(); ++entry) {
			Page& page = part.pages[entry];
			page.At(0u) = kTriangleMagic;
			page.At(4u) = kClusters;
			page.At(8u) = kFirstCluster;
			page.At(64u) = index;
			page.At(76u) = entry | (entry == 0u ? 1u : 0u) << 16u;
			page.At(84u) = kDirectory / 16u | page.nodes << 16u;
			page.At(64u + 32u) = kFirstBoundary / 16u;
			page.At(64u + 36u) = kFirstInstance / 16u;
			page.At(64u + 40u) = kFirstPortal / 16u;
			page.At(64u + 52u) = kFirstLink / 16u;
			for (uint32_t cluster = 0u; cluster < kClusters; ++cluster) {
				Bounds(page, kFirstCluster + cluster * kClusterStride);
				page.At(kFirstCluster + cluster * kClusterStride + 28u) = (m_random.Chance(30) ? Link(index, page) : 0u) << 16u;
			}
		}
	}

	// Which pages are in, and all of it in the heap.
	void Store(uint32_t pages, bool everythingIn)
	{
		World& w = m_world;
		const uint32_t allIn = m_random.Chance(25) || everythingIn ? 100u : 88u;
		std::vector<uint32_t>& roots = w.heap[kRootPages];
		std::vector<uint32_t>& metadata = w.heap[kMetadata];
		roots.assign(m_parts.size(), 0u);
		metadata.assign(m_parts.size() * 16u, 0u);
		w.heap[kCutGroups].clear();
		for (const uint32_t slab : { kSlab0, kSlab1 }) w.heap[slab].assign((pages * 2u + 2u) * 1024u, 0u);
		for (uint32_t index = 0u; index < m_parts.size(); ++index) {
			Part& part = m_parts[index];
			Page& root = part.pages[0];
			for (uint32_t entry = 0u; entry < part.pages.size(); ++entry) {
				const uint32_t word = m_random.Chance(allIn) ? part.pages[entry].address : m_random.Chance(20) ? kUnloadable : 0u;
				if (entry == 0u) roots[index] = word;
				else root.At(kDirectory + entry * 4u) = word;
			}
			for (uint32_t reference = 1u; reference <= kReferences; ++reference) {
				const uint32_t other = m_references[index % 16u][reference - 1u];
				root.At(kDirectory - reference * 8u) = other;
				root.At(kDirectory - reference * 8u + 4u) = other + 1u;
			}
			for (Page& page : part.pages) {
				const uint32_t slab = kSlab0 + (page.address >> kPoolBufferBits);
				std::ranges::copy(page.words, w.heap[slab].begin() + (page.address & ((1u << kPoolBufferBits) - 1u)) * 1024u);
			}
			uint32_t* row = metadata.data() + index * 16u;
			// Not the groups that the nodes have: the walks only have to take the same from it.
			std::vector<CutGroup> groups(m_random.Chance(40) ? 1u : 1u + m_random.Below(8u), CutGroup{ { 0.0f, 0.0f, 0.0f, 10.0f }, 1.0e30f });
			for (size_t i = 1u; i < groups.size(); ++i) groups[i].error = Error();
			SetCutGroups(index, groups, 0u);
			row[6] = 4u; // levels
			row[11] = index + 1u;
			row[13] = m_random.Chance(25) ? 2u : 0u; // CLOD_MESH_FLAG_NODE_SKINNING
		}
	}

	void BuildDraws()
	{
		World& w = m_world;
		w.draws.clear();
		const uint32_t count = 2u + m_random.Below(20u);
		for (uint32_t i = 0u; i < count; ++i) {
			Draw draw;
			draw.part = m_random.Below(static_cast<uint32_t>(m_parts.size()));
			const float scale = m_random.Real(0.5f, 2.0f);
			for (uint32_t axis = 0u; axis < 3u; ++axis) (&draw.model[axis].x)[axis] = scale;
			draw.model[3] = { m_random.Real(-60.0f, 60.0f), m_random.Real(-10.0f, 10.0f), m_random.Real(-90.0f, 20.0f), 1.0f };
			if (m_random.Chance(8)) draw.model[3].z = 20000.0f;
			draw.covered = m_random.Chance(85);
			draw.displaced = m_random.Chance(20);
			w.draws.push_back(draw);
		}
		w.lateDraws = m_routes ? m_random.Below(1u + count / 2u) : 0u;
		w.rasterDraws = count - w.lateDraws;
		for (uint32_t i = w.rasterDraws; i < count; ++i) w.draws[i].late = 1u + m_random.Below(2u);
		w.heap[kDraws].clear();
		w.heap[kLateDraws].clear();
		for (uint32_t i = 0u; i < count; ++i) {
			std::vector<uint32_t>& list = w.heap[i < w.rasterDraws ? kDraws : kLateDraws];
			list.insert(list.end(), { i, 1u });
		}
		w.heap[kLateDraws].resize(w.heap[kLateDraws].size() + 2u);
		w.heap[kGenerations].assign(count, 1u);
	}

	World& m_world;
	bool m_routes;
	Random m_random;
	std::vector<Part> m_parts;
	uint32_t m_references[16][kReferences] = {};
};

// The parts of the world that are the same in every scene.
void Prepare(World& w)
{
	w.heap[kFrame].assign(16u, 0u);
	w.heap[kFrame][12] = kSlab0;
	w.heap[kUsedPages].assign(1u << 15u, 0u);
	w.heap[kRequests].assign(4u << 16u, 0u);
	w.heap[kRequestKeys].assign(1u << 16u, 0u);
	w.heap[kRuntimeState].assign(4u, 0u);
	w.heap[kDepths] = { 0u, 1u, 0u, 0u };
	w.heap[kReplay].assign(((32u << 20u) + (28u << 16u)) / 4u, 0u);
	w.heap[kReplayState].assign(10u, 0u);
	w.heap[kRequestCounter].assign(1u + 12u, 0u); // and what the lists were asked to take
	for (const uint32_t counter : { kNodeCountA, kNodeCountB, kLeafCount, kRunCount, kVoxelLeafCount }) w.heap[counter].assign(1u, 0u);
	for (const uint32_t list : { kNodesA, kNodesB, kLeaves, kVoxelLeaves }) w.heap[list].assign(3u << 16u, 0u);
	w.heap[kRuns].assign(5u << 16u, 0u);
	w.heap[kCoarseCut].assign(CLOD_RT_COARSE_BUFFER_BYTES / 4u, 0u);
	// The camera, at the origin without a turn. It looks along -z; its other planes are as far away as can be.
	std::vector<float> camera(4u + 5u * 16u + 6u * 4u + 4u, 0.0f);
	for (uint32_t matrix = 0u; matrix < 5u; ++matrix) {
		for (uint32_t axis = 0u; axis < 4u; ++axis) camera[4u + matrix * 16u + axis * 5u] = 1.0f;
	}
	for (uint32_t plane = 0u; plane < 6u; ++plane) camera[84u + plane * 4u + 3u] = plane == 0u ? 0.0f : 1.0f;
	camera[84u + 2u] = -1.0f;
	w.heap[kCameras].clear();
	for (const float v : camera) w.heap[kCameras].push_back(asuint(v));
}

struct Totals {
	uint64_t late = 0, lateBehindDepth = 0, raster = 0, voxels = 0, rays = 0, coarse = 0, replayed = 0, phase2 = 0, requests = 0, used = 0, separateNodes = 0, nodes = 0, cutOff = 0, seeds = 0, tooLarge = 0;
	uint64_t raysBelowRaster = 0; // of them, rays' clusters that raster has not
};

const Walk& Find(const char* name, uint32_t fault = 0u)
{
	for (const Walk& walk : Walks()) {
		if (std::string(walk.name) == name && walk.fault == fault) return walk;
	}
	std::fprintf(stderr, "no walk %s with fault %u\n", name, fault);
	std::exit(2);
}

std::string Same(const char* what, std::vector<Row> two, std::vector<Row> one)
{
	std::ranges::sort(two);
	std::ranges::sort(one);
	if (two == one) return {};
	size_t at = 0u;
	while (at < two.size() && at < one.size() && two[at] == one[at]) ++at;
	return std::string(what) + ": " + std::to_string(two.size()) + " from two walks, " + std::to_string(one.size()) + " from one, first different " +
		std::to_string(at);
}

// Against raster's walk that knows no routes: every cluster that it draws is in one of the two lists, by its material. The late list has
// what that walk draws where depth hides no cluster by itself, each as often: LateClusterCullPass tests them. Empty when that is so.
std::string CheckRoutes(World& world, const char* rasterName, const Lists& routed, Totals& totals)
{
	const Walk& plain = Find(rasterName);
	Lists all, bare;
	plain.phase1(world, all);
	plain.phase2(world, all);
	world.clusterDepth = false;
	plain.phase1(world, bare);
	plain.phase2(world, bare);
	world.clusterDepth = true;
	if (all.dropped != 0u || bare.dropped != 0u) return {};
	const auto isLate = [&](const Row& row) {
		const Draw& draw = world.draws[row[0]];
		return draw.late == 1u || (draw.late == 2u && world.Says(Test::Late, row[0], row[3], row[4], 0u));
	};
	std::vector<Row> opaque, late;
	std::ranges::copy_if(all.raster, std::back_inserter(opaque), [&](const Row& row) { return !isLate(row); });
	std::ranges::copy_if(bare.raster, std::back_inserter(late), isLate);
	if (const std::string difference = Same("clusters that write depth", opaque, routed.raster); !difference.empty()) return difference;
	if (const std::string difference = Same("voxels with routes", all.voxels, routed.voxels); !difference.empty()) return difference;
	if (const std::string difference = Same("late clusters", late, routed.late); !difference.empty()) return difference;
	totals.late += late.size();
	totals.lateBehindDepth += late.size() + opaque.size() - all.raster.size();
	return {};
}

// Empty when the walk for both gives what the two give.
std::string Check(World& world, const Walk& combined, const char* rasterName, const char* plainName, Totals& totals)
{
	const Walk& raster = Find(rasterName);
	const Walk& rays = Find("rays");
	const Walk& keeping = Find("rays_keeping");
	HlslResource::outOfBounds = 0u;
	Lists rasterFirst, rasterAll, ray, kept, both, bothAll;
	raster.phase1(world, rasterFirst);
	rasterAll = rasterFirst;
	raster.phase2(world, rasterAll);
	rays.phase1(world, ray);
	if (!ray.requests.empty() || std::ranges::any_of(ray.used, [](uint32_t v) { return v != 0u; })) return "the rays' own walk asks for pages";
	keeping.phase1(world, kept);
	combined.phase1(world, both);
	bothAll = both;
	raster.phase2(world, bothAll);
	if (HlslResource::outOfBounds != 0u) return "a read or write outside its resource";
	if (rasterAll.dropped + ray.dropped != 0u) {
		++totals.tooLarge; // portals into portals: more records than the lists hold
		return {};
	}
	if (both.dropped != 0u) return "the walk for both dropped records";

	for (const std::string& difference : { Same("raster's clusters in phase 1", rasterFirst.raster, both.raster), Same("raster's voxels in phase 1", rasterFirst.voxels, both.voxels),
			 Same("rays' clusters", ray.rays, both.rays), Same("instances with another's clusters", ray.coarse, both.coarse),
			 Same("what phase 2 gets", rasterFirst.replayed, both.replayed), Same("pages asked for in phase 1", rasterFirst.requests, both.requests),
			 Same("raster's clusters", rasterAll.raster, bothAll.raster), Same("raster's voxels", rasterAll.voxels, bothAll.voxels),
			 Same("pages asked for", rasterAll.requests, bothAll.requests) }) {
		if (!difference.empty()) return difference;
	}
	if (!Same("", ray.rays, kept.rays).empty()) return "a rays' walk that streams lists other clusters";
	uint32_t more = 0u;
	for (size_t word = 0u; word < both.used.size(); ++word) {
		const uint32_t forRays = world.raysKeepPages ? kept.used[word] : 0u;
		if (both.used[word] != (rasterFirst.used[word] | forRays)) return "pages kept in phase 1";
		if (bothAll.used[word] != (rasterAll.used[word] | forRays)) return "pages kept in phase 2";
		more += static_cast<uint32_t>(std::popcount(forRays & ~rasterFirst.used[word]));
	}
	if (world.raysKeepPages) {
		for (const Row& row : both.rays) {
			if ((both.used[row[3] >> 5u] & 1u << (row[3] & 31u)) == 0u) return "a page of rays' clusters is not kept";
		}
	}
	totals.used += more;
	if (both.rasterTests != rasterFirst.rasterTests) {
		return "raster asks its camera " + std::to_string(both.rasterTests) + " times, alone " + std::to_string(rasterFirst.rasterTests);
	}
	if (!Same("", rasterFirst.late, both.late).empty() || !Same("", rasterAll.late, bothAll.late).empty()) return "the late list";
	if (plainName != nullptr) {
		if (const std::string difference = CheckRoutes(world, plainName, bothAll, totals); !difference.empty()) return difference;
	}
	if (both.nodes > rasterFirst.nodes + ray.nodes) return "more nodes read than by two walks";

	totals.seeds += 1u;
	totals.raster += both.raster.size();
	totals.voxels += both.voxels.size();
	totals.rays += both.rays.size();
	totals.coarse += both.coarse.size();
	totals.replayed += both.replayed.size();
	totals.phase2 += bothAll.raster.size() + bothAll.voxels.size() - both.raster.size() - both.voxels.size();
	totals.requests += both.requests.size();
	totals.separateNodes += rasterFirst.nodes + ray.nodes;
	totals.nodes += both.nodes;
	std::ranges::sort(both.raster);
	for (const Row& row : both.rays) totals.raysBelowRaster += std::ranges::binary_search(both.raster, row) ? 0u : 1u;

	// Too few levels are reported.
	const uint32_t levels = world.levels;
	for (uint32_t few = 1u; few < both.levelsWalked; few += 2u) {
		world.levels = few;
		Lists cut;
		combined.phase1(world, cut);
		++totals.cutOff;
		if (cut.dropped == 0u) {
			world.levels = levels;
			return std::to_string(few) + " of " + std::to_string(both.levelsWalked) + " levels, and nothing says so";
		}
	}
	world.levels = levels;
	return {};
}

constexpr struct {
	const char* combined;
	const char* raster;
	const char* plain; // raster's without routes, for scenes that have materials with some
} kPairs[] = { { "both_voxels", "raster_voxels", nullptr }, { "both_triangles", "raster_triangles", nullptr },
	{ "both_voxels_routes", "raster_voxels_routes", "raster_voxels" }, { "both_triangles_routes", "raster_triangles_routes", "raster_triangles" } };

int Agree(World& world, uint32_t seed, uint32_t count)
{
	for (const auto& [combined, raster, plain] : kPairs) {
		Totals totals;
		for (uint32_t i = 0u; i < count; ++i) {
			Builder(world, seed + i, plain != nullptr).Build(seed + i);
			const std::string difference = Check(world, Find(combined), raster, plain, totals);
			if (!difference.empty()) {
				std::printf("FAIL %s, seed %u: %s\n", combined, seed + i, difference.c_str());
				return 1;
			}
		}
		std::printf("%s: %llu scenes, clusters %llu, voxel leaves %llu, rays %llu (%llu that raster has not), shared instances %llu, replayed %llu, drawn by "
					"phase 2 %llu, pages asked for %llu, nodes read %llu against %llu, cut short %llu times, pages kept for rays alone %llu, late %llu (%llu behind this walk's depth)\n",
			combined, totals.seeds, totals.raster, totals.voxels, totals.rays, totals.raysBelowRaster, totals.coarse, totals.replayed, totals.phase2,
			totals.requests, totals.nodes, totals.separateNodes, totals.cutOff, totals.used, totals.late, totals.lateBehindDepth);
		const bool voxels = std::string(combined).starts_with("both_voxels");
		if (totals.raster == 0u || totals.rays == 0u || totals.raysBelowRaster == 0u || totals.coarse == 0u || totals.replayed == 0u || totals.phase2 == 0u ||
			totals.requests == 0u || totals.cutOff == 0u || totals.used == 0u || totals.tooLarge * 50u > totals.seeds || (voxels && totals.voxels == 0u) ||
			(plain != nullptr && (totals.late == 0u || totals.lateBehindDepth == 0u))) {
			std::printf("BROKEN: the scenes leave something out\n");
			return 2;
		}
	}
	return 0;
}

// A page that nothing uses goes. If that made a view ask for it, it would be read and go for ever while the camera stands still. So with every page
// in, a view uses each page that it would ask for.
int Settles(World& world, uint32_t seed, uint32_t count)
{
	for (const char* name : { "raster_voxels", "raster_triangles", "rays_keeping", "raster_voxels_routes", "raster_triangles_routes" }) {
		const Walk& walk = Find(name);
		const auto look = [&](Lists& lists) {
			walk.phase1(world, lists);
			if (std::string(name) != "rays_keeping") walk.phase2(world, lists);
		};
		uint32_t used = 0u, unused = 0u, asked = 0u;
		for (uint32_t scene = seed; scene < seed + count; ++scene) {
			Builder builder(world, scene, std::string(name).ends_with("_routes"));
			builder.Build(scene, true);
			Lists all;
			look(all);
			if (all.dropped != 0u) continue;
			if (!all.requests.empty()) {
				std::printf("BROKEN: every page is in, and %s, seed %u, asks for one\n", name, scene);
				return 2;
			}
			for (uint32_t part = 0u; part < builder.PartCount(); ++part) {
				for (uint32_t entry = 1u; entry < builder.EntryCount(part); ++entry) {
					const uint32_t address = builder.Address(part, entry);
					const bool isUsed = (all.used[address >> 5u] & 1u << (address & 31u)) != 0u;
					builder.SetIn(part, entry, false);
					Lists without;
					look(without);
					builder.SetIn(part, entry, true);
					if (!isUsed && !without.requests.empty()) {
						std::printf("FAIL %s, seed %u: page %u of part %u is not used, and is asked for once it is gone\n", name, scene, entry, part);
						return 1;
					}
					++(isUsed ? used : unused);
					asked += without.requests.empty() ? 0u : 1u;
				}
			}
		}
		std::printf("%s: %u pages used, %u not; %u asked for once they were gone\n", name, used, unused, asked);
		if (used == 0u || unused == 0u || asked == 0u) {
			std::printf("BROKEN: the scenes leave something out\n");
			return 2;
		}
	}
	return 0;
}

// Rays' clusters of every instance: one that shares has the other's as its own.
std::vector<Row> OfAll(const Lists& shared)
{
	using Instance = std::pair<uint32_t, uint32_t>;
	std::multimap<Instance, Row> walked;
	for (const Row& row : shared.rays) walked.emplace(Instance(row[0], row[1]), row);
	std::vector<Row> all = shared.rays;
	for (const Row& taker : shared.coarse) {
		const auto [begin, end] = walked.equal_range(Instance(taker[2], taker[3]));
		for (auto at = begin; at != end; ++at) all.push_back({ taker[0], taker[1], at->second[2], at->second[3], at->second[4] });
	}
	return all;
}

struct CutTotals {
	uint64_t shared = 0, sharedLeftOut = 0, listed = 0, walked = 0;
};
// Empty when each instance has what it has when all are walked.
std::string CheckCuts(World& world, const Walk& walk, uint32_t seed, CutTotals& totals)
{
	Builder builder(world, seed, false);
	builder.BuildCuts(seed, seed % 3u == 0u);
	constexpr float kProjections[] = { 0.3f, 0.6f, 1.0f, 1.7f, 4.0f }; // of x and y each: views of 28 to 147 degrees
	const auto project = [&](float x, float y) { world.heap[kCameras][kProjection] = asuint(x), world.heap[kCameras][kProjection + 5u] = asuint(y); };
	project(kProjections[seed % 5u], kProjections[seed / 5u % 5u]);
	HlslResource::outOfBounds = 0u;
	Lists shared, walked;
	walk.phase1(world, shared);
	builder.ForgetCuts();
	walk.phase1(world, walked);
	project(1.0f, 1.0f);
	if (HlslResource::outOfBounds != 0u) return "a read or write outside its resource";
	if (shared.dropped + walked.dropped != 0u || !walked.coarse.empty()) return "BROKEN: the scene does not fit, or nothing is walked";
	totals.shared += shared.coarse.size();
	totals.sharedLeftOut += seed % 3u == 0u ? shared.coarse.size() : 0u;
	totals.listed += shared.rays.size();
	totals.walked += walked.rays.size();
	return Same("rays' clusters of all instances", walked.rays, OfAll(shared));
}

int Placements(World& world, uint32_t seed, uint32_t count)
{
	constexpr uint32_t kTrees = 40u, kPlacements = kMaxInstances, kAll = kTrees * kPlacements;
	for (const char* name : { "rays", "both_voxels" }) {
		const Walk& walk = Find(name);
		for (const bool displaced : { false, true }) { // the last draw, whose placements do not have all of the part's clusters
			Builder builder(world, 1u, false);
			builder.BuildPlacements(kTrees, kPlacements);
			world.draws.back().displaced = displaced;
			Lists shared, walked;
			walk.phase1(world, shared);
			builder.SetCoarse(false);
			walk.phase1(world, walked);
			if (!walked.coarse.empty() || (!displaced && walked.rays.size() != size_t{ kAll } * kClusters)) {
				std::printf("BROKEN: %s lists %zu clusters for rays without sharing, and %zu placements share\n", name, walked.rays.size(), walked.coarse.size());
				return 2;
			}
			const uint32_t own = displaced ? kPlacements : 0u; // placements that are walked beside the first
			if (shared.coarse.size() != kAll - 1u - own || shared.rays.size() > size_t{ 1u + own } * kClusters) {
				std::printf("FAIL %s: %u placements of one part, of them %u with clusters of their own, list %zu clusters for rays, and %zu share\n", name, kAll, own,
					shared.rays.size(), shared.coarse.size());
				return 1;
			}
			const std::vector<Row> all = OfAll(shared);
			for (const std::string& difference : { Same("rays' clusters of all placements", walked.rays, all), Same("raster's clusters", walked.raster, shared.raster) }) {
				if (difference.empty()) continue;
				std::printf("FAIL %s: %s\n", name, difference.c_str());
				return 1;
			}
			std::printf("%s: %u placements list %zu clusters for rays, %zu walked one by one\n", name, kAll, shared.rays.size(), walked.rays.size());
		}
		CutTotals totals;
		for (uint32_t scene = seed; scene < seed + count; ++scene) {
			if (const std::string difference = CheckCuts(world, walk, scene, totals); !difference.empty()) {
				std::printf("FAIL %s, cuts of seed %u: %s\n", name, scene, difference.c_str());
				return 1;
			}
		}
		std::printf("%s: %u scenes of parts with many groups list %llu clusters for rays, %llu walked one by one; %llu instances share, %llu of them where the "
					"store leaves out groups\n",
			name, count, totals.listed, totals.walked, totals.shared, totals.sharedLeftOut);
		// Two in five are drawn out askew, and walked where that leaves a group in doubt.
		if (totals.sharedLeftOut == 0u || totals.walked == 0u || totals.listed * 4u > totals.walked * 3u) {
			std::printf("BROKEN: the scenes leave something out\n");
			return 2;
		}
	}
	return 0;
}

int Faults(World& world, uint32_t seed, uint32_t count)
{
	int missed = 0;
	for (uint32_t fault = 1u; fault <= std::size(kFaults); ++fault) {
		const Walk& walk = Find("both_voxels_routes", fault);
		std::string difference;
		uint32_t scenes = 0u;
		for (; scenes < count && difference.empty(); ++scenes) {
			if (kFaults[fault - 1u].cuts) {
				CutTotals totals;
				difference = CheckCuts(world, walk, seed + scenes, totals);
				continue;
			}
			Builder(world, seed + scenes, true).Build(seed + scenes);
			Totals totals;
			difference = Check(world, walk, "raster_voxels_routes", "raster_voxels", totals);
		}
		if (difference.empty()) ++missed;
		std::printf("%s after %u scenes: %s%s%s\n", difference.empty() ? "NOT NOTICED" : "noticed", scenes, kFaults[fault - 1u].name,
			difference.empty() ? "" : " -> ", difference.c_str());
	}
	return missed == 0 ? 0 : 1;
}

} // namespace
} // namespace clodwalk_test

int main(int argc, char** argv)
{
	using namespace clodwalk_test;
	const std::string mode = argc > 1 ? argv[1] : "";
	const uint32_t seed = argc > 2 ? static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 1u;
	const uint32_t count = argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 400u;
	World world;
	Prepare(world);
	if (mode == "agree") return Agree(world, seed, count);
	if (mode == "placements") return Placements(world, seed, count);
	if (mode == "faults") return Faults(world, seed, count);
	if (mode == "settles") return Settles(world, seed, count);
	std::puts("usage: clodwalk_combined_test agree|faults|settles|placements [seed] [count]");
	return 2;
}
