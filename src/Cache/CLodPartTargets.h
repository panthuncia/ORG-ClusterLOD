#pragma once

#include <cfloat>
#include <memory>
#include <vector>

#include <ORGClusterLOD/CLodPartFile.h>

namespace org::clod::CLodCache {

// The error a leaf has for its group's (TraversalNodeErrorFromGroupError): the coarsest groups' is finite in the hierarchy.
inline float LeafErrorOfGroupError(float error) { return error >= FLT_MAX * 0.5f ? 1.0e20f : error; }

// Throws std::runtime_error when a table names something that another does not have.
void CheckPartTables(const ClusterLODPrebuiltData& tables, size_t pageCount);

// The groups that replace the same clusters together with this one, itself included: they follow each other (CLOD_GROUP_FLAG_USED_WITH_NEXT).
// Of tables that CheckPartTables accepts.
std::vector<uint32_t> GroupsUsedTogether(std::span<const ClusterLODGroup> groups, uint32_t group);

// Whether a CLAS can be built of the group's clusters: triangles, and no more of them than one takes.
bool GroupIsTraced(const ClusterLODPrebuiltData& tables, uint32_t group);

// The group whose clusters stand for this one's set in a branch, or -1 for the coarsest.
int32_t CoarserGroup(std::span<const ClusterLODGroup> groups, uint32_t group, uint32_t branch);

// Works out which pages of a part must be in before a portal into it can open: those of the part's cut at the portal's entry error. The
// pages coarser than them are what they wait for themselves.
class PartTargets
{
public:
	static constexpr uint32_t kNoEntry = 0xFFFFFFFFu;
	static constexpr uint32_t kWholePart = 0xFFFFFFFFu;

	struct Entered
	{
		std::vector<uint32_t> entries;    // 0 alone: the base is enough
		std::vector<uint32_t> linkGroups; // whose portals lead on
		bool allTriangles = false;        // that CLAS can be built of
	};

	// Of a part that is not there: every portal names its root page.
	PartTargets() = default;
	// entries: by group, its first page's. tables and index must outlive it.
	PartTargets(const ClusterLODPrebuiltData& tables, const PartIndex& index, std::vector<uint32_t> entries);
	static std::vector<uint32_t> EntriesOf(const ClusterLODPrebuiltData& tables, const PartIndex& index);

	// topNode: where the portal leads, or kWholePart. branch: CLOD_BRANCH_TRIANGLE or CLOD_BRANCH_VOXEL.
	Entered Enter(uint32_t topNode, float entryError, uint32_t branch) const;

	// Whether these entries, the base and all they wait for hold everything that draws at the portal's cut or above it.
	bool Covers(std::span<const uint32_t> entries, uint32_t topNode, float entryError, uint32_t branch) const;
	// The entries, and all they wait for but the base.
	std::vector<uint32_t> WithDependencies(std::span<const uint32_t> entries, uint32_t branch) const;

	std::shared_ptr<const void> owner; // of tables and index, when they are another part's

private:
	// The groups that draw at the cut or above it, and in out the portals' and whether all are triangles.
	std::vector<uint32_t> Drawn(uint32_t topNode, float entryError, uint32_t branch, Entered& out) const;

	const ClusterLODPrebuiltData* m_tables = nullptr;
	const PartIndex* m_index = nullptr;
	std::vector<uint32_t> m_entries;
	std::vector<uint32_t> m_base;
	ClusterLODGroupParents m_parents;
};

}
