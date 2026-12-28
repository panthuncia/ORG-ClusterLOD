#pragma once

// Between a part's tables (ClusterLODPrebuiltData and the builders' pages) and its file: PartEncoder makes the file's pages and index, and
// ValidatePart checks them against each other and against the tables.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <ORGClusterLOD/CLodPartIndex.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>

namespace org::clod::CLodCache {

// What links into a part need of it.
struct ReferencedPart
{
	const ClusterLODPrebuiltData* tables = nullptr; // null: there is no such part
	const PartIndex* index = nullptr;
	std::shared_ptr<const void> owner; // of both
};
// Finds the part a reference names.
using ReferencedPartSource = std::function<ReferencedPart(const ClusterLODExternalPart&)>;

class PartEncoder
{
public:
	// pages: the builders', without part sections or with old ones. Both must outlive the encoder. None, with the reason, for tables that
	// the format cannot hold or that contradict each other.
	static std::unique_ptr<PartEncoder> Create(const ClusterLODPrebuiltData& tables, std::span<const std::vector<std::byte>> pages,
		const ReferencedPartSource& references, std::string& outError);
	~PartEncoder();

	uint32_t EntryCount() const;
	// The page as the file has it. One at a time, so a large part is not in memory twice.
	std::vector<std::byte> Page(uint32_t entry) const;
	// All but the pages' offsets, sizes and checksums, and the content hash, which the writer fills in.
	const PartIndex& Index() const;

private:
	PartEncoder();
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

// What is wrong with an index's own counts and places, or nothing: with none, every place it names is within it. tablePages: the pages the
// part's tables have.
std::string FindIndexError(const PartIndex& index, size_t tablePages);

// A page's content stamp (CLodPartPageHeader).
uint32_t PageContentStamp(std::span<const std::byte> page);

// Checks every rule of the format (docs/clod-unified-parts-plan.md, section 4) and that the tables are what the pages say. Pages may be any
// bytes: whatever is wrong with them is a finding. page: an entry's bytes, empty when they cannot be read, which stay until this returns. references: as for the encoder;
// without it, what is in other parts is not checked. Stops after maxFindings; none means the part is valid.
std::vector<std::string> ValidatePart(const ClusterLODPrebuiltData& tables, const PartIndex& index,
	const std::function<std::span<const std::byte>(uint32_t entry)>& page, const ReferencedPartSource& references = {}, size_t maxFindings = 8);

// A part as its file's pages have it: groups, segments, nodes, portals and part instances are read from the pages, in the numbers the index
// gives them. This is how tools and builders read a finished part (CLodCache::OpenPart); the entry's own tables are the renderer's, until it
// reads the pages too.
// entry gives what no page has: the part's name, size, references and page places, how it was built (a group's depth, method and vertex
// numbers), its parent groups, which the pages have as links, and the tables' node numbers of parts and levels. Pages may be any bytes.
// segmentBounds, groupChunks and groupDiskLocators stay empty. Returns what is wrong, or nothing.
std::string ReadPart(const ClusterLODPrebuiltData& entry, const PartIndex& index, const std::function<std::span<const std::byte>(uint32_t entry)>& page,
	ClusterLODPrebuiltData& out);
// Where what ReadPart gives is not what the entry's tables say.
std::vector<std::string> FindReadDifferences(const ClusterLODPrebuiltData& read, const ClusterLODPrebuiltData& entry);

}
