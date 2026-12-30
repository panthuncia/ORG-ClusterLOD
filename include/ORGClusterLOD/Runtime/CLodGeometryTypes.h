#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <ORGClusterLOD/CLodCache.h>
#include <ORGClusterLOD/ClusterLODBuildTypes.h>
#include <ORGClusterLOD/Runtime/CLodPagePool.h>
#include <ORGClusterLOD/Runtime/CLodPartPages.h>
#include <ORGClusterLOD/ClusterLODShaderTypes.h>
#include <ORGClusterLOD/Runtime/CLodGpuTypes.h>
#include <ORGClusterLOD/Runtime/CLodSceneLayouts.h>

namespace org::clod {
class CLodResidencyStorageDirectory;

struct CLodActiveGroupRange {
	uint32_t groupsBase = 0;
	uint32_t groupCount = 0;
	uint32_t branches = 3u; // pinned ranges: the CLOD_BRANCH_* that pin them (ClusterLODRuntimeSummary::GroupRange)
};

struct CLodStreamingDebugStats {
	uint32_t queuedRequests = 0;
	uint32_t queuedOrInFlightReads = 0;
	uint32_t dispatchedOrInFlightReads = 0;
	uint32_t completedResults = 0;
	uint32_t pendingDirectStorageLaunches = 0;
	uint32_t pendingDirectStorageUploads = 0;
	uint32_t ioAdmissionTarget = 0;
	uint32_t ioWorkerCount = 0;
	uint32_t ioTaskBatchSize = 0;
	uint64_t completedResultBytes = 0;
};

// A run (CLodPageRun) as the part's baked opacity micromaps have it: by group, over all of the group's clusters.
struct CLodRayTracingRun {
	uint32_t groupClusters = 0;
	std::vector<uint32_t> groupOrdinals; // Per cluster of the run: which of its group's it is.
	// The mesh's .clodbin, beside which its baked opacity micromaps are (CLodOpacityMicromapCache.h). Empty when unknown.
	std::wstring containerPath;
};


// A read of a page, or of the pages that are only used together (CLodPartPages::Page::setCount). One that is accepted is answered by exactly
// one CLodPageReadCompletion, whatever happens to it.
struct CLodPageReadRequest {
	uint32_t page = 0; // CLodPackEntryName of the (first) page
	uint32_t priority = 0;
	// The pool's pages to read straight into, one for each page of the set; they stay the read's until it is answered. Empty: the pages are read
	// for the CPU.
	std::vector<uint32_t> poolPages;
};

struct CLodPageReadCompletion {
	uint32_t page = 0; // the request's
	bool success = false;
	// Without success: the request was dropped (its part is gone, the pipeline was reset), which says nothing about the page.
	bool cancelled = false;
	bool inPool = false; // the contents are in the pages of the request
	// Otherwise the contents, for each page of the set, in memory or in the mapped file.
	std::vector<std::vector<std::byte>> pageBlobs;
	std::shared_ptr<const CLodCache::MappedContainerLease> mappedContainer;
	std::vector<uint32_t> mappedPageBlobSizes;
	std::vector<uint64_t> mappedPageBlobOffsets;
	uint32_t directoryByteOffset = 0; // of a root page: where its directory is
	uint64_t bytes = 0;
	uint64_t ioTaskQueuedNs = 0;
	uint64_t ioTaskStartedNs = 0;
	uint64_t ioTaskCompletedNs = 0;
	std::string uploadPathLabel;

	std::span<const std::byte> Content(size_t index) const {
		std::span<const std::byte> bytesOfPage;
		if (index < pageBlobs.size()) bytesOfPage = pageBlobs[index];
		else if (mappedContainer != nullptr && index < mappedPageBlobSizes.size() && index < mappedPageBlobOffsets.size())
			mappedContainer->GetBlob(mappedPageBlobOffsets[index], mappedPageBlobSizes[index], bytesOfPage);
		return bytesOfPage;
	}
};

// A part that is drawn, or can be reached from one that is.
struct CLodStreamedPart {
	uint32_t part = 0; // its CLodMeshMetadata row
	std::shared_ptr<const CLodPartPages> pages; // null for a mesh without a cache file: nothing of it streams
	uint32_t groupsBase = 0;
	uint32_t groupCount = 0;
	bool keepBase = false;                 // something draws the part itself, so its base stays in
	// Pages to read before a view asks, at the lowest priority: also of parts that its embedded parts open.
	struct EarlyPage {
		uint32_t page = 0;     // CLodPackEntryName
		uint32_t branches = 3; // the CLOD_BRANCH_* of the views that need it
	};
	std::vector<EarlyPage> earlyPages;
	// The parts that its pages name by their place in the file (CLOD_PAGE_FORMAT: references), which go into its root page as it comes in.
	std::shared_ptr<const std::vector<CLodPartReference>> references;
};

struct CLodStreamingDomainSnapshot {
	std::vector<CLodActiveGroupRange> activeRanges;
	std::vector<CLodStreamedPart> streamedParts;
	uint32_t maxGroupIndex = 0;
	// The parts by name that had no groups when a root named them (CLodStreamingDomainEvent's part events).
	struct Part {
		uint32_t standInGroup = 0;
		uint32_t standInPart = 0; // its number, which it keeps once it is loaded
		bool loaded = false;
		bool failed = false;
	};
	std::vector<Part> parts;
};

enum class CLodStreamingDomainEventKind : uint8_t {
	SharedMeshAdded,
	ActiveRangeAdded,
	ActiveRangeRemoved,
	FullReset,
	// A part that portals open, but that is not loaded, is named by a group of its own (groupsBase, count 1) that is never resident: what
	// asks for the group asks for the part (ICLodGeometryStorage::RequestCLodPart).
	PartNamed,
	// The part has its groups now: baseRanges are its coarsest, and priority the highest that asked for it (0: nothing did).
	PartLoaded,
	// The part cannot be loaded, or is not the one its portals were built against. It is not tried again.
	PartFailed,
};

struct CLodStreamingDomainEvent {
	CLodStreamingDomainEventKind kind = CLodStreamingDomainEventKind::FullReset;
	uint32_t groupsBase = 0;
	uint32_t groupCount = 0;
	uint32_t maxTraversalDepth = 0;
	// The groups to pin: empty for a mesh that only portals enter. An ActiveRangeAdded for a range that is active already adds these.
	std::vector<CLodActiveGroupRange> baseRanges;
	CLodStreamedPart streamed;    // ActiveRangeAdded; of ActiveRangeRemoved, its number
	uint32_t standInPart = 0;     // of the part events: its number, before and after it is loaded
	uint32_t priority = 0;        // PartLoaded
};

// The parts that CLod loads by name (CLodGeometryStore).
struct CLodPartLoadStats {
	uint32_t named = 0;      // named by a portal of a registered root and not registered by the host
	uint32_t loaded = 0;
	uint32_t failed = 0;
	uint32_t waiting = 0;    // asked for, and not registered yet
	uint64_t tableBytes = 0; // of the loaded ones
};

} // namespace org::clod
