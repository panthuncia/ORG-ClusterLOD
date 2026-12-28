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
	uint32_t residentGroups = 0;
	uint32_t residentAllocations = 0;
	uint32_t queuedRequests = 0;
	uint32_t queuedOrInFlightGroups = 0;
	uint32_t dispatchedOrInFlightGroups = 0;
	uint32_t completedResults = 0;
	uint32_t pendingDirectStorageLaunches = 0;
	uint32_t pendingDirectStorageUploads = 0;
	uint32_t ioAdmissionTarget = 0;
	uint32_t ioWorkerCount = 0;
	uint32_t ioTaskBatchSize = 0;
	uint64_t residentAllocationBytes = 0;
	uint64_t completedResultBytes = 0;
	uint64_t totalStreamedBytes = 0;
};

struct CLodRayTracingResidentGroup {
	uint32_t groupGlobalIndex = 0;
	uint32_t groupLocalIndex = 0;
	ClusterLODGroup group{};
	ClusterLODGroupChunk chunk{};
	std::vector<ClusterLODGroupSegment> segments;
	std::vector<PagePool::PageAllocation> pageAllocations;
};

struct CLodRayTracingGroupLookup {
	CLodRayTracingResidentGroup group;
	std::shared_ptr<PagePool> pagePool;
	// The group's streaming state.
	std::shared_ptr<const void> owner;
	// The mesh's .clodbin, beside which its baked opacity micromaps are (CLodOpacityMicromapCache.h). Empty when unknown.
	std::wstring containerPath;
};


struct CLodPrefetchedChildLayout {
	uint32_t groupGlobalIndex = 0;
	CLodCache::GroupPayloadLayoutMetadata layout;
};

enum class CLodDiskStreamingPayloadKind : uint8_t {
	CpuPageBlobs,
	CpuMappedPageViews,
	GpuPagesReady,
	ReusedExistingPages,
};

struct CLodDiskStreamingCompletion {
	uint32_t groupGlobalIndex = 0;
	uint32_t groupsBase = 0;
	uint32_t partIndex = 0; // the owner its pages name
	bool success = false;
	// Without success: the request was dropped (its storage was rebuilt, its mesh is gone), which says nothing about the page.
	bool cancelled = false;
	CLodDiskStreamingPayloadKind payloadKind = CLodDiskStreamingPayloadKind::CpuPageBlobs;
	ClusterLODGroupChunk chunk{};
	std::vector<uint32_t> meshPageIndices;
	std::vector<bool> segmentNeedsFetch;
	std::vector<std::vector<std::byte>> pageBlobs;
	std::shared_ptr<const CLodCache::MappedContainerLease> mappedContainer;
	std::vector<uint32_t> mappedPageBlobSizes;
	std::vector<uint64_t> mappedPageBlobOffsets;
	std::vector<uint32_t> preAllocatedPages;
	std::vector<PagePool::PageAllocation> pageAllocations;
	std::vector<GroupPageMapEntry> pageMapEntries;
	uint64_t generation = 0;
	uint64_t totalStreamedBytes = 0;
	uint64_t ioTaskQueuedNs = 0;
	uint64_t ioTaskStartedNs = 0;
	uint64_t ioTaskCompletedNs = 0;
	uint32_t fetchedPageCount = 0;
	std::string uploadPathLabel;
	std::vector<CLodPrefetchedChildLayout> prefetchedChildLayouts;
};

struct CLodStreamingDomainSnapshot {
	std::vector<CLodActiveGroupRange> activeRanges;
	std::vector<CLodActiveGroupRange> baseRanges;
	std::vector<CLodActiveGroupRange> earlyRanges; // as CLodStreamingDomainEvent's
	uint32_t maxGroupIndex = 0;
	// The parts by name that had no groups when a root named them (CLodStreamingDomainEvent's part events).
	struct Part {
		uint32_t standInGroup = 0;
		bool loaded = false;
		bool failed = false;
		std::vector<CLodActiveGroupRange> baseRanges; // of a loaded one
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
	// ActiveRangeAdded: groups to read before a view asks, at the lowest priority. They are not pinned.
	std::vector<CLodActiveGroupRange> earlyRanges;
	uint32_t priority = 0; // PartLoaded
};

// The parts that CLod loads by name (CLodGeometryStore).
struct CLodPartLoadStats {
	uint32_t named = 0;      // named by a portal of a registered root and not registered by the host
	uint32_t loaded = 0;
	uint32_t failed = 0;
	uint32_t waiting = 0;    // asked for, and not registered yet
	uint64_t tableBytes = 0; // of the loaded ones
};

struct CLodGroupDiskIOBatchRequest {
	uint32_t groupGlobalIndex = 0u;
	std::vector<bool> segmentNeedsFetch;
	std::vector<uint32_t> preAllocatedPages;
	std::vector<uint32_t> childLayoutPrefetchGroups;
	bool deferCpuPayloadCopy = false;
	uint32_t priority = 0u;
	std::optional<CLodCache::GroupPayloadLayoutMetadata> prefetchedLayout;
};

struct CLodGroupStreamingInfo {
	struct ReferencedPageSegment {
		uint32_t meshPageIndex = 0;
		uint32_t sourceGroupLocalIndex = 0;
		uint32_t sourceGroupGlobalIndex = 0;
		uint32_t segmentGlobalIndex = 0;
		ClusterLODGroupSegment segment{};
	};

	ClusterLODRuntimeSummary::GroupChunkHint hint{};
	uint32_t groupsBase = 0;
	uint32_t pageMapBase = 0;
	uint32_t pageCount = 0;
	ClusterLODGroup group{};
	std::vector<ClusterLODGroupSegment> segments;
	std::vector<ReferencedPageSegment> referencedPageSegments;
	std::vector<uint32_t> meshPageIndices;
	std::vector<uint32_t> meshPageBlobSizes;
	uint32_t vertexByteSize = 0;
	bool valid = false;
};

} // namespace org::clod
