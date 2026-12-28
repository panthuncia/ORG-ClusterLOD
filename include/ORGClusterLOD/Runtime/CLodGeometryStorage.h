#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodGeometryTypes.h>
#include <ORGModuleServices/Modules/FileReadService.h>
#include <ORGClusterLOD/Runtime/CLodPublishedState.h>

namespace org::clod {

// Narrow renderer-scoped storage and residency service used by CLOD streaming.
// It deliberately excludes mesh authoring, scene objects, views and resource
// provider lookup from the streaming worker contract.
class ICLodGeometryStorage {
public:
	virtual ~ICLodGeometryStorage() = default;
	virtual void GetCLodStreamingDomainSnapshot(org::clod::CLodStreamingDomainSnapshot&) const = 0;
	virtual void DrainCLodStreamingDomainEvents(
		std::vector<org::clod::CLodStreamingDomainEvent>&, uint64_t&) = 0;
	// The groups whose clusters refine into a group, in the active branches: it can be resident only while all of them are.
	virtual void GetCLodParentGroups(uint32_t, std::vector<uint32_t>&) const = 0;
	virtual void GetCLodChildGroups(uint32_t, std::vector<uint32_t>&) const = 0;
	// The CLOD_BRANCH_* the views take; parents and children of forked DAGs follow it.
	virtual void SetCLodActiveBranches(uint32_t) = 0;
	virtual org::clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const = 0;
	virtual void ProcessCLodDiskStreamingIO() = 0;
	virtual void DrainCompletedCLodDiskStreamingGroups(
		std::vector<org::clod::CLodDiskStreamingCompletion>&) = 0;
	virtual bool EvictCLodGroupResidency(uint32_t, bool) = 0;
	// Marks a non-resident group in the page map as one that will not be loaded (CLOD_PAGE_MAP_UNLOADABLE_BYTE_OFFSET), for
	// culling. Committing the group or evicting it with its page map entries removes the mark.
	virtual void MarkCLodGroupUnloadable(uint32_t) {}
	// Asks for the part that a group of a PartNamed event stands for. ServiceCLodParts, called once a service pass, starts the reads and
	// registers what was read, in the background and a bounded amount each time.
	virtual void RequestCLodPart(uint32_t, uint32_t /*priority*/) {}
	virtual void ServiceCLodParts() {}
	virtual bool CommitCLodGroupResidency(uint32_t, const ClusterLODGroupChunk&,
		std::span<const uint32_t>, std::span<const GroupPageMapEntry>,
		std::span<const PagePool::PageAllocation>, uint64_t = 0u) = 0;
	virtual uint32_t QueueCLodGroupDiskIOBatch(
		const std::vector<org::clod::CLodGroupDiskIOBatchRequest>&,
		std::vector<bool>* = nullptr) = 0;
	virtual bool QueueCLodGroupDiskIO(uint32_t, const std::vector<bool>& = {},
		const std::vector<uint32_t>& = {}, uint32_t = 0u,
		const CLodCache::GroupPayloadLayoutMetadata* = nullptr) = 0;
	virtual bool TryGetCLodGroupPayloadLayout(uint32_t,
		CLodCache::GroupPayloadLayoutMetadata&, std::string* = nullptr) = 0;
	// Whether groups whose pages are pre-allocated read straight into the page pool (the storage's GPU reads), so their
	// children's layouts are worth prefetching with them.
	virtual bool IsCLodGpuDirectReadEnabled() const = 0;
	// GPU reads prepared but not launched, and launched but not finished.
	virtual std::pair<std::size_t, std::size_t> GetPendingCLodGpuReadCounts() const = 0;
	// Launches every prepared GPU read as one batch that waits for after (the point past the last GPU use of the target
	// pages). False when nothing was launched.
	virtual bool LaunchPendingCLodGpuReads(org::modules::FileReadFencePoint after) = 0;
	virtual void InvalidateCLodDiskStreamingPipeline() = 0;
	virtual org::clod::CLodGroupStreamingInfo GetCLodGroupStreamingInfo(uint32_t) const = 0;
	virtual PagePool* GetCLodPagePool() const = 0;
	virtual void SetCLodStreamingUploadFunction(PagePool::UploadFn) = 0;
	virtual void SetCLodStreamingWakeFunction(std::function<void()>) = 0;
	// Where streaming publishes its filled residency bitsets (ORGClusterLOD/Runtime/CLodPublishedState.h); null before the host has one.
	virtual std::shared_ptr<org::clod::ICLodResidencyPublisher> GetCLodResidencyStorages() const = 0;
};

} // namespace org::clod

