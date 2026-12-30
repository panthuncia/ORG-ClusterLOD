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
	// The groups whose clusters refine into a group, in the active branches. What the pages' dependencies are checked against
	// (ORGCLOD_STREAMING_VALIDATE).
	virtual void GetCLodParentGroups(uint32_t, std::vector<uint32_t>&) const = 0;
	// The CLOD_BRANCH_* the views take; the parents of forked DAGs follow it.
	virtual void SetCLodActiveBranches(uint32_t) = 0;
	virtual org::clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const = 0;
	virtual void ProcessCLodDiskStreamingIO() = 0;
	// The reads of pages by name (CLodPageReadRequest): each one that is accepted has one completion.
	virtual void QueueCLodPageReads(std::vector<org::clod::CLodPageReadRequest>, std::vector<bool>& accepted) = 0;
	virtual void DrainCompletedCLodPageReads(std::vector<org::clod::CLodPageReadCompletion>&) = 0;
	// Written in place, in the order of the streaming uploads: where a part's root page is (CLod::RootPages), 0 for nowhere.
	virtual void SetCLodRootPageAddress(uint32_t part, uint32_t address) = 0;
	// Until traversal reads the directory (stage 7 of BasicRenderer docs/clod-unified-parts-plan.md): the page map entries of the groups in
	// the pages from entry on that are used together. Zeros: they are nowhere. No addresses: they will not be loaded, for culling.
	virtual void SetCLodPageAddresses(uint32_t part, uint32_t entry, std::span<const uint32_t> addresses) = 0;
	// Asks for the part that a PartNamed event's number stands for. ServiceCLodParts, called once a service pass, starts the reads and
	// registers what was read, in the background and a bounded amount each time.
	virtual void RequestCLodPart(uint32_t, uint32_t /*priority*/) {}
	virtual void ServiceCLodParts() {}
	// Whether reads with pages of the pool go straight there (the storage's GPU reads).
	virtual bool IsCLodGpuDirectReadEnabled() const = 0;
	// GPU reads prepared but not launched, and launched but not finished.
	virtual std::pair<std::size_t, std::size_t> GetPendingCLodGpuReadCounts() const = 0;
	// Launches every prepared GPU read as one batch that waits for after (the point past the last GPU use of the target
	// pages). False when nothing was launched.
	virtual bool LaunchPendingCLodGpuReads(org::modules::FileReadFencePoint after) = 0;
	virtual void InvalidateCLodDiskStreamingPipeline() = 0;
	virtual PagePool* GetCLodPagePool() const = 0;
	virtual void SetCLodStreamingUploadFunction(PagePool::UploadFn) = 0;
	virtual void SetCLodStreamingWakeFunction(std::function<void()>) = 0;
	// Where streaming publishes its filled residency bitsets (ORGClusterLOD/Runtime/CLodPublishedState.h); null before the host has one.
	virtual std::shared_ptr<org::clod::ICLodResidencyPublisher> GetCLodResidencyStorages() const = 0;
};

} // namespace org::clod

