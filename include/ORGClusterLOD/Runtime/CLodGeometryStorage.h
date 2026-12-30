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
	// The CLOD_BRANCH_* the views take.
	virtual void SetCLodActiveBranches(uint32_t) = 0;
	virtual org::clod::CLodStreamingDebugStats GetCLodStreamingDebugStats() const = 0;
	virtual void ProcessCLodDiskStreamingIO() = 0;
	// The reads of pages by name (CLodPageReadRequest): each one that is accepted has one completion.
	virtual void QueueCLodPageReads(std::vector<org::clod::CLodPageReadRequest>, std::vector<bool>& accepted) = 0;
	virtual void DrainCompletedCLodPageReads(std::vector<org::clod::CLodPageReadCompletion>&) = 0;
	// Written in place, in the order of the streaming uploads: where a part's root page is (CLod::RootPages), 0 for nowhere.
	virtual void SetCLodRootPageAddress(uint32_t part, uint32_t address) = 0;
	// Where the pages from entry on are that are used together, 0 for nowhere. The GPU reads this in the part's directory; the storage keeps it
	// to say whose page an address is.
	virtual void SetCLodPageAddresses(uint32_t part, uint32_t entry, std::span<const uint32_t> addresses) = 0;
	// Asks for the part that a PartNamed event's number stands for. ServiceCLodParts, called once a service pass, starts the reads and
	// registers what was read, in the background and a bounded amount each time.
	virtual void RequestCLodPart(uint32_t, uint32_t /*priority*/) {}
	virtual void ServiceCLodParts() {}
	// Whether the GPU finds the root page and the base of the part, or knows that they cannot be loaded: in every frame that is submitted from now
	// on. Said when it changes, and anew for each CLodStreamedPart::activation, which is false until then.
	virtual void SetCLodPartBaseIn(uint32_t /*part*/, uint32_t /*activation*/, bool) {}
	// Answers a PartForgotten event: the part has no page and no read left, its root page's word is 0 on the GPU, and as much time has passed
	// since then as for a page of the pool. Its number may be another part's now.
	virtual void SetCLodPartGone(uint32_t) {}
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
};

} // namespace org::clod

