#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <rhi.h>

#include <ORGClusterLOD/Runtime/CLodGeometryTypes.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include <ORGModuleServices/Modules/FileReadService.h>

// CLod's disk streaming: the queue of page reads, the I/O tasks that read pages from their part's cache file, and the reads straight into
// the page pool (an IFileReadService batch). Every read that is not CPU code of the cache format goes through the IFileReadService: the GPU
// reads, and the read into memory that follows a failed memory-mapped read. A read names its page by part and entry (CLodPackEntryName);
// the geometry storage that owns the parts and the page pool answers the few questions there are through ICLodDiskStreamingStorage.
namespace org::clod {

	// A part's CLod cache file as disk streaming reads it. The geometry storage keeps one per part; reads in flight share it.
	struct CLodMeshDiskSource {
		ClusterLODCacheSource cacheSource{};
		std::wstring resolvedContainerPath;
		std::vector<ClusterLODGroupDiskLocator> pageDiskLocators; // by the tables' page numbers
		std::shared_ptr<const CLodPartPages> partPages;           // where each page is, by entry
		std::shared_ptr<const CLodCache::MappedContainerLease> mappedContainerLease;
		// Per page of the mapped container, by entry: 0 not touched, 1 prefetched, 2 its checksum matched too.
		std::unique_ptr<std::atomic<uint8_t>[]> mappedPageWarmStates;
		uint32_t mappedPageWarmStateCount = 0u;
	};

	class ICLodDiskStreamingStorage {
	public:
		virtual ~ICLodDiskStreamingStorage() = default;
		// The part's file; null when there is no such part now, or it has none. Any thread.
		virtual std::shared_ptr<CLodMeshDiskSource> FindCLodDiskSource(uint32_t part) = 0;
		// The pool reads land in; null when there is none.
		virtual PagePool* GetCLodPagePool() const = 0;
	};

	class CLodDiskStreamingPipeline {
	public:
		// fileReads: the host's file reads (GPU reads and reads into memory); null reads through the cache format's CPU code
		// only. It must outlive the pipeline. device makes the GPU reads' completion timeline.
		CLodDiskStreamingPipeline(ICLodDiskStreamingStorage& storage, rhi::Device device, org::modules::IFileReadService* fileReads);
		// Drops the reads that have not started and waits for those that run, which use the storage and the pool: it goes before they do.
		~CLodDiskStreamingPipeline();
		CLodDiskStreamingPipeline(const CLodDiskStreamingPipeline&) = delete;
		CLodDiskStreamingPipeline& operator=(const CLodDiskStreamingPipeline&) = delete;

		// The clodStreamingEnableDirectStorage setting: allows the file-read service's GPU reads and its reads into memory.
		void SetDirectStorageEnabled(bool enabled) noexcept { m_clodStreamingDirectStorageEnabled.store(enabled, std::memory_order_release); }
		bool IsDirectStorageEnabled() const noexcept { return m_clodStreamingDirectStorageEnabled.load(std::memory_order_acquire); }
		// Bumped by Invalidate; reads queued under an older value are answered as cancelled.
		uint64_t Generation() const noexcept { return m_clodDiskStreamingGeneration.load(std::memory_order_acquire); }

		// Queues reads of pages that have none. accepted says of each whether it was taken: not of a page that its part does not have.
		void Queue(std::vector<CLodPageReadRequest> requests, std::vector<bool>& accepted);
		// Dispatches queued reads and answers finished GPU reads.
		void ProcessIO();
		void DrainCompletions(std::vector<CLodPageReadCompletion>& outCompletions);
		bool HasPendingGpuReadLaunches() const;
		bool HasPendingGpuReadUploads() const;
		std::pair<std::size_t, std::size_t> GetPendingGpuReadCounts() const;
		bool LaunchPendingGpuReads(rhi::Timeline waitTimeline, uint64_t waitValue);
		// Waits for GPU reads in flight, then answers every queued, in-flight and finished read as cancelled; those that an I/O task has now
		// are answered when it ends. The caller serializes it with the storage's publication.
		void Invalidate();
		void SetWakeFunction(std::function<void()> fn);
		void FillDebugStats(CLodStreamingDebugStats& stats) const;

	private:
		struct Read {
			CLodPageReadRequest request;
			std::shared_ptr<CLodMeshDiskSource> source;
			uint32_t firstEntry = 0;
			std::vector<ClusterLODGroupDiskLocator> locators; // of the set's pages
			uint64_t generation = 0;
			uint64_t ioTaskQueuedNs = 0;
		};
		// A read into the pool that waits for its launch, and then for its end.
		struct GpuRead {
			Read read;
			CLodPageReadCompletion completion; // what it is answered with when it succeeds
			std::vector<org::modules::FileReadRegion> copies;
			org::modules::FileReadTicket ticket;
		};

		void DispatchBatch();
		// On an I/O task. True: the completion is the answer; false: gpuRead has to be launched.
		bool PerformRead(Read& read, CLodPageReadCompletion& completion, GpuRead& gpuRead);
		bool PrepareGpuRead(Read& read, CLodPageReadCompletion& completion, GpuRead& gpuRead);
		void FinishGpuReads();
		void WaitForGpuReads(); // under m_clodDiskStreamingResultsMutex
		static CLodPageReadCompletion Cancelled(const Read& read);

		ICLodDiskStreamingStorage& m_storage;
		org::modules::IFileReadService* m_clodFileReads = nullptr;
		std::atomic<bool> m_clodStreamingDirectStorageEnabled{ true };

		// Reads waiting to be dispatched (guarded by m_clodDiskStreamingMutex).
		mutable std::mutex m_clodDiskStreamingMutex;
		std::vector<Read> m_queuedReads;
		std::shared_ptr<ICLodTaskScope> m_scope; // the I/O tasks'; made with the first, null before
		std::atomic<uint32_t> m_openReads{ 0 }; // accepted and not answered

		// Generation counter for invalidating in-flight disk IO across rebuilds.
		std::atomic<uint64_t> m_clodDiskStreamingGeneration{ 0 };

		// Guards the completions, the GPU reads and the wake function.
		mutable std::mutex m_clodDiskStreamingResultsMutex;
		std::vector<CLodPageReadCompletion> m_completions;
		std::vector<GpuRead> m_gpuReadsToLaunch;
		std::vector<GpuRead> m_gpuReadsInFlight;
		// I/O workers copy the callback while publishing, then invoke it after releasing the lock.
		std::function<void()> m_clodStreamingWakeFn;

		// The timeline the GPU read batches signal on completion.
		rhi::TimelinePtr m_clodDirectStorageCompletionFencePtr;
		rhi::Timeline m_clodDirectStorageCompletionFenceHandle;
		std::atomic<uint64_t> m_clodDirectStorageCompletionFenceCounter{ 0 };
	};

} // namespace org::clod
