#include <ORGClusterLOD/Runtime/CLodDiskStreaming.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <optional>
#include <span>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/CachePack.h>
#include <ORGClusterLOD/Runtime/CLodRuntime.h>
#include <BasicTelemetry/Telemetry.h>
#include <ORGClusterLOD/Runtime/CLodHost.h>

namespace org::clod {

namespace {

uint64_t CLodIoNowNs() {
	using Clock = std::chrono::steady_clock;
	return static_cast<uint64_t>(
		std::chrono::duration_cast<std::chrono::nanoseconds>(
			Clock::now().time_since_epoch()).count());
}

uint32_t CLodIoAdmissionTarget() {
	static const uint32_t target = [] {
		// Reads that are not answered yet. Throughput is this depth over their latency: 768 left requests a median 0.96 s in the CPU queue
		// of SaveLab, and 1536 or 2048 cut r100 visual stability by 0.6 s (2048 is where it levels off).
		uint32_t result = 2048u;
		char* value = nullptr;
		size_t length = 0u;
		if (_dupenv_s(&value, &length, "ORGCLOD_IO_ADMISSION_DEPTH") == 0 &&
			value != nullptr) {
			char* end = nullptr;
			const unsigned long parsed = std::strtoul(value, &end, 10);
			if (end != value && parsed > 0u) {
				result = std::clamp<uint32_t>(
					static_cast<uint32_t>(parsed), 1u, 2048u);
			}
		}
		std::free(value);
		return result;
	}();
	return target;
}

// The most requests one dispatch hands to I/O tasks; the admission depth still bounds what is in flight. It was a fixed
// 128 (twice a pass), which held dispatch near 256 groups a pass whatever the request budget.
uint32_t CLodIoDispatchLimit() {
	static const uint32_t limit = [] {
		uint32_t result = 2048u;
		char* value = nullptr;
		size_t length = 0u;
		if (_dupenv_s(&value, &length, "ORGCLOD_IO_DISPATCH_LIMIT") == 0 && value != nullptr) {
			char* end = nullptr;
			const unsigned long parsed = std::strtoul(value, &end, 10);
			if (end != value && parsed > 0u) {
				result = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, 2048u);
			}
		}
		std::free(value);
		return result;
	}();
	return limit;
}

uint32_t CLodIoTaskBatchSize() {
	static const uint32_t batchSize = [] {
		// Most cached/mapped reads complete in microseconds. Grouping a few
		// requests amortizes generic scheduler and completion-publication costs.
		uint32_t result = 8u;
		char* value = nullptr;
		size_t length = 0u;
		if (_dupenv_s(&value, &length, "ORGCLOD_IO_TASK_BATCH_SIZE") == 0 &&
			value != nullptr) {
			char* end = nullptr;
			const unsigned long parsed = std::strtoul(value, &end, 10);
			if (end != value && parsed > 0u) {
				result = std::clamp<uint32_t>(
					static_cast<uint32_t>(parsed), 1u, 32u);
			}
		}
		std::free(value);
		return result;
	}();
	return batchSize;
}

// Whether the pages are as the cache wrote them. Each is hashed once per part.
bool MappedPagesAreIntact(
	const CLodMeshDiskSource& source,
	const CLodCache::MappedContainerLease& container,
	uint32_t firstEntry,
	std::span<const ClusterLODGroupDiskLocator> locators) {
	ZoneScopedN("CLodDiskStreaming::MappedPagesAreIntact");
	for (size_t index = 0u; index < locators.size(); ++index) {
		const size_t entry = firstEntry + index;
		std::atomic<uint8_t>* const state =
			source.mappedPageWarmStates != nullptr && entry < source.mappedPageWarmStateCount ? &source.mappedPageWarmStates[entry] : nullptr;
		if (state != nullptr && state->load(std::memory_order_acquire) == 2u) {
			continue;
		}
		std::span<const std::byte> page;
		if (!container.GetBlob(locators[index].blobOffset, locators[index].blobSizeBytes, page) || !CLodCache::PageIsIntact(locators[index], page)) {
			spdlog::warn("CLod streaming: page {} is damaged in the cache of '{}' '{}'", entry, source.cacheSource.sourceIdentifier, source.cacheSource.primPath);
			return false;
		}
		if (state != nullptr) {
			state->store(2u, std::memory_order_release);
		}
	}
	return true;
}

// Where a root page's directory is, by its header. 0 when it has none for all of the part's pages.
uint32_t DirectoryByteOffset(std::span<const std::byte> page, uint32_t entries) {
	CLodPartPageHeader header;
	if (page.size() < sizeof(CLodPageHeader) + sizeof(header)) return 0u;
	std::memcpy(&header, page.data() + sizeof(CLodPageHeader), sizeof(header));
	const size_t offset = size_t{ header.directoryOffset } * CLOD_PAGE_SECTION_UNIT;
	return header.directoryEntries == entries && offset + entries * sizeof(uint32_t) <= page.size() ? static_cast<uint32_t>(offset) : 0u;
}

std::shared_ptr<const CLodCache::MappedContainerLease> MapContainer(const CLodMeshDiskSource& source, const std::wstring& containerPath) {
	std::shared_ptr<const CLodCache::MappedContainerLease> container = source.mappedContainerLease;
	if (container == nullptr &&
		!CLodCache::AcquireMappedContainer(containerPath, static_cast<uint32_t>(source.pageDiskLocators.size()), container)) {
		return nullptr;
	}
	return container;
}

// Reads the pages' part of the file into the page cache, those that no read did before. A hint: the mapping is valid without it.
void WarmPages(const CLodMeshDiskSource& source, const CLodCache::MappedContainerLease& container, uint32_t firstEntry,
	std::span<const ClusterLODGroupDiskLocator> locators) {
	ZoneScopedN("CLodDiskStreaming::WarmPages");
	thread_local std::vector<uint64_t> offsets;
	thread_local std::vector<uint32_t> sizes, entries;
	offsets.clear();
	sizes.clear();
	entries.clear();
	const bool states = source.mappedPageWarmStates != nullptr;
	for (size_t index = 0u; index < locators.size(); ++index) {
		const uint32_t entry = firstEntry + static_cast<uint32_t>(index);
		uint8_t expected = 0u;
		if (states && entry < source.mappedPageWarmStateCount &&
			!source.mappedPageWarmStates[entry].compare_exchange_strong(expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
			continue;
		}
		offsets.push_back(locators[index].blobOffset);
		sizes.push_back(locators[index].blobSizeBytes);
		entries.push_back(entry);
	}
	const bool record = org::clod::CLodTelemetryEnabled();
	if (record) {
		org::clod::CLodAddCounter("CLod.DiskStreaming.Prefetch.CandidatePages", locators.size());
		if (entries.size() != locators.size()) org::clod::CLodAddCounter("CLod.DiskStreaming.Prefetch.AlreadyWarmPages", locators.size() - entries.size());
	}
	if (offsets.empty()) return;
	const uint64_t startNs = record ? basic_telemetry::NowNs() : 0u;
	const bool prefetched = container.WarmBlobs(offsets, sizes);
	if (record) {
		org::clod::CLodAddCounter("CLod.DiskStreaming.Prefetch.Calls");
		org::clod::CLodAddCounter("CLod.DiskStreaming.Prefetch.ColdPages", offsets.size());
		org::clod::CLodAddCounter("CLod.DiskStreaming.Prefetch.ColdBytes", std::accumulate(sizes.begin(), sizes.end(), uint64_t{ 0u }));
		org::clod::CLodRecord("CLod.DiskStreaming.PrefetchColdPages", basic_telemetry::NowNs() - startNs);
		if (!prefetched) org::clod::CLodAddCounter("CLod.DiskStreaming.Prefetch.Failures");
	}
	if (!prefetched && states) {
		for (const uint32_t entry : entries) {
			if (entry < source.mappedPageWarmStateCount) source.mappedPageWarmStates[entry].store(0u, std::memory_order_release);
		}
	}
}

// For a read that no path could do: when that is because of a damaged page, its cache entry is marked, so that a later run builds it again.
void MarkDamagedPage(const CLodMeshDiskSource& source, const std::wstring& containerPath, uint32_t firstEntry,
	std::span<const ClusterLODGroupDiskLocator> locators) {
	const auto container = MapContainer(source, containerPath);
	if (container == nullptr) return;
	for (size_t index = 0u; index < locators.size(); ++index) {
		std::span<const std::byte> page;
		if (!container->GetBlob(locators[index].blobOffset, locators[index].blobSizeBytes, page) || !CLodCache::PageIsIntact(locators[index], page)) {
			CLodCache::MarkDamaged(source.cacheSource, firstEntry + static_cast<uint32_t>(index), locators[index]);
			return;
		}
	}
}

// The pages read into memory through the file-read service (BasicRenderer: DirectStorage's system-memory queue), when the memory-mapped
// reads failed. None when it was not attempted (there is no service, it cannot read into memory, or there is no container path); otherwise
// whether it loaded, with the reason in outMessage when it did not.
std::optional<bool> TryLoadPagesIntoMemoryThroughFileReads(
	org::modules::IFileReadService* fileReads,
	const std::wstring& containerPath,
	std::span<const ClusterLODGroupDiskLocator> locators,
	std::vector<std::vector<std::byte>>& pageBlobs,
	std::string& outMessage) {
	if (fileReads == nullptr || !fileReads->CanReadToMemory() || containerPath.empty()) {
		return std::nullopt;
	}
	outMessage.clear();
	pageBlobs.assign(locators.size(), {});
	std::vector<org::modules::FileMemoryReadRegion> regions;
	regions.reserve(locators.size());
	for (size_t index = 0u; index < locators.size(); ++index) {
		regions.push_back({ locators[index].blobOffset, locators[index].blobSizeBytes, &pageBlobs[index] });
	}
	std::string readMessage;
	if (!fileReads->ReadToMemory(containerPath, regions, &readMessage)) {
		outMessage = readMessage.empty() ? "DirectStorage CLod page read failed" : readMessage;
		return false;
	}
	for (size_t index = 0u; index < locators.size(); ++index) {
		if (!CLodCache::PageIsIntact(locators[index], pageBlobs[index])) {
			outMessage = "a CLod page does not match its checksum";
			return false;
		}
	}
	return true;
}

}

CLodDiskStreamingPipeline::CLodDiskStreamingPipeline(ICLodDiskStreamingStorage& storage, rhi::Device device, org::modules::IFileReadService* fileReads)
	: m_storage(storage)
	, m_clodFileReads(fileReads) {
	if (device) {
		auto result = device.CreateTimeline(
			m_clodDirectStorageCompletionFencePtr,
			0,
			"CLodDirectStorageCompletionFence");
		if (result == rhi::Result::Ok && m_clodDirectStorageCompletionFencePtr) {
			m_clodDirectStorageCompletionFenceHandle = m_clodDirectStorageCompletionFencePtr.Get();
		}
	}
}

CLodDiskStreamingPipeline::~CLodDiskStreamingPipeline() {
	if (m_scope) {
		try {
			m_scope->CancelAndWait();
		} catch (const std::exception& e) {
			spdlog::error("CLod streaming: a disk read ended with '{}'", e.what());
		}
	}
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	WaitForGpuReads();
}

void CLodDiskStreamingPipeline::WaitForGpuReads() {
	if (m_gpuReadsInFlight.empty() || m_clodFileReads == nullptr) return;
	std::vector<org::modules::FileReadTicket> tickets;
	for (const GpuRead& read : m_gpuReadsInFlight) {
		if (read.ticket.IsValid()) tickets.push_back(read.ticket);
	}
	std::string waitMessage;
	if (!m_clodFileReads->Wait(tickets, &waitMessage) && !waitMessage.empty()) {
		spdlog::warn("CLod streaming: waiting for DirectStorage reads reported '{}'", waitMessage);
	}
}

CLodPageReadCompletion CLodDiskStreamingPipeline::Cancelled(const Read& read) {
	CLodPageReadCompletion completion{};
	completion.page = read.request.page;
	completion.cancelled = true;
	return completion;
}

void CLodDiskStreamingPipeline::Invalidate() {
	std::vector<Read> queued;
	{
		std::lock_guard<std::mutex> lock(m_clodDiskStreamingMutex);
		queued = std::move(m_queuedReads);
		m_queuedReads.clear();
	}
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	// An I/O task compares its read's generation with this one under the same lock.
	m_clodDiskStreamingGeneration.fetch_add(1, std::memory_order_release);
	WaitForGpuReads();
	for (CLodPageReadCompletion& completion : m_completions) completion = { .page = completion.page, .cancelled = true };
	for (const Read& read : queued) m_completions.push_back(Cancelled(read));
	for (const GpuRead& read : m_gpuReadsToLaunch) m_completions.push_back(Cancelled(read.read));
	for (const GpuRead& read : m_gpuReadsInFlight) m_completions.push_back(Cancelled(read.read));
	m_gpuReadsToLaunch.clear();
	m_gpuReadsInFlight.clear();
}

void CLodDiskStreamingPipeline::DispatchBatch() {
	// Drain up to CLodIoDispatchLimit() highest-priority reads from the queue.
	std::vector<Read> batch;
	auto& runner = org::clod::CLodTaskRunner();
	std::shared_ptr<ICLodTaskScope> scope;
	{
		std::lock_guard<std::mutex> lock(m_clodDiskStreamingMutex);
		const uint32_t queued = static_cast<uint32_t>(m_queuedReads.size());
		const uint32_t open = m_openReads.load(std::memory_order_relaxed);
		const uint32_t dispatched = open > queued ? open - queued : 0u;
		const uint32_t target = CLodIoAdmissionTarget();
		if (queued == 0u || dispatched >= target) {
			return;
		}
		if (m_scope == nullptr) m_scope = runner.CreateScope("CLodDiskStreaming");
		if (m_scope == nullptr) return; // the reads wait for the host's scheduler
		scope = m_scope;
		const uint32_t taken = std::min({ CLodIoDispatchLimit(), target - dispatched, queued });
		// The highest priorities go to the back, in order.
		std::ranges::sort(m_queuedReads, {}, [](const Read& read) { return read.request.priority; });
		batch.reserve(taken);
		for (uint32_t i = 0; i < taken; ++i) {
			batch.push_back(std::move(m_queuedReads.back()));
			m_queuedReads.pop_back();
		}
	}

	// Small batches of reads amortize scheduler, result-lock, and wake-up overhead. Reads are still ordered by priority before
	// admission, and the bounded batch size limits head-of-line delay.
	const size_t taskBatchSize = CLodIoTaskBatchSize();
	for (size_t first = 0; first < batch.size(); first += taskBatchSize) {
		const size_t end = std::min(first + taskBatchSize, batch.size());
		std::vector<Read> taskReads(std::make_move_iterator(batch.begin() + first), std::make_move_iterator(batch.begin() + end));
		std::vector<CLodPageReadCompletion> refused;
		for (const Read& read : taskReads) refused.push_back(Cancelled(read));
		const bool submitted = runner.Submit(scope, org::clod::CLodTaskLane::Streaming, org::clod::CLodTaskKind::GeometryStreaming, "CLodDiskStreaming",
			[this, reads = std::move(taskReads)](const org::clod::CLodTaskContext& context) mutable {
			std::vector<CLodPageReadCompletion> completions(reads.size());
			std::vector<GpuRead> gpuReads(reads.size());
			std::vector<uint8_t> answered(reads.size());
			std::vector<uint64_t> generations(reads.size());
			for (size_t index = 0; index < reads.size(); ++index) {
				if (context.StopRequested()) return; // the pipeline goes, and no one waits for answers
				completions[index].page = reads[index].request.page;
				generations[index] = reads[index].generation;
				answered[index] = PerformRead(reads[index], completions[index], gpuReads[index]) ? 1u : 0u;
			}
			std::function<void()> wakeFn;
			{
				std::lock_guard<std::mutex> resultsLock(m_clodDiskStreamingResultsMutex);
				const uint64_t generation = m_clodDiskStreamingGeneration.load(std::memory_order_acquire);
				for (size_t index = 0; index < reads.size(); ++index) {
					if (generations[index] != generation) m_completions.push_back({ .page = completions[index].page, .cancelled = true });
					else if (answered[index] != 0u) m_completions.push_back(std::move(completions[index]));
					else m_gpuReadsToLaunch.push_back(std::move(gpuReads[index]));
				}
				wakeFn = m_clodStreamingWakeFn;
			}
			if (wakeFn) {
				wakeFn();
			}
		});
		if (submitted) continue;
		std::lock_guard<std::mutex> resultsLock(m_clodDiskStreamingResultsMutex);
		m_completions.insert(m_completions.end(), std::make_move_iterator(refused.begin()), std::make_move_iterator(refused.end()));
	}
}

bool CLodDiskStreamingPipeline::PrepareGpuRead(Read& read, CLodPageReadCompletion& completion, GpuRead& gpuRead) {
	PagePool* const pool = m_storage.GetCLodPagePool();
	if (pool == nullptr || read.request.poolPages.size() != read.locators.size()) return false;
	for (size_t index = 0; index < read.locators.size(); ++index) {
		const uint32_t page = read.request.poolPages[index];
		const auto buffer = pool->GetPageBuffer(page);
		const uint32_t bytes = read.locators[index].blobSizeBytes;
		if (!buffer || bytes == 0u || bytes > pool->GetPageSize(page)) {
			spdlog::error("CLod streaming: page {} of {} bytes cannot be read into pool page {}", read.request.page, bytes, page);
			return false;
		}
		org::modules::FileReadRegion copy{};
		copy.fileOffset = read.locators[index].blobOffset;
		copy.sizeBytes = bytes;
		copy.destination = buffer->GetAPIResource();
		copy.destinationOffset = pool->GetPageByteOffset(page);
		gpuRead.copies.push_back(copy);
		completion.bytes += bytes;
	}
	completion.success = true;
	completion.inPool = true;
	completion.uploadPathLabel = "DirectStorageGpuDirect";
	gpuRead.completion = std::move(completion);
	gpuRead.read = std::move(read);
	return true;
}

bool CLodDiskStreamingPipeline::PerformRead(Read& read, CLodPageReadCompletion& completion, GpuRead& gpuRead) {
	ZoneScopedN("CLodDiskStreaming::PerformRead");
	completion.ioTaskQueuedNs = read.ioTaskQueuedNs;
	completion.ioTaskStartedNs = CLodIoNowNs();
	const CLodMeshDiskSource& source = *read.source;
	const std::span<const ClusterLODGroupDiskLocator> locators = read.locators;
	std::vector<uint32_t> places(locators.size());
	std::iota(places.begin(), places.end(), 0u);

	const std::wstring containerPath = !source.resolvedContainerPath.empty() ? source.resolvedContainerPath
		: !source.cacheSource.containerFileName.empty() ? CLodCache::ResolveContainerPath(source.cacheSource) : std::wstring();
	const bool directStorage = m_clodStreamingDirectStorageEnabled.load(std::memory_order_acquire);
	const uint32_t entries = source.partPages->EntryCount();
	const auto findDirectory = [&](std::span<const std::byte> rootPage) {
		completion.directoryByteOffset = DirectoryByteOffset(rootPage, entries);
		if (completion.directoryByteOffset == 0u) spdlog::warn("CLod streaming: the root page of '{}' '{}' has no directory of its {} pages",
			source.cacheSource.sourceIdentifier, source.cacheSource.primPath, entries);
		return completion.directoryByteOffset != 0u;
	};
	const auto succeed = [&](const char* label) {
		completion.success = read.firstEntry != 0u || findDirectory(completion.Content(0));
		completion.uploadPathLabel = label;
		completion.bytes = 0u;
		for (const auto& locator : locators) completion.bytes += locator.blobSizeBytes;
		completion.ioTaskCompletedNs = CLodIoNowNs();
		return true;
	};

	if (!containerPath.empty()) {
		// The mapping is also what a read into the pool is checked through first: nothing of that comes back to the CPU.
		if (const auto container = MapContainer(source, containerPath)) {
			WarmPages(source, *container, read.firstEntry, locators);
			if (MappedPagesAreIntact(source, *container, read.firstEntry, locators)) {
				if (!read.request.poolPages.empty() && directStorage && m_clodFileReads != nullptr && m_clodFileReads->CanReadToGpu()) {
					// Opening a file costs milliseconds and most parts have their own container. Done here, the launch on the streaming
					// thread only finds the handle.
					if (CachePack::Entry packed{}; !CachePack::Find(containerPath, packed)) {
						ZoneScopedN("CLodDiskStreaming::PrimeDirectStorageFile");
						(void)m_clodFileReads->PrimeFile(containerPath);
					}
					std::span<const std::byte> page;
					if (read.firstEntry == 0u && (!container->GetBlob(locators[0].blobOffset, locators[0].blobSizeBytes, page) || !findDirectory(page))) return true;
					completion.ioTaskCompletedNs = CLodIoNowNs();
					if (PrepareGpuRead(read, completion, gpuRead)) return false;
				}
				completion.mappedContainer = container;
				for (const auto& locator : locators) {
					completion.mappedPageBlobOffsets.push_back(locator.blobOffset);
					completion.mappedPageBlobSizes.push_back(locator.blobSizeBytes);
				}
				return succeed("MemoryMappedViewThenCpuUpload");
			}
		}
		ZoneScopedN("CLodDiskStreaming::LoadMappedCpu");
		CLodCache::LoadedGroupPayload payload{};
		if (CLodCache::LoadMeshPagesSelectiveMapped(containerPath, locators, places, {}, payload)) {
			completion.pageBlobs = std::move(payload.pageBlobs);
			return succeed("MemoryMappedCpuReadThenCpuUpload");
		}
	}

	if (directStorage) {
		std::string message;
		const std::optional<bool> read = TryLoadPagesIntoMemoryThroughFileReads(m_clodFileReads, containerPath, locators, completion.pageBlobs, message);
		if (read.value_or(false)) return succeed("DirectStorageSystemMemoryThenCpuUpload");
		if (read.has_value()) spdlog::debug("CLod streaming: DirectStorage page read fallback for page {}: {}", completion.page, message);
		completion.pageBlobs.clear();
	}

	{
		ZoneScopedN("CLodDiskStreaming::LoadLegacyStream");
		std::ifstream file;
		uint32_t pageCount = 0u;
		CLodCache::LoadedGroupPayload payload{};
		if (CLodCache::OpenContainerFile(source.cacheSource, file, pageCount) && pageCount == source.pageDiskLocators.size() &&
			CLodCache::LoadMeshPagesSelective(file, locators, places, {}, payload)) {
			completion.pageBlobs = std::move(payload.pageBlobs);
			return succeed("CpuReadThenCpuUpload");
		}
	}
	if (!containerPath.empty()) MarkDamagedPage(source, containerPath, read.firstEntry, locators);
	completion.ioTaskCompletedNs = CLodIoNowNs();
	return true;
}

void CLodDiskStreamingPipeline::ProcessIO() {
	ZoneScopedN("CLodDiskStreaming::ProcessIO");
	DispatchBatch();
	FinishGpuReads();
}

void CLodDiskStreamingPipeline::FinishGpuReads() {
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	for (size_t index = 0; index < m_gpuReadsInFlight.size();) {
		GpuRead& gpuRead = m_gpuReadsInFlight[index];
		const org::modules::FileReadStatus status = m_clodFileReads->Poll(gpuRead.ticket);
		if (status.state == org::modules::FileReadState::Pending) {
			++index;
			continue;
		}
		if (status.state != org::modules::FileReadState::Ready) {
			spdlog::error("CLod streaming: DirectStorage read of page {} into the pool failed: {}", gpuRead.read.request.page, status.message);
			m_completions.push_back({ .page = gpuRead.read.request.page });
		} else {
			m_completions.push_back(std::move(gpuRead.completion));
		}
		if (index + 1u < m_gpuReadsInFlight.size()) gpuRead = std::move(m_gpuReadsInFlight.back());
		m_gpuReadsInFlight.pop_back();
	}
}

void CLodDiskStreamingPipeline::DrainCompletions(std::vector<CLodPageReadCompletion>& outCompletions) {
	std::lock_guard<std::mutex> resultsLock(m_clodDiskStreamingResultsMutex);
	outCompletions = std::move(m_completions);
	m_completions.clear();
	m_openReads.fetch_sub(static_cast<uint32_t>(outCompletions.size()), std::memory_order_relaxed);
}

bool CLodDiskStreamingPipeline::HasPendingGpuReadLaunches() const {
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	return !m_gpuReadsToLaunch.empty();
}

bool CLodDiskStreamingPipeline::HasPendingGpuReadUploads() const {
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	return !m_gpuReadsInFlight.empty();
}

std::pair<std::size_t, std::size_t> CLodDiskStreamingPipeline::GetPendingGpuReadCounts() const {
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	return { m_gpuReadsToLaunch.size(), m_gpuReadsInFlight.size() };
}

void CLodDiskStreamingPipeline::SetWakeFunction(std::function<void()> fn) {
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	m_clodStreamingWakeFn = std::move(fn);
}

bool CLodDiskStreamingPipeline::LaunchPendingGpuReads(rhi::Timeline waitTimeline, uint64_t waitValue) {
	if (m_clodFileReads == nullptr || !waitTimeline.IsValid() || waitValue == 0 || !m_clodDirectStorageCompletionFenceHandle.IsValid()) {
		return false;
	}
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	if (m_gpuReadsToLaunch.empty()) {
		return false;
	}

	// One submission for all: a Submit, status array and event per read cost far more than the copies' bookkeeping.
	std::vector<std::wstring> paths;
	std::vector<org::modules::FileReadBatchEntry> entries;
	paths.reserve(m_gpuReadsToLaunch.size());
	entries.reserve(m_gpuReadsToLaunch.size());
	for (GpuRead& gpuRead : m_gpuReadsToLaunch) {
		const CLodMeshDiskSource& source = *gpuRead.read.source;
		paths.push_back(!source.resolvedContainerPath.empty() ? source.resolvedContainerPath : CLodCache::ResolveContainerPath(source.cacheSource));
		if (CachePack::Entry packed{}; CachePack::Find(paths.back(), packed)) {
			paths.back() = CachePack::PackFilePath();
			for (auto& copy : gpuRead.copies) {
				copy.fileOffset += packed.offset;
			}
		}
		entries.push_back({ paths.back(), gpuRead.copies });
	}
	const uint64_t completionValue =
		m_clodDirectStorageCompletionFenceCounter.fetch_add(1, std::memory_order_relaxed) + 1;
	std::string message;
	std::vector<bool> accepted;
	const org::modules::FileReadTicket ticket =
		m_clodFileReads->SubmitGpuReads(
			entries,
			org::modules::FileReadFencePoint{ waitTimeline, waitValue },
			org::modules::FileReadFencePoint{ m_clodDirectStorageCompletionFenceHandle, completionValue },
			accepted,
			&message);
	for (size_t index = 0; index < m_gpuReadsToLaunch.size(); ++index) {
		GpuRead& gpuRead = m_gpuReadsToLaunch[index];
		if (!ticket.IsValid() || index >= accepted.size() || !accepted[index]) {
			spdlog::error("CLod streaming: the DirectStorage read of page {} into the pool could not be launched: {}", gpuRead.read.request.page, message);
			m_completions.push_back({ .page = gpuRead.read.request.page });
			continue;
		}
		gpuRead.ticket = ticket;
		m_gpuReadsInFlight.push_back(std::move(gpuRead));
	}
	m_gpuReadsToLaunch.clear();
	return true;
}

void CLodDiskStreamingPipeline::Queue(std::vector<CLodPageReadRequest> requests, std::vector<bool>& accepted) {
	accepted.assign(requests.size(), false);
	std::vector<Read> reads;
	reads.reserve(requests.size());
	for (size_t index = 0; index < requests.size(); ++index) {
		const uint32_t part = CLodEntryNamePart(requests[index].page), entry = CLodEntryNameEntry(requests[index].page);
		std::shared_ptr<CLodMeshDiskSource> source = m_storage.FindCLodDiskSource(part);
		if (source == nullptr || source->partPages == nullptr || entry >= source->partPages->EntryCount()) continue;
		const std::vector<CLodPartPages::Page>& pages = source->partPages->pages;
		const uint32_t count = pages[entry].setCount;
		if (pages[entry].setPlace != 0u || (!requests[index].poolPages.empty() && requests[index].poolPages.size() != count)) continue;
		Read read{};
		read.firstEntry = entry;
		for (uint32_t place = 0; place < count; ++place) {
			const CLodPartPages::Page& page = pages[entry + place];
			ClusterLODGroupDiskLocator locator{};
			locator.blobOffset = page.offset;
			locator.blobSizeBytes = page.bytes;
			locator.checksum = page.checksum;
			read.locators.push_back(locator);
		}
		read.request = std::move(requests[index]);
		read.source = std::move(source);
		read.generation = m_clodDiskStreamingGeneration.load(std::memory_order_acquire);
		read.ioTaskQueuedNs = CLodIoNowNs();
		reads.push_back(std::move(read));
		accepted[index] = true;
	}
	if (reads.empty()) return;
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingMutex);
	m_openReads.fetch_add(static_cast<uint32_t>(reads.size()), std::memory_order_relaxed);
	m_queuedReads.insert(m_queuedReads.end(), std::make_move_iterator(reads.begin()), std::make_move_iterator(reads.end()));
}

void CLodDiskStreamingPipeline::FillDebugStats(CLodStreamingDebugStats& stats) const {
	stats.ioAdmissionTarget = CLodIoAdmissionTarget();
	stats.ioWorkerCount = org::clod::CLodTaskRunner().BlockingThreadCount();
	stats.ioTaskBatchSize = CLodIoTaskBatchSize();
	{
		std::lock_guard<std::mutex> lock(m_clodDiskStreamingMutex);
		stats.queuedRequests = static_cast<uint32_t>(m_queuedReads.size());
		stats.queuedOrInFlightReads = m_openReads.load(std::memory_order_relaxed);
		stats.dispatchedOrInFlightReads = stats.queuedOrInFlightReads > stats.queuedRequests ? stats.queuedOrInFlightReads - stats.queuedRequests : 0u;
	}
	std::lock_guard<std::mutex> lock(m_clodDiskStreamingResultsMutex);
	stats.completedResults = static_cast<uint32_t>(m_completions.size());
	stats.pendingDirectStorageLaunches = static_cast<uint32_t>(m_gpuReadsToLaunch.size());
	stats.pendingDirectStorageUploads = static_cast<uint32_t>(m_gpuReadsInFlight.size());
	for (const CLodPageReadCompletion& completion : m_completions) stats.completedResultBytes += completion.bytes;
}

} // namespace org::clod
