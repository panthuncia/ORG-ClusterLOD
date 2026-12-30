#include "VirtualGeometry/Streaming/CLodPageStreamer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <format>
#include <ranges>
#include <utility>

#include <spdlog/spdlog.h>
#include <tracy/Tracy.hpp>

#include <ORGClusterLOD/ClusterLODShaderTypes.h>

#include "VirtualGeometry/Streaming/CLodStreamingTrace.h"

namespace org::clod {

namespace {

// How long a page must have been idle to make room for another: once the pool cannot grow, or rather than refusing a load. Before that it is Tick::idleMs.
constexpr uint64_t kColdMs = 500u;
constexpr uint64_t kWarmMs = 130u;
constexpr uint64_t kShortForMs = 10000u; // IsShortOfPages
// Of a pause between ticks, what counts for how much LetIdleGo may evict; and its most evictions a tick.
constexpr double kMostIdleSeconds = 0.1;
constexpr uint32_t kMostIdleEvictions = 32u;

uint64_t SteadyMs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint32_t OneHigher(uint32_t priority) { return priority >= CLodPageStreamer::kKeptPriority - 1u ? priority : priority + 1u; }

} // namespace

void CLodPageStreamer::Attach(ICLodGeometryStorage* storage) {
	PagePool* pool = storage != nullptr ? storage->GetCLodPagePool() : nullptr;
	if (m_storage == storage && m_pool == pool) return;
	m_storage = storage;
	m_pool = pool;
	m_slotOfAddress.assign(size_t{ 1 } << PagePool::kPageAddressBits, kNone);
	m_usedAddress.assign(m_slotOfAddress.size(), false);
	m_residency.coldAfter = kColdMs;
	m_residency.onCold = [this](Slot page, bool cold) {
		if (m_pages[page].poolPage != PagePool::kNoPage) m_pool->SetPageCold(m_pages[page].poolPage, cold);
	};
}

void CLodPageStreamer::Clear() {
	for (Slot slot = 0; IsAttached() && slot < m_residency.SlotEnd(); ++slot) {
		if (m_residency.IsPage(slot) && m_pages[slot].published != Published::Nothing) PublishSlot(slot, Published::Nothing);
	}
	if (m_pool != nullptr) m_pool->Reset();
	if (m_storage != nullptr) {
		for (const Retiring& retiring : m_retiring) {
			if (retiring.poolPage == PagePool::kNoPage) m_storage->SetCLodPartGone(retiring.part);
		}
		for (const auto& [number, part] : m_parts) {
			if (part.baseTold) m_storage->SetCLodPartBaseIn(number, part.info.activation, false);
			if (part.forgotten) m_storage->SetCLodPartGone(number);
		}
	}
	auto change = std::move(onChange);
	CLodStreamingTrace* const traceTo = trace;
	const bool sum = sumPriorities;
	const uint32_t branches = m_branches;
	*this = {};
	onChange = std::move(change);
	trace = traceTo;
	sumPriorities = sum;
	m_branches = branches;
	if (trace != nullptr) trace->Clear();
}

void CLodPageStreamer::BeginTick(const Tick& tick) {
	m_tick = tick;
	m_recentTicksMs[tick.number % m_recentTicksMs.size()] = NowMs();
	m_evictions = 0u;
	m_missedPages = {};
	m_pool->SetUploadBatch(tick.uploadBatch);
	for (Retiring& retiring : m_retiring) {
		if (retiring.lastFrame) continue;
		if (retiring.batch > tick.arrivedBatch) break;
		retiring.lastFrame = tick.framesSubmitted + 1u;
	}
	while (!m_retiring.empty() && m_retiring.front().lastFrame && *m_retiring.front().lastFrame <= tick.framesFinished) {
		const Retiring free = m_retiring.front();
		m_retiring.pop_front();
		if (free.poolPage != PagePool::kNoPage) {
			FreePage(free.poolPage);
		} else {
			--m_retiringNumbers;
			m_storage->SetCLodPartGone(free.part);
		}
	}
	Arrived();
	m_residency.AdvanceCold(NowMs());
	TellBases();
}

// ---- Parts

void CLodPageStreamer::AddPart(const CLodStreamedPart& part) {
	if (part.pages == nullptr) return;
	const auto found = m_parts.find(part.part);
	if (found == m_parts.end()) {
		Enter(part);
	} else if (found->second.leaving) {
		found->second.next = part;
	} else if (found->second.info.pages != part.pages) {
		// Another mesh under the number: its events were lost.
		Leave(part.part);
		AddPart(part);
	} else {
		if (part.keepBase || found->second.info.keepBase) KeepBase(part.part, part.keepBase);
		found->second.info.keepBase = part.keepBase;
		found->second.info.activation = part.activation;
		found->second.baseTold = false;
		NoteBase(part.part);
		m_earlyPages.append_range(part.earlyPages);
	}
}

void CLodPageStreamer::Enter(const CLodStreamedPart& part) {
	m_parts[part.part] = { .info = part };
	m_residency.AddPart(part.part, part.pages, m_branches);
	if (m_pages.size() < m_residency.SlotEnd()) m_pages.resize(m_residency.SlotEnd());
	const Slot first = m_residency.Find(part.part, 0u);
	for (Slot slot = first; slot < first + part.pages->EntryCount(); ++slot) m_pages[slot] = { .load = m_pages[slot].load + 1u };
	if (part.keepBase) KeepBase(part.part, true);
	NoteBase(part.part);
	m_earlyPages.append_range(part.earlyPages);
}

void CLodPageStreamer::RemovePart(uint32_t part) {
	const auto found = m_parts.find(part);
	if (found == m_parts.end()) return;
	if (found->second.leaving) found->second.next.reset();
	else Leave(part);
}

void CLodPageStreamer::SetParts(std::span<const CLodStreamedPart> parts, std::span<const CLodStreamingDomainSnapshot::Part> standIns) {
	std::unordered_set<uint32_t> wanted;
	for (const CLodStreamedPart& part : parts) wanted.insert(part.part);
	std::vector<uint32_t> unwanted;
	for (const auto& [number, _] : m_parts) {
		if (!wanted.contains(number)) unwanted.push_back(number);
	}
	for (const uint32_t number : unwanted) RemovePart(number);
	m_standIns.clear();
	for (const CLodStreamingDomainSnapshot::Part& part : standIns) m_standIns[part.standInPart] = { part.loaded, part.failed };
	for (const CLodStreamedPart& part : parts) AddPart(part);
}

void CLodPageStreamer::Leave(uint32_t part) {
	KeepBase(part, false);
	const Slot first = m_residency.Find(part, 0u);
	const Slot end = first + m_residency.PagesOf(part)->EntryCount();
	for (Slot slot = first; slot < end; ++slot) {
		if (m_residency.PageOf(slot).setPlace != 0u) continue;
		if (m_residency.IsIn(slot)) Evict(slot);
		else if (m_pages[slot].step != Step::None && m_pages[slot].step != Step::Reading) GiveUp(slot);
	}
	// Now, and the root page first: once the part is gone nothing says where its tables are.
	for (Slot slot = first; slot < end; ++slot) {
		if (m_pages[slot].published != Published::Nothing) PublishSlot(slot, Published::Nothing);
	}
	Part& gone = m_parts.at(part);
	gone.leaving = true;
	if (gone.reading == 0u) FinishLeaving(part);
}

void CLodPageStreamer::FinishLeaving(uint32_t part) {
	const Slot first = m_residency.Find(part, 0u);
	const Slot end = first + m_residency.PagesOf(part)->EntryCount();
	for (Slot slot = first; slot < end; ++slot) {
		m_pages[slot].changed = false;
		++m_pages[slot].load;
	}
	m_residency.RemovePart(part);
	const std::optional<CLodStreamedPart> next = std::move(m_parts.at(part).next);
	const bool forgotten = m_parts.at(part).forgotten;
	m_parts.erase(part);
	if (forgotten) RetireNumber(part);
	else if (next) Enter(*next);
}

void CLodPageStreamer::PartFailed(uint32_t standInPart) {
	m_standIns[standInPart].failed = true;
	// Unless a mesh of the host has the number by now.
	if (!m_parts.contains(standInPart)) m_storage->SetCLodRootPageAddress(standInPart, CLOD_DIRECTORY_UNLOADABLE);
}

void CLodPageStreamer::ForgetPart(uint32_t part) {
	m_standIns.erase(part);
	const auto found = m_parts.find(part);
	if (found == m_parts.end()) {
		RetireNumber(part);
		return;
	}
	found->second.forgotten = true;
	RemovePart(part);
}

// As a page's word: free once the batch has arrived that takes the root page back, and no frame before it is left.
void CLodPageStreamer::RetireNumber(uint32_t part) {
	m_storage->SetCLodRootPageAddress(part, 0u);
	m_retiring.push_back({ .batch = m_tick.uploadBatch, .part = part });
	++m_retiringNumbers;
}

void CLodPageStreamer::KeepBase(uint32_t part, bool keep) {
	const CLodPartPages& pages = *m_residency.PagesOf(part);
	const Slot root = m_residency.Find(part, 0u);
	const auto set = [&](Slot slot, bool wanted) {
		if (m_residency.IsKept(slot) != wanted) m_residency.Keep(slot, wanted, NowMs());
		if (wanted) m_missingKept.push_back(slot);
		// Pinned storage is for what is kept: there nothing is ever idle.
		else if (m_pages[slot].pinned && m_residency.IsIn(slot)) Evict(slot);
	};
	for (const uint32_t entry : pages.baseEntries) set(root + entry, keep && (pages.pages[entry].baseBranches & m_branches) != 0u);
	set(root, keep);
}

void CLodPageStreamer::SetBranches(uint32_t branches) {
	if (std::exchange(m_branches, branches) == branches) return;
	for (const auto& [number, part] : m_parts) {
		m_residency.SetBranches(number, branches, NowMs());
		if (part.leaving) continue;
		KeepBase(number, part.info.keepBase);
		NoteBase(number);
	}
}

void CLodPageStreamer::NoteBase(uint32_t part) {
	if (!std::exchange(m_parts.at(part).baseNoted, true)) m_basesNoted.push_back(part);
}

// What cannot be loaded counts: what is coarser stays in its place, and no wait ends it.
bool CLodPageStreamer::IsBasePublished(uint32_t part) const {
	const CLodPartPages& pages = *m_residency.PagesOf(part);
	const Slot root = m_residency.Find(part, 0u);
	return m_pages[root].published != Published::Nothing && std::ranges::none_of(pages.baseEntries, [&](uint32_t entry) {
		return (pages.pages[entry].baseBranches & m_branches) != 0u && m_pages[root + entry].published == Published::Nothing;
	});
}

void CLodPageStreamer::TellBases() {
	std::vector<uint32_t> waiting;
	for (const uint32_t number : std::exchange(m_basesNoted, {})) {
		const auto found = m_parts.find(number);
		if (found == m_parts.end() || !found->second.baseNoted) continue;
		Part& part = found->second;
		const bool in = !part.leaving && IsBasePublished(number);
		if (in && part.baseBatch > m_tick.arrivedBatch) {
			waiting.push_back(number);
			continue;
		}
		part.baseNoted = false;
		if (std::exchange(part.baseTold, in) != in) m_storage->SetCLodPartBaseIn(number, part.info.activation, in);
	}
	m_basesNoted.append_range(waiting);
}

void CLodPageStreamer::PartLoaded(uint32_t part, uint32_t priority) {
	m_standIns[part] = { .loaded = true };
	if (priority != 0u) RequestBase(part, priority, 0u);
}

void CLodPageStreamer::RequestEarlyPages() {
	for (const CLodStreamedPart::EarlyPage& early : std::exchange(m_earlyPages, {})) {
		if ((early.branches & m_branches) != 0u) Request(early.page, 1u);
	}
}

// ---- Requests

CLodPageStreamer::Slot CLodPageStreamer::Find(uint32_t page) const {
	const Slot slot = m_residency.Find(CLodEntryNamePart(page), CLodEntryNameEntry(page));
	return slot != kNone ? FirstOf(slot) : kNone;
}

bool CLodPageStreamer::IsPublished(uint32_t page) const {
	const Slot slot = Find(page);
	return slot != kNone && m_pages[slot].published == Published::Usable;
}

void CLodPageStreamer::AppendUnpublished(uint32_t page, std::vector<uint32_t>& out) {
	const size_t before = out.size();
	const auto append = [&](const auto& self, Slot slot) -> void {
		const uint32_t name = NameOf(slot);
		if (m_pages[slot].published == Published::Usable || std::find(out.begin() + static_cast<std::ptrdiff_t>(before), out.end(), name) != out.end()) return;
		m_residency.ForEachDependency(slot, [&](Slot on) { self(self, on); });
		out.push_back(name);
	};
	if (const Slot slot = Find(page); slot != kNone) append(append, slot);
	else out.push_back(page);
}

bool CLodPageStreamer::IsUnloadable(uint32_t page) {
	const uint32_t part = CLodEntryNamePart(page);
	// Unless a mesh of the host has the number by now: its pages are read as any other's.
	if (const auto standIn = m_standIns.find(part); standIn != m_standIns.end() && standIn->second.failed && !m_parts.contains(part)) return true;
	const Slot slot = Find(page);
	return slot != kNone && m_residency.IsUnloadable(slot);
}

void CLodPageStreamer::NoteSubmitted(uint64_t batch) {
	if (trace == nullptr || !trace->WantsTimes()) return;
	for (const Uploading& each : m_uploading) {
		if (each.batch > batch) break;
		if (each.batch == batch && m_residency.IsPage(each.slot) && m_pages[each.slot].load == each.load) trace->UploadSubmitted(each.slot);
	}
}

uint32_t CLodPageStreamer::RequestBase(uint32_t part, uint32_t priority, uint64_t decodedNs) {
	const CLodPartPages* pages = m_residency.PagesOf(part);
	if (pages == nullptr) return 0u;
	uint32_t begun = RequestPage(CLodPackEntryName(0u, part), priority, decodedNs);
	for (const uint32_t entry : pages->baseEntries) {
		if ((pages->pages[entry].baseBranches & m_branches) != 0u) begun += RequestPage(CLodPackEntryName(entry, part), priority, decodedNs);
	}
	return begun;
}

uint32_t CLodPageStreamer::Request(uint32_t page, uint32_t priority, uint64_t decodedNs) {
	const uint32_t number = CLodEntryNamePart(page);
	if (const auto standIn = m_standIns.find(number); standIn != m_standIns.end()) {
		if (!standIn->second.loaded && !standIn->second.failed) m_storage->RequestCLodPart(number, priority);
		// Whoever knows only the part wants what portals enter first.
		if (CLodEntryNameEntry(page) == 0u) return RequestBase(number, priority, decodedNs);
	}
	return RequestPage(page, priority, decodedNs);
}

uint32_t CLodPageStreamer::RequestPage(uint32_t page, uint32_t priority, uint64_t decodedNs) {
	const uint32_t number = CLodEntryNamePart(page);
	const auto part = m_parts.find(number);
	if (part == m_parts.end() || part->second.leaving) return 0u;
	const Slot slot = Find(page);
	if (slot == kNone || m_residency.IsUsable(slot) || m_residency.IsUnloadable(slot)) return 0u;
	uint32_t begun = 0u;
	m_missingScratch.clear();
	const uint32_t higher = OneHigher(priority);
	// Many pages of a frame wait for the same ones, which are asked for once in a tick. A sum of priorities needs every request.
	m_residency.AppendMissingDependencies(slot, m_missingScratch, [&](Slot on) {
		return !sumPriorities && m_pages[on].lastRequest == m_tick.number && m_pages[on].lastPriority >= higher && m_residency.StateOf(on) != CLodPageResidency::State::Absent;
	});
	for (const Slot on : m_missingScratch) begun += Load(on, higher, decodedNs) ? 1u : 0u;
	return begun + (Load(slot, priority, decodedNs) ? 1u : 0u);
}

// Whether that is a new load.
bool CLodPageStreamer::Load(Slot slot, uint32_t priority, uint64_t decodedNs) {
	Page& page = m_pages[slot];
	page.lastPriority = page.lastRequest == m_tick.number ? std::max(page.lastPriority, priority) : priority;
	page.lastRequest = m_tick.number;
	page.lastRequestFrame = m_tick.framesSubmitted;
	if (m_residency.IsIn(slot)) return false;
	if (trace != nullptr) trace->Requested(slot, NameOf(slot), priority, decodedNs);
	if (m_residency.StateOf(slot) == CLodPageResidency::State::Absent) {
		m_residency.BeginLoad(slot, NowMs());
		page.step = Step::Queued;
		page.priority = priority;
		m_queue.insert(KeyOf(priority, slot));
		if (trace != nullptr) trace->Queued(slot);
		return true;
	}
	if (trace != nullptr) trace->Repeated(slot);
	const uint32_t raised = sumPriorities && priority != kKeptPriority && page.priority != kKeptPriority
		? static_cast<uint32_t>(std::min<uint64_t>(uint64_t{ page.priority } + priority, kKeptPriority - 1u))
		: std::max(page.priority, priority);
	if (raised == page.priority) return false;
	if (page.step == Step::Queued) {
		m_queue.erase(KeyOf(page.priority, slot));
		m_queue.insert(KeyOf(raised, slot));
	}
	page.priority = raised;
	return false;
}

// Ends a load that does not come to anything. Its read, if it had one, has ended.
void CLodPageStreamer::GiveUp(Slot slot) {
	Page& page = m_pages[slot];
	if (page.step == Step::Queued) m_queue.erase(KeyOf(page.priority, slot));
	if (page.step == Step::Ready) {
		m_readyBytes -= m_ready.at(slot).bytes;
		m_ready.erase(slot);
	}
	// What was uploaded may still be on its way.
	if (page.poolPage != PagePool::kNoPage) Retire(slot, page.step == Step::Uploading ? page.batch : m_tick.uploadBatch - 1u);
	if (page.step == Step::Uploading) --m_uploads;
	page.step = Step::None;
	++page.load;
	m_residency.CancelLoad(slot, NowMs());
	if (trace != nullptr) trace->Ended(slot);
	if (m_residency.IsKept(slot)) m_missingKept.push_back(slot);
}

void CLodPageStreamer::Failed(Slot slot) {
	GiveUp(slot);
	if (++m_pages[slot].failures < kMostFailures) return;
	if (m_residency.SetUnloadable(slot)) {
		spdlog::warn("CLod streaming: page {} of part {} could not be read {} times in a row and is not asked for again; what is coarser stays in its place",
			m_residency.EntryOf(slot), m_residency.PartOf(slot), kMostFailures);
	}
	(void)m_residency.IsUnloadable(slot); // which tells
}

void CLodPageStreamer::StartReads(uint32_t budget) {
	ZoneScopedN("CLodPageStreamer::StartReads");
	for (const Slot slot : std::exchange(m_missingKept, {})) {
		if (m_residency.IsPage(slot) && m_residency.IsKept(slot) && !m_residency.IsIn(slot) && !m_residency.IsUnloadable(slot)) (void)Load(slot, kKeptPriority, 0u);
	}
	std::vector<CLodPageReadRequest> requests;
	std::vector<Slot> slots;
	const bool straight = !m_queue.empty() && m_storage->IsCLodGpuDirectReadEnabled();
	constexpr uint32_t kMostWithoutPages = 128u;
	uint32_t withoutPages = 0u;
	for (auto next = m_queue.begin(); next != m_queue.end();) {
		const Slot slot = next->second;
		Page& page = m_pages[slot];
		const bool kept = page.priority == kKeptPriority;
		if (!kept && budget == 0u) break;
		++next; // before the slot leaves the queue
		if (m_residency.IsUnloadable(slot)) {
			GiveUp(slot);
			continue;
		}
		CLodPageReadRequest request{ .page = NameOf(slot), .priority = page.priority };
		if (kept && straight) {
			// Pages of the others would wait here for reads that may no longer be wanted.
			if (withoutPages >= kMostWithoutPages) continue;
			if (!TakePages(slot, request.poolPages)) {
				++withoutPages;
				continue;
			}
		}
		m_queue.erase(KeyOf(page.priority, slot));
		page.step = Step::Reading;
		if (!kept) --budget;
		requests.push_back(std::move(request));
		slots.push_back(slot);
	}
	if (requests.empty()) return;
	std::vector<bool> accepted;
	m_storage->QueueCLodPageReads(std::move(requests), accepted);
	for (size_t i = 0; i < slots.size(); ++i) {
		if (i < accepted.size() && accepted[i]) {
			++m_parts.at(m_residency.PartOf(slots[i])).reading;
			++m_reading;
			if (trace != nullptr) trace->ReadQueued(slots[i]);
		} else {
			GiveUp(slots[i]);
		}
	}
}

// ---- Reads

void CLodPageStreamer::TakeReads() {
	ZoneScopedN("CLodPageStreamer::TakeReads");
	std::vector<CLodPageReadCompletion> completions;
	m_storage->DrainCompletedCLodPageReads(completions);
	for (CLodPageReadCompletion& completion : completions) {
		const uint32_t number = CLodEntryNamePart(completion.page);
		const Slot slot = Find(completion.page);
		if (slot == kNone || m_pages[slot].step != Step::Reading) {
			spdlog::error("CLod streaming: a read of page {} of part {} ended that was not under way", CLodEntryNameEntry(completion.page), number);
			continue;
		}
		Part& part = m_parts.at(number);
		--part.reading;
		--m_reading;
		if (trace != nullptr) trace->ReadDone(slot, completion);
		if (part.leaving) {
			GiveUp(slot);
			if (part.reading == 0u) FinishLeaving(number);
		} else if (completion.success) {
			if (CLodEntryNameEntry(completion.page) == 0u) m_pages[slot].directoryOffset = completion.directoryByteOffset;
			m_pages[slot].step = Step::Ready;
			m_readyBytes += completion.bytes;
			m_ready.emplace(slot, std::move(completion));
		} else if (completion.cancelled) {
			GiveUp(slot);
		} else {
			Failed(slot);
		}
	}
	if (m_ready.empty()) return;

	std::vector<QueueKey> order;
	order.reserve(m_ready.size());
	for (const auto& [slot, _] : m_ready) order.push_back(KeyOf(m_pages[slot].priority, slot));
	std::ranges::sort(order);
	for (const auto& [_, slot] : order) (void)Place(slot);
	// What no view has asked for since does not wait for room.
	for (const auto& [_, slot] : order) {
		if (m_pages[slot].step == Step::Ready && !m_residency.IsKept(slot) && m_tick.framesSubmitted > m_pages[slot].lastRequestFrame + m_tick.requestFrames) GiveUp(slot);
	}
}

// Whether the page is on its way to the GPU now. What it waits for goes first: a page without that would only take room.
bool CLodPageStreamer::Place(Slot slot) {
	const auto ready = m_ready.find(slot);
	if (ready == m_ready.end()) return false;
	// Every load that waits for a page comes here for it. Asking the pool for its room each time would fill the pool with empty slabs.
	if (m_pages[slot].missedTick == m_tick.number) return false;
	bool waits = false;
	std::vector<Slot> absent;
	m_residency.ForEachDependency(slot, [&](Slot on) {
		if (m_residency.IsIn(on) || m_pages[on].step == Step::Uploading || Place(on)) return;
		waits = true;
		if (m_residency.StateOf(on) == CLodPageResidency::State::Absent) absent.push_back(on);
	});
	if (!absent.empty()) {
		if (m_residency.IsUnloadable(slot)) {
			GiveUp(slot);
			return false;
		}
		// Went, or could not be read, since the request.
		for (const Slot on : absent) {
			const uint64_t lastRequest = m_pages[slot].lastRequest, lastRequestFrame = m_pages[slot].lastRequestFrame;
			(void)Load(on, OneHigher(m_pages[slot].priority), 0u);
			m_pages[on].lastRequest = lastRequest;
			m_pages[on].lastRequestFrame = lastRequestFrame;
		}
	}
	if (waits) {
		m_pages[slot].missedTick = m_tick.number;
		return false;
	}

	CLodPageReadCompletion& completion = ready->second;
	const uint32_t count = SetCount(slot);
	const uint32_t part = m_residency.PartOf(slot);
	if (!completion.inPool) {
		for (uint32_t i = 0; i < count; ++i) {
			const size_t bytes = completion.Content(i).size();
			if (bytes < PagePool::kPageOwnerByteOffset + sizeof(part) || bytes > m_residency.PageOf(slot + i).bytes) {
				Failed(slot);
				return false;
			}
		}
		if (!TakePages(slot, m_pagesScratch)) {
			if (trace != nullptr) trace->WaitedForPages(slot);
			return false;
		}
	}
	uint64_t bytes = 0u;
	for (uint32_t i = 0; i < count; ++i) {
		Page& page = m_pages[slot + i];
		if (completion.inPool) m_pool->UploadPageOwner(page.poolPage, part);
		else m_pool->UploadPage(page.poolPage, completion.Content(i), part);
		const uint64_t size = m_residency.PageOf(slot + i).bytes;
		bytes += size;
		PagePool::Traffic& traffic = m_pool->GetTraffic();
		traffic.readBytes.fetch_add(size, std::memory_order_relaxed);
		traffic.readPageBytes.fetch_add(m_pool->GetPageSize(page.poolPage), std::memory_order_relaxed);
		if (const uint64_t evicted = std::exchange(page.evictedMs, 0u); evicted != 0u) {
			traffic.rereadBytes.fetch_add(size, std::memory_order_relaxed);
			if (SteadyMs() - evicted <= 10000u) traffic.reread10sBytes.fetch_add(size, std::memory_order_relaxed);
		}
	}
	m_streamedBytes += bytes;
	if (trace != nullptr) trace->Uploaded(slot, bytes);
	m_readyBytes -= completion.bytes;
	m_ready.erase(ready);
	m_pages[slot].step = Step::Uploading;
	m_pages[slot].batch = m_tick.uploadBatch;
	++m_uploads;
	m_uploading.push_back({ slot, m_pages[slot].load, m_tick.uploadBatch });
	return true;
}

void CLodPageStreamer::Arrived() {
	std::vector<uint8_t> classes;
	while (!m_uploading.empty() && m_uploading.front().batch <= m_tick.arrivedBatch) {
		const Uploading done = m_uploading.front();
		m_uploading.pop_front();
		if (!m_residency.IsPage(done.slot) || m_pages[done.slot].load != done.load || m_pages[done.slot].step != Step::Uploading) continue;
		Page& page = m_pages[done.slot];
		page.step = Step::None;
		page.failures = 0u;
		++page.load;
		--m_uploads;
		const uint32_t count = SetCount(done.slot);
		classes.clear();
		bool leaving = false;
		for (Slot each = done.slot; each < done.slot + count; ++each) {
			const uint32_t poolPage = m_pages[each].poolPage;
			classes.push_back(page.pinned ? CLodPageResidency::kNoClass : static_cast<uint8_t>(m_pool->GetPageSizeClassIndex(poolPage)));
			leaving |= m_pool->IsPageLeaving(poolPage);
		}
		m_residency.Arrive(done.slot, classes, NowMs());
		for (Slot each = done.slot; each < done.slot + count; ++each) {
			if (m_usedAddress[m_pool->GetPageAddress(m_pages[each].poolPage)]) m_residency.AddUse(done.slot, NowMs());
		}
		if (leaving) m_leavingArrivals.push_back(done.slot);
		// Something stopped keeping it while it was on its way.
		if (page.pinned && !m_residency.IsKept(done.slot)) Evict(done.slot);
	}
}

// ---- Pages of the pool

bool CLodPageStreamer::TakePages(Slot slot, std::vector<uint32_t>& pages) {
	pages.clear();
	const uint32_t count = SetCount(slot);
	const bool pinned = m_residency.IsKept(slot);
	const PagePool::Role role = pinned ? PagePool::Role::Pinned : PagePool::Role::Streaming;
	bool tooSmall = pinned;
	for (uint32_t i = 0; i < count; ++i) {
		const uint32_t sizeClass = m_pool->SelectPageSizeClassIndex(role, m_residency.PageOf(slot + i).bytes);
		const uint32_t page = pinned ? m_pool->TakePage(role, sizeClass) : TakeStreamingPage(sizeClass, tooSmall);
		if (page == PagePool::kNoPage) break;
		pages.push_back(page);
	}
	if (pages.size() < count) {
		m_pages[slot].missedTick = m_tick.number;
		for (const uint32_t page : pages) m_pool->GiveUnusedPage(page);
		pages.clear();
		// All that the set needs, not only the page that was missing.
		for (uint32_t i = 0; i < count && tooSmall; ++i) {
			const uint32_t sizeClass = m_pool->SelectPageSizeClassIndex(role, m_residency.PageOf(slot + i).bytes);
			m_pool->Want(role, sizeClass, m_pool->GetClassPageSize(sizeClass));
		}
		return false;
	}
	m_pages[slot].pinned = pinned;
	for (uint32_t i = 0; i < count; ++i) TakePoolPage(slot + i, pages[i]);
	return true;
}

void CLodPageStreamer::TakePoolPage(Slot page, uint32_t poolPage) {
	m_pages[page].poolPage = poolPage;
	if (poolPage >= m_slotOfPoolPage.size()) m_slotOfPoolPage.resize(std::max<size_t>(m_pool->GetTotalPageCount(), poolPage + 1u), kNone);
	m_slotOfPoolPage[poolPage] = page;
	m_slotOfAddress[m_pool->GetPageAddress(poolPage)] = page;
}

uint32_t CLodPageStreamer::TakeStreamingPage(uint32_t sizeClass, bool& tooSmall) {
	const uint32_t page = m_pool->TakePage(PagePool::Role::Streaming, sizeClass);
	if (page != PagePool::kNoPage) return page;
	const bool coming = m_pool->IsComing(PagePool::Role::Streaming, sizeClass);
	if (m_pool->CanGrow(sizeClass) && coming) {
		tooSmall = true;
		return PagePool::kNoPage;
	}
	// No more goes than the loads of this tick miss. What goes is not free at once: the load comes again.
	++m_missedPages[sizeClass];
	if (m_retiringPages[sizeClass] >= m_missedPages[sizeClass]) return PagePool::kNoPage;
	// While the pool may still grow, only what nothing came back to for long: evicting a page that a turn of the camera brings back costs a
	// read, a free slab costs nothing.
	bool budgetSpent = false;
	if (EvictIdle(sizeClass, m_pool->CanGrow(sizeClass) ? m_tick.idleMs : kColdMs, budgetSpent) != 0u || budgetSpent) return PagePool::kNoPage;
	// All that this class would evict is in use: it needs more pages.
	tooSmall = true;
	if (m_pool->CanGrow(sizeClass) || coming) return PagePool::kNoPage;
	// At the limit another class gives a slab. Meanwhile pages go that are only warm, never ones in use: refusing keeps what is coarser,
	// evicting would go back and forth.
	m_shortUntilMs = NowMs() + kShortForMs;
	(void)m_pool->MoveSlabTo(sizeClass);
	(void)EvictIdle(sizeClass, kWarmMs, budgetSpent);
	return PagePool::kNoPage;
}

uint32_t CLodPageStreamer::EvictIdle(uint32_t sizeClass, uint64_t idleMs, bool& budgetSpent) {
	uint32_t evicted = 0u;
	while (m_retiringPages[sizeClass] < m_missedPages[sizeClass]) {
		const Slot oldest = m_residency.OldestIdle(sizeClass);
		if (oldest == kNone || NowMs() < m_residency.IdleSince(oldest) + idleMs) break;
		if (m_evictions >= m_tick.mostEvictions) {
			budgetSpent = true;
			break;
		}
		++m_evictions;
		++evicted;
		Evict(FirstOf(oldest));
	}
	return evicted;
}

void CLodPageStreamer::LetIdleGo() {
	// By time and not by tick, so that memory goes back at the same pace whatever the frame rate is.
	const double passed = std::clamp(m_tick.seconds - std::exchange(m_idleBytesAt, m_tick.seconds), 0.0, kMostIdleSeconds);
	const double pace = static_cast<double>(m_tick.idleBytesPerSecond);
	m_idleBytes = std::min(m_idleBytes + static_cast<int64_t>(passed * pace), static_cast<int64_t>(kMostIdleSeconds * pace));
	// Whatever the limit is, not what one of the last ticks still used.
	const uint64_t recent = m_recentTicksMs[(m_tick.number + 1u) % m_recentTicksMs.size()];
	m_idleLeft = false;
	for (uint32_t evictions = 0u;; ++evictions) {
		Slot oldest = kNone;
		for (uint32_t sizeClass = 0; sizeClass < PagePool::kPageSizeClassCount; ++sizeClass) {
			const Slot each = m_residency.OldestIdle(sizeClass);
			if (each != kNone && (oldest == kNone || m_residency.IdleSince(each) < m_residency.IdleSince(oldest))) oldest = each;
		}
		if (oldest == kNone || m_residency.IdleSince(oldest) >= recent || NowMs() < m_residency.IdleSince(oldest) + m_tick.idleMs) return;
		if (m_idleBytes <= 0 || evictions == kMostIdleEvictions) {
			m_idleLeft = true;
			return;
		}
		m_idleBytes -= static_cast<int64_t>(Evict(FirstOf(oldest)));
	}
}

uint64_t CLodPageStreamer::Evict(Slot slot) {
	uint64_t evicted = 0u;
	std::vector<Slot> gone = std::move(m_goneScratch);
	gone.clear();
	m_residency.Evict(slot, NowMs(), gone);
	const uint64_t now = SteadyMs();
	for (const Slot each : gone) {
		PagePool::Traffic& traffic = m_pool->GetTraffic();
		for (Slot page = each; page < each + SetCount(each); ++page) {
			const uint32_t sizeClass = m_pool->GetPageSizeClassIndex(m_pages[page].poolPage);
			const uint64_t bytes = m_pool->GetClassPageSize(sizeClass);
			traffic.evictedBytes.fetch_add(bytes, std::memory_order_relaxed);
			evicted += bytes;
			if (m_pool->CanGrow(sizeClass)) traffic.evictedWithRoomBytes.fetch_add(bytes, std::memory_order_relaxed);
			m_pages[page].evictedMs = now;
		}
		// A page that the GPU was told of goes with the batch that takes its word back. The others were taken back before, or never told.
		Retire(each, m_pages[each].published == Published::Usable ? m_tick.uploadBatch : m_tick.uploadBatch - 1u);
		if (m_residency.IsKept(each)) m_missingKept.push_back(each);
	}
	m_goneScratch = std::move(gone);
	return evicted;
}

// The pages of the set are nobody's: free once the batch has arrived and no frame before it is left.
void CLodPageStreamer::Retire(Slot slot, uint64_t batch) {
	for (Slot each = slot; each < slot + SetCount(slot); ++each) {
		const uint32_t poolPage = std::exchange(m_pages[each].poolPage, PagePool::kNoPage);
		if (poolPage == PagePool::kNoPage) continue;
		m_slotOfPoolPage[poolPage] = kNone;
		m_slotOfAddress[m_pool->GetPageAddress(poolPage)] = kNone;
		if (!m_pool->IsPinned(poolPage)) ++m_retiringPages[m_pool->GetPageSizeClassIndex(poolPage)];
		m_retiring.push_back({ .poolPage = poolPage, .batch = batch });
	}
}

void CLodPageStreamer::FreePage(uint32_t poolPage) {
	if (!m_pool->IsPinned(poolPage)) --m_retiringPages[m_pool->GetPageSizeClassIndex(poolPage)];
	m_pool->GivePage(poolPage);
}

void CLodPageStreamer::MoveSlabs() {
	ZoneScopedN("CLodPageStreamer::MoveSlabs");
	PagePool::Tick tick{ .seconds = m_tick.seconds, .arrivedUploads = m_tick.arrivedBatch };
	for (uint32_t sizeClass = 0; sizeClass < PagePool::kPageSizeClassCount; ++sizeClass) {
		const Slot oldest = m_residency.OldestIdle(sizeClass);
		tick.ahead[sizeClass] = oldest == kNone || NowMs() < m_residency.IdleSince(oldest) + m_tick.idleMs;
	}
	const PagePool::Changes& changes = m_pool->Update(tick);
	m_goneSlabs = changes.gone;
	// Checks that slabs in use can go: one after the other does.
	static const bool stress = [] {
		const char* text = std::getenv("ORGCLOD_PAGE_SLAB_VALIDATE");
		return text != nullptr && text[0] == '2';
	}();
	if (stress && m_tick.number % 40u == 0u) (void)m_pool->VacateNext();

	const PagePool::LeavingSlab leaving = m_pool->Leaving();
	if (leaving.pageCount == 0u) {
		m_leavingArrivals.clear();
	} else {
		if (leaving.number != m_leavingNumber) {
			m_leavingNumber = leaving.number;
			m_leavingCursor = 0u;
			m_leavingArrivals.clear();
		}
		constexpr uint32_t kMostPerTick = 256u;
		uint32_t evictions = 0u;
		// One that is on its way there comes to m_leavingArrivals; one that retires goes by itself.
		const auto evict = [&](Slot page) {
			if (page == kNone || !m_residency.IsPage(page) || !m_residency.IsIn(FirstOf(page))) return;
			Evict(FirstOf(page));
			++evictions;
		};
		for (; m_leavingCursor < leaving.pageCount && evictions < kMostPerTick; ++m_leavingCursor) {
			const uint32_t poolPage = leaving.firstPage + m_leavingCursor;
			evict(poolPage < m_slotOfPoolPage.size() ? m_slotOfPoolPage[poolPage] : kNone);
		}
		while (!m_leavingArrivals.empty() && evictions < kMostPerTick) {
			const Slot slot = m_leavingArrivals.back();
			m_leavingArrivals.pop_back();
			bool there = false; // by now it can be somewhere else
			if (m_residency.IsPage(slot) && m_residency.IsIn(slot)) {
				for (Slot each = slot; each < slot + SetCount(slot); ++each) there |= m_pool->IsPageLeaving(m_pages[each].poolPage);
			}
			if (there) evict(slot);
		}
	}
	m_pool->Report(m_tick.seconds);
}

// ---- Use

void CLodPageStreamer::SetUsed(uint32_t address, bool used) {
	if (address == 0u || address >= m_usedAddress.size() || m_usedAddress[address] == used) return;
	m_usedAddress[address] = used;
	if (used) {
		++m_usedCount;
		if (m_usedAddresses.size() > 2u * m_usedCount + 4096u) std::erase_if(m_usedAddresses, [this](uint32_t each) { return !m_usedAddress[each]; });
		m_usedAddresses.push_back(address);
	} else {
		--m_usedCount;
	}
	const Slot page = m_slotOfAddress[address];
	if (page == kNone || !m_residency.IsIn(FirstOf(page))) return; // counted when it is in
	if (used) m_residency.AddUse(FirstOf(page), NowMs());
	else m_residency.RemoveUse(FirstOf(page), NowMs());
}

void CLodPageStreamer::ForgetUse() {
	for (const uint32_t address : std::exchange(m_usedAddresses, {})) SetUsed(address, false);
}

// ---- What the GPU is told

void CLodPageStreamer::MarkChanged(Slot slot) {
	if (std::exchange(m_pages[slot].changed, true)) return;
	m_changed.push_back(slot);
}

void CLodPageStreamer::Publish() {
	ZoneScopedN("CLodPageStreamer::Publish");
	for (const CLodPageResidency::Change& change : m_residency.Changes()) MarkChanged(change.slot);
	m_residency.Changes().clear();
	if (m_changed.empty()) return;
	std::ranges::sort(m_changed); // a part's root page comes first
	m_words.clear();
	for (const Slot slot : m_changed) {
		if (!m_residency.IsPage(slot) || !std::exchange(m_pages[slot].changed, false)) continue;
		const Published now = m_residency.IsUsable(slot) ? Published::Usable : m_residency.IsKnownUnloadable(slot) ? Published::Unloadable : Published::Nothing;
		if (now != m_pages[slot].published) PublishSlot(slot, now);
	}
	m_changed.clear();
	WriteWords();
}

void CLodPageStreamer::PublishSlot(Slot slot, Published now) {
	const uint32_t part = m_residency.PartOf(slot), entry = m_residency.EntryOf(slot), count = SetCount(slot);
	const CLodPartPages& pages = m_residency.PagesOfSlot(slot);
	const Published before = std::exchange(m_pages[slot].published, now);
	if (entry == 0u || pages.pages[entry].baseBranches != 0u) {
		m_parts.at(part).baseBatch = m_tick.uploadBatch;
		NoteBase(part);
	}
	std::vector<uint32_t>& addresses = m_pagesScratch;
	addresses.clear();
	for (Slot page = slot; now == Published::Usable && page < slot + count; ++page) addresses.push_back(m_pool->GetPageAddress(m_pages[page].poolPage));
	const auto write = [&](Slot page, uint32_t value) {
		if (std::exchange(m_pages[page].word, value) != value) m_words.push_back({ part, page - (slot - entry), value, page });
	};
	if (entry == 0u) {
		const auto standIn = m_standIns.find(part);
		const bool never = now == Published::Unloadable || (standIn != m_standIns.end() && standIn->second.failed);
		m_storage->SetCLodRootPageAddress(part, now == Published::Usable ? addresses[0] : never ? CLOD_DIRECTORY_UNLOADABLE : 0u);
		// Its directory comes empty from the file. The other pages of its own set are written with it, and what can never load is said again; nothing else can be usable yet.
		for (Slot page = slot + 1u; page < slot + pages.EntryCount(); ++page) {
			m_pages[page].word = 0u;
			if (now != Published::Usable) continue;
			if (page < slot + count) write(page, addresses[page - slot]);
			else if (m_pages[FirstOf(page)].published == Published::Unloadable) write(page, CLOD_DIRECTORY_UNLOADABLE);
		}
		if (const auto& references = m_parts.at(part).info.references; now == Published::Usable && references != nullptr && !references->empty()) {
			// They are in front of the directory, the first one last.
			std::vector<uint32_t> rows;
			for (const CLodPartReference& reference : *references | std::views::reverse) rows.append_range(std::array{ reference.part, reference.rootSlot });
			m_pool->UploadPageWords(m_pages[slot].poolPage, m_pages[slot].directoryOffset - static_cast<uint32_t>(rows.size() * sizeof(uint32_t)), rows);
		}
	} else if (m_pages[slot - entry].published == Published::Usable) {
		for (uint32_t i = 0; i < count; ++i) write(slot + i, now == Published::Usable ? addresses[i] : now == Published::Unloadable ? CLOD_DIRECTORY_UNLOADABLE : 0u);
	}
	if (trace != nullptr && now == Published::Usable) trace->Usable(slot);
	if (onChange) onChange({ part, entry, before, now, addresses, pages });
}

void CLodPageStreamer::WriteWords() {
	// By part and entry, as the slots are. Words between two that changed are written again rather than starting another copy.
	constexpr uint32_t kMostBetween = 8u;
	std::ranges::sort(m_words, {}, &Word::slot);
	std::vector<uint32_t> values;
	for (size_t i = 0; i < m_words.size();) {
		const Word first = m_words[i];
		values.clear();
		size_t end = i;
		for (; end < m_words.size() && m_words[end].part == first.part && m_words[end].entry <= first.entry + values.size() + kMostBetween; ++end) {
			for (uint32_t entry = first.entry + static_cast<uint32_t>(values.size()); entry <= m_words[end].entry; ++entry)
				values.push_back(m_pages[first.slot + (entry - first.entry)].word);
		}
		const Page& root = m_pages[first.slot - first.entry];
		m_pool->UploadPageWords(root.poolPage, root.directoryOffset + first.entry * static_cast<uint32_t>(sizeof(uint32_t)), values);
		i = end;
	}
	m_words.clear();
}

// ---- Figures

CLodPageStreamer::Figures CLodPageStreamer::GetFigures() const {
	return { .queued = static_cast<uint32_t>(m_queue.size()), .reading = m_reading, .ready = static_cast<uint32_t>(m_ready.size()), .uploading = m_uploads,
		.usablePages = m_residency.UsablePages(), .retiringPages = static_cast<uint32_t>(m_retiring.size()) - m_retiringNumbers, .readyBytes = m_readyBytes, .usedPages = m_usedCount };
}

uint32_t CLodPageStreamer::CountPagesIn(std::span<const std::pair<uint32_t, uint32_t>> addresses) const {
	uint32_t count = 0u;
	for (const Page& page : m_pages) {
		if (page.poolPage == PagePool::kNoPage) continue;
		const uint32_t address = m_pool->GetPageAddress(page.poolPage);
		if (address == 0u || std::ranges::any_of(addresses, [address](const auto& range) { return address >= range.first && address <= range.second; })) ++count;
	}
	return count;
}

std::set<uint32_t> CLodPageStreamer::PublishedAddresses() const {
	std::set<uint32_t> addresses;
	for (Slot slot = 0; slot < m_residency.SlotEnd(); ++slot) {
		if (!m_residency.IsPage(slot) || m_residency.EntryOf(slot) >= m_residency.PagesOfSlot(slot).EntryCount()) continue;
		if (m_pages[FirstOf(slot)].published == Published::Usable) addresses.insert(m_pool->GetPageAddress(m_pages[slot].poolPage));
	}
	return addresses;
}

std::string CLodPageStreamer::Describe(uint32_t name) const {
	const Slot slot = Find(name);
	if (slot == kNone) return std::format("part {} entry {}: not there", CLodEntryNamePart(name), CLodEntryNameEntry(name));
	static constexpr const char* kStates[] = { "absent", "loading", "in", "usable" };
	static constexpr const char* kSteps[] = { "no load", "queued", "being read", "read, waits for pages or what is coarser", "uploading" };
	static constexpr const char* kTold[] = { "nothing", "usable", "unloadable" };
	const Page& page = m_pages[slot];
	std::string text = std::format("part {} entry {}: {}, {}, told {}, pool page {}, priority {}, last asked for in tick {}, {} failures{}{}{}", m_residency.PartOf(slot),
		m_residency.EntryOf(slot), kStates[static_cast<size_t>(m_residency.StateOf(slot))], kSteps[static_cast<size_t>(page.step)], kTold[static_cast<size_t>(page.published)],
		static_cast<int32_t>(page.poolPage), page.priority, page.lastRequest, page.failures, m_residency.IsKept(slot) ? ", kept" : "", m_residency.IsUsed(slot) ? ", used" : "",
		m_residency.IsHeld(slot) ? ", held" : "");
	const auto part = m_parts.find(m_residency.PartOf(slot));
	if (part != m_parts.end() && part->second.leaving) text += ", its part is leaving";
	return text;
}

std::string CLodPageStreamer::FindError() const {
	if (std::string error = m_residency.FindError(); !error.empty()) return error;
	using State = CLodPageResidency::State;
	uint32_t queued = 0u, reading = 0u, ready = 0u, uploading = 0u;
	uint64_t used = 0u, missed = 0u;
	for (Slot slot = 0; slot < m_residency.SlotEnd(); ++slot) {
		if (!m_residency.IsPage(slot) || m_residency.EntryOf(slot) >= m_residency.PagesOfSlot(slot).EntryCount()) continue;
		const Page& page = m_pages[slot];
		if (m_pages[FirstOf(slot)].missedTick == m_tick.number) {
			const PagePool::Role role = m_residency.IsKept(FirstOf(slot)) ? PagePool::Role::Pinned : PagePool::Role::Streaming;
			missed += m_pool->GetClassPageSize(m_pool->SelectPageSizeClassIndex(role, m_residency.PageOf(slot).bytes));
		}
		const Slot first = FirstOf(slot), root = slot - m_residency.EntryOf(slot);
		const State state = m_residency.StateOf(first);
		const auto name = [&] { return Describe(NameOf(slot)); };
		if (page.poolPage != PagePool::kNoPage) {
			if (m_slotOfPoolPage[page.poolPage] != slot || m_slotOfAddress[m_pool->GetPageAddress(page.poolPage)] != slot) return "the pool page of another: " + name();
			used += m_usedAddress[m_pool->GetPageAddress(page.poolPage)] ? 1u : 0u;
		}
		if (state >= State::In && page.poolPage == PagePool::kNoPage) return "in without a page of the pool: " + name();
		if (state == State::Absent && page.poolPage != PagePool::kNoPage) return "absent with a page of the pool: " + name();
		const Published told = m_pages[first].published;
		if ((told == Published::Usable) != (state == State::Usable)) return "the GPU was told otherwise: " + name();
		const uint32_t word = slot == root || m_pages[root].published != Published::Usable ? 0u
			: told == Published::Usable ? m_pool->GetPageAddress(page.poolPage) : told == Published::Unloadable ? CLOD_DIRECTORY_UNLOADABLE : 0u;
		if (page.word != word) return std::format("the directory's word is {:#x}, not {:#x}: {}", page.word, word, name());
		if (slot != first) continue;
		if ((page.step != Step::None) != (state == State::Loading)) return "a load without its state, or the other way round: " + name();
		if ((page.step == Step::Queued) != m_queue.contains(KeyOf(page.priority, slot))) return "queued otherwise than it says: " + name();
		if ((page.step == Step::Ready) != m_ready.contains(slot)) return "ready otherwise than it says: " + name();
		queued += page.step == Step::Queued ? 1u : 0u;
		reading += page.step == Step::Reading ? 1u : 0u;
		ready += page.step == Step::Ready ? 1u : 0u;
		uploading += page.step == Step::Uploading ? 1u : 0u;
		if (m_residency.IsKept(slot) && state == State::Absent && !m_residency.IsKnownUnloadable(slot) && !std::ranges::contains(m_missingKept, slot))
			return "kept, absent and forgotten: " + name();
		if (state >= State::In) {
			uint32_t uses = 0u;
			for (Slot each = slot; each < slot + SetCount(slot); ++each) uses += m_usedAddress[m_pool->GetPageAddress(m_pages[each].poolPage)] ? 1u : 0u;
			if ((uses != 0u) != m_residency.IsUsed(slot)) return "used otherwise than the GPU says: " + name();
		}
	}
	for (const auto& [number, part] : m_parts) {
		if (!part.leaving && !part.baseNoted && part.baseTold != IsBasePublished(number)) return std::format("the base of part {} is {}, and the storage was told otherwise", number, part.baseTold ? "out" : "in");
		if (part.baseNoted != std::ranges::contains(m_basesNoted, number)) return std::format("the base of part {} is to be told of, or not", number);
	}
	if (m_pool->GetWantedBytes() > missed) return std::format("the pool is asked for {} bytes and the loads miss {}", m_pool->GetWantedBytes(), missed);
	if (queued != m_queue.size() || reading != m_reading || ready != m_ready.size() || uploading != m_uploads) {
		return std::format("loads counted: {} queued, {} being read, {} ready, {} uploading; found {}, {}, {}, {}", m_queue.size(), m_reading, m_ready.size(), m_uploads, queued,
			reading, ready, uploading);
	}
	return {};
}

} // namespace org::clod
