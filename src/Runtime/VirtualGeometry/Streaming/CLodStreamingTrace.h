#pragma once

// Where the time of each load goes, by page (CLodPageResidency::Slot): figures for the operation stats each tick, and, with
// ORGCLOD_REQUEST_TRACE_OUTPUT, a report of every load at the end. Its cost follows the loads that are under way.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <ORGClusterLOD/Runtime/CLodGeometryTypes.h>
#include <ORGClusterLOD/Runtime/CLodTelemetry.h>

namespace org::clod {

class CLodStreamingTrace {
public:
	CLodStreamingTrace();

	bool WantsTimes() const { return !m_reportPath.empty(); }
	uint64_t Now() const; // 0 without a report

	void BeginTick(uint64_t tick) { m_tick = tick; }
	// page: CLodPackEntryName. decodedNs: when the readback with the request was read, 0 for now.
	void Requested(uint32_t slot, uint32_t page, uint32_t priority, uint64_t decodedNs);
	void Queued(uint32_t slot);
	void Repeated(uint32_t slot);
	void ReadQueued(uint32_t slot);
	void ReadDone(uint32_t slot, const CLodPageReadCompletion& completion);
	void WaitedForPages(uint32_t slot);
	void Uploaded(uint32_t slot, uint64_t bytes);
	void UploadSubmitted(uint32_t slot);
	void Usable(uint32_t slot);
	void Ended(uint32_t slot); // without becoming usable, or because it is there already

	// Adds the figures since the last call.
	void TakeFigures(CLodStreamingOperationStats& stats);
	// scheduler: what the streaming system says of itself, as JSON.
	void WriteReport(const std::string& scheduler) const;
	void Clear();

private:
	struct Record {
		uint64_t id = 0; // 0: without times
		uint64_t requestedNs = 0, queuedNs = 0, readQueuedNs = 0, taskQueuedNs = 0, taskStartedNs = 0, taskEndedNs = 0, readDoneNs = 0, uploadedNs = 0,
			submittedNs = 0, usableNs = 0;
		uint64_t requestedTick = 0, queuedTick = 0, readQueuedTick = 0, readDoneTick = 0, uploadedTick = 0;
		uint64_t bytes = 0;
		uint32_t page = 0;
		uint32_t priority = 0;
		uint32_t repeats = 0;
		uint32_t waits = 0; // ticks in which there were no pages for it
		bool active = false;
		bool listed = false; // in m_active
	};
	struct Done {
		bool usable = false;
		Record record;
	};
	struct Span {
		uint32_t samples = 0, worst = 0, worstPage = 0;
		uint64_t sum = 0;
		void Add(uint64_t ticks, uint32_t page);
		uint32_t Average() const { return samples != 0u ? static_cast<uint32_t>(sum / samples) : 0u; }
	};
	Record& Active(uint32_t slot);
	void Finish(uint32_t slot, bool usable);

	std::string m_reportPath;
	uint64_t m_tick = 0;
	std::vector<Record> m_records; // by slot
	std::vector<uint32_t> m_active; // slots, some of which may have ended since
	std::vector<Done> m_done;
	uint64_t m_nextId = 1;
	uint64_t m_dropped = 0;
	uint32_t m_repeats = 0, m_waits = 0, m_readsDone = 0, m_readsFailed = 0, m_uploads = 0;
	uint64_t m_uploadBytes = 0;
	Span m_requestToUpload, m_requestToUsable, m_read, m_uploadToUsable;
};

} // namespace org::clod
