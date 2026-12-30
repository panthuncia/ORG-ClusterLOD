#include "VirtualGeometry/Streaming/CLodStreamingTrace.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>

#include <BasicTelemetry/Telemetry.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <ORGClusterLOD/Runtime/CLodPartPages.h>

namespace org::clod {

CLodStreamingTrace::CLodStreamingTrace() {
	if (const char* path = std::getenv("ORGCLOD_REQUEST_TRACE_OUTPUT")) m_reportPath = path;
}

uint64_t CLodStreamingTrace::Now() const { return WantsTimes() ? basic_telemetry::NowNs() : 0u; }

void CLodStreamingTrace::Span::Add(uint64_t ticks, uint32_t page) {
	const auto clamped = static_cast<uint32_t>(std::min<uint64_t>(ticks, UINT32_MAX));
	++samples;
	sum += clamped;
	if (clamped <= worst) return;
	worst = clamped;
	worstPage = page;
}

CLodStreamingTrace::Record& CLodStreamingTrace::Active(uint32_t slot) {
	if (slot >= m_records.size()) m_records.resize(std::max<size_t>(slot + 1u, m_records.size() * 2u));
	Record& record = m_records[slot];
	if (!record.active) {
		const bool listed = record.listed;
		record = {};
		record.requestedTick = m_tick;
		record.active = record.listed = true;
		if (!listed) m_active.push_back(slot);
	}
	return record;
}

void CLodStreamingTrace::Requested(uint32_t slot, uint32_t page, uint32_t priority, uint64_t decodedNs) {
	Record& record = Active(slot);
	record.page = page;
	record.priority = std::max(record.priority, priority);
	if (WantsTimes() && record.id == 0u) {
		record.id = m_nextId++;
		record.requestedNs = decodedNs != 0u ? decodedNs : Now();
	}
}

void CLodStreamingTrace::Queued(uint32_t slot) {
	Record& record = Active(slot);
	if (record.queuedTick != 0u) return;
	record.queuedTick = m_tick;
	record.queuedNs = Now();
}

void CLodStreamingTrace::Repeated(uint32_t slot) {
	++Active(slot).repeats;
	++m_repeats;
}

void CLodStreamingTrace::ReadQueued(uint32_t slot) {
	Record& record = Active(slot);
	if (record.readQueuedTick != 0u) return;
	record.readQueuedTick = m_tick;
	record.readQueuedNs = Now();
}

void CLodStreamingTrace::ReadDone(uint32_t slot, const CLodPageReadCompletion& completion) {
	Record& record = Active(slot);
	++(completion.success ? m_readsDone : m_readsFailed);
	record.bytes = completion.bytes;
	record.taskQueuedNs = completion.ioTaskQueuedNs;
	record.taskStartedNs = completion.ioTaskStartedNs;
	record.taskEndedNs = completion.ioTaskCompletedNs;
	record.readDoneTick = m_tick;
	record.readDoneNs = Now();
	if (record.readQueuedTick != 0u) m_read.Add(m_tick - record.readQueuedTick, record.page);
}

void CLodStreamingTrace::WaitedForPages(uint32_t slot) {
	++Active(slot).waits;
	++m_waits;
}

void CLodStreamingTrace::Uploaded(uint32_t slot, uint64_t bytes) {
	Record& record = Active(slot);
	record.uploadedTick = m_tick;
	record.uploadedNs = Now();
	++m_uploads;
	m_uploadBytes += bytes;
	m_requestToUpload.Add(m_tick - record.requestedTick, record.page);
}

void CLodStreamingTrace::UploadSubmitted(uint32_t slot) {
	if (!WantsTimes() || slot >= m_records.size()) return;
	Record& record = m_records[slot];
	if (record.active && record.submittedNs == 0u) record.submittedNs = Now();
}

void CLodStreamingTrace::Usable(uint32_t slot) {
	if (slot >= m_records.size() || !m_records[slot].active) return;
	Record& record = m_records[slot];
	record.usableNs = Now();
	m_requestToUsable.Add(m_tick - record.requestedTick, record.page);
	if (record.uploadedTick != 0u) m_uploadToUsable.Add(m_tick - record.uploadedTick, record.page);
	Finish(slot, true);
}

void CLodStreamingTrace::Ended(uint32_t slot) {
	if (slot < m_records.size() && m_records[slot].active) Finish(slot, false);
}

void CLodStreamingTrace::Finish(uint32_t slot, bool usable) {
	Record& record = m_records[slot];
	constexpr size_t kMostDone = 100000u;
	if (record.id != 0u) {
		if (m_done.size() < kMostDone) m_done.push_back({ usable, record });
		else ++m_dropped;
	}
	const bool listed = record.listed;
	record = {};
	record.listed = listed;
}

void CLodStreamingTrace::TakeFigures(CLodStreamingOperationStats& stats) {
	stats.duplicateRequests = std::exchange(m_repeats, 0u);
	stats.preallocationDeferrals = std::exchange(m_waits, 0u);
	stats.completionSuccess = std::exchange(m_readsDone, 0u);
	stats.completionFailed = std::exchange(m_readsFailed, 0u);
	stats.uploadQueuedGroups = std::exchange(m_uploads, 0u);
	stats.uploadQueuedBytes = std::exchange(m_uploadBytes, 0u);
	stats.requestToUploadSamples = m_requestToUpload.samples;
	stats.requestToUploadAvgTicks = m_requestToUpload.Average();
	stats.requestToUploadWorstTicks = m_requestToUpload.worst;
	stats.requestToUploadWorstGroup = m_requestToUpload.worstPage;
	stats.requestToResidentSamples = m_requestToUsable.samples;
	stats.requestToResidentAvgTicks = m_requestToUsable.Average();
	stats.requestToResidentWorstTicks = m_requestToUsable.worst;
	stats.requestToResidentWorstGroup = m_requestToUsable.worstPage;
	stats.diskQueueToCompleteAvgTicks = m_read.Average();
	stats.diskQueueToCompleteWorstTicks = m_read.worst;
	stats.uploadToResidentAvgTicks = m_uploadToUsable.Average();
	stats.uploadToResidentWorstTicks = m_uploadToUsable.worst;
	m_requestToUpload = m_requestToUsable = m_read = m_uploadToUsable = {};

	const auto oldest = [this](uint64_t since, uint32_t page, uint32_t& worst, uint32_t& worstPage) {
		const auto age = static_cast<uint32_t>(std::min<uint64_t>(m_tick - since, UINT32_MAX));
		if (age <= worst) return;
		worst = age;
		worstPage = page;
	};
	size_t kept = 0u;
	for (const uint32_t slot : m_active) {
		Record& record = m_records[slot];
		if (!record.active) {
			record.listed = false;
			continue;
		}
		m_active[kept++] = slot;
		if (record.uploadedTick != 0u) oldest(record.uploadedTick, record.page, stats.pendingCommitMaxAgeTicks, stats.pendingCommitMaxAgeGroup);
		else if (record.readQueuedTick != 0u && record.readDoneTick == 0u) oldest(record.readQueuedTick, record.page, stats.diskIoMaxAgeTicks, stats.diskIoMaxAgeGroup);
		else if (record.queuedTick != 0u && record.readQueuedTick == 0u) oldest(record.queuedTick, record.page, stats.pendingCpuMaxAgeTicks, stats.pendingCpuMaxAgeGroup);
	}
	m_active.resize(kept);
}

void CLodStreamingTrace::Clear() {
	m_records.clear();
	m_active.clear();
}

void CLodStreamingTrace::WriteReport(const std::string& scheduler) const {
	if (!WantsTimes()) return;
	// A stage is there when both of its ends are.
	struct Stage {
		const char* name;
		uint64_t Record::*begin;
		uint64_t Record::*end;
	};
	static constexpr std::array<Stage, 9> kStages{ {
		{ "readback_to_cpu_queue", &Record::requestedNs, &Record::queuedNs },
		{ "cpu_queue_wait", &Record::queuedNs, &Record::readQueuedNs },
		{ "disk_io", &Record::readQueuedNs, &Record::readDoneNs },
		{ "io_task_queue", &Record::taskQueuedNs, &Record::taskStartedNs },
		{ "io_active_read", &Record::taskStartedNs, &Record::taskEndedNs },
		{ "io_result_wait", &Record::taskEndedNs, &Record::readDoneNs },
		{ "completion_to_upload", &Record::readDoneNs, &Record::uploadedNs },
		{ "upload_to_submit", &Record::uploadedNs, &Record::submittedNs },
		{ "submit_to_resident", &Record::submittedNs, &Record::usableNs },
	} };
	const auto microseconds = [](uint64_t begin, uint64_t end) { return begin != 0u && end >= begin ? (end - begin) / 1000u : uint64_t{ 0 }; };
	const auto summary = [](std::vector<uint64_t> values) {
		nlohmann::json result{ { "count", values.size() }, { "mean_us", 0.0 }, { "p50_us", 0u }, { "p95_us", 0u }, { "p99_us", 0u }, { "max_us", 0u } };
		if (values.empty()) return result;
		std::ranges::sort(values);
		uint64_t total = 0u;
		for (const uint64_t value : values) total += value;
		const auto at = [&](size_t percent) { return values[std::min(values.size() - 1u, ((values.size() - 1u) * percent + 99u) / 100u)]; };
		result["mean_us"] = static_cast<double>(total) / static_cast<double>(values.size());
		result["p50_us"] = at(50u);
		result["p95_us"] = at(95u);
		result["p99_us"] = at(99u);
		result["max_us"] = values.back();
		return result;
	};
	const auto describe = [&](const Record& record) {
		nlohmann::json stages;
		for (const Stage& stage : kStages) stages[stage.name] = microseconds(record.*stage.begin, record.*stage.end);
		return nlohmann::json{ { "request_id", record.id }, { "part", CLodEntryNamePart(record.page) }, { "entry", CLodEntryNameEntry(record.page) },
			{ "priority", record.priority }, { "uploaded_bytes", record.bytes }, { "duplicate_requests", record.repeats }, { "preallocation_deferrals", record.waits },
			{ "total_us", microseconds(record.requestedNs, record.usableNs) }, { "stages_us", std::move(stages) } };
	};

	std::array<std::vector<uint64_t>, kStages.size()> durations;
	std::vector<uint64_t> totals;
	std::vector<const Record*> usable;
	const uint64_t now = Now();
	uint64_t first = now, bytes = 0u;
	for (const Done& done : m_done) {
		if (!done.usable) continue;
		usable.push_back(&done.record);
		for (size_t stage = 0; stage < kStages.size(); ++stage) {
			const uint64_t begin = done.record.*kStages[stage].begin, end = done.record.*kStages[stage].end;
			if (begin != 0u && end >= begin) durations[stage].push_back((end - begin) / 1000u);
		}
		totals.push_back(microseconds(done.record.requestedNs, done.record.usableNs));
		first = std::min(first, done.record.requestedNs);
		bytes += done.record.bytes;
	}
	std::ranges::sort(usable, std::greater{}, [&](const Record* record) { return microseconds(record->requestedNs, record->usableNs); });
	std::vector<const Record*> active;
	for (const Record& record : m_records) {
		if (record.active && record.id != 0u) active.push_back(&record);
	}
	std::ranges::sort(active, {}, &Record::requestedNs);

	nlohmann::json summaries;
	for (size_t stage = 0; stage < kStages.size(); ++stage) summaries[kStages[stage].name] = summary(std::move(durations[stage]));
	summaries["request_to_resident"] = summary(std::move(totals));
	nlohmann::json worst = nlohmann::json::array(), oldest = nlohmann::json::array(), all = nlohmann::json::array();
	for (size_t i = 0; i < std::min<size_t>(usable.size(), 100u); ++i) worst.push_back(describe(*usable[i]));
	for (size_t i = 0; i < std::min<size_t>(active.size(), 100u); ++i) {
		oldest.push_back(describe(*active[i]));
		oldest.back()["age_us"] = microseconds(active[i]->requestedNs, now);
	}
	for (const Done& done : m_done) {
		all.push_back(describe(done.record));
		all.back()["outcome"] = done.usable ? "resident" : "terminal";
	}
	const double seconds = now > first ? static_cast<double>(now - first) / 1.0e9 : 0.0;
	const nlohmann::json report{ { "schema_version", 3u }, { "clock", "steady_clock_nanoseconds" },
		{ "counts", { { "resident", usable.size() }, { "terminal", m_done.size() - usable.size() }, { "active_at_shutdown", active.size() }, { "dropped", m_dropped } } },
		{ "summary_us", std::move(summaries) },
		{ "throughput", { { "measured_seconds", seconds }, { "resident_requests_per_second", seconds > 0.0 ? static_cast<double>(usable.size()) / seconds : 0.0 },
							{ "resident_mib_per_second", seconds > 0.0 ? static_cast<double>(bytes) / (1048576.0 * seconds) : 0.0 } } },
		{ "scheduler", nlohmann::json::parse(scheduler, nullptr, false) }, { "worst_resident_requests", std::move(worst) }, { "oldest_active_requests", std::move(oldest) },
		{ "requests", std::move(all) } };

	const std::filesystem::path path(m_reportPath);
	std::error_code error;
	if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), error);
	std::ofstream output(path, std::ios::trunc);
	if (!output) {
		spdlog::error("CLod request trace: failed to open the report '{}'", m_reportPath);
		return;
	}
	output << report.dump(2) << '\n';
	spdlog::info("CLod request trace: wrote {} completed requests to '{}'", m_done.size(), m_reportPath);
}

} // namespace org::clod
