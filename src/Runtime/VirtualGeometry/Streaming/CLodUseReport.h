#pragma once

// Reads the GPU's reports of the pages it uses (shaders/clodUsedPages.hlsl). A report says what changed since the one before, so none may be
// missing: after a gap the GPU is told to start again, and until its first report from there nothing is taken from the others.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>

#include <ORGClusterLOD/RootConstants/clodUsedPagesRootConstants.h>

#include "VirtualGeometry/Streaming/CLodPageStreamer.h"

namespace org::clod {

class CLodUseReportReader {
public:
	// For CLodStreamingRuntimeState::useRestart, on any thread.
	uint32_t RestartNumber() const { return m_restart.load(std::memory_order_acquire); }
	// The GPU's state is gone, or reports are.
	void Restart() {
		m_waiting = true;
		m_restart.fetch_add(1u, std::memory_order_acq_rel);
	}

	// report: the header and the entries, in the order the GPU made them. How many entries were taken.
	uint32_t Read(std::span<const uint32_t> report, CLodPageStreamer& streamer) {
		if (report.size() < CLOD_USE_REPORT_HEADER_WORDS || report[CLOD_USE_REPORT_RESTART] != RestartNumber()) return 0u;
		const uint32_t sequence = report[CLOD_USE_REPORT_SEQUENCE];
		if (sequence != (m_waiting ? 1u : m_sequence + 1u)) {
			Restart();
			++m_gaps;
			return 0u;
		}
		if (m_waiting) streamer.ForgetUse();
		m_waiting = false;
		m_sequence = sequence;
		const uint32_t count = EntryCount(report);
		for (const uint32_t entry : report.subspan(CLOD_USE_REPORT_HEADER_WORDS, count))
			streamer.SetUsed(entry & ~CLOD_USE_REPORT_STARTED, (entry & CLOD_USE_REPORT_STARTED) != 0u);
		return count;
	}
	uint64_t Gaps() const { return m_gaps; }

	static uint32_t EntryCount(std::span<const uint32_t> report) {
		return std::min({ report[CLOD_USE_REPORT_COUNT], uint32_t{ CLOD_USE_REPORT_CAPACITY }, static_cast<uint32_t>(report.size() - CLOD_USE_REPORT_HEADER_WORDS) });
	}

private:
	// Not small: what a new buffer holds must not look like it.
	std::atomic<uint32_t> m_restart{ 0x6C0D5E01u };
	uint32_t m_sequence = 0;
	bool m_waiting = true;
	uint64_t m_gaps = 0;
};

} // namespace org::clod
