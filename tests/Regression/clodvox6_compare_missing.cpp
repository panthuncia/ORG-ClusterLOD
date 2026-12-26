// Review 2026-12-26, round 6, clodvox-F6: CLodEval's "compare" exits 0 for "same" (docs/clod-evaluation.md). Results that lack
// metrics the other side has are not the same. Returns 0 pass, 1 bug, 2 broken control.
#include "Core/Results.h"

#include <cstdio>

using namespace org::clod::eval;

namespace {
MetricRecord Record(const char* id, double value)
{
	MetricRecord record;
	record.id = id;
	record.value = value;
	record.better = Better::Lower;
	record.analyzer = "test";
	record.analyzerVersion = 1u;
	record.asset = "asset";
	record.mesh = "mesh";
	return record;
}
}

int main()
{
	ResultSet full, changed, half, none;
	full.records = { Record("first", 1.0), Record("second", 2.0) };
	changed.records = { Record("first", 1.0), Record("second", 3.0) };
	half.records = { Record("first", 1.0) };
	if (ComparisonExitCode(Compare(full, full, 0.0, {})) != 0 || ComparisonExitCode(Compare(full, changed, 0.0, {})) != 1) {
		std::printf("CONTROL FAILED: equal results exit 0 and changed ones 1\n");
		return 2;
	}
	std::printf("CONTROL ok\n");
	const int halfCode = ComparisonExitCode(Compare(full, half, 0.0, {}));
	const int noneCode = ComparisonExitCode(Compare(full, none, 0.0, {}));
	if (halfCode == 0 || noneCode == 0) {
		std::printf("BUG clodvox-F6: expected a non-zero exit when one side lost metrics, got %d with one of two missing and %d with all missing\n", halfCode, noneCode);
		return 1;
	}
	return 0;
}
