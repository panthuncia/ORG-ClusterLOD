// clodcull-F1. The visible-cluster allocation of ClusterCullBody (clodClusterCull.hlsli, both culling backends) in phase 1 and then in
// phase 2 of a frame. The buffer has room for all clusters of both phases, so phase 2 must write every one of its clusters.
// The kernel is the production text of the allocation, cut at run time, around thread inputs. As in the culling passes, the replay state
// is not reset between the phases (only the first pass calls ResetOcclusionReplayState): a fix that resets its counter in C++ needs the
// same reset here.
// Controls: with ample room both phases write everything, and phase 2 never writes past the buffer's end.
// WARP with BR_GPU_TESTS_WARP=1. Returns 0 pass, 1 bug, 2 broken control or setup.
#include <cstdio>
#include <exception>

#include "limits_args_kernel.h"
#include "clodculling_shader_text.h"
#include "vsm6_shader_text.h"

namespace {

using namespace limits_test;

enum Buffer : uint32_t { kReplayState, kPhase1Counter, kPhase2Counter };
constexpr uint32_t kReplayStateWords = 10; // CLodReplayBufferState
constexpr uint32_t kThreads = 32;

std::string Kernel() {
	const std::string culling = clodcull_test::CullingText();
	std::string text = "#define CLOD_WG_FLAGS UintRootConstant0\n#define WGTelemetryAdd(counter, value)\n";
	text += vsm_review::Line(ReadText(CLOD_WG_ROOT_CONSTANTS), "#define CLOD_WG_FLAG_PHASE2");
	text += vsm_review::Block(ReadText(CLOD_STRUCTS), "struct CLodReplayBufferState");
	text += vsm_review::Block(ReadText(WAVE_INTRINSICS), "uint WaveFirstLaneFromMask(");
	text += vsm_review::Block(culling, "bool CLodWorkGraphIsPhase2(");
	text += vsm_review::Block(culling, "void CLodNoteVirtualShadowWorkDropped(");
	text += R"(
[numthreads(32, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<CLodReplayBufferState> replayState = ResourceDescriptorHeap[1];
    RWStructuredBuffer<uint> visibleClusterCounter = ResourceDescriptorHeap[UintRootConstant3];
    StructuredBuffer<uint> phase1HWBaseCounter = ResourceDescriptorHeap[2];
    const uint phase1HWBase = CLodWorkGraphIsPhase2() ? phase1HWBaseCounter.Load(0) : 0u;
    const uint visibleClusterCapacity = UintRootConstant1;
    uint totalSurvivors = 0u;
    uint hwLaneWriteCount = id.x < UintRootConstant2 ? 1u : 0u;
)";
	text += Between(culling, "const uint hwVisibleClusterWriteCapacity =", "#if CLOD_WG_ENABLE_SW_CLASSIFICATION");
	text += Between(culling, "const uint4 hwMask = WaveActiveBallot(hwLaneWriteCount != 0u);", "if (hwLaneAvail != 0u)");
	return text + "\n    }\n}\n";
}

struct Written {
	uint32_t phase1 = 0, phase2 = 0;
};

Written RunFrame(Gpu& gpu, ID3D12PipelineState* pipeline, uint32_t phase2Flag, uint32_t capacity, uint32_t clusters1, uint32_t clusters2) {
	gpu.Write(kReplayState, std::vector<uint32_t>(kReplayStateWords, 0u));
	for (const uint32_t counter : { kPhase1Counter, kPhase2Counter }) gpu.Write(counter, { 0u });
	const auto phase = [&](uint32_t flags, uint32_t clusters, uint32_t counter) {
		std::array<uint32_t, kRootConstants> constants{};
		constants[0] = flags;
		constants[1] = capacity;
		constants[2] = clusters;
		constants[3] = Gpu::Uav(counter);
		gpu.Run(pipeline, constants, { (clusters + kThreads - 1u) / kThreads, 1u, 1u });
	};
	phase(0u, clusters1, kPhase1Counter);
	phase(phase2Flag, clusters2, kPhase2Counter);
	return { gpu.Read(kPhase1Counter)[0], gpu.Read(kPhase2Counter)[0] };
}

int Run() {
	// 1u << 3 in clodWorkGraphRootConstants.h; the controls below fail if it moves.
	constexpr uint32_t kPhase2Flag = 1u << 3;
	Gpu gpu;
	gpu.MakeWords(kReplayState, kReplayStateWords, kReplayStateWords);
	gpu.MakeWords(kPhase1Counter, 1);
	gpu.MakeWords(kPhase2Counter, 1);
	const auto pipeline = gpu.Compile("clodcull_phase2_room", "CSMain", Kernel(), {});

	const Written ample = RunFrame(gpu, pipeline.Get(), kPhase2Flag, 1000u, 64u, 32u);
	const Written full = RunFrame(gpu, pipeline.Get(), kPhase2Flag, 80u, 64u, 32u);
	if (ample.phase1 != 64u || ample.phase2 != 32u || full.phase1 != 64u || full.phase2 > 16u) {
		std::printf("CONTROL broken: ample buffer wrote %u and %u clusters (expected 64 and 32), full buffer %u and %u (expected 64 and at most 16)\n",
			ample.phase1, ample.phase2, full.phase1, full.phase2);
		return 2;
	}
	std::printf("CONTROL ok: both phases write everything into a large buffer, and nothing past a small one's end\n");

	const Written fits = RunFrame(gpu, pipeline.Get(), kPhase2Flag, 100u, 64u, 32u);
	if (fits.phase1 != 64u || fits.phase2 != 32u) {
		std::printf("BUG clodcull-F1: expected 64 and 32 clusters in a buffer of 100, got %u and %u\n", fits.phase1, fits.phase2);
		return 1;
	}
	std::printf("ok\n");
	return 0;
}

} // namespace

int main() {
	try {
		return Run();
	} catch (const std::exception& e) {
		std::printf("CONTROL broken: %s\n", e.what());
		return 2;
	}
}
