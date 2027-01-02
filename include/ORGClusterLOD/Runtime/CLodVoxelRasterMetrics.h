#pragma once

#include <cstdint>
#include <span>
#include <string>

#include <ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h>
#include <ORGClusterLOD/RootConstants/clodVoxelRasterMetrics.h>

namespace org::clod {

// What the voxel raster's work was good for, from the counters of clodVoxelRasterMetrics.h. Only in a process started with
// ORGCLOD_VOXEL_METRICS=1: the raster is then compiled with the counters, and each phase goes through its cubes a second time. That is slow,
// so no time taken in such a process counts. In any other the shaders, the passes and the buffers are as if this did not exist. Nothing is
// switched on later and no graph is built for it: the counters come with the streaming readback of each frame.
bool CLodVoxelRasterMetricsWanted();

// Of CLod::StreamingLoadCounter: CLOD_STREAMING_COUNTER_WORDS, and the counters behind them when they are wanted.
inline uint32_t CLodStreamingCounterWords()
{
    return CLOD_STREAMING_COUNTER_WORDS + (CLodVoxelRasterMetricsWanted() ? CLOD_VM_WORDS : 0u);
}

// The CLOD_VM_WORDS words of a frame, from the streaming service's thread.
void CLodObserveVoxelRasterMetrics(std::span<const uint32_t> words);

// The last frame observed, as CLodVoxelRasterMetricsToJson has it, with "frames", how many there were. Any thread.
std::string CLodVoxelRasterMetricsJson();

// The counters by name for the camera and the shadow views, each phase and both together, over all cubes and by the size of a cell; the
// ratios made of them; and which sums do not add up ("checks", empty when all do). docs/voxel-raster-metrics.md in BasicRenderer defines each.
std::string CLodVoxelRasterMetricsToJson(std::span<const uint32_t> words);

} // namespace org::clod
