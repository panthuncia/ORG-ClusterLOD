#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "Render/RenderGraph/RenderGraphExtension.h"

// The symbolic anchors CLod exports: points in its schedule that other modules place passes against through
// org::ModuleBindings. CLodAnchorPassName gives the pass that guarantees each one, which a host maps them to.
namespace org::clod {

	// CLod streaming's frame head, the first CLod pass of the visibility epoch.
	inline constexpr std::string_view kAnchorStreamingBegin = "clod.streaming-begin";
	// Phase-1 hierarchical culling of the opaque views.
	inline constexpr std::string_view kAnchorBeforeCulling = "clod.before-culling";
	// Phase-2 (occlusion) hierarchical culling of the opaque views.
	inline constexpr std::string_view kAnchorBeforeLateCulling = "clod.before-late-culling";
	// The end of each opaque raster phase.
	inline constexpr std::string_view kAnchorAfterRasterPhase1 = "clod.after-raster-phase1";
	inline constexpr std::string_view kAnchorAfterRasterPhase2 = "clod.after-raster-phase2";
	// Each opaque raster phase's voxel software raster, when the build has voxels.
	inline constexpr std::string_view kAnchorVoxelRasterPhase1 = "clod.voxel-raster-phase1";
	inline constexpr std::string_view kAnchorVoxelRasterPhase2 = "clod.voxel-raster-phase2";
	// The opaque views' linear depth copy after each raster phase: the linear depth the host's depth pyramid reduces.
	inline constexpr std::string_view kAnchorAfterDepthCopyPhase1 = "clod.after-depth-copy-phase1";
	inline constexpr std::string_view kAnchorAfterDepthCopy = "clod.after-depth-copy";
	// Hierarchical culling of the shadow views, when the build casts shadows.
	inline constexpr std::string_view kAnchorBeforeShadowCulling = "clod.before-shadow-culling";

	inline constexpr std::string_view kAnchors[] = {
		kAnchorStreamingBegin, kAnchorBeforeCulling, kAnchorBeforeLateCulling, kAnchorAfterRasterPhase1, kAnchorAfterRasterPhase2,
		kAnchorVoxelRasterPhase1, kAnchorVoxelRasterPhase2, kAnchorAfterDepthCopyPhase1, kAnchorAfterDepthCopy,
		kAnchorBeforeShadowCulling,
	};

	// The anchors CLod places its own passes against: the host's depth pyramid over the opaque views' linear depth (mips 1 and
	// up, from mip 0), built after each raster phase. CLod schedules no pyramid. Phase-2 occlusion culling runs after the
	// phase-1 pyramid; the single-pass variants' culling (transparency, the ray tracing view) after the phase-2 one. A host binds
	// them to its pyramid passes (org::ModuleBindings::anchors), placed at CLodDepthPyramidInsertPoint. Without a pyramid, turn
	// occlusion culling off: culling would test against stale mips.
	inline constexpr std::string_view kAnchorDepthPyramidPhase1 = "clod.depth-pyramid-phase1";
	inline constexpr std::string_view kAnchorDepthPyramidPhase2 = "clod.depth-pyramid-phase2";
	// The host's clear of the visibility buffer CLod rasterizes into: streaming's frame head follows it.
	inline constexpr std::string_view kAnchorVisibilityClear = "clod.visibility-clear";
	// The host's first reader of the finished visibility buffer: CLod's visibility raster passes go before it.
	inline constexpr std::string_view kAnchorVisibilityRead = "clod.visibility-read";
	// The host's lighting, where the build has it: the opaque views' linear depth copy goes before it. Optional.
	inline constexpr std::string_view kAnchorLighting = "clod.lighting";

	inline constexpr std::string_view kAnchorsUsed[] = {
		kAnchorDepthPyramidPhase1, kAnchorDepthPyramidPhase2, kAnchorVisibilityClear, kAnchorVisibilityRead, kAnchorLighting,
	};

	// The concrete pass behind an anchor, or "" for a name that is not one of CLod's anchors.
	inline constexpr std::string_view CLodAnchorPassName(std::string_view anchor) {
		if (anchor == kAnchorStreamingBegin) return "CLod::StreamingBeginFramePass";
		if (anchor == kAnchorBeforeCulling) return "CLodOpaque::HierarchicalCullingPass1";
		if (anchor == kAnchorBeforeLateCulling) return "CLodOpaque::HierarchicalCullingPass2";
		if (anchor == kAnchorAfterRasterPhase1) return "CLodOpaque::RasterizeClustersPass1";
		if (anchor == kAnchorAfterRasterPhase2) return "CLodOpaque::RasterizeClustersPass2";
		if (anchor == kAnchorVoxelRasterPhase1) return "CLodOpaque::VoxelSoftwareRasterizePass1";
		if (anchor == kAnchorVoxelRasterPhase2) return "CLodOpaque::VoxelSoftwareRasterizePass2";
		if (anchor == kAnchorAfterDepthCopyPhase1) return "CLodOpaque::LinearDepthCopyPass1";
		if (anchor == kAnchorAfterDepthCopy) return "CLodOpaque::LinearDepthCopyPass2";
		if (anchor == kAnchorBeforeShadowCulling) return "CLodShadow::HierarchicalCullingPass1";
		return {};
	}

	// Where a host's depth pyramid pass for a raster phase (1 or 2) goes: after that phase's linear depth copy. CLod's own
	// readers follow it through kAnchorDepthPyramidPhase1/2.
	inline org::ExternalInsertPoint CLodDepthPyramidInsertPoint(uint32_t phase) {
		return org::ExternalInsertPoint::After(std::string(CLodAnchorPassName(phase == 1u ? kAnchorAfterDepthCopyPhase1 : kAnchorAfterDepthCopy)));
	}

} // namespace org::clod
