#pragma once

#include <string_view>

#include <CLod/Runtime/CLodFeatures.h>
#if CLOD_WITH_VIRTUAL_SHADOWS
#include <VSM/VsmNames.h>
#endif

// The graph resource names the CLod runtime uses, in one place. CLod's C++ names resources only through these constants.
//
// - CLod and CLodRt are the resources CLod owns (it makes and registers them): the geometry tables and streaming state, and
//   the ray tracing scene's.
// - CLodIn are the few host resources CLod imports by name (View, Outputs). Their values are the host's names. The host's
//   scene, deformation and material data are not here: CLod's passes declare them through the host's implementations of
//   CLod's shader interfaces (CLodShaderInterfaces.h: clod.scene.v1, clod.deformation.v1, the material interfaces), never by
//   name. Neither is what shading transparent samples reads: CLod's transparent passes declare it through the host's
//   implementation of clod.material.shade.v1.
//
// CLod and CLodRt hold logical names ("CLod::Groups"), the same names CLod's shaders use for their slots; the host's
// bindings (MakeBrCLodBindings) map them to its own, and ORG lets a declared slot answer to either name of a binding
// (RenderGraph::ShaderSlotAliases), so host shaders that include CLod headers and CLod passes that run host shader text both
// bind. CLodIn values are still the host's names: the host data they name is read only inside the host's implementations of
// CLod's shader interfaces. The logical name of a constant is its qualified C++ name.

namespace CLod {
	// The mesh templates (CLodMeshTemplate, HLSL ClodMeshTemplate), by a draw record's meshTemplateIndex. The geometry store
	// owns the table; the host gives each row's material, skinning and bounds fields when it registers a template.
	inline constexpr std::string_view MeshTemplates = "CLod::MeshTemplates";
	// CLod's per-frame constants (CLodFrameConstants, HLSL ClodFrameConstants): a constant buffer CLod writes each frame
	// from its frame source.
	inline constexpr std::string_view Frame = "CLod::Frame";
	inline constexpr std::string_view Groups = "CLod::Groups";
	inline constexpr std::string_view GroupChunks = "CLod::GroupChunks";
	inline constexpr std::string_view GroupPageMap = "CLod::GroupPageMap";
	inline constexpr std::string_view Segments = "CLod::Segments";
	inline constexpr std::string_view MeshMetadata = "CLod::MeshMetadata";
	inline constexpr std::string_view Nodes = "CLod::Nodes";
	inline constexpr std::string_view NodeSkinningInfos = "CLod::NodeSkinningInfos";
	inline constexpr std::string_view NodeBoneIndices = "CLod::NodeBoneIndices";
	inline constexpr std::string_view AssemblyTransforms = "CLod::AssemblyTransforms";
	inline constexpr std::string_view AssemblyInstances = "CLod::AssemblyInstances";
	inline constexpr std::string_view AssemblyMaterialBases = "CLod::AssemblyMaterialBases";
	inline constexpr std::string_view AssemblyBoneRemaps = "CLod::AssemblyBoneRemaps";
	inline constexpr std::string_view AssemblyBoneRemapIndices = "CLod::AssemblyBoneRemapIndices";
	inline constexpr std::string_view PageTable = "CLod::PageTable";
	inline constexpr std::string_view LevelInfos = "CLod::LevelInfos";
	inline constexpr std::string_view StreamingLoadCounter = "CLod::StreamingLoadCounter";
	inline constexpr std::string_view StreamingLoadRequestKeys = "CLod::StreamingLoadRequestKeys";
	inline constexpr std::string_view StreamingLoadRequests = "CLod::StreamingLoadRequests";
	inline constexpr std::string_view StreamingTouchedGroups = "CLod::StreamingTouchedGroups";
	inline constexpr std::string_view StreamingTouchedGroupsBits = "CLod::StreamingTouchedGroupsBits";
	inline constexpr std::string_view StreamingTouchedGroupsCounter = "CLod::StreamingTouchedGroupsCounter";
	inline constexpr std::string_view StreamingNonResidentBits = "CLod::StreamingNonResidentBits";
	inline constexpr std::string_view StreamingRuntimeState = "CLod::StreamingRuntimeState";
} // namespace CLod

// The virtual shadow map's resources go by its own logical names (Vsm::*, VSM/VsmNames.h): the VSM owns them, CLod's shadow
// writer and the receivers read them.

// The ray tracing scene's resources.
namespace CLodRt {
	inline constexpr std::string_view BlasCache = "CLodRt::BlasCache";
	inline constexpr std::string_view BlasData = "CLodRt::BlasData";
	inline constexpr std::string_view ClasInfo = "CLodRt::ClasInfo";
	inline constexpr std::string_view ClasPool = "CLodRt::ClasPool";
	inline constexpr std::string_view InstanceRows = "CLodRt::InstanceRows";
	inline constexpr std::string_view MicromapArrays = "CLodRt::MicromapArrays";
	inline constexpr std::string_view Tlas = "CLodRt::Tlas";
} // namespace CLodRt

// The host resources CLod imports by name. MakeCLodManifest lists, per CLod extension, the ones its passes use; View::Cameras
// is what every host must give CLod, the rest is optional.
namespace CLodIn {
	// The host's views.
	namespace View {
		// Camera buffer rows (ClodCamera, CLodCamera), one per view: the host scene interface's ClodHostCameras() reads them.
		inline constexpr std::string_view Cameras = "Builtin::CameraBuffer";
		// A per-view target CLod still imports by name: the primary view's visibility buffer (ray traced primary visibility
		// writes it). Stage 4 moves it to CLodViewInput, like the other views' targets.
		inline constexpr std::string_view PrimaryVisibility = "Builtin::PrimaryCamera::VisibilityTexture";
	} // namespace View

	// Host targets CLod writes (clod.outputs.v1, all optional).
	namespace Outputs {
		// The HDR color the transparent resolve composites into.
		inline constexpr std::string_view HDRColor = "Builtin::Color::HDRColorTarget";
		// The primary view's projected depth and the canonical surface's device depth, which the per-view linear depth copy
		// writes.
		inline constexpr std::string_view ProjectedDepth = "Builtin::PrimaryCamera::ProjectedDepthTexture";
		inline constexpr std::string_view DeviceDepth = "sarp.surface.device-depth";
		// The debug visualization target.
		inline constexpr std::string_view DebugVisualization = "Builtin::DebugVisualization";
	} // namespace Outputs
} // namespace CLodIn
