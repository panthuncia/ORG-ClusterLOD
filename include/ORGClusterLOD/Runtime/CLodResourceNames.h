#pragma once

#include <string_view>

#include <ORGClusterLOD/Runtime/CLodFeatures.h>
#if CLOD_WITH_VIRTUAL_SHADOWS
#include <ORGVirtualShadowMaps/VsmNames.h>
#endif

// The graph resource names the CLod runtime uses, in one place. CLod's C++ names resources only through these constants.
//
// - res and rt are the resources CLod owns (it makes and registers them): the geometry tables and streaming state, and
//   the ray tracing scene's.
// - in are the host resources CLod imports: its views, its scene and skinning data, the wind's skeleton membership and the
//   targets CLod writes. CLod's passes declare them by these logical names; the host's bindings (MakeBrCLodBindings) map each
//   to one of its own resources, and MakeCLodManifest lists which each CLod extension needs. What the host computes for CLod
//   (its materials, displacement, shading) is not here: CLod's passes declare it through the host's implementations of CLod's
//   material shader interfaces (CLodShaderInterfaces.h), whose resources depend on the host's material model.
//
// Every constant holds its logical name ("CLod::Groups" for res::Groups, "CLodRt::Tlas" for rt::Tlas, "CLodIn::Scene::DrawRecords"
// for in::scene::DrawRecords), which CLod's shaders use for their slots. ORG lets a declared slot answer to either name of a binding
// (RenderGraph::ShaderSlotAliases), so the host's shader interface implementations may read an import by the host's own name.

namespace org::clod::res {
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
	// The opaque variant's visible-cluster list, its side band (transform index per entry) and its Reyes dice queue. They are
	// remade with every graph build (aliased transients), so a tool that reads them across a rebuild (a readback capture
	// requested by identifier) finds each build's own buffer here rather than holding a retired build's object.
	inline constexpr std::string_view PrimaryVisibleClusters = "CLod::PrimaryVisibleClusters";
	inline constexpr std::string_view PrimaryVisibleClusterSideBand = "CLod::PrimaryVisibleClusterSideBand";
	inline constexpr std::string_view PrimaryReyesDiceQueue = "CLod::PrimaryReyesDiceQueue";
} // namespace org::clod::res

// The virtual shadow map's resources go by its own logical names (Vsm::*, ORGVirtualShadowMaps/VsmNames.h): the VSM owns them, CLod's shadow
// writer and the receivers read them.

// The ray tracing scene's resources.
namespace org::clod::rt {
	inline constexpr std::string_view BlasCache = "CLodRt::BlasCache";
	inline constexpr std::string_view BlasData = "CLodRt::BlasData";
	inline constexpr std::string_view ClasInfo = "CLodRt::ClasInfo";
	inline constexpr std::string_view ClasPool = "CLodRt::ClasPool";
	inline constexpr std::string_view InstanceRows = "CLodRt::InstanceRows";
	inline constexpr std::string_view MicromapArrays = "CLodRt::MicromapArrays";
	inline constexpr std::string_view Tlas = "CLodRt::Tlas";
} // namespace org::clod::rt

// The host resources CLod imports. MakeCLodManifest lists, per CLod extension, the ones its passes use: the cameras, the
// scene and the skinning data are what every host must give CLod, the rest is optional.
namespace org::clod::in {
	// The host's views.
	namespace view {
		// Camera buffer rows (ClodCamera, CLodCamera), one per view: the host scene interface's ClodHostCameras() reads them.
		inline constexpr std::string_view Cameras = "CLodIn::View::Cameras";
		// A per-view target CLod still imports by name: the primary view's visibility buffer (ray traced primary visibility
		// writes it). Stage 4 moves it to CLodViewInput, like the other views' targets.
		inline constexpr std::string_view PrimaryVisibility = "CLodIn::View::PrimaryVisibility";
	} // namespace view

	// The host's scene, in the host's own layouts: only its clod.scene implementation reads them (ClodHostLoadDrawRecord,
	// ClodHostLoadInstanceTransform, ClodHostLoadCoarseCullBounds), and every CLod pass that reads the scene declares them.
	namespace scene {
		inline constexpr std::string_view DrawRecords = "CLodIn::Scene::DrawRecords";             // a row per draw record
		inline constexpr std::string_view InstanceTransforms = "CLodIn::Scene::InstanceTransforms"; // a row per instance transform
		// Where skinned assemblies are placed: the coarse culling bounds of a skinned draw.
		inline constexpr std::string_view SkinnedAssemblyPlacements = "CLodIn::Scene::SkinnedAssemblyPlacements";
	} // namespace scene

	// The host's skinning data, in its own layouts: only its clod.deformation implementation reads them (with
	// Scene::DrawRecords), and every CLod pass that skins declares them.
	namespace deformation {
		inline constexpr std::string_view SkinningInstances = "CLodIn::Deformation::SkinningInstances"; // a row per skinned instance
		inline constexpr std::string_view BoneTransforms = "CLodIn::Deformation::BoneTransforms";
		inline constexpr std::string_view InverseSkinMatrices = "CLodIn::Deformation::InverseSkinMatrices";
		// Optional: the wind's per-skeleton membership (a uint per skeleton, nonzero while the wind simulates it). With it, the
		// culling bounds cache and the software raster's skin cache keep wind-driven skeletons out, and order themselves after
		// the wind's simulation. A host binds it to its wind module's export.
		inline constexpr std::string_view WindSkeletonMembership = "CLodIn::Deformation::WindSkeletonMembership";
	} // namespace deformation

	// Host targets CLod writes (clod.outputs, all optional).
	namespace outputs {
		// The HDR color the transparent resolve composites into.
		inline constexpr std::string_view HDRColor = "CLodIn::Outputs::HDRColor";
		// The primary view's projected depth and the canonical surface's device depth, which the per-view linear depth copy
		// writes.
		inline constexpr std::string_view ProjectedDepth = "CLodIn::Outputs::ProjectedDepth";
		inline constexpr std::string_view DeviceDepth = "CLodIn::Outputs::DeviceDepth";
		// The debug visualization target.
		inline constexpr std::string_view DebugVisualization = "CLodIn::Outputs::DebugVisualization";
	} // namespace outputs
} // namespace org::clod::in
