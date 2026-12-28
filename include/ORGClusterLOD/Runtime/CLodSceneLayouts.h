#pragma once

#include <cstddef>
#include <cstdint>

#include <ORGModuleServices/Modules/SceneContracts.h>

#include <ORGClusterLOD/ClusterLODShaderTypes.h>

// The C++ side of the GPU rows CLod owns (HLSL: shaders/include/clodSceneTypes.hlsli): the mesh template rows a host
// registers (CLod::MeshTemplates) and CLod's per-frame constants (CLod::Frame). A host's own scene rows (its draw records and
// instance transforms) have no CLod layout: the host's implementation of the scene shader interface
// (shaders/host/clod/clod_scene.hlsli) reads them and returns CLod's types. The camera rows are the module services scene
// contract's.
namespace org::clod {

	// A bounding sphere (centre xyz, radius w). HLSL: ClodBoundingSphere.
	using CLodBoundingSphere = ::org::clod::BoundingSphere;

	// A mesh template: what every instance drawing one mesh with one material binding shares. HLSL: ClodMeshTemplate.
	struct CLodMeshTemplate {
		// The template's first material record (a CLod material slot): its mesh's own, a material override's, or a
		// hierarchy root's palette, whose materialSlotCount rows start here.
		uint32_t materialSlotBase = 0u;
		// Hierarchy roots: the palette's row count from materialSlotBase. 0 or 1 for a template with one material. The host keeps
		// one more record behind a palette (slot materialSlotBase + materialSlotCount), whose displacement bound is the largest
		// of the rows', each times the scale its clusters are placed with (CLodMeshAsset::MaterialSlotScales).
		uint32_t materialSlotCount = 0u;
		// The source skinning slot (the host deformation interface may redirect it), kCLodNoSkinSlot when rigid.
		uint32_t skinningInstanceSlot = 0xFFFFFFFFu;
		// The mesh's CLod::MeshMetadata row. The geometry store fills it (CreateStaticTemplates, or the host from
		// ActivateMesh for the rows it adds).
		uint32_t clodMeshMetadataIndex = 0u;
		CLodBoundingSphere boundingSphere = {};
		// How far deformation can grow the mesh past boundingSphere (at least 1 when it deforms).
		float deformedBoundsScale = 1.0f;
		// The largest offset the template's materials displace its surface by, object units; 0 when none does. boundingSphere and the
		// hierarchy's bounds hold the undisplaced mesh, so culling adds it to them. A hierarchy root's holds for all of its palette, as
		// the record behind the palette does. The host writes the row again when a material changes it (WriteTemplateRow).
		float displacementBound = 0.0f;
	};

	// CLod's per-frame constants. HLSL: ClodFrameConstants. CLod writes them each frame from its frame source (CLodFrame).
	struct CLodFrameConstants {
		uint32_t mainCameraIndex = 0u;
		uint32_t frameIndex = 0u;
		uint32_t screenResX = 0u;
		uint32_t screenResY = 0u;
		uint32_t debugMode = 0u;
		float lodErrorPixels = 1.0f;
		float lodAppearanceWeight = 0.0f;
		uint32_t lodGeometricChannel = 0u;
		float reyesDiceRatePixels = 1.0f;
		float depthOffset = 0.0f;        // CLodRasterBucketTraitDepthOffset's offset (CLodRasterDepthOffsetSettingName), 0 none
		float depthOffsetNear = 1024.0f; // the view depth it holds to (CLodRasterDepthOffsetNearSettingName)
		// The distance from the main camera a sun shadow clip's surfaces are seen at, per unit of the clip's half extent
		// (org::vsm::VsmClipReadReach).
		float sunClipViewDistance = 0.0f;
		uint32_t pagePoolDescriptorBase = 0u; // PagePool::GetDescriptorBase
		uint32_t pad[3]{};
	};

	// A row of the host's camera buffer. HLSL: ClodCamera (OrgCamera).
	using CLodCamera = org::modules::scene::Camera;

	static_assert(sizeof(CLodBoundingSphere) == 16u, "CLodBoundingSphere must match HLSL ClodBoundingSphere.");
	static_assert(sizeof(CLodMeshTemplate) == 40u, "CLodMeshTemplate must match HLSL ClodMeshTemplate.");
	static_assert(offsetof(CLodMeshTemplate, clodMeshMetadataIndex) == 12u);
	static_assert(offsetof(CLodMeshTemplate, boundingSphere) == 16u);
	static_assert(offsetof(CLodMeshTemplate, deformedBoundsScale) == 32u);
	static_assert(offsetof(CLodMeshTemplate, displacementBound) == 36u);
	static_assert(sizeof(CLodFrameConstants) == 64u, "CLodFrameConstants must match HLSL ClodFrameConstants.");
	static_assert(sizeof(CLodCamera) == 736u, "CLodCamera must match HLSL Camera stride.");

} // namespace org::clod
