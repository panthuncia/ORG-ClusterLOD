#pragma once

#include <cstddef>
#include <cstdint>

#include <DirectXMath.h>
#include <ORGModuleServices/Modules/SceneContracts.h>

#include <CLod/ClusterLODShaderTypes.h>

// The scene rows CLod's shaders read (the host scene shader interface, shaders/host/clod_scene.hlsli). CLod owns the rows
// that are its own contract: the draw record, the mesh template and the culling camera. A host writes them in these
// layouts (BasicRenderer names them InstanceDrawRecordCB, PerMeshInstanceCB and CullingCameraInfo). The camera is the
// module services scene contract's. The instance transform and frame constant rows are the host's own: CLod reads them at
// the strides and offsets below, which the host asserts against its structs.
namespace clod {

	// A bounding sphere (centre xyz, radius w). HLSL: ClodBoundingSphere (BoundingSphere).
	using CLodBoundingSphere = ::BoundingSphere;

	// One drawn instance: its mesh template, instance transform, CLod offsets row, skinned placement and skinning type.
	// HLSL: ClodDrawRecord (BasicRenderer: InstanceDrawRecordBuffer).
	struct CLodDrawRecord {
		uint32_t meshTemplateIndex;
		uint32_t instanceTransformIndex;
		uint32_t clodOffsetIndex;
		uint32_t skinnedAssemblyPlacementIndex = 0xFFFFFFFFu;
		// Authoritative expanded skeleton type for assembled draws. Keeping this on the draw record lets ordinary skinning
		// resolve transient wind slots without introducing a placement-buffer dependency in every raster pass.
		uint32_t skinningTypeSlot = 0xFFFFFFFFu;
		// Authored with the placement/group transaction, independently of the mesh template and CLod metadata tables
		// selected later by the GPU.
		uint32_t expectedMeshIdentityLo = 0u;
		uint32_t expectedMeshIdentityHi = 0u;
	};

	// A mesh template: its material slots (materialSlotBase, materialSlotCount), bounds and CLod identity checks.
	// HLSL: ClodMeshTemplate (BasicRenderer: PerMeshInstanceBuffer).
	struct CLodMeshTemplate {
		// The template's first material record (a CLod material slot): its mesh's own, a material override's, or a
		// hierarchy root's palette, whose materialSlotCount rows start here.
		uint32_t materialSlotBase;
		uint32_t perObjectBufferIndex;
		uint32_t skinningInstanceSlot;
		float skinnedBoundsScale = 1.0f;
		CLodBoundingSphere boundingSphere = {};
		// Independent copy used to validate that the versioned CLod offset buffer selected for this draw still belongs to
		// its published mesh template.
		uint32_t expectedClodMeshMetadataIndex = 0xFFFFFFFFu;
		// Immutable mesh identity, independent of every versioned table index. This catches a metadata slot whose contents
		// were replaced by another mesh.
		uint32_t expectedClodMeshIdentityLo = 0u;
		uint32_t expectedClodMeshIdentityHi = 0u;
		// Hierarchy roots: the palette's row count from materialSlotBase. 0 or 1 for a template with one material.
		uint32_t materialSlotCount = 0u;
	};

	// A view as CLod's culling and LOD selection read it. HLSL: ClodCullingCamera (BasicRenderer: CullingCameraInfo).
	struct CLodCullingCamera {
		DirectX::XMFLOAT4 positionWorldSpace;
		float projX = 0.0f;
		float projY = 0.0f;
		float zNear = 0.0f;
		float errorOverDistanceThreshold = 0.0f; // Threshold for (error * scale) / distance metric
		uint32_t isOrtho = 0;
		float viewportWidth = 0.0f;
		float viewportHeight = 0.0f;
		float reyesDiceRatePixels = 1.0f;
		// LOD selection with error channels (docs/clod-simplification-validation.md, "Stage 3"): the appearance channel's
		// weight (0: unused) and which geometric error selects (CLOD_LOD_GEOMETRIC_CHANNEL_*). 0 and 0 select by the quadric
		// error alone.
		float lodAppearanceWeight = 0.0f;
		uint32_t lodGeometricChannel = 0;
		float lodChannelReserved0 = 0.0f;
		float lodChannelReserved1 = 0.0f;
		DirectX::XMFLOAT4 viewRightWorld;
		DirectX::XMFLOAT4 viewUpWorld;
		DirectX::XMFLOAT4 viewForwardWorld;
		DirectX::XMMATRIX viewProjection;
		DirectX::XMFLOAT4 viewZ;
		DirectX::XMMATRIX viewInverse;
		DirectX::XMMATRIX projectionInverse;
	};

	// A row of the host's camera buffer. HLSL: ClodCamera (OrgCamera).
	using CLodCamera = org::modules::scene::Camera;

	// The host's instance transform rows (HLSL: ClodInstanceTransform; BasicRenderer: PerObjectBuffer): model and previous
	// model matrices (the scene contract's InstanceTransformPrefix), then the fields CLod reads at these offsets.
	inline constexpr uint32_t kCLodInstanceTransformStride = 208u;
	inline constexpr uint32_t kCLodInstanceTransformPrevModelOffset = 64u;
	inline constexpr uint32_t kCLodInstanceTransformNormalMatrixIndexOffset = 192u;
	inline constexpr uint32_t kCLodInstanceTransformObjectFlagsOffset = 196u;
	// The host's per-frame constants (HLSL: ClodFrameConstants; BasicRenderer: PerFrameBuffer).
	inline constexpr uint32_t kCLodFrameConstantsSize = 240u;

	static_assert(sizeof(CLodBoundingSphere) == 16u, "CLodBoundingSphere must match HLSL BoundingSphere.");
	static_assert(sizeof(CLodDrawRecord) == 28u, "CLodDrawRecord must match HLSL InstanceDrawRecordBuffer stride.");
	static_assert(sizeof(CLodMeshTemplate) == 48u, "CLodMeshTemplate must match HLSL PerMeshInstanceBuffer stride.");
	static_assert(sizeof(CLodCullingCamera) == 320u, "CLodCullingCamera must match HLSL CullingCameraInfo stride.");
	static_assert(sizeof(CLodCamera) == 736u, "CLodCamera must match HLSL Camera stride.");

	// The fields CLod's shaders index by.
	static_assert(offsetof(CLodDrawRecord, meshTemplateIndex) == 0u);
	static_assert(offsetof(CLodDrawRecord, instanceTransformIndex) == 4u);
	static_assert(offsetof(CLodDrawRecord, clodOffsetIndex) == 8u);
	static_assert(offsetof(CLodDrawRecord, skinnedAssemblyPlacementIndex) == 12u);
	static_assert(offsetof(CLodDrawRecord, skinningTypeSlot) == 16u);
	static_assert(offsetof(CLodMeshTemplate, materialSlotBase) == 0u);
	static_assert(offsetof(CLodMeshTemplate, boundingSphere) == 16u);
	static_assert(offsetof(CLodMeshTemplate, materialSlotCount) == 44u);
	static_assert(offsetof(CLodCullingCamera, viewProjection) == 112u);
	static_assert(offsetof(CLodCullingCamera, projectionInverse) == 256u);

} // namespace clod
