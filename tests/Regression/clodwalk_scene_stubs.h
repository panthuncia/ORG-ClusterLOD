// What the culling walk's shaders take from the host's scene and from tests against cameras, for clodwalk_combined_test.cpp. In the
// variant's namespace, behind the text of clodCullingConfig.hlsli. No include guard: each variant has its own.

#define WGTelemetryAdd(...) ((void)0)
#define CLodCountListed(...) ((void)0)
#define CLodCountListedCluster(...) ((void)0)
#define CLOD_CULLING_LIST_COUNTERS 0
#define CLodTelemetryTraverseWaveLaunch(...) ((void)0)
#define CLodTelemetryTraverseWaveClassification(...) ((void)0)
#define CLodTelemetryNodeCullClassification(...) ((void)0)

using clodwalk_test::Test;

static const uint CLOD_NODE_CULL_STATIC_BIND_POSE = 0u;
static const uint CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS = 1u;
static const uint VERTEX_SKINNED = 1u;

struct ClodClippingPlane { float4 plane; };
struct ClodCamera {
	float4 positionWorldSpace;
	float4x4 view, prevView, viewInverse, projection, prevUnjitteredProjection;
	ClodClippingPlane clippingPlanes[6];
	uint isOrtho;
	uint pad[3];
};
StructuredBuffer<ClodCamera> ClodHostCameras() { return ResourceDescriptorHeap[clodwalk_test::kCameras]; }
ConstantBuffer<ClodFrameConstants> ClodFrame() { return ResourceDescriptorHeap[clodwalk_test::kFrame]; }
uint CLodResolveLodViewId(uint view) { return view; }
ClodCullingCamera ClodLoadCullingCamera(uint view)
{
	const ClodCamera camera = ClodHostCameras()[view];
	ClodCullingCamera result{};
	result.positionWorldSpace = camera.positionWorldSpace;
	result.zNear = 0.1f;
	result.errorOverDistanceThreshold = g_world->errorThreshold;
	result.lodGeometricChannel = g_world->errorChannel;
	result.lodAppearanceWeight = g_world->appearanceWeight;
	result.viewZ = float4(camera.view[0].z, camera.view[1].z, camera.view[2].z, camera.view[3].z);
	return result;
}
float3 ToViewSpace(float3 p, const float4x4& model, const float4x4& view) { return mul(mul(float4(p, 1.0f), model), view).Xyz(); }
float MaxAxisScale_RowVector(const float4x4& m) { return max(length(m[0].Xyz()), max(length(m[1].Xyz()), length(m[2].Xyz()))); }

// ---- Draws

ClodDrawRecord ClodHostLoadDrawRecord(uint draw)
{
	g_thread.draw = draw;
	return { draw, draw };
}
ClodMeshTemplate ClodLoadMeshTemplate(ClodDrawRecord record)
{
	ClodMeshTemplate mesh{};
	mesh.clodMeshMetadataIndex = g_world->draws[record.meshTemplateIndex].part;
	mesh.materialSlotBase = record.meshTemplateIndex; // so that the stubs know whose it is
	return mesh;
}
uint ClodLoadMeshMetadataIndex(ClodDrawRecord record) { return g_world->draws[record.meshTemplateIndex].part; }
ClodBoundingSphere ClodHostLoadCoarseCullBounds(uint, ClodMeshTemplate, float& scale)
{
	scale = 1.0f;
	return { float4(0.0f, 0.0f, 0.0f, 10.0f) };
}
// Placements move what they place by something that depends on their name.
float4x4 ClodComposeAssemblyModel(uint draw, uint placement)
{
	g_thread.placement = placement;
	float4x4 model = g_world->draws[draw].model;
	if (placement != CLOD_ASSEMBLY_TRANSFORM_SENTINEL) {
		model[3].x += static_cast<float>(placement * 2654435761u >> 24u) * 0.25f - 32.0f;
		model[3].z += static_cast<float>(placement * 2246822519u >> 24u) * 0.25f - 32.0f;
	}
	return model;
}
float4x4 ClodComposeAssemblyPrevModel(uint draw, uint placement) { return ClodComposeAssemblyModel(draw, placement); }
ClodInstanceTransform ClodLoadAssemblyInstanceTransform(ClodDrawRecord record, uint placement)
{
	ClodInstanceTransform transform{};
	transform.model = transform.prevModel = ClodComposeAssemblyModel(record.instanceTransformIndex, placement);
	return transform;
}
bool CLodDrawIsRayTracingCovered(ClodMeshTemplate mesh, CLodMeshMetadata) { return g_world->draws[mesh.materialSlotBase].covered; }
bool CLodDrawMixesRayTracingCoverage(ClodMeshTemplate mesh, CLodMeshMetadata)
{
	return g_world->draws[mesh.materialSlotBase].displaced || g_world->draws[mesh.materialSlotBase].late == 2u;
}
bool ClodTestClusterDisplaces(uint draw, uint page, uint cluster)
{
	return g_world->draws[draw].displaced && g_world->Says(Test::Displaced, draw, page, cluster, 0u);
}

bool ClodTestClusterIsLate(uint draw, uint page, uint cluster)
{
	const uint late = g_world->draws[draw].late;
	return late == 1u || late == 2u && g_world->Says(Test::Late, draw, page, cluster, 0u);
}

// ---- Tests against the frustum and the depth. An object's is told from its nodes' by who asks: objects have no node yet.

bool ClodTestAsk(Test test, uint a, uint b, uint c, uint d)
{
	++g_lists->rasterTests;
	return g_world->Says(test, a, b, c, d);
}
bool CLodDrawSphereOutsideFrustum(ClodMeshTemplate mesh, ClodCamera, float3, float, float)
{
	return ClodTestAsk(Test::ObjectFrustum, mesh.materialSlotBase, 0u, 0u, 0u);
}
bool CLodNodeBoundsOutsideFrustum(uint, float4 bind, ClodBoundingSphere, const float4x4&, float, float, ClodCamera)
{
	return ClodTestAsk(Test::NodeFrustum, g_thread.draw, g_thread.placement, asuint(bind.x), asuint(bind.y));
}
bool CLodDrawSphereOccluded(ClodMeshTemplate mesh, ClodCamera, float3 center, float radius, float, uint, const float4x4&)
{
	if (g_thread.objects) return ClodTestAsk(Test::ObjectDepth, mesh.materialSlotBase, 0u, 0u, 0u);
	return ClodTestAsk(CLodWorkGraphIsPhase2() ? Test::NodeNewDepth : Test::NodeDepth, g_thread.draw, g_thread.placement, asuint(center.x),
		asuint(radius));
}
bool CLodVoxelLeafOccluded(uint, float4, const ClodBoundingSphere& bounds, const float4x4&, float, float, const ClodCamera&, uint, const float4x4&, const float4x4&)
{
	return ClodTestAsk(CLodWorkGraphIsPhase2() ? Test::NodeNewDepth : Test::NodeDepth, g_thread.draw, g_thread.placement, asuint(bounds.sphere.x),
		asuint(bounds.sphere.w));
}
uint CLodResolveAnimatedNodeCullSphere(uint, float4 bind, CLodMeshMetadata, uint, uint, uint, ClodBoundingSphere& bounds)
{
	bounds.sphere = bind;
	return CLOD_NODE_CULL_EXPLICIT_LIVE_BOUNDS;
}

// ---- Voxels

void CLodAppendVoxelRasterWorkForLeaf(
	CLodMeshMetadata, uint draw, uint placement, uint view, CLodPageNode node, uint directory, const float4x4&, float, ClodCamera, bool)
{
	g_lists->voxels.push_back({ draw, placement, view, directory, node.group });
}

uint OrgDispatchLinearThread(uint2 thread, uint) { return thread.x; }
uint OrgDispatchLinearGroup(uint2 group) { return group.x; }
uint3 OrgDispatchGroups(uint groups) { return { groups, 1u, 1u }; }
