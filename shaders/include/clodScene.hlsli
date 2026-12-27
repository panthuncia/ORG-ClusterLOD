#ifndef CLOD_SCENE_HLSLI
#define CLOD_SCENE_HLSLI

// CLod's scene layer: what CLod's shaders read about the scene, in CLod's types (clodSceneTypes.hlsli). It sits on the host's
// scene interface (CLodHost/clod_scene.hlsli), which gives the host's cameras, draw records, instance transforms and coarse
// culling bounds, and adds CLod's own tables:
//   ClodFrame()                                       this frame's ClodFrameConstants (CLod::Frame)
//   ClodLoadMeshTemplateRow(meshTemplateIndex)        a CLod::MeshTemplates row
//   ClodLoadMeshTemplate(record), ClodLoadMeshTemplateForDraw(drawRecordIndex)
//   ClodLoadMeshMetadataIndex(record), ClodLoadMeshMetadataIndexForDraw(drawRecordIndex)
//                                                     the draw's CLod::MeshMetadata row
//   ClodLoadInstanceTransform(record), ClodLoadInstanceTransformForDraw(drawRecordIndex)
//   ClodLoadCullingCamera(cameraIndex)                a view as culling reads it, built from the host's camera row
// and then CLod's assembly code (material palettes, assembly transforms: clodAssembly.hlsli).

#include "CLodShaders/include/clodSceneTypes.hlsli"
#include "CLodHost/clod_scene.hlsli"
#include "CLodShaders/include/clodStructs.hlsli"

// A macro: CLod initializes a ConstantBuffer<ClodFrameConstants> from it.
#define ClodFrame() ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::Frame)]

ClodMeshTemplate ClodLoadMeshTemplateRow(uint meshTemplateIndex)
{
    StructuredBuffer<ClodMeshTemplate> meshTemplates = ResourceDescriptorHeap[ResourceDescriptorIndex(CLod::MeshTemplates)];
    return meshTemplates[meshTemplateIndex];
}

ClodMeshTemplate ClodLoadMeshTemplate(ClodDrawRecord record)
{
    return ClodLoadMeshTemplateRow(record.meshTemplateIndex);
}

ClodMeshTemplate ClodLoadMeshTemplateForDraw(uint drawRecordIndex)
{
    return ClodLoadMeshTemplate(ClodHostLoadDrawRecord(drawRecordIndex));
}

uint ClodLoadMeshMetadataIndex(ClodDrawRecord record)
{
    return ClodLoadMeshTemplate(record).clodMeshMetadataIndex;
}

uint ClodLoadMeshMetadataIndexForDraw(uint drawRecordIndex)
{
    return ClodLoadMeshMetadataIndex(ClodHostLoadDrawRecord(drawRecordIndex));
}

ClodInstanceTransform ClodLoadInstanceTransform(ClodDrawRecord record)
{
    return ClodHostLoadInstanceTransform(record.instanceTransformIndex);
}

ClodInstanceTransform ClodLoadInstanceTransformForDraw(uint drawRecordIndex)
{
    return ClodLoadInstanceTransform(ClodHostLoadDrawRecord(drawRecordIndex));
}

// The normal matrix of an instance transform: the inverse transpose of the model's linear part.
float3x3 ClodNormalMatrix(ClodInstanceTransform transform)
{
    return transpose((float3x3)transform.modelInverse);
}

// Shadow culling pipelines cull shadow views only, which ignore the appearance error channels.
#if defined(CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW) && CLOD_SW_RASTER_OUTPUT_VIRTUAL_SHADOW
static const bool CLOD_CULLING_SHADOW_VIEWS = true;
#else
static const bool CLOD_CULLING_SHADOW_VIEWS = false;
#endif

ClodCullingCamera ClodBuildCullingCamera(ClodCamera camera, ClodFrameConstants frame)
{
    ClodCullingCamera cull;
    cull.positionWorldSpace = camera.positionWorldSpace;
    cull.projX = camera.projection[0][0];
    cull.projY = camera.projection[1][1];
    cull.zNear = camera.zNear;
    const float lodResY = (float)(camera.lodResY != 0u ? camera.lodResY : camera.depthResY);
    const float denominator = (cull.projY * 0.5f) * lodResY;
    cull.errorOverDistanceThreshold = denominator > 0.0f ? frame.lodErrorPixels / denominator : 3.402823466e+38f;
    cull.isOrtho = camera.isOrtho ? 1u : 0u;
    cull.viewportWidth = (float)camera.depthResX;
    cull.viewportHeight = (float)camera.depthResY;
    cull.reyesDiceRatePixels = frame.reyesDiceRatePixels;
    cull.lodAppearanceWeight = CLOD_CULLING_SHADOW_VIEWS ? 0.0f : frame.lodAppearanceWeight;
    cull.lodGeometricChannel = frame.lodGeometricChannel;
    cull.sunClipViewDistance = frame.sunClipViewDistance;
    cull.viewRightWorld = float4(camera.viewInverse[0].xyz, 0.0f);
    cull.viewUpWorld = float4(camera.viewInverse[1].xyz, 0.0f);
    cull.viewForwardWorld = float4(-camera.viewInverse[2].xyz, 0.0f);
    cull.viewProjection = camera.viewProjection;
    cull.viewZ = float4(camera.view[0].z, camera.view[1].z, camera.view[2].z, camera.view[3].z);
    cull.viewInverse = camera.viewInverse;
    cull.projectionInverse = camera.projectionInverse;
    return cull;
}

ClodCullingCamera ClodLoadCullingCamera(uint cameraIndex)
{
    StructuredBuffer<ClodCamera> cameras = ClodHostCameras();
    ConstantBuffer<ClodFrameConstants> frame = ClodFrame();
    return ClodBuildCullingCamera(cameras[cameraIndex], frame);
}

#include "CLodShaders/include/clodMaterialPalette.hlsli"
#include "CLodShaders/include/clodAssemblyTransforms.hlsli"

// A depth-offset bucket's visibility depth (CLodRasterBucketTraitDepthOffset, PSO_DEPTH_OFFSET): the view depth z pushed back
// by the frame's offset b (ClodFrameConstants::depthOffset) up to its near depth n, then fading out at half the rate, so the
// offset is gone at n + 2b and the depth stays increasing in z (ClodRasterDepthOffsetInverse undoes it):
//   z < n: z + b;  n <= z < n + 2b: z + b - (z - n) / 2;  else z.
float ClodRasterDepthOffset(float linearDepth)
{
    ConstantBuffer<ClodFrameConstants> frame = ClodFrame();
    const float b = frame.depthOffset;
    const float n = frame.depthOffsetNear;
    if (!(b > 0.0f) || linearDepth >= n + 2.0f * b)
    {
        return linearDepth;
    }
    return linearDepth < n ? linearDepth + b : linearDepth + b - 0.5f * (linearDepth - n);
}

// The view depth a depth-offset bucket's visibility depth came from (ClodRasterDepthOffset's inverse).
float ClodRasterDepthOffsetInverse(float offsetDepth)
{
    ConstantBuffer<ClodFrameConstants> frame = ClodFrame();
    const float b = frame.depthOffset;
    const float n = frame.depthOffsetNear;
    if (!(b > 0.0f) || offsetDepth >= n + 2.0f * b)
    {
        return offsetDepth;
    }
    return offsetDepth < n + b ? offsetDepth - b : 2.0f * (offsetDepth - b) - n;
}

#endif // CLOD_SCENE_HLSLI
