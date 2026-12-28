#ifndef CLOD_SCENE_TYPES_HLSLI
#define CLOD_SCENE_TYPES_HLSLI

// The scene records CLod's shaders work with, in CLod's own layout. CLod defines them; a host never has to match them in its
// own buffers. The host's scene shader interface (CLodHost/clod_scene.hlsli) fills the two that come from host data
// (ClodDrawRecord, ClodInstanceTransform) from whatever it stores. CLod reads the others from its own tables
// (CLod::MeshTemplates, CLod::Frame) or builds them (ClodCullingCamera from the host's camera row). clodScene.hlsli has the
// loaders. No includes: a host's own headers may include this for the names.

// No index: an invalid draw record, skinning slot or mesh metadata row.
static const uint CLOD_INVALID_INDEX = 0xFFFFFFFFu;

// One drawn instance, as CLod reads it (ClodHostLoadDrawRecord). CLod names instances by the row index the host gave
// them (the draw lists, visibility keys and instance handles all carry it).
struct ClodDrawRecord
{
    uint meshTemplateIndex;      // the instance's row in CLod::MeshTemplates
    uint instanceTransformIndex; // the instance's transform, as ClodHostLoadInstanceTransform takes it
};

// ClodInstanceTransform::flags.
static const uint CLOD_INSTANCE_FLAG_REVERSE_WINDING = 1u << 0; // the transform mirrors: front faces wind the other way
static const uint CLOD_INSTANCE_FLAG_NO_SHADOW = 1u << 1;       // left out of the virtual shadow maps

// An instance's transform this frame and last (ClodHostLoadInstanceTransform). Row vectors: mul(float4(p, 1), model).
struct ClodInstanceTransform
{
    row_major float4x4 model;
    row_major float4x4 prevModel;
    row_major float4x4 modelInverse;
    uint flags;           // CLOD_INSTANCE_FLAG_*
    uint stableSceneIdLo; // the host's stable id for the instance (the scene id fetches return), unchanged when a row is reused
    uint stableSceneIdHi;
};

struct ClodBoundingSphere
{
    float4 sphere; // object-space centre xyz, radius w
};

// A mesh template: what every instance drawing one mesh shares (CLod::MeshTemplates, by ClodDrawRecord::meshTemplateIndex).
// CLod owns the table; the host gives the row when it registers the template (C++: org::clod::CLodMeshTemplate).
struct ClodMeshTemplate
{
    uint materialSlotBase;      // the first material slot: the mesh's own, or its palette's first row
    uint materialSlotCount;     // a hierarchy root's palette rows from materialSlotBase; 0 or 1 for one material. One more record
                                // follows a palette: the root's displacement bound (clodDrawMesh.hlsli)
    uint skinningInstanceSlot;  // the source skinning slot (CLodHost/clod_deformation.hlsli), CLOD_INVALID_INDEX when rigid
    uint clodMeshMetadataIndex; // the mesh's CLod::MeshMetadata row
    ClodBoundingSphere boundingSphere;
    float deformedBoundsScale;  // how far deformation can grow the mesh past boundingSphere (at least 1 when it deforms)
    float displacementBound;    // the largest offset its materials displace the surface by, object units (0: none), which no bounds
                                // sphere holds; the host keeps it up to date as the materials change
};

// CLod's per-frame constants (CLod::Frame), which CLod writes each frame from its frame source (org::clod::CLodFrame).
struct ClodFrameConstants
{
    uint mainCameraIndex;      // the primary view's row in the host's camera buffer
    uint frameIndex;           // the frame number, low 32 bits
    uint screenResX;           // the size the scene renders at
    uint screenResY;
    uint debugMode;            // the host's active debug view (CLodFrame::debugMode), against CLodHost/clod_debug.hlsli's CLOD_DEBUG_MODE_*
    float lodErrorPixels;      // the LOD error threshold, in pixels
    float lodAppearanceWeight; // the error channels' appearance weight (0: unused; shadow views always use 0)
    uint lodGeometricChannel;  // CLOD_LOD_GEOMETRIC_CHANNEL_*: which geometric error selects
    float reyesDiceRatePixels; // the Reyes dice rate, in pixels
    float depthOffset;         // depth-offset buckets' view depth offset (world units, 0 none; ClodRasterDepthOffset)
    float depthOffsetNear;     // the view depth the offset holds to before it fades out
    float sunClipViewDistance; // the distance from the main camera a sun shadow clip's surfaces are seen at, per unit of the clip's half extent
    uint pagePoolDescriptorBase; // the page pool's first buffer's raw view; the others follow it (clodPageAddress.hlsli)
};

// A view as culling and rasterization read it, built from the host's camera row and CLod's frame constants
// (ClodLoadCullingCamera). Not stored anywhere.
struct ClodCullingCamera
{
    float4 positionWorldSpace;
    float projX;                      // the jittered projection's [0][0] and [1][1]
    float projY;
    float zNear;
    float errorOverDistanceThreshold; // the LOD threshold for (error * scale) / distance
    uint isOrtho;
    float viewportWidth;              // the view's render size
    float viewportHeight;
    float reyesDiceRatePixels;
    float lodAppearanceWeight;        // the error channels' appearance weight, 0 unused
    uint lodGeometricChannel;         // CLOD_LOD_GEOMETRIC_CHANNEL_*
    float sunClipViewDistance;        // ClodFrameConstants::sunClipViewDistance, for an orthographic view
    float4 viewRightWorld;            // the view's basis in world space (w 0)
    float4 viewUpWorld;
    float4 viewForwardWorld;
    row_major float4x4 viewProjection;
    float4 viewZ;                     // the view matrix's third column: view-space z of a world point is dot(float4(p, 1), viewZ)
    row_major float4x4 viewInverse;
    row_major float4x4 projectionInverse;
};

#endif // CLOD_SCENE_TYPES_HLSLI
