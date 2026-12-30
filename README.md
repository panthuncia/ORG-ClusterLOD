# ORGClusterLOD

Cluster level-of-detail geometry for OpenRenderGraph hosts. Its terms are in [docs/glossary.md](docs/glossary.md). What needs no GPU:

- `CLodCacheFormat`: the `.clodmeta`/`.clodbin`/`.clodomm` cache format, its page decoder, the cache pack, and the cache
  root (`ORGClusterLOD/CachePaths.h`).
- `CLodBuildCore`: the hierarchy generator (clustering, simplification, merge hierarchies, page packing, skinning
  sidecars), the voxelizer, the mesh-ingest input (`org::clod::MeshIngest`) and the cache store.
- `CLodEval` (`tools/CLodEval`): CPU-only measurement of CLod hierarchies. It runs the host's cache builder as a child
  process.

The runtime is `CLodRuntime` (`src/Runtime/`, built when `CLOD_BUILD_RUNTIME` is on): streaming, culling, rasterization,
Reyes, voxels, ray tracing, and two optional parts: its writer of the virtual shadow map (`src/Runtime/VirtualShadows/`, the
shadow variant, with `CLOD_WITH_VIRTUAL_SHADOWS`) and its transparent output (`src/Runtime/Transparency/`, the alpha variant,
with `CLOD_WITH_TRANSPARENCY`). It links OpenRenderGraph, BasicRHI and ORGModuleServices, and for its parts the virtual shadow
map's core library and the transparency module's contract. `ORGClusterLOD/Runtime/CLodFeatures.h` says which parts a build has; without
one, `MakeCLodExtension` throws for its variant. A host links it and installs its services (below); it needs no host symbols at
link time. It is made of:

- its public headers (`include/ORGClusterLOD/Runtime/`): the module and its extensions (`CLodModule.h`), options, settings, anchors,
  diagnostics and telemetry records, GPU record layouts, the frame and scene inputs, geometry store, its storage interface and disk
  streaming, page pool and instance types, raster pipelines, ray-tracing and runtime interfaces, shader interface and resource names, the visibility key space and the
  raster bucket traits (BasicRenderer forwards them from `Extensions/VirtualGeometry/`). Its private headers stay beside the
  sources in `src/Runtime/`, a private include directory of `CLodRuntime`;
- the runtime passes' root-constant layouts (`include/ORGClusterLOD/RootConstants/`), plain macros shared by the passes (C++) and the
  shaders;
- the shaders (`shaders/`: the entry shaders, and in `shaders/include/` geometry fetch, page access and decode, skinning, Reyes
  patches, visibility packing, the raster and cluster types, occlusion culling, cluster rasterization, ray-tracing hits and
  caches, meshlet and Reyes resolve, and CLod's names for the virtual shadow map's clipmap and depth helpers). They take the module ABI from ORGModuleServices
  (`ORGModuleServices/Modules/orgModuleAbi.hlsli`, plus its loading, wave and RTAS-argument helpers), their own types from
  `clodRasterTypes.hlsli` and `clodClusterTypes.hlsli`, the virtual shadow map's writer contract from `VsmShaders/`, and the
  host's scene, materials, deformation and debug output through the `CLodHost/` interfaces, which the host registers for its implementations. The scene interface returns CLod's
  own types (`shaders/include/clodSceneTypes.hlsli`: `ClodDrawRecord`, `ClodInstanceTransform`, `ClodMeshTemplate`,
  `ClodFrameConstants`, `ClodCullingCamera`), whatever the host's rows look like: `CLodHost/clod_scene.hlsli` lists what a host
  implements (a draw record, an instance transform and a draw's coarse culling bounds by index, and its camera rows), and
  `shaders/include/clodScene.hlsli` builds the rest on top (the mesh templates, CLod's frame constants, the culling cameras,
  derived from the camera rows and the frame). Every include is spelled through a prefix (`CLodShaders/`, `CLodHost/`, `ORGModuleServices/`,
  `VsmShaders/`, `OitShaders/`); `CLodModuleBoundaryAudit` fails on a bare path. The transparent output draws through the transparency
  module's contract (`OitShaders/include/oitFragment.hlsli`, `ORGTransparency/OitPhase.h`) and asks the host what each surface looks like
  through `CLodHost/clod_material_shade.hlsli` (clod.material.shade: throughput, premultiplied radiance; the lighting switches are
  arguments, from the pass's own root constants). BasicRenderer's `CLodShaderBoundaryAudit` counts CLod's shaders' includes into its tree (none);
- the geometry/material split of a visible surface. CLod owns everything from a visibility key to the surface: `ClodFetchVisKey`
  fills a `ClodGeometrySample` (`shaders/include/clodFetch.hlsli`), and the host reads it through its surface fields and CLod's
  functions only: `ClodFetchSurfaceCorners` and `ClodFetchSurface` (the corners a surface interpolates from, then barycentrics,
  surface and motion), `ClodFetchReyesDisplacementCorners` (a Reyes micro-triangle's corners, normals and UVs, for the host's
  displacement), `ClodFetchAttributeSet` (a UV set with derivatives, remap included), `ClodFetchNormalSpread` (a coarse cluster's normal
  spread, for the host's roughness widening; `shaders/include/clodNormalSpread.hlsli`) and `ClodFetchStableSceneId`. The sample's
  decode state (the meshlet, its triangle, the Reyes domains) is CLod's to change. CLod's own shading passes fetch, then call
  the host's `ClodHostEvaluateSurface` (clod.material.resolve, `CLodHost/clod_material_resolve.hlsli`) through
  `shaders/include/clodSurface.hlsli`; the host evaluates its material on the geometry and returns a surface CLod only passes on.
  AVBOIT's occupancy and capture rasters need only how much light passes: they call `ClodHostEvaluateThroughput`, the
  throughput alone;
- the depth pyramid two-phase occlusion culling reads is the host's (BasicRenderer uses the ORG-DepthPyramid module): CLod
  schedules none. The host places a pyramid pass after each opaque raster phase's linear depth copy
  (`org::clod::CLodDepthPyramidInsertPoint`) and binds CLod's anchors `clod.depth-pyramid-phase1/2` (`ORGClusterLOD/Runtime/CLodAnchors.h`)
  to them, which phase-2 culling and the single-pass variants' culling follow. Without a pyramid, turn occlusion culling off;
- CLod names no host pass. It places its passes against the host anchors it uses (`org::clod::kAnchorsUsed`: besides the pyramid,
  `clod.visibility-clear`, the host's clear of the visibility buffer, `clod.visibility-read`, its first reader of the finished
  buffer, and the optional `clod.lighting`), which the host binds to its passes, and takes the host's insert points for the
  transparent tail and composite and for the ray tracing scene build in `CLodExtensionOptions`. It exports the anchors in
  `org::clod::kAnchors` (`CLodAnchorPassName` gives the pass behind each) for other modules to place passes against;
- the host services (`ORGClusterLOD/Runtime/CLodHost.h`, `src/Runtime/CLodHost.cpp`): what the runtime asks of its host, in one
  `org::clod::CLodHostServices` the host installs before CLod runs (`InstallCLodHostServices`): an ORGModuleServices module host
  (pipelines and shader interfaces required; settings, telemetry, debug panels and file reads optional; a setting the host does not keep has its declared default), a frame source for builds, a task
  runner, a device, a raster bucket's traits for its raster flags, its published state (`ORGClusterLOD/Runtime/CLodPublishedState.h`: how streaming's residency bitset reaches frames,
  and the host's published buffers a culling pass declares), how far its frames have come (`frameProgress`, see "Frame progress"
  below), and optionally: a raster bucket's material defines, the host's shading defines, its moved shadow caster query, the
  descriptor service CLod's own views come from (required for ray tracing), per-pipeline debug defines, what a measurement
  holds of streaming (`streamingHold`) and the host's displacement variant (`displacementVariant`). The accessors read only
  what was installed; there is no fallback to a particular host;
- the displacement variants (`ORGClusterLOD/Runtime/CLodDisplacementVariants.h`): the host's Reyes displacement code can change at
  run time (BasicRenderer's material programs). A variant is an id and a define list the host offers. The passes that
  displace (Reyes raster, deep visibility, VSM raster) declare their pipeline through `CLodDisplacingPipeline`, and the
  work graph culling pass joins as a participant when its Reyes node is on. The first displacing pass takes the host's
  variant at once; a later one builds in the background (`RequestPipeline`, `RequestWorkGraph`), and all passes switch in
  the same frame once every one is ready. Until then the old variant serves;
- each frame's `org::clod::CLodFrame` (`ORGClusterLOD/Runtime/CLodFrame.h`): the host makes it once, when it makes the frame's host data, and
  carries it there (`ORGModuleServices/Modules/HostFrame.h`); CLod's passes read it with `ReadCLodFrame`;
- the runtime's own contract types:
  - the scene data it owns (`ORGClusterLOD/Runtime/CLodSceneLayouts.h`): the mesh templates (`CLod::MeshTemplates`, a table in the
    geometry store whose rows the host gives when it registers a template; BasicRenderer aliases the row as `PerMeshInstanceCB`)
    and its per-frame constants (`CLod::Frame`, which CLod writes each frame from its frame source);
  - the camera, which is ORGModuleServices' scene contract `Camera`;
  - the host resources CLod imports (`org::clod::in`, `ORGClusterLOD/Runtime/CLodResourceNames.h`). CLod's passes declare them under these
    logical names, and the host binds each to one of its own resources (`org::ModuleBindings`). They are:
    - the cameras;
    - the scene's draw records, instance transforms and skinned assembly placements (`org::clod::in::scene`);
    - the skinning data (`org::clod::in::deformation`), with the wind's skeleton membership optional;
    - the targets CLod writes.

    The scene and skinning buffers are in the host's own layouts: only the host's implementations of `CLodHost/clod_scene.hlsli`
    and `CLodHost/clod_deformation.hlsli` read them. The host's material data is not imported: it reaches CLod through the host's
    material shader interfaces (`ORGClusterLOD/Runtime/CLodShaderInterfaces.h`), whose resource lists the host registers;
  - the mesh identity check, compiled only into validation builds (CMake `CLOD_MESH_IDENTITY_VALIDATION`, with
    `ORGCLOD_SOURCE_GROUP_VALIDATION` at run time): it compares the host's `ClodHostDrawMeshIdentity` against the
    CLod mesh a draw reads;
  - the phase key its draw lists are found by (`ORGClusterLOD/Runtime/CLodPhase.h`, a phase name, with CLod's own phases);
  - the raster bucket key, opaque to CLod: the host turns it into traits and defines (`ORGClusterLOD/Runtime/CLodRasterBucketTraits.h`);
  - the material resolve options it passes to the host's resolve (`ORGClusterLOD/RootConstants/clodMaterialResolveRootConstants.h`);
  - small utilities (`ORGClusterLOD/Util/`: a bounded single-producer queue, a proportional budget allocator).

  Its pipelines are ORGModuleServices pipeline descriptions declared through the module host. The root-constant headers
  bring the module ABI's slot names into scope in C++ (`clodRootConstantSlots.h`), so each stands alone.

A host compiles the shaders at run time and reaches them through the `CLodShaders/` include prefix (`org::clod::kShaderPrefix`):
`clod_stage_module_shaders(<target> <dir>)` stages the headers under `<dir>/include/`, the constant layouts under
`<dir>/CLod/RootConstants/` and the page format under `<dir>/CLod/`, and CLod registers `<dir>` as its shader root at install
when the host passes it as `CLodHostServices::shaderDirectory`. The host registers `CLodHost/` (`org::clod::kHostShaderPrefix`) for
its implementations of CLod's interfaces.

Public headers are `include/ORGClusterLOD/`. What the libraries ask of their host is `ORGClusterLOD/CLodBuildHost.h`: a task runner for the
generator's parallel loops and a check of cached skeleton references, both optional. `CLodModuleBoundaryAudit` (ctest)
fails if anything here includes a host header, or if a public header names a host's surface kinds or its material bins:
what a material palette entry holds is the host's (`CLodMaterialPaletteEntry::hostWords`).

### The page format

`format/clod_page.format.jsonc` (JSON with comments) describes the pages of a `.clodbin`: records, bit fields, constants, and the order and
size of every section. `CLodFormatGen` writes three files from it, all checked in, so building CLod needs no generator:

| File | Holds |
| --- | --- |
| `include/ORGClusterLOD/clodPageFormat.h` | the sizes and the layout's hash as plain macros, for C++ and HLSL alike (shaders: `CLodShaders/CLod/clodPageFormat.h`) |
| `include/ORGClusterLOD/Generated/CLodPageLayout.h` | the records, their bit fields, and `CLodPlanTrianglePage` and `CLodPlanVoxelPage`, which place a page's sections; the generator, the packer and the reader all use them |
| `shaders/include/generated/clodPageLayout.hlsli` | the records, bit fields and constants, and a load function per record |

To change the format, edit the schema, build the target `CLodFormatRegenerate` and commit its outputs. The test `CLodFormatGen` fails while
they do not match. The layout's hash is part of every cache entry's key and of each container's header, so caches in another layout are
rebuilt, never misread; comments and documentation in the schema do not change it. A change of what the builder writes *into* the same
layout needs a new `kBuilderRevision` (`CLodCache.h`) and, in `OutdatedByBuilder`, the older entries it concerns.

To read pages in C++, use `CLodCache::TrianglePage` and `VoxelPage` (`CLodPageDecoder.h`): parsing checks a page against its own plan.

### Source normals

An importer keeps the normals a file states. `ORGCLOD_SMOOTH_SOURCE_NORMALS=1`, or `"smoothSourceNormals": true` in an asset's `clod` settings
(`config/asset_settings.json`), asks it to average them over the faces around each position instead, which rounds hard edges.
BasicRenderer's USD import, and so NIF, follows it. It is not `preserveImportedNormals`, which says whether each level of detail
keeps the normals it was given or recalculates them.

### What names a cache entry

`CLodCacheLoader::MeshCacheIdentity` names the mesh. The key also covers the builder's revision, the page layout and the settings
`GetDefaultBuilderSettings` gives the asset (defaults, asset settings document, `ORGCLOD_*` variables). A host that builds with other
settings puts `CLodCache::BuilderSettingsCacheKey(settings, sourceIdentifier)` in `MeshCacheIdentity::builderSettings`, for the load and
the save alike; without it, entries built with different settings share a name.

## Frame progress

`CLodHostServices::frameProgress` is required: `InstallCLodHostServices` throws without it. CLod gives a page's memory, or a part's number, to something
else only once every frame that may still name it is finished, and only the host knows when that is. It returns two counts of whole frames that never fall:

- `submitted`: frames whose work was all handed to the queues. Count a frame after its last submission. At most one frame may be recorded that is
  not counted yet;
- `finished`: frames that ended on **every** queue CLod's passes run on (graphics, compute and copy), together with all frames before them. Count a frame that
  submitted nothing too. A count that stands still keeps memory for good; one that runs ahead lets a frame read other content.

CLod calls it from any thread. Read `finished` before `submitted`, so that it is never the larger one. A host that signals one fence for each queue at the end of
its frame can answer from these fences:

```cpp
// Render thread, after the frame's last submission on any queue:
const uint64_t frame = g_submitted.load() + 1;
for (Queue& queue : g_queues) queue.commandQueue->Signal(queue.fence.get(), frame);
g_submitted.store(frame);

// With the other services:
services.frameProgress = [] {
	uint64_t finished = UINT64_MAX;
	for (Queue& queue : g_queues) finished = std::min(finished, queue.fence->GetCompletedValue());
	return org::clod::CLodFrameProgress{ .submitted = g_submitted.load(), .finished = finished };
};
```

A removed device completes every fence with `UINT64_MAX`: such a host must stop calling CLod then. A host whose graphs run in an `org::GraphHost` can use
its counts of submissions made (`SubmissionsMade`) and retired (`SetRetiredCallback`), as BasicRenderer's `FrameClock` does. When the host makes its fences or graph host again, the counts must go on
from where they were.

## Building

As a subdirectory of a host (BasicRenderer adds it), or on its own:

```powershell
cmake -S . -B build -DORG_BASIC_TELEMETRY_DIR=<BasicTelemetry> -DORGCLUSTERLOD_MESHOPTIMIZER_DIR=<meshoptimizer>
```

Without `ORGCLUSTERLOD_MESHOPTIMIZER_DIR`, the meshoptimizer package is used; either way it must be version 1.3 or later. The libraries also need Boost (container_hash), DirectX-Headers, DirectXTex, KTX, Tracy, Embree, lz4,
nlohmann_json, spdlog and oneTBB, from vcpkg or another package source.

With `-DCLOD_BUILD_RUNTIME=ON`, a standalone build also builds `CLodRuntime`, from the source trees named by
`ORG_MODULE_SERVICES_DIR` and, when they are not beside it, `ORG_OPENRENDERGRAPH_DIR`, `ORG_BASICRHI_DIR` and
`ORG_MODULE_SERVICES_TREE_SITTER_HLSL_DIR`, and, for the parts that are on, `ORG_VIRTUAL_SHADOW_MAPS_DIR` and `ORG_TRANSPARENCY_DIR`.
`ORGCLUSTERLOD_BUILD_TESTS` and `ORGCLUSTERLOD_BUILD_TOOLS` (CLodEval) are on by default on its own and off in a host. The library builds on its own and links into any executable that installs its services.
`-DCLOD_BUILD_RUNTIME_CORE_CHECK=ON` adds `CLodRuntimeCoreCheck` (not built by default): the runtime with both parts off,
linked against neither module, so that a part's code leaking into the core fails to compile.

A host may set, before adding this directory:

| Variable | Default | Meaning |
|---|---|---|
| `CLOD_SPDLOG_TARGET` | `spdlog::spdlog_header_only` | the spdlog target to link |
| `CLOD_TBB_LINK_LIBRARY` | (none) | an extra oneTBB import library |
| `CLOD_EVAL_PROVENANCE_DIR` | this directory | the git checkout CLodEval records as provenance |
| `CLOD_EVAL_CACHE_ROOT_VARIABLE` | `ORGCLOD_CACHE_ROOT` | the environment variable that names the cache root of the host tools CLodEval runs |
| `CLOD_EVAL_ASSET_SETTINGS_VARIABLE` | `ORGCLOD_ASSET_SETTINGS` | the one that names their per-asset settings file |
| `CLOD_EVAL_RUNTIME_DIR` | the build root | where `CLodEval.exe` goes (beside the host's cache builder) |
| `CLOD_BUILD_RUNTIME` | `OFF` | build `CLodRuntime`; it needs the host's OpenRenderGraph, BasicRHI and ORGModuleServices targets, and those of its parts |
| `CLOD_WITH_VIRTUAL_SHADOWS` | `ON` | build the virtual shadow map writer (the shadow variant); needs `ORGVirtualShadows::Core` |
| `CLOD_WITH_TRANSPARENCY` | `ON` | build the transparent output (the alpha variant); needs `ORGTransparency::Contract` |
| `CLOD_BUILD_RUNTIME_CORE_CHECK` | `OFF` | also define `CLodRuntimeCoreCheck`, the runtime without its parts, as a compile check |

The evaluation workflow is documented in BasicRenderer's `docs/clod-evaluation.md`.
