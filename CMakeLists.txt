# ORGClusterLOD: cluster level-of-detail geometry for OpenRenderGraph hosts. This directory is the root of the
# ORG-ClusterLOD repository: it builds as a subdirectory of a host (BasicRenderer adds it) or on its own.
#
# What lives here so far is the part that needs no GPU, split so a tool can link only what it uses:
#
#   CLodCacheFormat  reads and writes .clodmeta/.clodbin and decodes their pages, and owns the cache root
#                    (ORGClusterLOD/CachePaths.h). No USD, no D3D12, no generator. CLodEval links this alone.
#   CLodBuildCore    the hierarchy generator and voxelizer, the mesh-ingest input (org::clod::MeshIngest), plus the cache store.
#   CLodEval         (tools/CLodEval) CPU-only measurement of CLod hierarchies.
#
# Public headers are include/ORGClusterLOD/. What the libraries ask of their host is ORGClusterLOD/CLodBuildHost.h (task runner, skeleton
# reference check), CachePaths.h (cache root) and DefaultCLodSettings.h (per-asset settings file); nothing here includes a host's headers (CLodModuleBoundaryAudit, below).
#
# A host may set, before adding this directory:
#   CLOD_WITH_VIRTUAL_SHADOWS, CLOD_WITH_TRANSPARENCY  the runtime's optional parts (default ON; see below)
#   CLOD_SPDLOG_TARGET                    the spdlog target to link (default spdlog::spdlog_header_only)
#   CLOD_TBB_LINK_LIBRARY                 an extra oneTBB import library to link with TBB::tbb's headers (optional)
#   CLOD_EVAL_PROVENANCE_DIR              the git checkout CLodEval reports as the build's provenance (default: this directory)
#   CLOD_EVAL_CACHE_ROOT_VARIABLE, CLOD_EVAL_ASSET_SETTINGS_VARIABLE  the environment variables through which the host's cache builder
#                                         and viewer take their cache root and per-asset settings file, which CLodEval sets for them
#                                         (default ORGCLOD_CACHE_ROOT and ORGCLOD_ASSET_SETTINGS)
cmake_minimum_required(VERSION 3.21)

# CLod's optional parts. Off, the runtime builds without the library the part needs, and a host cannot make the variant.
option(CLOD_WITH_VIRTUAL_SHADOWS "Build CLod's virtual shadow map writer (the shadow variant; needs ORGVirtualShadows::Core)" ON)
option(CLOD_WITH_TRANSPARENCY "Build CLod's transparent output (the alpha variant's AVBOIT rasters; needs ORGTransparency::Contract)" ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ORGClusterLOD LANGUAGES C CXX)
    enable_testing()
    # On its own, the package takes BasicTelemetry and meshoptimizer from source trees; without a meshoptimizer tree, from a package.
    # A host defines both targets, before or after it adds this directory.
    # The runtime (CLOD_BUILD_RUNTIME) also needs OpenRenderGraph (with BasicRHI), ORGModuleServices and, for its optional
    # parts, the virtual shadow map library and the transparency contract. OpenRenderGraph brings BasicTelemetry.
    if(CLOD_BUILD_RUNTIME)
        set(ORG_MODULE_SERVICES_DIR "" CACHE PATH "ORGModuleServices source tree")
        if(NOT EXISTS "${ORG_MODULE_SERVICES_DIR}/cmake/OrgModule.cmake")
            message(FATAL_ERROR "ORGClusterLOD's runtime (CLOD_BUILD_RUNTIME) needs ORGModuleServices: set ORG_MODULE_SERVICES_DIR to its source "
                "tree (https://github.com/panthuncia/ORGModuleServices); it is \"${ORG_MODULE_SERVICES_DIR}\".")
        endif()
        set(ORG_MODULE_SERVICES_CMAKE_DIR "${ORG_MODULE_SERVICES_DIR}/cmake")
        include("${ORG_MODULE_SERVICES_CMAKE_DIR}/OrgModule.cmake")
        org_module_dependencies(ORGClusterLOD)
        if(CLOD_WITH_VIRTUAL_SHADOWS)
            org_module_dependency(ORGClusterLOD ORGVirtualShadows::Core ORG_VIRTUAL_SHADOW_MAPS_DIR ORG-VirtualShadowMaps
                DOWNLOAD "https://github.com/panthuncia/ORG-VirtualShadowMaps, or turn CLOD_WITH_VIRTUAL_SHADOWS off")
        endif()
        if(CLOD_WITH_TRANSPARENCY)
            org_module_dependency(ORGClusterLOD ORGTransparency::Contract ORG_TRANSPARENCY_DIR ORG-Transparency
                DOWNLOAD "https://github.com/panthuncia/ORG-Transparency, or turn CLOD_WITH_TRANSPARENCY off")
        endif()
    endif()
    if(NOT TARGET BasicTelemetry::Core)
        set(ORG_BASIC_TELEMETRY_DIR "" CACHE PATH "BasicTelemetry source tree")
        if(NOT EXISTS "${ORG_BASIC_TELEMETRY_DIR}/CMakeLists.txt")
            message(FATAL_ERROR "ORGClusterLOD needs BasicTelemetry: set ORG_BASIC_TELEMETRY_DIR to its source tree "
                "(https://github.com/panthuncia/BasicTelemetry); it is \"${ORG_BASIC_TELEMETRY_DIR}\".")
        endif()
        add_subdirectory("${ORG_BASIC_TELEMETRY_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/BasicTelemetry")
    endif()
    if(NOT TARGET meshoptimizer)
        set(ORGCLUSTERLOD_MESHOPTIMIZER_DIR "" CACHE PATH "meshoptimizer source tree (empty: find_package)")
        if(ORGCLUSTERLOD_MESHOPTIMIZER_DIR)
            add_subdirectory("${ORGCLUSTERLOD_MESHOPTIMIZER_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/meshoptimizer")
        else()
            find_package(meshoptimizer CONFIG QUIET)
            if(NOT TARGET meshoptimizer::meshoptimizer)
                message(FATAL_ERROR "ORGClusterLOD needs meshoptimizer 1.3 or later: set ORGCLUSTERLOD_MESHOPTIMIZER_DIR to its source tree "
                    "(https://github.com/zeux/meshoptimizer), or install the package (vcpkg port meshoptimizer).")
            endif()
            add_library(meshoptimizer ALIAS meshoptimizer::meshoptimizer)
        endif()
    endif()
    set(_clod_top_level ON)
else()
    set(_clod_top_level OFF)
endif()
option(ORGCLUSTERLOD_BUILD_TESTS "Build ORGClusterLOD's tests" ${_clod_top_level})
option(ORGCLUSTERLOD_BUILD_TOOLS "Build ORGClusterLOD's command line tools (CLodEval)" ${_clod_top_level})

if(NOT CLOD_SPDLOG_TARGET)
    set(CLOD_SPDLOG_TARGET "spdlog::spdlog_header_only")
endif()

find_package(Boost REQUIRED CONFIG COMPONENTS container_hash)
find_package(DirectX-Headers CONFIG REQUIRED)
find_package(directxtex CONFIG REQUIRED)
find_package(Ktx CONFIG REQUIRED)
find_package(Tracy REQUIRED CONFIG)
find_package(embree CONFIG REQUIRED)
find_package(lz4 CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED CONFIG)
find_package(spdlog REQUIRED CONFIG)
# vcpkg's fmt and spdlog, built with cl, pass cl's options (/Zc:...) on to whoever links them; clang++ with the GNU driver reads those as
# file names. OrgModule.cmake does the same for the other modules, but the core library builds without ORGModuleServices.
if(NOT MSVC AND CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    foreach(_clod_package_target fmt::fmt fmt::fmt-header-only spdlog::spdlog spdlog::spdlog_header_only)
        set(_clod_package_imported FALSE)
        if(TARGET ${_clod_package_target})
            get_target_property(_clod_package_imported ${_clod_package_target} IMPORTED)
        endif()
        if(_clod_package_imported)
            get_target_property(_clod_package_options ${_clod_package_target} INTERFACE_COMPILE_OPTIONS)
            if(_clod_package_options)
                list(FILTER _clod_package_options EXCLUDE REGEX "^/")
                set_property(TARGET ${_clod_package_target} PROPERTY INTERFACE_COMPILE_OPTIONS "${_clod_package_options}")
            endif()
        endif()
    endforeach()
endif()
if(NOT TARGET TBB::tbb)
    find_package(TBB CONFIG REQUIRED)
endif()
if(COMMAND basicrenderer_use_release_library_for_debug)
    basicrenderer_use_release_library_for_debug(fmt::fmt)
    basicrenderer_use_release_library_for_debug(Tracy::TracyClient)
endif()

function(clod_core_configure target)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
    )
    target_compile_definitions(${target} PRIVATE NOMINMAX _UNICODE UNICODE)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /Zc:preprocessor /EHsc /bigobj
            /wd4828 /wd4514 /wd5038 /wd4100 /wd5219
            /wd4625 /wd4626 /wd4820 /wd4365 /wd4464
            /wd4062 /wd5026 /wd5027 /wd5246 /wd4191
            /wd4061 /wd4623 /wd4710 /wd4324 /wd5267
            /wd5045
            /external:anglebrackets /external:W0
        )
    endif()
endfunction()

add_library(CLodCacheFormat STATIC
    include/ORGClusterLOD/CachePack.h
    include/ORGClusterLOD/CachePaths.h
    include/ORGClusterLOD/CLodCache.h
    include/ORGClusterLOD/CLodCacheIdentity.h
    include/ORGClusterLOD/CLodMeshAsset.h
    include/ORGClusterLOD/CLodPartFile.h
    include/ORGClusterLOD/CLodPartIndex.h
    include/ORGClusterLOD/CLodPartView.h
    include/ORGClusterLOD/CLodOpacityMicromapCache.h
    include/ORGClusterLOD/CLodPageDecoder.h
    include/ORGClusterLOD/CLodSourceTypes.h
    include/ORGClusterLOD/CLodVertexFormat.h
    include/ORGClusterLOD/ClusterLODBuildTypes.h
    include/ORGClusterLOD/ClusterLODNormalSpread.h
    include/ORGClusterLOD/ClusterLODShaderTypes.h
    include/ORGClusterLOD/ClusterLODTextureColor.h
    include/ORGClusterLOD/ClusterLODTextureDecode.h
    include/ORGClusterLOD/ClusterLODTraversalTree.h
    include/ORGClusterLOD/ClusterLODUvRemap.h
    include/ORGClusterLOD/DefaultCLodSettings.h
    include/ORGClusterLOD/VoxelSurfaceTrace.h
    include/ORGClusterLOD/Generated/CLodPageLayout.h
    include/ORGClusterLOD/clodPageFormat.h
    format/clod_page.format.jsonc
    include/ThirdParty/meshoptimizer/clusterlod.h
    src/Asset/CLodMeshAsset.cpp
    src/Cache/CachePack.cpp
    src/Cache/CachePaths.cpp
    src/Cache/CLodCache.cpp
    src/Cache/CLodOpacityMicromapCache.cpp
    src/Cache/CLodPartEncoder.cpp
    src/Cache/CLodPartPages.cpp
    src/Cache/CLodPartReader.cpp
    src/Cache/CLodPartTargets.cpp
    src/Cache/CLodPartTargets.h
    src/Cache/CLodPartValidator.cpp
    src/Cache/CLodPageDecoder.cpp
    src/Build/ClusterLODTextureColor.cpp
    src/Build/ClusterLODTextureDecode.cpp
    src/Build/ClusterLODTraversalTree.cpp
    src/Build/ClusterLODUvRemap.cpp
    src/Build/DefaultCLodSettings.cpp
    src/Voxels/VoxelSurfaceTrace.cpp
)
add_library(ORGClusterLOD::CacheFormat ALIAS CLodCacheFormat)
clod_core_configure(CLodCacheFormat)
target_include_directories(CLodCacheFormat
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(CLodCacheFormat
    PUBLIC
        BasicTelemetry::Core
        ${CLOD_SPDLOG_TARGET}
        Microsoft::DirectX-Headers
        meshoptimizer
        nlohmann_json::nlohmann_json
    PRIVATE
        Boost::container_hash
        KTX::ktx               # ClusterLODTextureDecode: KTX2 base colour for the stage 6 colour tests
        Microsoft::DirectXTex  # and its block decoding
        TBB::tbb               # VoxelSurfaceTrace: its gathering and rays run as tasks
        Tracy::TracyClient
)

add_library(CLodBuildCore STATIC
    include/ORGClusterLOD/CLodBuildHost.h
    include/ORGClusterLOD/CLodCacheStore.h
    include/ORGClusterLOD/CLodMeshIngest.h
    include/ORGClusterLOD/ClusterLODMergeHierarchy.h
    include/ORGClusterLOD/ClusterLODMergedMesh.h
    include/ORGClusterLOD/ClusterLODPiecewiseBuild.h
    include/ORGClusterLOD/ClusterLODUtilities.h
    include/ORGClusterLOD/SGGX.h
    include/ORGClusterLOD/VoxelGroupBuilder.h
    src/Build/ClusterLODBuildState.h
    src/Build/ClusterLODErrorChannels.h
    src/Build/ClusterLODHierarchy.h
    src/Build/ClusterLODOptimalSimplify.h
    src/Build/ClusterLODPagePackingTelemetry.h
    src/Build/ClusterLODReplacementVertices.h
    src/Build/ClusterLODSimplifyValidation.h
    src/Build/ClusterLODMergeSkinning.h
    src/Build/ClusterLODSkinningSidecar.h
    src/Build/ClusterLODTopology.h
    src/Build/ClusterLODUvRemapBuilder.h
    src/Build/ClusterLODVoxelClosure.h
    src/Build/ClusterLODVoxelFallback.h
    src/Build/ClusterLODVoxelPacking.h
    src/Cache/CLodCacheLoader.cpp
    src/Build/CLodBuildHost.cpp
    src/Build/CLodMeshIngest.cpp
    src/Build/ClusterLOD.cpp
    src/Build/ClusterLODMergeHierarchy.cpp
    src/Build/ClusterLODMergeSkinning.cpp
    src/Merge/ClusterLODMergedMesh.cpp
    src/Build/ClusterLODClustering.cpp
    src/Build/ClusterLODErrorChannels.cpp
    src/Build/ClusterLODHierarchy.cpp
    src/Build/ClusterLODPagePacking.cpp
    src/Build/ClusterLODPagePlanner.cpp
    src/Build/ClusterLODPagePlanner.h
    src/Build/ClusterLODPiecewiseBuild.cpp
    src/Build/ClusterLODPagePackingTelemetry.cpp
    src/Build/ClusterLODOptimalSimplify.cpp
    src/Build/ClusterLODReplacementVertices.cpp
    src/Build/ClusterLODSimplifyValidation.cpp
    src/Build/ClusterLODSkinningSidecar.cpp
    src/Build/ClusterLODTopology.cpp
    src/Build/ClusterLODUvRemapBuilder.cpp
    src/Build/ClusterLODValidation.cpp
    src/Build/ClusterLODVoxelFallback.cpp
    src/Build/ClusterLODVoxelOnly.cpp
    src/Build/ClusterLODVoxelPacking.cpp
    src/Voxels/VoxelGroupBuilder.cpp
    src/Voxels/VoxelThinning.cpp
)
add_library(ORGClusterLOD::BuildCore ALIAS CLodBuildCore)
clod_core_configure(CLodBuildCore)
target_include_directories(CLodBuildCore PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(CLodBuildCore
    PUBLIC
        CLodCacheFormat
    PRIVATE
        Boost::container_hash
        Tracy::TracyClient
        embree
)

if(CLOD_TBB_LINK_LIBRARY)
    target_link_libraries(CLodCacheFormat PUBLIC "${CLOD_TBB_LINK_LIBRARY}")
    target_link_libraries(CLodBuildCore PUBLIC "${CLOD_TBB_LINK_LIBRARY}")
endif()

if(ORGCLUSTERLOD_BUILD_TOOLS)
    add_subdirectory(tools/CLodEval)
endif()

# The runtime's shaders are compiled at run time by the host, from a directory it chooses and registers as the "CLodShaders/"
# include prefix; every include of them is spelled through that prefix:
#   <dir>/                      the entry shaders (shaders/*.hlsl): culling, rasterization, Reyes, ray tracing, the CLod
#                               writer of the virtual shadow map, deep visibility and AVBOIT, streaming feedback helpers
#   <dir>/include/              the shaders' headers (shaders/include): geometry fetch, page access, skinning, Reyes patches,
#                               packing, cluster rasterization, ray-tracing hits, resolve
#   <dir>/include/generated/    the page format (shaders/include/generated), written by CLodFormatGen from format/clod_page.format.jsonc
#   <dir>/CLod/RootConstants/   the pass constant headers the shaders share with the passes (include/ORGClusterLOD/RootConstants)
#   <dir>/CLod/clodPageFormat.h the cache's meshlet and page sizes (include/ORGClusterLOD/clodPageFormat.h), read by C++ and HLSL alike
# Beyond their own tree, the shaders include only the host's implementations of CLod's interfaces (CLodHost/clod_*.hlsli), the
# transparency module's host interface (OitHost/oit_*.hlsli) and the ORGModuleServices, VsmShaders and OitShaders prefixes.
set(CLOD_SHADER_FILES
    "${CMAKE_CURRENT_LIST_DIR}/shaders/AVBOITCapture.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/AVBOITShade.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/DeepVisibilityOutput.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/DeepVisibilityResolve.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/VirtualShadowOutput.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/clodUsedPages.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/clodUtil.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/clodVsmWriter.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/clusterRasterMesh.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/computeCulling.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/dynamicWindSkinCache.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/lateClusterCull.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/opacityMicromapBake.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/rayTracedVisibility.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/rayTracingSceneBuild.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesBuildRasterWork.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesClassify.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesDice.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesPatchRaster.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesPatchVirtualShadowRaster.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesSeedPatches.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/reyesSplit.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/softwareRaster.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/virtualShadowBlockExpansion.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/visibilityOutput.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/voxelSoftwareRaster.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/workGraphCulling.hlsl")
set(CLOD_SHADER_INCLUDE_FILES
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodAlphaCutoff.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodAssembly.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodAssemblyTransforms.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodBarycentrics.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodClusterCull.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodClusterFormat.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodClusterTypes.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodCullingBounds.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodCullingConfig.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodCullingRecords.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodCullingShadows.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodCullingTelemetry.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodDrawMesh.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodFetch.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodFetchPathHit.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodFetchVoxel.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodGpuTypes.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodMaterialPalette.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodMaterialSlot.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodNormalSpread.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodOcclusionCulling.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodOpacityMicromap.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodPageAccess.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodPageVertexDecode.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodPageAddress.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodPartAccess.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRasterCluster.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodPageWalk.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodPartPages.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRasterSample.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRasterTypes.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRasterVirtualShadow.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRasterSurfaceFetch.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRayTracingCache.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRayTracingCoverage.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRayTracingHits.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodRayTracingScene.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodResolveMeshlet.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodResolveReyes.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodReyesPatch.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodReyesPatchCamera.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodReyesPatchScreenDerivatives.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodReyesSourceTriangle.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodReyesTransition.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodScene.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSceneTypes.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSkinning.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSkinningBlend.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSkinningRemap.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSphereScreenExtents.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodStructs.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSurface.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodSwRasterVirtualShadow.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodTraversal.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodTransparentSurface.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodUvRemap.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodVisKeySpace.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodVoxelRasterCube.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodVoxelRasterExamine.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodVoxelRasterMetrics.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/clodVoxelRasterWork.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/sggxCommon.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/vertex.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/vertexFlags.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/vertexLayout.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/visibilityPacking.hlsli"
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/visibleClusterPacking.hlsli")
set(CLOD_SHADER_GENERATED_INCLUDE_FILES
    "${CMAKE_CURRENT_LIST_DIR}/shaders/include/generated/clodPageLayout.hlsli")
set(CLOD_SHADER_PAGE_FORMAT_HEADER "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/clodPageFormat.h")
set(CLOD_SHADER_ROOT_CONSTANT_HEADERS
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodClearUintBufferRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodCompactionRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodCreateCommandRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodDeepVisibilityResolveRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodFetchRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodHistogramRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodLateClusterCullRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodMaterialResolveRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodPrefixOffsetsRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodPrefixScanRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodPureComputeCullingRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodRasterizationRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodRayTracingSetupRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesBuildRasterWorkRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesCreateDispatchArgsRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesDiceRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesPatchRasterRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesReplayMergeRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesResetRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesSeedRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodReyesSplitRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodStreamingFeedbackSortRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodUsedPagesRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodVirtualShadowBlockExpandRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodVirtualShadowBuildArgsRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodVirtualShadowReportCompletionRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodVoxelRasterMetrics.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/ORGClusterLOD/RootConstants/clodWorkGraphRootConstants.h")
target_sources(CLodCacheFormat PRIVATE ${CLOD_SHADER_FILES} ${CLOD_SHADER_INCLUDE_FILES} ${CLOD_SHADER_GENERATED_INCLUDE_FILES})
set_source_files_properties(${CLOD_SHADER_FILES} ${CLOD_SHADER_INCLUDE_FILES} ${CLOD_SHADER_GENERATED_INCLUDE_FILES} PROPERTIES HEADER_FILE_ONLY ON)
# The runtime's C++ (src/Runtime/: the host services, geometry storage and streaming, culling, rasterization, Reyes, ray tracing,
# the virtual shadow map writer and the transparent output), compiled into CLodRuntime below. Its sources include each other
# from src/Runtime (VirtualGeometry/..., VirtualShadows/...), which is private to the library.
set(CLOD_RUNTIME_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/CLodHost.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/CLodCullingWorkloads.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/CLodListDemand.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Voxels/CLodVoxelRasterGuard.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Voxels/CLodVoxelRasterMetrics.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/RenderPasses/ComputeCullingCommands.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/RenderPasses/ComputeCullingPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/RenderPasses/LateClusterCullPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/RenderPasses/CullingPassCommon.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Culling/RenderPasses/WorkGraphCullingPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GeometryStorage/CLodCutGroups.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GeometryStorage/CLodDiskStreaming.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GeometryStorage/CLodGeometryStore.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GeometryStorage/CLodGeometryStoreParts.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GeometryStorage/CLodPagePool.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodBuildContext.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodDiagnosticsRegistry.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodExtension.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodExtensionShared.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodManifest.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodModule.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodRasterPipeline.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodRayTracingVariant.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodShaderInterfaces.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodViewTables.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodVisKeySpace.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodVisibilityVariant.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Integration/CLodDiagnostics.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Integration/CLodSettings.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/CLodRasterPipelines.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/ClearDeepVisibilityPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/ClusterRasterizationPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/ClusterSoftwareRasterizationPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/DeepVisibilityResolvePass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/PerViewLinearDepthCopyPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/RasterBucketBlockOffsetsPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/RasterBucketBlockScanPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/RasterBucketCompactAndArgsPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/RasterBucketCreateCommandPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Rasterization/RenderPasses/RasterBucketHistogramPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/RayTracing/CLodRayTracingSystem.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/CLodDisplacementVariants.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesBuildRasterWorkPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesClassifyPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesCreateDispatchArgsPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesDicePass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesPatchRasterizationPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesQueueResetPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesReplayMergePass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesSeedPatchesPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesSplitPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/RenderPasses/ReyesTessellationTableUploadPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/Tessellation/ReyesTessellationGeneratedReferenceSource.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Reyes/Tessellation/ReyesTessellationTable.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/CLodPageResidency.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/CLodPageStreamer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/CLodStreamingSystem.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/CLodStreamingTrace.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/CLodUploadStream.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/RenderPasses/CLodStreamingBeginFramePass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/RenderPasses/CLodStreamingFeedbackSortPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/RenderPasses/CLodStreamingUsedPagesPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Voxels/RenderPasses/VoxelSoftwareRasterizationPass.cpp")
# The virtual shadow map writer (CLOD_WITH_VIRTUAL_SHADOWS): the shadow variant, its passes, and streaming's page upgrades for the VSM.
set(CLOD_RUNTIME_VIRTUAL_SHADOW_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/GraphIntegration/CLodStreamingShadowEvents.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualGeometry/Streaming/CLodStreamingShadowNotifications.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualShadows/CLodWriter/CLodVirtualShadowInvalidateMovedInstancesPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualShadows/CLodWriter/CLodVirtualShadowReportCompletionPass.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualShadows/GraphIntegration/CLodShadowVariant.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/VirtualShadows/Rasterization/RenderPasses/ReyesVirtualShadowRasterizationPass.cpp")
# The transparent output (CLOD_WITH_TRANSPARENCY): the alpha variant.
set(CLOD_RUNTIME_TRANSPARENCY_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/Runtime/Transparency/GraphIntegration/CLodAlphaVariant.cpp")

# CLodRuntime: the runtime as a library of its own, compiled from this tree and the libraries below only, without the host's
# headers or precompiled header. It needs OpenRenderGraph, BasicRHI, ORGModuleServices, the virtual shadow map library
# (ORGVirtualShadows::Core, with CLOD_WITH_VIRTUAL_SHADOWS) and the transparency contract (ORGTransparency::Contract, with
# CLOD_WITH_TRANSPARENCY), which a host provides as targets; a host
# turns it on with CLOD_BUILD_RUNTIME and links it. Everything it asks of the host goes through CLodHostServices, installed at
# run time (ORGClusterLOD/Runtime/CLodHost.h); it needs no host symbols at link time.
option(CLOD_BUILD_RUNTIME "Build the CLod runtime library (needs the host's OpenRenderGraph, BasicRHI, ORGModuleServices and, for the optional parts, VSM and transparency targets)" OFF)
# Also builds CLodRuntimeCoreCheck: the runtime with both optional parts off, linked against neither module, so that a part's
# code that leaks into the core fails to compile. Not linked by anything.
option(CLOD_BUILD_RUNTIME_CORE_CHECK "Also build the runtime without its optional parts, as a check" OFF)

# clod_add_runtime(<target> <with virtual shadows> <with transparency>)
function(clod_add_runtime target withVirtualShadows withTransparency)
    set(_sources ${CLOD_RUNTIME_SOURCES})
    set(_parts)
    if(withVirtualShadows)
        list(APPEND _sources ${CLOD_RUNTIME_VIRTUAL_SHADOW_SOURCES})
        list(APPEND _parts ORGVirtualShadows::Core)
    endif()
    if(withTransparency)
        list(APPEND _sources ${CLOD_RUNTIME_TRANSPARENCY_SOURCES})
        list(APPEND _parts ORGTransparency::Contract)
    endif()
    add_library(${target} STATIC ${_sources})
    clod_core_configure(${target})
    target_include_directories(${target} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/Runtime"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    # ORGClusterLOD/Runtime/CLodFeatures.h: what was built, for the runtime and everything that includes its headers.
    target_compile_definitions(${target} PUBLIC
        CLOD_WITH_VIRTUAL_SHADOWS=$<BOOL:${withVirtualShadows}>
        CLOD_WITH_TRANSPARENCY=$<BOOL:${withTransparency}>)
    target_link_libraries(${target}
        PUBLIC
            CLodCacheFormat
            OpenRenderGraph::OpenRenderGraph
            BasicRHI::BasicRHI
            ORGModuleServices::ORGModuleServices
            ${_parts}
            BasicTelemetry::Core
            ${CLOD_SPDLOG_TARGET}
            Microsoft::DirectX-Headers
            nlohmann_json::nlohmann_json
        PRIVATE
            Boost::container_hash
            TBB::tbb
            Tracy::TracyClient
    )
    if(CLOD_TBB_LINK_LIBRARY)
        target_link_libraries(${target} PUBLIC "${CLOD_TBB_LINK_LIBRARY}")
    endif()
endfunction()

if(CLOD_BUILD_RUNTIME)
    clod_add_runtime(CLodRuntime ${CLOD_WITH_VIRTUAL_SHADOWS} ${CLOD_WITH_TRANSPARENCY})
    add_library(ORGClusterLOD::Runtime ALIAS CLodRuntime)
    if(CLOD_BUILD_RUNTIME_CORE_CHECK)
        clod_add_runtime(CLodRuntimeCoreCheck OFF OFF)
        set_target_properties(CLodRuntimeCoreCheck PROPERTIES EXCLUDE_FROM_ALL ON)
    endif()
endif()

# clod_stage_module_shaders(<target> <stage dir>): stages the runtime's shaders into <stage dir> before <target> builds. Only with the
# runtime, whose dependency ORGModuleServices has the staging code; the libraries above build without it.
if(CLOD_BUILD_RUNTIME)
    if(NOT ORG_MODULE_SERVICES_CMAKE_DIR)
        message(FATAL_ERROR "ORGClusterLOD's runtime (CLOD_BUILD_RUNTIME) needs ORGModuleServices: add it to the build before ORGClusterLOD.")
    endif()
    include("${ORG_MODULE_SERVICES_CMAKE_DIR}/OrgModule.cmake")
    org_module_shader_files(CLod "" ${CLOD_SHADER_FILES})
    org_module_shader_files(CLod "include" ${CLOD_SHADER_INCLUDE_FILES})
    org_module_shader_files(CLod "include/generated" ${CLOD_SHADER_GENERATED_INCLUDE_FILES})
    org_module_shader_files(CLod "CLod/RootConstants" ${CLOD_SHADER_ROOT_CONSTANT_HEADERS})
    org_module_shader_files(CLod "CLod" ${CLOD_SHADER_PAGE_FORMAT_HEADER})

    function(clod_stage_module_shaders target stage_dir)
        org_module_stage_shaders(CLod "${target}" "${stage_dir}")
    endfunction()
endif()

# The page format's generated files are checked in, so building CLod needs no generator. After editing format/clod_page.format.jsonc,
# build CLodFormatRegenerate; the test CLodFormatGen fails while they do not match it.
if(ORGCLUSTERLOD_BUILD_TOOLS OR ORGCLUSTERLOD_BUILD_TESTS)
    add_executable(CLodFormatGen tools/CLodFormatGen/main.cpp)
    target_compile_features(CLodFormatGen PRIVATE cxx_std_20)
    target_link_libraries(CLodFormatGen PRIVATE nlohmann_json::nlohmann_json)
    add_custom_target(CLodFormatRegenerate COMMAND CLodFormatGen "${CMAKE_CURRENT_SOURCE_DIR}" VERBATIM)
endif()
if(ORGCLUSTERLOD_BUILD_TESTS)
    add_test(NAME CLodFormatGen COMMAND CLodFormatGen "${CMAKE_CURRENT_SOURCE_DIR}" --check)
endif()

# The boundary: every file the libraries and CLodEval compile, and every header they include from this tree, stays in this
# tree; an include that resolves into a host's tree fails (cmake/CLodModuleBoundaryAudit.cmake).
if(ORGCLUSTERLOD_BUILD_TESTS)
    add_test(NAME CLodModuleBoundaryAudit
        COMMAND "${CMAKE_COMMAND}"
            "-DCLOD_MODULE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/CLodModuleBoundaryAudit.cmake")
    # A part is read only through shaders/include/clodPartAccess.hlsli. A host runs the same script on its own shaders.
    add_test(NAME CLodPartAccessAudit
        COMMAND "${CMAKE_COMMAND}"
            "-DCLOD_SHADER_ROOTS=${CMAKE_CURRENT_SOURCE_DIR}/shaders"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/CLodPartAccessAudit.cmake")
endif()
