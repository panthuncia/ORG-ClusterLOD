# ORGClusterLOD: cluster level-of-detail geometry for OpenRenderGraph hosts. This directory is the root of the
# ORG-ClusterLOD repository: it builds as a subdirectory of a host (BasicRenderer adds it) or on its own.
#
# What lives here so far is the part that needs no GPU, split so a tool can link only what it uses:
#
#   CLodCacheFormat  reads and writes .clodmeta/.clodbin and decodes their pages, and owns the cache root
#                    (CLod/CachePaths.h). No USD, no D3D12, no generator. CLodEval links this alone.
#   CLodBuildCore    the hierarchy generator and voxelizer, the mesh-ingest input (clod::MeshIngest), plus the cache store.
#   CLodEval         (tools/CLodEval) CPU-only measurement of CLod hierarchies.
#
# Public headers are include/CLod/. What the libraries ask of their host is CLod/CLodBuildHost.h (task runner, skeleton
# reference check); nothing here includes a host's headers (CLodModuleBoundaryAudit, below).
#
# A host may set, before adding this directory:
#   CLOD_CACHE_ROOT_ENVIRONMENT_VARIABLE  the variable that names the cache root (default CLOD_CACHE_ROOT)
#   CLOD_SPDLOG_TARGET                    the spdlog target to link (default spdlog::spdlog_header_only)
#   CLOD_TBB_LINK_LIBRARY                 an extra oneTBB import library to link with TBB::tbb's headers (optional)
#   CLOD_EVAL_PROVENANCE_DIR              the git checkout CLodEval reports as the build's provenance (default: this directory)
cmake_minimum_required(VERSION 3.21)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(ORGClusterLOD LANGUAGES C CXX)
    enable_testing()
    # Standalone, BasicTelemetry and meshoptimizer come from source trees (the repository's submodules by default); without a
    # meshoptimizer tree, from a package.
    set(ORGCLUSTERLOD_BASIC_TELEMETRY_DIR "${CMAKE_CURRENT_LIST_DIR}/external/BasicTelemetry" CACHE PATH "BasicTelemetry source tree")
    set(ORGCLUSTERLOD_MESHOPTIMIZER_DIR "${CMAKE_CURRENT_LIST_DIR}/external/meshoptimizer" CACHE PATH "meshoptimizer source tree")
    if(NOT TARGET BasicTelemetry::Core)
        add_subdirectory("${ORGCLUSTERLOD_BASIC_TELEMETRY_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/BasicTelemetry")
    endif()
    if(NOT TARGET meshoptimizer)
        if(EXISTS "${ORGCLUSTERLOD_MESHOPTIMIZER_DIR}/CMakeLists.txt")
            add_subdirectory("${ORGCLUSTERLOD_MESHOPTIMIZER_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/meshoptimizer")
        else()
            find_package(meshoptimizer CONFIG REQUIRED)
            add_library(meshoptimizer ALIAS meshoptimizer::meshoptimizer)
        endif()
    endif()
endif()

if(NOT DEFINED CLOD_CACHE_ROOT_ENVIRONMENT_VARIABLE)
    set(CLOD_CACHE_ROOT_ENVIRONMENT_VARIABLE "CLOD_CACHE_ROOT")
endif()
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
    include/CLod/CachePack.h
    include/CLod/CachePaths.h
    include/CLod/CLodCache.h
    include/CLod/CLodCacheIdentity.h
    include/CLod/CLodMeshAsset.h
    include/CLod/CLodOpacityMicromapCache.h
    include/CLod/CLodPageDecoder.h
    include/CLod/CLodSourceTypes.h
    include/CLod/CLodVertexFormat.h
    include/CLod/ClusterLODBuildTypes.h
    include/CLod/ClusterLODNormalSpread.h
    include/CLod/ClusterLODShaderTypes.h
    include/CLod/ClusterLODTextureColor.h
    include/CLod/ClusterLODTextureDecode.h
    include/CLod/ClusterLODUvRemap.h
    include/CLod/DefaultCLodSettings.h
    include/CLod/VoxelSurfaceTrace.h
    include/CLod/clodPageFormat.h
    include/ThirdParty/meshoptimizer/clusterlod.h
    src/Asset/CLodMeshAsset.cpp
    src/Cache/CachePack.cpp
    src/Cache/CachePaths.cpp
    src/Cache/CLodCache.cpp
    src/Cache/CLodOpacityMicromapCache.cpp
    src/Cache/CLodPageDecoder.cpp
    src/Build/ClusterLODTextureColor.cpp
    src/Build/ClusterLODTextureDecode.cpp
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
set_source_files_properties(src/Cache/CachePaths.cpp PROPERTIES
    COMPILE_DEFINITIONS "CLOD_CACHE_ROOT_ENV=\"${CLOD_CACHE_ROOT_ENVIRONMENT_VARIABLE}\"")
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
    include/CLod/CLodBuildHost.h
    include/CLod/CLodCacheStore.h
    include/CLod/CLodMeshIngest.h
    include/CLod/ClusterLODMergeHierarchy.h
    include/CLod/ClusterLODMergedMesh.h
    include/CLod/ClusterLODUtilities.h
    include/CLod/SGGX.h
    include/CLod/VoxelGroupBuilder.h
    src/Build/ClusterLODBuildState.h
    src/Build/ClusterLODErrorChannels.h
    src/Build/ClusterLODHierarchy.h
    src/Build/ClusterLODOptimalSimplify.h
    src/Build/ClusterLODPagePackingTelemetry.h
    src/Build/ClusterLODReplacementVertices.h
    src/Build/ClusterLODSimplifyValidation.h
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
    src/Build/ClusterLODAssembly.cpp
    src/Build/ClusterLODMergeHierarchy.cpp
    src/Merge/ClusterLODMergedMesh.cpp
    src/Build/ClusterLODClustering.cpp
    src/Build/ClusterLODErrorChannels.cpp
    src/Build/ClusterLODHierarchy.cpp
    src/Build/ClusterLODPagePacking.cpp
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

add_subdirectory(tools/CLodEval)

# The runtime's shaders are compiled at run time by the host, from a directory it chooses and registers as the "CLodShaders/"
# include prefix; every include of them is spelled through that prefix:
#   <dir>/CLod/RootConstants/   the pass constant headers the shaders share with the passes (include/CLod/RootConstants)
# The rest of the runtime's shaders still live in the host's shader tree (BasicRenderer: shaders/ClusterLOD, shaders/Include/clod)
# and move here next.
set(CLOD_SHADER_ROOT_CONSTANT_HEADERS
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodClearUintBufferRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodCompactionRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodCreateCommandRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodDeepVisibilityResolveRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodFetchRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodHistogramRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodPrefixOffsetsRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodPrefixScanRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodPureComputeCullingRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodRasterizationRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodRayTracingSetupRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesBuildRasterWorkRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesCreateDispatchArgsRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesDeepVisibilityRasterRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesDiceRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesPatchRasterRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesReplayMergeRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesResetRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesSeedRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodReyesSplitRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodStreamingFeedbackSortRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodVirtualShadowBlockExpandRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodVirtualShadowBuildArgsRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodVirtualShadowReportCompletionRootConstants.h"
    "${CMAKE_CURRENT_LIST_DIR}/include/CLod/RootConstants/clodWorkGraphRootConstants.h")
# Kept as a global property, because hosts call clod_stage_module_shaders from their own directories.
set_property(GLOBAL PROPERTY CLOD_SHADER_ROOT_CONSTANT_HEADERS ${CLOD_SHADER_ROOT_CONSTANT_HEADERS})

# clod_stage_module_shaders(<target> <stage dir>): stages the runtime's shaders into <stage dir> before <target> builds.
function(clod_stage_module_shaders target stage_dir)
    get_property(CLOD_SHADER_ROOT_CONSTANT_HEADERS GLOBAL PROPERTY CLOD_SHADER_ROOT_CONSTANT_HEADERS)
    string(MAKE_C_IDENTIFIER "${target}" _id)
    set(_stamp "${CMAKE_CURRENT_BINARY_DIR}/${_id}_CLodShaders.stamp")
    add_custom_command(
        OUTPUT "${_stamp}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${stage_dir}/CLod/RootConstants"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${CLOD_SHADER_ROOT_CONSTANT_HEADERS} "${stage_dir}/CLod/RootConstants"
        COMMAND "${CMAKE_COMMAND}" -E touch "${_stamp}"
        DEPENDS ${CLOD_SHADER_ROOT_CONSTANT_HEADERS}
        COMMENT "Staging the CLod runtime's shaders for ${target}"
        VERBATIM)
    add_custom_target(${_id}_CLodShaders DEPENDS "${_stamp}")
    add_dependencies(${target} ${_id}_CLodShaders)
endfunction()

# The boundary: every file the libraries and CLodEval compile, and every header they include from this tree, stays in this
# tree; an include that resolves into a host's tree fails (cmake/CLodModuleBoundaryAudit.cmake).
add_test(NAME CLodModuleBoundaryAudit
    COMMAND "${CMAKE_COMMAND}"
        "-DCLOD_MODULE_ROOT=${CMAKE_CURRENT_SOURCE_DIR}"
        -P "${CMAKE_CURRENT_LIST_DIR}/cmake/CLodModuleBoundaryAudit.cmake")
