# CLodEval: CPU-only measurement of CLod hierarchies. It links the cache format and never the
# renderer or generator, so metric edits rebuild quickly and need no GPU. Builds run CLodCacheTool as
# a child process. See docs/clod-evaluation.md.

cmake_minimum_required(VERSION 3.16)

find_package(lz4 CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED CONFIG)

# The git checkout reported as provenance, and the folder the executable goes to (beside CLodCacheTool, which it runs).
if(NOT CLOD_EVAL_PROVENANCE_DIR)
    set(CLOD_EVAL_PROVENANCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
endif()
if(NOT CLOD_EVAL_RUNTIME_DIR)
    set(CLOD_EVAL_RUNTIME_DIR "${CMAKE_BINARY_DIR}")
endif()

# The environment variables through which the host's tools (CLodCacheTool, CLodCapture) take their cache root and asset settings.
if(NOT CLOD_EVAL_CACHE_ROOT_VARIABLE)
    set(CLOD_EVAL_CACHE_ROOT_VARIABLE "ORGCLOD_CACHE_ROOT")
endif()
if(NOT CLOD_EVAL_ASSET_SETTINGS_VARIABLE)
    set(CLOD_EVAL_ASSET_SETTINGS_VARIABLE "ORGCLOD_ASSET_SETTINGS")
endif()

add_library(CLodEvalCore STATIC
    "src/Analyzers/Analyzers.cpp"
    "src/Analyzers/Analyzers.h"
    "src/Analyzers/AppearanceAnalyzers.cpp"
    "src/Analyzers/GeometryAnalyzers.cpp"
    "src/Analyzers/HierarchyAnalyzers.cpp"
    "src/Analyzers/MemoryAnalyzers.cpp"
    "src/Analyzers/NormalAnalyzers.cpp"
    "src/Analyzers/SpecularAnalyzers.cpp"
    "src/Analyzers/TexcoordAnalyzers.cpp"
    "src/Analyzers/TextureAnalyzers.cpp"
    "src/Analyzers/VoxelFidelity.cpp"
    "src/Analyzers/VoxelFidelity.h"
    "src/Capture.cpp"
    "src/Capture.h"
    "src/Core/Analyzer.h"
    "src/Core/Appearance.cpp"
    "src/Core/Appearance.h"
    "src/Core/CachedMesh.cpp"
    "src/Core/CachedMesh.h"
    "src/Core/ErrorChannels.cpp"
    "src/Core/ErrorChannels.h"
    "src/Core/HostPaths.cpp"
    "src/Core/HostPaths.h"
    "src/Core/Image.cpp"
    "src/Core/Image.h"
    "src/Core/MergeHierarchy.cpp"
    "src/Core/RayCuts.cpp"
    "src/Core/RayCuts.h"
    "${CMAKE_CURRENT_LIST_DIR}/../../src/Runtime/VirtualGeometry/GeometryStorage/CLodCutGroups.cpp"
    "src/Core/ViewCost.cpp"
    "src/Core/VoxelFill.cpp"
    "src/Core/TreeLevels.cpp"
    "src/Core/TreeLevels.h"
    "src/Core/VoxelLimits.cpp"
    "src/Core/VoxelLimits.h"
    "src/Core/MergeHierarchy.h"
    "src/Core/Metrics.cpp"
    "src/Core/Metrics.h"
    "src/Core/PartDigest.cpp"
    "src/Core/PartDigest.h"
    "src/Core/PartsCensus.cpp"
    "src/Core/PartsCensus.h"
    "src/Core/Process.cpp"
    "src/Core/Process.h"
    "src/Core/Results.cpp"
    "src/Core/Results.h"
    "src/Core/SharingCensus.cpp"
    "src/Core/SharingCensus.h"
    "src/Core/SourceTextures.cpp"
    "src/Core/SourceTextures.h"
    "src/Core/TriangleGrid.cpp"
    "src/Core/TriangleGrid.h"
    "src/Suite.cpp"
    "src/Transition.cpp"
    "src/Transition.h"
    "src/Suite.h"
)
target_include_directories(CLodEvalCore
    PUBLIC "${CMAKE_CURRENT_LIST_DIR}/src"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../src" "${CMAKE_CURRENT_LIST_DIR}/../../src/Runtime"
    PRIVATE "${CMAKE_CURRENT_LIST_DIR}/third_party")  # stb_image (PNG and JPEG sources)
target_link_libraries(CLodEvalCore
    PUBLIC
        CLodCacheFormat
        nlohmann_json::nlohmann_json
    PRIVATE
        lz4::lz4
        TBB::tbb
)
target_compile_definitions(CLodEvalCore PRIVATE
    CLOD_EVAL_SOURCE_DIR="${CLOD_EVAL_PROVENANCE_DIR}"
    CLOD_EVAL_CACHE_ROOT_VARIABLE="${CLOD_EVAL_CACHE_ROOT_VARIABLE}"
    CLOD_EVAL_ASSET_SETTINGS_VARIABLE="${CLOD_EVAL_ASSET_SETTINGS_VARIABLE}"
)

add_executable(CLodEval "src/main.cpp")
target_link_libraries(CLodEval PRIVATE CLodEvalCore)
# Beside CLodCacheTool and CLodCapture, which it finds by looking next to itself, and not in a per-config subdirectory.
set_target_properties(CLodEval PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CLOD_EVAL_RUNTIME_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CLOD_EVAL_RUNTIME_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CLOD_EVAL_RUNTIME_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CLOD_EVAL_RUNTIME_DIR}"
)

foreach(_clod_eval_target CLodEvalCore CLodEval)
    set_target_properties(${_clod_eval_target} PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
    target_compile_definitions(${_clod_eval_target} PRIVATE NOMINMAX _UNICODE UNICODE)
    if(MSVC)
        target_compile_options(${_clod_eval_target} PRIVATE /Zc:preprocessor /EHsc /bigobj)
    endif()
endforeach()
