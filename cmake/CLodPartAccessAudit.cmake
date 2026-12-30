# Fails if a shader reads a part's tables itself instead of through shaders/include/clodPartAccess.hlsli or clodPartPages.hlsli (docs/glossary.md),
# or if a shader after culling looks a cluster up through its group: it finds everything by the page the cluster is in (clodPageAccess.hlsli).
# Run as: cmake "-DCLOD_SHADER_ROOTS=<folder>;<folder>..." -P <this file>. A host passes its own shader folders too.
if(NOT CLOD_SHADER_ROOTS)
    message(FATAL_ERROR "CLOD_SHADER_ROOTS is not set")
endif()

set(_tables
    AssemblyBoneRemapIndices AssemblyInstances AssemblyPlacements AssemblyTransforms GroupPageMap Groups
    LevelInfos LinkTargets MeshMetadata NodeBoneIndices NodeSkinningInfos Nodes RootPages Segments StreamingNonResidentBits StreamingRuntimeState)
list(JOIN _tables "|" _names)

# Lookups through a group, segment, page map or metadata row, and who may still make them.
set(_groupLookups
    "CLodLoad(Group|NodeGroup|RefinedGroup|ClusterGroup|ClusterPart|Segment|NodeSegment|GroupSegment|PageMapEntry|MeshMetadata|DrawMeshMetadata)"
    CLodTryLoadVoxelPageForSegment CLodGroupIsResident CLodVisibleClusterGroupID "ClodLoadMeshMetadataIndex(ForDraw)?")
list(JOIN _groupLookups "|" _groupLookups)
set(_groupLookupFiles
    clodPartAccess clodScene clodDrawMesh visibleClusterPacking # the lookups themselves
    clodTraversal clodRayTracingGroups clodClusterCull computeCulling workGraphCulling clodVoxelRasterWork # traversal and culling, until stage 7
    clodSourceGroupValidation # compares both ways, until stage 7
    clodWalkCompare # names the part of what differs between the two walks, until stage 7b
    clodUsedPages # the touched groups' pages, until traversal marks pages in stage 7
    rayTracedVisibility) # one read of the draw's part record, which stage 7 keeps
list(JOIN _groupLookupFiles "|" _groupLookupFiles)

set(_violations "")
set(_groupViolations "")
set(_count 0)
foreach(_root IN LISTS CLOD_SHADER_ROOTS)
    if(NOT IS_DIRECTORY "${_root}")
        message(FATAL_ERROR "CLodPartAccessAudit: no folder ${_root}")
    endif()
    file(GLOB_RECURSE _files "${_root}/*.hlsl" "${_root}/*.hlsli" "${_root}/*.brsl")
    foreach(_file IN LISTS _files)
        math(EXPR _count "${_count} + 1")
        if(_file MATCHES "/(clodPartAccess|clodPartPages)\\.hlsli$")
            continue()
        endif()
        if(NOT _file MATCHES "/(${_groupLookupFiles})\\.(hlsl|hlsli|brsl)$")
            file(STRINGS "${_file}" _lines REGEX "(${_groupLookups}) *\\(")
            foreach(_line IN LISTS _lines)
                string(REGEX REPLACE "//.*$" "" _code "${_line}")
                if(_code MATCHES "(^|[^A-Za-z0-9_])(${_groupLookups}) *\\(")
                    string(APPEND _groupViolations "  ${_file}: ${_line}\n")
                endif()
            endforeach()
        endif()
        file(STRINGS "${_file}" _lines REGEX "CLod::(${_names})")
        foreach(_line IN LISTS _lines)
            string(REGEX REPLACE "//.*$" "" _code "${_line}")
            if(_code MATCHES "CLod::(${_names})([^A-Za-z0-9_]|$)")
                string(APPEND _violations "  ${_file}: ${_line}\n")
            endif()
        endforeach()
    endforeach()
endforeach()
if(_count EQUAL 0)
    message(FATAL_ERROR "CLodPartAccessAudit: no shaders under ${CLOD_SHADER_ROOTS}")
endif()
if(_violations)
    message(FATAL_ERROR "These shaders read a part's tables directly. Use clodPartAccess.hlsli:\n${_violations}")
endif()
if(_groupViolations)
    message(FATAL_ERROR "These shaders look a cluster up through its group. Use its page (clodPageAccess.hlsli):\n${_groupViolations}")
endif()
message(STATUS "CLodPartAccessAudit: ${_count} shaders, none reads a part's tables directly")
