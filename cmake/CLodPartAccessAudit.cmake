# Fails if a shader names the buffers that say where a part's pages are instead of asking shaders/include/clodPartAccess.hlsli or
# clodPartPages.hlsli (docs/glossary.md), or if a shader after culling looks a part up by its draw or number: it finds everything by the page the
# cluster is in (clodPageAccess.hlsli).
# Run as: cmake "-DCLOD_SHADER_ROOTS=<folder>;<folder>..." -P <this file>. A host passes its own shader folders too.
if(NOT CLOD_SHADER_ROOTS)
    message(FATAL_ERROR "CLOD_SHADER_ROOTS is not set")
endif()

set(_tables MeshMetadata RootPages StreamingRuntimeState)
list(JOIN _tables "|" _names)

# Lookups of a part's record or pages by its number, and who may make them.
set(_lookups "CLodLoad(MeshMetadata|DrawMeshMetadata)" CLodFindPage "ClodLoadMeshMetadataIndex(ForDraw)?")
list(JOIN _lookups "|" _lookups)
set(_lookupFiles
    clodPartAccess clodScene clodDrawMesh # the lookups themselves
    clodPageWalk clodClusterCull computeCulling workGraphCulling # culling starts at a draw's part
    rayTracedVisibility) # one read of the draw's part record
list(JOIN _lookupFiles "|" _lookupFiles)

set(_violations "")
set(_lookupViolations "")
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
        if(NOT _file MATCHES "/(${_lookupFiles})\\.(hlsl|hlsli|brsl)$")
            file(STRINGS "${_file}" _lines REGEX "(${_lookups}) *\\(")
            foreach(_line IN LISTS _lines)
                string(REGEX REPLACE "//.*$" "" _code "${_line}")
                if(_code MATCHES "(^|[^A-Za-z0-9_])(${_lookups}) *\\(")
                    string(APPEND _lookupViolations "  ${_file}: ${_line}\n")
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
    message(FATAL_ERROR "These shaders name a part's buffers directly. Use clodPartAccess.hlsli:\n${_violations}")
endif()
if(_lookupViolations)
    message(FATAL_ERROR "These shaders look a cluster's part up by its number. Use its page (clodPageAccess.hlsli):\n${_lookupViolations}")
endif()
message(STATUS "CLodPartAccessAudit: ${_count} shaders, none names a part's buffers directly")
