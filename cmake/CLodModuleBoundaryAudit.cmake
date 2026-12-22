# Fails if the CLod module reaches into a host. Run as: cmake -DCLOD_MODULE_ROOT=<this repository's root> -P <this file>.
#
# Every C++ file under include/, src/, tests/ and tools/ may include its own tree's headers and outside libraries (the standard
# library, meshoptimizer, oneTBB, spdlog, Tracy, BasicTelemetry, ...). It may not include a host's headers: a name under
# BasicRenderer/ or a path that climbs out of this tree. What CLod needs from a host it asks through ORGClusterLOD/CLodBuildHost.h.
#
# Every shader under shaders/ includes only a file beside it, its own tree through the CLodShaders/ prefix, the host
# interfaces it declares (CLodHost/clod_*.hlsli) or the transparency module declares (OitHost/oit_*.hlsli), and the libraries it
# draws on through their prefixes (ORGModuleServices/, VsmShaders/, OitShaders/). A bare path such as include/x.hlsli would
# resolve in the host's shader tree.
#
# No public header (include/ORGClusterLOD/) names a host's terrain or one of a host's material bins: what a host does with its terrain
# reaches CLod only through the host interfaces (clod.material.*), and a material bin is the host's key, which CLod carries as
# a number (ClodHostMaterialBin).
if(NOT CLOD_MODULE_ROOT)
    message(FATAL_ERROR "CLOD_MODULE_ROOT is not set")
endif()
get_filename_component(_root "${CLOD_MODULE_ROOT}" ABSOLUTE)

set(_globs)
foreach(_dir include src tests tools)
    foreach(_ext h hpp cpp inl)
        list(APPEND _globs "${_root}/${_dir}/*.${_ext}")
    endforeach()
endforeach()
file(GLOB_RECURSE _files ${_globs})

set(_violations "")
foreach(_file IN LISTS _files)
    get_filename_component(_dir "${_file}" DIRECTORY)
    file(STRINGS "${_file}" _includes REGEX "^[ \t]*#[ \t]*include[ \t]*[<\"]")
    foreach(_line IN LISTS _includes)
        if(NOT _line MATCHES "^[ \t]*#[ \t]*include[ \t]*[<\"]([^>\"]+)[>\"]")
            continue()
        endif()
        set(_name "${CMAKE_MATCH_1}")
        set(_bad FALSE)
        if(_name MATCHES "^(BasicRenderer|basicrenderer)/")
            set(_bad TRUE)
        elseif(_name MATCHES "\.\./")
            get_filename_component(_resolved "${_dir}/${_name}" ABSOLUTE)
            file(RELATIVE_PATH _rel "${_root}" "${_resolved}")
            if(_rel MATCHES "^\.\./" OR IS_ABSOLUTE "${_rel}")
                set(_bad TRUE)
            endif()
        endif()
        if(_bad)
            file(RELATIVE_PATH _fileRel "${_root}" "${_file}")
            string(APPEND _violations "  ${_fileRel}: ${_line}\n")
        endif()
    endforeach()
endforeach()

file(GLOB_RECURSE _shaders "${_root}/shaders/*.hlsl" "${_root}/shaders/*.hlsli")
foreach(_file IN LISTS _shaders)
    get_filename_component(_dir "${_file}" DIRECTORY)
    file(STRINGS "${_file}" _includes REGEX "^[ 	]*#[ 	]*include[ 	]*[<\"]")
    foreach(_line IN LISTS _includes)
        if(NOT _line MATCHES "^[ 	]*#[ 	]*include[ 	]*[<\"]([^>\"]+)[>\"]")
            continue()
        endif()
        set(_name "${CMAKE_MATCH_1}")
        if(_name MATCHES "^(CLodShaders|ORGModuleServices|VsmShaders|OitShaders)/" OR _name MATCHES "^(CLodHost/clod|OitHost/oit)_")
            continue()
        endif()
        if(NOT _name MATCHES "/" AND EXISTS "${_dir}/${_name}")
            continue()
        endif()
        file(RELATIVE_PATH _fileRel "${_root}" "${_file}")
        string(APPEND _violations "  ${_fileRel}: ${_line}
")
    endforeach()
endforeach()
list(LENGTH _shaders _shaderCount)

list(LENGTH _files _count)
if(_violations)
    message(FATAL_ERROR "The CLod module includes a host's headers:\n${_violations}")
endif()

file(GLOB_RECURSE _public "${_root}/include/ORGClusterLOD/*.h")
set(_names "")
foreach(_file IN LISTS _public)
    file(STRINGS "${_file}" _lines REGEX "[Tt][Ee][Rr][Rr][Aa][Ii][Nn]|MaterialBinKeys|kMaterial[A-Za-z]*Bin|MATERIAL_BIN")
    foreach(_line IN LISTS _lines)
        file(RELATIVE_PATH _fileRel "${_root}" "${_file}")
        string(APPEND _names "  ${_fileRel}: ${_line}\n")
    endforeach()
endforeach()
list(LENGTH _public _publicCount)
if(_names)
    message(FATAL_ERROR "A CLod public header names a host's terrain or material bin:\n${_names}")
endif()
message(STATUS "CLod module boundary: ${_count} C++ files and ${_shaderCount} shaders checked, no host includes; ${_publicCount} public headers name no host terrain or bin")
