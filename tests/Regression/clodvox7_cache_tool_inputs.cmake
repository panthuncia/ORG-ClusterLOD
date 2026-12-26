# Review 2026-12-26, round 7, clodvox-A1: CLodCacheTool builds with default settings and exits 0 when an option is mistyped, an input is missing or its
# settings do not load. Run with cmake -DTOOL=<CLodCacheTool.exe> -DASSET=<small .glb> -DWORK=<scratch directory> -P. Builds on the CPU only.
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
file(WRITE "${WORK}/settings.json" "{ \"assets\": {} }\n")
file(WRITE "${WORK}/broken.json" "{ \"assets\": \n")

function(run_tool settings out)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E env "SARP_ASSET_SETTINGS_CONFIG=${WORK}/${settings}"
      "${TOOL}" "--cache-root=${WORK}/cache" --no-textures ${ARGN} "${ASSET}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output TIMEOUT 20)
  file(APPEND "${WORK}/log.txt" "== ${ARGN} (${settings}): ${result}\n${output}\n")
  set(${out} "${result}" PARENT_SCOPE)
endfunction()

run_tool(settings.json control --clod-voxel-grid=32)
if(NOT control EQUAL 0)
  message(FATAL_ERROR "CONTROL FAILED: expected a correct call to exit 0, got ${control}; see ${WORK}/log.txt")
endif()
message(STATUS "CONTROL ok")

run_tool(settings.json mistyped --clod-voxl-grid=32)
run_tool(settings.json removed --clod-voxel-pruning=1)
run_tool(settings.json missing "${WORK}/missing.glb")
run_tool(settings.json overrides "--asset-overrides=${WORK}/broken.json")
run_tool(broken.json settings)
set(wrong "")
foreach(case mistyped removed missing overrides settings)
  # 1 is the tool's own exit code; a crash or a timeout is not the answer looked for.
  if(NOT ${case} STREQUAL "1")
    list(APPEND wrong "${case}: ${${case}}")
  endif()
endforeach()
if(wrong)
  message(FATAL_ERROR "BUG clodvox-A1: expected exit code 1 for each bad input, got ${wrong}")
endif()
file(REMOVE_RECURSE "${WORK}")
