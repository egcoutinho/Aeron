# Makes a game executable run with UTF-8 as its process code page (Windows 10
# 1903 and later; older Windows ignores it). The C library's fopen, remove and
# the other narrow-character calls then take UTF-8 paths, like SDL already does.
# The setting belongs to the executable's manifest, so each game calls this
# once on its executable target. It does nothing outside Windows.
#
# On MinGW the RC language must be enabled first (the games already do it for
# their icon and version resource).
function(aeron_enable_utf8_manifest target)
    if(NOT WIN32)
        return()
    endif()
    # A function body sees its caller's variables, so find the file from here.
    set(manifest "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/windows/aeron_utf8.manifest")
    if(MSVC)
        # CMake merges a .manifest listed among the sources.
        target_sources(${target} PRIVATE "${manifest}")
        return()
    endif()
    get_property(languages GLOBAL PROPERTY ENABLED_LANGUAGES)
    if(NOT "RC" IN_LIST languages)
        message(FATAL_ERROR
            "aeron_enable_utf8_manifest(${target}): call enable_language(RC) first.")
    endif()
    # Resource type 24 (RT_MANIFEST), id 1 (the executable's own manifest).
    file(TO_CMAKE_PATH "${manifest}" manifest)
    set(resource "${CMAKE_CURRENT_BINARY_DIR}/${target}_utf8_manifest.rc")
    file(GENERATE OUTPUT "${resource}" CONTENT "1 24 \"${manifest}\"\n")
    target_sources(${target} PRIVATE "${resource}")
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS "${manifest}")
endfunction()
