# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

FetchContent_Declare(
    Catch
    SYSTEM
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.8.1)
FetchContent_MakeAvailable(Catch)
# By path: Catch2 exports its module directory only to the directory that
# populated it, which may be a parent that fetched Catch2 first.
include("${catch_SOURCE_DIR}/extras/Catch.cmake")

# Catch2's headers and library must agree on standard-dependent features.
target_compile_features(Catch2 PRIVATE cxx_std_20)
# https://github.com/catchorg/Catch2/issues/1833
target_compile_definitions(Catch2 PRIVATE CATCH_CONFIG_NO_POSIX_SIGNALS)

file(GLOB _vortex_ffi_test_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
# arrow_guard_members.cpp defines the Arrow C structs with extra members. Every
# definition of a class in one program must be identical, and the other sources
# see the plain structs, so this file gets an executable of its own.
set(_vortex_ffi_arrow_members_source "${CMAKE_CURRENT_SOURCE_DIR}/arrow_guard_members.cpp")
list(REMOVE_ITEM _vortex_ffi_test_sources "${_vortex_ffi_arrow_members_source}")

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-Wc2y-extensions VORTEX_HAS_WC2Y_EXTENSIONS)

function(_vortex_ffi_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 _test "" "" "SOURCES;PROPERTIES")
    add_executable(${name} ${_test_SOURCES})
    target_compile_features(${name} PRIVATE cxx_std_20)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
    if(VORTEX_HAS_WC2Y_EXTENSIONS)
        target_compile_options(${name} PRIVATE -Wno-c2y-extensions)
    endif()
    if(VORTEX_WARNINGS_AS_ERRORS)
        target_compile_options(${name} PRIVATE -Werror)
    endif()
    target_link_libraries(${name} PRIVATE Vortex::ffi Catch2::Catch2WithMain)
    catch_discover_tests(${name} PROPERTIES ${_test_PROPERTIES})
endfunction()

_vortex_ffi_add_test(vortex_ffi_test SOURCES ${_vortex_ffi_test_sources})
target_link_libraries(vortex_ffi_test PRIVATE nanoarrow::nanoarrow)
_vortex_ffi_add_test(vortex_ffi_arrow_members_test SOURCES "${_vortex_ffi_arrow_members_source}")
