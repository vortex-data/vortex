# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

find_package(cudf CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(vortex_cudf_static STATIC src/cudf.cpp)
set_target_properties(vortex_cudf_static PROPERTIES
    OUTPUT_NAME vortex_cudf POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
target_link_libraries(vortex_cudf_static PUBLIC Vortex::cpp_static)
add_library(Vortex::cudf_static ALIAS vortex_cudf_static)

add_library(vortex_cudf_shared SHARED src/cudf.cpp)
set_target_properties(vortex_cudf_shared PROPERTIES
    OUTPUT_NAME vortex_cudf CXX_VISIBILITY_PRESET default)
target_link_libraries(vortex_cudf_shared PUBLIC Vortex::cpp_shared)
add_library(Vortex::cudf_shared ALIAS vortex_cudf_shared)

if(BUILD_SHARED_LIBS)
    set_target_properties(vortex_cudf_static PROPERTIES EXCLUDE_FROM_ALL TRUE)
    add_library(Vortex::cudf ALIAS vortex_cudf_shared)
else()
    set_target_properties(vortex_cudf_shared PROPERTIES EXCLUDE_FROM_ALL TRUE)
    add_library(Vortex::cudf ALIAS vortex_cudf_static)
endif()

foreach(_target IN ITEMS vortex_cudf_static vortex_cudf_shared)
    set_target_properties(${_target} PROPERTIES VISIBILITY_INLINES_HIDDEN ON)
    target_compile_features(${_target} PUBLIC cxx_std_20)
    target_include_directories(${_target} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(${_target} PUBLIC cudf::cudf PRIVATE CUDA::cudart CUDA::cuda_driver Threads::Threads)
    target_compile_options(${_target} PRIVATE -Wall -Wextra -Wpedantic)
    if(VORTEX_WARNINGS_AS_ERRORS)
        target_compile_options(${_target} PRIVATE -Werror)
    endif()
endforeach()

if(VORTEX_BUILD_TESTS)
    add_executable(vortex_cudf_test tests/test_cudf.cpp)
    target_link_libraries(vortex_cudf_test PRIVATE
        Vortex::cudf Catch2::Catch2WithMain nanoarrow::nanoarrow CUDA::cudart)
    target_include_directories(vortex_cudf_test PRIVATE ../tests)
    get_filename_component(_mixed_fixture
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../vortex-ffi/test/data/mixed-dictionary-struct.vortex" REALPATH)
    get_filename_component(_mixed_strings_fixture
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../vortex-ffi/test/data/mixed-dictionary-strings-struct.vortex" REALPATH)
    get_filename_component(_nullable_root_fixture
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../vortex-ffi/test/data/nullable-root.vortex" REALPATH)
    get_filename_component(_union_root_fixture
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../vortex-ffi/test/data/union-root.vortex" REALPATH)
    get_filename_component(_variant_root_fixture
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../vortex-ffi/test/data/variant-root.vortex" REALPATH)
    get_filename_component(_decimal_i128_fixture
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../vortex-ffi/test/data/decimal-i128.vortex" REALPATH)
    target_compile_definitions(vortex_cudf_test PRIVATE
        VORTEX_CUDF_MIXED_FIXTURE="${_mixed_fixture}"
        VORTEX_CUDF_MIXED_STRINGS_FIXTURE="${_mixed_strings_fixture}"
        VORTEX_CUDF_NULLABLE_ROOT_FIXTURE="${_nullable_root_fixture}"
        VORTEX_CUDF_UNION_ROOT_FIXTURE="${_union_root_fixture}"
        VORTEX_CUDF_VARIANT_ROOT_FIXTURE="${_variant_root_fixture}"
        VORTEX_CUDF_DECIMAL_I128_FIXTURE="${_decimal_i128_fixture}")
    # Listing the tests loads the GPU driver library, which may be absent on build hosts.
    catch_discover_tests(vortex_cudf_test TEST_SPEC "[gpu]" TEST_PREFIX "cuDF: "
        DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu)
    catch_discover_tests(vortex_cudf_test TEST_SPEC "~[gpu]" TEST_PREFIX "cuDF: "
        DISCOVERY_MODE PRE_TEST PROPERTIES LABELS cpu)
endif()
