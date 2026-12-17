// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// vortex.h included after a guarded Arrow C data interface definition whose structs add members
// (as DuckDB's do with Init()): the existing structs, members included, must be the FFI types.
// These structs differ from the plain ones the other tests see, so this file builds as its own
// executable (see CMakeLists.txt).
#include <cstdint>

#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE
#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE           2
#define ARROW_FLAG_MAP_KEYS_SORTED    4
struct ArrowSchema {
    const char *format;
    const char *name;
    const char *metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema **children;
    struct ArrowSchema *dictionary;
    void (*release)(struct ArrowSchema *);
    void *private_data;

    void Init() {
        *this = ArrowSchema {};
    }
};
struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void **buffers;
    struct ArrowArray **children;
    struct ArrowArray *dictionary;
    void (*release)(struct ArrowArray *);
    void *private_data;

    void Init() {
        *this = ArrowArray {};
    }
};
#endif

#include <vortex.h>

#include <catch2/catch_test_macros.hpp>
#include <type_traits>

static_assert(std::is_same_v<FFI_ArrowSchema, ArrowSchema>);
static_assert(std::is_same_v<FFI_ArrowArray, ArrowArray>);

TEST_CASE("vortex.h after member-adding Arrow definitions keeps them", "[arrow_guard]") {
    FFI_ArrowSchema schema {};
    schema.flags = ARROW_FLAG_NULLABLE;
    schema.Init();
    REQUIRE(schema.flags == 0);
    FFI_ArrowArray array {};
    array.length = 3;
    array.Init();
    REQUIRE(array.length == 0);
}
