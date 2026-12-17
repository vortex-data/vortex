// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// vortex.h included after another Arrow C data interface definition (nanoarrow's), without
// USE_OWN_ARROW: its guarded copy must be skipped and its typedefs must alias the existing structs.
#include <nanoarrow/common/inline_types.h>
#include <vortex.h>

#include <catch2/catch_test_macros.hpp>
#include <type_traits>

static_assert(std::is_same_v<FFI_ArrowSchema, ArrowSchema>);
static_assert(std::is_same_v<FFI_ArrowArray, ArrowArray>);
static_assert(std::is_same_v<FFI_ArrowArrayStream, ArrowArrayStream>);

TEST_CASE("vortex.h after nanoarrow keeps one Arrow definition", "[arrow_guard]") {
    ArrowSchema schema {};
    schema.flags = ARROW_FLAG_NULLABLE | ARROW_FLAG_DICTIONARY_ORDERED | ARROW_FLAG_MAP_KEYS_SORTED;
    FFI_ArrowSchema *as_ffi = &schema;
    REQUIRE(as_ffi->flags == 7);
}
