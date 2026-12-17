// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

// vortex.h included before another Arrow C data interface definition (nanoarrow's): nanoarrow
// skips its guarded copy, so vortex.h must also provide the ARROW_FLAG_* macros the spec places
// inside the same guard.
#include <vortex.h>
#include <nanoarrow/common/inline_types.h>

#include <catch2/catch_test_macros.hpp>

TEST_CASE("vortex.h before nanoarrow provides the Arrow flags", "[arrow_guard]") {
    ArrowSchema schema {};
    schema.flags = ARROW_FLAG_NULLABLE | ARROW_FLAG_DICTIONARY_ORDERED | ARROW_FLAG_MAP_KEYS_SORTED;
    REQUIRE(schema.flags == 7);
    ArrowArrayStream stream {};
    REQUIRE(stream.release == nullptr);
}
