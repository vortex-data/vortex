// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <nanoarrow/common/inline_types.h>
#include <nanoarrow/hpp/unique.hpp>
#include <catch2/catch_test_macros.hpp>
#include <array>
#include <string_view>

using FFI_ArrowArrayStream = ArrowArrayStream;
using FFI_ArrowArray = ArrowArray;
using FFI_ArrowSchema = ArrowSchema;
#define USE_OWN_ARROW 1
#include <vortex.h>

#include "common.h"

using namespace std::string_view_literals;
using nanoarrow::UniqueArray;
using nanoarrow::UniqueSchema;

constexpr std::array NAMES = {"Alice"sv, "Bob"sv, "Charlie"sv};

// TODO(myrrc): can't create a utf8 from FFI yet
[[nodiscard]] const vx_array *names(const vx_session *session) {
    UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRING) == NANOARROW_OK);

    UniqueArray arrow;
    REQUIRE(ArrowArrayInitFromSchema(arrow.get(), schema.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(arrow.get()) == NANOARROW_OK);
    for (const std::string_view name : NAMES) {
        const ArrowStringView view {name.data(), static_cast<int64_t>(name.size())};
        REQUIRE(ArrowArrayAppendString(arrow.get(), view) == NANOARROW_OK);
    }
    REQUIRE(ArrowArrayFinishBuildingDefault(arrow.get(), nullptr) == NANOARROW_OK);

    vx_error *error = nullptr;
    const vx_array *array = vx_array_from_arrow(session, arrow.get(), schema.get(), false, &error);
    require_no_error(error);
    return array;
}

void check_like(std::string_view pattern,
                bool negated,
                bool case_insensitive,
                std::array<bool, NAMES.size()> expected) {
    vx_session *session = vx_session_new();
    const vx_array *array = names_array(session);
    vx_expression *root = vx_expression_root();

    vx_error *error = nullptr;
    vx_scalar *scalar = vx_scalar_new_utf8(vx_view {pattern.data(), pattern.size()}, false, &error);
    require_no_error(error);
    vx_expression *literal = vx_expression_literal(scalar, &error);
    require_no_error(error);
    vx_expression *like = vx_expression_like(root, literal, negated, case_insensitive);
    REQUIRE(like != nullptr);
    const vx_array *applied = vx_array_apply(array, like, &error);
    require_no_error(error);
    defer {
        vx_array_free(applied);
        vx_expression_free(like);
        vx_expression_free(literal);
        vx_scalar_free(scalar);
        vx_expression_free(root);
        vx_array_free(array);
        vx_session_free(session);
    };

    REQUIRE(vx_array_len(applied) == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        const vx_scalar *value = vx_array_get_scalar(session, applied, i, &error);
        require_no_error(error);
        const bool matches = vx_scalar_get_bool(value);
        vx_scalar_free(value);
        REQUIRE(matches == expected[i]);
    }
}

TEST_CASE("LIKE", "[expression]") {
    check_like("A%"sv, false, false, {true, false, false});
    check_like("Bob"sv, true, false, {true, false, true});
    check_like("_OB"sv, false, true, {false, true, false});
}
