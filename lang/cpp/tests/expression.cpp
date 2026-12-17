// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <catch2/catch_test_macros.hpp>
#include <nanoarrow/nanoarrow.hpp>
#include <vector>

#include <vortex/array.hpp>
#include <vortex/error.hpp>
#include <vortex/expression.hpp>
#include <vortex/session.hpp>

using namespace vortex;

namespace {
using enum vortex::PType;

TEST_CASE("Expression copy", "[expr]") {
    Expression clone = expr::root();
    {
        Expression orig = expr::col("age");
        clone = orig;
    }
    Expression another = clone;
    clone = expr::root();
    Session session;
    const std::vector<uint8_t> ages = {10, 20, 30};
    Array input = make_struct({{"age", Array::primitive<uint8_t>(ages)}});
    auto values = input.apply(another).values<uint8_t>(session);
    REQUIRE(values.size() == ages.size());
    for (size_t i = 0; i < ages.size(); ++i) {
        REQUIRE(values.values()[i] == ages[i]);
    }
}

TEST_CASE("Select rejects invalid UTF-8 names", "[expr]") {
    const auto root = expr::root();
    const std::string invalid(1, static_cast<char>(0xFF));
    const std::vector<std::string> names {invalid};
    try {
        root.select(names);
        FAIL("Invalid UTF-8 names must throw");
    } catch (const VortexException &error) {
        CHECK(error.code() == ErrorCode::InvalidArgument);
        CHECK(std::string(error.what()).find("invalid select names") != std::string::npos);
    }
}

TEST_CASE("Apply root()", "[expr]") {
    Session session;
    std::vector<int32_t> data = {10, 20, 30, 40, 50};
    Array array = Array::primitive<int32_t>(data);

    Array applied = array.apply(expr::root());

    REQUIRE(applied.size() == data.size());
    REQUIRE(applied.is_primitive(I32));
    auto values = applied.values<int32_t>(session);
    REQUIRE(values.size() == data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        REQUIRE(values.values()[i] == data[i]);
    }
}

TEST_CASE("Apply projection", "[expr]") {
    Session session;
    std::vector<uint8_t> ages = {10, 20, 30};
    std::vector<uint16_t> heights = {150, 160, 170};

    Array struct_arr = make_struct({
        {"age", Array::primitive<uint8_t>(ages)},
        {"height", Array::primitive<uint16_t>(heights)},
    });

    Array projected = struct_arr.apply(expr::col("age"));
    REQUIRE(projected.size() == ages.size());
    REQUIRE(projected.is_primitive(U8));
    auto values = projected.values<uint8_t>(session);
    for (size_t i = 0; i < ages.size(); ++i) {
        REQUIRE(values.values()[i] == ages[i]);
    }
}

TEST_CASE("Apply arithmetic", "[expr]") {
    Session session;
    std::vector<int32_t> data = {1, 2, 3, 4, 5};
    Array array = Array::primitive<int32_t>(data);

    Expression e = expr::add(expr::root(), expr::lit<int32_t>(10));
    Array applied = array.apply(e);

    REQUIRE(applied.is_primitive(I32));
    auto values = applied.values<int32_t>(session);
    REQUIRE(values.size() == data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        REQUIRE(values.values()[i] == data[i] + 10);
    }
}

TEST_CASE("Operator overloading", "[expr]") {
    using namespace vortex::expr::ops;
    Session session;
    std::vector<uint32_t> data = {1, 2, 2, 7};
    Array array = Array::primitive<uint32_t>(data);

    Array applied = array.apply(expr::root() == expr::lit<uint32_t>(2));
    PrimitiveView<bool> view = applied.bools(session);
    REQUIRE(view.size() == data.size());
    BoolView values = view.values();
    REQUIRE_FALSE(values[0]);
    REQUIRE(values[1]);
    REQUIRE(values[2]);
    REQUIRE_FALSE(values[3]);
}

TEST_CASE("Apply is_not_null", "[expr]") {
    Session session;
    std::vector<int32_t> data = {1, 2, 3};
    const uint8_t validity_bits = 0b101;
    Array validity = Array::bool_array(BoolView {&validity_bits, data.size(), 0});
    Array array = Array::primitive<int32_t>(data, Validity::from_array(validity));
    auto applied = array.apply(expr::root().is_not_null());
    auto values = applied.bools(session);
    REQUIRE(values.values()[0]);
    REQUIRE_FALSE(values.values()[1]);
    REQUIRE(values.values()[2]);
    Expression child = expr::root();
    Expression moved = std::move(child);
    REQUIRE_THROWS_AS(expr::is_not_null(child), VortexException);
}

TEST_CASE("Apply SQL IN", "[expr]") {
    Session session;
    std::vector<int32_t> data = {1, 2, 3};
    Array array = Array::primitive<int32_t>(data);
    auto dtype = dtype::int32(dtype::Nullable);
    const auto match = scalar::of<int32_t>(2, true);
    const auto null = scalar::null(dtype);
    const std::vector<Scalar> elements = {match, null};
    Scalar list = scalar::list(dtype, elements);
    auto result = array.apply(expr::in_list(expr::root(), expr::lit(list)));
    REQUIRE(result.scalar_at(session, 0).is_null());
    REQUIRE(result.scalar_at(session, 1).get<bool>());
    REQUIRE(result.scalar_at(session, 2).is_null());

    const std::vector<Scalar> non_null_elements = {match};
    Scalar non_null_list = scalar::list(dtype, non_null_elements);
    auto non_null_result = array.apply(expr::in_list(expr::root(), expr::lit(non_null_list)));
    REQUIRE_FALSE(non_null_result.scalar_at(session, 0).get<bool>());
    REQUIRE(non_null_result.scalar_at(session, 1).get<bool>());
    REQUIRE_FALSE(non_null_result.scalar_at(session, 2).get<bool>());

    Expression needle = expr::root();
    Expression moved = std::move(needle);
    REQUIRE_THROWS_AS(expr::in_list(needle, expr::lit(non_null_list)), VortexException);
    REQUIRE_THROWS_AS(expr::in_list(expr::root(), expr::col("list")), VortexException);
    REQUIRE_THROWS_AS(expr::in_list(expr::root(), expr::lit<int32_t>(2)), VortexException);
    REQUIRE_THROWS_AS(scalar::list(dtype::utf8(), non_null_elements), VortexException);

    const Scalar empty_list = scalar::list(dtype, {});
    auto empty_result = array.apply(expr::in_list(expr::root(), expr::lit(empty_list)));
    REQUIRE_FALSE(empty_result.scalar_at(session, 0).get<bool>());
}

TEST_CASE("Apply error", "[expr]") {
    std::vector<uint8_t> data = {1, 2, 3};
    Array array = Array::primitive<uint8_t>(data);

    Expression bad = expr::add(expr::root(), expr::lit<int32_t>(1));
    REQUIRE_THROWS_AS(array.apply(bad), VortexException);
}

TEST_CASE("Empty conjunction", "[expr]") {
    REQUIRE_THROWS_AS(expr::and_all({}), VortexException);
    REQUIRE_THROWS_AS(expr::or_all({}), VortexException);
}

TEST_CASE("LIKE borrows inputs and preserves nullable literal matching", "[expr][like]") {
    Session session;
    nanoarrow::UniqueSchema schema;
    REQUIRE(ArrowSchemaInitFromType(schema.get(), NANOARROW_TYPE_STRING) == NANOARROW_OK);
    nanoarrow::UniqueArray input;
    REQUIRE(ArrowArrayInitFromSchema(input.get(), schema.get(), nullptr) == NANOARROW_OK);
    REQUIRE(ArrowArrayStartAppending(input.get()) == NANOARROW_OK);
    for (std::string_view value : {"a%", "A%", "abc", ""}) {
        REQUIRE(ArrowArrayAppendString(input.get(), {value.data(), static_cast<int64_t>(value.size())}) ==
                NANOARROW_OK);
    }
    REQUIRE(ArrowArrayAppendNull(input.get(), 1) == NANOARROW_OK);
    REQUIRE(ArrowArrayFinishBuildingDefault(input.get(), nullptr) == NANOARROW_OK);
    Array array = Array::from_arrow(session, input.get(), schema.get(), true);
    Expression filter = expr::root();
    {
        const auto child = expr::root();
        const auto pattern = expr::lit(scalar::of(std::string_view(R"(a\%%)")));
        filter = expr::like(child, pattern);
    }
    const Expression copy = filter;
    REQUIRE_NOTHROW(copy.validate_filter(dtype::utf8(true)));
    const auto result = array.apply(copy);
    REQUIRE(result.scalar_at(session, 0).get<bool>());
    for (size_t row = 1; row < 4; ++row) {
        REQUIRE_FALSE(result.scalar_at(session, row).get<bool>());
    }
    REQUIRE(result.scalar_at(session, 4).is_null());
    const auto null_pattern = expr::lit(scalar::null(dtype::utf8(true)));
    const auto null_result = array.apply(expr::like(expr::root(), null_pattern));
    for (size_t row = 0; row < 5; ++row) {
        REQUIRE(null_result.scalar_at(session, row).is_null());
    }
}

TEST_CASE("LIKE checks invalid handles and dtypes", "[expr][like]") {
    auto child = expr::root();
    const auto owner = std::move(child);
    const auto pattern = expr::lit(scalar::of(std::string_view("a%")));
    REQUIRE_THROWS_AS(expr::like(child, pattern), VortexException);
    auto moved_pattern = pattern;
    const auto pattern_owner = std::move(moved_pattern);
    REQUIRE_THROWS_AS(expr::like(owner, moved_pattern), VortexException);
    REQUIRE_THROWS_AS(expr::like(owner, pattern_owner).validate_filter(dtype::int32()), VortexException);
    const auto wrong_pattern = expr::like(owner, expr::lit<int32_t>(1));
    REQUIRE_THROWS_AS(wrong_pattern.validate_filter(dtype::utf8()), VortexException);
    const std::vector<int32_t> data {1, 2};
    REQUIRE_THROWS_AS(Array::primitive<int32_t>(data).apply(expr::like(owner, pattern)), VortexException);
}
} // namespace

TEST_CASE("Filter validation checks schema and boolean output without scanning", "[expr]") {
    const auto schema = dtype::struct_({{"age", dtype::int32(true)}, {"flag", dtype::boolean(true)}});
    const auto filter = expr::gte(expr::col("age"), expr::lit<int32_t>(18));
    REQUIRE_NOTHROW(filter.validate_filter(schema));
    REQUIRE_NOTHROW(expr::logical_not(filter).validate_filter(schema));
    REQUIRE_NOTHROW(expr::col("flag").validate_filter(schema));
    REQUIRE_NOTHROW(expr::col("age").is_null().validate_filter(schema));
    REQUIRE_NOTHROW(expr::col("age").is_not_null().validate_filter(schema));
    REQUIRE_THROWS_AS(expr::col("age").validate_filter(schema), VortexException);
    REQUIRE_THROWS_AS(expr::col("missing").is_null().validate_filter(schema), VortexException);
    REQUIRE_THROWS_AS(expr::eq(expr::col("age"), expr::lit<int64_t>(18)).validate_filter(schema),
                      VortexException);
    auto moved_filter = filter;
    const auto filter_owner = std::move(moved_filter);
    REQUIRE_THROWS_AS(moved_filter.validate_filter(schema), VortexException);
    auto moved_dtype = schema;
    const auto dtype_owner = std::move(moved_dtype);
    REQUIRE_THROWS_AS(filter_owner.validate_filter(moved_dtype), VortexException);
}
