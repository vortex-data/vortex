// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <catch2/catch_test_macros.hpp>
#include <numeric>

#include "common.hpp"
#include "vortex/dtype.hpp"
#include "vortex/error.hpp"
#include "vortex/session.hpp"

using namespace vortex;
using vortex_test::TempPath;

TEST_CASE("Dangling session writer", "[writer]") {
    TempPath path = TempPath::unique();

    {
        Writer writer = Writer::open(Session {}, path.string(), vortex_test::sample_dtype());
        writer.push(vortex_test::sample_array());
    }

    REQUIRE_THROWS_AS(DataSource::open(Session {}, {path.string()}), VortexException);
}

TEST_CASE("Unfinished writer", "[writer]") {
    Session session;
    TempPath path = TempPath::unique();

    {
        Writer writer = Writer::open(session, path.string(), vortex_test::sample_dtype());
        writer.push({vortex_test::sample_array()});
    }

    REQUIRE_THROWS_AS(DataSource::open(session, {path.string()}), VortexException);
}

TEST_CASE("Write finish() called twice", "[writer]") {
    Session session;
    TempPath path = TempPath::unique();

    Writer writer = Writer::open(session, path.string(), vortex_test::sample_dtype());
    writer.push(vortex_test::sample_array());
    writer.finish();
    REQUIRE_THROWS_AS(writer.finish(), VortexException);
    REQUIRE_THROWS_AS(writer.push(vortex_test::sample_array()), VortexException);
}

TEST_CASE("Writer push with invalid dtype", "[writer]") {
    Session session;
    TempPath path = TempPath::unique();
    Writer writer = Writer::open(session, path.string(), dtype::null());
    const std::vector<Array> arrays = {vortex_test::sample_array(), vortex_test::sample_array()};
    REQUIRE_THROWS_AS(writer.push(arrays), VortexException);
}

TEST_CASE("Writer with content-defined chunking", "[writer]") {
    Session session;
    TempPath path = TempPath::unique();
    std::vector<int32_t> values(50'000);
    std::iota(values.begin(), values.end(), 0);
    auto input = Array::primitive<int32_t>(values);
    Writer writer = Writer::open(session, path.string(), input.dtype(), {.content_defined_chunking = true});
    writer.push(input);
    writer.finish();

    DataSource ds = DataSource::open(session, {path.string()});
    Scan scan = ds.scan({.ordered = true});
    std::vector<size_t> ends;
    size_t rows = 0;
    for (Partition &part : scan.partitions()) {
        for (Array &arr : part.batches()) {
            rows += arr.size();
            ends.push_back(rows);
        }
    }
    const std::vector<size_t> expected = {36'162, 50'000};
    REQUIRE(ends == expected);
}
