// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#include <catch2/catch_test_macros.hpp>
#include <filesystem>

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

TEST_CASE("File footer statistics survive copies and reject invalid fields", "[writer][statistics]") {
    Session session;
    TempPath path = TempPath::unique();
    auto writer = Writer::open(session, path.string(), vortex_test::sample_dtype());
    writer.push(vortex_test::sample_array());
    writer.finish();
    auto stats = DataSource::open(session, {path.string()}).file_statistics();
    REQUIRE(stats);
    auto min = stats->get(0, VX_FILE_STAT_MIN);
    auto max = stats->get(0, VX_FILE_STAT_MAX);
    auto nulls = stats->get(0, VX_FILE_STAT_NULL_COUNT);
    REQUIRE(min);
    REQUIRE(max);
    REQUIRE(nulls);
    CHECK(min->get<uint8_t>() == 0);
    CHECK(max->get<uint8_t>() == vortex_test::SAMPLE_ROWS - 1);
    CHECK(nulls->get<uint64_t>() == 0);
    auto copy = *stats;
    auto assigned = copy;
    assigned = *stats;
    stats.reset();
    CHECK(copy.get(0, VX_FILE_STAT_MAX)->get<uint8_t>() == vortex_test::SAMPLE_ROWS - 1);
    CHECK(assigned.get(0, VX_FILE_STAT_MAX)->get<uint8_t>() == vortex_test::SAMPLE_ROWS - 1);
    CHECK_THROWS_AS(copy.get(100, VX_FILE_STAT_MIN), VortexException);
    CHECK_THROWS_AS(DataSource::open(session, {path.string() + ".missing"}), VortexException);
}

TEST_CASE("File footer statistics can be copied after moving", "[writer][statistics]") {
    Session session;
    TempPath path = TempPath::unique();
    auto writer = Writer::open(session, path.string(), vortex_test::sample_dtype());
    writer.push(vortex_test::sample_array());
    writer.finish();
    auto stats = DataSource::open(session, {path.string()}).file_statistics();
    REQUIRE(stats);
    auto moved = std::move(*stats);
    auto copy = *stats;
    CHECK_THROWS_AS(copy.get(0, VX_FILE_STAT_MIN), VortexException);
    auto assigned = moved;
    assigned = *stats;
    CHECK_THROWS_AS(assigned.get(0, VX_FILE_STAT_MIN), VortexException);
    CHECK(moved.get(0, VX_FILE_STAT_MAX)->get<uint8_t>() == vortex_test::SAMPLE_ROWS - 1);
}

TEST_CASE("Data source statistics survive file removal and source destruction", "[writer][statistics]") {
    Session session;
    TempPath path = TempPath::unique();
    auto writer = Writer::open(session, path.string(), vortex_test::sample_dtype());
    writer.push(vortex_test::sample_array());
    writer.finish();
    std::optional<FileStatistics> stats;
    {
        auto source = DataSource::open(session, {path.string()});
        std::filesystem::remove(path.string());
        stats = source.file_statistics();
        REQUIRE(stats);
    }
    CHECK(stats->get(0, VX_FILE_STAT_MIN)->get<uint8_t>() == 0);
    CHECK(stats->get(0, VX_FILE_STAT_MAX)->get<uint8_t>() == vortex_test::SAMPLE_ROWS - 1);
}
