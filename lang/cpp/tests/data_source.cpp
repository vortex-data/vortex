// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "common.hpp"
#include <atomic>
#include <fstream>
#include <mutex>
#include <system_error>
#include <vortex/data_source.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("Local file path helper canonicalizes one readable file", "[data_source][local_file_path]") {
    vortex::Session session;
    auto original = vortex_test::write_sample(session);
    CHECK(vortex::local_file_path(original.string()) == std::filesystem::canonical(original.path()).string());
    for (const auto &path : {std::string {},
                             std::string {"file://sample.vortex"},
                             std::string {"*.vortex"},
                             std::string {"x\n.vortex"},
                             std::string(1, '\xff')}) {
        try {
            vortex::local_file_path(path);
            FAIL("Invalid local paths must throw");
        } catch (const vortex::VortexException &error) {
            CHECK(error.code() == vortex::ErrorCode::InvalidArgument);
        }
    }
    auto reserved =
        vortex_test::TempPath {original.path().parent_path() / (original.path().filename().string() + "#12")};
    std::filesystem::rename(original.path(), reserved.path());
    REQUIRE_THROWS_AS(vortex::local_file_path(reserved.string()), vortex::VortexException);
}

namespace {
struct HostReaderObservations {
    std::atomic<size_t> calls {0};
    std::atomic<bool> bounds_violated {false};
    std::atomic<size_t> releases {0};
};

class TestHostReader : public vortex::HostReadSource {
public:
    explicit TestHostReader(const std::filesystem::path &path) : file_(path, std::ios::binary) {
        file_.seekg(0, std::ios::end);
        size_ = static_cast<uint64_t>(file_.tellg());
    }
    ~TestHostReader() override {
        ++observations->releases;
    }
    uint64_t size() const override {
        return size_;
    }
    vortex::HostReadLimits limits() const override {
        return bounds;
    }
    void read_ranges(std::span<vortex::HostReadRange> ranges) override {
        std::lock_guard guard(mutex_);
        if (fail) {
            throw std::system_error(std::make_error_code(std::errc::invalid_argument),
                                    "reader failure sentinel");
        }
        if (unknown_fail) {
            throw 7;
        }
        ++observations->calls;
        bool bounds_violated = ranges.size() > bounds.max_batch_ranges;
        size_t batch_bytes = 0;
        for (const auto &range : ranges) {
            bounds_violated |= range.length > bounds.max_read_bytes;
            batch_bytes += range.length;
        }
        bounds_violated |= batch_bytes > bounds.max_inflight_bytes;
        if (bounds_violated) {
            observations->bounds_violated.store(true);
        }
        for (auto &range : ranges) {
            file_.clear();
            file_.seekg(static_cast<std::streamoff>(range.offset));
            file_.read(reinterpret_cast<char *>(range.destination),
                       static_cast<std::streamsize>(range.length));
            range.bytes_read = static_cast<size_t>(file_.gcount());
        }
    }
    std::optional<vortex::HostBorrowedRange> try_borrow(uint64_t, size_t, size_t) override {
        if (borrow_fail) {
            throw std::system_error(std::make_error_code(std::errc::invalid_argument),
                                    "borrow failure sentinel");
        }
        if (unknown_borrow_fail) {
            throw 7;
        }
        return std::nullopt;
    }
    vortex::HostReadLimits bounds {};
    std::shared_ptr<HostReaderObservations> observations = std::make_shared<HostReaderObservations>();
    bool fail = false;
    bool unknown_fail = false;
    bool borrow_fail = false;
    bool unknown_borrow_fail = false;

private:
    uint64_t size_;
    std::ifstream file_;
    std::mutex mutex_;
};
} // namespace

TEST_CASE("DataSource host reader owns transport through scans", "[data_source][host_reader]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto reader = std::make_shared<TestHostReader>(path.path());
    std::weak_ptr<TestHostReader> weak = reader;
    auto scan = [&] {
        auto ds = vortex::DataSource::from_read_source(session, reader);
        REQUIRE(ds.row_count().value() == vortex_test::SAMPLE_ROWS);
        REQUIRE(ds.file_statistics().has_value());
        REQUIRE(reader->observations->calls.load() > 0);
        reader.reset();
        return ds.scan();
    }();
    REQUIRE_FALSE(weak.expired());
    size_t rows = 0;
    while (auto partition = scan.next_partition()) {
        while (auto array = partition->next()) {
            auto ages = array->field(0).values<uint8_t>(session);
            for (auto age : ages.values()) {
                CHECK(age == static_cast<uint8_t>(rows++));
            }
        }
    }
    CHECK(rows == vortex_test::SAMPLE_ROWS);
}

TEST_CASE("DataSource host reader translates exceptions and releases on failure",
          "[data_source][host_reader]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    REQUIRE_THROWS_AS(vortex::DataSource::from_read_source(session, nullptr), vortex::VortexException);
    for (const bool unknown : {false, true}) {
        auto reader = std::make_shared<TestHostReader>(path.path());
        reader->fail = !unknown;
        reader->unknown_fail = unknown;
        std::weak_ptr<TestHostReader> weak = reader;
        REQUIRE_THROWS_AS(vortex::DataSource::from_read_source(session, std::move(reader)),
                          vortex::VortexException);
        CHECK(weak.expired());
    }
}

TEST_CASE("DataSource borrowing callbacks translate standard and unknown exceptions",
          "[data_source][host_reader][host_borrow]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto metadata_reader = std::make_shared<TestHostReader>(path.path());
    auto metadata = vortex::DataSource::from_read_source(session, metadata_reader).file_metadata();
    for (bool borrow : {false, true}) {
        for (bool unknown : {false, true}) {
            CAPTURE(borrow, unknown);
            auto reader = std::make_shared<TestHostReader>(path.path());
            reader->fail = !borrow && !unknown;
            reader->unknown_fail = !borrow && unknown;
            reader->borrow_fail = borrow && !unknown;
            reader->unknown_borrow_fail = borrow && unknown;
            const auto read = [&] {
                auto ds = vortex::DataSource::from_borrowing_read_source(session, reader, metadata);
                auto scan = ds.scan();
                while (auto partition = scan.next_partition()) {
                    while (auto array = partition->next()) {
                        (void)array->field(0).values<uint8_t>(session);
                    }
                }
            };
            try {
                read();
                FAIL("Callback exceptions must fail the scan");
            } catch (const vortex::VortexException &error) {
                const std::string_view message(error.what());
                CHECK(message.find(unknown ? (borrow ? "Unknown host borrow callback exception"
                                                     : "Unknown host read callback exception")
                                           : (borrow ? "borrow failure sentinel"
                                                     : "reader failure sentinel")) != std::string_view::npos);
            }
        }
    }
}

TEST_CASE("DataSource segment hints retain exact selected ranges without reads",
          "[data_source][segment_hints]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto reader = std::make_shared<TestHostReader>(path.path());
    const std::string_view age[] {"age"};
    const std::string_view twice[] {"age", "age"};
    const std::string_view height[] {"height"};
    const std::string_view all[] {"age", "height"};
    vortex::SegmentHintPlan retained;
    {
        auto source = vortex::DataSource::from_read_source(session, reader);
        auto copy = source;
        const auto calls = reader->observations->calls.load();
        retained = copy.segment_hints(age, 20, 30, {});
        REQUIRE(retained.status == vortex::SegmentHintStatus::Ready);
        REQUIRE_FALSE(retained.ranges.empty());
        CHECK(copy.segment_hints(twice, 20, 30, {}).ranges == retained.ranges);
        const auto other = source.segment_hints(height, 20, 30, {});
        const auto both = source.segment_hints(all, 20, 30, {});
        REQUIRE(other.status == vortex::SegmentHintStatus::Ready);
        REQUIRE(both.status == vortex::SegmentHintStatus::Ready);
        CHECK(other.ranges != retained.ranges);
        CHECK(both.ranges.size() >= retained.ranges.size());
        for (const auto &range : retained.ranges) {
            CHECK(range.length > 0);
            CHECK(range.alignment_bytes > 0);
            CHECK(range.offset + range.length <= reader->size());
        }
        auto replacement = vortex_test::write_sample(session);
        std::filesystem::rename(replacement.path(), path.path());
        std::filesystem::remove(path.path());
        CHECK(copy.segment_hints(age, 20, 30, {}).ranges == retained.ranges);
        CHECK(reader->observations->calls.load() == calls);
        auto scan = copy.scan();
        size_t rows = 0;
        while (auto partition = scan.next_partition()) {
            while (auto array = partition->next()) {
                const auto values = array->field(0).values<uint8_t>(session);
                for (auto value : values.values()) {
                    CHECK(value == static_cast<uint8_t>(rows++));
                }
            }
        }
        CHECK(rows == vortex_test::SAMPLE_ROWS);
    }
    reader.reset();
    // The vector owns its values independently of both the source and the C result.
    REQUIRE_FALSE(retained.ranges.empty());
    CHECK(retained.ranges.front().length > 0);
}

TEST_CASE("DataSource segment hints distinguish refusal from errors", "[data_source][segment_hints]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto reader = std::make_shared<TestHostReader>(path.path());
    auto source = vortex::DataSource::from_read_source(session, reader);
    const std::string_view age[] {"age"};
    vortex::SegmentHintLimits limits;
    limits.max_fields = 0;
    auto refused = source.segment_hints(age, 0, 1, limits);
    CHECK(refused.status == vortex::SegmentHintStatus::BudgetExceeded);
    CHECK(refused.ranges.empty());
    limits = {};
    limits.max_field_name_bytes = 2;
    CHECK(source.segment_hints(age, 0, 1, limits).status == vortex::SegmentHintStatus::BudgetExceeded);
    limits = {};
    limits.max_segments = 0;
    CHECK(source.segment_hints(age, 0, 1, limits).status == vortex::SegmentHintStatus::BudgetExceeded);
    const auto native = vortex::DataSource::open(session, {path.string()});
    CHECK(native.segment_hints(age, 0, 1, {}).status == vortex::SegmentHintStatus::UnsupportedSource);
    const std::string_view missing[] {"missing"};
    const std::string invalid_utf8(1, '\xff');
    const std::string_view invalid[] {invalid_utf8};
    REQUIRE_THROWS_AS(source.segment_hints(missing, 0, 1, {}), vortex::VortexException);
    REQUIRE_THROWS_AS(source.segment_hints(invalid, 0, 1, {}), vortex::VortexException);
    REQUIRE_THROWS_AS(source.segment_hints(age, 2, 1, {}), vortex::VortexException);
    REQUIRE_THROWS_AS(source.segment_hints(age, 0, vortex_test::SAMPLE_ROWS + 1, {}),
                      vortex::VortexException);
    CHECK(source.segment_hints(age, 0, 0, {}).ranges.empty());
    CHECK(source.segment_hints({}, 0, 1, {}).ranges.empty());
    CHECK(source.segment_hints(age, 0, 1, {}).status == vortex::SegmentHintStatus::Ready);
}

TEST_CASE("Host assembly fragments reads while preserving source ownership",
          "[data_source][host_reader][assembly]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    auto reader = std::make_shared<TestHostReader>(path.path());
    reader->bounds = {2, 128, 1, 256};
    const auto observations = reader->observations;
    REQUIRE_THROWS_AS(vortex::DataSource::from_read_source(session, reader), vortex::VortexException);
    std::weak_ptr<TestHostReader> weak = reader;
    {
        auto scan = [&] {
            auto source =
                vortex::DataSource::from_read_source(session, reader, {1024 * 1024, 8 * 1024 * 1024});
            reader.reset();
            return source.scan();
        }();
        REQUIRE_FALSE(weak.expired());
        size_t rows = 0;
        for (auto &partition : scan.partitions()) {
            for (auto &array : partition.batches()) {
                auto ages = array.field(0).values<uint8_t>(session);
                for (auto age : ages.values()) {
                    CHECK(age == static_cast<uint8_t>(rows++));
                }
            }
        }
        CHECK(rows == vortex_test::SAMPLE_ROWS);
        // An exhausted scan may release its reader while keeping immutable output buffers.
        CHECK(observations->calls.load() > 1);
        CHECK_FALSE(observations->bounds_violated.load());
    }
    CHECK(weak.expired());
    CHECK(observations->releases.load() == 1);
}

TEST_CASE("Host assembly rejects invalid limits and releases failing readers",
          "[data_source][host_reader][assembly]") {
    vortex::Session session;
    auto path = vortex_test::write_sample(session);
    const vortex::HostReadAssemblyLimits valid {1024 * 1024, 8 * 1024 * 1024};
    REQUIRE_THROWS_AS(vortex::DataSource::from_read_source(session, nullptr, valid), vortex::VortexException);
    for (auto limits : {vortex::HostReadAssemblyLimits {0, 1024},
                        vortex::HostReadAssemblyLimits {1024, 0},
                        vortex::HostReadAssemblyLimits {1024, 512},
                        vortex::HostReadAssemblyLimits {1, UINT64_MAX}}) {
        auto reader = std::make_shared<TestHostReader>(path.path());
        std::weak_ptr<TestHostReader> weak = reader;
        try {
            vortex::DataSource::from_read_source(session, std::move(reader), limits);
            FAIL("Invalid assembly limits must throw");
        } catch (const vortex::VortexException &error) {
            CHECK(error.code() == vortex::ErrorCode::InvalidArgument);
        }
        CHECK(weak.expired());
    }
    for (const bool unknown : {false, true}) {
        auto reader = std::make_shared<TestHostReader>(path.path());
        reader->fail = !unknown;
        reader->unknown_fail = unknown;
        std::weak_ptr<TestHostReader> weak = reader;
        try {
            vortex::DataSource::from_read_source(session, std::move(reader), valid);
            FAIL("Failing callback must throw");
        } catch (const vortex::VortexException &error) {
            CHECK(std::string(error.what())
                      .find(unknown ? "Unknown host read callback exception" : "reader failure sentinel") !=
                  std::string::npos);
        }
        CHECK(weak.expired());
    }
}
