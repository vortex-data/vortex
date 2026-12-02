// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once

#include "data.hpp"
#include "duckdb.h"
#include "duckdb/common/multi_file/multi_file_data.hpp"
#include "duckdb/function/function.hpp"
#include "duckdb/function/partition_stats.hpp"
#include "duckdb/function/table_function.hpp"

#include <limits>

using namespace duckdb;

static_assert(sizeof(idx_t) == 8);

bool is_vortex_scan(const BoundTableFunction &function);

/// Registers the overload of `vortex_table_scan` taking `parameter`: one Vortex scan over every
/// file, rather than DuckDB's multi-file scan. See src/table_scan.rs.
duckdb_state register_table_scan_function(DatabaseInstance &db, LogicalType parameter);

constexpr inline idx_t COUNT_STAR_PROJ_IDX = std::numeric_limits<idx_t>::max();

struct TableFunctionUngroupedAggregateInput {
    const LogicalGet &get;
    // Column scan index -> aggregate expression
    const vector<std::pair<idx_t, const Expression &>> &projections;
};

bool aggregate_pushdown(ClientContext &context, const TableFunctionUngroupedAggregateInput &input);

/*
 * DuckDB uses partition row groups for two purposes:
 *
 * 1. If optimizer proves query (e.g. SELECT min(col)) can be answered from
 *    metadata, it replaces a real scan with a call to GetColumnStatistics.
 * 2. If optimizer proves a row group can be pruned because of statistics, it
 *    removes row group's read. We don't use this as we implement own prunung.
 *
 * For (1) we care about providing statistics fast, so we report a file as
 * a "row group".
 */
struct VortexRowGroup final : PartitionRowGroup {
    VortexRowGroup(unique_ptr<CData> ffi_footer, const vector<MultiFileColumnDefinition> &columns)
        : ffi_footer(std::move(ffi_footer)), columns(columns) {
    }

    unique_ptr<CData> ffi_footer;
    const vector<MultiFileColumnDefinition> &columns;

    unique_ptr<BaseStatistics> GetColumnStatistics(const StorageIndex &storage_index) override;

    bool MinMaxIsExact(const StorageIndex &) override {
        return true;
    }

    bool HasPendingWrites() override {
        return false;
    }
};
