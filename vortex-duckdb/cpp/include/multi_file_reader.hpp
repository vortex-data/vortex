// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include "data.hpp"
#include "table_function.h"
#include "duckdb/common/multi_file/multi_file_function.hpp"
#include "duckdb/planner/table_filter_state.hpp"

using namespace duckdb;

// Convert Vortex statistics to DuckDB statistics
unique_ptr<BaseStatistics> to_duckdb_statistics(duckdb_column_statistics &statistics);

bool SkipMultiFileReaderColumn(size_t i,
                               optional_idx filename_idx,
                               const std::vector<HivePartitioningIndex> &hive_indices);

struct VortexBindData final : TableFunctionData {
    VortexBindData() = default;
    unique_ptr<FunctionData> Copy() const override;
    bool Equals(const FunctionData &other) const override;

    unique_ptr<CData> ffi_bind_data;
};

struct VortexBindResult {
    vector<LogicalType> &return_types;
    vector<Identifier> &names;
};

struct VortexGlobalState final : GlobalTableFunctionState {
    VortexGlobalState() = default;
    ~VortexGlobalState() override = default;

    /// Original storage column at each Vortex output slot. Invalid for computed and filter-only slots.
    vector<optional_idx> join_filter_columns;
    const void *ffi_bind_data = nullptr; // needed for local state partial accumulation
    unique_ptr<CData> ffi_global_state;
};

/// A join filter, such as a bloom or prefix range filter, that the reader applies to the column at
/// `column` of each chunk it scans.
struct VortexJoinFilter {
    idx_t column;
    /// The filter `state` evaluates, owned here because the state refers to its expression.
    unique_ptr<TableFilter> filter;
    unique_ptr<TableFilterState> state;
};

struct VortexLocalState final : LocalTableFunctionState {
    VortexLocalState() = default;
    unique_ptr<CData> ffi_local_state;
    /// The file whose column mapping these filters use. A destroyed reader address can be reused.
    optional_idx join_filters_file;
    /// Per thread, since a selectivity-optional filter keeps its own selectivity statistics.
    vector<VortexJoinFilter> join_filters;
};

/// Lets the Vortex reads scanned during one call of the table function park the calling task,
/// when DuckDB runs the scan as a task it can reschedule. MultiFileFunction does not pass the
/// call's input to its readers, so the scope makes it visible to them on this thread.
class VortexParkScope {
public:
    explicit VortexParkScope(const TableFunctionInput &input);
    ~VortexParkScope();
    VortexParkScope(const VortexParkScope &) = delete;
    VortexParkScope &operator=(const VortexParkScope &) = delete;

private:
    const InterruptState *previous;
};

struct VortexMultiFileReader final : MultiFileReader {
    inline unique_ptr<MultiFileReader> Copy() const override {
        return make_uniq<VortexMultiFileReader>();
    }

    /*
     * Called after InitializeGlobalState but before TryInitializeScan under
     * file-local lock. Used to avoid initializing file splits if footer
     * statistics prove false for pushed filter or file index is not present in
     * file selection.
     *
     * TODO(myrrc):
     * InitializeReader prunes unused files e.g. ones filtered by "file_index".
     * These files are opened but not initialized. Duckdb 2.0 allows filtering
     * on virtual columns to skip opening files, but until it's released,
     * filtered files (say, second pass in late materialization queries like
     * clickbench 23) will be opened, and we will read their footers.
     *
     * ComplexFilterPushdown/DynamicFilterPushdown callbacks technically allow
     * filtering file list via filter, but with file_index specifically it
     * doesn't work.
     * Say we have a filter "file_index IN (1, 2)" and files 0,1,2. We filter
     * first file and return a new list of two files. Duckdb 1.5 then
     * renumbers files 1->0, 2->1 (it uses file index). Then it evaluates
     * the old filter with new file index and file 1 (with new index 0) is
     * filtered out which produces invalid results.
     */
    ReaderInitializeType InitializeReader(MultiFileReaderData &reader_data,
                                          const MultiFileBindData &bind_data,
                                          const vector<MultiFileColumnDefinition> &global_columns,
                                          const vector<ColumnIndex> &global_column_ids,
                                          optional_ptr<TableFilterSet> table_filters,
                                          ClientContext &context,
                                          MultiFileGlobalState &gstate) override;
};

struct VortexReaderInterface final : MultiFileReaderInterface {
    static unique_ptr<MultiFileReaderInterface> CreateInterface(ClientContext &) {
        return make_uniq<VortexReaderInterface>();
    }

    inline unique_ptr<BaseFileReaderOptions> InitializeOptions(ClientContext &,
                                                               optional_ptr<TableFunctionInfo>) override {
        return make_uniq<BaseFileReaderOptions>();
    }

    inline bool ParseCopyOption(ClientContext &,
                                const Identifier &,
                                const vector<Value> &,
                                BaseFileReaderOptions &,
                                vector<Identifier> &,
                                vector<LogicalType> &) override {
        return false;
    };

    inline bool ParseOption(ClientContext &,
                            const Identifier &,
                            const Value &,
                            MultiFileOptions &,
                            BaseFileReaderOptions &) override {
        return false;
    }

    unique_ptr<TableFunctionData> InitializeBindData(MultiFileBindData &,
                                                     unique_ptr<BaseFileReaderOptions>) override;

    void BindReader(ClientContext &context,
                    vector<LogicalType> &types,
                    vector<Identifier> &names,
                    MultiFileBindData &bind_data) override;

    unique_ptr<GlobalTableFunctionState> InitializeGlobalState(ClientContext &context,
                                                               MultiFileBindData &bind_data,
                                                               MultiFileGlobalState &global_state) override;

    unique_ptr<LocalTableFunctionState> InitializeLocalState(ClientContext &context,
                                                             GlobalTableFunctionState &global_state) override;

    inline shared_ptr<BaseFileReader> CreateReader(ClientContext &,
                                                   GlobalTableFunctionState &,
                                                   BaseUnionData &,
                                                   const MultiFileBindData &) override {
        throw BinderException("UNION BY NAME for Vortex files is not supported");
    }

    shared_ptr<BaseFileReader> CreateReader(ClientContext &context,
                                            GlobalTableFunctionState &gstate,
                                            const OpenFileInfo &file,
                                            idx_t file_idx,
                                            const MultiFileBindData &bind_data) override;

    shared_ptr<BaseFileReader> CreateReader(ClientContext &context,
                                            const OpenFileInfo &file,
                                            BaseFileReaderOptions &options,
                                            const MultiFileOptions &file_options) override;

    unique_ptr<NodeStatistics> GetCardinality(const MultiFileBindData &bind_data, idx_t file_count) override;

    inline FileGlobInput GetGlobInput() override {
        return {FileGlobOptions::FALLBACK_GLOB, "vortex"};
    }

    inline unique_ptr<MultiFileReaderInterface> Copy() override {
        return make_uniq<VortexReaderInterface>();
    }

    void GetVirtualColumns(ClientContext &, MultiFileBindData &, virtual_column_map_t &result) override;
    bool FinalizeScan(ClientContext &, GlobalTableFunctionState &gstate, DataChunk &output) override;
    void FinishReading(ClientContext &,
                       GlobalTableFunctionState &gstate,
                       LocalTableFunctionState &lstate) override;
};

struct VortexBaseReader final : BaseFileReader {
    VortexBaseReader(OpenFileInfo file, unique_ptr<CData> ffi_file)
        : BaseFileReader(file), ffi_file(std::move(ffi_file)) {
    }

    unique_ptr<CData> ffi_file;
    /*
     * Populated only for first file reader in scan when BindReader() is
     * called on it. Used in GetStatistics() which is called only for first
     * file after BindReader().
     */
    const void *ffi_bind = nullptr;

    inline void AddVirtualColumn(column_t) override {
    }

    /*
     * Called by all threads on current file under global lock. Once
     * TryInitializeScan returns false, first thread to receive it advances
     * to next file and calls TryInitializeScan on it.
     */
    bool TryInitializeScan(ClientContext &,
                           GlobalTableFunctionState &,
                           LocalTableFunctionState &local_state) override;

    AsyncResult Scan(ClientContext &,
                     GlobalTableFunctionState &global_state,
                     LocalTableFunctionState &local_state,
                     DataChunk &chunk) override;

    inline void FinishFile(ClientContext &, GlobalTableFunctionState &) override {
    }

    double GetProgressInFile(ClientContext &) override;

    // Called on first file in scan after BindReader() has been called on it
    unique_ptr<BaseStatistics> GetStatistics(ClientContext &context, const Identifier &name) override;

    inline string GetReaderType() const override {
        return "Vortex";
    }
};
