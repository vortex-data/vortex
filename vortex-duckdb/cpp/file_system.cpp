// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#include "file_system.h"
#include "error.hpp"

#include "duckdb/common/file_system.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parallel/async_result.hpp"

using namespace duckdb;

namespace {

struct VortexFsFile {
    unique_ptr<FileHandle> handle;
};

// A Rust I/O task. It is freed, completing its read with an error if it never ran, when DuckDB
// destroys it.
class VortexIoTask final : public AsyncTask {
public:
    VortexIoTask(void *task_p, idx_t io_size_p) : task(task_p), io_size(io_size_p) {
    }
    VortexIoTask(const VortexIoTask &) = delete;
    VortexIoTask &operator=(const VortexIoTask &) = delete;
    ~VortexIoTask() override {
        duckdb_io_task_free(task);
    }

    void Execute() override {
        duckdb_io_task_execute(task);
    }

    idx_t GetIOSize() const override {
        return io_size;
    }

private:
    void *task;
    idx_t io_size;
};

} // namespace

extern "C" duckdb_vx_fs_file duckdb_vx_fs_open(duckdb_client_context client_context,
                                               const char *path,
                                               size_t path_len,
                                               duckdb_vx_error *error_out) {
    VortexFsFile *result = nullptr;
    const duckdb_state state = TryWrap(error_out, [&] {
        auto &context = *reinterpret_cast<ClientContext *>(client_context);
        auto &fs = FileSystem::GetFileSystem(context);
        auto handle =
            fs.OpenFile(string(path, path_len), FileFlags::FILE_FLAGS_READ | FileFlags::FILE_FLAGS_PARALLEL_ACCESS);
        result = new VortexFsFile {std::move(handle)};
    });
    if (state != DuckDBSuccess) {
        return nullptr;
    }
    return reinterpret_cast<duckdb_vx_fs_file>(result);
}

extern "C" duckdb_state duckdb_vx_fs_read(duckdb_vx_fs_file file,
                                          void *buffer,
                                          idx_t len,
                                          idx_t offset,
                                          duckdb_vx_error *error_out) {
    return TryWrap(error_out, [&] { reinterpret_cast<VortexFsFile *>(file)->handle->Read(buffer, len, offset); });
}

extern "C" duckdb_state duckdb_vx_fs_size(duckdb_vx_fs_file file, idx_t *size_out, duckdb_vx_error *error_out) {
    return TryWrap(error_out, [&] { *size_out = reinterpret_cast<VortexFsFile *>(file)->handle->GetFileSize(); });
}

extern "C" void duckdb_vx_fs_close(duckdb_vx_fs_file file) {
    delete reinterpret_cast<VortexFsFile *>(file);
}

extern "C" void duckdb_vx_async_tasks_push(duckdb_vx_async_tasks tasks, void *task, idx_t io_size) {
    unique_ptr<AsyncTask> wrapped;
    try {
        wrapped = make_uniq<VortexIoTask>(task, io_size);
    } catch (...) {
        duckdb_io_task_free(task);
        throw;
    }
    reinterpret_cast<vector<unique_ptr<AsyncTask>> *>(tasks)->push_back(std::move(wrapped));
}
