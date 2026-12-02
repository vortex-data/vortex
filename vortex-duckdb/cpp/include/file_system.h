// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#pragma once
#include "duckdb.h"
#include "vortex_duckdb.h"

#ifdef __cplusplus
extern "C" {
#endif

// A file opened for positional reads through a client context's file system.
typedef struct duckdb_vx_fs_file_ *duckdb_vx_fs_file;

// Opens `path` for reading through the file system of `client_context`, which must outlive the
// file. Returns null and sets `error_out` on failure.
duckdb_vx_fs_file duckdb_vx_fs_open(duckdb_client_context client_context,
                                    const char *path,
                                    size_t path_len,
                                    duckdb_vx_error *error_out);

// Reads exactly `len` bytes at `offset` into `buffer`.
duckdb_state
duckdb_vx_fs_read(duckdb_vx_fs_file file, void *buffer, idx_t len, idx_t offset, duckdb_vx_error *error_out);

// The file's length in bytes.
duckdb_state duckdb_vx_fs_size(duckdb_vx_fs_file file, idx_t *size_out, duckdb_vx_error *error_out);

void duckdb_vx_fs_close(duckdb_vx_fs_file file);

// The tasks a scan returns with a blocked result.
typedef struct duckdb_vx_async_tasks_ *duckdb_vx_async_tasks;

// Adds a task that runs `duckdb_io_task_execute(task)` and then frees it with
// `duckdb_io_task_free(task)`. `io_size` is the number of bytes the task reads, or 0.
void duckdb_vx_async_tasks_push(duckdb_vx_async_tasks tasks, void *task, idx_t io_size);

// Implemented in Rust: runs a task pushed by `duckdb_reader_scan`, setting `error_out` if it
// fails, and frees it.
void duckdb_io_task_execute(void *task, duckdb_vx_error *error_out);
void duckdb_io_task_free(void *task);

// The interrupt state of a DuckDB task, through which a parked task is rescheduled.
typedef struct duckdb_vx_interrupt_ *duckdb_vx_interrupt;

// Copies `interrupt`, which is borrowed for one scan call, so that it can reschedule the task
// after the call returns.
duckdb_vx_interrupt duckdb_vx_interrupt_copy(duckdb_vx_interrupt interrupt);

// Reschedules the parked task of a copied interrupt state, then frees the copy. DuckDB requires
// exactly one call for each scan that returned DUCKDB_VX_SCAN_PARKED: its executor waits until
// the task has parked, so a call with no park to match never returns.
void duckdb_vx_interrupt_reschedule(duckdb_vx_interrupt interrupt);

// Frees a copied interrupt state without rescheduling its task.
void duckdb_vx_interrupt_free(duckdb_vx_interrupt interrupt);

// What one call of a reader's scan produced.
typedef enum {
    // The reader has no more rows.
    DUCKDB_VX_SCAN_FINISHED,
    // The chunk holds rows, or is empty and the reader may produce more.
    DUCKDB_VX_SCAN_HAVE_MORE_OUTPUT,
    // The scan waits on reads: run the pushed tasks on the async pool, then scan again.
    DUCKDB_VX_SCAN_BLOCKED_ON_READS,
    // The scan waits on reads in flight elsewhere and has taken a copy of the task's interrupt
    // state: return a blocked result without tasks, and the copy reschedules the task.
    DUCKDB_VX_SCAN_PARKED,
} duckdb_vx_scan_status;

#ifdef __cplusplus
}
#endif
