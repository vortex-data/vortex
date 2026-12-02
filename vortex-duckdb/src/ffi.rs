// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::ffi::CStr;
use std::ffi::c_char;
use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::ptr;

use num_traits::AsPrimitive;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex::file::Footer;

use crate::convert::can_push_expression;
use crate::copy::CopyFunctionBind;
use crate::copy::CopyFunctionGlobal;
use crate::copy::CopyPreparedBatch;
use crate::copy::copy_to_bind;
use crate::copy::copy_to_finalize;
use crate::copy::copy_to_initialize_global;
use crate::copy::copy_to_sink;
use crate::copy::flush_batch;
use crate::copy::prepare_batch_push;
use crate::copy::request_tasks;
use crate::copy::run_tasks;
use crate::copy::written_column_stats;
use crate::copy::written_file_stats;
use crate::cpp;
use crate::duckdb::AggregatePushdownInput;
use crate::duckdb::BindResult;
use crate::duckdb::Data;
use crate::duckdb::DataChunk;
use crate::duckdb::DuckdbStringMap;
use crate::duckdb::Expression;
use crate::duckdb::LogicalType;
use crate::duckdb::LogicalTypeRef;
use crate::duckdb::TableInitInput;
use crate::duckdb::Value;
use crate::duckdb::try_or;
use crate::duckdb::try_or_null;
use crate::file_reader::OpenFileReader;
use crate::file_reader::ReaderScan;
use crate::file_reader::can_get_partition_stats;
use crate::file_reader::footer_get_cached;
use crate::file_reader::footer_get_statistics;
use crate::file_reader::reader_bind;
use crate::file_reader::reader_get_progress_in_file;
use crate::file_reader::reader_get_statistics;
use crate::file_reader::reader_initialize;
use crate::file_reader::reader_open;
use crate::file_reader::reader_scan;
use crate::file_reader::reader_try_initialize_scan;
use crate::native_io::DuckDbReadTask;
use crate::native_io::DuckDbTask;
use crate::native_io::IoWait;
use crate::native_io::Waiting;
use crate::native_io::panic_message;
use crate::table_function::BindState;
use crate::table_function::Cardinality;
use crate::table_function::GlobalState;
use crate::table_function::LocalState;
use crate::table_function::cardinality;
use crate::table_function::deserialize;
use crate::table_function::finalize_scan;
use crate::table_function::finish_reading;
use crate::table_function::init_global;
use crate::table_function::init_local;
use crate::table_function::pushdown_complex_filter;
use crate::table_function::pushdown_projection_aggregates;
use crate::table_function::pushdown_projection_expression;
use crate::table_function::serialize;
use crate::table_function::to_string;
use crate::table_scan::TableBindState;
use crate::table_scan::TableGlobalState;
use crate::table_scan::TableLocalState;
use crate::table_scan::table_scan_bind;
use crate::table_scan::table_scan_init_global;
use crate::table_scan::table_scan_init_local;
use crate::table_scan::table_scan_scan;

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn duckdb_table_function_to_string(
    bind: *const c_void,
    map: cpp::duckdb_vx_string_map,
) {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    let map = unsafe { DuckdbStringMap::borrow_mut(map) };
    to_string(bind, map);
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn duckdb_table_function_pushdown_complex_filter(
    bind: *mut c_void,
    expr: cpp::duckdb_vx_expr,
    error: *mut cpp::duckdb_vx_error,
) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_mut() }.vortex_expect("null pointer");
    let expr = unsafe { Expression::borrow(expr) };
    try_or(error, || pushdown_complex_filter(bind, expr))
}

#[unsafe(no_mangle)]
unsafe extern "C-unwind" fn duckdb_table_function_pushdown_projection_expression(
    bind: *mut c_void,
    expr: cpp::duckdb_vx_expr,
    column_id: usize,
    error: *mut cpp::duckdb_vx_error,
) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_mut() }.vortex_expect("null pointer");
    let expr = unsafe { Expression::borrow(expr) };
    try_or(error, || {
        pushdown_projection_expression(bind, expr, column_id)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_pushdown_projection_aggregates(
    bind: *mut c_void,
    input: cpp::duckdb_vx_agg_input,
    error: *mut cpp::duckdb_vx_error,
) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_mut() }.vortex_expect("null pointer");
    let input = unsafe { AggregatePushdownInput::borrow(input) };
    try_or(error, || pushdown_projection_aggregates(bind, input))
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_pushdown_expression(
    expr: cpp::duckdb_vx_expr,
) -> bool {
    can_push_expression(unsafe { Expression::borrow(expr) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_cardinality(
    bind: *const c_void,
    file_count: u64,
    stats: *mut cpp::duckdb_vx_node_statistics,
) {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    let stats = unsafe { stats.as_mut() }.vortex_expect("null pointer");

    match cardinality(bind, file_count) {
        Cardinality::Exact(c) => {
            stats.has_estimated_cardinality = true;
            stats.estimated_cardinality = c as _;
            stats.has_max_cardinality = true;
            stats.max_cardinality = c as _;
        }
        Cardinality::Estimate(c) => {
            stats.has_estimated_cardinality = true;
            stats.estimated_cardinality = c as _;
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_init_global(
    init_input: *const cpp::duckdb_vx_tfunc_init_input,
    error: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let init_input =
        TableInitInput::new(unsafe { init_input.as_ref() }.vortex_expect("null pointer"));

    match init_global(&init_input, crate::scan_v2()) {
        Ok(init_data) => Data::from(Box::new(init_data)).as_ptr(),
        Err(e) => {
            // Set the error in the error output.
            let msg = e.to_string();
            unsafe { error.write(cpp::duckdb_vx_error_create(msg.as_ptr().cast(), msg.len())) };
            ptr::null_mut::<cpp::duckdb_vx_data_>().cast()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_init_local(
    bind: *const c_void,
    global: *const c_void,
) -> cpp::duckdb_vx_data {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    let global = unsafe { global.cast::<GlobalState>().as_ref() }.vortex_expect("null pointer");
    let local = init_local(bind, global);
    Data::from(Box::new(local)).as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_bind_empty() -> cpp::duckdb_vx_data {
    Data::from(Box::new(BindState::empty())).as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_serialize(
    bind: *const c_void,
    state_out: *mut *const u8,
    state_len_out: *mut usize,
    error_out: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    try_or_null(error_out, || {
        let state = Box::new(serialize(bind)?);
        unsafe {
            state_out.write(state.as_ptr());
            state_len_out.write(state.len());
        }
        Ok(Data::from(state).as_ptr())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_deserialize(
    bind: *mut c_void,
    state: *const u8,
    state_len: usize,
    types: *const cpp::duckdb_logical_type,
    types_len: usize,
    error_out: *mut cpp::duckdb_vx_error,
) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_mut() }.vortex_expect("null pointer");
    let state = unsafe { std::slice::from_raw_parts(state, state_len) };
    let types = unsafe { std::slice::from_raw_parts(types, types_len) }
        .iter()
        .map(|ffi_type| unsafe { LogicalType::borrow(*ffi_type) })
        .collect::<Vec<_>>();
    try_or(error_out, || {
        deserialize(bind, state, &types)?;
        Ok(true)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_bind(
    first_file: *const c_void,
    result: cpp::duckdb_bind_result,
    error_out: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let first_file =
        unsafe { first_file.cast::<OpenFileReader>().as_ref() }.vortex_expect("null pointer");
    let mut result = unsafe { BindResult::own(result) };

    try_or_null(error_out, || {
        let bind_data = reader_bind(first_file, &mut result)?;
        Ok(Data::from(Box::new(bind_data)).as_ptr())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_open(
    file_path: *const c_char,
    file_path_len: usize,
    error: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let path = unsafe { std::slice::from_raw_parts(file_path.cast::<u8>(), file_path_len) };

    try_or_null(error, || {
        let path = str::from_utf8(path).map_err(|_| vortex_err!("invalid utf-8"))?;
        let file = reader_open(path)?;
        Ok(Data::from(Box::new(file)).as_ptr())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_get_statistics(
    file: *const c_void,
    bind: *const c_void,
    column_name: *const c_char,
    column_name_len: usize,
    stats_out: *mut cpp::duckdb_column_statistics,
) -> bool {
    let file = unsafe { file.cast::<OpenFileReader>().as_ref() }.vortex_expect("null pointer");
    let name_bytes =
        unsafe { std::slice::from_raw_parts(column_name.cast::<u8>(), column_name_len) };
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    let name = String::from_utf8_lossy(name_bytes);

    let Some(stats) = reader_get_statistics(file, bind, &name) else {
        return false;
    };
    let stats_out = unsafe { &mut *stats_out };
    stats_out.row_count = file.reader().row_count();
    stats_out.min = stats.min.map_or(ptr::null_mut(), |v| v.into_ptr());
    stats_out.max = stats.max.map_or(ptr::null_mut(), |v| v.into_ptr());
    stats_out.max_string_length = stats.max_string_length;
    stats_out.has_null = stats.has_null;
    stats_out.type_ = stats.logical_type.into_ptr();
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_can_get_partition_stats(
    bind: *const c_void,
) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    can_get_partition_stats(bind)
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_footer_get_cached(
    bind: *mut c_void,
    path: *const c_char,
    len: usize,
    row_count_out: *mut u64,
    error: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let bind = unsafe { bind.cast::<BindState>().as_mut() }.vortex_expect("null pointer");
    let path = unsafe { std::slice::from_raw_parts(path.cast::<u8>(), len) };
    try_or_null(error, || {
        let path = str::from_utf8(path).map_err(|_| vortex_err!("invalid utf-8"))?;
        Ok(match footer_get_cached(bind, path)? {
            Some(footer) => {
                unsafe { *row_count_out = footer.row_count() };
                Data::from(Box::new(footer)).as_ptr()
            }
            None => ptr::null_mut(),
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_footer_get_statistics(
    footer: *const c_void,
    column_name: *const c_char,
    column_name_len: usize,
    stats_out: *mut cpp::duckdb_column_statistics,
) -> bool {
    let footer = unsafe { footer.cast::<Footer>().as_ref() }.vortex_expect("null pointer");
    let name_bytes =
        unsafe { std::slice::from_raw_parts(column_name.cast::<u8>(), column_name_len) };
    let name = String::from_utf8_lossy(name_bytes);
    let Some(stats) = footer_get_statistics(footer, &name) else {
        return false;
    };
    let stats_out = unsafe { &mut *stats_out };
    stats_out.min = stats.min.map_or(ptr::null_mut(), |v| v.into_ptr());
    stats_out.max = stats.max.map_or(ptr::null_mut(), |v| v.into_ptr());
    stats_out.max_string_length = stats.max_string_length;
    stats_out.has_null = stats.has_null;
    stats_out.type_ = stats.logical_type.into_ptr();
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_initialize(
    global: *const c_void,
    file: *mut c_void,
    error: *mut cpp::duckdb_vx_error,
) -> bool {
    let global = unsafe { global.cast::<GlobalState>().as_ref() }.vortex_expect("null pointer");
    let file = unsafe { file.cast::<OpenFileReader>().as_mut() }.vortex_expect("null pointer");
    try_or(error, || reader_initialize(file, global))
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_bind_column_type(
    bind: *const c_void,
    index: usize,
) -> cpp::duckdb_logical_type {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    bind.columns[index].logical_type.as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_has_projection_expression(
    bind: *const c_void,
    index: usize,
) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    bind.columns[index].projection_expr.is_some()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_is_aggregate(bind: *const c_void) -> bool {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    !bind.aggregates.is_empty()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_try_initialize_scan(
    local: *mut c_void,
    file: *mut c_void,
) -> bool {
    let file = unsafe { file.cast::<OpenFileReader>().as_mut() }.vortex_expect("null pointer");
    let local = unsafe { local.cast::<LocalState>().as_mut() }.vortex_expect("null pointer");
    reader_try_initialize_scan(file, local)
}

/// Scans the next chunk. When the scan is blocked, the chunk is untouched and the tasks it waits
/// on are pushed to `tasks`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_scan(
    file: *const c_void,
    global: *const c_void,
    local: *mut c_void,
    chunk: cpp::duckdb_data_chunk,
    tasks: cpp::duckdb_vx_async_tasks,
    task: cpp::duckdb_vx_interrupt,
    error: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_scan_status {
    // The local state holds the scan state of its current file, so the file is not needed.
    let _ = file;
    let global = unsafe { global.cast::<GlobalState>().as_ref() }.vortex_expect("null pointer");
    let local = unsafe { local.cast::<LocalState>().as_mut() }.vortex_expect("null pointer");
    let chunk = unsafe { DataChunk::borrow_mut(chunk) };
    // SAFETY: C++ passes the calling task's interrupt state, or null when the scan cannot park.
    unsafe {
        scan_status(tasks, task, error, |waiting| {
            reader_scan(global, local, chunk, waiting)
        })
    }
}

/// Runs one scan call, reporting its outcome to DuckDB: the tasks it waits on go to `tasks`, and
/// an error or a panic to `error`.
///
/// # Safety
///
/// `task` must be null or the calling task's interrupt state, valid for the call, and `tasks`
/// and `error` must be valid for writes.
unsafe fn scan_status(
    tasks: cpp::duckdb_vx_async_tasks,
    task: cpp::duckdb_vx_interrupt,
    error: *mut cpp::duckdb_vx_error,
    scan: impl FnOnce(Waiting<'_>) -> VortexResult<ReaderScan>,
) -> cpp::duckdb_vx_scan_status {
    let task = unsafe { DuckDbTask::from_raw(task) };
    let waiting = match &task {
        Some(task) => Waiting::Park(task),
        None => Waiting::Block,
    };
    // A panic must not unwind into DuckDB, which aborts the process on a foreign exception.
    let scan = catch_unwind(AssertUnwindSafe(|| scan(waiting))).unwrap_or_else(|panic| {
        Err(vortex_err!(
            "the Vortex scan panicked: {}",
            panic_message(&*panic)
        ))
    });
    let scan = match scan {
        Ok(scan) => {
            unsafe { error.write(ptr::null_mut()) };
            scan
        }
        Err(err) => {
            let msg = err.to_string();
            unsafe { error.write(cpp::duckdb_vx_error_create(msg.as_ptr().cast(), msg.len())) };
            return cpp::duckdb_vx_scan_status::DUCKDB_VX_SCAN_FINISHED;
        }
    };
    match scan {
        ReaderScan::Finished => cpp::duckdb_vx_scan_status::DUCKDB_VX_SCAN_FINISHED,
        ReaderScan::HaveMoreOutput => cpp::duckdb_vx_scan_status::DUCKDB_VX_SCAN_HAVE_MORE_OUTPUT,
        ReaderScan::Blocked(IoWait::Reads(reads)) => {
            for read in reads {
                let io_size = read.io_size();
                push_io_task(tasks, read, io_size);
            }
            cpp::duckdb_vx_scan_status::DUCKDB_VX_SCAN_BLOCKED_ON_READS
        }
        ReaderScan::Blocked(IoWait::Parked) => cpp::duckdb_vx_scan_status::DUCKDB_VX_SCAN_PARKED,
    }
}

fn push_io_task(tasks: cpp::duckdb_vx_async_tasks, task: DuckDbReadTask, io_size: u64) {
    let task = Box::into_raw(Box::new(task));
    unsafe { cpp::duckdb_vx_async_tasks_push(tasks, task.cast(), io_size) };
}

/// Runs a task that [`duckdb_reader_scan`] pushed. A failed read fails the scans waiting on it,
/// not the task. A panic fails the task, and so the query, through `error`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_io_task_execute(
    task: *mut c_void,
    error: *mut cpp::duckdb_vx_error,
) {
    let task = unsafe { task.cast::<DuckDbReadTask>().as_mut() }.vortex_expect("null pointer");
    // A panic must not unwind into DuckDB, which aborts the process on a foreign exception.
    match catch_unwind(AssertUnwindSafe(|| task.execute())) {
        Ok(()) => unsafe { error.write(ptr::null_mut()) },
        Err(panic) => {
            let msg = format!("a Vortex read task panicked: {}", panic_message(&*panic));
            unsafe { error.write(cpp::duckdb_vx_error_create(msg.as_ptr().cast(), msg.len())) };
        }
    }
}

/// Frees a task that [`duckdb_reader_scan`] pushed. A read that never ran fails.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_io_task_free(task: *mut c_void) {
    drop(unsafe { Box::from_raw(task.cast::<DuckDbReadTask>()) });
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_get_progress_in_file(file: *const c_void) -> f64 {
    let file = unsafe { file.cast::<OpenFileReader>().as_ref() }.vortex_expect("null pointer");
    reader_get_progress_in_file(file)
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_finalize_scan(
    global: *const c_void,
    chunk: cpp::duckdb_data_chunk,
    error: *mut cpp::duckdb_vx_error,
) -> bool {
    let global = unsafe { global.cast::<GlobalState>().as_ref() }.vortex_expect("null pointer");
    let chunk = unsafe { DataChunk::borrow_mut(chunk) };
    try_or(error, || finalize_scan(global, chunk))
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_reader_finish_reading(
    global: *const c_void,
    local: *mut c_void,
) {
    let global = unsafe { global.cast::<GlobalState>().as_ref() }.vortex_expect("null pointer");
    let local = unsafe { local.cast::<LocalState>().as_mut() }.vortex_expect("null pointer");
    finish_reading(global, local);
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_function_bind_data_clone(
    bind: *const c_void,
) -> cpp::duckdb_vx_data {
    let bind = unsafe { bind.cast::<BindState>().as_ref() }.vortex_expect("null pointer");
    let copied_data = bind.clone();
    Data::from(Box::new(copied_data)).as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_copy_to_bind(
    column_names: *const *const c_char,
    column_name_count: usize,
    column_types: *const cpp::duckdb_logical_type,
    column_type_count: usize,
    error_out: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let column_names: Vec<String> =
        unsafe { std::slice::from_raw_parts(column_names, column_name_count.as_()) }
            .iter()
            .map(|name| {
                unsafe { CStr::from_ptr(name.cast()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();

    let column_types: Vec<&LogicalTypeRef> =
        unsafe { std::slice::from_raw_parts(column_types, column_type_count.as_()) }
            .iter()
            .map(|c| unsafe { LogicalType::borrow(*c) })
            .collect();

    try_or_null(error_out, || {
        let bind_data = copy_to_bind(&column_names, &column_types)?;
        Ok(Data::from(Box::new(bind_data)).as_ptr())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_copy_to_initialize_global(
    bind_data: *const c_void,
    file_path: *const c_char,
    error_out: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let file_path = unsafe { CStr::from_ptr(file_path) }
        .to_string_lossy()
        .into_owned();
    let bind_data = unsafe { bind_data.cast::<CopyFunctionBind>().as_ref() }
        .vortex_expect("bind_data null pointer");
    try_or_null(error_out, || {
        let bind_data = copy_to_initialize_global(bind_data, file_path)?;
        Ok(Data::from(Box::new(bind_data)).as_ptr())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_copy_to_sink(
    bind_data: *const c_void,
    global_data: *const c_void,
    data_chunk: cpp::duckdb_data_chunk,
    error_out: *mut cpp::duckdb_vx_error,
) {
    let bind_data = unsafe { bind_data.cast::<CopyFunctionBind>().as_ref() }
        .vortex_expect("bind_data null pointer");
    let global_data = unsafe { global_data.cast::<CopyFunctionGlobal>().as_ref() }
        .vortex_expect("bind_data null pointer");
    let data_chunk = unsafe { DataChunk::borrow_mut(data_chunk) };
    try_or(error_out, || {
        copy_to_sink(bind_data, global_data, data_chunk)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_copy_to_finalize(
    global_data: *mut c_void,
    error_out: *mut cpp::duckdb_vx_error,
) {
    let global_data = unsafe { global_data.cast::<CopyFunctionGlobal>().as_mut() }
        .vortex_expect("bind_data null pointer");
    try_or(error_out, || copy_to_finalize(global_data))
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_prepare_batch_new() -> cpp::duckdb_vx_data {
    Data::from(Box::new(CopyPreparedBatch::default())).as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_prepare_batch_push(
    bind: *const c_void,
    global: *const c_void,
    batch: *mut c_void,
    chunk: cpp::duckdb_data_chunk,
    error: *mut cpp::duckdb_vx_error,
) {
    let bind = unsafe { bind.cast::<CopyFunctionBind>().as_ref() }.vortex_expect("null pointer");
    let global =
        unsafe { global.cast::<CopyFunctionGlobal>().as_ref() }.vortex_expect("null pointer");
    let batch = unsafe { batch.cast::<CopyPreparedBatch>().as_mut() }.vortex_expect("null pointer");
    let chunk = unsafe { DataChunk::borrow_mut(chunk) };
    try_or(error, || prepare_batch_push(bind, global, batch, chunk))
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_request_tasks(
    global: *const c_void,
    count: usize,
) -> usize {
    let global =
        unsafe { global.cast::<CopyFunctionGlobal>().as_ref() }.vortex_expect("null pointer");
    request_tasks(global, count)
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_run_tasks(global: *const c_void) {
    let global =
        unsafe { global.cast::<CopyFunctionGlobal>().as_ref() }.vortex_expect("null pointer");
    run_tasks(global)
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_flush_batch(
    global: *const c_void,
    batch: *const c_void,
    error: *mut cpp::duckdb_vx_error,
) {
    let global =
        unsafe { global.cast::<CopyFunctionGlobal>().as_ref() }.vortex_expect("null pointer");
    let batch = unsafe { batch.cast::<CopyPreparedBatch>().as_ref() }.vortex_expect("null pointer");
    try_or(error, || flush_batch(global, batch))
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_get_written_file_statistics(
    global_data: *const c_void,
    out: *mut cpp::duckdb_vx_written_file_statistics,
) -> bool {
    let global_data = unsafe { global_data.cast::<CopyFunctionGlobal>().as_ref() }
        .vortex_expect("global_data null pointer");
    let Some(stats) = written_file_stats(global_data) else {
        return false;
    };
    let out = unsafe { &mut *out };
    out.row_count = stats.row_count;
    out.file_size_bytes = stats.file_size_bytes;
    out.footer_size_bytes = stats.footer_size_bytes;
    out.num_columns = stats.num_columns as u64;
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_copy_function_get_written_column_statistics(
    global_data: *const c_void,
    column_index: usize,
    out: *mut cpp::duckdb_vx_written_column_statistics,
    error_out: *mut cpp::duckdb_vx_error,
) -> bool {
    let global_data = unsafe { global_data.cast::<CopyFunctionGlobal>().as_ref() }
        .vortex_expect("global_data null pointer");
    try_or(error_out, || {
        let Some(stats) = written_column_stats(global_data, column_index)? else {
            return Ok(false);
        };
        let out = unsafe { &mut *out };
        out.column_key = Value::from(stats.column_key.as_str()).into_ptr();
        out.min = stats.min.map_or(ptr::null_mut(), |v| v.into_ptr());
        out.max = stats.max.map_or(ptr::null_mut(), |v| v.into_ptr());
        out.has_null_count = stats.null_count.is_some();
        out.null_count = stats.null_count.unwrap_or(0);
        out.num_values = stats.num_values;
        out.has_column_size = stats.column_size_bytes.is_some();
        out.column_size_bytes = stats.column_size_bytes.unwrap_or(0);
        out.has_nan_stat = stats.has_nan.is_some();
        out.contains_nan = stats.has_nan.unwrap_or(false);
        Ok(true)
    })
}

/// Binds `vortex_table_scan` over the `count` files at `paths`, whose lengths are `path_lens`,
/// adding the table's columns to `result`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_bind(
    paths: *const *const c_char,
    path_lens: *const usize,
    count: usize,
    result: cpp::duckdb_bind_result,
    error_out: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let mut result = unsafe { BindResult::own(result) };
    try_or_null(error_out, || {
        let paths = (0..count)
            .map(|i| {
                let path = unsafe {
                    std::slice::from_raw_parts(
                        paths.add(i).read().cast::<u8>(),
                        path_lens.add(i).read(),
                    )
                };
                str::from_utf8(path)
                    .map(str::to_owned)
                    .map_err(|_| vortex_err!("invalid utf-8"))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let table = table_scan_bind(paths, &mut result)?;
        Ok(Data::from(Box::new(table)).as_ptr())
    })
}

/// The scan bind state inside a table scan's bind state, which the `duckdb_table_function_*`
/// pushdowns take. It lives as long as the table's.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_bind_state(table: *mut c_void) -> *mut c_void {
    let table = unsafe { table.cast::<TableBindState>().as_mut() }.vortex_expect("null pointer");
    (&raw mut table.bind).cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_bind_clone(
    table: *const c_void,
) -> cpp::duckdb_vx_data {
    let table = unsafe { table.cast::<TableBindState>().as_ref() }.vortex_expect("null pointer");
    Data::from(Box::new(table.clone())).as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_file_count(table: *const c_void) -> u64 {
    let table = unsafe { table.cast::<TableBindState>().as_ref() }.vortex_expect("null pointer");
    table.file_count()
}

/// Opens the table's one scan. `init_input.bind_data` is the table's scan bind state.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_init_global(
    table: *const c_void,
    init_input: *const cpp::duckdb_vx_tfunc_init_input,
    error_out: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_data {
    let table = unsafe { table.cast::<TableBindState>().as_ref() }.vortex_expect("null pointer");
    let init_input =
        TableInitInput::new(unsafe { init_input.as_ref() }.vortex_expect("null pointer"));
    try_or_null(error_out, || {
        let global = table_scan_init_global(table, &init_input)?;
        Ok(Data::from(Box::new(global)).as_ptr())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_max_threads(global: *const c_void) -> u64 {
    let global =
        unsafe { global.cast::<TableGlobalState>().as_ref() }.vortex_expect("null pointer");
    global.max_threads()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_progress(global: *const c_void) -> f64 {
    let global =
        unsafe { global.cast::<TableGlobalState>().as_ref() }.vortex_expect("null pointer");
    global.progress()
}

#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_init_local(
    table: *const c_void,
    global: *const c_void,
) -> cpp::duckdb_vx_data {
    let table = unsafe { table.cast::<TableBindState>().as_ref() }.vortex_expect("null pointer");
    let global =
        unsafe { global.cast::<TableGlobalState>().as_ref() }.vortex_expect("null pointer");
    Data::from(Box::new(table_scan_init_local(table, global))).as_ptr()
}

/// Scans the next chunk of the thread's worker. When the scan is blocked, the chunk is untouched
/// and the tasks it waits on are pushed to `tasks`.
#[unsafe(no_mangle)]
pub unsafe extern "C-unwind" fn duckdb_table_scan_scan(
    global: *const c_void,
    local: *mut c_void,
    chunk: cpp::duckdb_data_chunk,
    tasks: cpp::duckdb_vx_async_tasks,
    task: cpp::duckdb_vx_interrupt,
    error: *mut cpp::duckdb_vx_error,
) -> cpp::duckdb_vx_scan_status {
    let global =
        unsafe { global.cast::<TableGlobalState>().as_ref() }.vortex_expect("null pointer");
    let local = unsafe { local.cast::<TableLocalState>().as_mut() }.vortex_expect("null pointer");
    let chunk = unsafe { DataChunk::borrow_mut(chunk) };
    // SAFETY: C++ passes the calling task's interrupt state, or null when the scan cannot park.
    unsafe {
        scan_status(tasks, task, error, |waiting| {
            table_scan_scan(global, local, chunk, waiting)
        })
    }
}
