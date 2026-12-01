// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! WASM-compatible fuzz target for array operations.
//!
//! This target is designed to work with wasmfuzz and exports:
//! - `LLVMFuzzerTestOneInput` - the fuzzing entry point
//! - `wasmfuzz_malloc` / `wasmfuzz_free` - memory allocation for wasmfuzz to pass input data

use std::alloc::Layout;
use std::alloc::alloc;
use std::alloc::dealloc;
use std::ptr;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use vortex_error::vortex_panic;
use vortex_fuzz::array::FuzzArrayAction;
use vortex_fuzz::array::run_fuzz_action;
use vortex_fuzz::error::VortexFuzzResult;

const WASMFUZZ_ALIGN: usize = 8;

/// Allocate memory for wasmfuzz to pass input data.
///
/// # Safety
///
/// Returns a pointer to allocated memory of at least `size` bytes, or null on failure or when
/// `size == 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasmfuzz_malloc(size: usize) -> *mut u8 {
    if size == 0 {
        return ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(size, WASMFUZZ_ALIGN) else {
        return ptr::null_mut();
    };
    // SAFETY: `size > 0`, so `layout` has non-zero size.
    unsafe { alloc(layout) }
}

/// Free memory allocated by `wasmfuzz_malloc`.
///
/// # Safety
///
/// `ptr` must be null or have been allocated by `wasmfuzz_malloc` with the same `size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wasmfuzz_free(ptr: *mut u8, size: usize) {
    if ptr.is_null() || size == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size, WASMFUZZ_ALIGN) {
        // SAFETY: `ptr` is non-null, `size > 0`, and the caller guarantees `ptr` was allocated
        // by `wasmfuzz_malloc` with this exact `layout`.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Convert a raw `(data, size)` buffer into a byte slice without triggering UB on null/empty inputs.
///
/// # Safety
///
/// When `0 < size <= isize::MAX as usize` and `data` is non-null, `data` must be valid for reads
/// of `size` initialized bytes for `'a` and must not be mutated during `'a`.
unsafe fn input_slice<'a>(data: *const u8, size: usize) -> Option<&'a [u8]> {
    if size == 0 {
        return Some(&[]);
    }
    if data.is_null() || isize::try_from(size).is_err() {
        return None;
    }
    // SAFETY: `size` is in `1..=isize::MAX`, `data` is non-null, `u8` has alignment 1, and the
    // caller guarantees `data` points to `size` valid initialized bytes.
    Some(unsafe { std::slice::from_raw_parts(data, size) })
}

fn handle_fuzz_result(result: VortexFuzzResult<bool>) -> i32 {
    match result {
        Ok(true) => 0,
        Ok(false) => -1,
        Err(e) => vortex_panic!("{e}"),
    }
}

/// The entry point for wasmfuzz.
///
/// Returns 0 to keep the input in the corpus, -1 to reject it, and panics (trapping in WASM)
/// if a fuzz assertion fails.
///
/// # Safety
///
/// When `0 < size <= isize::MAX as usize` and `data` is non-null, the caller must ensure that
/// `data` points to a valid initialized memory region of at least `size` bytes that is not
/// mutated for the duration of the call. This is guaranteed by wasmfuzz when calling this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn LLVMFuzzerTestOneInput(data: *const u8, size: usize) -> i32 {
    // SAFETY: Forwarded from the caller's contract for `LLVMFuzzerTestOneInput`.
    let Some(slice) = (unsafe { input_slice(data, size) }) else {
        return -1;
    };

    let mut u = Unstructured::new(slice);
    let Ok(fuzz_action) = FuzzArrayAction::arbitrary(&mut u) else {
        return -1;
    };

    handle_fuzz_result(run_fuzz_action(fuzz_action))
}

fn main() {}
