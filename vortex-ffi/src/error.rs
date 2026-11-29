// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::ptr;
use std::sync::Arc;

use vortex::error::VortexResult;

use crate::box_wrapper;
use crate::string::vx_view;

/// Error category for vx_error.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum vx_error_code {
    /// An error returned by Vortex
    VX_ERROR_CODE_OTHER = 0,
    // 1 to 8, 10 and 11 are retired. They classified Vortex errors, which no longer carry a
    // classification. Leaving them unused keeps VX_ERROR_CODE_PANIC stable.
    /// Panic inside FFI
    VX_ERROR_CODE_PANIC = 9,
}

pub(crate) struct VortexFFIError {
    message: Arc<str>,
    code: vx_error_code,
}

box_wrapper!(
    /// The error structure populated by fallible Vortex C functions.
    VortexFFIError,
    vx_error
);

fn vx_error_new_with_code(message: &str, code: vx_error_code) -> *mut vx_error {
    vx_error::new(VortexFFIError {
        message: message.into(),
        code,
    })
}

/// Write an error message to `error` which has not been populated before.
/// A null `error` pointer discards the message.
pub(crate) fn write_error(error: *mut *mut vx_error, message: &str) {
    write_error_with_code(error, message, vx_error_code::VX_ERROR_CODE_OTHER);
}

fn write_error_with_code(error: *mut *mut vx_error, message: &str, code: vx_error_code) {
    if error.is_null() {
        return;
    }
    unsafe { error.write(vx_error_new_with_code(message, code)) };
}

/// Clear `*error_out` to null unless `error_out` itself is null.
fn clear_error(error_out: *mut *mut vx_error) {
    if error_out.is_null() {
        return;
    }
    unsafe { error_out.write(ptr::null_mut()) };
}

/// Convert a panic payload into the message stored in an FFI error.
fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        format!("panic in Vortex FFI function: {message}")
    } else if let Some(message) = payload.downcast_ref::<String>() {
        format!("panic in Vortex FFI function: {message}")
    } else {
        "panic in Vortex FFI function".to_string()
    }
}

#[inline]
pub fn try_or_default<T: Default>(
    error_out: *mut *mut vx_error,
    function: impl FnOnce() -> VortexResult<T>,
) -> T {
    match catch_unwind(AssertUnwindSafe(function)) {
        Ok(Ok(value)) => {
            clear_error(error_out);
            value
        }
        Ok(Err(err)) => {
            write_error(error_out, &err.to_string());
            T::default()
        }
        Err(payload) => {
            write_error_with_code(
                error_out,
                &panic_message(payload.as_ref()),
                vx_error_code::VX_ERROR_CODE_PANIC,
            );
            T::default()
        }
    }
}

/// Run `function`, returning its value on success and `error_value` on failure.
///
/// `error_out` may be null, in which case error details are discarded. When it is non-null,
/// `*error_out` is cleared to null on success and set to an owned `vx_error` on failure.
pub fn try_or<T>(
    error_out: *mut *mut vx_error,
    error_value: T,
    function: impl FnOnce() -> VortexResult<T>,
) -> T {
    match catch_unwind(AssertUnwindSafe(function)) {
        Ok(Ok(value)) => {
            clear_error(error_out);
            value
        }
        Ok(Err(err)) => {
            write_error(error_out, &err.to_string());
            error_value
        }
        Err(payload) => {
            write_error_with_code(
                error_out,
                &panic_message(payload.as_ref()),
                vx_error_code::VX_ERROR_CODE_PANIC,
            );
            error_value
        }
    }
}

/// Run `function` across an `extern "C"` boundary without unwinding.
///
/// If `function` panics, logs the panic message and returns `fallback`.
#[inline]
pub(crate) fn catch_or<T>(fallback: T, function: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(function)) {
        Ok(value) => value,
        Err(payload) => {
            tracing::error!("{}", panic_message(payload.as_ref()));
            fallback
        }
    }
}

/// Return a message view borrowed from `error`.
///
/// # Safety
///
/// `error` must be a non-null, live `vx_error` handle and remain live while the view is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_error_message(error: *const vx_error) -> vx_view {
    catch_or(vx_view::null(), || {
        let Ok(error) = vx_error::try_as_ref(error) else {
            return vx_view::null();
        };
        vx_view::from_str(&error.message)
    })
}

/// Return category code for "error".
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_error_get_code(error: *const vx_error) -> vx_error_code {
    catch_or(vx_error_code::VX_ERROR_CODE_OTHER, || {
        let Ok(error) = vx_error::try_as_ref(error) else {
            return vx_error_code::VX_ERROR_CODE_OTHER;
        };
        error.code
    })
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use vortex::error::vortex_err;

    use super::*;
    use crate::error::vx_error_free;

    #[test]
    fn test_try_or_null_error_out() {
        // A null error_out must be tolerated on both the success and failure paths.
        assert_eq!(try_or(ptr::null_mut(), -1, || Ok(42)), 42);
        assert_eq!(try_or(ptr::null_mut(), -1, || Err(vortex_err!("boom"))), -1);
    }

    #[test]
    fn test_try_or_default_null_error_out() {
        assert_eq!(try_or_default(ptr::null_mut(), || Ok(42)), 42);
        assert_eq!(
            try_or_default::<i32>(ptr::null_mut(), || Err(vortex_err!("boom"))),
            0
        );
    }

    #[test]
    fn test_try_or_writes_and_clears_error_out() {
        let mut error: *mut vx_error = ptr::null_mut();

        assert_eq!(try_or(&raw mut error, -1, || Err(vortex_err!("boom"))), -1);
        assert!(!error.is_null());
        unsafe { vx_error_free(error) };

        assert_eq!(try_or(&raw mut error, -1, || Ok(42)), 42);
        assert!(error.is_null());
    }

    #[test]
    fn test_try_or_catches_panic() {
        let mut error: *mut vx_error = ptr::null_mut();

        assert_eq!(try_or(&raw mut error, -1, || panic!("boom")), -1);
        assert!(!error.is_null());
        let message = unsafe { vx_error_message(error) };
        assert_eq!(
            unsafe { message.as_str() }.unwrap(),
            "panic in Vortex FFI function: boom"
        );
        unsafe { vx_error_free(error) };
    }

    #[test]
    fn test_error_codes() {
        let mut error: *mut vx_error = ptr::null_mut();

        assert_eq!(
            try_or(&raw mut error, -1, || Err::<i32, _>(vortex_err!(
                "index {} out of bounds from {} to {}",
                5,
                0,
                3
            ))),
            -1
        );
        assert_eq!(
            unsafe { vx_error_get_code(error) },
            vx_error_code::VX_ERROR_CODE_OTHER
        );
        unsafe { vx_error_free(error) };

        assert_eq!(try_or(&raw mut error, -1, || panic!("panic")), -1);
        assert_eq!(
            unsafe { vx_error_get_code(error) },
            vx_error_code::VX_ERROR_CODE_PANIC
        );
        unsafe { vx_error_free(error) };
    }
}
