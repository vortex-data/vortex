// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::any::Any;
use std::error::Error;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::ptr;
use std::sync::Arc;

use vortex::error::VortexError;
use vortex::error::VortexResult;

use crate::box_wrapper;
use crate::string::vx_view;

/// Error category for vx_error.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum vx_error_code {
    /// All other errors
    VX_ERROR_CODE_OTHER = 0,
    /// Index out of bounds
    VX_ERROR_CODE_OUT_OF_BOUNDS = 1,
    /// Compute kernel execute error
    VX_ERROR_CODE_COMPUTE = 2,
    /// An invalid argument was provided.
    VX_ERROR_CODE_INVALID_ARGUMENT = 3,
    /// Serialization/deserialization error
    VX_ERROR_CODE_SERIALIZATION = 4,
    /// Unimplemented function
    VX_ERROR_CODE_NOT_IMPLEMENTED = 5,
    /// Type mismatch
    VX_ERROR_CODE_MISMATCHED_TYPES = 6,
    /// Assertion failed
    VX_ERROR_CODE_ASSERTION_FAILED = 7,
    /// IO error
    VX_ERROR_CODE_IO = 8,
    /// Panic inside FFI
    VX_ERROR_CODE_PANIC = 9,
}

pub(crate) fn invalid_argument(message: impl Into<Box<dyn Error + Send + Sync>>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message)
}

#[derive(Debug)]
pub(crate) struct ClassifiedError(pub(crate) vx_error_code, pub(crate) VortexError);

impl fmt::Display for ClassifiedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.1.fmt(f)
    }
}

impl Error for ClassifiedError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.1)
    }
}

fn error_code(error: &VortexError) -> vx_error_code {
    let mut source = error.source();
    while let Some(err) = source {
        if let Some(error) = err.downcast_ref::<ClassifiedError>() {
            return error.0;
        }
        if let Some(error) = err.downcast_ref::<std::io::Error>() {
            return if error.kind() == std::io::ErrorKind::InvalidInput {
                vx_error_code::VX_ERROR_CODE_INVALID_ARGUMENT
            } else {
                vx_error_code::VX_ERROR_CODE_IO
            };
        }
        source = err.source();
    }
    vx_error_code::VX_ERROR_CODE_OTHER
}

pub(crate) struct VortexFFIError {
    message: Arc<str>,
    code: vx_error_code,
    // External errors can own foreign failure tokens. Keep them alive until vx_error_free.
    _cause: Option<VortexError>,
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
        _cause: None,
    })
}

fn write_vortex_error(error_out: *mut *mut vx_error, error: VortexError) {
    if error_out.is_null() {
        return;
    }
    let owned = vx_error::new(VortexFFIError {
        message: error.to_string().into(),
        code: error_code(&error),
        _cause: Some(error),
    });
    unsafe { error_out.write(owned) };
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
            write_vortex_error(error_out, err);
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
            write_vortex_error(error_out, err);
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

/// Return a message view borrowed from `error`.
///
/// # Safety
///
/// `error` must be a non-null, live `vx_error` handle and remain live while the view is used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_error_message(error: *const vx_error) -> vx_view {
    let Ok(error) = vx_error::try_as_ref(error) else {
        return vx_view::null();
    };
    vx_view::from_str(&error.message)
}

/// Return the error category, or VX_ERROR_CODE_OTHER for a NULL handle.
///
/// # Safety
///
/// A non-NULL `error` must be a live `vx_error` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vx_error_get_code(error: *const vx_error) -> vx_error_code {
    let Ok(error) = vx_error::try_as_ref(error) else {
        return vx_error_code::VX_ERROR_CODE_OTHER;
    };
    error.code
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
