// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Device allocation errors must bypass CPU decoder fallback.

use std::error::Error;
use std::fmt;

use vortex::error::VortexError;
use vortex::error::vortex_err;
use vortex_cuda_driver::DriverError;
use vortex_cuda_driver::sys;

/// A device allocation failure, retaining its original error and any host-pool failure token.
#[derive(Debug)]
pub struct DeviceAllocationFailure {
    source: Box<dyn Error + Send + Sync>,
}

impl DeviceAllocationFailure {
    /// Retains the allocation error as a source, including its display text and owned resources.
    pub fn new(source: impl Error + Send + Sync + 'static) -> Self {
        Self {
            source: Box::new(source),
        }
    }

    pub(crate) fn wrap(error: VortexError) -> VortexError {
        let mut source: &(dyn Error + 'static) = &error;
        loop {
            if source.is::<Self>() {
                return error;
            }
            match source.source() {
                Some(next) => source = next,
                None => break,
            }
        }
        vortex_err!(External: Self::new(error))
    }

    pub(crate) fn is_in(mut error: &(dyn Error + 'static)) -> bool {
        loop {
            if error.is::<Self>()
                || error
                    .downcast_ref::<DriverError>()
                    .is_some_and(|error| error.0 == sys::cudaError_enum::CUDA_ERROR_OUT_OF_MEMORY)
            {
                return true;
            }
            match error.source() {
                Some(source) => error = source,
                None => return false,
            }
        }
    }
}

impl fmt::Display for DeviceAllocationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "device allocation failed: {}", self.source)
    }
}

impl Error for DeviceAllocationFailure {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.source.as_ref())
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn test_allocation_failure_survives_error_sources() {
        let error = DeviceAllocationFailure::wrap(vortex_err!("[vortex_pool_failure=17]"));
        let error = error.with_context("child decoder");
        let error = vortex_err!(External: error).with_context("parent decoder");
        assert!(DeviceAllocationFailure::is_in(&error));
        assert!(error.to_string().contains("[vortex_pool_failure=17]"));
        assert!(!DeviceAllocationFailure::is_in(&vortex_err!(
            "No CUDA kernel"
        )));
    }

    #[test]
    fn test_cuda_oom_survives_error_sources() {
        let error =
            vortex_err!(External: DriverError(sys::cudaError_enum::CUDA_ERROR_OUT_OF_MEMORY));
        let error = error.with_context("GPU dispatch");
        assert!(DeviceAllocationFailure::is_in(&error));
        let wrapped = DeviceAllocationFailure::wrap(error);
        assert!(wrapped.source().unwrap().is::<DeviceAllocationFailure>());
        let error =
            vortex_err!(External: DriverError(sys::cudaError_enum::CUDA_ERROR_INVALID_VALUE));
        assert!(!DeviceAllocationFailure::is_in(&error));
    }
}
