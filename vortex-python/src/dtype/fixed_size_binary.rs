// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Python binding for fixed-size binary dtypes.
//!
//! The dtype describes opaque bytes. It does not attach meaning to a particular width.

use pyo3::PyRef;
use pyo3::pyclass;
use pyo3::pymethods;
use vortex::error::VortexExpect;

use crate::dtype::PyDType;

/// A data type for opaque byte strings of one fixed length.
#[pyclass(name = "FixedSizeBinaryDType", module = "vortex", extends=PyDType, frozen)]
pub(crate) struct PyFixedSizeBinaryDType;

#[pymethods]
impl PyFixedSizeBinaryDType {
    /// The number of bytes in each non-null value.
    #[getter]
    fn byte_width(slf: PyRef<Self>) -> u32 {
        slf.as_ref()
            .inner()
            .as_fixed_size_binary_opt()
            .vortex_expect("PyDType::init assigns this subclass only to fixed-size binary dtypes")
    }
}
