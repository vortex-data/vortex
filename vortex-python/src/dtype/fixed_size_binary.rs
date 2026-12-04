// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Python access to the width of a fixed-size binary dtype.

use pyo3::PyRef;
use pyo3::pyclass;
use pyo3::pymethods;
use vortex::dtype::DType;
use vortex::error::vortex_panic;

use crate::dtype::PyDType;

/// A data type for opaque byte strings of one fixed length.
#[pyclass(name = "FixedSizeBinaryDType", module = "vortex", extends=PyDType, frozen)]
pub(crate) struct PyFixedSizeBinaryDType;

#[pymethods]
impl PyFixedSizeBinaryDType {
    /// The number of bytes in each non-null value.
    #[getter]
    fn byte_width(slf: PyRef<Self>) -> u32 {
        let DType::FixedSizeBinary(byte_width, _) = slf.as_ref().inner() else {
            vortex_panic!("PyDType::init only assigns this subclass to fixed-size binary dtypes");
        };

        *byte_width
    }
}
