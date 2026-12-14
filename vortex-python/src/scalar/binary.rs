// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use pyo3::pyclass;
use vortex::scalar::BinaryScalar;

use crate::scalar::PyScalar;
use crate::scalar::ScalarSubclass;

/// A scalar that stores variable-length or fixed-length bytes.
#[pyclass(name = "BinaryScalar", module = "vortex", extends=PyScalar, frozen)]
pub(crate) struct PyBinaryScalar;

// TODO(ngates): implement buffer protocol
impl ScalarSubclass for PyBinaryScalar {
    type Scalar<'a> = BinaryScalar<'a>;
}
