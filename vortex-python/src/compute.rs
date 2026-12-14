// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Element-wise compute and aggregates that run on encoded arrays.
//!
//! These functions back `vortex.numpy`. The element-wise functions build lazy arrays and run the
//! optimizer's reduce rules, so an operation against a constant can be pushed into an encoding
//! (for example into the values of a dictionary or of a run-end array) without decoding it. The
//! aggregates dispatch to the per-encoding aggregate kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use vortex::aggregate_fn::NumericalAggregateOpts;
use vortex::aggregates::is_constant::is_constant as vx_is_constant;
use vortex::aggregates::min_max::min_max as vx_min_max;
use vortex::aggregates::sum::sum as vx_sum;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::BoolArray;
use vortex::array::arrays::ConstantArray;
use vortex::array::arrays::bool::BoolArrayExt;
use vortex::array::builtins::ArrayBuiltins;
use vortex::array::optimizer::ArrayOptimizer;
use vortex::error::VortexResult;
use vortex::scalar::NumericOperator;
use vortex::scalar_fn::builtin::operators::BooleanOperator;
use vortex::scalar_fn::builtin::operators::CompareMode;
use vortex::scalar_fn::builtin::operators::CompareOperator;

use crate::arrays::PyArrayRef;
use crate::dtype::PyDType;
use crate::error::PyVortexResult;
use crate::install_module;
use crate::scalar::PyScalar;
use crate::scalar::factory::scalar_helper;
use crate::session::session;

pub(crate) fn init(py: Python, parent: &Bound<PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "compute")?;
    parent.add_submodule(&m)?;
    install_module("vortex._lib.compute", &m)?;

    m.add_function(wrap_pyfunction!(numeric, &m)?)?;
    m.add_function(wrap_pyfunction!(compare, &m)?)?;
    m.add_function(wrap_pyfunction!(boolean, &m)?)?;
    m.add_function(wrap_pyfunction!(not_, &m)?)?;
    m.add_function(wrap_pyfunction!(cast, &m)?)?;
    m.add_function(wrap_pyfunction!(filter, &m)?)?;
    m.add_function(wrap_pyfunction!(optimize, &m)?)?;
    m.add_function(wrap_pyfunction!(canonicalize, &m)?)?;
    m.add_function(wrap_pyfunction!(sum, &m)?)?;
    m.add_function(wrap_pyfunction!(min_max, &m)?)?;
    m.add_function(wrap_pyfunction!(is_constant, &m)?)?;

    Ok(())
}

/// Turn the two operands into arrays. Arrays pass through, and a Python value becomes a constant
/// array with the dtype of the other operand, which must be an array.
fn operands(lhs: &Bound<'_, PyAny>, rhs: &Bound<'_, PyAny>) -> PyVortexResult<(ArrayRef, ArrayRef)> {
    let lhs_array = lhs.extract::<PyArrayRef>().ok().map(PyArrayRef::into_inner);
    let rhs_array = rhs.extract::<PyArrayRef>().ok().map(PyArrayRef::into_inner);
    match (lhs_array, rhs_array) {
        (Some(lhs), Some(rhs)) => Ok((lhs, rhs)),
        (Some(lhs), None) => {
            let scalar = scalar_helper(rhs, Some(lhs.dtype()))?;
            let rhs = ConstantArray::new(scalar, lhs.len()).into_array();
            Ok((lhs, rhs))
        }
        (None, Some(rhs)) => {
            let scalar = scalar_helper(lhs, Some(rhs.dtype()))?;
            let lhs = ConstantArray::new(scalar, rhs.len()).into_array();
            Ok((lhs, rhs))
        }
        (None, None) => Err(PyValueError::new_err("at least one operand must be an array").into()),
    }
}

fn optimized(array: VortexResult<ArrayRef>) -> PyVortexResult<PyArrayRef> {
    Ok(PyArrayRef::from(array?.optimize_ctx(session())?))
}

/// Lazily apply ``add``, ``sub``, ``mul`` or ``div`` to two arrays, or to an array and a value
/// on either side.
#[pyfunction]
pub fn numeric(lhs: Bound<'_, PyAny>, rhs: Bound<'_, PyAny>, op: &str) -> PyVortexResult<PyArrayRef> {
    let (lhs, rhs) = operands(&lhs, &rhs)?;
    let op = match op {
        "add" => NumericOperator::Add,
        "sub" => NumericOperator::Sub,
        "mul" => NumericOperator::Mul,
        "div" => NumericOperator::Div,
        other => return Err(PyValueError::new_err(format!("unknown numeric op {other}")).into()),
    };
    optimized(lhs.numeric(rhs, op))
}

/// Lazily compare two arrays, or an array and a value, under the total order of floats.
#[pyfunction]
pub fn compare(lhs: Bound<'_, PyAny>, rhs: Bound<'_, PyAny>, op: &str) -> PyVortexResult<PyArrayRef> {
    let (lhs, rhs) = operands(&lhs, &rhs)?;
    let op = match op {
        "eq" => CompareOperator::Eq,
        "not_eq" => CompareOperator::NotEq,
        "lt" => CompareOperator::Lt,
        "lt_eq" => CompareOperator::Lte,
        "gt" => CompareOperator::Gt,
        "gt_eq" => CompareOperator::Gte,
        other => return Err(PyValueError::new_err(format!("unknown compare op {other}")).into()),
    };
    optimized(lhs.compare(rhs, op, CompareMode::TOTAL_ORDER))
}

/// Lazily combine two boolean arrays with ``and`` or ``or``.
#[pyfunction]
pub fn boolean(lhs: Bound<'_, PyAny>, rhs: Bound<'_, PyAny>, op: &str) -> PyVortexResult<PyArrayRef> {
    let (lhs, rhs) = operands(&lhs, &rhs)?;
    let op = match op {
        "and" => BooleanOperator::And,
        "or" => BooleanOperator::Or,
        other => return Err(PyValueError::new_err(format!("unknown boolean op {other}")).into()),
    };
    optimized(lhs.boolean(rhs, op))
}

/// Lazily negate a boolean array.
#[pyfunction(name = "not_")]
pub fn not_(array: PyArrayRef) -> PyVortexResult<PyArrayRef> {
    optimized(array.into_inner().not())
}

/// Lazily cast an array to another dtype.
#[pyfunction]
pub fn cast(array: PyArrayRef, dtype: PyDType) -> PyVortexResult<PyArrayRef> {
    optimized(array.into_inner().cast(dtype.inner().clone()))
}

/// Keep the rows where ``mask`` is true, without decoding the array.
///
/// The mask is evaluated, then the filter is pushed into the array's encoding where a kernel
/// exists: a dictionary filters its codes, a run-end array its runs.
#[pyfunction]
pub fn filter(py: Python, array: PyArrayRef, mask: PyArrayRef) -> PyVortexResult<PyArrayRef> {
    let array = array.into_inner();
    let mask = mask.into_inner();
    let filtered = py.detach(move || -> VortexResult<ArrayRef> {
        let mut ctx = session().create_execution_ctx();
        let mask = mask
            .execute::<BoolArray>(&mut ctx)?
            .to_mask_fill_null_false(&mut ctx)?;
        array.filter(mask)?.optimize_ctx(session())
    })?;
    Ok(PyArrayRef::from(filtered))
}

/// Run the optimizer's reduce rules on an array.
#[pyfunction]
pub fn optimize(array: PyArrayRef) -> PyVortexResult<PyArrayRef> {
    optimized(Ok(array.into_inner()))
}

/// Decode an array into its canonical, uncompressed form.
#[pyfunction]
pub fn canonicalize(py: Python, array: PyArrayRef) -> PyVortexResult<PyArrayRef> {
    let array = array.into_inner();
    let canonical = py.detach(move || -> VortexResult<ArrayRef> {
        let mut ctx = session().create_execution_ctx();
        Ok(array.execute::<Canonical>(&mut ctx)?.into_array())
    })?;
    Ok(PyArrayRef::from(canonical))
}

/// The sum of the non-null values of an array.
#[pyfunction]
pub fn sum<'py>(py: Python<'py>, array: PyArrayRef) -> PyVortexResult<Bound<'py, PyScalar>> {
    let array = array.into_inner();
    let result = py.detach(move || vx_sum(&array, &mut session().create_execution_ctx()))?;
    Ok(PyScalar::init(py, result)?)
}

/// The minimum and maximum non-null values of an array, or ``None`` if it has none.
#[pyfunction]
pub fn min_max<'py>(
    py: Python<'py>,
    array: PyArrayRef,
) -> PyVortexResult<Option<(Bound<'py, PyScalar>, Bound<'py, PyScalar>)>> {
    let array = array.into_inner();
    let result = py.detach(move || {
        vx_min_max(
            &array,
            &mut session().create_execution_ctx(),
            NumericalAggregateOpts::default(),
        )
    })?;
    result
        .map(|r| Ok((PyScalar::init(py, r.min)?, PyScalar::init(py, r.max)?)))
        .transpose()
}

/// Whether every value of an array is equal.
#[pyfunction]
pub fn is_constant(py: Python, array: PyArrayRef) -> PyVortexResult<bool> {
    let array = array.into_inner();
    Ok(py.detach(move || vx_is_constant(&array, &mut session().create_execution_ctx()))?)
}
