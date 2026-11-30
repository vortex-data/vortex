// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::array::ArrayDataRef;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::matcher::Matcher;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar_fn::builtin::cast::Cast;

/// Reduce rule for cast: restructure the array without reading buffers.
///
/// Encodings implement this to push cast operations through their structure.
/// For example, RunEnd pushes cast down to its values array, ZigZag transforms
/// the target dtype to unsigned and pushes to its encoded array.
///
/// Returns `Ok(None)` if the rule doesn't apply to this array/dtype combination.
///
/// # Nullability
///
/// A cast to a non-nullable dtype **must** fail when the array has a null row. A rule cannot
/// execute, so it handles this in one of two ways:
///
/// - It builds a new [`Validity`], as [`Primitive`] does. It **must** return `Ok(None)` when
///   [`Validity::trivially_cast_nullability`] does, and the encoding implements [`CastKernel`] for
///   that case.
/// - It pushes the cast into the children that hold its validity, as FoR does, and the casts of
///   those children check the nulls. Every null in those children **must** reach a row of the
///   array. The values of [`Dict`] break this with nulls that no code references.
///
/// [`test_cast_conformance`] checks both forms with a partially valid array.
///
/// [`Primitive`]: crate::arrays::Primitive
/// [`Dict`]: crate::arrays::Dict
/// [`Validity`]: crate::validity::Validity
/// [`Validity::trivially_cast_nullability`]: crate::validity::Validity::trivially_cast_nullability
/// [`test_cast_conformance`]: crate::compute::conformance::cast::test_cast_conformance
pub trait CastReduce: VTable {
    fn cast(array: ArrayView<'_, Self>, dtype: &DType) -> VortexResult<Option<ArrayRef>>;

    /// Returns whether [`cast`](Self::cast) converts arrays of `source` to `target`, when `Self`
    /// is the canonical encoding of `source`. See [`CastKernel::supports`].
    fn supports(_source: &DType, _target: &DType) -> bool {
        false
    }
}

/// Execute kernel for cast: perform the actual value conversion, potentially reading buffers.
///
/// Canonical array types implement this to do the real type conversion work.
/// For example, PrimitiveArray converts numeric values between types.
///
/// Returns `Ok(None)` if this kernel cannot handle the given dtype conversion.
pub trait CastKernel: VTable {
    fn cast(
        array: ArrayView<'_, Self>,
        dtype: &DType,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;

    /// Returns whether [`cast`](Self::cast) converts arrays of `source` to `target`, when `Self`
    /// is the canonical encoding of `source`.
    ///
    /// The cast rules and kernels registered for [`Cast`] on the canonical encodings are the
    /// cases `cast` handles, so a cast is supported if any of their `supports` says so: no list
    /// of supported casts is kept anywhere else.
    fn supports(_source: &DType, _target: &DType) -> bool {
        false
    }
}

/// Adapts a [`CastReduce`] impl into an [`ArrayParentReduceRule`] for `ScalarFnArray(Cast, ...)`.
#[derive(Default, Debug)]
pub struct CastReduceAdaptor<V>(pub V);

impl<V> ArrayParentReduceRule<V> for CastReduceAdaptor<V>
where
    V: CastReduce,
{
    type Parent = ExactScalarFn<Cast>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, Cast>,
        _child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        let dtype = parent.options;
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        <V as CastReduce>::cast(array, dtype)
    }

    fn supports(&self, parent: &ArrayDataRef, children: &[DType]) -> bool {
        match (cast_target(parent), children) {
            (Some(target), [source]) => <V as CastReduce>::supports(source, target),
            _ => false,
        }
    }
}

/// Adapts a [`CastKernel`] impl into an [`ExecuteParentKernel`] for `ScalarFnArray(Cast, ...)`.
#[derive(Default, Debug)]
pub struct CastExecuteAdaptor<V>(pub V);

impl<V> ExecuteParentKernel<V> for CastExecuteAdaptor<V>
where
    V: CastKernel,
{
    type Parent = ExactScalarFn<Cast>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: <Self::Parent as Matcher>::Match<'_>,
        _child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let dtype = parent.options;
        if array.dtype() == dtype {
            return Ok(Some(array.array().clone()));
        }
        <V as CastKernel>::cast(array, dtype, ctx)
    }

    fn supports(&self, parent: &ArrayDataRef, children: &[DType]) -> bool {
        match (cast_target(parent), children) {
            (Some(target), [source]) => <V as CastKernel>::supports(source, target),
            _ => false,
        }
    }
}

/// The target dtype of a cast parent: the options of the `Cast` bound to the `ScalarFn` encoding.
fn cast_target(parent: &ArrayDataRef) -> Option<&DType> {
    parent.as_opt::<ScalarFn>()?.scalar_fn().as_opt::<Cast>()
}
