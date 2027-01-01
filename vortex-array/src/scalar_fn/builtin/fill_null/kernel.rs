// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use crate::ArrayRef;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::array::ArrayDataRef;
use crate::array::ArrayView;
use crate::array::VTable;
use crate::arrays::Constant;
use crate::arrays::ConstantArray;
use crate::arrays::ScalarFn;
use crate::arrays::scalar_fn::ExactScalarFn;
use crate::arrays::scalar_fn::ScalarFnArrayExt;
use crate::arrays::scalar_fn::ScalarFnArrayView;
use crate::builtins::ArrayBuiltins;
use crate::dtype::DType;
use crate::kernel::ExecuteParentKernel;
use crate::kernel::SupportsFn;
use crate::optimizer::rules::ArrayParentReduceRule;
use crate::scalar::Scalar;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::fill_null::FillNull as FillNullExpr;
use crate::validity::Validity;

/// Fill nulls in an array with a scalar value without reading buffers.
///
/// This trait is for fill_null implementations that can operate purely on array metadata
/// and structure without needing to read or execute on the underlying buffers.
/// Implementations should return `None` if the operation requires buffer access.
///
/// # Preconditions
///
/// The fill value is guaranteed to be non-null and to have the result dtype: the array's dtype
/// with the fill's nullability. The array is guaranteed to have mixed validity (neither all-valid
/// nor all-invalid).
pub trait FillNullReduce: VTable {
    fn fill_null(array: ArrayView<'_, Self>, fill_value: &Scalar)
    -> VortexResult<Option<ArrayRef>>;
}

/// Fill nulls in an array with a scalar value, potentially reading buffers.
///
/// Unlike [`FillNullReduce`], this trait is for fill_null implementations that may need
/// to read and execute on the underlying buffers to produce the result.
///
/// # Preconditions
///
/// The fill value is guaranteed to be non-null and to have the result dtype: the array's dtype
/// with the fill's nullability. The array is guaranteed to have mixed validity (neither all-valid
/// nor all-invalid).
pub trait FillNullKernel: VTable {
    fn fill_null(
        array: ArrayView<'_, Self>,
        fill_value: &Scalar,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>>;

    /// Returns whether [`fill_null`](Self::fill_null) fills arrays of `input` with a fill of
    /// `fill`. Implementations must check that `input` matches this encoding's dtype.
    ///
    /// [`FillNullExecuteAdaptor`] answers [`ExecuteParentKernel::supports`] with it, once
    /// [`fill_dtype_matches`] holds. `supports` answers for nested fills, such as an extension's
    /// storage.
    fn supports(_supports: SupportsFn<'_>, _input: &DType, _fill: &DType) -> bool {
        false
    }
}

/// Returns whether `fill` is a fill dtype for `input`: the input dtype with any nullability.
///
/// fill_null returns a nullable `input` with the nullability of `fill`. A fill with other nested
/// nullabilities must be cast to that dtype first, which fails for a null nested in a field that
/// is non-nullable in `input`, and no kernel fills a null input.
pub fn fill_dtype_matches(input: &DType, fill: &DType) -> bool {
    !matches!(input, DType::Null)
        && (fill.is_nullable() || input.has_non_nullable_form())
        && input.as_nullable() == fill.as_nullable()
}

/// Returns whether filling the nulls of `input` with a fill of `fill` is supported.
/// Implementations of [`FillNullKernel::supports`] call this for the dtypes nested in theirs.
pub(crate) fn fill_null_supported(supports: SupportsFn<'_>, input: &DType, fill: &DType) -> bool {
    supports(
        &ArrayDataRef::from(&FillNullExpr.bind(EmptyOptions)),
        &[input.clone(), fill.clone()],
    )
}

/// Short-circuits fill_null for the inputs that need no encoding-specific work.
///
/// Returns `Some(result)` when the answer is already known, or `None` when fill_null must proceed
/// with the encoding-specific implementation. Kernels can therefore rely on a non-null fill value.
///
/// The result can be a lazy [`ScalarFn`] array, so a caller that needs a computed array
/// **must** execute it.
///
/// [`ScalarFn`]: crate::arrays::ScalarFn
pub fn short_circuit(array: &ArrayRef, fill_value: &Scalar) -> VortexResult<Option<ArrayRef>> {
    // A non-nullable array has no nulls to fill and keeps its dtype, whatever the fill.
    if !array.dtype().is_nullable() {
        return Ok(Some(array.clone()));
    }

    // Filling nulls with null changes nothing.
    if fill_value.is_null() {
        return Ok(Some(array.clone()));
    }

    // If the array has no nulls, fill_null is a no-op (just cast for nullability).
    if matches!(array.validity()?, Validity::AllValid) {
        return array
            .clone()
            .cast(result_dtype(array.dtype(), fill_value))
            .map(Some);
    }

    // If all values are null, replace the entire array with the fill value.
    if array.validity()?.definitely_all_null() {
        return Ok(Some(
            ConstantArray::new(result_fill(array.dtype(), fill_value)?, array.len()).into_array(),
        ));
    }

    Ok(None)
}

/// Returns the dtype of filling the nulls of a nullable `input` with `fill_value`: the input dtype
/// with the nullability of the fill, whose nested nullabilities can differ from the input's.
fn result_dtype(input: &DType, fill_value: &Scalar) -> DType {
    input.with_nullability(fill_value.dtype().nullability())
}

/// Casts `fill_value` to the dtype of filling the nulls of a nullable `input` with it.
pub(crate) fn result_fill(input: &DType, fill_value: &Scalar) -> VortexResult<Scalar> {
    fill_value.cast(&result_dtype(input, fill_value))
}

/// Fill null on a [`ConstantArray`] by replacing null scalars with the fill value,
/// or casting non-null scalars to the result dtype.
pub(crate) fn fill_null_constant(
    array: ArrayView<Constant>,
    fill_value: &Scalar,
) -> VortexResult<ArrayRef> {
    let fill_value = result_fill(array.dtype(), fill_value)?;
    let scalar = if array.scalar().is_null() {
        fill_value
    } else {
        array.scalar().cast(fill_value.dtype())?
    };
    Ok(ConstantArray::new(scalar, array.len()).into_array())
}

/// Adaptor that wraps a [`FillNullReduce`] impl as an [`ArrayParentReduceRule`].
#[derive(Default, Debug)]
pub struct FillNullReduceAdaptor<V>(pub V);

impl<V> ArrayParentReduceRule<V> for FillNullReduceAdaptor<V>
where
    V: FillNullReduce,
{
    type Parent = ExactScalarFn<FillNullExpr>;

    fn reduce_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, FillNullExpr>,
        child_idx: usize,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only process the input child (index 0), not the fill_value child (index 1).
        if child_idx != 0 {
            return Ok(None);
        }
        let scalar_fn_array = parent
            .as_opt::<ScalarFn>()
            .vortex_expect("ExactScalarFn matcher confirmed ScalarFnArray");
        // A non-constant fill is left for `FillNull::execute`, which materializes lazy scalars.
        let Some(fill_value) = scalar_fn_array.get_child(1).as_constant() else {
            return Ok(None);
        };
        let arr = array.array().clone();
        if let Some(result) = short_circuit(&arr, fill_value)? {
            return Ok(Some(result));
        }
        let fill_value = &result_fill(arr.dtype(), fill_value)?;
        <V as FillNullReduce>::fill_null(array, fill_value)
    }
}

/// Adaptor that wraps a [`FillNullKernel`] impl as an [`ExecuteParentKernel`].
#[derive(Default, Debug)]
pub struct FillNullExecuteAdaptor<V>(pub V);

impl<V> ExecuteParentKernel<V> for FillNullExecuteAdaptor<V>
where
    V: FillNullKernel,
{
    type Parent = ExactScalarFn<FillNullExpr>;

    fn execute_parent(
        &self,
        array: ArrayView<'_, V>,
        parent: ScalarFnArrayView<'_, FillNullExpr>,
        child_idx: usize,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        // Only process the input child (index 0), not the fill_value child (index 1).
        if child_idx != 0 {
            return Ok(None);
        }
        let scalar_fn_array = parent
            .as_opt::<ScalarFn>()
            .vortex_expect("ExactScalarFn matcher confirmed ScalarFnArray");
        // A non-constant fill is left for `FillNull::execute`, which materializes lazy scalars.
        let Some(fill_value) = scalar_fn_array.get_child(1).as_constant() else {
            return Ok(None);
        };
        let arr = array.array().clone();
        if let Some(result) = short_circuit(&arr, fill_value)? {
            return Ok(Some(result));
        }
        let fill_value = &result_fill(arr.dtype(), fill_value)?;
        <V as FillNullKernel>::fill_null(array, fill_value, ctx)
    }

    fn supports(
        &self,
        supports: SupportsFn<'_>,
        _parent: &ArrayDataRef,
        children: &[DType],
    ) -> bool {
        match children {
            [input, fill] => {
                fill_dtype_matches(input, fill)
                    && <V as FillNullKernel>::supports(supports, input, fill)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::short_circuit;
    use crate::ArrayRef;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::assert_arrays_eq;
    use crate::dtype::DType;
    use crate::dtype::DecimalDType;
    use crate::dtype::Nullability;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::dtype::UnionVariants;
    use crate::extension::tests::extension_dtype;
    use crate::optimizer::ArrayOptimizer;
    use crate::optimizer::kernels::ArrayKernelsExt;
    use crate::optimizer::kernels::KernelSession;
    use crate::scalar::Scalar;
    use crate::scalar_fn::EmptyOptions;
    use crate::scalar_fn::ScalarFnVTableExt;
    use crate::scalar_fn::builtin::fill_null::FillNull;

    static SESSION: LazyLock<VortexSession> =
        LazyLock::new(|| VortexSession::empty().with::<KernelSession>());

    /// A null fill reaches `short_circuit` through the constant reduce rule.
    #[test]
    fn null_fill_returns_constant_input() -> VortexResult<()> {
        let input = ConstantArray::new(Some(false), 1).into_array();
        let fill = ConstantArray::new(Scalar::null(DType::Bool(Nullable)), 1).into_array();

        let result = FillNull::try_new(input, fill)?
            .into_array()
            .optimize_ctx(&*SESSION)?;

        assert_eq!(result.as_constant(), Some(&Scalar::from(Some(false))));
        Ok(())
    }

    #[test]
    fn null_fill_returns_mixed_validity_input() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_option_iter([Some(1i32), None, Some(3)]).into_array();
        let fill = ConstantArray::new(Scalar::null(int(Nullable)), input.len()).into_array();

        let result = FillNull::try_new(input.clone(), fill)?
            .into_array()
            .execute::<ArrayRef>(&mut ctx)?;

        assert_arrays_eq!(result, input, &mut ctx);
        Ok(())
    }

    /// A null fill keeps the input's nested nullability rather than adopting the fill's.
    #[test]
    fn null_fill_keeps_nested_nullability() -> VortexResult<()> {
        let input = ConstantArray::new(Scalar::null(struct_(Nullable)), 2).into_array();
        let fill = Scalar::null(DType::struct_([("a", int(NonNullable))], Nullable));

        let result = short_circuit(&input, &fill)?.vortex_expect("null fill short-circuits");

        assert_eq!(result.dtype(), &struct_(Nullable));
        Ok(())
    }

    /// The result has the input's nested nullability, even where the fill's differs.
    #[rstest]
    #[case::valid_input(Scalar::struct_(struct_(Nullable), [Scalar::from(Some(1i32))]))]
    #[case::null_input(Scalar::null(struct_(Nullable)))]
    fn constant_fill_keeps_nested_nullability(#[case] input: Scalar) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let fill_dtype = DType::struct_([("a", int(NonNullable))], Nullable);
        let fill = Scalar::struct_(fill_dtype, [Scalar::from(2i32)]);
        let expected = if input.is_null() {
            fill.cast(&struct_(Nullable))?
        } else {
            input.clone()
        };
        let input = ConstantArray::new(input, 2).into_array();
        let fill = ConstantArray::new(fill, 2).into_array();

        let result = FillNull::try_new(input, fill)?
            .into_array()
            .optimize_ctx(&*SESSION)?;

        assert_eq!(result.dtype(), &struct_(Nullable));
        assert_arrays_eq!(result, ConstantArray::new(expected, 2), &mut ctx);
        Ok(())
    }

    /// Kernels behind the adaptors receive a fill with the input's nested nullability.
    #[test]
    fn chunked_fill_keeps_nested_nullability() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let valid = Scalar::struct_(struct_(Nullable), [Scalar::from(Some(1i32))]);
        let fill = Scalar::struct_(
            DType::struct_([("a", int(NonNullable))], Nullable),
            [Scalar::from(2i32)],
        );
        let input = ChunkedArray::try_new(
            vec![
                ConstantArray::new(valid.clone(), 1).into_array(),
                ConstantArray::new(Scalar::null(struct_(Nullable)), 1).into_array(),
            ],
            struct_(Nullable),
        )?
        .into_array();
        let expected = ChunkedArray::try_new(
            vec![
                ConstantArray::new(valid, 1).into_array(),
                ConstantArray::new(fill.cast(&struct_(Nullable))?, 1).into_array(),
            ],
            struct_(Nullable),
        )?;

        let result = FillNull::try_new(input, ConstantArray::new(fill, 2).into_array())?
            .into_array()
            .optimize_ctx(&*SESSION)?;

        assert_eq!(result.dtype(), &struct_(Nullable));
        assert_arrays_eq!(result, expected, &mut ctx);
        Ok(())
    }

    fn int(nullability: Nullability) -> DType {
        DType::Primitive(PType::I32, nullability)
    }

    fn decimal(nullability: Nullability) -> DType {
        DType::Decimal(DecimalDType::new(10, 2), nullability)
    }

    fn extension(nullability: Nullability) -> DType {
        DType::Extension(
            extension_dtype(vec![0], DType::Primitive(PType::I64, nullability))
                .expect("build generic extension dtype"),
        )
    }

    fn union() -> DType {
        let variants = UnionVariants::try_new(["num"].into(), vec![int(NonNullable)], vec![0])
            .vortex_expect("valid union variants");
        DType::Union(variants, Nullable)
    }

    fn struct_(nullability: Nullability) -> DType {
        DType::struct_([("a", int(Nullable))], nullability)
    }

    /// The fills the canonical fill_null kernels of vortex-array declare. Nested dtypes other than
    /// extensions need the kernels of `vortex-functions`.
    #[rstest]
    #[case::int(vec![int(Nullable), int(NonNullable)], true)]
    #[case::nullable_fill(vec![int(Nullable), int(Nullable)], true)]
    #[case::utf8(vec![DType::Utf8(Nullable), DType::Utf8(NonNullable)], true)]
    #[case::decimal(vec![decimal(Nullable), decimal(NonNullable)], true)]
    #[case::bool(vec![DType::Bool(Nullable), DType::Bool(NonNullable)], true)]
    #[case::foreign_extension(vec![extension(Nullable), extension(Nullable)], true)]
    #[case::foreign_extension_narrowing(vec![extension(Nullable), extension(NonNullable)], false)]
    #[case::null(vec![DType::Null, DType::Null], false)]
    #[case::union(vec![union(), union()], false)]
    #[case::variant(vec![DType::Variant(Nullable), DType::Variant(NonNullable)], false)]
    #[case::base_type_mismatch(vec![int(Nullable), DType::Primitive(PType::I64, NonNullable)], false)]
    #[case::foreign_extension_with_storage_fill(
        vec![extension(Nullable), DType::Primitive(PType::I64, NonNullable)],
        false
    )]
    #[case::struct_without_functions(vec![struct_(Nullable), struct_(NonNullable)], false)]
    #[case::wrong_arity(vec![int(Nullable)], false)]
    fn fill_null_supports(#[case] args: Vec<DType>, #[case] supported: bool) {
        assert_eq!(
            SESSION
                .kernels()
                .supports(&FillNull.bind(EmptyOptions), &args),
            supported
        );
    }
}
