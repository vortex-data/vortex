// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Replaces null rows with a non-null scalar.
//!
//! This module checks dtype compatibility and dispatches replacement to encoding-specific kernels.

mod kernel;

pub use kernel::*;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::AnyColumnar;
use crate::ArrayRef;
use crate::Canonical;
use crate::CanonicalView;
use crate::ColumnarView;
use crate::ExecutionCtx;
use crate::IntoArray;
use crate::arrays::Bool;
use crate::arrays::Constant;
use crate::arrays::Decimal;
use crate::arrays::Extension;
use crate::arrays::FixedSizeBinary;
use crate::arrays::Primitive;
use crate::arrays::ScalarFnArray;
use crate::arrays::VarBinView;
use crate::dtype::DType;
use crate::kernel::SupportsFn;
use crate::optimizer::ArrayOptimizer;
use crate::require_input;
use crate::scalar::Scalar;
use crate::scalar_fn::Arity;
use crate::scalar_fn::ChildName;
use crate::scalar_fn::EmptyOptions;
use crate::scalar_fn::ExecutionArgs;
use crate::scalar_fn::ReduceNode;
use crate::scalar_fn::ReduceNodeValidity;
use crate::scalar_fn::ScalarFnExecutionResult;
use crate::scalar_fn::ScalarFnId;
use crate::scalar_fn::ScalarFnVTable;
use crate::scalar_fn::ScalarFnVTableExt;
use crate::scalar_fn::builtin::boolean::Boolean;
use crate::scalar_fn::builtin::operators::BooleanOperator;
use crate::scalar_fn::is_not_null_node;

/// An expression that replaces null values in the input with a fill value.
#[derive(Clone)]
pub struct FillNull;

impl FillNull {
    /// Creates a lazy operation that replaces null input values with `fill_value`.
    ///
    /// # Errors
    ///
    /// Returns an error if the children have different lengths or incompatible dtypes.
    pub fn try_new(input: ArrayRef, fill_value: ArrayRef) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(FillNull.bind(EmptyOptions), [input, fill_value])
    }

    pub(crate) fn output_dtype(input: &DType, fill_value: &DType) -> VortexResult<DType> {
        vortex_ensure!(
            input.eq_ignore_nullability(fill_value),
            "fill_null requires input and fill value to have the same base type, got {input} and {fill_value}"
        );
        // A non-nullable input has no nulls to fill, so no row can take the fill and the result
        // stays non-nullable. This is the rule DataFusion's `coalesce` follows.
        if !input.is_nullable() {
            return Ok(input.clone());
        }
        if fill_value.is_nullable() {
            return Ok(input.as_nullable());
        }
        input
            .try_as_nonnullable()
            .ok_or_else(|| vortex_err!("fill_null cannot make {input} non-nullable"))
    }

    /// Returns whether fill_null can execute inputs of `dtype`.
    ///
    /// These are the dtypes that `fill_null_canonical` and the `vortex-functions` fill_null
    /// kernels can fill, so update this function whenever they gain or lose one. Rewrites into
    /// fill_null, such as the CASE WHEN simplification, check it first because other dtypes fail
    /// at execution time.
    ///
    /// No kernel fills a null dtype. Union and variant values have no zip, so any dtype
    /// that contains one of them is rejected, even where its fill does not zip those values.
    pub fn supports_dtype(dtype: &DType) -> bool {
        !matches!(dtype, DType::Null) && !contains_unsupported_dtype(dtype)
    }
}

impl ScalarFnVTable for FillNull {
    type Options = EmptyOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.fill_null");
        *ID
    }

    fn serialize(&self, _options: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(vec![]))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        Ok(EmptyOptions)
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(2)
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("input"),
            1 => ChildName::from("fill_value"),
            _ => unreachable!("Invalid child index {} for FillNull expression", child_idx),
        }
    }

    fn literal_indices(&self, _options: &Self::Options) -> &'static [usize] {
        &[1]
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        Self::output_dtype(&arg_dtypes[0], &arg_dtypes[1])
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        _args: &[DType],
    ) -> bool {
        // Canonical encodings' FillNullKernel impls declare support.
        false
    }

    fn execute(
        &self,
        _options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let input = args.get(0)?;
        let fill_value = args.get(1)?;
        // A non-nullable input has no nulls to fill. Return it without evaluating the fill, as
        // `reduce` does, so that a fill that would fail cannot fail only when unoptimized.
        if !input.dtype().is_nullable() {
            return Ok(input);
        }
        // Parent kernels decline a fill that is not already constant. Materialize it here so a
        // lazy scalar, such as a literal `ScalarFnArray`, can still fill nulls.
        let fill_was_lazy = !fill_value.is::<Constant>();
        let fill_value = if fill_was_lazy {
            fill_value.execute_until::<Constant>(ctx)?
        } else {
            fill_value
        };

        let Some(fill_scalar) = fill_value.as_constant() else {
            // Slicing a constant fill to an empty range yields an empty canonical array rather
            // than a constant. An empty input has no nulls to fill, so there is nothing to do.
            vortex_ensure!(
                input.is_empty(),
                "fill_null fill_value must be a constant/scalar"
            );
            let dtype = input
                .dtype()
                .with_nullability(fill_value.dtype().nullability());
            return Ok(Canonical::empty(&dtype).into_array());
        };

        // Filling nulls with null changes nothing.
        if fill_scalar.is_null() {
            return Ok(input);
        }

        if fill_was_lazy {
            // Hand the rebuilt node back with a constant fill so the input's FillNull
            // kernels (including those registered by vortex-functions) get a chance.
            return FillNull::try_new(input, fill_value)?
                .into_array()
                .optimize_ctx(ctx);
        }

        let Some(columnar) = input.as_opt::<AnyColumnar>() else {
            let input = input.execute::<ArrayRef>(ctx)?;
            return Ok(FillNull::try_new(input, fill_value)?.into_array());
        };

        match columnar {
            ColumnarView::Canonical(canonical) => fill_null_canonical(canonical, fill_scalar, ctx),
            ColumnarView::Constant(constant) => fill_null_constant(constant, fill_scalar),
        }
    }

    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        // Only once the fill is constant: `execute` materializes a lazy fill first, so the input's
        // FillNull kernels can still apply before the input is decoded.
        // A non-nullable input or a null fill returns the input as it is, without decoding it.
        let returns_input = args.input_matches(0, |input| !input.dtype().is_nullable())?
            || args.input_matches(1, |fill| fill.as_constant().is_some_and(Scalar::is_null))?;
        if !returns_input && args.input_matches(1, |fill| fill.is::<Constant>())? {
            require_input!(args, 0 => AnyColumnar);
        }
        self.execute(options, args, ctx)
            .map(ScalarFnExecutionResult::done)
    }

    fn reduce<T: ReduceNode>(&self, _options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        // A non-nullable input has no nulls to fill, and fill_null returns it with its own dtype.
        let child = node.child(0);
        if !child.node_dtype()?.is_nullable() {
            return Ok(Some(child));
        }
        // Filling nulls with null changes nothing, and a nullable fill keeps the input's dtype.
        if node
            .child(1)
            .as_constant()
            .is_some_and(|fill| fill.is_null())
        {
            return Ok(Some(child));
        }
        Ok(None)
    }

    fn validity<T: ReduceNode>(
        &self,
        _options: &Self::Options,
        node: &T,
    ) -> VortexResult<ReduceNodeValidity<T>> {
        // A non-nullable input stays non-nullable, whatever the fill.
        if !node.child(0).node_dtype()?.is_nullable() {
            return Ok(ReduceNodeValidity::Reduced(
                node.new_constant(Scalar::from(true)),
            ));
        }
        // A non-nullable fill makes every row valid.
        let fill = node.child(1);
        if !fill.node_dtype()?.is_nullable() {
            return Ok(ReduceNodeValidity::Reduced(
                node.new_constant(Scalar::from(true)),
            ));
        }
        let fill_valid = is_not_null_node(&fill)?;
        // A null fill leaves the input's nulls in place, so a row is valid when either is.
        let input_valid = is_not_null_node(&node.child(0))?;
        Ok(ReduceNodeValidity::Reduced(node.new_node(
            Boolean.bind(BooleanOperator::Or),
            &[input_valid, fill_valid],
        )?))
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        // This function replaces null input values instead of propagating them.
        false
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}

/// Returns whether `dtype` is or contains a union or variant, which `fill_null` does not support.
fn contains_unsupported_dtype(dtype: &DType) -> bool {
    match dtype {
        DType::Union(..) | DType::Variant(_) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            contains_unsupported_dtype(element)
        }
        DType::Map(map, _) => {
            contains_unsupported_dtype(&map.key_dtype())
                || contains_unsupported_dtype(&map.value_dtype())
        }
        DType::Struct(fields, _) => fields
            .fields()
            .any(|field| contains_unsupported_dtype(&field)),
        DType::Extension(ext) => contains_unsupported_dtype(ext.storage_dtype()),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::FixedSizeBinary(..) => false,
    }
}

/// Fill nulls on a canonical array by directly dispatching to the appropriate kernel.
///
/// Returns the filled array, or bails if the canonical type cannot be filled.
fn fill_null_canonical(
    canonical: CanonicalView<'_>,
    fill_value: &Scalar,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let arr = canonical.to_array_ref();
    if let Some(result) = short_circuit(&arr, fill_value)? {
        return Ok(result);
    }
    if !FillNull::supports_dtype(arr.dtype()) {
        vortex_bail!("fill_null is not supported for {} arrays", arr.dtype());
    }
    match canonical {
        CanonicalView::Bool(a) => <Bool as FillNullKernel>::fill_null(a, fill_value, ctx)?
            .ok_or_else(|| vortex_err!("FillNullKernel for BoolArray returned None")),
        CanonicalView::Primitive(a) => {
            <Primitive as FillNullKernel>::fill_null(a, fill_value, ctx)?
                .ok_or_else(|| vortex_err!("FillNullKernel for PrimitiveArray returned None"))
        }
        CanonicalView::Decimal(a) => <Decimal as FillNullKernel>::fill_null(a, fill_value, ctx)?
            .ok_or_else(|| vortex_err!("FillNullKernel for DecimalArray returned None")),
        CanonicalView::VarBinView(a) => {
            <VarBinView as FillNullKernel>::fill_null(a, fill_value, ctx)?
                .ok_or_else(|| vortex_err!("FillNullKernel for VarBinViewArray returned None"))
        }
        CanonicalView::Extension(a) => {
            <Extension as FillNullKernel>::fill_null(a, fill_value, ctx)?
                .ok_or_else(|| vortex_err!("FillNullKernel for ExtensionArray returned None"))
        }
        CanonicalView::FixedSizeBinary(a) => {
            <FixedSizeBinary as FillNullKernel>::fill_null(a, fill_value, ctx)?
                .ok_or_else(|| vortex_err!("FillNullKernel for FixedSizeBinaryArray returned None"))
        }
        CanonicalView::Struct(_)
        | CanonicalView::List(_)
        | CanonicalView::FixedSizeList(_)
        | CanonicalView::Map(_) => {
            vortex_bail!(
                "fill_null for {} arrays requires vortex_functions::initialize",
                arr.dtype()
            )
        }
        CanonicalView::Null(_) | CanonicalView::Union(_) | CanonicalView::Variant(_) => {
            vortex_bail!("fill_null is not supported for {} arrays", arr.dtype())
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::FillNull;
    use crate::ArrayRef;
    use crate::Canonical;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::arrays::ChunkedArray;
    use crate::arrays::ConstantArray;
    use crate::arrays::PrimitiveArray;
    use crate::arrays::StructArray;
    use crate::assert_arrays_eq;
    use crate::builtins::ArrayBuiltins;
    use crate::dtype::DType;
    use crate::dtype::FieldNames;
    use crate::dtype::Nullability;
    use crate::dtype::Nullability::NonNullable;
    use crate::dtype::Nullability::Nullable;
    use crate::dtype::PType;
    use crate::scalar::Scalar;
    use crate::validity::Validity;

    /// The expression optimizer simplifies `fill_null(x, fill)` to `x` when `x` is non-nullable,
    /// so execution must not evaluate a fill that would fail, or an unoptimized scan errors where
    /// the optimized one succeeds.
    #[test]
    fn non_nullable_input_skips_failing_fill() -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let values = BoolArray::from_iter([Some(true), None, Some(false)]).into_array();
        let input = values.is_not_null()?;
        // Casting an array with nulls to a non-nullable dtype fails when it executes.
        let fill = values.cast(DType::Bool(NonNullable))?;

        let result = FillNull::try_new(input, fill)?.into_array();

        assert_arrays_eq!(result, BoolArray::from_iter([true, false, true]), &mut ctx);
        Ok(())
    }

    fn nullable_field_struct(nullability: Nullability) -> DType {
        DType::struct_([("a", DType::Primitive(PType::I32, Nullable))], nullability)
    }

    fn nullable_field_input(validity: Validity) -> ArrayRef {
        StructArray::try_new(
            FieldNames::from_iter(["a"]),
            [PrimitiveArray::from_option_iter([Some(7i32), None]).into_array()],
            2,
            validity,
        )
        .vortex_expect("valid struct")
        .into_array()
    }

    /// fill_null returns the input dtype with the nullability of the fill, even when the fill's
    /// fields have other nullabilities than the input's fields.
    #[rstest]
    #[case::null_constant(ConstantArray::new(Scalar::null(nullable_field_struct(Nullable)), 2).into_array())]
    #[case::valid_constant(ConstantArray::new(
        Scalar::struct_(nullable_field_struct(Nullable), [Scalar::from(Some(7i32))]),
        2,
    ).into_array())]
    #[case::all_valid(nullable_field_input(Validity::AllValid))]
    #[case::all_null(nullable_field_input(Validity::AllInvalid))]
    #[case::chunked(ChunkedArray::try_new(
        vec![
            nullable_field_input(Validity::AllValid),
            nullable_field_input(Validity::AllInvalid),
        ],
        nullable_field_struct(Nullable),
    ).vortex_expect("valid chunked").into_array())]
    fn fill_with_other_field_nullability_keeps_input_fields(
        #[case] input: ArrayRef,
        #[values(NonNullable, Nullable)] fill_nullability: Nullability,
    ) -> VortexResult<()> {
        let mut ctx = VortexSession::empty().create_execution_ctx();
        let fill = Scalar::struct_(
            DType::struct_(
                [("a", DType::Primitive(PType::I32, NonNullable))],
                fill_nullability,
            ),
            [Scalar::from(1i32)],
        );
        let expected_dtype = nullable_field_struct(fill_nullability);

        let result = input.fill_null(fill)?;
        assert_eq!(result.dtype(), &expected_dtype);
        let result = result.execute::<Canonical>(&mut ctx)?.into_array();
        assert_eq!(result.dtype(), &expected_dtype);
        Ok(())
    }

    #[rstest]
    #[case::fixed_size_binary(DType::FixedSizeBinary(16, Nullable), true)]
    #[case::nested_fixed_size_binary(
        DType::struct_([("a", DType::FixedSizeBinary(16, Nullable))], Nullable),
        true
    )]
    #[case::binary(DType::Binary(Nullable), true)]
    #[case::primitive(DType::Primitive(PType::I32, Nullable), true)]
    fn supports_dtype(#[case] dtype: DType, #[case] supported: bool) {
        assert_eq!(FillNull::supports_dtype(&dtype), supported);
    }
}
