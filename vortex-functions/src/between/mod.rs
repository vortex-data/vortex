// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Range comparisons with independently inclusive or exclusive bounds.
//!
//! [`Between`] requires the same ordered dtype for the input and both bounds. A null input gives
//! a null result. If one bound is null, the other comparison can still make the result false
//! under Kleene `AND`.

mod constant;
mod decimal;
mod find;
mod kernel;
mod primitive;
mod widen;

use std::fmt::Display;
use std::fmt::Formatter;

pub use find::find_between;
pub use kernel::*;
use prost::Message;
use vortex_array::AnyCanonical;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Constant;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::Decimal;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::arrays::Widen;
use vortex_array::arrays::scalar_fn::ScalarFnProbe;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::Claim;
use vortex_array::dtype::DType;
use vortex_array::dtype::DType::Bool;
use vortex_array::dtype::NativePType;
use vortex_array::kernel::SupportsFn;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::proto::expr as pb;
use vortex_array::require_input;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnExecutionResult;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::session::SessionRegisterExt;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::builtins::ArrayFunctions;

/// Registers [`Between`] and its kernels for vortex-array's canonical encodings.
pub(crate) fn initialize(session: &VortexSession) {
    session.register_scalar_fn(Between);
    let kernels = session.kernels();
    kernels.register_execute_parent_kernel(
        Between.id(),
        Primitive,
        BetweenExecuteAdaptor(Primitive),
    );
    kernels.register_execute_parent_kernel(Between.id(), Decimal, BetweenExecuteAdaptor(Decimal));
    kernels.register_reduce_parent_rule(
        Between,
        Constant,
        const { &BetweenReduceAdaptor(Constant) },
    );
    kernels.register_reduce_parent_rule(Between, Widen, const { &BetweenReduceAdaptor(Widen) });
}

/// Determines whether each endpoint belongs to the range.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BetweenOptions {
    /// How to compare the lower bound with the input.
    pub lower_strict: StrictComparison,
    /// How to compare the input with the upper bound.
    pub upper_strict: StrictComparison,
}

impl Display for BetweenOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let lower_op = if self.lower_strict.is_strict() {
            "<"
        } else {
            "<="
        };
        let upper_op = if self.upper_strict.is_strict() {
            "<"
        } else {
            "<="
        };
        write!(f, "lower_strict: {}, upper_strict: {}", lower_op, upper_op)
    }
}

/// Strictness of the comparison.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum StrictComparison {
    /// Excludes the endpoint (`<`).
    Strict,
    /// Includes the endpoint (`<=`).
    NonStrict,
}

impl StrictComparison {
    /// Returns the operator for a lower bound on the left or an upper bound on the right.
    pub const fn to_operator(&self) -> CompareOperator {
        match self {
            StrictComparison::Strict => CompareOperator::Lt,
            StrictComparison::NonStrict => CompareOperator::Lte,
        }
    }

    /// Returns whether the bound excludes the endpoint.
    pub const fn is_strict(&self) -> bool {
        matches!(self, StrictComparison::Strict)
    }

    /// Returns the total-order bound check that this comparison applies to two native values.
    pub fn to_predicate<T: NativePType>(self) -> fn(T, T) -> bool {
        match self {
            StrictComparison::Strict => T::is_lt,
            StrictComparison::NonStrict => T::is_le,
        }
    }
}

/// Short-circuits between for the inputs that need no encoding-specific work.
///
/// Returns `Some(result)` when the answer is already known (empty or null array, null bounds), or
/// `None` when between must proceed with the encoding-specific implementation. Kernels can therefore
/// rely on both bounds being non-null.
///
/// The result can be a lazy [`ScalarFn`] array, so a caller that needs a computed array
/// **must** execute it.
///
/// [`ScalarFn`]: vortex_array::arrays::ScalarFn
pub(super) fn short_circuit(
    arr: &ArrayRef,
    lower: &ArrayRef,
    upper: &ArrayRef,
    options: &BetweenOptions,
) -> VortexResult<Option<ArrayRef>> {
    let return_dtype =
        Bool(arr.dtype().nullability() | lower.dtype().nullability() | upper.dtype().nullability());

    // Bail early if the array is empty.
    if arr.is_empty() {
        return Ok(Some(Canonical::empty(&return_dtype).into_array()));
    }

    // An all-null chunk is a null `ConstantArray`, and `Scalar` orders null below every value, so
    // comparing it in a kernel would give false instead of null.
    if arr.as_constant().is_some_and(|v| v.is_null()) {
        return Ok(Some(
            ConstantArray::new(Scalar::null(return_dtype), arr.len()).into_array(),
        ));
    }

    let lower_is_null = lower.as_constant().is_some_and(|v| v.is_null());
    let upper_is_null = upper.as_constant().is_some_and(|v| v.is_null());

    // `Between` is not strict, and Kleene `AND` gives `null AND false = false`, so a null bound
    // cannot falsify a row on its own. Every row is null only when both bounds are null.
    if lower_is_null && upper_is_null {
        return Ok(Some(
            ConstantArray::new(Scalar::null(return_dtype), arr.len()).into_array(),
        ));
    }

    // Every kernel requires non-null constant bounds, so a single null bound leaves nothing to
    // dispatch to. The two compares keep the surviving bound, which can still falsify rows.
    if lower_is_null || upper_is_null {
        return as_two_compares(arr, lower, upper, options).map(Some);
    }

    Ok(None)
}

/// The two compares that `Between` stands for, combined with Kleene `AND`.
///
/// The returned array is lazy, so a reduce rule can call this function.
pub(crate) fn as_two_compares(
    arr: &ArrayRef,
    lower: &ArrayRef,
    upper: &ArrayRef,
    options: &BetweenOptions,
) -> VortexResult<ArrayRef> {
    let lower_cmp = lower.compare(
        arr.clone(),
        options.lower_strict.to_operator(),
        CompareMode::TOTAL_ORDER,
    )?;
    let upper_cmp = arr.compare(
        upper.clone(),
        options.upper_strict.to_operator(),
        CompareMode::TOTAL_ORDER,
    )?;
    lower_cmp.boolean(upper_cmp, BooleanOperator::And)
}

/// Between on a canonical array by directly dispatching to the appropriate kernel.
///
/// Falls back to [`as_two_compares`] if no kernel handles the input.
fn between_canonical(
    arr: &ArrayRef,
    lower: &ArrayRef,
    upper: &ArrayRef,
    options: &BetweenOptions,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    if let Some(result) = short_circuit(arr, lower, upper, options)? {
        // TODO(joe): return the lazy array directly, blocked on the same executor support as the
        // fallback below. Only the single-null-bound case is lazy, so this forces it for now.
        return result.execute::<ArrayRef>(ctx);
    }

    // Try type-specific kernels
    if let Some(prim) = arr.as_opt::<Primitive>()
        && let Some(result) =
            <Primitive as BetweenKernel>::between(prim, lower, upper, options, ctx)?
    {
        return Ok(result);
    }
    if let Some(dec) = arr.as_opt::<Decimal>()
        && let Some(result) = <Decimal as BetweenKernel>::between(dec, lower, upper, options, ctx)?
    {
        return Ok(result);
    }

    // TODO(joe): return lazy compare once the executor supports this
    // Fall back to compare + boolean and
    as_two_compares(arr, lower, upper, options)?.execute::<ArrayRef>(ctx)
}

/// An optimized scalar expression to compute whether values fall between two bounds.
///
/// This expression takes three children:
/// 1. The array of values to check.
/// 2. The lower bound.
/// 3. The upper bound.
///
/// The comparison strictness is controlled by the metadata.
///
/// NOTE: this expression will shortly be removed in favor of pipelined computation of two
/// separate comparisons combined with a logical AND.
#[derive(Clone)]
pub struct Between;

impl Between {
    /// Creates a lazy between operation over an array and its bounds.
    ///
    /// # Errors
    ///
    /// The input and both bounds must have equal lengths and the same logical dtype, ignoring
    /// nullability. The dtype must hold [`Claim::Ord`] even when the input is empty.
    pub fn try_new(
        array: ArrayRef,
        lower: ArrayRef,
        upper: ArrayRef,
        options: BetweenOptions,
    ) -> VortexResult<ScalarFnArray> {
        ScalarFnArray::try_new(Between.bind(options), [array, lower, upper])
    }
}

impl ScalarFnVTable for Between {
    type Options = BetweenOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.between");
        *ID
    }

    fn serialize(&self, instance: &Self::Options) -> VortexResult<Option<Vec<u8>>> {
        Ok(Some(
            pb::BetweenOpts {
                lower_strict: instance.lower_strict.is_strict(),
                upper_strict: instance.upper_strict.is_strict(),
            }
            .encode_to_vec(),
        ))
    }

    fn deserialize(
        &self,
        _metadata: &[u8],
        _session: &VortexSession,
    ) -> VortexResult<Self::Options> {
        let opts = pb::BetweenOpts::decode(_metadata)?;
        Ok(BetweenOptions {
            lower_strict: if opts.lower_strict {
                StrictComparison::Strict
            } else {
                StrictComparison::NonStrict
            },
            upper_strict: if opts.upper_strict {
                StrictComparison::Strict
            } else {
                StrictComparison::NonStrict
            },
        })
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(3)
    }

    fn child_name(&self, _instance: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("array"),
            1 => ChildName::from("lower"),
            2 => ChildName::from("upper"),
            _ => unreachable!("Invalid child index {} for Between expression", child_idx),
        }
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        let lower_op = if options.lower_strict.is_strict() {
            "<"
        } else {
            "<="
        };
        let upper_op = if options.upper_strict.is_strict() {
            "<"
        } else {
            "<="
        };
        write!(
            f,
            "({} {} {} {} {})",
            expr.display_child(1),
            lower_op,
            expr.display_child(0),
            upper_op,
            expr.display_child(2)
        )
    }

    fn return_dtype(&self, _options: &Self::Options, arg_dtypes: &[DType]) -> VortexResult<DType> {
        let arr_dt = &arg_dtypes[0];
        let lower_dt = &arg_dtypes[1];
        let upper_dt = &arg_dtypes[2];

        validate_operand_dtypes(arr_dt, lower_dt, upper_dt)?;

        Ok(Bool(
            arr_dt.nullability() | lower_dt.nullability() | upper_dt.nullability(),
        ))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        args: &[DType],
    ) -> bool {
        // Whatever the kernels do not handle falls back to two `Compare`s.
        match args {
            [arr, lower, upper] => {
                arr.eq_ignore_nullability(lower)
                    && arr.eq_ignore_nullability(upper)
                    && arr.holds(Claim::Ord)
            }
            _ => false,
        }
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let arr = args.get(0)?;
        let lower = args.get(1)?;
        let upper = args.get(2)?;

        validate_operand_dtypes(arr.dtype(), lower.dtype(), upper.dtype())?;

        // Canonicalization can expose an encoding with a specialized kernel.
        if !arr.is_canonical() {
            return arr.execute::<Canonical>(ctx)?.into_array().between(
                lower,
                upper,
                options.clone(),
            );
        }

        between_canonical(&arr, &lower, &upper, options, ctx)
    }

    fn probe_scalar(
        &self,
        _options: &Self::Options,
        args: &mut ScalarFnProbe<'_, '_>,
    ) -> VortexResult<Scalar> {
        let value = args.get(0)?;
        if value.is_null() {
            return Ok(Scalar::null(args.dtype().clone()));
        }
        let lower = args.get(1)?;
        let upper = args.get(2)?;
        args.execute_inputs(vec![value, lower, upper])
    }

    fn reduce<T: ReduceNode>(&self, _options: &Self::Options, node: &T) -> VortexResult<Option<T>> {
        let is_null = |child: &T| -> VortexResult<bool> {
            Ok(child.node_dtype()? == DType::Null
                || child.as_constant().is_some_and(Scalar::is_null))
        };
        // A null input yields null regardless of bounds, and two null bounds yield null
        // regardless of input under Kleene AND.
        let array = node.child(0);
        let lower = node.child(1);
        let upper = node.child(2);
        if is_null(&array)? || (is_null(&lower)? && is_null(&upper)?) {
            return Ok(Some(node.new_constant(Scalar::null(node.node_dtype()?))));
        }
        Ok(None)
    }

    fn execute_step(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ScalarFnExecutionResult> {
        require_input!(args, 0 => AnyCanonical);
        self.execute(options, args, ctx)
            .map(ScalarFnExecutionResult::done)
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        false // NULL AND false = false
    }

    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}

fn validate_operand_dtypes(
    array_dtype: &DType,
    lower_dtype: &DType,
    upper_dtype: &DType,
) -> VortexResult<()> {
    vortex_ensure!(
        array_dtype.eq_ignore_nullability(lower_dtype),
        "Array dtype {array_dtype} does not match lower dtype {lower_dtype}"
    );
    vortex_ensure!(
        array_dtype.eq_ignore_nullability(upper_dtype),
        "Array dtype {array_dtype} does not match upper dtype {upper_dtype}"
    );

    array_dtype.require_claim(Claim::Ord, "between")
}

#[cfg(test)]
mod trace_tests;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::DecimalArray;
    use vortex_array::arrays::ExtensionArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::WidenArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::DecimalDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar::DecimalValue;
    use vortex_array::scalar::NumericOperator;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::VecExecutionArgs;
    use vortex_array::test_harness::to_int_indices;
    use vortex_array::validity::Validity;
    use vortex_buffer::buffer;
    use vortex_error::vortex_bail;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::Expression;
    use vortex_expr::cast;
    use vortex_expr::col;
    use vortex_expr::get_item;
    use vortex_expr::lit;
    use vortex_expr::numeric;
    use vortex_expr::proto::ExprSerializeProtoExt;
    use vortex_expr::root;
    use vortex_temporal::arrays::TemporalArray;
    use vortex_temporal::datetime::TimeUnit;

    use super::*;
    use crate::expr::between;
    use crate::expr::case_when_no_else;
    use crate::tests::opaque_scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();

        vortex_array::initialize(&session);

        crate::initialize(&session);

        session
    });

    #[test]
    fn test_between_rejects_empty_opaque_input() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let value = opaque_scalar(1i64)?;
        let empty = ExtensionArray::new(
            value.dtype().as_extension().clone(),
            PrimitiveArray::from_iter([] as [i64; 0]).into_array(),
        )
        .into_array();
        let bound = ConstantArray::new(value, 0).into_array();
        let expected = format!(
            "between requires the Ord claim, but {} does not hold it",
            empty.dtype()
        );

        let args = VecExecutionArgs::new(vec![empty, bound.clone(), bound], 0);
        let error = Between
            .execute(&NON_STRICT, &args, &mut ctx)
            .expect_err("between requires Ord even for an empty batch");

        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

        Ok(())
    }

    #[rstest]
    #[case::lower([TimeUnit::Microseconds, TimeUnit::Milliseconds], "lower")]
    #[case::upper([TimeUnit::Milliseconds, TimeUnit::Microseconds], "upper")]
    fn test_between_rejects_mismatched_bound_on_empty_input(
        #[case] bound_units: [TimeUnit; 2],
        #[case] mismatched_bound: &str,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let storage = PrimitiveArray::from_iter([] as [i64; 0]).into_array();
        let timestamp =
            |unit| TemporalArray::new_timestamp(storage.clone(), unit, None).into_array();
        let input = timestamp(TimeUnit::Milliseconds);
        let [lower, upper] = bound_units.map(timestamp);
        let expected = format!(
            "Array dtype {} does not match {mismatched_bound} dtype ",
            input.dtype()
        );
        let args = VecExecutionArgs::new(vec![input, lower, upper], 0);

        let error = Between
            .execute(&NON_STRICT, &args, &mut ctx)
            .expect_err("the bounds must match the input dtype even for an empty batch");

        assert!(error.to_string().starts_with(&expected), "{error}");

        Ok(())
    }

    #[test]
    fn test_constant_between_reducer_declines_opaque() -> VortexResult<()> {
        let constant = ConstantArray::new(opaque_scalar(1i64)?, 1);
        let bound = constant.clone().into_array();

        let result =
            <Constant as BetweenReduce>::between(constant.as_view(), &bound, &bound, &NON_STRICT)?;
        assert!(result.is_none());

        Ok(())
    }

    const NON_STRICT: BetweenOptions = BetweenOptions {
        lower_strict: StrictComparison::NonStrict,
        upper_strict: StrictComparison::NonStrict,
    };

    /// `len` null `i32` values held as a [`ConstantArray`], which is what `as_constant` sees.
    fn null_i32s(len: usize) -> ArrayRef {
        let null = Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable));
        ConstantArray::new(null, len).into_array()
    }

    #[test]
    fn test_between_accepts_timestamp() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = TemporalArray::new_timestamp(
            buffer![0i64, 1000, 2000, 3000].into_array(),
            TimeUnit::Milliseconds,
            None,
        )
        .into_array();
        let bound = |value: i64| Scalar::try_new(input.dtype().clone(), Some(value.into()));
        let lower = lit(bound(1000)?);
        let upper = lit(bound(2000)?);

        let result = input.apply(&between(root(), lower, upper, NON_STRICT))?;
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([false, true, true, false]),
            &mut ctx
        );

        Ok(())
    }

    #[test]
    fn lazy_validity() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();

        let x = PrimitiveArray::from_option_iter([Some(10), Some(10), Some(1)]).into_array();
        let lo = PrimitiveArray::from_option_iter([None, None, Some(0)]).into_array();
        let hi = PrimitiveArray::from_option_iter([Some(5), Some(50), Some(5)]).into_array();

        let data = StructArray::from_fields(&[("x", x), ("lo", lo), ("hi", hi)])?.into_array();
        let lazy = data.apply(&between(col("x"), col("lo"), col("hi"), NON_STRICT))?;

        let Validity::Array(validity) = lazy.validity()? else {
            vortex_bail!("non-lazy validity");
        };
        assert_eq!(
            validity.encoding_id().to_string(),
            "vortex.scalar_fn_validity"
        );
        assert_arrays_eq!(validity, BoolArray::from_iter([true, false, true]), ctx);
        Ok(())
    }

    /// A declared validity expression must agree with the mask of the executed result.
    ///
    /// The bounds are columns rather than literals so that a null bound reaches execution
    /// instead of being intercepted as a constant.
    #[test]
    fn validity_agrees_with_execution() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();

        //  x     lo     hi     expected
        //  10    null   5      false, since the upper bound alone falsifies the row
        //  10    null   50     null, since neither bound falsifies the row
        //  1     0      5      true
        let x = PrimitiveArray::from_option_iter([Some(10), Some(10), Some(1)]).into_array();
        let lo = PrimitiveArray::from_option_iter([None, None, Some(0)]).into_array();
        let hi = PrimitiveArray::from_option_iter([Some(5), Some(50), Some(5)]).into_array();
        let data = StructArray::from_fields(&[("x", x), ("lo", lo), ("hi", hi)])?.into_array();

        let expr = between(col("x"), col("lo"), col("hi"), NON_STRICT);

        let executed = data
            .clone()
            .apply(&expr)?
            .execute::<BoolArray>(ctx)?
            .opt_bool_vec(ctx);

        let validity_expr = expr.bind(data.dtype())?.validity()?;
        let declared = data
            .apply_bound(&validity_expr)?
            .execute::<BoolArray>(ctx)?
            .bool_vec(ctx);

        assert_eq!(executed, [Some(false), None, Some(true)]);
        assert_eq!(
            executed.iter().map(Option::is_some).collect::<Vec<_>>(),
            declared
        );

        Ok(())
    }

    #[test]
    fn is_not_strict() {
        let expr = between(
            root(),
            lit(0),
            lit(100),
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
        );

        assert!(!expr.as_scalar().is_some_and(|f| f.signature().is_strict()));
    }

    #[test]
    fn test_display() {
        let expr = between(
            get_item("score", root()),
            lit(10),
            lit(50),
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::Strict,
            },
        );
        assert_eq!(expr.to_string(), "(10i32 <= $.score < 50i32)");

        let expr2 = between(
            root(),
            lit(0),
            lit(100),
            BetweenOptions {
                lower_strict: StrictComparison::Strict,
                upper_strict: StrictComparison::NonStrict,
            },
        );
        assert_eq!(expr2.to_string(), "(0i32 < $ <= 100i32)");
    }

    #[rstest]
    #[case(StrictComparison::NonStrict, StrictComparison::NonStrict, vec![0, 1, 2, 3])]
    #[case(StrictComparison::NonStrict, StrictComparison::Strict, vec![0, 1])]
    #[case(StrictComparison::Strict, StrictComparison::NonStrict, vec![0, 2])]
    #[case(StrictComparison::Strict, StrictComparison::Strict, vec![0])]
    fn test_bounds(
        #[case] lower_strict: StrictComparison,
        #[case] upper_strict: StrictComparison,
        #[case] expected: Vec<u64>,
    ) {
        let lower = buffer![0, 0, 0, 0, 2].into_array();
        let array = buffer![1, 0, 1, 0, 1].into_array();
        let upper = buffer![2, 1, 1, 0, 0].into_array();
        let ctx = &mut SESSION.create_execution_ctx();

        let matches = between_canonical(
            &array,
            &lower,
            &upper,
            &BetweenOptions {
                lower_strict,
                upper_strict,
            },
            ctx,
        )
        .unwrap()
        .execute::<BoolArray>(ctx)
        .unwrap();

        let indices = to_int_indices(matches, ctx).unwrap();
        assert_eq!(indices, expected);
    }

    #[test]
    fn test_constants() {
        let lower = buffer![0, 0, 2, 0, 2].into_array();
        let array = buffer![1, 0, 1, 0, 1].into_array();
        let ctx = &mut SESSION.create_execution_ctx();

        // upper is null
        let upper = ConstantArray::new(
            Scalar::null(DType::Primitive(PType::I32, Nullability::Nullable)),
            5,
        )
        .into_array();

        let matches = between_canonical(
            &array,
            &lower,
            &upper,
            &BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
            ctx,
        )
        .unwrap()
        .execute::<BoolArray>(ctx)
        .unwrap();

        // The rows the lower bound already falsified stay false rather than becoming null.
        assert_eq!(
            matches.opt_bool_vec(ctx),
            [None, None, Some(false), None, Some(false)]
        );

        // upper is a fixed constant
        let upper = ConstantArray::new(Scalar::from(2), 5).into_array();
        let matches = between_canonical(
            &array,
            &lower,
            &upper,
            &BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
            ctx,
        )
        .unwrap()
        .execute::<BoolArray>(ctx)
        .unwrap();
        let indices = to_int_indices(matches, ctx).unwrap();
        assert_eq!(indices, vec![0, 1, 3]);

        // lower is also a constant
        let lower = ConstantArray::new(Scalar::from(0), 5).into_array();

        let matches = between_canonical(
            &array,
            &lower,
            &upper,
            &BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
            ctx,
        )
        .unwrap()
        .execute::<BoolArray>(ctx)
        .unwrap();
        let indices = to_int_indices(matches, ctx).unwrap();
        assert_eq!(indices, vec![0, 1, 2, 3, 4]);
    }

    /// `Between` is not strict, so a null bound only makes a row null when the surviving
    /// comparison is not already false. This must not depend on how the bound is encoded, and
    /// compression stores an all-null chunk as a [`ConstantArray`].
    #[rstest]
    #[case::primitive_nulls(PrimitiveArray::from_option_iter([None::<i32>, None]).into_array())]
    #[case::constant_null(null_i32s(2))]
    fn null_lower_bound(#[case] lower: ArrayRef) -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let array = buffer![10, 10].into_array();
        let upper = buffer![5, 50].into_array();

        let result = between_canonical(&array, &lower, &upper, &NON_STRICT, ctx)?
            .execute::<BoolArray>(ctx)?;

        // Row 0 stays false because the upper bound falsifies it on its own.
        assert_eq!(result.opt_bool_vec(ctx), [Some(false), None]);

        Ok(())
    }

    #[test]
    fn null_skips_bounds() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let data = BoolArray::from_iter([false, false]).into_array();
        // Every row of the value is null, but only execution shows it.
        let value = case_when_no_else(root(), lit(1i32));
        let lower = cast(value.clone(), PType::I32.into());
        let lazy = data.apply(&between(value, lower, lit(5i32), NON_STRICT))?;

        let null = Scalar::null(Bool(Nullability::Nullable));
        assert_eq!(lazy.execute_scalar(0, ctx)?, null);
        assert_arrays_eq!(lazy, ConstantArray::new(null, 2), ctx);
        Ok(())
    }

    /// With both bounds null no comparison can falsify a row, so every row is null.
    #[test]
    fn both_bounds_null() -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let array = buffer![10, 10].into_array();
        let bound = null_i32s(2);

        let result = between_canonical(&array, &bound, &bound, &NON_STRICT, ctx)?
            .execute::<BoolArray>(ctx)?;

        assert_eq!(result.opt_bool_vec(ctx), [None, None]);

        Ok(())
    }

    /// Compression stores an all-null chunk as a [`ConstantArray`]. Its rows must come out null
    /// rather than false, since `NOT` turns a false row into a match.
    #[rstest]
    #[case::f64(Scalar::null_native::<f64>(), Scalar::from(-0.0f64), Scalar::from(0.0f64))]
    #[case::i32(Scalar::null_native::<i32>(), Scalar::from(0i32), Scalar::from(0i32))]
    fn constant_null_array(
        #[case] null: Scalar,
        #[case] lower: Scalar,
        #[case] upper: Scalar,
    ) -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let array = ConstantArray::new(null, 3).into_array();
        let lower = ConstantArray::new(lower, 3).into_array();
        let upper = ConstantArray::new(upper, 3).into_array();

        let between = array.between(lower, upper, NON_STRICT)?;
        let not_between = between.not()?;

        assert_eq!(
            between.execute::<BoolArray>(ctx)?.opt_bool_vec(ctx),
            [None, None, None]
        );
        assert_eq!(
            not_between.execute::<BoolArray>(ctx)?.opt_bool_vec(ctx),
            [None, None, None]
        );

        Ok(())
    }

    fn decimal_bound(value: i16, precision: u8, scale: i8) -> ArrayRef {
        let dtype = DecimalDType::new(precision, scale);
        let scalar = Scalar::decimal(DecimalValue::I16(value), dtype, Nullability::NonNullable);
        ConstantArray::new(scalar, 1).into_array()
    }

    #[rstest]
    #[case::lower_outside_native_width(decimal_bound(500, 4, 0), decimal_bound(1, 2, 0))]
    #[case::upper_at_another_scale(decimal_bound(0, 2, 0), decimal_bound(10, 2, 1))]
    fn kernel_declines_mismatched_decimal_bound(
        #[case] lower: ArrayRef,
        #[case] upper: ArrayRef,
    ) -> VortexResult<()> {
        let array = DecimalArray::from_iter([1i8], DecimalDType::new(2, 0));
        let result = <Decimal as BetweenKernel>::between(
            array.as_view(),
            &lower,
            &upper,
            &NON_STRICT,
            &mut SESSION.create_execution_ctx(),
        )?;
        assert!(result.is_none());
        Ok(())
    }

    #[rstest]
    #[case::open(StrictComparison::Strict, StrictComparison::Strict, false, false)]
    #[case::left_open(StrictComparison::Strict, StrictComparison::NonStrict, false, true)]
    #[case::right_open(StrictComparison::NonStrict, StrictComparison::Strict, true, false)]
    #[case::closed(StrictComparison::NonStrict, StrictComparison::NonStrict, true, true)]
    fn test_between_decimal(
        #[case] lower_strict: StrictComparison,
        #[case] upper_strict: StrictComparison,
        #[case] includes_lower: bool,
        #[case] includes_upper: bool,
    ) -> VortexResult<()> {
        let ctx = &mut SESSION.create_execution_ctx();
        let dtype = DecimalDType::new(3, 2);
        let array =
            DecimalArray::from_option_iter([Some(100i16), Some(200), None, Some(400)], dtype)
                .into_array();
        let lower = Scalar::decimal(DecimalValue::I128(100), dtype, Nullability::NonNullable);
        let upper = Scalar::decimal(DecimalValue::I128(400), dtype, Nullability::NonNullable);
        let options = BetweenOptions {
            lower_strict,
            upper_strict,
        };

        let result = between_canonical(
            &array,
            &ConstantArray::new(lower, array.len()).into_array(),
            &ConstantArray::new(upper, array.len()).into_array(),
            &options,
            ctx,
        )?;
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([Some(includes_lower), Some(true), None, Some(includes_upper)]),
            ctx
        );

        Ok(())
    }

    /// A bound can exceed the range of a compressed child while fitting the logical precision.
    #[rstest]
    #[case::upper_above(1, 82_246, [true, true, true, true])]
    #[case::lower_above(82_246, 4, [false; 4])]
    #[case::upper_below(1, -82_246, [false; 4])]
    #[case::lower_below(-82_246, 2, [true, true, false, false])]
    fn test_between_decimal_narrow_child(
        #[case] lower: i32,
        #[case] upper: i32,
        #[case] expected: [bool; 4],
    ) -> VortexResult<()> {
        let dtype = DecimalDType::new(5, -67);
        let child = DecimalArray::from_iter([1i16, 2, 3, 4], DecimalDType::new(4, -67));
        let array = WidenArray::try_new(
            child.into_array(),
            DType::Decimal(dtype, Nullability::NonNullable),
        )?;
        let bound = |value: i32| {
            let scalar = Scalar::decimal(DecimalValue::I32(value), dtype, Nullability::NonNullable);
            ConstantArray::new(scalar, array.len()).into_array()
        };
        let lower = bound(lower);
        let upper = bound(upper);

        let result = array.into_array().between(lower, upper, NON_STRICT)?;
        assert_arrays_eq!(
            result,
            BoolArray::from_iter(expected),
            &mut SESSION.create_execution_ctx()
        );

        Ok(())
    }

    /// A non-canonical input is executed through the executor before the between kernel runs.
    #[test]
    fn executes_non_canonical_input_iteratively() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let chunks = vec![
            PrimitiveArray::from_iter([1i32, 5]).into_array(),
            PrimitiveArray::from_iter([9i32, 12]).into_array(),
        ];
        let dtype = chunks[0].dtype().clone();
        let chunked = vortex_array::arrays::ChunkedArray::try_new(chunks, dtype)?.into_array();
        let result = chunked.between(
            ConstantArray::new(5i32, 4).into_array(),
            ConstantArray::new(10i32, 4).into_array(),
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::Strict,
            },
        )?;

        assert_arrays_eq!(
            result,
            BoolArray::from_iter([false, true, true, false]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_display_tree_between() {
        use insta::assert_snapshot;
        let between_expr = between(
            get_item("score", root()),
            lit(0),
            lit(100),
            BetweenOptions {
                lower_strict: StrictComparison::NonStrict,
                upper_strict: StrictComparison::NonStrict,
            },
        );
        assert_snapshot!(between_expr.display_tree().to_string(), @r"
        vortex.between(lower_strict: <=, upper_strict: <=)
        ├── array: vortex.get_item(score)
        │   └── input: vortex.root()
        ├── lower: vortex.literal(0i32)
        └── upper: vortex.literal(100i32)
        ");
    }

    #[test]
    fn between_serde() -> VortexResult<()> {
        let expr = between(
            lit(1),
            root(),
            get_item("a", root()),
            BetweenOptions {
                lower_strict: StrictComparison::Strict,
                upper_strict: StrictComparison::Strict,
            },
        );
        let proto = expr.serialize_proto()?;
        assert_eq!(Expression::from_proto(&proto, &SESSION)?, expr);
        Ok(())
    }

    /// A constant-null input or two constant-null bounds fold `between` to null without evaluating
    /// fallible sibling operands on either expression optimization or array execution.
    #[test]
    fn null_input_and_null_bounds_skip_fallible_operands() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = PrimitiveArray::from_iter([1i32, 2, 3]).into_array();
        let fallible = || numeric(NumericOperator::Div, root(), lit(0i32));
        assert!(
            input
                .clone()
                .apply(&fallible())?
                .execute::<Canonical>(&mut ctx)
                .is_err()
        );

        let null_i32 = || lit(Scalar::null_native::<i32>());
        let expected = ConstantArray::new(Scalar::null(Bool(Nullability::Nullable)), 3);

        for expr in [
            between(null_i32(), fallible(), fallible(), NON_STRICT),
            between(fallible(), null_i32(), null_i32(), NON_STRICT),
        ] {
            let optimized = expr.bind(input.dtype())?.optimize_recursive()?;
            assert_arrays_eq!(input.clone().apply_bound(&optimized)?, expected, &mut ctx);
            assert_arrays_eq!(input.clone().apply(&expr)?, expected, &mut ctx);
        }
        Ok(())
    }
}
