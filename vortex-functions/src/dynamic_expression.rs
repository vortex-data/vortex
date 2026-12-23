// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Predicates with fixed inputs and a body that changes during execution.

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::sync::Arc;

use parking_lot::RwLock;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::scalar_fn::ScalarFnProbe;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::Nullability;
use vortex_array::expr::BoundExpression;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_array::validity::Validity;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_expr::ArrayExprExt;
use vortex_session::registry::CachedId;

/// A source of a predicate that can change while a query runs, such as the build-side bounds of
/// a hash join or the threshold of a top-N operator in a compute engine.
pub trait DynamicExpressionSource: Debug + Display + Send + Sync + 'static {
    /// A monotonically increasing counter, incremented whenever [`Self::current`] can return a
    /// different predicate, including a bound becoming available or a filter completing.
    /// A generation must not be reused for another predicate.
    fn generation(&self) -> u64;

    /// The current predicate, bound against `scope`.
    ///
    /// The scope is a struct whose field `i`, named by [`input_field_name`], holds the child `i`
    /// of the dynamic expression. The predicate must return a boolean.
    fn current(&self, scope: &DType) -> VortexResult<BoundExpression>;
}

/// The name of the scope field that holds child `idx` of a dynamic expression.
pub fn input_field_name(idx: usize) -> FieldName {
    FieldName::from(idx.to_string())
}

/// A predicate that a [`DynamicExpressionSource`] can replace while a query runs.
///
/// The children of the expression are the inputs that every predicate of the source can read, so
/// the columns a scan must read are known before the source has its first predicate. Each
/// evaluation reads the current predicate of the source. This process-local expression is not
/// serializable.
#[derive(Clone)]
pub struct DynamicExpression;

impl ScalarFnVTable for DynamicExpression {
    type Options = DynamicExpressionOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.dynamic_expression");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Variadic { min: 0, max: None }
    }

    fn child_name(&self, _options: &Self::Options, child_idx: usize) -> ChildName {
        ChildName::from(Arc::from(input_field_name(child_idx).as_ref()))
    }

    fn fmt_sql(
        &self,
        options: &Self::Options,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        write!(f, "dynamic({}", options.source)?;
        for idx in 0..expr.display_children_count() {
            write!(f, ", ")?;
            Display::fmt(expr.display_child(idx), f)?;
        }
        write!(f, ")")
    }

    fn return_dtype(&self, _options: &Self::Options, _arg_dtypes: &[DType]) -> VortexResult<DType> {
        // The predicate can change, so the dtype must cover every predicate of the source.
        Ok(DType::Bool(Nullability::Nullable))
    }

    fn supports(
        &self,
        _supports: SupportsFn<'_>,
        _options: &Self::Options,
        _args: &[DType],
    ) -> bool {
        // The predicate is supplied dynamically at execution time.
        true
    }

    fn probe_scalar(
        &self,
        _options: &Self::Options,
        args: &mut ScalarFnProbe<'_, '_>,
    ) -> VortexResult<Scalar> {
        args.probe_expanded()
    }

    fn probe_is_valid(
        &self,
        _options: &Self::Options,
        args: &mut ScalarFnProbe<'_, '_>,
    ) -> VortexResult<bool> {
        args.probe_expanded_is_valid()
    }

    fn execute(
        &self,
        options: &Self::Options,
        args: &dyn ExecutionArgs,
        _ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let inputs = (0..args.num_inputs())
            .map(|idx| args.get(idx))
            .collect::<VortexResult<Vec<_>>>()?;
        let names = (0..inputs.len())
            .map(input_field_name)
            .collect::<FieldNames>();
        let scope = StructArray::try_new(names, inputs, args.row_count(), Validity::NonNullable)?
            .into_array();

        // Return the predicate unexecuted, so that a caller that needs only its validity can
        // derive it from the predicate's own functions without evaluating values.
        let predicate = options.current(scope.dtype())?;
        scope
            .apply_bound(&predicate)?
            .cast(DType::Bool(Nullability::Nullable))
    }
}

/// The options of a [`DynamicExpression`]: its source, and the predicate last bound from it.
#[derive(Clone)]
pub struct DynamicExpressionOptions {
    source: Arc<dyn DynamicExpressionSource>,
    bound: Arc<RwLock<BoundPredicates>>,
}

/// The predicate of the source as of a generation, bound against each scope it was read with.
///
/// A scan reads the predicate with the dtypes of the bound inputs and executes it with the dtypes
/// of the input arrays, which can differ, so each scope keeps its own binding.
#[derive(Default)]
struct BoundPredicates {
    generation: u64,
    by_scope: Vec<(DType, BoundExpression)>,
}

impl DynamicExpressionOptions {
    /// Create options that read predicates from `source`.
    pub fn new(source: Arc<dyn DynamicExpressionSource>) -> Self {
        Self {
            source,
            bound: Arc::new(RwLock::new(BoundPredicates::default())),
        }
    }

    /// The source of the predicates.
    pub fn source(&self) -> &Arc<dyn DynamicExpressionSource> {
        &self.source
    }

    /// The current predicate of the source, bound against `scope`.
    ///
    /// A predicate is bound once for each generation of the source and scope.
    pub fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
        let generation = self.source.generation();
        {
            let bound = self.bound.read();
            if bound.generation == generation
                && let Some((_, predicate)) = bound
                    .by_scope
                    .iter()
                    .find(|(bound_scope, _)| bound_scope == scope)
            {
                return Ok(predicate.clone());
            }
        }

        let mut bound = self.bound.write();
        if bound.generation != generation {
            bound.generation = generation;
            bound.by_scope.clear();
        }
        if let Some((_, predicate)) = bound
            .by_scope
            .iter()
            .find(|(bound_scope, _)| bound_scope == scope)
        {
            return Ok(predicate.clone());
        }

        let predicate = self.source.current(scope)?;
        vortex_ensure!(
            matches!(predicate.dtype(), DType::Bool(_)),
            "Dynamic expression {} must return a boolean, got {}",
            self.source,
            predicate.dtype()
        );
        bound.by_scope.push((scope.clone(), predicate.clone()));
        Ok(predicate)
    }
}

impl Debug for DynamicExpressionOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicExpressionOptions")
            .field("source", &self.source)
            .finish()
    }
}

impl Display for DynamicExpressionOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        Display::fmt(&self.source, f)
    }
}

/// Equality and hashing use the identity of the source, so a new predicate of the source does not
/// change the identity of the expression tree.
impl PartialEq for DynamicExpressionOptions {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.source, &other.source)
    }
}

impl Eq for DynamicExpressionOptions {}

impl Hash for DynamicExpressionOptions {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.source).cast::<()>().hash(state);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;

    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::scalar::NumericOperator;
    use vortex_buffer::buffer;
    use vortex_expr::and;
    use vortex_expr::col;
    use vortex_expr::eq;
    use vortex_expr::get_item;
    use vortex_expr::is_not_null;
    use vortex_expr::lit;
    use vortex_expr::lt;
    use vortex_expr::root;
    use vortex_session::VortexSession;

    use super::*;
    use crate::dynamic::DynamicExprUpdates;
    use crate::expr::dynamic_expression;
    use crate::expr::is_null;

    #[derive(Debug, Default)]
    struct Threshold(AtomicU64);

    impl Display for Threshold {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "threshold")
        }
    }

    impl DynamicExpressionSource for Threshold {
        fn generation(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }

        fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
            match self.generation() {
                0 => lit(true).bind(scope),
                value => lt(get_item(input_field_name(0), root()), lit(value)).bind(scope),
            }
        }
    }

    #[test]
    fn execution_and_update_tracking_follow_current_predicates() -> VortexResult<()> {
        let threshold = Arc::new(Threshold::default());
        let expression = dynamic_expression(
            Arc::clone(&threshold) as Arc<dyn DynamicExpressionSource>,
            [col("a")],
        );
        let input =
            StructArray::from_fields(&[("a", buffer![1u64, 5, 10].into_array())])?.into_array();
        let expression = expression.bind(input.dtype())?.optimize_recursive()?;
        let updates = DynamicExprUpdates::new(&expression).unwrap();
        let mut ctx = VortexSession::empty().create_execution_ctx();
        for (value, version, expected) in [
            (0, 0, [true, true, true]),
            (6, 1, [true, true, false]),
            (12, 2, [true, true, true]),
        ] {
            threshold.0.store(value, Ordering::SeqCst);
            assert_eq!(updates.version(), version);
            assert_eq!(updates.version(), version);
            assert_arrays_eq!(
                input.clone().apply_bound(&expression)?,
                BoolArray::from_iter(expected.map(Some)),
                &mut ctx
            );
        }
        Ok(())
    }

    #[derive(Debug)]
    struct SelfEquality;

    impl Display for SelfEquality {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "self_equality")
        }
    }

    impl DynamicExpressionSource for SelfEquality {
        fn generation(&self) -> u64 {
            0
        }

        fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
            eq(root(), root()).bind(scope)
        }
    }

    /// The predicate compares the non-nullable scope of inputs, so its validity does not depend on
    /// the values of the input's field, which overflow here.
    #[test]
    fn validity_skips_predicate_input_values() -> VortexResult<()> {
        let overflowing = buffer![38036u16, 64764].into_array().numeric(
            ConstantArray::new(64513u16, 2).into_array(),
            NumericOperator::Mul,
        )?;
        let input = StructArray::try_new(
            FieldNames::from(["a"]),
            [overflowing],
            2,
            Validity::AllValid,
        )?
        .into_array();
        let dyn_expr = dynamic_expression(Arc::new(SelfEquality), [root()]);
        let dyn_arr = input.clone().apply(&dyn_expr)?;
        let valid = input.clone().apply(&is_not_null(dyn_expr.clone()))?;
        let invalid = input.apply(&is_null(dyn_expr))?;

        let mut ctx = VortexSession::empty().create_execution_ctx();
        assert_arrays_eq!(valid, BoolArray::from_iter([true, true]), &mut ctx);
        assert_arrays_eq!(invalid, BoolArray::from_iter([false, false]), &mut ctx);
        let mut valid_probe = valid.repeated_probe();
        let mut invalid_probe = invalid.repeated_probe();
        let mut dyn_probe = dyn_arr.repeated_probe();
        for row in 0..2 {
            assert_eq!(valid.execute_scalar(row, &mut ctx)?, Scalar::from(true));
            assert_eq!(
                valid_probe.execute_scalar(row, &mut ctx)?,
                Scalar::from(true)
            );
            assert_eq!(invalid.execute_scalar(row, &mut ctx)?, Scalar::from(false));
            assert_eq!(
                invalid_probe.execute_scalar(row, &mut ctx)?,
                Scalar::from(false)
            );
            assert!(dyn_arr.probe().execute_is_valid(row, &mut ctx)?);
            assert!(dyn_probe.execute_is_valid(row, &mut ctx)?);
        }
        Ok(())
    }

    #[derive(Debug, Default)]
    struct SwitchablePredicate(AtomicU64);

    impl Display for SwitchablePredicate {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "switchable")
        }
    }

    impl DynamicExpressionSource for SwitchablePredicate {
        fn generation(&self) -> u64 {
            self.0.load(Ordering::SeqCst)
        }

        fn current(&self, scope: &DType) -> VortexResult<BoundExpression> {
            match self.generation() {
                // Ignores child 1 completely.
                0 => lt(get_item(input_field_name(0), root()), lit(5u64)).bind(scope),
                // Short-circuits child 1 via Kleene AND with false.
                _ => and(
                    lit(false),
                    lt(get_item(input_field_name(1), root()), lit(10u16)),
                )
                .bind(scope),
            }
        }
    }

    #[test]
    fn probe_skips_unused_or_short_circuited_fallible_inputs_and_tracks_generation()
    -> VortexResult<()> {
        let source = Arc::new(SwitchablePredicate::default());
        let overflowing = buffer![38036u16, 64764].into_array().numeric(
            ConstantArray::new(64513u16, 2).into_array(),
            NumericOperator::Mul,
        )?;
        let input = StructArray::from_fields(&[
            ("a", buffer![1u64, 10].into_array()),
            ("bad", overflowing),
        ])?
        .into_array();
        let expr = dynamic_expression(
            Arc::clone(&source) as Arc<dyn DynamicExpressionSource>,
            [col("a"), col("bad")],
        );
        let array = input.apply(&expr)?;

        let mut ctx = VortexSession::empty().create_execution_ctx();
        let mut probe = array.repeated_probe();

        assert_arrays_eq!(
            array,
            BoolArray::from_iter([Some(true), Some(false)]),
            &mut ctx
        );
        assert_eq!(array.execute_scalar(0, &mut ctx)?, Scalar::from(Some(true)));
        assert_eq!(
            probe.execute_scalar(1, &mut ctx)?,
            Scalar::from(Some(false))
        );

        // Advance generation: repeated probe observes the new predicate and still skips `bad`.
        source.0.store(1, Ordering::SeqCst);
        assert_arrays_eq!(
            array,
            BoolArray::from_iter([Some(false), Some(false)]),
            &mut ctx
        );
        assert_eq!(
            array.execute_scalar(0, &mut ctx)?,
            Scalar::from(Some(false))
        );
        assert_eq!(
            probe.execute_scalar(0, &mut ctx)?,
            Scalar::from(Some(false))
        );
        assert_eq!(
            probe.execute_scalar(1, &mut ctx)?,
            Scalar::from(Some(false))
        );
        Ok(())
    }
}
