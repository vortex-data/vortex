// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Comparisons against a changing scalar and version tracking for dynamic expressions.
//!
//! A query can tighten a bound as it reads rows. The bound's dtype stays fixed, so binding
//! can check the operator's claim before the first value arrives.

use std::fmt::Debug;
use std::fmt::Display;
use std::fmt::Formatter;
use std::hash::Hash;
use std::hash::Hasher;
use std::slice;
use std::sync::Arc;

use parking_lot::Mutex;
use vortex_array::ArrayDataRef;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::dtype::DType;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::VecExecutionArgs;
use vortex_array::scalar_fn::builtin::compare::Compare;
use vortex_array::scalar_fn::builtin::compare::CompareOptions;
use vortex_array::scalar_fn::builtin::operators::CompareMode;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_expr::BoundExpression;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::NodeVisitor;
use vortex_expr::traversal::TraversalOrder;
use vortex_session::registry::CachedId;

use crate::dynamic_expression::DynamicExpression;
use crate::dynamic_expression::DynamicExpressionSource;

/// Compares each row with a scalar that can change during a query.
///
/// For example, `ORDER BY price LIMIT 10` can lower the maximum price as it finds cheaper rows.
/// Until the first bound arrives, every row gets the [default](DynamicComparisonExpr::default).
#[derive(Clone)]
pub struct DynamicComparison;

impl ScalarFnVTable for DynamicComparison {
    type Options = DynamicComparisonExpr;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.dynamic");
        *ID
    }

    fn arity(&self, _options: &Self::Options) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _instance: &Self::Options, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("lhs"),
            _ => unreachable!(),
        }
    }

    fn fmt_sql(
        &self,
        dynamic: &DynamicComparisonExpr,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> std::fmt::Result {
        Display::fmt(expr.display_child(0), f)?;
        write!(f, " {} dynamic(", dynamic.operator)?;
        if dynamic.compare_mode.float_order().is_some() && !dynamic.compare_mode.is_total_order() {
            write!(f, "mode=[{}], ", dynamic.compare_mode)?;
        }
        match dynamic.scalar() {
            None => write!(f, "scalar=<none>")?,
            Some(scalar) => write!(f, "scalar={scalar}")?,
        }
        write!(f, ")")
    }

    fn return_dtype(
        &self,
        dynamic: &DynamicComparisonExpr,
        arg_dtypes: &[DType],
    ) -> VortexResult<DType> {
        let lhs = &arg_dtypes[0];
        let rhs = dynamic.dtype();
        vortex_ensure!(
            rhs.eq_ignore_nullability(lhs),
            "Incompatible dtypes for dynamic comparison: expected {rhs} (ignore nullability) but got {lhs}"
        );
        lhs.require_claim(dynamic.operator.required_claim(), dynamic.operator)?;
        dynamic.compare_mode.float_order_for(lhs)?;

        Ok(DType::Bool(lhs.nullability() | rhs.nullability()))
    }

    fn supports(
        &self,
        supports: SupportsFn<'_>,
        dynamic: &DynamicComparisonExpr,
        args: &[DType],
    ) -> bool {
        let [lhs] = args else {
            return false;
        };
        if !dynamic.rhs.dtype.eq_ignore_nullability(lhs) {
            return false;
        }

        let compare = ArrayDataRef::from(
            &Compare.bind(CompareOptions::new(dynamic.operator, dynamic.compare_mode)),
        );

        supports(&compare, &[lhs.clone(), dynamic.rhs.dtype.clone()])
    }

    fn execute(
        &self,
        dynamic: &Self::Options,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let lhs = args.get(0)?;
        let dtype = self.return_dtype(dynamic, slice::from_ref(lhs.dtype()))?;
        let Some(scalar) = dynamic.rhs.scalar() else {
            let default = Scalar::bool(dynamic.default, dtype.nullability());
            return Ok(ConstantArray::new(default, args.row_count()).into_array());
        };

        let rhs = ConstantArray::new(scalar, args.row_count()).into_array();
        let operands = VecExecutionArgs::new(vec![lhs, rhs], args.row_count());
        Compare
            .bind(CompareOptions::new(dynamic.operator, dynamic.compare_mode))
            .execute(&operands, ctx)
    }

    fn is_strict(&self, _options: &Self::Options) -> bool {
        false
    }

    /// Binding checks the comparison even if the first batch uses the default.
    fn is_infallible(&self, _options: &Self::Options) -> bool {
        true
    }
}

/// The operator, shared source of scalar values, and default for a [`DynamicComparison`].
#[derive(Clone, Debug)]
pub struct DynamicComparisonExpr {
    pub(crate) operator: CompareOperator,
    pub(crate) compare_mode: CompareMode,
    pub(crate) rhs: Arc<Rhs>,
    // Default value for the dynamic comparison.
    pub(crate) default: bool,
}

impl DynamicComparisonExpr {
    /// The comparison applied between the input and the dynamic value.
    pub fn operator(&self) -> CompareOperator {
        self.operator
    }

    /// How the comparison orders floats.
    pub fn compare_mode(&self) -> CompareMode {
        self.compare_mode
    }

    /// The same comparison, but with floats ordered in `compare_mode`.
    pub fn with_compare_mode(&self, compare_mode: CompareMode) -> Self {
        Self {
            compare_mode,
            ..self.clone()
        }
    }

    /// The result used while the dynamic value is not yet known.
    pub fn default(&self) -> bool {
        self.default
    }

    /// The dtype of the dynamic value, whether or not the value is known yet.
    pub fn dtype(&self) -> &DType {
        &self.rhs.dtype
    }

    /// A comparison against the same dynamic value with a different operator and default. The
    /// compare mode does not change.
    pub fn with_operator(&self, operator: CompareOperator, default: bool) -> Self {
        Self {
            operator,
            compare_mode: self.compare_mode,
            rhs: Arc::clone(&self.rhs),
            default,
        }
    }

    /// Reads the current bound, or returns `None` while the comparison uses its default.
    ///
    /// # Panics
    ///
    /// Panics if the source returns a value incompatible with [`Self::dtype`].
    pub fn scalar(&self) -> Option<Scalar> {
        (self.rhs.value)().map(|v| {
            Scalar::try_new(self.rhs.dtype.clone(), Some(v))
                .vortex_expect("`DynamicComparisonExpr` was invalid")
        })
    }
}

impl Display for DynamicComparisonExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {}",
            self.operator,
            self.scalar()
                .map_or_else(|| "<none>".to_string(), |v| v.to_string())
        )
    }
}

impl PartialEq for DynamicComparisonExpr {
    fn eq(&self, other: &Self) -> bool {
        self.operator == other.operator
            && self.compare_mode == other.compare_mode
            && Arc::ptr_eq(&self.rhs, &other.rhs)
            && self.default == other.default
    }
}
impl Eq for DynamicComparisonExpr {}

impl Hash for DynamicComparisonExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.operator.hash(state);
        self.compare_mode.hash(state);
        Arc::as_ptr(&self.rhs).hash(state);
        self.default.hash(state);
    }
}

/// Hash and PartialEq are implemented based on the ptr of the value function, such that the
/// internal value doesn't impact the hash of an expression tree.
pub(crate) struct Rhs {
    // The right-hand side value is a function that returns an `Option<ScalarValue>`.
    pub(crate) value: Arc<dyn Fn() -> Option<ScalarValue> + Send + Sync>,
    // The data type of the right-hand side value.
    pub(crate) dtype: DType,
}

impl Rhs {
    pub fn scalar(&self) -> Option<Scalar> {
        (self.value)().map(|v| {
            Scalar::try_new(self.dtype.clone(), Some(v)).vortex_expect("`Rhs` was invalid")
        })
    }
}

impl Debug for Rhs {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rhs")
            .field("value", &"<dyn Fn() -> Option<ScalarValue> + Send + Sync>")
            .field("dtype", &self.dtype)
            .finish()
    }
}

/// A utility for checking whether any dynamic expressions have been updated.
pub struct DynamicExprUpdates {
    exprs: Box<[DynamicComparisonExpr]>,
    sources: Box<[Arc<dyn DynamicExpressionSource>]>,
    // Track the latest observed versions of each dynamic expression, along with a version counter.
    prev_versions: Mutex<ObservedVersions>,
}

struct ObservedVersions {
    version: u64,
    scalars: Vec<Option<Scalar>>,
    generations: Vec<u64>,
}

impl DynamicExprUpdates {
    /// Track dynamic scalar functions contained in a bound expression tree.
    pub fn new(expr: &BoundExpression) -> Option<Self> {
        #[derive(Default)]
        struct Visitor {
            exprs: Vec<DynamicComparisonExpr>,
            sources: Vec<Arc<dyn DynamicExpressionSource>>,
        }

        impl NodeVisitor<'_> for Visitor {
            type NodeTy = BoundExpression;

            fn visit_down(&mut self, node: &'_ Self::NodeTy) -> VortexResult<TraversalOrder> {
                if let Some(dynamic) = node.as_opt::<DynamicComparison>() {
                    self.exprs.push(dynamic.clone());
                }
                if let Some(dynamic) = node.as_opt::<DynamicExpression>() {
                    self.sources.push(Arc::clone(dynamic.source()));
                }
                Ok(TraversalOrder::Continue)
            }
        }

        let mut visitor = Visitor::default();
        expr.accept(&mut visitor).vortex_expect("Infallible");

        if visitor.exprs.is_empty() && visitor.sources.is_empty() {
            return None;
        }

        let exprs = visitor.exprs.into_boxed_slice();
        let sources = visitor.sources.into_boxed_slice();
        let scalars = exprs
            .iter()
            .map(|expr| {
                (expr.rhs.value)().map(|v| {
                    Scalar::try_new(expr.rhs.dtype.clone(), Some(v))
                        .vortex_expect("`DynamicExprUpdates` was invalid")
                })
            })
            .collect();
        let generations = sources.iter().map(|source| source.generation()).collect();

        Some(Self {
            exprs,
            sources,
            prev_versions: Mutex::new(ObservedVersions {
                version: 0,
                scalars,
                generations,
            }),
        })
    }

    pub fn version(&self) -> u64 {
        let mut guard = self.prev_versions.lock();

        let mut updated = false;
        for (i, expr) in self.exprs.iter().enumerate() {
            let current = expr.scalar();
            if current != guard.scalars[i] {
                // At least one expression has been updated.
                // We don't bail out early in order to avoid false positives for future calls
                // to `is_updated`.
                updated = true;
                guard.scalars[i] = current;
            }
        }
        for (i, source) in self.sources.iter().enumerate() {
            let current = source.generation();
            if current != guard.generations[i] {
                updated = true;
                guard.generations[i] = current;
            }
        }

        if updated {
            guard.version += 1;
        }

        guard.version
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicI32;
    use std::sync::atomic::Ordering;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::scalar_fn::builtin::operators::FloatOrder;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_expr::ArrayExprExt;
    use vortex_expr::col;
    use vortex_expr::root;
    use vortex_session::VortexSession;

    use super::*;
    use crate::expr::dynamic;
    use crate::expr::dynamic_with_mode;
    use crate::tests::opaque_scalar;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();

        vortex_array::initialize(&session);

        crate::initialize(&session);

        session
    });

    #[test]
    fn test_dynamic_comparison_requires_claim_at_binding() -> VortexResult<()> {
        let value = opaque_scalar(1i32)?;
        let dtype = value.dtype();
        let expr = dynamic(CompareOperator::Lt, || None, dtype.clone(), true, root());

        let error = expr
            .bind(dtype)
            .expect_err("dynamic comparison requires a claim even without a bound");
        let expected = format!("< requires the Ord claim, but {dtype} does not hold it");
        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

        Ok(())
    }

    #[test]
    fn test_dynamic_comparison_checks_claim_before_returning_default() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let value = opaque_scalar(1i64)?;
        let dtype = value.dtype().clone();
        let expected = format!("< requires the Ord claim, but {dtype} does not hold it");
        let args = VecExecutionArgs::new(vec![ConstantArray::new(value, 1).into_array()], 1);
        let expr = dynamic(CompareOperator::Lt, || None, dtype, true, root());

        let error = DynamicComparison
            .execute(expr.as_::<DynamicComparison>(), &args, &mut ctx)
            .expect_err("a dynamic comparison requires Ord even without a bound");
        assert_eq!(error.to_string().lines().next(), Some(expected.as_str()));

        Ok(())
    }

    #[test]
    fn is_not_strict() {
        let expr = dynamic(
            CompareOperator::Lt,
            || None,
            DType::Primitive(PType::I32, Nullability::NonNullable),
            true,
            root(),
        );

        assert!(!expr.as_scalar().is_some_and(|f| f.signature().is_strict()));
    }

    #[test]
    fn dtype_of_unknown_value() {
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let expr = dynamic(CompareOperator::Lt, || None, dtype.clone(), true, root());

        let options = expr.as_::<DynamicComparison>();
        assert_eq!(options.scalar(), None);
        assert_eq!(options.dtype(), &dtype);
    }

    #[test]
    fn return_dtype_bool() -> VortexResult<()> {
        let expr = dynamic(
            CompareOperator::Lt,
            || Some(5i32.into()),
            DType::Primitive(PType::I32, Nullability::NonNullable),
            true,
            root(),
        );
        let input_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        assert_eq!(
            expr.return_dtype(&input_dtype)?,
            DType::Bool(Nullability::NonNullable)
        );
        Ok(())
    }

    #[test]
    fn execute_with_value() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = buffer![1i32, 5, 10].into_array();
        let expr = dynamic(
            CompareOperator::Lt,
            || Some(5i32.into()),
            DType::Primitive(PType::I32, Nullability::NonNullable),
            true,
            root(),
        );
        let result = input.apply(&expr)?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);
        Ok(())
    }

    #[test]
    fn execute_without_value_default_true() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = buffer![1i32, 5, 10].into_array();
        let expr = dynamic(
            CompareOperator::Lt,
            || None,
            DType::Primitive(PType::I32, Nullability::NonNullable),
            true,
            root(),
        );
        let result = input.apply(&expr)?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, true, true]), &mut ctx);
        Ok(())
    }

    #[test]
    fn execute_without_value_default_false() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = buffer![1i32, 5, 10].into_array();
        let expr = dynamic(
            CompareOperator::Lt,
            || None,
            DType::Primitive(PType::I32, Nullability::NonNullable),
            false,
            root(),
        );
        let result = input.apply(&expr)?;
        assert_arrays_eq!(
            result,
            BoolArray::from_iter([false, false, false]),
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn execute_value_flips() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let threshold = Arc::new(AtomicI32::new(5));
        let threshold_clone = Arc::clone(&threshold);
        let expr = dynamic(
            CompareOperator::Lt,
            move || Some(threshold_clone.load(Ordering::SeqCst).into()),
            DType::Primitive(PType::I32, Nullability::NonNullable),
            true,
            root(),
        );
        let input = buffer![1i32, 5, 10].into_array();

        let result = input.clone().apply(&expr)?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, false, false]), &mut ctx);

        threshold.store(10, Ordering::SeqCst);
        let result = input.apply(&expr)?;
        assert_arrays_eq!(result, BoolArray::from_iter([true, true, false]), &mut ctx);

        Ok(())
    }

    #[test]
    fn binding_dynamic_comparisons_checks_float_order() -> VortexResult<()> {
        let bind = |dtype: DType, mode| {
            dynamic_with_mode(
                CompareOperator::Gt,
                mode,
                || None,
                dtype.clone(),
                true,
                root(),
            )
            .bind(&dtype)
        };
        bind(PType::I32.into(), CompareMode::UNSPECIFIED)?;
        let float = DType::Primitive(PType::F64, Nullability::Nullable);
        let error = bind(float.clone(), CompareMode::UNSPECIFIED).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires an explicit float order")
        );
        bind(float.clone(), CompareMode::TOTAL_ORDER)?;
        bind(float, CompareMode::new(FloatOrder::Canonical))?;
        Ok(())
    }

    #[test]
    fn fmt_sql_omits_unspecified_and_total_order_modes() {
        let int_dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let unspecified = dynamic_with_mode(
            CompareOperator::Gt,
            CompareMode::UNSPECIFIED,
            || Some(5i32.into()),
            int_dtype,
            true,
            col("a"),
        );
        assert_eq!(unspecified.to_string(), "$.a > dynamic(scalar=5i32)");

        let float_dtype = DType::Primitive(PType::F64, Nullability::NonNullable);
        let total = dynamic_with_mode(
            CompareOperator::Gt,
            CompareMode::TOTAL_ORDER,
            || None,
            float_dtype.clone(),
            true,
            col("a"),
        );
        assert_eq!(total.to_string(), "$.a > dynamic(scalar=<none>)");

        let canonical = dynamic_with_mode(
            CompareOperator::Gt,
            CompareMode::new(FloatOrder::Canonical),
            || None,
            float_dtype,
            true,
            col("a"),
        );
        assert_eq!(
            canonical.to_string(),
            "$.a > dynamic(mode=[floats=canonical], scalar=<none>)"
        );
    }
}
