// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Protocols and context for converting one DataFusion expression at a time.

use std::marker::PhantomData;
use std::sync::Arc;

use arrow_schema::Field;
use arrow_schema::FieldRef;
use arrow_schema::Schema;
use arrow_schema::extension::EXTENSION_TYPE_METADATA_KEY;
use arrow_schema::extension::EXTENSION_TYPE_NAME_KEY;
use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::exec_datafusion_err;
use datafusion_expr::ScalarUDFImpl;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::PhysicalExprRef;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_plan::expressions as df_expr;
use vortex::array::VortexSessionExecute as _;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::StructFields;
use vortex::expr::Expression;
use vortex::scalar::Scalar;
use vortex::scalar_fn::builtin::get_item::GetItem;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;

mod impls;

pub use impls::ConvertArrayLength;
pub use impls::ConvertArraySum;
pub use impls::ConvertArrayTransform;
pub use impls::ConvertBinary;
pub use impls::ConvertCase;
pub use impls::ConvertCast;
pub use impls::ConvertColumn;
pub use impls::ConvertContains;
pub use impls::ConvertEndsWith;
pub use impls::ConvertGetField;
pub use impls::ConvertInList;
pub use impls::ConvertIsNotNull;
pub use impls::ConvertIsNull;
pub use impls::ConvertLambdaVariable;
pub use impls::ConvertLike;
pub use impls::ConvertLiteral;
pub use impls::ConvertLower;
pub use impls::ConvertNot;
pub use impls::ConvertOctetLength;
pub use impls::ConvertStartsWith;
pub use impls::ConvertStrpos;
pub use impls::ConvertTryVariantGet;
pub use impls::default_convert;
pub use impls::default_convert_recursive;
pub(super) use impls::default_convert_recursive_with_fallback;
#[cfg(test)]
pub(super) use impls::supported_data_types;
#[cfg(test)]
pub(super) use impls::try_operator_from_df;

#[derive(Debug, Clone, Copy)]
pub(super) struct Unsupported;

pub(super) type MustConvert<T> = Result<T, Result<Unsupported, DataFusionError>>;

fn optional<T>(result: MustConvert<T>) -> DFResult<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(Ok(Unsupported)) => Ok(None),
        Err(Err(error)) => Err(error),
    }
}

/// A selected expression child and the scope in which it should be converted.
#[derive(Debug)]
pub enum Scoped<'a> {
    /// Convert in the parent's scope.
    Same(&'a PhysicalExprRef),
    /// Convert with these lambda parameters as the native root, replacing the enclosing scope.
    With(&'a PhysicalExprRef, StructFields),
    /// Convert a literal with the field of the operand it is compared with.
    WithLiteralOperand(&'a PhysicalExprRef, FieldRef),
}

impl<'a> Scoped<'a> {
    /// Call `convert` with the selected expression and its conversion context.
    pub fn with_context<T>(
        &self,
        ctx: &ConvertibleCtx<'_>,
        convert: impl FnOnce(&'a PhysicalExprRef, &ConvertibleCtx<'_>) -> T,
    ) -> T {
        match self {
            Self::Same(expr) => convert(expr, ctx),
            Self::With(expr, scope) => convert(
                expr,
                &ConvertibleCtx {
                    scope: Some(scope),
                    ..*ctx
                },
            ),
            Self::WithLiteralOperand(expr, field) => convert(
                expr,
                &ConvertibleCtx {
                    literal_operand: Some(field.as_ref()),
                    ..*ctx
                },
            ),
        }
    }
}

/// Shared inputs for matching and constructing a native expression.
#[derive(Clone, Copy)]
pub struct ConvertibleCtx<'a> {
    /// The DataFusion input schema.
    pub schema: &'a Schema,
    /// Session used to resolve Arrow types and import literals.
    pub session: &'a VortexSession,
    /// Lambda parameters read by the native root, or `None` for scan input columns.
    pub scope: Option<&'a StructFields>,
    /// Operand field whose extension metadata a literal can inherit.
    pub literal_operand: Option<&'a Field>,
}

impl<'a> ConvertibleCtx<'a> {
    /// Create a context for expressions over scan input columns.
    pub fn new(schema: &'a Schema, session: &'a VortexSession) -> Self {
        Self {
            schema,
            session,
            scope: None,
            literal_operand: None,
        }
    }

    /// Resolve an Arrow field through the session registry; unknown types are unsupported.
    pub fn arrow_dtype(&self, field: &Field) -> DFResult<Option<DType>> {
        optional(self.require_arrow_dtype(field))
    }

    fn require_arrow_dtype(&self, field: &Field) -> MustConvert<DType> {
        self.session
            .arrow()
            .from_arrow_field(field)
            .map_err(|_| Ok(Unsupported))
    }

    /// Determine a converted expression's dtype in the current input or lambda scope.
    ///
    /// Resolve only the input fields read by the converted expression. Resolving a whole Arrow
    /// schema here would reject otherwise supported expressions because of unrelated fields.
    pub fn node_dtype(&self, expr: &Expression) -> DFResult<Option<DType>> {
        optional(self.require_node_dtype(expr))
    }

    fn require_node_dtype(&self, expr: &Expression) -> MustConvert<DType> {
        let ConvertibleCtx {
            schema,
            session,
            scope,
            ..
        } = *self;
        if let Some(name) = expr.as_opt::<GetItem>()
            && expr.child(0).is_root()
        {
            if let Some(params) = scope {
                return params.field(name).ok_or(Ok(Unsupported));
            }
            let field = schema
                .field_with_name(name.as_ref())
                .map_err(|_| Ok(Unsupported))?;
            return self.require_arrow_dtype(field);
        }
        match expr {
            Expression::Root => match scope {
                Some(params) => Ok(DType::Struct(params.clone(), Nullability::NonNullable)),
                None => session
                    .arrow()
                    .from_arrow_schema(schema)
                    .map_err(|_| Ok(Unsupported)),
            },
            Expression::Variable(_) => Err(Ok(Unsupported)),
            Expression::Scalar {
                scalar_fn,
                children,
            } => {
                let dtypes = children
                    .iter()
                    .map(|child| self.require_node_dtype(child))
                    .collect::<MustConvert<Vec<_>>>()?;
                scalar_fn.return_dtype(&dtypes).map_err(|_| Ok(Unsupported))
            }
        }
    }

    /// Imports a literal, using `operand_field` only when the literal has no extension metadata.
    ///
    /// The literal keeps its Arrow dtype, so different storage types or timestamp units still fail
    /// the comparison's dtype check. Explicit metadata, including an unknown extension, is preserved.
    /// The inherited extension name and payload both come from `operand_field`, including an absent
    /// payload, so the import cannot combine metadata from two different types.
    pub fn import_literal_for_operand(
        &self,
        literal: &df_expr::Literal,
        operand_field: &Field,
    ) -> DFResult<Option<Scalar>> {
        optional(self.require_literal_for_operand(literal, operand_field))
    }

    fn require_literal_for_operand(
        &self,
        literal: &df_expr::Literal,
        operand_field: &Field,
    ) -> MustConvert<Scalar> {
        let field = literal.return_field(self.schema).map_err(Err)?;
        if field.extension_type_name().is_some() || operand_field.extension_type_name().is_none() {
            return self.require_literal(literal, &field);
        }

        let mut field = field.as_ref().clone();
        for key in [EXTENSION_TYPE_NAME_KEY, EXTENSION_TYPE_METADATA_KEY] {
            field.metadata_mut().remove(key);
            if let Some(value) = operand_field.metadata().get(key) {
                field.metadata_mut().insert(key, value.clone());
            }
        }

        self.require_literal(literal, &field)
    }

    /// Imports one scalar through the session's Arrow plugins, preserving `field`'s metadata.
    ///
    /// A literal that the plugins reject stays in DataFusion, including when a plugin accepts the
    /// field but rejects the value.
    ///
    /// Check that literals with extension metadata or a nested importer export back to the same
    /// Arrow value. An importer can map several Arrow values to one Vortex value, such as every
    /// non-zero `arrow.bool8` to true. DataFusion still distinguishes the original values.
    pub fn import_literal(
        &self,
        literal: &df_expr::Literal,
        field: &Field,
    ) -> DFResult<Option<Scalar>> {
        optional(self.require_literal(literal, field))
    }

    fn require_literal(&self, literal: &df_expr::Literal, field: &Field) -> MustConvert<Scalar> {
        let array = literal.value().to_array().map_err(Err)?;
        if array.len() != 1 {
            return Err(Err(exec_datafusion_err!(
                "Literal must contain exactly one value, got {}",
                array.len()
            )));
        }

        self.require_arrow_dtype(field)?;

        let mut ctx = self.session.create_execution_ctx();
        let imported = self
            .session
            .arrow()
            .from_arrow_array(Arc::clone(&array), field)
            .map_err(|_| Ok(Unsupported))?;

        if field.extension_type_name().is_some()
            || !self.session.arrow().imports_without_plugins(field)
        {
            let exported = imported
                .clone()
                .execute_arrow(Some(field), &mut ctx)
                .map_err(|_| Ok(Unsupported))?;
            if exported.to_data() != array.to_data() {
                return Err(Ok(Unsupported));
            }
        }

        imported.execute_scalar(0, &mut ctx).map_err(|error| {
            Err(DataFusionError::External(Box::new(error.with_context(
                format!("Failed to convert literal {literal}"),
            ))))
        })
    }
}

/// The inputs and construction state of a recognized expression.
pub struct ConversionStep<'a> {
    children: Vec<Scoped<'a>>,
    finish: Box<FinishStep<'a>>,
}

type FinishStep<'a> =
    dyn FnOnce(Vec<Expression>, &ConvertibleCtx<'_>) -> DFResult<Option<Expression>> + 'a;

impl<'a> ConversionStep<'a> {
    /// Select the children of a rule and how to build its result from their conversions.
    pub fn new(
        children: Vec<Scoped<'a>>,
        finish: impl FnOnce(Vec<Expression>, &ConvertibleCtx<'_>) -> DFResult<Option<Expression>> + 'a,
    ) -> Self {
        Self {
            children,
            finish: Box::new(finish),
        }
    }

    /// Convert to the given child in the current scope, preserving its value and nullability.
    pub fn identity(input: &'a PhysicalExprRef) -> Self {
        Self::new(vec![Scoped::Same(input)], |children, _ctx| {
            let count = children.len();
            let [input] = children.try_into().map_err(|_| {
                exec_datafusion_err!("Identity conversion expects one child, found {count}")
            })?;
            Ok(Some(input))
        })
    }

    /// The expressions to convert, in the order expected by [`Self::finish`].
    pub fn children(&self) -> &[Scoped<'a>] {
        &self.children
    }

    /// Construct the native expression from the converted children in the parent's context.
    ///
    /// Returns `None` when the converted children cannot be used by this rule.
    pub fn finish(
        self,
        children: Vec<Expression>,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<Expression>> {
        (self.finish)(children, ctx)
    }

    pub(super) fn convert_recursive(
        self,
        ctx: &ConvertibleCtx<'_>,
        recur: impl FnMut(Scoped<'a>) -> DFResult<Option<Expression>>,
    ) -> DFResult<Option<Expression>> {
        finish_recursive(self.children, ctx, recur, self.finish)
    }
}

/// Try to recognize a node in the default converter's fallback rules.
pub trait ConversionRule: Send + Sync {
    /// Return a step for a supported node, or `None` to try another rule.
    fn recognize<'a>(
        &self,
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<ConversionStep<'a>>>;
}

impl<F> ConversionRule for F
where
    F: for<'a> Fn(&'a PhysicalExprRef, &ConvertibleCtx<'_>) -> DFResult<Option<ConversionStep<'a>>>
        + Send
        + Sync,
{
    fn recognize<'a>(
        &self,
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<ConversionStep<'a>>> {
        self(expr, ctx)
    }
}

/// Adapt a rule for a specific DataFusion scalar UDF implementation.
pub fn scalar_udf<U: ScalarUDFImpl>(
    select: impl for<'a> Fn(
        &'a ScalarFunctionExpr,
        &ConvertibleCtx<'_>,
    ) -> DFResult<Option<ConversionStep<'a>>>
    + Send
    + Sync,
) -> impl ConversionRule {
    ScalarUdfRule {
        select,
        udf: PhantomData::<fn() -> U>,
    }
}

struct ScalarUdfRule<U, F> {
    select: F,
    udf: PhantomData<fn() -> U>,
}

impl<U, F> ConversionRule for ScalarUdfRule<U, F>
where
    U: ScalarUDFImpl,
    F: for<'a> Fn(
            &'a ScalarFunctionExpr,
            &ConvertibleCtx<'_>,
        ) -> DFResult<Option<ConversionStep<'a>>>
        + Send
        + Sync,
{
    fn recognize<'a>(
        &self,
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<ConversionStep<'a>>> {
        let Some(call) = expr.downcast_ref::<ScalarFunctionExpr>() else {
            return Ok(None);
        };
        if ScalarFunctionExpr::try_downcast_func::<U>(call).is_none() {
            return Ok(None);
        }
        (self.select)(call, ctx)
    }
}

/// Select an individual converter and use it with caller-owned traversal.
pub trait Convertible<'a> {
    /// Select the inputs and construction state for this node, or return `None`.
    fn recognize(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<ConversionStep<'a>>>;

    /// Convert this node with a callback for its selected children.
    fn convert_recursive(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        recur: impl FnMut(Scoped<'a>) -> DFResult<Option<Expression>>,
    ) -> DFResult<Option<Expression>> {
        let Some(step) = Self::recognize(expr, ctx)? else {
            return Ok(None);
        };
        step.convert_recursive(ctx, recur)
    }
}

impl<'a, T: BuiltInConverter<'a>> Convertible<'a> for T {
    fn recognize(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<ConversionStep<'a>>> {
        Ok(
            recognize_builtin::<Self>(expr, ctx)?.map(|(children, state)| {
                ConversionStep::new(children, move |children, ctx| {
                    optional(state.construct(children, ctx))
                })
            }),
        )
    }

    fn convert_recursive(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        recur: impl FnMut(Scoped<'a>) -> DFResult<Option<Expression>>,
    ) -> DFResult<Option<Expression>> {
        let Some((children, state)) = recognize_builtin::<Self>(expr, ctx)? else {
            return Ok(None);
        };
        finish_recursive(children, ctx, recur, |children, ctx| {
            optional(state.construct(children, ctx))
        })
    }
}

fn finish_recursive<'a>(
    children: Vec<Scoped<'a>>,
    ctx: &ConvertibleCtx<'_>,
    recur: impl FnMut(Scoped<'a>) -> DFResult<Option<Expression>>,
    finish: impl FnOnce(Vec<Expression>, &ConvertibleCtx<'_>) -> DFResult<Option<Expression>>,
) -> DFResult<Option<Expression>> {
    let Some(children) = children
        .into_iter()
        .map(recur)
        .collect::<DFResult<Option<Vec<_>>>>()?
    else {
        return Ok(None);
    };
    finish(children, ctx)
}

fn recognize_builtin<'a, T: BuiltInConverter<'a>>(
    expr: &'a PhysicalExprRef,
    ctx: &ConvertibleCtx<'_>,
) -> DFResult<Option<(Vec<Scoped<'a>>, T)>> {
    let Some(expr) = expr.downcast_ref::<T::DF>() else {
        return Ok(None);
    };
    optional(T::convert(expr, ctx))
}

trait BuiltInConverter<'a>: Sized + 'a {
    type DF: PhysicalExpr;

    fn convert(
        expr: &'a Self::DF,
        ctx: &ConvertibleCtx<'_>,
    ) -> MustConvert<(Vec<Scoped<'a>>, Self)>;

    fn construct(
        self,
        children: Vec<Expression>,
        ctx: &ConvertibleCtx<'_>,
    ) -> MustConvert<Expression>;
}

/// Typed construction for fixed-arity converters, adapted to [`Convertible`] below.
trait ConvertibleFixedArity<'a>: Sized {
    /// The DataFusion expression matched by this converter.
    type DF: PhysicalExpr;
    /// The converted children, represented by an `[Expression; N]` array.
    type Children: TryFrom<Vec<Expression>>;

    /// Select inputs and capture the configuration of a typed DataFusion node.
    fn convert_fixed(
        expr: &'a Self::DF,
        ctx: &ConvertibleCtx<'_>,
    ) -> MustConvert<(Vec<Scoped<'a>>, Self)>;

    /// Construct from the fixed-size array, using the supplied context.
    fn construct_fixed(
        self,
        children: Self::Children,
        ctx: &ConvertibleCtx<'_>,
    ) -> MustConvert<Expression>;
}

impl<'a, T: ConvertibleFixedArity<'a> + 'a> BuiltInConverter<'a> for T {
    type DF = <T as ConvertibleFixedArity<'a>>::DF;

    fn convert(
        expr: &'a <Self as BuiltInConverter<'a>>::DF,
        ctx: &ConvertibleCtx<'_>,
    ) -> MustConvert<(Vec<Scoped<'a>>, Self)> {
        <T as ConvertibleFixedArity<'a>>::convert_fixed(expr, ctx)
    }

    fn construct(
        self,
        children: Vec<Expression>,
        ctx: &ConvertibleCtx<'_>,
    ) -> MustConvert<Expression> {
        let count = children.len();
        let children = T::Children::try_from(children).map_err(|_| {
            Err(exec_datafusion_err!(
                "Cannot construct expression from {count} converted children"
            ))
        })?;
        <T as ConvertibleFixedArity<'a>>::construct_fixed(self, children, ctx)
    }
}
