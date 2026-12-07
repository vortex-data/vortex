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
pub use impls::ConvertRowIndex;
pub use impls::ConvertStartsWith;
pub use impls::ConvertStrpos;
pub use impls::ConvertTryVariantGet;
pub use impls::default_convert;
pub use impls::default_convert_recursive;
#[cfg(test)]
pub(super) use impls::supported_data_types;
#[cfg(test)]
pub(super) use impls::try_operator_from_df;

/// A selected DataFusion child and the inputs for its conversion.
#[derive(Debug)]
pub struct Child<'a> {
    /// The selected physical expression.
    pub expr: &'a PhysicalExprRef,
    /// Scope to use for this child's subtree, if it introduces lambda parameters.
    pub new_scope: Option<StructFields>,
    /// Arrow field hint passed to this child's recognition.
    pub type_hint: Option<FieldRef>,
}

impl<'a> Child<'a> {
    /// Select an expression in the current scope.
    pub fn new(expr: &'a PhysicalExprRef) -> Self {
        Self {
            expr,
            new_scope: None,
            type_hint: None,
        }
    }

    /// Derive the context for this child's subtree.
    pub fn context<'ctx>(&'ctx self, parent: &ConvertibleCtx<'ctx>) -> ConvertibleCtx<'ctx> {
        ConvertibleCtx {
            scope: self.new_scope.as_ref().or(parent.scope),
            ..*parent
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
}

impl<'a> ConvertibleCtx<'a> {
    /// Create a context for expressions over scan input columns.
    pub fn new(schema: &'a Schema, session: &'a VortexSession) -> Self {
        Self {
            schema,
            session,
            scope: None,
        }
    }

    /// Resolve an Arrow field through the session registry for native pushdown.
    pub fn arrow_dtype(&self, field: &Field) -> DFResult<Option<DType>> {
        Ok(self
            .session
            .arrow()
            .from_arrow_field(field)
            .ok()
            .filter(can_push_down_dtype))
    }

    /// Determine a converted expression's dtype in the current input or lambda scope.
    ///
    /// Resolve only the input fields read by the converted expression. Resolving a whole Arrow
    /// schema here would reject otherwise supported expressions because of unrelated fields.
    pub fn node_dtype(&self, expr: &Expression) -> DFResult<Option<DType>> {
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
                return Ok(params.field(name));
            }
            let Ok(field) = schema.field_with_name(name.as_ref()) else {
                return Ok(None);
            };
            return self.arrow_dtype(field);
        }
        match expr {
            Expression::Root => match scope {
                Some(params) => Ok(Some(DType::Struct(
                    params.clone(),
                    Nullability::NonNullable,
                ))),
                None => Ok(session.arrow().from_arrow_schema(schema).ok()),
            },
            Expression::Variable(_) => Ok(None),
            Expression::Scalar {
                scalar_fn,
                children,
            } => {
                let Some(dtypes) = children
                    .iter()
                    .map(|child| self.node_dtype(child))
                    .collect::<DFResult<Option<Vec<_>>>>()?
                else {
                    return Ok(None);
                };
                Ok(scalar_fn.return_dtype(&dtypes).ok())
            }
        }
    }

    /// Imports one scalar through the session's Arrow plugins.
    ///
    /// If the literal has no extension name, it can inherit the extension name and payload
    /// from `type_hint`. Inheriting a name with no payload clears any stale payload on the literal.
    /// The literal keeps its Arrow storage type and any explicitly named extension, including
    /// unknown extensions.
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
        type_hint: Option<&Field>,
    ) -> DFResult<Option<Scalar>> {
        let mut field = literal.return_field(self.schema)?;
        if let Some(hint) = type_hint
            && field.extension_type_name().is_none()
            && hint.extension_type_name().is_some()
        {
            let metadata = Arc::make_mut(&mut field).metadata_mut();
            for key in [EXTENSION_TYPE_NAME_KEY, EXTENSION_TYPE_METADATA_KEY] {
                if let Some(value) = hint.metadata().get(key) {
                    metadata.insert(key, value.clone());
                } else {
                    metadata.remove(key);
                }
            }
        }
        let field = field.as_ref();
        let array = literal.value().to_array()?;
        if array.len() != 1 {
            return Err(exec_datafusion_err!(
                "Literal must contain exactly one value, got {}",
                array.len()
            ));
        }
        if self.arrow_dtype(field)?.is_none() {
            return Ok(None);
        }

        let mut ctx = self.session.create_execution_ctx();
        let Ok(imported) = self
            .session
            .arrow()
            .from_arrow_array(Arc::clone(&array), field)
        else {
            return Ok(None);
        };

        if field.extension_type_name().is_some()
            || !self.session.arrow().imports_without_plugins(field)
        {
            let Ok(exported) = imported.clone().execute_arrow(Some(field), &mut ctx) else {
                return Ok(None);
            };
            if exported.to_data() != array.to_data() {
                return Ok(None);
            }
        }

        imported
            .execute_scalar(0, &mut ctx)
            .map(Some)
            .map_err(|error| {
                DataFusionError::External(Box::new(
                    error.with_context(format!("Failed to convert literal {literal}")),
                ))
            })
    }
}

/// Check the logical dtype independently of whether Arrow can transport it.
pub(super) fn can_push_down_dtype(dtype: &DType) -> bool {
    !contains_fixed_size_binary(dtype)
}

/// Inspect logical children but leave extension storage opaque.
fn contains_fixed_size_binary(dtype: &DType) -> bool {
    match dtype {
        DType::FixedSizeBinary(..) => true,
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            contains_fixed_size_binary(element)
        }
        DType::Struct(fields, _) => fields.field_dtypes().any(contains_fixed_size_binary),
        DType::Map(map, _) => {
            contains_fixed_size_binary(&map.key_dtype())
                || contains_fixed_size_binary(&map.value_dtype())
        }
        DType::Union(variants, _) => variants
            .variants()
            .any(|variant| contains_fixed_size_binary(&variant)),
        DType::Null
        | DType::Bool(_)
        | DType::Primitive(..)
        | DType::Decimal(..)
        | DType::Utf8(_)
        | DType::Binary(_)
        | DType::Variant(_)
        | DType::Extension(_) => false,
    }
}

/// The inputs and construction state of a recognized expression.
pub struct ConversionStep<'a> {
    children: Vec<Child<'a>>,
    finish: Box<FinishStep<'a>>,
}

type FinishStep<'a> =
    dyn FnOnce(Vec<Expression>, &ConvertibleCtx<'_>) -> DFResult<Option<Expression>> + 'a;

impl<'a> ConversionStep<'a> {
    /// Select the children of a rule and how to build its result from their conversions.
    pub fn new(
        children: Vec<Child<'a>>,
        finish: impl FnOnce(Vec<Expression>, &ConvertibleCtx<'_>) -> DFResult<Option<Expression>> + 'a,
    ) -> Self {
        Self {
            children,
            finish: Box::new(finish),
        }
    }

    /// Convert to the given child in the current scope, preserving its value and nullability.
    pub fn identity(input: &'a PhysicalExprRef) -> Self {
        Self::new(vec![Child::new(input)], |children, _ctx| {
            let count = children.len();
            let [input] = children.try_into().map_err(|_| {
                exec_datafusion_err!("Identity conversion expects one child, found {count}")
            })?;
            Ok(Some(input))
        })
    }

    /// The expressions to convert, in the order expected by [`Self::finish`].
    pub fn children(&self) -> &[Child<'a>] {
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
        recur: impl FnMut(
            &'a PhysicalExprRef,
            &ConvertibleCtx<'_>,
            Option<&Field>,
        ) -> DFResult<Option<Expression>>,
    ) -> DFResult<Option<Expression>> {
        let Some(children) = convert_children(&self.children, ctx, recur)? else {
            return Ok(None);
        };
        self.finish(children, ctx)
    }
}

/// Try to recognize a node in the default converter's fallback rules.
pub trait ConversionRule: Send + Sync {
    /// Return a step for this node and its type hint, or `None` to try another rule.
    fn recognize<'a>(
        &self,
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<ConversionStep<'a>>>;
}

impl<F> ConversionRule for F
where
    F: for<'a> Fn(
            &'a PhysicalExprRef,
            &ConvertibleCtx<'_>,
            Option<&Field>,
        ) -> DFResult<Option<ConversionStep<'a>>>
        + Send
        + Sync,
{
    fn recognize<'a>(
        &self,
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<ConversionStep<'a>>> {
        self(expr, ctx, type_hint)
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
        _type_hint: Option<&Field>,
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
        type_hint: Option<&Field>,
    ) -> DFResult<Option<ConversionStep<'a>>>;

    /// Convert this node, passing each selected child and its context to `recur`.
    fn convert_recursive(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
        recur: impl FnMut(
            &'a PhysicalExprRef,
            &ConvertibleCtx<'_>,
            Option<&Field>,
        ) -> DFResult<Option<Expression>>,
    ) -> DFResult<Option<Expression>> {
        let Some(step) = Self::recognize(expr, ctx, type_hint)? else {
            return Ok(None);
        };
        step.convert_recursive(ctx, recur)
    }
}

impl<'a, T: BuiltInConverter<'a>> Convertible<'a> for T {
    fn recognize(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<ConversionStep<'a>>> {
        Ok(
            Self::recognize_builtin(expr, ctx, type_hint)?.map(|(children, state)| {
                ConversionStep::new(children, move |children, ctx| {
                    state.construct(children, ctx)
                })
            }),
        )
    }

    fn convert_recursive(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
        recur: impl FnMut(
            &'a PhysicalExprRef,
            &ConvertibleCtx<'_>,
            Option<&Field>,
        ) -> DFResult<Option<Expression>>,
    ) -> DFResult<Option<Expression>> {
        let Some((children, state)) = Self::recognize_builtin(expr, ctx, type_hint)? else {
            return Ok(None);
        };
        let Some(children) = convert_children(&children, ctx, recur)? else {
            return Ok(None);
        };
        state.construct(children, ctx)
    }
}

fn convert_children<'a>(
    children: &[Child<'a>],
    ctx: &ConvertibleCtx<'_>,
    mut recur: impl FnMut(
        &'a PhysicalExprRef,
        &ConvertibleCtx<'_>,
        Option<&Field>,
    ) -> DFResult<Option<Expression>>,
) -> DFResult<Option<Vec<Expression>>> {
    children
        .iter()
        .map(|child| recur(child.expr, &child.context(ctx), child.type_hint.as_deref()))
        .collect()
}

trait BuiltInConverter<'a>: Sized + 'a {
    type DF: PhysicalExpr;

    fn recognize_builtin(
        expr: &'a PhysicalExprRef,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        let Some(expr) = expr.downcast_ref::<Self::DF>() else {
            return Ok(None);
        };
        Self::convert(expr, ctx, type_hint)
    }

    fn convert(
        expr: &'a Self::DF,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>>;

    fn construct(
        self,
        children: Vec<Expression>,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<Expression>>;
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
        type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>>;

    /// Construct from the fixed-size array, using the supplied context.
    fn construct_fixed(
        self,
        children: Self::Children,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<Expression>>;
}

impl<'a, T: ConvertibleFixedArity<'a> + 'a> BuiltInConverter<'a> for T {
    type DF = <T as ConvertibleFixedArity<'a>>::DF;

    fn convert(
        expr: &'a <Self as BuiltInConverter<'a>>::DF,
        ctx: &ConvertibleCtx<'_>,
        type_hint: Option<&Field>,
    ) -> DFResult<Option<(Vec<Child<'a>>, Self)>> {
        <T as ConvertibleFixedArity<'a>>::convert_fixed(expr, ctx, type_hint)
    }

    fn construct(
        self,
        children: Vec<Expression>,
        ctx: &ConvertibleCtx<'_>,
    ) -> DFResult<Option<Expression>> {
        let count = children.len();
        let children = T::Children::try_from(children).map_err(|_| {
            exec_datafusion_err!("Cannot construct expression from {count} converted children")
        })?;
        <T as ConvertibleFixedArity<'a>>::construct_fixed(self, children, ctx)
    }
}
