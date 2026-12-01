// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#[cfg(test)]
mod tests;

use std::fmt;
use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use itertools::Itertools;
use vortex_array::ArrayDataRef;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::List;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::list::ListArrayExt;
use vortex_array::arrays::list::ListArraySlotsExt;
use vortex_array::arrays::listview::ListViewArrayExt;
use vortex_array::arrays::listview::ListViewArraySlotsExt;
use vortex_array::arrays::listview::ListViewRebuildMode;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::expr::BoundExpression;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ReduceNode;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_array::scalar_fn::ScalarFnVTableExt;
use vortex_array::scalar_fn::display::ExprDisplay;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_expr::BoundLambda;
use vortex_expr::Lambda;
use vortex_session::registry::CachedId;

/// Apply a lambda to every element of each list, keeping each list's length and validity.
///
/// The lambda takes one parameter, the element. The only child is the list, of `List` dtype in any
/// encoding, and the result is a `List` of the same shape. A lambda that can fail runs only on the
/// elements of valid lists.
#[derive(Clone)]
pub struct ListTransform;

/// The lambda of a [`ListTransform`], as written or bound to the element's dtype.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ListTransformOptions {
    /// The lambda as written, in an [`Expression`](vortex_expr::Expression).
    Lambda(Lambda),
    /// The lambda bound to the element's dtype, in a
    /// [`BoundExpression`](vortex_array::expr::BoundExpression) or an array.
    Bound(BoundLambda),
}

impl Display for ListTransformOptions {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lambda(lambda) => lambda.fmt(f),
            Self::Bound(lambda) => lambda.fmt(f),
        }
    }
}

impl ScalarFnVTable for ListTransform {
    type Options = ListTransformOptions;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.list.transform");
        *ID
    }

    fn arity(&self, _options: &ListTransformOptions) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _options: &ListTransformOptions, child_idx: usize) -> ChildName {
        match child_idx {
            0 => ChildName::from("list"),
            _ => unreachable!("Invalid child index {child_idx} for list_transform()"),
        }
    }

    fn fmt_sql(
        &self,
        options: &ListTransformOptions,
        expr: &dyn ExprDisplay,
        f: &mut Formatter<'_>,
    ) -> fmt::Result {
        write!(f, "{}({}, {options})", self.id(), expr.display_child(0))
    }

    fn return_dtype(&self, options: &ListTransformOptions, args: &[DType]) -> VortexResult<DType> {
        let element = match options {
            ListTransformOptions::Lambda(lambda) => {
                lambda.return_dtype(&element_dtype(&args[0], lambda.params())?)?
            }
            ListTransformOptions::Bound(lambda) => {
                check_bound_to(lambda, &args[0])?;
                lambda.dtype().clone()
            }
        };
        Ok(DType::List(Arc::new(element), args[0].nullability()))
    }

    fn supports(
        &self,
        supports: SupportsFn<'_>,
        options: &ListTransformOptions,
        args: &[DType],
    ) -> bool {
        let [list] = args else {
            return false;
        };

        match options {
            ListTransformOptions::Lambda(lambda) => {
                let Ok(element) = element_dtype(list, lambda.params()) else {
                    return false;
                };
                let Ok(bound) = lambda.bind(&element) else {
                    return false;
                };

                bound_expr_supported(supports, bound.body())
            }
            ListTransformOptions::Bound(lambda) => {
                check_bound_to(lambda, list).is_ok()
                    && bound_expr_supported(supports, lambda.body())
            }
        }
    }

    fn bind_options(
        &self,
        options: &ListTransformOptions,
        args: &[DType],
    ) -> VortexResult<Option<ListTransformOptions>> {
        match options {
            ListTransformOptions::Lambda(lambda) => {
                let element = element_dtype(&args[0], lambda.params())?;
                Ok(Some(ListTransformOptions::Bound(lambda.bind(&element)?)))
            }
            ListTransformOptions::Bound(lambda) => {
                check_bound_to(lambda, &args[0])?;
                Ok(None)
            }
        }
    }

    fn execute(
        &self,
        options: &ListTransformOptions,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let ListTransformOptions::Bound(lambda) = options else {
            vortex_bail!("list_transform()'s lambda is not bound");
        };
        match args.get(0)?.try_downcast::<List>() {
            Ok(list) => transform_list(list, lambda, ctx),
            Err(list) => transform_list_view(list.execute::<ListViewArray>(ctx)?, lambda, ctx),
        }
    }

    /// `transform(transform(l, f), g) -> transform(l, x -> g(f(x)))`
    fn reduce<T: ReduceNode>(
        &self,
        options: &ListTransformOptions,
        node: &T,
    ) -> VortexResult<Option<T>> {
        let ListTransformOptions::Bound(outer) = options else {
            return Ok(None);
        };
        let inner_node = node.child(0);
        let Some(ListTransformOptions::Bound(inner)) = inner_node
            .scalar_fn()
            .and_then(|scalar_fn| scalar_fn.as_opt::<ListTransform>())
        else {
            return Ok(None);
        };
        let Some(composed) = compose(outer, inner)? else {
            return Ok(None);
        };
        let composed = ListTransform.bind(ListTransformOptions::Bound(composed));
        Ok(Some(node.new_node(composed, &[inner_node.child(0)])?))
    }

    fn is_strict(&self, _options: &ListTransformOptions) -> bool {
        true
    }

    fn is_infallible(&self, options: &ListTransformOptions) -> bool {
        match options {
            ListTransformOptions::Lambda(lambda) => lambda.is_infallible(),
            ListTransformOptions::Bound(lambda) => lambda.is_infallible(),
        }
    }
}

/// `(x) -> outer(inner(x))`, unless that would compute `inner` more than once or drop its failures.
fn compose(outer: &BoundLambda, inner: &BoundLambda) -> VortexResult<Option<BoundLambda>> {
    match outer.param_reads() {
        0 if inner.is_infallible() => {}
        1 => {}
        _ => return Ok(None),
    }
    outer.compose(inner)
}

/// Check that a bound lambda's parameter has the element dtype of a list of this dtype.
fn check_bound_to(lambda: &BoundLambda, list: &DType) -> VortexResult<()> {
    let element = element_dtype(list, lambda.params().names().as_ref())?;
    vortex_ensure!(
        lambda.is_bound_to(&element),
        "list_transform()'s lambda {lambda} is bound to element dtype {}, not {}",
        lambda.params().fields().format(", "),
        element[0]
    );
    Ok(())
}

/// The dtype of the lambda's one parameter, the element, for a list of this dtype.
fn element_dtype(list: &DType, params: &[FieldName]) -> VortexResult<[DType; 1]> {
    let DType::List(element, _) = list else {
        vortex_bail!("list_transform() takes a List, got {list}");
    };
    vortex_ensure!(
        params.len() == 1,
        "list_transform() takes a lambda of one parameter, the element, not ({})",
        params.iter().format(", ")
    );
    Ok([element.as_ref().clone()])
}

/// The lambda over a list's elements, inside the list's offsets and validity.
///
/// A lambda that can fail runs only on the elements valid lists reference. One that can't runs on
/// every element from the first list to the last: results under null lists are never read.
fn transform_list(
    list: ListArray,
    lambda: &BoundLambda,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let list = if lambda.is_infallible() {
        trim_ends(list, ctx)?
    } else {
        list.compact(ctx)?
    };
    let values = lambda.evaluate(vec![list.elements().clone()], list.elements().len())?;
    vortex_ensure_eq!(values.len(), list.elements().len());
    // SAFETY: the offsets and validity are the list's, over one value per element.
    Ok(
        unsafe { ListArray::new_unchecked(values, list.offsets().clone(), list.list_validity()) }
            .into_array(),
    )
}

fn bound_expr_supported(supports: SupportsFn<'_>, expr: &BoundExpression) -> bool {
    let Some(scalar_fn) = expr.as_scalar() else {
        return true;
    };

    let child_dtypes: Vec<_> = expr.children().iter().map(|c| c.dtype().clone()).collect();

    supports(&ArrayDataRef::from(scalar_fn), &child_dtypes)
        && expr
            .children()
            .iter()
            .all(|child| bound_expr_supported(supports, child))
}

/// The lambda over a list view's elements, inside the view's offsets, sizes and validity.
///
/// A lambda that can fail runs only on the elements valid lists reference.
fn transform_list_view(
    view: ListViewArray,
    lambda: &BoundLambda,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let view = if lambda.is_infallible() {
        view
    } else {
        view.rebuild(ListViewRebuildMode::MakeExactWithEmptyNulls, ctx)?
    };
    let values = lambda.evaluate(vec![view.elements().clone()], view.elements().len())?;
    vortex_ensure_eq!(values.len(), view.elements().len());
    // SAFETY: the offsets, sizes and validity are the view's, over one value per element, so the
    // views keep their bounds and their layout.
    Ok(unsafe {
        ListViewArray::new_unchecked(
            values,
            view.offsets().clone(),
            view.sizes().clone(),
            view.listview_validity(),
        )
        .with_zero_copy_to_list(view.is_zero_copy_to_list())
    }
    .into_array())
}

/// The list without what comes before its first list and after its last.
fn trim_ends(list: ListArray, ctx: &mut ExecutionCtx) -> VortexResult<ListArray> {
    if list.offset_at(0, ctx)? == 0 && list.offset_at(list.len(), ctx)? == list.elements().len() {
        return Ok(list);
    }
    list.reset_offsets(false, ctx)
}
