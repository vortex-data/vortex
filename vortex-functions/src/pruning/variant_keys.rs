// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_aggregates::all_null::AllNull;
use vortex_aggregates::variant_keys::KeyFilter;
use vortex_aggregates::variant_keys::VariantKeys;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::aggregate_fn::AggregateFnVTableExt;
use vortex_array::aggregate_fn::EmptyOptions;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::kernel::SupportsFn;
use vortex_array::scalar_fn::Arity;
use vortex_array::scalar_fn::ChildName;
use vortex_array::scalar_fn::ExecutionArgs;
use vortex_array::scalar_fn::ScalarFnId;
use vortex_array::scalar_fn::ScalarFnVTable;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_expr::BoundExpression;
use vortex_expr::ScalarFnExprExt;
use vortex_expr::stats::derive::StatDerivation;
use vortex_expr::stats::derive::stat_expr;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::variant_get::VariantGet;
use crate::variant_get::VariantPathElement;

/// An absent first field makes the entire extraction SQL null, even for a nested path.
#[derive(Debug)]
pub(super) struct VariantGetStats;

impl StatDerivation for VariantGetStats {
    fn scalar_fn_id(&self) -> ScalarFnId {
        VariantGet.id()
    }

    fn derive_stat(
        &self,
        expr: &BoundExpression,
        aggregate: &AggregateFnRef,
        session: &VortexSession,
    ) -> Option<BoundExpression> {
        if !aggregate.is::<AllNull>() {
            return None;
        }
        let VariantPathElement::Field(name) = expr.as_::<VariantGet>().path().elements().first()?
        else {
            return None;
        };
        let keys = stat_expr(expr.child(0), &VariantKeys.bind(EmptyOptions), session)?;
        KeyAbsent.try_new_bound_expr(name.clone(), [keys]).ok()
    }
}

/// A positive Bloom probe cannot prove that the field exists or that its cast succeeded.
/// Return unknown in that case, never false.
#[derive(Clone, Debug)]
pub(super) struct KeyAbsent;

impl ScalarFnVTable for KeyAbsent {
    type Options = FieldName;

    fn id(&self) -> ScalarFnId {
        static ID: CachedId = CachedId::new("vortex.stats.variant_key_absent");
        *ID
    }

    fn arity(&self, _: &FieldName) -> Arity {
        Arity::Exact(1)
    }

    fn child_name(&self, _: &FieldName, _: usize) -> ChildName {
        "keys".into()
    }

    fn return_dtype(&self, _: &FieldName, args: &[DType]) -> VortexResult<DType> {
        vortex_ensure!(args[0].is_binary(), "expected binary Variant key statistic");
        Ok(DType::Bool(Nullability::Nullable))
    }

    fn supports(&self, _: SupportsFn<'_>, _: &FieldName, args: &[DType]) -> bool {
        matches!(args, [DType::Binary(_)])
    }

    fn execute(
        &self,
        key: &FieldName,
        args: &dyn ExecutionArgs,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let filters = args.get(0)?.execute::<VarBinViewArray>(ctx)?;
        let valid = filters.validity()?.execute_mask(filters.len(), ctx)?;
        let views = filters.resolved_views();
        let absent = valid.iter().enumerate().map(|(i, valid)| {
            (valid && KeyFilter::excludes(views.bytes(i), key.as_ref())).then_some(true)
        });
        Ok(BoolArray::from_iter(absent).into_array())
    }
}
