// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared helpers for the zoned layout's auxiliary stats-table schema.

use std::sync::Arc;

use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_session::VortexSession;

/// Resolve a stored aggregate spec, returning `Ok(None)` for an unknown aggregate ID when the
/// session allows unknown plugins.
///
/// The built-in aggregates resolve even when the session does not register them.
///
/// A `None` result means the zone map cannot be reconstructed for this aggregate, so callers
/// should disable zoned pruning rather than fail the read.
fn aggregate_fn_from_spec(
    spec: &pb::AggregateFn,
    session: &VortexSession,
) -> VortexResult<Option<AggregateFnRef>> {
    #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
    let id = AggregateFnId::new(spec.id.as_str());
    let aggregate_fn = vortex_aggregates::resolve_aggregate_fn(id, spec.metadata(), session)?;
    if aggregate_fn.is_none() && !session.allows_unknown() {
        vortex_bail!("unknown aggregate function id: {}", spec.id);
    }
    Ok(aggregate_fn)
}

/// Construct a spec referencing an aggregate ID that no session resolves, for exercising the
/// unknown-aggregate read paths.
#[cfg(test)]
pub(crate) fn unknown_aggregate_spec(id: &str) -> pb::AggregateFn {
    pb::AggregateFn {
        id: id.to_string(),
        metadata: None,
    }
}

/// Return the auxiliary stats-table schema for a zoned layout.
pub(crate) fn aggregate_stats_table_dtype(
    column_dtype: &DType,
    aggregate_fns: &[AggregateFnRef],
) -> DType {
    DType::Struct(
        StructFields::from_iter(aggregate_fns.iter().filter_map(|aggregate_fn| {
            aggregate_state_dtype(column_dtype, aggregate_fn)
                .map(|dtype| (aggregate_fn.to_string(), dtype.as_nullable()))
        })),
        Nullability::NonNullable,
    )
}

/// Serializes each live [`AggregateFnRef`] into a [`pb::AggregateFn`] for storage in zoned
/// metadata. The inverse of [`try_aggregate_fns_from_specs`].
///
/// Errors if any aggregate is not serializable.
pub(crate) fn aggregate_specs_from_fns(
    aggregate_fns: &[AggregateFnRef],
) -> VortexResult<Arc<[pb::AggregateFn]>> {
    aggregate_fns
        .iter()
        .map(AggregateFnRef::serialize_proto)
        .collect::<VortexResult<Vec<_>>>()
        .map(Into::into)
}

/// Resolves each [`pb::AggregateFn`] into a live [`AggregateFnRef`], tolerating aggregates this
/// session does not recognize. Rebuilding the `zones` child needs every spec resolved, since its
/// dtype is derived from them.
///
/// Returns:
///
/// - `Ok(Some(fns))`: all resolved, so the zone map can be rebuilt.
/// - `Ok(None)`: an aggregate is unknown but unknown plugins are allowed (see
///   [`VortexSession::allows_unknown`]). The caller should disable pruning and scan only the `data`
///   child, which still returns correct results.
/// - `Err(..)`: any other failure (an unknown aggregate while disallowed, or undeserializable
///   options).
pub(crate) fn try_aggregate_fns_from_specs(
    aggregate_specs: &[pb::AggregateFn],
    session: &VortexSession,
) -> VortexResult<Option<Arc<[AggregateFnRef]>>> {
    aggregate_specs
        .iter()
        .map(|aggregate_spec| aggregate_fn_from_spec(aggregate_spec, session))
        .collect::<VortexResult<Option<Vec<_>>>>()
        .map(|aggregate_fns| aggregate_fns.map(Arc::from))
}

pub(crate) fn aggregate_state_dtype(
    column_dtype: &DType,
    aggregate_fn: &AggregateFnRef,
) -> Option<DType> {
    aggregate_fn.state_dtype(column_dtype).or_else(|| {
        if let DType::Extension(ext) = column_dtype {
            aggregate_fn.state_dtype(ext.storage_dtype())
        } else {
            None
        }
    })
}

pub(crate) fn default_bounded_stat_max_bytes() -> std::num::NonZeroUsize {
    // SAFETY: 64 is non-zero.
    unsafe { std::num::NonZeroUsize::new_unchecked(64) }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_aggregates::sum::Sum;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::fns::max::Max;
    use vortex_array::aggregate_fn::fns::min::Min;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;

    use super::*;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_temporal::initialize(&session);
        session
    });

    #[test]
    fn unknown_aggregate_errors_without_allow_unknown() {
        let specs = [unknown_aggregate_spec("vortex.test.unknown")];
        assert!(try_aggregate_fns_from_specs(&specs, &SESSION).is_err());
    }

    #[test]
    fn builtin_aggregates_resolve_without_registration() -> VortexResult<()> {
        // The empty session registers no built-in aggregates, as for a hand-built session.
        let aggregate_fns = [
            Min.bind(NumericalAggregateOpts::skip_nans()),
            Max.bind(NumericalAggregateOpts::skip_nans()),
            Sum.bind(NumericalAggregateOpts::skip_nans()),
        ];
        let specs = aggregate_specs_from_fns(&aggregate_fns)?;

        let resolved = try_aggregate_fns_from_specs(&specs, &SESSION)?;
        assert_eq!(resolved.as_deref(), Some(aggregate_fns.as_slice()));
        Ok(())
    }

    #[test]
    fn unknown_aggregate_is_none_with_allow_unknown() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_temporal::initialize(&session);
        session.allow_unknown();
        let specs = [unknown_aggregate_spec("vortex.test.unknown")];
        assert!(try_aggregate_fns_from_specs(&specs, &session)?.is_none());
        Ok(())
    }

    #[test]
    fn aggregate_stats_table_dtype_uses_display_names() {
        let dtype = aggregate_stats_table_dtype(
            &DType::Primitive(PType::I32, Nullability::NonNullable),
            &[
                Max.bind(NumericalAggregateOpts::skip_nans()),
                Min.bind(NumericalAggregateOpts::skip_nans()),
                Sum.bind(NumericalAggregateOpts::skip_nans()),
            ],
        );

        assert_eq!(
            dtype.as_struct_fields().names().as_ref(),
            &[
                Max.bind(NumericalAggregateOpts::skip_nans()).to_string(),
                Min.bind(NumericalAggregateOpts::skip_nans()).to_string(),
                Sum.bind(NumericalAggregateOpts::skip_nans()).to_string(),
            ]
        );
    }
}
