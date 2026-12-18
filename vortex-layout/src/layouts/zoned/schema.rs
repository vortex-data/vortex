// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shared helpers for the zoned layout's auxiliary stats-table schema.

use std::sync::Arc;

use vortex_aggregates::null_count::NullCount;
use vortex_aggregates::variant_keys::VariantKeys;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::proto::expr as pb;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
pub(crate) use vortex_scan::execution::zone_map::aggregate_state_dtype;
use vortex_session::VortexSession;

use crate::layouts::file_stats::writable_stat_dtype;
use crate::layouts::variant::contains_variant;

/// Give registered plugins and built-ins the first chance to resolve a stored spec.
fn aggregate_fn_from_spec(
    spec: &pb::AggregateFn,
    column_dtype: &DType,
    session: &VortexSession,
) -> VortexResult<Option<AggregateFnRef>> {
    #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
    let id = AggregateFnId::new(spec.id.as_str());
    let aggregate = vortex_aggregates::resolve_aggregate_fn(id, spec.metadata(), session)?;

    let Some(aggregate) = aggregate else {
        if session.allows_unknown() || is_retired_sortedness(spec, column_dtype) {
            return Ok(None);
        }

        vortex_bail!("unknown aggregate function id: {}", spec.id);
    };

    // Older writers could store bounds on extensions that no longer support ordering.
    if aggregate.state_dtype(column_dtype).is_none() {
        return Ok(None);
    }

    Ok(Some(aggregate))
}

/// Only the sortedness adapter had serializable options. Other plugins can also use
/// brackets in their IDs, so match the old registrations and their column type.
fn is_retired_sortedness(spec: &pb::AggregateFn, column_dtype: &DType) -> bool {
    let DType::Extension(ext) = column_dtype else {
        return false;
    };

    // The old writer stored the strict flag as one byte.
    if !matches!(spec.metadata(), [0] | [1]) {
        return false;
    }

    let Some(extension_id) = spec
        .id
        .strip_prefix("vortex.is_sorted[")
        .and_then(|id| id.strip_suffix(']'))
    else {
        return false;
    };

    if extension_id != ext.id().as_str() {
        return false;
    }

    matches!(
        extension_id,
        "vortex.date"
            | "vortex.duration"
            | "vortex.time"
            | "vortex.timestamp"
            | "vortex.uuid"
            | "vortex.enum"
    )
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

/// Resolves the aggregates that define a zone map's table schema.
///
/// Returns `None` if a state dtype is unavailable, an adapter was retired, or the session
/// allows an unknown plugin. The caller can still read the data and other zone maps.
///
/// # Errors
///
/// Returns an error for invalid options or an unknown plugin in a strict session.
pub(crate) fn try_aggregate_fns_from_specs(
    aggregate_specs: &[pb::AggregateFn],
    column_dtype: &DType,
    session: &VortexSession,
) -> VortexResult<Option<Arc<[AggregateFnRef]>>> {
    let mut resolved = Vec::with_capacity(aggregate_specs.len());

    // A retired aggregate must not hide errors in subsequent specs.
    for spec in aggregate_specs {
        if let Some(aggregate) = aggregate_fn_from_spec(spec, column_dtype, session)? {
            resolved.push(aggregate);
        }
    }

    if resolved.len() != aggregate_specs.len() {
        return Ok(None);
    }

    Ok(Some(resolved.into()))
}

/// The dtype of the state that a zone map of a `column_dtype` column stores for `aggregate_fn`,
/// or `None` if it cannot store one.
pub(crate) fn zone_map_state_dtype(
    column_dtype: &DType,
    aggregate_fn: &AggregateFnRef,
) -> Option<DType> {
    // A Variant leaf, including a field of a struct, can store a binary key filter.
    // The enclosing container can only summarize its own null count.
    if !aggregate_fn.is::<NullCount>()
        && !(column_dtype.is_variant() && aggregate_fn.is::<VariantKeys>())
        && contains_variant(column_dtype)
    {
        return None;
    }
    writable_stat_dtype(column_dtype, aggregate_fn)
        .filter(|state_dtype| !contains_variant(state_dtype))
}

pub(crate) fn default_bounded_stat_max_bytes() -> std::num::NonZeroUsize {
    // SAFETY: 64 is non-zero.
    unsafe { std::num::NonZeroUsize::new_unchecked(64) }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_aggregates::max::Max;
    use vortex_aggregates::min::Min;
    use vortex_aggregates::sum::Sum;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_temporal::datetime::TimeUnit;
    use vortex_temporal::datetime::Timestamp;

    use super::*;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_temporal::initialize(&session);
        session
    });

    #[test]
    fn unknown_aggregate_errors_without_allow_unknown() {
        let specs = [unknown_aggregate_spec("vortex.test.unknown")];
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        assert!(try_aggregate_fns_from_specs(&specs, &dtype, &SESSION).is_err());
    }

    #[rstest]
    #[case::missing_plugin("custom.aggregate[custom.type]", None)]
    #[case::wrong_extension("vortex.is_sorted[vortex.date]", Some(1))]
    #[case::invalid_retired_options("vortex.is_sorted[vortex.timestamp]", Some(2))]
    #[case::invalid_live_options("vortex.is_sorted", Some(2))]
    fn retired_sortedness_does_not_hide_invalid_specs(
        #[case] id: &str,
        #[case] flag: Option<u8>,
    ) -> VortexResult<()> {
        let dtype = DType::Extension(
            Timestamp::new(TimeUnit::Milliseconds, Nullability::Nullable).erased(),
        );
        let mut retired = unknown_aggregate_spec("vortex.is_sorted[vortex.timestamp]");
        retired.metadata = Some(vec![1]);
        let invalid = pb::AggregateFn {
            id: id.to_string(),
            metadata: flag.map(|byte| vec![byte]),
        };

        assert!(aggregate_fn_from_spec(&retired, &dtype, &SESSION)?.is_none());

        let mut specs = [retired, invalid];
        assert!(try_aggregate_fns_from_specs(&specs, &dtype, &SESSION).is_err());

        specs.reverse();
        assert!(try_aggregate_fns_from_specs(&specs, &dtype, &SESSION).is_err());

        Ok(())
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

        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        let resolved = try_aggregate_fns_from_specs(&specs, &dtype, &SESSION)?;
        assert_eq!(resolved.as_deref(), Some(aggregate_fns.as_slice()));
        Ok(())
    }

    #[test]
    fn unknown_aggregate_is_none_with_allow_unknown() -> VortexResult<()> {
        let session = VortexSession::empty();
        vortex_temporal::initialize(&session);
        session.allow_unknown();
        let specs = [unknown_aggregate_spec("vortex.test.unknown")];
        let dtype = DType::Primitive(PType::I32, Nullability::NonNullable);
        assert!(try_aggregate_fns_from_specs(&specs, &dtype, &session)?.is_none());
        Ok(())
    }
}
