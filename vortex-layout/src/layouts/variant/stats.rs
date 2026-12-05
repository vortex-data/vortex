// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Shredded column statistics stored inside [`VariantLayout`](super::VariantLayout) metadata.

use std::sync::Arc;

use vortex_array::dtype::DType;
use vortex_array::dtype::Field;
use vortex_array::dtype::FieldPath;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use super::Variant;
use crate::LayoutRef;
use crate::layouts::chunked::Chunked;
use crate::layouts::file_stats::AggregateStats;
use crate::layouts::file_stats::EncodedAggregateStats;
use crate::layouts::file_stats::postorder_stats_layout;
use crate::layouts::struct_::Struct;

/// Serialized aggregate specification (dictionary entry) inside [`VariantShreddedStatsMetadata`].
#[derive(Clone, prost::Message)]
pub(super) struct AggregateSpecProto {
    #[prost(string, tag = "1")]
    id: String,
    #[prost(bytes, tag = "2")]
    options: Vec<u8>,
}

/// Serialized aggregate set (list of spec indices) inside [`VariantShreddedStatsMetadata`].
#[derive(Clone, prost::Message)]
pub(super) struct AggregateSetProto {
    #[prost(uint32, repeated, tag = "1")]
    specs: Vec<u32>,
}

/// Compact dictionary-encoded post-order statistics over a `VariantLayout`'s `shredded_dtype`.
#[derive(Clone, prost::Message)]
pub(super) struct VariantShreddedStatsMetadata {
    #[prost(message, repeated, tag = "1")]
    aggregate_specs: Vec<AggregateSpecProto>,
    #[prost(message, repeated, tag = "2")]
    aggregate_sets: Vec<AggregateSetProto>,
    /// One index into `aggregate_sets` per post-order entry of `shredded_dtype`.
    #[prost(uint32, repeated, tag = "3")]
    entry_sets: Vec<u32>,
    /// Concatenated varint-length-prefixed protobuf `vortex.scalar.ScalarValue` partials.
    #[prost(bytes, tag = "4")]
    partials: Vec<u8>,
}

/// Logical column statistics for the fields of a completely shredded
/// [`VariantLayout`](super::VariantLayout).
///
/// Paths are relative to the Variant column itself (e.g. `FieldPath::from_name("time_us")` or
/// `FieldPath::from_name("commit").push("collection")`).
#[derive(Clone, Debug)]
pub struct VariantShreddedStats {
    aggregates: Arc<[AggregateStats]>,
    dtypes: Arc<[DType]>,
    paths: Arc<[FieldPath]>,
    path_index: HashMap<FieldPath, usize>,
}

impl VariantShreddedStats {
    /// Builds [`VariantShreddedStats`] from post-order `aggregates` matching
    /// [`postorder_stats_layout`] for `shredded_dtype`.
    pub fn try_new(aggregates: Vec<AggregateStats>, shredded_dtype: &DType) -> VortexResult<Self> {
        let layout = postorder_stats_layout(shredded_dtype);
        vortex_ensure_eq!(
            aggregates.len(),
            layout.len(),
            "Variant shredded stats length must match post-order layout for {shredded_dtype}"
        );
        let (paths, dtypes): (Vec<FieldPath>, Vec<DType>) = layout.into_iter().unzip();
        Ok(Self::from_parts(paths, dtypes, aggregates))
    }

    fn from_parts(
        paths: Vec<FieldPath>,
        dtypes: Vec<DType>,
        aggregates: Vec<AggregateStats>,
    ) -> Self {
        let path_index = paths
            .iter()
            .enumerate()
            .map(|(i, p)| (p.clone(), i))
            .collect();
        Self {
            aggregates: aggregates.into(),
            dtypes: dtypes.into(),
            paths: paths.into(),
            path_index,
        }
    }

    /// Returns the statistics and dtype recorded for the shredded field at `path` (relative to the
    /// Variant column).
    pub fn get_by_path(&self, path: &FieldPath) -> Option<(&AggregateStats, &DType)> {
        let &idx = self.path_index.get(path)?;
        Some((&self.aggregates[idx], &self.dtypes[idx]))
    }

    /// Returns all `(path, aggregates, dtype)` entries in post-order.
    pub fn iter(&self) -> impl Iterator<Item = (&FieldPath, &AggregateStats, &DType)> {
        self.paths
            .iter()
            .zip(self.aggregates.iter())
            .zip(self.dtypes.iter())
            .map(|((path, aggs), dtype)| (path, aggs, dtype))
    }

    pub(super) fn to_metadata(&self) -> VortexResult<VariantShreddedStatsMetadata> {
        let encoded = EncodedAggregateStats::encode(&self.aggregates)?;
        Ok(VariantShreddedStatsMetadata {
            aggregate_specs: encoded
                .specs
                .into_iter()
                .map(|spec| AggregateSpecProto {
                    id: spec.id,
                    options: spec.options,
                })
                .collect(),
            aggregate_sets: encoded
                .sets
                .into_iter()
                .map(|specs| AggregateSetProto {
                    specs: specs.into_iter().map(u32::from).collect(),
                })
                .collect(),
            entry_sets: encoded.entry_sets.into_iter().map(u32::from).collect(),
            partials: encoded.partials,
        })
    }

    pub(super) fn from_metadata(
        meta: &VariantShreddedStatsMetadata,
        shredded_dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        let specs: Vec<(&str, &[u8])> = meta
            .aggregate_specs
            .iter()
            .map(|s| (s.id.as_str(), s.options.as_slice()))
            .collect();
        let sets: Vec<Vec<u16>> = meta
            .aggregate_sets
            .iter()
            .map(|set| {
                set.specs
                    .iter()
                    .map(|&idx| {
                        u16::try_from(idx)
                            .map_err(|_| vortex_err!("aggregate spec index {idx} exceeds u16::MAX"))
                    })
                    .collect()
            })
            .collect::<VortexResult<_>>()?;
        let entry_sets: Vec<u16> = meta
            .entry_sets
            .iter()
            .map(|&idx| {
                u16::try_from(idx)
                    .map_err(|_| vortex_err!("aggregate set index {idx} exceeds u16::MAX"))
            })
            .collect::<VortexResult<_>>()?;

        let (paths, dtypes, aggregates) = EncodedAggregateStats::decode(
            &specs,
            &sets,
            &entry_sets,
            &meta.partials,
            shredded_dtype,
            session,
        )?;
        Ok(Self::from_parts(paths, dtypes, aggregates))
    }
}

/// Propagates shredded column statistics stored on [`VariantLayout`](super::VariantLayout) nodes
/// beneath `layout` for `path`, merging partial states across chunked runs.
///
/// Returns `Ok(None)` when `path` does not pass through a complete `VariantLayout`, when any
/// non-empty chunk lacks shredded stats for that field, or when chunked runs disagree on the
/// field's dtype.
pub fn resolve_variant_field_stats(
    layout: &LayoutRef,
    path: &FieldPath,
) -> VortexResult<Option<(AggregateStats, DType)>> {
    let mut parts = Vec::with_capacity(path.parts().len());
    for part in path.parts() {
        let Field::Name(name) = part else {
            return Ok(None);
        };
        parts.push(name);
    }
    resolve_in_layout(layout, &parts)
}

fn resolve_in_layout(
    layout: &LayoutRef,
    parts: &[&vortex_array::dtype::FieldName],
) -> VortexResult<Option<(AggregateStats, DType)>> {
    if layout.row_count() == 0 {
        return Ok(None);
    }

    if layout.is::<Chunked>() {
        let mut merged: Option<(AggregateStats, DType)> = None;
        for child in layout.children()? {
            if child.row_count() == 0 {
                continue;
            }
            let Some((child_stats, child_dtype)) = resolve_in_layout(&child, parts)? else {
                return Ok(None);
            };
            merged = match merged {
                None => Some((child_stats, child_dtype)),
                Some((acc_stats, acc_dtype)) => {
                    if acc_dtype != child_dtype {
                        return Ok(None);
                    }
                    let combined = acc_stats.merge_partials(&child_stats, &acc_dtype)?;
                    Some((combined, acc_dtype))
                }
            };
        }
        return Ok(merged);
    }

    if let Some(variant) = layout.as_opt::<Variant>() {
        if !variant.is_complete() {
            return Ok(None);
        }
        let Some(shredded_stats) = variant.shredded_stats() else {
            return Ok(None);
        };
        let mut rel_path = FieldPath::root();
        for name in parts {
            rel_path = rel_path.push((*name).clone());
        }
        return Ok(shredded_stats
            .get_by_path(&rel_path)
            .map(|(aggs, dt)| (aggs.clone(), dt.clone())));
    }

    let Some((first, rest)) = parts.split_first() else {
        return Ok(None);
    };
    let Some(st) = layout.as_opt::<Struct>() else {
        return Ok(None);
    };
    let Some(idx) = st.struct_fields().find(first.as_ref()) else {
        return Ok(None);
    };
    // StructLayout uses pack slot convention: slot 0 is validity, fields start at slot 1.
    let Some(child) = st.slot(idx + 1)? else {
        return Ok(None);
    };
    resolve_in_layout(&child, rest)
}

/// Returns `true` if `layout` contains any complete [`VariantLayout`](super::VariantLayout) with
/// stored shredded column statistics.
pub fn layout_has_variant_shredded_stats(layout: &LayoutRef) -> VortexResult<bool> {
    if let Some(variant) = layout.as_opt::<Variant>() {
        return Ok(variant.is_complete() && variant.shredded_stats().is_some());
    }
    if layout.is::<Chunked>() {
        for child in layout.children()? {
            if layout_has_variant_shredded_stats(&child)? {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if let Some(st) = layout.as_opt::<Struct>() {
        for idx in 0..st.struct_fields().nfields() {
            if let Some(child) = st.slot(idx + 1)?
                && layout_has_variant_shredded_stats(&child)?
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
