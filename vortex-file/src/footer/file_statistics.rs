// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! This module defines the file statistics component of the Vortex file footer.
//!
//! File statistics provide metadata about the data in the file, such as min/max values,
//! null counts, and other statistical information that can be used for query optimization
//! and data exploration.
use std::hash::Hash;
use std::sync::Arc;
use std::sync::OnceLock;

use flatbuffers::FlatBufferBuilder;
use flatbuffers::WIPOffset;
use itertools::Itertools;
use prost::encoding::decode_varint;
use prost::encoding::encode_varint;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::flatbuffers::FlatBufferRoot;
use vortex_array::flatbuffers::WriteFlatBuffer;
use vortex_array::flatbuffers::array::ArrayStats;
use vortex_array::scalar::Scalar;
use vortex_array::scalar::ScalarValue;
use vortex_array::stats::StatsSet;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_layout::layouts::file_stats::AggregateStat;
use vortex_layout::layouts::file_stats::AggregateStats;
use vortex_layout::layouts::file_stats::is_variant_stats_leaf;
use vortex_layout::layouts::file_stats::postorder_stats_layout;
use vortex_layout::layouts::file_stats::try_postorder_stats_layout;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_map::HashMap;

use crate::flatbuffers::footer as fb;

/// Contains statistical information about the data in a Vortex file.
///
/// Each entry holds the aggregates recorded for a field of the file. These statistics can be used
/// for query optimization and data exploration.
#[derive(Clone, Debug)]
pub struct FileStatistics {
    /// The aggregates recorded for each field or column in the file, following the post-order
    /// nested-struct layout.
    aggregates: Arc<[AggregateStats]>,
    /// An array of `DType`s, one for each field or column in the file.
    dtypes: Arc<[DType]>,
    /// An array of field paths, one for each field or column in the file. Parallel to `aggregates`
    /// and `dtypes`. For files written before nested field stats, every path has depth 1 (or is the
    /// root path, for a non-struct file dtype).
    paths: Arc<[FieldPath]>,
    /// Lazily maps each entry in `paths` to its index on the first [`Self::get_by_path`] lookup,
    /// avoiding `O(N)` map construction when opening wide files that never query by path.
    path_index: Arc<PathIndex>,
    /// Legacy top-level-fields-only aggregates, one per top-level struct field (or a single entry
    /// for a non-struct root dtype). Only populated by [`Self::new_with_dtype`], for serialization
    /// into `field_stats`; empty for instances built from [`Self::from_flatbuffer`], which are
    /// never re-serialized.
    legacy_aggregates: Arc<[AggregateStats]>,
    /// Whether serialization writes the nested layout (`entry_sets` and `partials`) alongside the
    /// legacy `field_stats`.
    write_nested: bool,
}

#[derive(Debug)]
struct PathIndex {
    /// Nested layouts omit some fields, so the first entry for a path may belong to a later sibling.
    nested_dtype: Option<DType>,
    /// Maps each path to its first valid index in [`FileStatistics::paths`].
    entries: OnceLock<HashMap<FieldPath, usize>>,
}

fn has_duplicate_names(dtype: &DType) -> bool {
    dtype.as_struct_fields_opt().is_some_and(|fields| {
        !fields.names().iter().all_unique() || fields.field_dtypes().any(has_duplicate_names)
    })
}

impl FileStatistics {
    /// Assembles [`FileStatistics`] with a lazily populated `path_index` so opening wide files
    /// does not allocate or hash every field path up front.
    fn from_parts(
        aggregates: Arc<[AggregateStats]>,
        dtypes: Arc<[DType]>,
        paths: Arc<[FieldPath]>,
        nested_dtype: Option<DType>,
        legacy_aggregates: Arc<[AggregateStats]>,
        write_nested: bool,
    ) -> Self {
        Self {
            aggregates,
            dtypes,
            paths,
            path_index: Arc::new(PathIndex {
                nested_dtype,
                entries: OnceLock::new(),
            }),
            legacy_aggregates,
            write_nested,
        }
    }

    /// Creates a new [`FileStatistics`] from the given aggregates, data types, and field paths.
    ///
    /// # Panics
    ///
    /// Panics if `aggregates`, `dtypes`, and `paths` have different lengths.
    pub fn new(
        aggregates: Arc<[AggregateStats]>,
        dtypes: Arc<[DType]>,
        paths: Arc<[FieldPath]>,
    ) -> Self {
        assert_eq!(
            aggregates.len(),
            dtypes.len(),
            "aggregates and dtypes must have the same length"
        );
        assert_eq!(
            aggregates.len(),
            paths.len(),
            "aggregates and paths must have the same length"
        );
        Self::from_parts(aggregates, dtypes, paths, None, Arc::new([]), true)
    }

    /// Creates a new [`FileStatistics`] from the given nested aggregates, legacy top-level-only
    /// aggregates, and file dtype.
    ///
    /// `aggregates` must follow the post-order nested-struct layout produced by
    /// [`postorder_stats_layout`] for `file_dtype`. `legacy_aggregates` must have one entry per
    /// top-level struct field (or a single entry for a non-struct root dtype); they are written
    /// in the legacy `ArrayStats` format for readers that predate nested field statistics.
    ///
    /// # Panics
    ///
    /// Panics if the number of entries doesn't match the expected number based on the dtype.
    pub fn new_with_dtype(
        aggregates: Arc<[AggregateStats]>,
        legacy_aggregates: Arc<[AggregateStats]>,
        file_dtype: &DType,
    ) -> Self {
        let layout = postorder_stats_layout(file_dtype);
        assert_eq!(
            aggregates.len(),
            layout.len(),
            "aggregates length must match the post-order stats layout for the file dtype"
        );

        let (paths, dtypes): (Vec<FieldPath>, Vec<DType>) = layout.into_iter().unzip();
        Self::from_parts(
            aggregates,
            dtypes.into(),
            paths.into(),
            Some(file_dtype.clone()),
            legacy_aggregates,
            true,
        )
    }

    /// Creates a new [`FileStatistics`] that only serializes the legacy top-level-only layout
    /// (`field_stats`), omitting the nested layout.
    ///
    /// `legacy_aggregates` must have one entry per top-level struct field (or a single entry for a
    /// non-struct root dtype). The entries are exposed the way a reader sees them: keyed by the
    /// top-level field paths.
    ///
    /// # Panics
    ///
    /// Panics if the number of entries doesn't match the number of top-level fields.
    pub fn new_legacy_only(legacy_aggregates: Arc<[AggregateStats]>, file_dtype: &DType) -> Self {
        let (dtypes, paths): (Vec<DType>, Vec<FieldPath>) = match file_dtype.as_struct_fields_opt()
        {
            Some(struct_fields) => struct_fields
                .fields()
                .zip(struct_fields.names().iter())
                .map(|(dtype, name)| (dtype, FieldPath::from_name(name.clone())))
                .unzip(),
            None => (vec![file_dtype.clone()], vec![FieldPath::root()]),
        };
        assert_eq!(
            legacy_aggregates.len(),
            dtypes.len(),
            "legacy aggregates length must match the number of top-level fields"
        );
        Self::from_parts(
            Arc::clone(&legacy_aggregates),
            dtypes.into(),
            paths.into(),
            None,
            legacy_aggregates,
            false,
        )
    }

    /// Creates [`FileStatistics`] from a flatbuffers [`fb::FileStatistics<'a>`].
    ///
    /// Aggregates the session doesn't know are skipped: file statistics are optional, so a reader
    /// without an aggregate loses only what that aggregate could tell it.
    pub fn from_flatbuffer<'a>(
        fb: &fb::FileStatistics<'a>,
        file_dtype: &DType,
        session: &VortexSession,
    ) -> VortexResult<Self> {
        if let Some(entry_sets) = fb.entry_sets() {
            let aggregate_fns: Vec<Option<AggregateFnRef>> = fb
                .aggregate_specs()
                .iter()
                .flat_map(|specs| specs.iter())
                .map(|spec| aggregate_fn_from_spec(&spec, session))
                .try_collect()?;
            let aggregate_sets: Vec<_> = fb
                .aggregate_sets()
                .iter()
                .flat_map(|sets| sets.iter())
                .map(|set| aggregate_slots(&set, aggregate_fns.len()))
                .try_collect()?;
            let layout = try_postorder_stats_layout(file_dtype)?;
            // Older footers have no entries for Variant leaves. Never consume a sibling's
            // set or partial in their place.
            let mut entries = entry_sets.iter();
            let mut variants = fb.variant_entry_sets().map(|sets| sets.iter());
            let mut variant_partials =
                PartialsReader::new(fb.variant_partials().map(|p| p.bytes()).unwrap_or_default());
            let mut partials =
                PartialsReader::new(fb.partials().map(|p| p.bytes()).unwrap_or_default());
            let mut aggregates = Vec::with_capacity(layout.len());
            for (path, dtype) in &layout {
                let (sets, reader) = if is_variant_stats_leaf(dtype) {
                    let Some(sets) = variants.as_mut() else {
                        // Keep the same logical slot even when the old file has no physical entry.
                        aggregates.push(AggregateStats::default());
                        continue;
                    };
                    (sets, &mut variant_partials)
                } else {
                    (&mut entries, &mut partials)
                };
                let set = sets
                    .next()
                    .ok_or_else(|| vortex_err!("missing statistics entry for {path}"))?;
                let set = aggregate_sets.get(usize::from(set)).ok_or_else(|| {
                    vortex_err!(
                        "aggregate set index {set} out of range for {} sets",
                        aggregate_sets.len()
                    )
                })?;
                aggregates.push(aggregate_stats_from_partials(
                    set,
                    &aggregate_fns,
                    reader,
                    dtype,
                    session,
                )?);
            }
            vortex_ensure!(entries.next().is_none(), "extra statistics entries");
            vortex_ensure!(
                variants.is_none_or(|mut sets| sets.next().is_none()),
                "extra Variant statistics entries"
            );
            partials.finish()?;
            variant_partials.finish()?;

            let (paths, dtypes): (Vec<_>, Vec<_>) = layout.into_iter().unzip();
            return Ok(Self::from_parts(
                aggregates.into(),
                dtypes.into(),
                paths.into(),
                Some(file_dtype.clone()),
                Arc::new([]),
                true,
            ));
        }

        // Legacy (pre-nested-stats) layout: top-level struct fields only, or a single entry for a
        // non-struct root dtype.
        let field_stats = fb.field_stats().unwrap_or_default();
        let mut array_stats: Vec<ArrayStats> = field_stats.iter().collect();

        if let DType::Struct(struct_fields, _) = file_dtype {
            vortex_ensure_eq!(array_stats.len(), struct_fields.nfields());

            let aggregates: Arc<[AggregateStats]> = array_stats
                .into_iter()
                .zip(struct_fields.try_fields()?)
                .map(|(array_stat, field_dtype)| {
                    aggregates_from_array_stats(&array_stat, &field_dtype, session)
                })
                .try_collect()?;

            Ok(Self::new_legacy_only(aggregates, file_dtype))
        } else {
            vortex_ensure_eq!(array_stats.len(), 1);

            let array_stat = array_stats
                .pop()
                .vortex_expect("we just checked that there was 1 field");
            let aggregates = aggregates_from_array_stats(&array_stat, file_dtype, session)?;

            Ok(Self::new_legacy_only(Arc::new([aggregates]), file_dtype))
        }
    }

    /// Returns a reference to the aggregates recorded for each entry.
    pub fn aggregates(&self) -> &Arc<[AggregateStats]> {
        &self.aggregates
    }

    /// Returns `true` if there is no statistical information at all, in either the nested or the
    /// legacy layout.
    ///
    /// An empty, non-nullable struct field has a legacy entry but contributes no nested entries.
    pub fn is_empty(&self) -> bool {
        self.aggregates.is_empty() && self.legacy_aggregates.is_empty()
    }

    /// Returns a reference to the data types.
    pub fn dtypes(&self) -> &Arc<[DType]> {
        &self.dtypes
    }

    /// Returns a reference to the field paths.
    pub fn paths(&self) -> &Arc<[FieldPath]> {
        &self.paths
    }

    /// Returns the aggregates and data type for a specific field.
    ///
    /// # Panics
    ///
    /// Panics if `field_idx` is out of bounds.
    pub fn get(&self, field_idx: usize) -> (&AggregateStats, &DType) {
        (&self.aggregates[field_idx], &self.dtypes[field_idx])
    }

    /// Returns the aggregates and data type for the field at the given path, if present.
    ///
    /// For duplicate names, nested statistics follow [`FieldPath::resolve`]. If the first field
    /// has no entry, a later field's statistics cannot stand in for it.
    pub fn get_by_path(&self, path: &FieldPath) -> Option<(&AggregateStats, &DType)> {
        let index = self.path_index.entries.get_or_init(|| {
            let mut index = HashMap::with_capacity(self.paths.len());
            for (i, path) in self.paths.iter().enumerate() {
                index.entry(path.clone()).or_insert(i);
            }
            if let Some(root) = &self.path_index.nested_dtype
                && has_duplicate_names(root)
            {
                // A non-nullable struct has no entry of its own, even under a nullable parent.
                index.retain(|path, i| {
                    path.resolve(root.clone()).as_ref() == Some(&self.dtypes[*i])
                });
            }
            index
        });
        Some(self.get(*index.get(path)?))
    }
}

/// The aggregates a legacy [`ArrayStats`] over a field of `dtype` holds, for the stats that have an
/// aggregate function.
fn aggregates_from_array_stats(
    array_stats: &ArrayStats<'_>,
    dtype: &DType,
    session: &VortexSession,
) -> VortexResult<AggregateStats> {
    let stats_set = StatsSet::from_flatbuffer(array_stats, dtype, session)?;
    Ok(AggregateStats::new(
        stats_set
            .iter()
            .filter_map(|(stat, value)| {
                let aggregate_fn = vortex_aggregates::stat_aggregate_fn(*stat)?;
                let stat_dtype = stat.dtype(dtype)?;
                let value = value
                    .clone()
                    .map(|value| Scalar::try_new(stat_dtype.clone(), Some(value)))
                    .transpose()
                    .ok()?;
                Some(AggregateStat::from_value(aggregate_fn, value))
            })
            .collect(),
    ))
}

/// Resolves an [`fb::AggregateSpec`]'s aggregate function, or `None` if neither the session nor
/// the built-in aggregates know it.
fn aggregate_fn_from_spec(
    spec: &fb::AggregateSpec<'_>,
    session: &VortexSession,
) -> VortexResult<Option<AggregateFnRef>> {
    #[expect(clippy::disallowed_methods, reason = "interning a dynamic id")]
    let id = AggregateFnId::new(spec.id());
    let options = spec
        .options()
        .map(|options| options.bytes())
        .unwrap_or_default();
    vortex_aggregates::resolve_aggregate_fn(id, options, session)
}

/// Only slots with a partial consume bytes in the original stream.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct AggregateSlot {
    spec: u16,
    has_partial: bool,
}

fn aggregate_slots(
    set: &fb::AggregateSet<'_>,
    num_specs: usize,
) -> VortexResult<Vec<AggregateSlot>> {
    let mut stored = set.specs().iter().peekable();
    let slots = set.slots().unwrap_or_else(|| set.specs());
    let mut result = Vec::with_capacity(slots.len());
    for spec in slots {
        vortex_ensure!(
            usize::from(spec) < num_specs,
            "aggregate spec index {spec} out of range for {num_specs} specs"
        );
        result.push(AggregateSlot {
            spec,
            has_partial: stored.next_if_eq(&spec).is_some(),
        });
    }
    vortex_ensure!(
        stored.next().is_none(),
        "aggregate slots do not match stored specs"
    );
    Ok(result)
}

/// Reads one entry's partial states in selection order.
fn aggregate_stats_from_partials(
    set: &[AggregateSlot],
    aggregate_fns: &[Option<AggregateFnRef>],
    partials: &mut PartialsReader<'_>,
    dtype: &DType,
    session: &VortexSession,
) -> VortexResult<AggregateStats> {
    let mut aggregates = Vec::with_capacity(set.len());
    for slot in set {
        // Consume a stored partial even when its aggregate is unknown.
        let bytes = slot
            .has_partial
            .then(|| partials.next_partial())
            .transpose()?;
        let Some(aggregate_fn) = &aggregate_fns[usize::from(slot.spec)] else {
            continue;
        };
        let Some(bytes) = bytes else {
            aggregates.push(AggregateStat::absent(aggregate_fn.clone()));
            continue;
        };
        let partial_dtype = aggregate_fn.state_dtype(dtype).ok_or_else(|| {
            vortex_err!("aggregate {aggregate_fn} does not support field dtype {dtype}")
        })?;
        let partial = ScalarValue::from_proto_bytes(bytes, &partial_dtype, session)?;
        let partial = Scalar::try_new(partial_dtype, partial)?;
        aggregates.push(AggregateStat::try_from_partial(
            aggregate_fn.clone(),
            partial,
            dtype,
        )?);
    }
    Ok(AggregateStats::new(aggregates))
}

/// Reads the length-prefixed partial states of `FileStatistics.partials` in order.
struct PartialsReader<'a> {
    remaining: &'a [u8],
}

impl<'a> PartialsReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { remaining: bytes }
    }

    /// Returns the bytes of the next partial state.
    fn next_partial(&mut self) -> VortexResult<&'a [u8]> {
        let len = decode_varint(&mut self.remaining)
            .map_err(|error| vortex_err!("file statistics partial length: {error}"))?;
        let len = usize::try_from(len)
            .ok()
            .filter(|&len| len <= self.remaining.len())
            .ok_or_else(|| {
                vortex_err!(
                    "file statistics partial of {len} bytes exceeds the {} remaining bytes",
                    self.remaining.len()
                )
            })?;
        let (partial, rest) = self.remaining.split_at(len);
        self.remaining = rest;
        Ok(partial)
    }

    /// Fails unless every partial state has been read.
    fn finish(self) -> VortexResult<()> {
        vortex_ensure!(
            self.remaining.is_empty(),
            "{} unread bytes after the last file statistics partial",
            self.remaining.len()
        );
        Ok(())
    }
}

/// Assigns each distinct value a `u16` index in order of first appearance.
struct Dictionary<K> {
    values: Vec<K>,
    indices: HashMap<K, u16>,
    kind: &'static str,
}

impl<K: Clone + Eq + Hash> Dictionary<K> {
    fn new(kind: &'static str) -> Self {
        Self {
            values: Vec::new(),
            indices: HashMap::default(),
            kind,
        }
    }

    fn intern(&mut self, value: K) -> VortexResult<u16> {
        if let Some(&index) = self.indices.get(&value) {
            return Ok(index);
        }
        let index = u16::try_from(self.values.len()).map_err(|_| {
            vortex_err!("file statistics exceed {} distinct {}", u16::MAX, self.kind)
        })?;
        self.values.push(value.clone());
        self.indices.insert(value, index);
        Ok(index)
    }
}

impl<'a> IntoIterator for &'a FileStatistics {
    type Item = (&'a AggregateStats, &'a DType);
    type IntoIter =
        std::iter::Zip<std::slice::Iter<'a, AggregateStats>, std::slice::Iter<'a, DType>>;

    fn into_iter(self) -> Self::IntoIter {
        self.aggregates.iter().zip(self.dtypes.iter())
    }
}

impl FlatBufferRoot for FileStatistics {}

impl WriteFlatBuffer for FileStatistics {
    type Target<'a> = fb::FileStatistics<'a>;

    fn write_flatbuffer<'fb>(
        &self,
        fbb: &mut FlatBufferBuilder<'fb>,
    ) -> VortexResult<WIPOffset<Self::Target<'fb>>> {
        // The legacy `ArrayStats` format has a fixed slot per stat rather than open-ended
        // aggregates.
        let field_stats = self
            .legacy_aggregates
            .iter()
            .map(|aggregates| aggregates.to_stats_set().write_flatbuffer(fbb))
            .collect::<VortexResult<Vec<_>>>()?;
        let field_stats = fbb.create_vector(field_stats.as_slice());

        if !self.write_nested {
            return Ok(fb::FileStatistics::create(
                fbb,
                &fb::FileStatisticsArgs {
                    field_stats: Some(field_stats),
                    ..Default::default()
                },
            ));
        }

        // Aggregate functions and the lists of them recorded per entry are dictionary-encoded, so
        // each distinct function and list is written once however many entries use it.
        let mut specs = Dictionary::<&AggregateFnRef>::new("aggregate functions");
        let mut sets = Dictionary::<Vec<AggregateSlot>>::new("aggregate sets");
        let mut entry_sets = Vec::with_capacity(self.aggregates.len());
        let mut partials = Vec::new();
        let mut variant_entry_sets = Vec::new();
        let mut variant_partials = Vec::new();
        for (field_aggregates, dtype) in self {
            let (entries, bytes) = if is_variant_stats_leaf(dtype) {
                (&mut variant_entry_sets, &mut variant_partials)
            } else {
                (&mut entry_sets, &mut partials)
            };
            let mut set = Vec::new();
            for stat in field_aggregates.iter() {
                set.push(AggregateSlot {
                    spec: specs.intern(stat.aggregate_fn())?,
                    has_partial: stat.partial().is_some(),
                });
                let Some(partial) = stat.partial() else {
                    continue;
                };
                // Only the value is encoded. The reader derives the state type
                // from the aggregate and the file schema, never from these bytes.
                vortex_ensure!(
                    stat.aggregate_fn().state_dtype(dtype).as_ref() == Some(partial.dtype()),
                    "invalid partial dtype {} for {} over {dtype}",
                    partial.dtype(),
                    stat.aggregate_fn()
                );
                let partial = ScalarValue::to_proto_bytes::<Vec<u8>>(partial.value());
                encode_varint(partial.len() as u64, bytes);
                bytes.extend_from_slice(&partial);
            }
            entries.push(sets.intern(set)?);
        }

        let aggregate_specs = specs
            .values
            .into_iter()
            .map(|aggregate_fn| {
                let options = aggregate_fn.serialize_options()?;
                let id = fbb.create_string(aggregate_fn.id().as_ref());
                let options = (!options.is_empty()).then(|| fbb.create_vector(options.as_slice()));
                Ok(fb::AggregateSpec::create(
                    fbb,
                    &fb::AggregateSpecArgs {
                        id: Some(id),
                        options,
                    },
                ))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        let aggregate_specs = fbb.create_vector(aggregate_specs.as_slice());
        let aggregate_sets = sets
            .values
            .iter()
            .map(|set| {
                let stored = set
                    .iter()
                    .filter(|slot| slot.has_partial)
                    .map(|slot| slot.spec)
                    .collect_vec();
                let slots = (stored.len() != set.len())
                    .then(|| fbb.create_vector(&set.iter().map(|slot| slot.spec).collect_vec()));
                let specs = fbb.create_vector(&stored);
                fb::AggregateSet::create(
                    fbb,
                    &fb::AggregateSetArgs {
                        specs: Some(specs),
                        slots,
                    },
                )
            })
            .collect::<Vec<_>>();
        let aggregate_sets = fbb.create_vector(aggregate_sets.as_slice());
        let entry_sets = fbb.create_vector(entry_sets.as_slice());
        let partials = fbb.create_vector(partials.as_slice());
        let variant_entry_sets =
            (!variant_entry_sets.is_empty()).then(|| fbb.create_vector(&variant_entry_sets));
        let variant_partials =
            (!variant_partials.is_empty()).then(|| fbb.create_vector(&variant_partials));

        Ok(fb::FileStatistics::create(
            fbb,
            &fb::FileStatisticsArgs {
                field_stats: Some(field_stats),
                aggregate_specs: Some(aggregate_specs),
                aggregate_sets: Some(aggregate_sets),
                entry_sets: Some(entry_sets),
                partials: Some(partials),
                variant_entry_sets,
                variant_partials,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::LazyLock;

    use flatbuffers::FlatBufferBuilder;
    use rstest::rstest;
    use vortex_aggregates::bounded_max::BoundedMax;
    use vortex_aggregates::bounded_max::BoundedMaxOptions;
    use vortex_aggregates::max::Max;
    use vortex_aggregates::min::Min;
    use vortex_aggregates::null_count::NullCount;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::StructFields;
    use vortex_array::dtype::UnionVariants;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;

    use super::*;

    /// Reading statistics back resolves their aggregate functions through the session.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_aggregates::initialize(&session);
        session
    });

    fn i32_dtype() -> DType {
        DType::Primitive(PType::I32, Nullability::NonNullable)
    }

    /// An aggregate over a field of `dtype` whose partial state is `value` itself, as for `Min`
    /// and `NullCount`.
    fn stat(aggregate_fn: AggregateFnRef, value: Scalar, dtype: &DType) -> AggregateStat {
        let partial_dtype = aggregate_fn
            .state_dtype(dtype)
            .vortex_expect("aggregate supports dtype");
        let partial = value.cast(&partial_dtype).vortex_expect("castable partial");
        AggregateStat::try_from_partial(aggregate_fn, partial, dtype).vortex_expect("valid partial")
    }

    fn min_fn() -> AggregateFnRef {
        Min.bind(NumericalAggregateOpts::skip_nans())
    }

    /// The value `aggregates` resolves for `aggregate_fn`.
    fn value(aggregates: &AggregateStats, aggregate_fn: &AggregateFnRef) -> Precision<ScalarValue> {
        aggregates.get(aggregate_fn).and_then(Scalar::into_value)
    }

    fn min(value: i32) -> AggregateStat {
        stat(min_fn(), Scalar::from(value), &i32_dtype())
    }

    fn null_count(value: u64, dtype: &DType) -> AggregateStat {
        stat(NullCount.bind(EmptyOptions), Scalar::from(value), dtype)
    }

    fn read_back(file_stats: &FileStatistics, file_dtype: &DType) -> VortexResult<FileStatistics> {
        let bytes = file_stats.write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::FileStatistics>(bytes.as_ref())
            .vortex_expect("valid flatbuffer");
        FileStatistics::from_flatbuffer(&fb, file_dtype, &SESSION)
    }

    #[test]
    fn nested_round_trip_resolves_by_path() -> VortexResult<()> {
        let inner = DType::struct_([("b", i32_dtype())], Nullability::Nullable);
        let file_dtype = DType::struct_([("a", inner.clone())], Nullability::NonNullable);

        // Layout: [a.b, a] (a's own null-count entry trails its child).
        let file_stats = FileStatistics::new_with_dtype(
            Arc::from([
                AggregateStats::new(vec![min(1)]),
                AggregateStats::new(vec![null_count(1, &inner)]),
            ]),
            Arc::from([AggregateStats::default()]),
            &file_dtype,
        );

        let read_back = read_back(&file_stats, &file_dtype)?;

        let (b, _) = read_back
            .get_by_path(&FieldPath::from_name("a").push("b"))
            .expect("a.b stats");
        assert_eq!(
            value(b, &min_fn()),
            Precision::exact(ScalarValue::from(1i32))
        );

        let (a, _) = read_back
            .get_by_path(&FieldPath::from_name("a"))
            .expect("a's own null-count stats");
        assert_eq!(
            value(a, &NullCount.bind(EmptyOptions)),
            Precision::exact(ScalarValue::from(1u64))
        );

        assert!(read_back.get_by_path(&FieldPath::root()).is_none());

        Ok(())
    }

    #[test]
    fn specs_and_sets_are_written_once() -> VortexResult<()> {
        let file_dtype = DType::struct_(
            [("a", i32_dtype()), ("b", i32_dtype()), ("c", i32_dtype())],
            Nullability::NonNullable,
        );
        let min_including_nans = Min.bind(NumericalAggregateOpts::include_nans());
        let file_stats = FileStatistics::new_with_dtype(
            Arc::from([
                AggregateStats::new(vec![min(1), null_count(0, &i32_dtype())]),
                AggregateStats::new(vec![min(2), null_count(0, &i32_dtype())]),
                // Same ID as `min`, different options: a spec of its own.
                AggregateStats::new(vec![stat(
                    min_including_nans.clone(),
                    Scalar::from(3i32),
                    &i32_dtype(),
                )]),
            ]),
            Arc::from([
                AggregateStats::default(),
                AggregateStats::default(),
                AggregateStats::default(),
            ]),
            &file_dtype,
        );

        let bytes = file_stats.write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::FileStatistics>(bytes.as_ref())
            .vortex_expect("valid flatbuffer");
        let specs = fb
            .aggregate_specs()
            .vortex_expect("aggregate specs")
            .iter()
            .map(|spec| {
                (
                    spec.id().to_string(),
                    spec.options()
                        .map(|options| options.bytes().to_vec())
                        .unwrap_or_default(),
                )
            })
            .collect::<Vec<_>>();
        let options = |aggregate_fn: &AggregateFnRef| -> VortexResult<Vec<u8>> {
            Ok(aggregate_fn.options().serialize()?.unwrap_or_default())
        };
        assert_eq!(
            specs,
            [
                ("vortex.min".to_string(), options(&min_fn())?),
                (
                    "vortex.null_count".to_string(),
                    options(&NullCount.bind(EmptyOptions))?
                ),
                ("vortex.min".to_string(), options(&min_including_nans)?),
            ]
        );

        // "a" and "b" record the same aggregates, so they share a set.
        let sets = fb
            .aggregate_sets()
            .vortex_expect("aggregate sets")
            .iter()
            .map(|set| set.specs().iter().collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(sets, [vec![0, 1], vec![2]]);
        let entry_sets = fb
            .entry_sets()
            .vortex_expect("entry sets")
            .iter()
            .collect::<Vec<_>>();
        assert_eq!(entry_sets, [0, 0, 1]);

        let read_back = read_back(&file_stats, &file_dtype)?;
        let (b, _) = read_back
            .get_by_path(&FieldPath::from_name("b"))
            .expect("b stats");
        assert_eq!(
            value(b, &min_fn()),
            Precision::exact(ScalarValue::from(2i32))
        );
        let (c, _) = read_back
            .get_by_path(&FieldPath::from_name("c"))
            .expect("c stats");
        assert_eq!(
            c.iter().next().map(AggregateStat::aggregate_fn),
            Some(&min_including_nans)
        );
        Ok(())
    }

    #[test]
    fn bounded_aggregate_round_trips_as_an_approximate_max() -> VortexResult<()> {
        let file_dtype = DType::struct_(
            [("s", DType::Utf8(Nullability::NonNullable))],
            Nullability::NonNullable,
        );
        let field_dtype = DType::Utf8(Nullability::NonNullable);
        let bounded_max = BoundedMax.bind(BoundedMaxOptions {
            max_bytes: NonZeroUsize::new(4).vortex_expect("non-zero"),
        });
        let mut accumulator = bounded_max.accumulator(&field_dtype)?;
        accumulator.accumulate(
            &VarBinViewArray::from_iter_str(["a value past the bound"]).into_array(),
            &mut SESSION.create_execution_ctx(),
        )?;
        let partial = accumulator.partial_scalar()?;
        let file_stats = FileStatistics::new_with_dtype(
            Arc::from([AggregateStats::new(vec![AggregateStat::try_from_partial(
                bounded_max.clone(),
                partial,
                &field_dtype,
            )?])]),
            Arc::from([AggregateStats::default()]),
            &file_dtype,
        );

        let read_back = read_back(&file_stats, &file_dtype)?;
        let path = FieldPath::from_name("s");
        let (aggregates, _) = read_back.get_by_path(&path).expect("s aggregates");
        assert!(
            aggregates
                .iter()
                .all(|stat| stat.aggregate_fn() == &bounded_max)
        );
        assert_eq!(
            value(aggregates, &Max.bind(NumericalAggregateOpts::skip_nans())),
            Precision::inexact(ScalarValue::from("a vb"))
        );
        Ok(())
    }

    /// Hand-assembles the aggregate-based sections of a `FileStatistics` flatbuffer, so tests can
    /// write footers this writer never would.
    fn raw_file_stats(
        specs: &[(&str, &[u8])],
        sets: &[&[u16]],
        entry_sets: &[u16],
        partials: &[u8],
    ) -> Vec<u8> {
        let mut fbb = FlatBufferBuilder::new();
        let specs = specs
            .iter()
            .map(|(id, options)| {
                let id = fbb.create_string(id);
                let options = fbb.create_vector(options);
                fb::AggregateSpec::create(
                    &mut fbb,
                    &fb::AggregateSpecArgs {
                        id: Some(id),
                        options: Some(options),
                    },
                )
            })
            .collect::<Vec<_>>();
        let specs = fbb.create_vector(&specs);
        let sets = sets
            .iter()
            .map(|set| {
                let specs = fbb.create_vector(set);
                fb::AggregateSet::create(
                    &mut fbb,
                    &fb::AggregateSetArgs {
                        specs: Some(specs),
                        slots: None,
                    },
                )
            })
            .collect::<Vec<_>>();
        let sets = fbb.create_vector(&sets);
        let entry_sets = fbb.create_vector(entry_sets);
        let partials = fbb.create_vector(partials);
        let root = fb::FileStatistics::create(
            &mut fbb,
            &fb::FileStatisticsArgs {
                field_stats: None,
                aggregate_specs: Some(specs),
                aggregate_sets: Some(sets),
                entry_sets: Some(entry_sets),
                partials: Some(partials),
                ..Default::default()
            },
        );
        fbb.finish_minimal(root);
        fbb.finished_data().to_vec()
    }

    fn read_raw(bytes: &[u8], file_dtype: &DType) -> VortexResult<FileStatistics> {
        let fb = flatbuffers::root::<fb::FileStatistics>(bytes).vortex_expect("valid flatbuffer");
        FileStatistics::from_flatbuffer(&fb, file_dtype, &SESSION)
    }

    /// The options of `min` and its partial state for `value`, length-prefixed as in `partials`.
    fn min_spec_and_partial(value: i32) -> VortexResult<(Vec<u8>, Vec<u8>)> {
        let known = min(value);
        let options = known
            .aggregate_fn()
            .options()
            .serialize()?
            .vortex_expect("serializable options");
        let partial = ScalarValue::to_proto_bytes::<Vec<u8>>(
            known.partial().vortex_expect("has a partial").value(),
        );
        let mut prefixed = Vec::new();
        encode_varint(partial.len() as u64, &mut prefixed);
        prefixed.extend_from_slice(&partial);
        Ok((options, prefixed))
    }

    #[test]
    fn variant_entries_preserve_the_original_nested_stream() -> VortexResult<()> {
        let variant = DType::Variant(Nullability::Nullable);
        let payload = DType::struct_([("v", variant.clone())], Nullability::NonNullable);
        let dtype = DType::struct_(
            [("payload", payload), ("id", i32_dtype())],
            Nullability::NonNullable,
        );
        let (options, partial) = min_spec_and_partial(7)?;
        let old = raw_file_stats(&[("vortex.min", &options)], &[&[0]], &[0], &partial);
        let old = read_raw(&old, &dtype)?;
        let id = FieldPath::from_name("id");
        let path = FieldPath::from_name("payload").push("v");
        assert_eq!(old.paths().as_ref(), &[path.clone(), id]);
        let (missing, dtype_of_v) = old.get_by_path(&path).expect("slot for payload.v");
        assert!(missing.is_empty());
        assert_eq!(dtype_of_v, &variant);
        assert_eq!(
            value(&old.aggregates()[1], &min_fn()),
            Precision::exact(ScalarValue::from(7i32))
        );

        let stats = FileStatistics::new_with_dtype(
            Arc::from([
                AggregateStats::new(vec![null_count(2, &variant)]),
                AggregateStats::new(vec![min(7)]),
            ]),
            Arc::from([AggregateStats::default(), AggregateStats::default()]),
            &dtype,
        );
        let bytes = stats.write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::FileStatistics>(&bytes).vortex_expect("valid footer");
        // Released readers require the exact entry count and consume every original byte.
        assert_eq!(fb.entry_sets().expect("id").len(), 1);
        assert_eq!(fb.partials().expect("id min").bytes(), partial);
        assert_eq!(fb.variant_entry_sets().expect("payload.v").len(), 1);
        let read = read_raw(&bytes, &dtype)?;
        assert_eq!(read.paths(), old.paths());
        assert_eq!(read.dtypes(), old.dtypes());
        assert_eq!(
            value(&read.aggregates()[0], &NullCount.bind(EmptyOptions)),
            Precision::exact(ScalarValue::from(2u64))
        );
        assert_eq!(
            value(&read.aggregates()[1], &min_fn()),
            Precision::exact(ScalarValue::from(7i32))
        );
        Ok(())
    }

    #[test]
    fn unions_keep_their_original_footer_positions() -> VortexResult<()> {
        let variant = DType::Variant(Nullability::Nullable);
        let union = DType::Union(
            UnionVariants::new(["v"].into(), vec![variant.clone()])?,
            Nullability::Nullable,
        );
        let dtype = DType::struct_(
            [
                ("union", union.clone()),
                ("list", DType::List(Arc::new(union), Nullability::Nullable)),
                ("v", variant),
                ("id", i32_dtype()),
            ],
            Nullability::NonNullable,
        );
        let (options, partial) = min_spec_and_partial(7)?;
        let original = raw_file_stats(
            &[("vortex.min", &options)],
            &[&[], &[0]],
            &[0, 0, 1],
            &partial,
        );
        let read = read_raw(&original, &dtype)?;
        assert_eq!(read.aggregates().len(), 4);
        assert_eq!(
            value(&read.aggregates()[3], &min_fn()),
            Precision::exact(ScalarValue::from(7i32))
        );
        let bytes = read.write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::FileStatistics>(&bytes).vortex_expect("valid footer");
        assert_eq!(fb.entry_sets().unwrap().len(), 3);
        assert_eq!(fb.variant_entry_sets().unwrap().len(), 1);
        assert_eq!(fb.partials().unwrap().bytes(), partial);
        Ok(())
    }

    #[test]
    fn reject_partial_for_the_wrong_field_dtype() {
        let dtype = DType::Primitive(PType::I64, Nullability::Nullable);
        let stats = FileStatistics::new_with_dtype(
            Arc::from([AggregateStats::new(vec![min(7)])]),
            Arc::from([AggregateStats::default()]),
            &dtype,
        );
        let err = stats.write_flatbuffer_bytes().unwrap_err();
        assert!(err.to_string().contains("invalid partial dtype"), "{err}");
    }

    #[test]
    fn missing_partition_stats_keep_their_slots() -> VortexResult<()> {
        let dtype = i32_dtype();
        let count = NullCount.bind(EmptyOptions);
        let left = AggregateStats::new(vec![min(7), null_count(0, &dtype)]);
        let right = AggregateStats::new(vec![null_count(0, &dtype)]);
        let mut merged = left.merge_partials(&right, &dtype)?;
        assert_eq!(merged.iter().count(), 2);
        assert!(merged.get(&min_fn()).is_absent());
        assert_eq!(merged.get(&count), Precision::exact(Scalar::from(0u64)));

        // A complete result covering both partitions fills the existing slot.
        merged.extend_missing(&AggregateStats::new(vec![min(3)]));
        assert!(
            merged
                .iter()
                .map(AggregateStat::aggregate_fn)
                .eq([&min_fn(), &count])
        );
        assert_eq!(
            value(&merged, &min_fn()),
            Precision::exact(ScalarValue::from(3i32))
        );
        Ok(())
    }

    #[test]
    fn unknown_aggregates_are_skipped_by_length() -> VortexResult<()> {
        let file_dtype = DType::struct_([("col", i32_dtype())], Nullability::NonNullable);
        let (options, known_partial) = min_spec_and_partial(7)?;

        // Spec 0 is an aggregate no session knows, recorded before the known `min`. Its partial is
        // bytes this reader can't interpret, which it has to skip to reach `min`'s.
        let mut partials = vec![3, 0xde, 0xad, 0xbe];
        partials.extend_from_slice(&known_partial);
        let bytes = raw_file_stats(
            &[("test.unknown", &[]), ("vortex.min", &options)],
            &[&[0, 1]],
            &[0],
            &partials,
        );

        let read_back = read_raw(&bytes, &file_dtype)?;
        let (aggregates, _) = read_back
            .get_by_path(&FieldPath::from_name("col"))
            .expect("col aggregates");
        assert_eq!(aggregates.iter().count(), 1);
        assert_eq!(
            value(aggregates, &min_fn()),
            Precision::exact(ScalarValue::from(7i32))
        );
        Ok(())
    }

    #[rstest]
    #[case::set_index_out_of_range(vec![vec![0]], vec![1], None, "aggregate set index 1 out of range")]
    #[case::spec_index_out_of_range(vec![vec![1]], vec![0], None, "aggregate spec index 1 out of range")]
    #[case::wrong_entry_count(vec![vec![0]], vec![0, 0], None, "")]
    #[case::partial_missing(vec![vec![0]], vec![0], Some(vec![]), "invalid varint")]
    #[case::truncated_varint(vec![vec![0]], vec![0], Some(vec![0x80]), "invalid varint")]
    #[case::overlong_varint(vec![vec![0]], vec![0], Some(vec![0x80; 11]), "invalid varint")]
    #[case::varint_overflows(
        vec![vec![0]],
        vec![0],
        Some(vec![0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]),
        "invalid varint"
    )]
    #[case::length_past_end(vec![vec![0]], vec![0], Some(vec![5, 0]), "exceeds the 1 remaining bytes")]
    #[case::trailing_bytes(vec![vec![]], vec![0], Some(vec![0]), "1 unread bytes")]
    fn malformed_aggregate_statistics_are_rejected(
        #[case] sets: Vec<Vec<u16>>,
        #[case] entry_sets: Vec<u16>,
        #[case] partials: Option<Vec<u8>>,
        #[case] message: &str,
    ) -> VortexResult<()> {
        let file_dtype = DType::struct_([("col", i32_dtype())], Nullability::NonNullable);
        let (options, valid_partial) = min_spec_and_partial(7)?;
        let sets = sets.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let bytes = raw_file_stats(
            &[("vortex.min", &options)],
            &sets,
            &entry_sets,
            &partials.unwrap_or(valid_partial),
        );

        let error = read_raw(&bytes, &file_dtype)
            .err()
            .vortex_expect("malformed statistics must be rejected");
        assert!(
            error.to_string().contains(message),
            "unexpected error: {error}"
        );
        Ok(())
    }

    #[test]
    fn get_by_path_resolves_a_later_sibling_past_a_nullable_struct_field() {
        // Regression test: a nullable struct field ("s") contributes both an `s.b` entry and a
        // trailing entry for its own null count to the nested (post-order) layout, so that layout
        // has one more entry (3) than there are top-level fields (2: "s", "c"). Resolving the
        // later top-level field "c" by path must not be thrown off by "s"'s extra own-entry.
        let s_dtype = DType::struct_([("b", i32_dtype())], Nullability::Nullable);
        let file_dtype = DType::struct_(
            [("s", s_dtype.clone()), ("c", i32_dtype())],
            Nullability::NonNullable,
        );

        // Post-order layout: [s.b, s, c].
        let file_stats = FileStatistics::new_with_dtype(
            Arc::from([
                AggregateStats::default(),
                AggregateStats::new(vec![null_count(0, &s_dtype)]),
                AggregateStats::new(vec![min(42)]),
            ]),
            Arc::from([AggregateStats::default(), AggregateStats::default()]),
            &file_dtype,
        );

        let (c, _) = file_stats
            .get_by_path(&FieldPath::from_name("c"))
            .expect("c stats");
        assert_eq!(
            value(c, &min_fn()),
            Precision::exact(ScalarValue::from(42i32))
        );
    }

    #[test]
    fn legacy_non_nested_footer_still_parses() -> VortexResult<()> {
        // Simulates a footer written before aggregate-based stats existed: `entry_sets` is
        // absent, and `field_stats` holds one entry per top-level
        // struct field.
        let session = VortexSession::empty();
        let file_dtype = DType::struct_([("col", i32_dtype())], Nullability::NonNullable);

        let mut stats = StatsSet::default();
        stats.set(Stat::Min, Precision::exact(ScalarValue::from(7i32)));

        let mut fbb = FlatBufferBuilder::new();
        let array_stats = stats.write_flatbuffer(&mut fbb)?;
        let field_stats = fbb.create_vector(&[array_stats]);
        let root = fb::FileStatistics::create(
            &mut fbb,
            &fb::FileStatisticsArgs {
                field_stats: Some(field_stats),
                ..Default::default()
            },
        );
        fbb.finish_minimal(root);
        let bytes = fbb.finished_data().to_vec();

        let fb = flatbuffers::root::<fb::FileStatistics>(&bytes).vortex_expect("valid flatbuffer");
        assert!(fb.entry_sets().is_none());

        let read_back = FileStatistics::from_flatbuffer(&fb, &file_dtype, &session)?;
        // Legacy statistics contain results, not mergeable partials. Re-encoding
        // them as a nested footer would silently replace the results with holes.
        let rewritten = read_back.write_flatbuffer_bytes()?;
        let legacy = flatbuffers::root::<fb::FileStatistics>(&rewritten)
            .vortex_expect("valid legacy footer");
        assert!(legacy.entry_sets().is_none());
        let read_back = FileStatistics::from_flatbuffer(&legacy, &file_dtype, &session)?;
        let path = FieldPath::from_name("col");
        let (col, _) = read_back.get_by_path(&path).expect("col aggregates");
        assert_eq!(
            value(col, &min_fn()),
            Precision::exact(ScalarValue::from(7i32))
        );

        Ok(())
    }

    #[test]
    fn writer_still_emits_legacy_field_stats_matching_top_level_field_count() -> VortexResult<()> {
        // Regression test: an old reader (pre-nested-stats) only ever looks at `field_stats` and
        // requires its length to match the number of top-level struct fields. A nested/nullable
        // struct schema's post-order layout has a different length, so `field_stats` must keep
        // carrying the legacy top-level-only shape, not the nested one.
        let inner = DType::struct_([("b", i32_dtype())], Nullability::Nullable);
        let file_dtype =
            DType::struct_([("a", inner), ("c", i32_dtype())], Nullability::NonNullable);
        let struct_fields = file_dtype
            .as_struct_fields_opt()
            .vortex_expect("file_dtype is a struct");

        // Nested (post-order) layout: [a.b, a, c] - 3 entries, differs from the 2 top-level fields.
        let nested: Arc<[AggregateStats]> = Arc::from([
            AggregateStats::default(),
            AggregateStats::default(),
            AggregateStats::default(),
        ]);
        // Legacy layout: one entry per top-level field ("a", "c").
        let legacy: Arc<[AggregateStats]> =
            Arc::from([AggregateStats::default(), AggregateStats::default()]);

        let file_stats = FileStatistics::new_with_dtype(nested, legacy, &file_dtype);
        let bytes = file_stats.write_flatbuffer_bytes()?;
        let fb = flatbuffers::root::<fb::FileStatistics>(bytes.as_ref())
            .vortex_expect("valid flatbuffer");

        let field_stats_len = fb.field_stats().map_or(0, |field_stats| field_stats.len());
        assert_eq!(field_stats_len, struct_fields.nfields());

        Ok(())
    }

    #[test]
    fn is_empty_considers_legacy_stats_too() {
        let empty = DType::Struct(StructFields::empty(), Nullability::NonNullable);
        let file_dtype = DType::struct_([("a", empty.clone())], Nullability::NonNullable);
        assert_eq!(postorder_stats_layout(&file_dtype), Vec::new());
        let legacy = AggregateStats::new(vec![null_count(0, &empty)]);

        let file_stats =
            FileStatistics::new_with_dtype(Arc::from([]), Arc::from([legacy]), &file_dtype);

        assert!(!file_stats.is_empty());
    }
}
