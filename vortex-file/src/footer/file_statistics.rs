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
use vortex_aggregates::bounded_max::BoundedMax;
use vortex_aggregates::bounded_max::make_bounded_max_partial_dtype;
use vortex_aggregates::bounded_min::BoundedMin;
use vortex_aggregates::is_constant::IsConstant;
use vortex_aggregates::is_constant::make_is_constant_partial_dtype;
use vortex_aggregates::max::Max;
use vortex_aggregates::min::Min;
use vortex_array::aggregate_fn::AggregateFnId;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::dtype::Claim;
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
use vortex_layout::layouts::file_stats::postorder_stats_layout;
use vortex_layout::layouts::file_stats::try_postorder_stats_layout;
use vortex_layout::layouts::zoned::aggregates::bloom_filter::BloomFilter;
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
    path_index: Arc<OnceLock<HashMap<FieldPath, usize>>>,
    /// Legacy top-level-fields-only aggregates, one per top-level struct field (or a single entry
    /// for a non-struct root dtype). Only populated by [`Self::new_with_dtype`], for serialization
    /// into `field_stats`; empty for instances built from [`Self::from_flatbuffer`], which are
    /// never re-serialized.
    legacy_aggregates: Arc<[AggregateStats]>,
    /// Whether serialization writes the nested layout (`entry_sets` and `partials`) alongside the
    /// legacy `field_stats`.
    write_nested: bool,
}

impl FileStatistics {
    /// Assembles [`FileStatistics`] with a lazily populated `path_index` so opening wide files
    /// does not allocate or hash every field path up front.
    fn from_parts(
        aggregates: Arc<[AggregateStats]>,
        dtypes: Arc<[DType]>,
        paths: Arc<[FieldPath]>,
        legacy_aggregates: Arc<[AggregateStats]>,
        write_nested: bool,
    ) -> Self {
        Self {
            aggregates,
            dtypes,
            paths,
            path_index: Arc::new(OnceLock::new()),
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
        Self::from_parts(aggregates, dtypes, paths, Arc::new([]), true)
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
            let aggregate_sets: Vec<Vec<u16>> = fb
                .aggregate_sets()
                .iter()
                .flat_map(|sets| sets.iter())
                .map(|set| {
                    set.specs()
                        .iter()
                        .map(|spec| {
                            vortex_ensure!(
                                usize::from(spec) < aggregate_fns.len(),
                                "aggregate spec index {spec} out of range for {} specs",
                                aggregate_fns.len()
                            );
                            Ok(spec)
                        })
                        .collect()
                })
                .try_collect()?;
            let layout = try_postorder_stats_layout(file_dtype)?;
            vortex_ensure_eq!(entry_sets.len(), layout.len());

            let mut partials =
                PartialsReader::new(fb.partials().map(|p| p.bytes()).unwrap_or_default());
            let mut aggregates = Vec::with_capacity(layout.len());
            let mut dtypes = Vec::with_capacity(layout.len());
            let mut paths = Vec::with_capacity(layout.len());
            for (set, (path, dtype)) in entry_sets.iter().zip(layout) {
                let set = aggregate_sets.get(usize::from(set)).ok_or_else(|| {
                    vortex_err!(
                        "aggregate set index {set} out of range for {} sets",
                        aggregate_sets.len()
                    )
                })?;
                aggregates.push(aggregate_stats_from_partials(
                    set,
                    &aggregate_fns,
                    &mut partials,
                    &dtype,
                    session,
                )?);
                dtypes.push(dtype);
                paths.push(path);
            }
            partials.finish()?;

            return Ok(Self::from_parts(
                aggregates.into(),
                dtypes.into(),
                paths.into(),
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

            let dtypes: Arc<[DType]> = struct_fields.try_fields()?.collect();
            let aggregates: Arc<[AggregateStats]> = array_stats
                .into_iter()
                .zip(dtypes.iter())
                .map(|(array_stat, field_dtype)| {
                    aggregates_from_array_stats(&array_stat, field_dtype, session)
                })
                .try_collect()?;

            let paths = struct_fields
                .names()
                .iter()
                .map(|name| FieldPath::from_name(name.clone()))
                .collect();

            Ok(Self::new(aggregates, dtypes, paths))
        } else {
            vortex_ensure_eq!(array_stats.len(), 1);

            let array_stat = array_stats
                .pop()
                .vortex_expect("we just checked that there was 1 field");
            let aggregates = aggregates_from_array_stats(&array_stat, file_dtype, session)?;

            Ok(Self::new(
                Arc::new([aggregates]),
                Arc::new([file_dtype.clone()]),
                Arc::new([FieldPath::root()]),
            ))
        }
    }

    /// Returns a reference to the aggregates recorded for each entry.
    pub fn aggregates(&self) -> &Arc<[AggregateStats]> {
        &self.aggregates
    }

    /// Returns `true` if there is no statistical information at all, in either the nested or the
    /// legacy layout.
    ///
    /// These can disagree: a non-nullable struct field whose entire subtree is unsupported dtypes
    /// (e.g. all-`Variant`) contributes no entries to the nested post-order layout (every leaf is
    /// skipped, and there's no nullable struct along the way to emit an own entry), but still gets
    /// a legacy top-level entry with a real `NullCount`, since that stat is dtype-agnostic.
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
    pub fn get_by_path(&self, path: &FieldPath) -> Option<(&AggregateStats, &DType)> {
        let index = self.path_index.get_or_init(|| {
            self.paths
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, p)| (p, i))
                .collect()
        });
        index
            .get(path)
            .map(|&idx| (&self.aggregates[idx], &self.dtypes[idx]))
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
                if !stat.has_required_claims(dtype) {
                    return None;
                }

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

/// Reads one partial per spec in `set`.
///
/// The caller has already checked the indices in `set` against `aggregate_fns`.
fn aggregate_stats_from_partials(
    set: &[u16],
    aggregate_fns: &[Option<AggregateFnRef>],
    partials: &mut PartialsReader<'_>,
    dtype: &DType,
    session: &VortexSession,
) -> VortexResult<AggregateStats> {
    let mut aggregates = Vec::with_capacity(set.len());

    for &spec in set {
        // Even an unknown aggregate occupies a slot in the stream.
        let bytes = partials.next_partial()?;

        let Some(aggregate) = &aggregate_fns[usize::from(spec)] else {
            continue;
        };

        if let Some(stat) = decode_stat(aggregate, dtype, bytes, session)? {
            aggregates.push(stat);
        }
    }

    Ok(AggregateStats::new(aggregates))
}

/// Decodes one aggregate state and returns `None` for a valid but obsolete statistic.
///
/// Older writers compared or hashed storage values even when the logical type lacked the
/// required claim. The reader still validates those states so that it reports malformed
/// statistics to the footer deserializer.
fn decode_stat(
    aggregate: &AggregateFnRef,
    dtype: &DType,
    bytes: &[u8],
    session: &VortexSession,
) -> VortexResult<Option<AggregateStat>> {
    if let Some(partial_dtype) = obsolete_partial_dtype(aggregate, dtype) {
        decode_partial(bytes, partial_dtype, session)?;
        return Ok(None);
    }

    // Reconstruct obsolete Bloom filters on their storage type so that the aggregate checks
    // the block count against the options in the footer.
    let obsolete_filter = aggregate.is::<BloomFilter>() && !dtype.holds(Claim::Eq);
    let mut input_dtype = dtype;

    if obsolete_filter {
        while let DType::Extension(extension) = input_dtype {
            input_dtype = extension.storage_dtype();
        }
    }

    let partial_dtype = aggregate
        .state_dtype(input_dtype)
        .ok_or_else(|| vortex_err!("aggregate {aggregate} does not support field dtype {dtype}"))?;
    let partial = decode_partial(bytes, partial_dtype, session)?;
    let stat = AggregateStat::try_from_partial(aggregate.clone(), partial, input_dtype)?;

    Ok((!obsolete_filter).then_some(stat))
}

fn decode_partial(bytes: &[u8], dtype: DType, session: &VortexSession) -> VortexResult<Scalar> {
    let value = ScalarValue::from_proto_bytes(bytes, &dtype, session)?;

    Scalar::try_new(dtype, value)
}

/// Recovers the schema of an obsolete bound or constancy state.
///
/// Older writers compared storage values and built the state schema from the logical dtype.
/// A missing claim alone would also hide errors for aggregates that those writers never supported.
fn obsolete_partial_dtype(aggregate: &AggregateFnRef, dtype: &DType) -> Option<DType> {
    if aggregate.is::<IsConstant>() && !dtype.holds(Claim::Eq) && !dtype.is_variant() {
        return Some(make_is_constant_partial_dtype(dtype));
    }

    // Lists inherit the ordering requirement from their innermost element.
    let mut element = dtype;

    while let Some(child) = element.as_any_size_list_element_opt() {
        element = child;
    }

    if !element.is_extension() || element.holds(Claim::Ord) {
        return None;
    }

    if aggregate.is::<BoundedMax>() {
        return Some(make_bounded_max_partial_dtype(dtype));
    }

    if aggregate.is::<Min>() || aggregate.is::<Max>() || aggregate.is::<BoundedMin>() {
        return Some(dtype.as_nullable());
    }

    None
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
        let mut sets = Dictionary::<Vec<u16>>::new("aggregate sets");
        let mut entry_sets = Vec::with_capacity(self.aggregates.len());
        let mut partials = Vec::new();
        for field_aggregates in self.aggregates.iter() {
            let mut set = Vec::new();
            // Values without a partial state (e.g. from legacy statistics) can't be written.
            for stat in field_aggregates.iter() {
                let Some(partial) = stat.partial() else {
                    continue;
                };
                set.push(specs.intern(stat.aggregate_fn())?);
                let partial = ScalarValue::to_proto_bytes::<Vec<u8>>(partial.value());
                encode_varint(partial.len() as u64, &mut partials);
                partials.extend_from_slice(&partial);
            }
            entry_sets.push(sets.intern(set)?);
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
                let specs = fbb.create_vector(set.as_slice());
                fb::AggregateSet::create(fbb, &fb::AggregateSetArgs { specs: Some(specs) })
            })
            .collect::<Vec<_>>();
        let aggregate_sets = fbb.create_vector(aggregate_sets.as_slice());
        let entry_sets = fbb.create_vector(entry_sets.as_slice());
        let partials = fbb.create_vector(partials.as_slice());

        Ok(fb::FileStatistics::create(
            fbb,
            &fb::FileStatisticsArgs {
                field_stats: Some(field_stats),
                aggregate_specs: Some(aggregate_specs),
                aggregate_sets: Some(aggregate_sets),
                entry_sets: Some(entry_sets),
                partials: Some(partials),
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
    use vortex_aggregates::bounded_max::BoundedMaxOptions;
    use vortex_aggregates::bounded_min::BoundedMinOptions;
    use vortex_aggregates::null_count::NullCount;
    use vortex_array::EmptyMetadata;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::aggregate_fn::AggregateFnVTableExt;
    use vortex_array::aggregate_fn::EmptyOptions;
    use vortex_array::aggregate_fn::NumericalAggregateOpts;
    use vortex_array::aggregate_fn::session::AggregateFnSessionExt;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::dtype::FieldPath;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::dtype::extension::ExtDType;
    use vortex_array::flatbuffers::WriteFlatBufferExt;
    use vortex_array::scalar::ScalarValue;
    use vortex_array::stats::Precision;
    use vortex_array::stats::Stat;
    use vortex_buffer::Alignment;
    use vortex_buffer::ByteBufferMut;
    use vortex_error::vortex_bail;
    use vortex_json::Json;
    use vortex_layout::layouts::flat::FlatLayout;
    use vortex_layout::layouts::zoned::aggregates::bloom_filter::BloomOptions;
    use vortex_layout::segments::SegmentId;
    use vortex_session::registry::ReadContext;

    use super::*;
    use crate::Footer;
    use crate::footer::DeserializeStep;
    use crate::footer::SegmentSpec;

    /// Reading statistics back resolves their aggregate functions through the session.
    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_aggregates::initialize(&session);
        session.aggregate_fns().register(BloomFilter);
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
                fb::AggregateSet::create(&mut fbb, &fb::AggregateSetArgs { specs: Some(specs) })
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
            },
        );
        fbb.finish_minimal(root);
        fbb.finished_data().to_vec()
    }

    fn json_dtype() -> VortexResult<DType> {
        let json = ExtDType::<Json>::try_new(EmptyMetadata, Nullability::Nullable)?;

        Ok(DType::Extension(json.erased()))
    }

    /// Round-trips the full footer because the deserializer drops all statistics on a decode error.
    fn round_trip_footer(dtype: DType, stats: AggregateStats) -> VortexResult<Footer> {
        let session = VortexSession::empty();
        let statistics = FileStatistics::new_with_dtype(
            Arc::new([stats]),
            Arc::new([AggregateStats::default()]),
            &dtype,
        );
        let layout = FlatLayout::new(3, dtype.clone(), SegmentId::from(0), ReadContext::new([]))
            .into_layout();
        let segments = Arc::new([SegmentSpec {
            offset: 0,
            length: 0,
            alignment: Alignment::none(),
        }]);
        let footer = Footer::new(layout, segments, Some(statistics), ReadContext::new([]));

        let buffers = footer
            .into_serializer(&session)
            .exclude_dtype()
            .serialize()?;
        let mut bytes = ByteBufferMut::empty();

        for buffer in buffers {
            bytes.extend_from_slice(&buffer);
        }

        let size = u64::try_from(bytes.len())?;
        let mut reader = Footer::deserializer(bytes.freeze(), session)
            .with_dtype(dtype)
            .with_size(size);

        let DeserializeStep::Done(footer) = reader.deserialize()? else {
            vortex_bail!("expected the complete footer in one buffer");
        };

        Ok(footer)
    }

    fn read_raw(bytes: &[u8], file_dtype: &DType) -> VortexResult<FileStatistics> {
        let fb = flatbuffers::root::<fb::FileStatistics>(bytes).vortex_expect("valid flatbuffer");
        FileStatistics::from_flatbuffer(&fb, file_dtype, &SESSION)
    }

    fn encode_partial(partial: &Scalar) -> Vec<u8> {
        let bytes = ScalarValue::to_proto_bytes::<Vec<u8>>(partial.value());
        let mut prefixed = Vec::new();

        encode_varint(bytes.len() as u64, &mut prefixed);
        prefixed.extend(bytes);

        prefixed
    }

    /// The options of `min` and its partial state for `value`, length-prefixed as in `partials`.
    fn min_spec_and_partial(value: i32) -> VortexResult<(Vec<u8>, Vec<u8>)> {
        let known = min(value);
        let options = known.aggregate_fn().serialize_options()?;
        let partial = known.partial().vortex_expect("min has a partial state");

        Ok((options, encode_partial(partial)))
    }

    /// Reads a single length-prefixed partial, including states the current writer rejects.
    fn read_single_stat(
        column: &DType,
        id: &str,
        options: &[u8],
        partial: &[u8],
    ) -> VortexResult<FileStatistics> {
        let dtype = DType::struct_([("col", column.clone())], Nullability::NonNullable);
        let bytes = raw_file_stats(&[(id, options)], &[&[0]], &[0], partial);

        read_raw(&bytes, &dtype)
    }

    /// Appends the null count so that the reader must consume every obsolete state to reach it.
    #[track_caller]
    fn assert_only_null_count_survives(
        column: DType,
        mut stats: Vec<AggregateStat>,
    ) -> VortexResult<()> {
        let file_dtype = DType::struct_([("col", column.clone())], Nullability::NonNullable);
        stats.push(null_count(1, &column));

        let footer = round_trip_footer(file_dtype, AggregateStats::new(stats))?;
        let (stats, dtype) = footer
            .statistics()
            .expect("the footer still contains statistics")
            .get_by_path(&FieldPath::from_name("col"))
            .expect("col still has a null count");

        assert_eq!(dtype, &column);
        assert_eq!(stats.iter().count(), 1);
        assert_eq!(
            value(stats, &NullCount.bind(EmptyOptions)),
            Precision::exact(ScalarValue::from(1u64))
        );

        Ok(())
    }

    #[test]
    fn obsolete_json_statistics_preserve_the_following_null_count() -> VortexResult<()> {
        // The footer stores only the scalar value. UTF-8 accumulators produce the same partial
        // bytes as the old JSON writer, including the struct states for BoundedMax and IsConstant.
        let rows = VarBinViewArray::from_iter_str(["1", "1"]).into_array();
        let max_bytes = NonZeroUsize::new(4).expect("non-zero");
        let mut ctx = SESSION.create_execution_ctx();
        let mut stats = Vec::new();

        for aggregate in [
            min_fn(),
            Max.bind(NumericalAggregateOpts::skip_nans()),
            BoundedMin.bind(BoundedMinOptions { max_bytes }),
            BoundedMax.bind(BoundedMaxOptions { max_bytes }),
            IsConstant.bind(EmptyOptions),
        ] {
            let mut accumulator = aggregate.accumulator(rows.dtype())?;
            accumulator.accumulate(&rows, &mut ctx)?;
            let partial = accumulator.flush()?;
            assert!(!partial.is_null());

            let stat = AggregateStat::try_from_partial(aggregate, partial, rows.dtype())?;
            stats.push(stat);
        }

        assert_only_null_count_survives(json_dtype()?, stats)
    }

    #[test]
    fn obsolete_list_bound_preserves_the_following_null_count() -> VortexResult<()> {
        let column = DType::List(Arc::new(json_dtype()?), Nullability::Nullable);
        let bound = Scalar::list(
            DType::Utf8(Nullability::Nullable),
            vec![Scalar::from("1").into_nullable()],
            Nullability::Nullable,
        );
        let min = stat(min_fn(), bound.clone(), bound.dtype());

        assert_only_null_count_survives(column, vec![min])
    }

    #[rstest]
    #[case::utf8(DType::Utf8(Nullability::NonNullable))]
    #[case::json(json_dtype()?)]
    fn unsupported_sum_is_rejected(#[case] dtype: DType) -> VortexResult<()> {
        let options = NumericalAggregateOpts::skip_nans().serialize();
        let partial = encode_partial(&Scalar::from(7i32));

        let error = read_single_stat(&dtype, "vortex.sum", &options, &partial)
            .expect_err("sum requires a numeric field");

        assert!(
            error.to_string().contains("does not support field dtype"),
            "unexpected error: {error}"
        );

        Ok(())
    }

    #[rstest]
    #[case::min(min_fn())]
    #[case::is_constant(IsConstant.bind(EmptyOptions))]
    #[case::bounded_max(BoundedMax.bind(BoundedMaxOptions {
        max_bytes: NonZeroUsize::new(4).expect("non-zero"),
    }))]
    fn obsolete_statistics_require_valid_partials(
        #[case] aggregate: AggregateFnRef,
    ) -> VortexResult<()> {
        let json = json_dtype()?;
        let id = aggregate.id();
        let options = aggregate.serialize_options()?;

        // The length prefix is valid, but the single byte is an incomplete protobuf varint.
        let invalid_partial = [1, 0xff];

        assert!(read_single_stat(&json, id.as_str(), &options, &invalid_partial).is_err());

        Ok(())
    }

    #[test]
    fn obsolete_bloom_filter_validates_its_block_count() -> VortexResult<()> {
        let json = json_dtype()?;
        let filter = BloomFilter.bind(BloomOptions::default());
        let valid = filter
            .accumulator(json.as_extension().storage_dtype())?
            .flush()?;
        let one_block = Scalar::binary(vec![0u8; 32], Nullability::NonNullable);

        let options = filter.serialize_options()?;
        let read_filter = |partial: &Scalar| {
            let bytes = encode_partial(partial);

            read_single_stat(&json, "vortex.bloom_filter.sbbf", &options, &bytes)
        };

        assert!(read_filter(&valid)?.get(0).0.is_empty());
        assert!(read_filter(&one_block).is_err());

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
        // Regression test: the nested (post-order) layout can be empty while the legacy layout
        // still carries real content, e.g. a non-nullable struct field whose entire subtree is
        // unsupported dtypes contributes no nested entries, but still gets a legacy NullCount
        // (dtype-agnostic). `is_empty` must not report "nothing to write" in that case, or the
        // caller (the footer serializer) would silently drop the legacy stats too.
        // A non-nullable struct field whose only child is an unsupported dtype (`Variant`)
        // contributes zero entries to the nested post-order layout: the leaf is skipped, and the
        // struct itself is non-nullable so it gets no own entry either.
        let file_dtype = DType::struct_(
            [("a", DType::Variant(Nullability::NonNullable))],
            Nullability::NonNullable,
        );
        assert_eq!(postorder_stats_layout(&file_dtype), Vec::new());
        let legacy = AggregateStats::new(vec![null_count(
            0,
            &DType::Variant(Nullability::NonNullable),
        )]);

        let file_stats =
            FileStatistics::new_with_dtype(Arc::from([]), Arc::from([legacy]), &file_dtype);

        assert!(!file_stats.is_empty());
    }
}
