// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Infers a schema from a sample of Parquet Variant objects.

use std::collections::BTreeMap;

use parquet_variant::Variant as PqVariant;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Chunked;
use vortex_array::arrays::VariantArray;
use vortex_array::arrays::chunked::ChunkedArrayExt;
use vortex_array::arrays::variant::VariantArraySlotsExt;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::optimizer::ArrayOptimizer;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_functions::variant_get::VariantPath;
use vortex_functions::variant_get::VariantPathElement;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;
use vortex_mask::Mask;

use super::shred;
use super::visit_values;
use crate::ParquetVariant;
use crate::ParquetVariantArraySlotsExt;

/// Caps the total path nodes allocated while sampling, bounding memory on dynamic map keys.
const MAX_TRACKED_NODES: usize = 16_384;

/// Shreds the object fields that a sample of the values has in common.
///
/// A bounded sample across the input selects fields with string values among non-null observations.
/// Explicit overrides take priority over inference, including on later samples.
///
/// Every [`with_resample_interval`](Self::with_resample_interval) eligible rows, the writer
/// re-samples to adapt to schema drift. Small batches share the same decision.
#[derive(Clone, Debug)]
pub struct InferredShredding {
    overrides: Option<DType>,
    excluded: Vec<VariantPath>,
    max_sampled_rows: usize,
    max_depth: usize,
    max_fields: usize,
    min_presence_percent: usize,
    resample_interval: Option<u64>,
}

impl Default for InferredShredding {
    fn default() -> Self {
        Self {
            overrides: None,
            excluded: Vec::new(),
            max_sampled_rows: 1024,
            max_depth: 4,
            max_fields: 64,
            min_presence_percent: 5,
            resample_interval: Some(Self::DEFAULT_RESAMPLE_INTERVAL),
        }
    }
}

impl InferredShredding {
    /// Minimum number of eligible rows before the writer reconsiders the schema
    /// at the next chunk boundary by default.
    pub const DEFAULT_RESAMPLE_INTERVAL: u64 = 65_536;

    /// Pins leaves of a shredding schema and infers their siblings, recursively.
    /// Explicit leaves count towards the field budget and are always kept, even when
    /// absent from the sample or excluded from inference.
    ///
    /// Pass the same [`DType`] as for [`vortex_functions::variant_shred::FixedShredding`].
    /// For example, pin the event kind and leave the record payload in residual storage.
    ///
    /// ```
    /// use vortex_array::dtype::{DType, Nullability::Nullable};
    /// use vortex_functions::variant_get::VariantPath;
    /// use vortex_parquet_variant::InferredShredding;
    ///
    /// let schema = DType::struct_([("kind", DType::Utf8(Nullable))], Nullable);
    /// let policy = InferredShredding::default()
    ///     .with_overrides(schema)
    ///     .with_excluded_paths([VariantPath::new(["commit".into(), "record".into()])]);
    /// ```
    pub fn with_overrides(mut self, schema: DType) -> Self {
        self.overrides = Some(schema);
        self
    }

    /// Skips the named paths and their descendants during inference. Paths are relative
    /// to the Variant value and must consist of object field names.
    pub fn with_excluded_paths(mut self, paths: impl IntoIterator<Item = VariantPath>) -> Self {
        self.excluded = paths.into_iter().collect();
        self
    }

    /// Requests up to `rows` eligible rows from the writer. The default is 1024.
    pub fn with_max_sampled_rows(mut self, rows: usize) -> Self {
        self.max_sampled_rows = rows.max(1);
        self
    }

    /// Shreds fields at most `depth` objects deep. The default is 4.
    pub fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Targets `fields` leaves, preferring frequent fields. The default is 64.
    pub fn with_max_fields(mut self, fields: usize) -> Self {
        self.max_fields = fields;
        self
    }

    /// Shreds a field only if at least `percent` percent of the sampled rows have it. The
    /// default is 5. Pin important sparse fields with [`Self::with_overrides`].
    pub fn with_min_presence_percent(mut self, percent: usize) -> Self {
        self.min_presence_percent = percent.min(100);
        self
    }

    /// Re-samples after at least `rows` eligible rows have been written under the active schema.
    /// Defaults to [`Self::DEFAULT_RESAMPLE_INTERVAL`].
    pub fn with_resample_interval(mut self, rows: u64) -> Self {
        self.resample_interval = Some(rows.max(1));
        self
    }

    /// Disables periodic re-sampling, keeping the initial inferred schema for the whole column.
    pub fn without_resampling(mut self) -> Self {
        self.resample_interval = None;
        self
    }
}

impl VariantShreddingPolicy for InferredShredding {
    fn sample_rows(&self, run_rows: u64, last_chunk: Option<&VariantArray>) -> Option<usize> {
        let due = last_chunk.is_none()
            || self
                .resample_interval
                .is_some_and(|interval| run_rows >= interval);
        due.then_some(self.max_sampled_rows)
    }

    fn schema(&self, sample: &ArrayRef, ctx: &mut ExecutionCtx) -> VortexResult<Option<DType>> {
        self.infer_schema(sample, ctx)
    }
}

impl InferredShredding {
    /// Infers a shredding schema from evenly spaced rows of a Parquet Variant array.
    /// Existing typed and residual values contribute equally to the bounded sample.
    pub fn infer_schema(
        &self,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        if let Some(schema) = &self.overrides {
            super::shredding_type(schema)?;
        }

        let mut root = Node::default();
        // Seed exclusions before visiting the sample so dynamic keys in skipped objects
        // cannot use up the node budget for other fields.
        for path in &self.excluded {
            let mut node = &mut root;
            for part in path.elements() {
                let VariantPathElement::Field(name) = part else {
                    vortex_bail!("expected object field names in excluded Variant path {path}");
                };
                node = node.fields.entry(name.as_ref().to_owned()).or_default();
            }
            node.excluded = true;
        }
        let sampled = self.observe_sample(array, &mut root, ctx)?;
        let percent = self.min_presence_percent;
        let min_rows = sampled / 100 * percent + (sampled % 100 * percent).div_ceil(100);
        let mut fields = Vec::new();
        root.collect(&mut Vec::new(), min_rows.max(1), &mut fields);

        // Prefer shorter values when coverage ties, then break ties deterministically.
        fields.sort_by(|a, b| {
            b.1.rows
                .cmp(&a.1.rows)
                .then_with(|| a.1.bytes.cmp(&b.1.bytes))
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut selected = Selected::default();
        let pinned = self
            .overrides
            .as_ref()
            .map_or(0, |dtype| selected.pin(dtype));
        let mut remaining = self.max_fields.saturating_sub(pinned);
        for (path, candidate) in fields {
            if remaining == 0 {
                break;
            }
            if selected.insert(&path, candidate.dtype.clone()) {
                remaining -= 1;
            }
        }
        Ok(selected.dtype())
    }

    fn observe_sample(
        &self,
        array: &ArrayRef,
        root: &mut Node,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<usize> {
        let mut sampled = 0usize;
        let mut remaining_nodes = MAX_TRACKED_NODES;
        let sample = if array.len() <= self.max_sampled_rows {
            array.clone()
        } else {
            let mask = Mask::new_true(array.len()).sample_evenly(self.max_sampled_rows);
            // Read sampled binary views in place instead of filtering both storage columns.
            if let Some(storage) = array.as_opt::<ParquetVariant>()
                && storage.typed_value().is_none()
                && VariantShred::can_shred(array, ctx.session())
            {
                let valid = &mask & &storage.validity()?.execute_mask(array.len(), ctx)?;
                visit_values(storage.metadata(), storage.value(), &valid, ctx, |value| {
                    root.observe(&value, 0, self.max_depth, &mut remaining_nodes)
                })?;
                return Ok(valid.true_count());
            }
            array.filter(mask)?
        };
        let mut chunks = Vec::new();
        collect_shreddable_chunks(sample, &mut chunks, ctx)?;
        for chunk in chunks {
            // Convert only the bounded sample to plain Variant so each logical
            // row is counted once, including rows split across both children.
            let schema = chunk.dtype().clone();
            let plain = shred(chunk, &schema, ctx)?;
            let array = plain.as_::<ParquetVariant>();
            let valid = array.validity()?.execute_mask(array.len(), ctx)?;
            sampled += valid.true_count();
            visit_values(array.metadata(), array.value(), &valid, ctx, |value| {
                root.observe(&value, 0, self.max_depth, &mut remaining_nodes)
            })?;
        }

        Ok(sampled)
    }
}

#[derive(Default)]
struct Selected {
    leaf: Option<DType>,
    fields: BTreeMap<String, Selected>,
}

impl Selected {
    fn pin(&mut self, dtype: &DType) -> usize {
        if let DType::Struct(fields, _) = dtype {
            return fields
                .names()
                .iter()
                .zip(fields.field_dtypes())
                .map(|(name, dtype)| {
                    self.fields
                        .entry(name.as_ref().to_owned())
                        .or_default()
                        .pin(dtype)
                })
                .sum();
        }
        self.leaf = Some(dtype.clone());
        1
    }

    fn insert(&mut self, path: &[String], dtype: DType) -> bool {
        if self.leaf.is_some() {
            return false;
        }
        if let Some((name, rest)) = path.split_first() {
            return self
                .fields
                .entry(name.clone())
                .or_default()
                .insert(rest, dtype);
        }
        if !self.fields.is_empty() {
            return false;
        }
        self.leaf = Some(dtype);
        true
    }

    fn dtype(self) -> Option<DType> {
        if self.fields.is_empty() {
            return self.leaf;
        }
        Some(DType::struct_(
            self.fields
                .into_iter()
                .filter_map(|(name, child)| child.dtype().map(|dtype| (name, dtype))),
            Nullability::Nullable,
        ))
    }
}

fn collect_shreddable_chunks(
    array: ArrayRef,
    chunks: &mut Vec<ArrayRef>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<()> {
    if array.is_empty() {
        return Ok(());
    }
    let array = array.optimize_ctx(ctx)?;
    if let Some(chunked) = array.as_opt::<Chunked>() {
        for chunk in chunked.iter_chunks() {
            collect_shreddable_chunks(chunk.clone(), chunks, ctx)?;
        }
        return Ok(());
    }
    let variant = array.execute::<VariantArray>(ctx)?;
    if variant.shredded().is_some() {
        chunks.push(variant.into_array());
    } else if let Some(variant) = VariantShred::shreddable_input(&variant, ctx)? {
        chunks.push(variant.into_array());
    }
    Ok(())
}

struct Candidate {
    dtype: DType,
    rows: usize,
    bytes: usize,
}

/// What the sampled rows hold at one path.
#[derive(Default)]
struct Node {
    excluded: bool,
    scalar: Option<Candidate>,
    /// How many rows hold an object.
    objects: usize,
    /// How many rows hold a value of any other non-null type.
    others: usize,
    /// The fields of the objects at this path.
    fields: BTreeMap<String, Node>,
}

impl Node {
    fn observe_scalar(&mut self, dtype: DType, rows: usize, bytes: usize) {
        let scalar = self.scalar.get_or_insert_with(|| Candidate {
            dtype: dtype.clone(),
            rows: 0,
            bytes: 0,
        });
        if scalar.dtype == dtype {
            scalar.rows += rows;
            scalar.bytes = scalar.bytes.saturating_add(bytes);
        } else {
            self.others += rows;
        }
    }

    fn observe(
        &mut self,
        variant: &PqVariant<'_, '_>,
        depth: usize,
        max_depth: usize,
        remaining_nodes: &mut usize,
    ) -> VortexResult<()> {
        if self.excluded {
            return Ok(());
        }
        match variant {
            // A Variant null is in no typed column, and fits beside any.
            PqVariant::Null => {}
            PqVariant::Object(object) => {
                self.objects += 1;
                if depth < max_depth {
                    for field in object.iter_try() {
                        let (name, field) = field?;
                        if let Some(child) = self.fields.get_mut(name) {
                            child.observe(&field, depth + 1, max_depth, remaining_nodes)?;
                        } else if *remaining_nodes > 0 {
                            *remaining_nodes -= 1;
                            self.fields.entry(name.to_owned()).or_default().observe(
                                &field,
                                depth + 1,
                                max_depth,
                                remaining_nodes,
                            )?;
                        }
                    }
                }
            }
            other => {
                let nullable = Nullability::Nullable;
                let (dtype, bytes) = match other {
                    PqVariant::String(s) => (DType::Utf8(nullable), s.len()),
                    PqVariant::ShortString(s) => (DType::Utf8(nullable), s.as_str().len()),
                    _ => {
                        self.others += 1;
                        return Ok(());
                    }
                };
                self.observe_scalar(dtype, 1, bytes);
            }
        }
        Ok(())
    }

    fn collect<'a>(
        &'a self,
        path: &mut Vec<String>,
        min_rows: usize,
        fields: &mut Vec<(Vec<String>, &'a Candidate)>,
    ) {
        if self.others != 0 {
            return;
        }
        if let Some(scalar) = &self.scalar {
            if !path.is_empty() && self.objects == 0 && scalar.rows >= min_rows {
                fields.push((path.clone(), scalar));
            }
            return;
        }
        if self.objects >= min_rows {
            for (name, field) in &self.fields {
                path.push(name.clone());
                field.collect(path, min_rows, fields);
                path.pop();
            }
        }
    }
}
