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
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::dtype::StructFields;
use vortex_arrow::ArrowExportOptions;
use vortex_error::VortexResult;
use vortex_functions::variant_shred::VariantShred;
use vortex_functions::variant_shred::VariantShreddingPolicy;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::arrow::PrepareMode;
use crate::arrow::prepare_variant_for_export_with_mode;

/// Caps the total path nodes allocated while sampling, bounding memory on dynamic map keys.
const MAX_TRACKED_NODES: usize = 16_384;

/// Shreds the object fields that a sample of the values has in common.
///
/// The schema is inferred from a bounded prefix of unshredded rows. It shreds each object field that
/// holds a single consistent scalar type (`Utf8`, `Bool`, `Int64`, or `Float64`) across every
/// sampled row that has it, and that enough sampled rows have. A field that holds mixed types is
/// not shredded and stays in the residual binary value.
#[derive(Clone, Debug)]
pub struct InferredShredding {
    max_sampled_rows: usize,
    max_depth: usize,
    max_fields: usize,
    min_presence_percent: usize,
}

impl Default for InferredShredding {
    fn default() -> Self {
        Self {
            max_sampled_rows: 1024,
            max_depth: 4,
            max_fields: 64,
            min_presence_percent: 1,
        }
    }
}

impl InferredShredding {
    /// Requests up to `rows` unshredded rows from the writer. The default is 1024.
    pub fn with_max_sampled_rows(mut self, rows: usize) -> Self {
        self.max_sampled_rows = rows.max(1);
        self
    }

    /// Shreds fields at most `depth` objects deep. The default is 4.
    pub fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Shreds at most `fields` fields, those in the most sampled rows. The default is 64.
    pub fn with_max_fields(mut self, fields: usize) -> Self {
        self.max_fields = fields;
        self
    }

    /// Shreds a field only if at least `percent` percent of the sampled rows have it. The
    /// default is 1.
    pub fn with_min_presence_percent(mut self, percent: usize) -> Self {
        self.min_presence_percent = percent.min(100);
        self
    }
}

impl VariantShreddingPolicy for InferredShredding {
    fn sample_rows(&self, _column: &FieldPath) -> usize {
        self.max_sampled_rows
    }

    fn schema(
        &self,
        _column: &FieldPath,
        sample: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        self.infer_schema(sample, ctx)
    }
}

impl InferredShredding {
    /// Infers a shredding schema from the leading rows of an unshredded Parquet Variant array.
    pub fn infer_schema(
        &self,
        array: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        let sample = array.slice(0..array.len().min(self.max_sampled_rows))?;
        let mut chunks = Vec::new();
        collect_shreddable_chunks(sample, &mut chunks, ctx)?;
        if chunks.is_empty() {
            return Ok(None);
        }

        let mut root = Node::default();
        let mut sampled = 0usize;
        let mut remaining_nodes = MAX_TRACKED_NODES;
        for chunk in chunks {
            let storage = prepare_variant_for_export_with_mode(
                chunk,
                None,
                PrepareMode::ExportShredded,
                ctx,
            )?;
            let variants = storage
                .as_::<ParquetVariant>()
                .to_arrow(&ArrowExportOptions::default(), ctx)?;
            for idx in 0..variants.len() {
                if variants.is_valid(idx) {
                    sampled += 1;
                    root.observe(
                        &variants.try_value(idx)?,
                        0,
                        self.max_depth,
                        &mut remaining_nodes,
                    )?;
                }
            }
        }

        let percent = self.min_presence_percent;
        let min_rows = sampled / 100 * percent + (sampled % 100 * percent).div_ceil(100);
        let mut fields = Vec::new();
        root.collect(&mut Vec::new(), min_rows.max(1), &mut fields);

        // The fields in the most rows, and of those the ones that sort first.
        fields.sort_by(|(left_path, left, _), (right_path, right, _)| {
            right.cmp(left).then_with(|| left_path.cmp(right_path))
        });
        fields.truncate(self.max_fields);
        if fields.is_empty() {
            return Ok(None);
        }

        let mut shredded = Shredded::default();
        for (path, _, kind) in fields {
            shredded.insert(&path, kind);
        }
        Ok(Some(shredded.dtype()))
    }
}

/// Scalar leaf types inferred for automatic Variant shredding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarKind {
    Utf8,
    Bool,
    Int64,
    Float64,
}

impl ScalarKind {
    const ALL: [Self; 4] = [Self::Utf8, Self::Bool, Self::Int64, Self::Float64];

    fn of(variant: &PqVariant<'_, '_>) -> Option<Self> {
        Some(match variant {
            PqVariant::String(_) | PqVariant::ShortString(_) => Self::Utf8,
            PqVariant::BooleanTrue | PqVariant::BooleanFalse => Self::Bool,
            PqVariant::Int8(_)
            | PqVariant::Int16(_)
            | PqVariant::Int32(_)
            | PqVariant::Int64(_) => Self::Int64,
            PqVariant::Float(_) | PqVariant::Double(_) => Self::Float64,
            _ => return None,
        })
    }

    fn dtype(self) -> DType {
        match self {
            Self::Utf8 => DType::Utf8(Nullability::Nullable),
            Self::Bool => DType::Bool(Nullability::Nullable),
            Self::Int64 => DType::Primitive(PType::I64, Nullability::Nullable),
            Self::Float64 => DType::Primitive(PType::F64, Nullability::Nullable),
        }
    }
}

/// The tree of the fields to shred, which becomes the schema.
#[derive(Default)]
struct Shredded {
    /// The inferred scalar type at this path, if it is a leaf to shred.
    kind: Option<ScalarKind>,
    /// The fields of the object at this path.
    fields: BTreeMap<String, Shredded>,
}

impl Shredded {
    fn insert(&mut self, path: &[String], kind: ScalarKind) {
        match path.split_first() {
            Some((name, rest)) => self
                .fields
                .entry(name.clone())
                .or_default()
                .insert(rest, kind),
            None => self.kind = Some(kind),
        }
    }

    /// A field is only shredded if no sampled row holds an object at it, so a path with fields
    /// never has a scalar kind as well.
    fn dtype(&self) -> DType {
        if let Some(kind) = self.kind {
            return kind.dtype();
        }
        DType::Struct(
            StructFields::from_iter(
                self.fields
                    .iter()
                    .map(|(name, field)| (name.as_str(), field.dtype())),
            ),
            Nullability::Nullable,
        )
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
    if let Some(chunked) = array.as_opt::<Chunked>() {
        for chunk in chunked.iter_chunks() {
            collect_shreddable_chunks(chunk.clone(), chunks, ctx)?;
        }
        return Ok(());
    }
    let variant = array.execute::<VariantArray>(ctx)?;
    if variant.shredded().is_none()
        && VariantShred::can_shred(variant.core_storage(), ctx.session())
    {
        chunks.push(variant.into_array());
    }
    Ok(())
}

/// What the sampled rows hold at one path.
#[derive(Default)]
struct Node {
    /// How many rows hold each consistent scalar kind.
    scalars: [usize; ScalarKind::ALL.len()],
    /// How many rows hold an object.
    objects: usize,
    /// How many rows hold a value of any other non-null type (e.g. lists, timestamps, decimals).
    others: usize,
    /// The fields of the objects at this path.
    fields: BTreeMap<String, Node>,
}

impl Node {
    fn observe(
        &mut self,
        variant: &PqVariant<'_, '_>,
        depth: usize,
        max_depth: usize,
        remaining_nodes: &mut usize,
    ) -> VortexResult<()> {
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
            other => match ScalarKind::of(other) {
                Some(kind) => self.scalars[kind as usize] += 1,
                None => self.others += 1,
            },
        }
        Ok(())
    }

    fn uniform_scalar(&self) -> Option<(ScalarKind, usize)> {
        if self.objects != 0 || self.others != 0 {
            return None;
        }
        let mut found = None;
        for (kind, count) in ScalarKind::ALL.into_iter().zip(self.scalars) {
            if count > 0 {
                if found.is_some() {
                    return None;
                }
                found = Some((kind, count));
            }
        }
        found
    }

    /// Appends the fields to shred under this path, each with the number of rows and inferred kind.
    fn collect(
        &self,
        path: &mut Vec<String>,
        min_rows: usize,
        fields: &mut Vec<(Vec<String>, usize, ScalarKind)>,
    ) {
        if !path.is_empty()
            && let Some((kind, rows)) = self.uniform_scalar()
            && rows >= min_rows
        {
            fields.push((path.clone(), rows, kind));
            return;
        }

        // Only descend into objects when no sampled row at this path holds a scalar or list;
        // otherwise shredding this path as a struct would force those non-object rows into the
        // residual and mark the chunk incomplete.
        let any_scalar = self.scalars.iter().any(|&c| c > 0);
        if !any_scalar && self.others == 0 && self.objects >= min_rows {
            for (name, field) in &self.fields {
                path.push(name.clone());
                field.collect(path, min_rows, fields);
                path.pop();
            }
        }
    }
}
