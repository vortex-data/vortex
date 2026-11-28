// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Infers a schema from a sample of Parquet Variant objects.

use std::collections::BTreeMap;

use parquet_variant::Variant as PqVariant;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VariantArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::FieldPath;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_arrow::ArrowExportOptions;
use vortex_error::VortexResult;
use vortex_functions::variant_shred::VariantShreddingPolicy;

use crate::ParquetVariant;
use crate::ParquetVariantArrayExt;
use crate::arrow::prepare_variant_for_export;

/// Shreds the object fields that a sample of the values has in common.
///
/// The schema is inferred from the first chunk of a stream. It shreds each object field that
/// holds a string in every sampled row that has it, and that enough sampled rows have. A field
/// that also holds values of other types is not shredded, and stays in the residual binary
/// value.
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
    /// Reads at most `rows` rows of the first chunk, spread evenly over it. The default is 1024.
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
    fn schema(
        &self,
        _column: &FieldPath,
        first: &VariantArray,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        self.infer_schema(first.as_array(), ctx)
    }
}

impl InferredShredding {
    /// Infers a shredding schema from sampled rows of an unshredded Parquet Variant array.
    pub fn infer_schema(
        &self,
        first: &ArrayRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<DType>> {
        let sample = if first.len() > self.max_sampled_rows {
            let step = first.len().div_ceil(self.max_sampled_rows);
            let indices = PrimitiveArray::from_iter((0..u64::try_from(first.len())?).step_by(step));
            first.take(indices.into_array())?
        } else {
            first.clone()
        };
        let storage = prepare_variant_for_export(sample, None, ctx)?;
        let variants = storage
            .as_::<ParquetVariant>()
            .to_arrow(&ArrowExportOptions::default(), ctx)?;

        let mut root = Node::default();
        let mut sampled = 0usize;
        for idx in 0..variants.len() {
            if variants.is_valid(idx) {
                sampled += 1;
                root.observe(&variants.try_value(idx)?, 0, self.max_depth)?;
            }
        }

        let percent = self.min_presence_percent;
        let min_rows = sampled / 100 * percent + (sampled % 100 * percent).div_ceil(100);
        let mut fields = Vec::new();
        root.collect(&mut Vec::new(), min_rows.max(1), &mut fields);

        // The fields in the most rows, and of those the ones that sort first.
        fields.sort_by(|(left_path, left), (right_path, right)| {
            right.cmp(left).then_with(|| left_path.cmp(right_path))
        });
        fields.truncate(self.max_fields);
        if fields.is_empty() {
            return Ok(None);
        }

        let mut shredded = Shredded::default();
        for (path, _) in fields {
            shredded.insert(&path);
        }
        Ok(Some(shredded.dtype()))
    }
}

/// The tree of the fields to shred, which becomes the schema.
#[derive(Default)]
struct Shredded {
    /// The fields of the object at this path. A path without fields is a string.
    fields: BTreeMap<String, Shredded>,
}

impl Shredded {
    fn insert(&mut self, path: &[String]) {
        if let Some((name, rest)) = path.split_first() {
            self.fields.entry(name.clone()).or_default().insert(rest);
        }
    }

    /// A field is only shredded if no sampled row holds an object at it, so a path with fields
    /// is never a string as well.
    fn dtype(&self) -> DType {
        if self.fields.is_empty() {
            return DType::Utf8(Nullability::Nullable);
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

/// What the sampled rows hold at one path.
#[derive(Default)]
struct Node {
    /// How many rows hold a string.
    strings: usize,
    /// How many rows hold a value of another type, objects included.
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
    ) -> VortexResult<()> {
        match variant {
            // A Variant null is in no typed column, and fits beside any.
            PqVariant::Null => {}
            PqVariant::String(_) | PqVariant::ShortString(_) => self.strings += 1,
            PqVariant::Object(object) => {
                self.others += 1;
                if depth < max_depth {
                    for field in object.iter_try() {
                        let (name, field) = field?;
                        self.fields.entry(name.to_owned()).or_default().observe(
                            &field,
                            depth + 1,
                            max_depth,
                        )?;
                    }
                }
            }
            _ => self.others += 1,
        }
        Ok(())
    }

    /// Appends the fields to shred under this path, each with the number of rows that have it.
    fn collect(
        &self,
        path: &mut Vec<String>,
        min_rows: usize,
        fields: &mut Vec<(Vec<String>, usize)>,
    ) {
        // A path that holds a string in every row that has it. The root is not a field.
        if !path.is_empty() && self.others == 0 && self.strings >= min_rows {
            fields.push((path.clone(), self.strings));
        }

        for (name, field) in &self.fields {
            path.push(name.clone());
            field.collect(path, min_rows, fields);
            path.pop();
        }
    }
}
