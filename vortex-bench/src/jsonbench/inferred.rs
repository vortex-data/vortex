// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Infer a shredding schema once per JSONBench file while leaving its Parquet input untouched.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_schema::DataType;
use arrow_schema::Field;
use futures::StreamExt;
use parquet_variant::Variant as PqVariant;
use parquet_variant_compute::VariantArray;
use parquet_variant_compute::shred_variant;
use vortex::array::IntoArray;
use vortex::array::VortexSessionExecute;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::array::builtins::ArrayBuiltins;
use vortex::dtype::DType;
use vortex::encodings::parquet_variant::ParquetVariant;
use vortex::error::VortexResult;
use vortex::layout::LayoutRef;
use vortex::layout::LayoutStrategy;
use vortex::layout::LayoutWriterContext;
use vortex::layout::segments::SegmentSinkRef;
use vortex::layout::sequence::SendableSequentialStream;
use vortex::layout::sequence::SequencePointer;
use vortex::layout::sequence::SequentialChunk;
use vortex::layout::sequence::SequentialStream;
use vortex::layout::sequence::SequentialStreamAdapter;
use vortex::layout::sequence::SequentialStreamExt;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_arrow::ExecuteArrowExt;

/// Adds typed columns to JSONBench's single Variant column before the layout writer sees it.
pub(crate) struct InferredWriter(pub(crate) Arc<dyn LayoutStrategy>);

#[async_trait::async_trait]
impl LayoutStrategy for InferredWriter {
    async fn write_stream(
        &self,
        ctx: LayoutWriterContext,
        sink: SegmentSinkRef,
        stream: SendableSequentialStream,
        eof: SequencePointer,
        session: &VortexSession,
    ) -> VortexResult<LayoutRef> {
        let dtype = stream.dtype().clone();
        let variant_cols: Vec<usize> = match &dtype {
            DType::Struct(fields, _) => fields
                .fields()
                .enumerate()
                .filter_map(|(i, f)| f.is_variant().then_some(i))
                .collect(),
            _ => Vec::new(),
        };
        if variant_cols.is_empty() {
            return self.0.write_stream(ctx, sink, stream, eof, session).await;
        }
        let writer_session = session.clone();
        let mut schemas: Vec<Option<Option<DataType>>> = vec![None; variant_cols.len()];
        let mapped = stream.map(move |item| {
            let (id, chunk, defined) = item?.into_parts();
            let mut exec = writer_session.create_execution_ctx();
            let table = chunk.execute::<StructArray>(&mut exec)?;
            let names = table.names().clone();
            let mut fields: Vec<vortex::array::ArrayRef> = (0..names.len())
                .map(|i| table.unmasked_field(i).clone())
                .collect();
            for (slot, &col_idx) in variant_cols.iter().enumerate() {
                let column = &fields[col_idx];
                let arrow = column.clone().execute_arrow(None, &mut exec)?;
                let variants = VariantArray::try_new(arrow.as_ref())?;
                if schemas[slot].is_none() && !variants.is_empty() {
                    schemas[slot] = Some(infer_schema(&variants)?);
                }
                if let Some(Some(schema)) = &schemas[slot] {
                    let shredded = shred_variant(&variants, schema)?;
                    let value =
                        ParquetVariant::from_arrow_variant(&shredded, &writer_session.arrow())?
                            .cast(column.dtype().clone())?;
                    fields[col_idx] = value;
                }
            }
            let len = table.len();
            let validity = table.validity()?.clone();
            let table = StructArray::try_new(names, fields, len, validity)?;
            SequentialChunk::try_new(id, table.into_array(), defined)
        });
        self.0
            .write_stream(
                ctx,
                sink,
                SequentialStreamAdapter::new(dtype, mapped).sendable(),
                eof,
                session,
            )
            .await
    }
}

fn infer_schema(variants: &VariantArray) -> VortexResult<Option<DataType>> {
    let len = variants.len();
    let step = len.div_ceil(1024).max(1);
    let mut root = Node::default();
    let mut sampled = 0usize;
    for idx in (0..len).step_by(step) {
        if variants.is_valid(idx) {
            sampled += 1;
            root.observe(&variants.try_value(idx)?, 0, 4);
        }
    }

    let min_rows = sampled.div_ceil(10).max(1);
    let mut fields = Vec::new();
    root.collect(&mut Vec::new(), min_rows, &mut fields);

    // The fields in the most rows, and of those the ones that sort first.
    fields.sort_by(|(left_path, left, _), (right_path, right, _)| {
        right.cmp(left).then_with(|| left_path.cmp(right_path))
    });
    fields.truncate(128);
    if fields.is_empty() {
        return Ok(None);
    }

    let mut shredded = Shredded::default();
    for (path, _, kind) in fields {
        shredded.insert(&path, kind);
    }
    Ok(Some(shredded.dtype()))
}

/// The types of value that a field is shredded into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Utf8,
    Bool,
    Integer,
    Double,
}

impl Kind {
    const ALL: [Self; 4] = [Self::Utf8, Self::Bool, Self::Integer, Self::Double];

    fn of(variant: &PqVariant<'_, '_>) -> Option<Self> {
        Some(match variant {
            PqVariant::String(_) | PqVariant::ShortString(_) => Self::Utf8,
            PqVariant::BooleanTrue | PqVariant::BooleanFalse => Self::Bool,
            PqVariant::Int8(_)
            | PqVariant::Int16(_)
            | PqVariant::Int32(_)
            | PqVariant::Int64(_) => Self::Integer,
            PqVariant::Double(_) => Self::Double,
            _ => return None,
        })
    }

    fn dtype(self) -> DataType {
        match self {
            Self::Utf8 => DataType::Utf8,
            Self::Bool => DataType::Boolean,
            Self::Integer => DataType::Int64,
            Self::Double => DataType::Float64,
        }
    }
}

/// The tree of the fields to shred, which becomes the schema.
#[derive(Default)]
struct Shredded {
    /// The type of the values at this path, if it is a field to shred.
    kind: Option<Kind>,
    /// The fields of the object at this path.
    fields: BTreeMap<String, Shredded>,
}

impl Shredded {
    fn insert(&mut self, path: &[String], kind: Kind) {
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
    /// never has a type as well.
    fn dtype(&self) -> DataType {
        if let Some(kind) = self.kind {
            return kind.dtype();
        }
        DataType::Struct(
            self.fields
                .iter()
                .map(|(name, child)| Field::new(name, child.dtype(), true))
                .collect(),
        )
    }
}

/// What the sampled rows hold at one path.
#[derive(Default)]
struct Node {
    /// How many rows hold a value of each [`Kind`], in the order of [`Kind::ALL`].
    kinds: [usize; Kind::ALL.len()],
    /// How many rows hold a value of another type, objects included.
    others: usize,
    /// The fields of the objects at this path.
    fields: BTreeMap<String, Node>,
}

impl Node {
    fn observe(&mut self, variant: &PqVariant<'_, '_>, depth: usize, max_depth: usize) {
        match variant {
            // A Variant null is in no typed column, and fits beside any.
            PqVariant::Null => {}
            PqVariant::Object(object) => {
                self.others += 1;
                if depth < max_depth {
                    for (name, field) in object.iter() {
                        self.fields.entry(name.to_owned()).or_default().observe(
                            &field,
                            depth + 1,
                            max_depth,
                        );
                    }
                }
            }
            other => match Kind::of(other) {
                Some(kind) => self.kinds[kind as usize] += 1,
                None => self.others += 1,
            },
        }
    }

    /// The type of the values at this path, if every row that has a value holds one of it.
    fn kind(&self) -> Option<(Kind, usize)> {
        if self.others != 0 {
            return None;
        }
        let mut found = None;
        for (kind, rows) in Kind::ALL.into_iter().zip(self.kinds) {
            if rows > 0 {
                if found.is_some() {
                    return None;
                }
                found = Some((kind, rows));
            }
        }
        found
    }

    /// Appends the fields to shred under this path, each with the number of rows that have it
    /// and the type of its values.
    fn collect(
        &self,
        path: &mut Vec<String>,
        min_rows: usize,
        fields: &mut Vec<(Vec<String>, usize, Kind)>,
    ) {
        // The root is not a field.
        if !path.is_empty()
            && let Some((kind, rows)) = self.kind()
            && rows >= min_rows
        {
            fields.push((path.clone(), rows, kind));
        }

        for (name, field) in &self.fields {
            path.push(name.clone());
            field.collect(path, min_rows, fields);
            path.pop();
        }
    }
}
