// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Mapping between Arrow schemas/arrays and Parquet leaf column descriptors.

use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef;
use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_schema::DataType;
use arrow_schema::FieldRef;
use arrow_schema::Schema;
use parquet::basic::Type as PhysicalType;
use parquet::schema::types::ColumnDescPtr;
use parquet::schema::types::ColumnPath;
use parquet::schema::types::SchemaDescriptor;

use crate::error::Result;
use crate::error::SteelmanError;

/// Metadata for a single Parquet leaf column aligned with its Arrow leaf type and parent field.
#[derive(Debug, Clone)]
pub(crate) struct LeafColumnMeta {
    /// Parquet leaf column descriptor.
    pub descriptor: ColumnDescPtr,
    /// Parquet column path (used as key in `WriterProperties`).
    pub column_path: ColumnPath,
    /// Parquet physical storage type.
    pub physical_type: PhysicalType,
    /// Leaf Arrow data type (unwrapped through containers, preserving `Dictionary` if present).
    pub arrow_type: DataType,
}

/// Top-level Arrow field span over the flattened Parquet leaf columns.
#[derive(Debug, Clone)]
pub(crate) struct TopLevelFieldPlan {
    /// Top-level Arrow field index.
    pub field_index: usize,
    /// Top-level Arrow field definition.
    pub field: FieldRef,
    /// Start leaf index (inclusive).
    pub leaf_start: usize,
    /// End leaf index (exclusive).
    pub leaf_end: usize,
}

/// Complete schema plan aligning an Arrow schema with its Parquet leaf descriptors.
#[derive(Debug, Clone)]
pub(crate) struct SchemaPlan {
    /// Leaf columns in Parquet schema order.
    pub leaves: Vec<LeafColumnMeta>,
    /// Top-level Arrow fields mapped to their leaf column ranges.
    pub top_level_fields: Vec<TopLevelFieldPlan>,
}

impl SchemaPlan {
    /// Align `arrow_schema` with `parquet_schema` in exact Parquet leaf order.
    pub(crate) fn try_new(
        arrow_schema: &Schema,
        parquet_schema: &SchemaDescriptor,
    ) -> Result<Self> {
        let descriptors = parquet_schema.columns();
        let mut leaves = Vec::with_capacity(descriptors.len());
        let mut top_level_fields = Vec::with_capacity(arrow_schema.fields().len());
        let mut cursor = 0usize;

        for (field_index, field) in arrow_schema.fields().iter().enumerate() {
            let leaf_start = cursor;
            collect_field_leaves(field.data_type(), descriptors, &mut cursor, &mut leaves)?;
            top_level_fields.push(TopLevelFieldPlan {
                field_index,
                field: Arc::clone(field),
                leaf_start,
                leaf_end: cursor,
            });
        }

        if cursor != descriptors.len() {
            return Err(SteelmanError::InvalidArgument(format!(
                "Arrow schema produced {cursor} leaf columns, but Parquet schema has {}",
                descriptors.len()
            )));
        }

        Ok(Self {
            leaves,
            top_level_fields,
        })
    }
}

fn collect_field_leaves(
    data_type: &DataType,
    descriptors: &[ColumnDescPtr],
    cursor: &mut usize,
    out: &mut Vec<LeafColumnMeta>,
) -> Result<()> {
    match data_type {
        DataType::Struct(fields) => {
            for child in fields {
                collect_field_leaves(child.data_type(), descriptors, cursor, out)?;
            }
        }
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child) => {
            collect_field_leaves(child.data_type(), descriptors, cursor, out)?;
        }
        DataType::Map(entries_field, _) => match entries_field.data_type() {
            DataType::Struct(fields) if fields.len() == 2 => {
                collect_field_leaves(fields[0].data_type(), descriptors, cursor, out)?;
                collect_field_leaves(fields[1].data_type(), descriptors, cursor, out)?;
            }
            other => {
                return Err(SteelmanError::InvalidArgument(format!(
                    "expected Map entries to be a 2-field Struct, found {other}"
                )));
            }
        },
        DataType::RunEndEncoded(_, value_field) => {
            collect_field_leaves(value_field.data_type(), descriptors, cursor, out)?;
        }
        _ => {
            let descriptor = descriptors.get(*cursor).ok_or_else(|| {
                SteelmanError::InvalidArgument(format!(
                    "Arrow schema exceeded Parquet leaf count ({})",
                    descriptors.len()
                ))
            })?;
            out.push(LeafColumnMeta {
                descriptor: Arc::clone(descriptor),
                column_path: descriptor.path().clone(),
                physical_type: descriptor.physical_type(),
                arrow_type: data_type.clone(),
            });
            *cursor += 1;
        }
    }
    Ok(())
}

/// Extract leaf [`ArrayRef`]s from a batch in exact Parquet leaf order for sampling.
///
/// For list/map containers, child value arrays are sliced to the span referenced by the
/// batch's offsets so sampling inspects only active values.
pub(crate) fn extract_leaf_arrays(batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
    let mut out = Vec::with_capacity(batch.num_columns());
    for column in batch.columns() {
        collect_leaf_arrays(column, &mut out)?;
    }
    Ok(out)
}

fn collect_leaf_arrays(array: &ArrayRef, out: &mut Vec<ArrayRef>) -> Result<()> {
    match array.data_type() {
        DataType::Struct(_) => {
            let struct_array = array.as_struct();
            for child in struct_array.columns() {
                collect_leaf_arrays(child, out)?;
            }
        }
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let sliced = slice_list_values(list.values(), list.value_offsets());
            collect_leaf_arrays(&sliced, out)?;
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let sliced = slice_large_list_values(list.values(), list.value_offsets());
            collect_leaf_arrays(&sliced, out)?;
        }
        DataType::FixedSizeList(_, size) => {
            let list = array.as_fixed_size_list();
            let elem_len = usize::try_from(*size).unwrap_or(0);
            let start = list
                .offset()
                .saturating_mul(elem_len)
                .min(list.values().len());
            let total = list
                .len()
                .saturating_mul(elem_len)
                .min(list.values().len().saturating_sub(start));
            let sliced = list.values().slice(start, total);
            collect_leaf_arrays(&sliced, out)?;
        }
        DataType::ListView(_) => {
            let list = array.as_list_view::<i32>();
            collect_leaf_arrays(list.values(), out)?;
        }
        DataType::LargeListView(_) => {
            let list = array.as_list_view::<i64>();
            collect_leaf_arrays(list.values(), out)?;
        }
        DataType::Map(..) => {
            let map = array.as_map();
            let entries = map.entries();
            let offsets = map.value_offsets();
            let start = offsets
                .first()
                .copied()
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0);
            let end = offsets
                .last()
                .copied()
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(start)
                .min(entries.len());
            let len = end.saturating_sub(start);
            let sliced_keys = entries.column(0).slice(start, len);
            let sliced_values = entries.column(1).slice(start, len);
            collect_leaf_arrays(&sliced_keys, out)?;
            collect_leaf_arrays(&sliced_values, out)?;
        }
        DataType::RunEndEncoded(..) => {
            // Materialize values array for sampling via the child values buffer.
            let data = array.to_data();
            let values_data = data.child_data().get(1).ok_or_else(|| {
                SteelmanError::InvalidArgument(
                    "RunEndEncoded array missing values child array".to_string(),
                )
            })?;
            let values_array = arrow_array::make_array(values_data.clone());
            collect_leaf_arrays(&values_array, out)?;
        }
        _ => out.push(Arc::clone(array)),
    }
    Ok(())
}

fn slice_list_values(values: &ArrayRef, offsets: &[i32]) -> ArrayRef {
    let start = offsets
        .first()
        .copied()
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    let end = offsets
        .last()
        .copied()
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(start)
        .min(values.len());
    values.slice(start, end.saturating_sub(start))
}

fn slice_large_list_values(values: &ArrayRef, offsets: &[i64]) -> ArrayRef {
    let start = offsets
        .first()
        .copied()
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0);
    let end = offsets
        .last()
        .copied()
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(start)
        .min(values.len());
    values.slice(start, end.saturating_sub(start))
}
