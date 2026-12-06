// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Column swizzling for improved range-read coalescing on object storage and local disks.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::RecordBatchOptions;
use arrow_schema::Schema;
use hashbrown::HashSet;
use rustc_hash::FxBuildHasher;

use crate::error::Result;
use crate::error::SteelmanError;
use crate::sort::SortColumnSpec;

type FxHashSet<T> = HashSet<T, FxBuildHasher>;

/// Compute the top-level column permutation that places `priority_cols` first (in the requested
/// order) followed by all remaining columns in their original relative order.
///
/// Rejects unknown or duplicate column names with [`SteelmanError::InvalidArgument`].
pub fn swizzle_permutation(schema: &Schema, priority_cols: &[String]) -> Result<Vec<usize>> {
    let num_cols = schema.fields().len();
    let mut seen = FxHashSet::with_capacity_and_hasher(priority_cols.len(), FxBuildHasher);
    let mut permutation = Vec::with_capacity(num_cols);

    for col_name in priority_cols {
        let col_idx = schema.index_of(col_name).map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "priority column '{col_name}' not found in schema"
            ))
        })?;
        if !seen.insert(col_idx) {
            return Err(SteelmanError::InvalidArgument(format!(
                "duplicate priority column '{col_name}'"
            )));
        }
        permutation.push(col_idx);
    }

    for col_idx in 0..num_cols {
        if !seen.contains(&col_idx) {
            permutation.push(col_idx);
        }
    }

    Ok(permutation)
}

/// Reorder `schema` fields and `batches` columns so `priority_cols` appear first, followed by all
/// remaining columns in their original relative order.
///
/// Preserves schema-level metadata and exact row counts (including for zero-row or zero-column
/// batches). Returns an error if any name in `priority_cols` is unknown or duplicated.
pub fn swizzle_columns(
    schema: &Schema,
    batches: &[RecordBatch],
    priority_cols: &[String],
) -> Result<(Arc<Schema>, Vec<RecordBatch>)> {
    let permutation = swizzle_permutation(schema, priority_cols)?;

    let is_identity = permutation
        .iter()
        .enumerate()
        .all(|(pos, &col_idx)| pos == col_idx);
    if is_identity {
        return Ok((Arc::new(schema.clone()), batches.to_vec()));
    }

    let reordered_fields: Vec<_> = permutation
        .iter()
        .map(|&col_idx| Arc::clone(&schema.fields()[col_idx]))
        .collect();
    let swizzled_schema = Arc::new(Schema::new_with_metadata(
        reordered_fields,
        schema.metadata().clone(),
    ));

    let mut swizzled_batches = Vec::with_capacity(batches.len());
    for batch in batches {
        if batch.num_columns() != schema.fields().len() {
            return Err(SteelmanError::InvalidArgument(format!(
                "batch has {} columns, expected {} to match schema",
                batch.num_columns(),
                schema.fields().len()
            )));
        }
        let reordered_cols: Vec<_> = permutation
            .iter()
            .map(|&col_idx| Arc::clone(batch.column(col_idx)))
            .collect();
        let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
        let reordered_batch = RecordBatch::try_new_with_options(
            Arc::clone(&swizzled_schema),
            reordered_cols,
            &options,
        )?;
        swizzled_batches.push(reordered_batch);
    }

    Ok((swizzled_schema, swizzled_batches))
}

/// Remap explicit [`SortColumnSpec`]s from `original_schema` coordinates into `swizzled_schema`
/// coordinates after [`swizzle_columns`].
pub fn remap_sort_specs_for_swizzle(
    original_schema: &Schema,
    swizzled_schema: &Schema,
    specs: &[SortColumnSpec],
) -> Result<Vec<SortColumnSpec>> {
    let mut remapped = Vec::with_capacity(specs.len());
    for spec in specs {
        let name = if !spec.column_name.is_empty() {
            spec.column_name.clone()
        } else {
            let field = original_schema
                .fields()
                .get(spec.column_index)
                .ok_or_else(|| {
                    SteelmanError::InvalidArgument(format!(
                        "sort column index {} out of bounds for schema with {} columns",
                        spec.column_index,
                        original_schema.fields().len()
                    ))
                })?;
            field.name().clone()
        };
        let new_index = swizzled_schema.index_of(&name).map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "sort column '{name}' not found in swizzled schema"
            ))
        })?;
        let mut updated = spec.clone();
        updated.column_name = name;
        updated.column_index = new_index;
        remapped.push(updated);
    }
    Ok(remapped)
}
