// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Multi-dimensional space-filling curve clustering (Morton Z-order and Hilbert), explicit
//! lexicographic sorting, and automatic Parquet [`SortingColumn`] detection.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::ArrayRef;
use arrow_array::PrimitiveArray;
use arrow_array::RecordBatch;
use arrow_array::UInt32Array;
use arrow_array::cast::AsArray;
use arrow_array::types::ArrowDictionaryKeyType;
use arrow_array::types::ArrowPrimitiveType;
use arrow_array::types::Date32Type;
use arrow_array::types::Date64Type;
use arrow_array::types::Decimal32Type;
use arrow_array::types::Decimal64Type;
use arrow_array::types::Decimal128Type;
use arrow_array::types::DurationMicrosecondType;
use arrow_array::types::DurationMillisecondType;
use arrow_array::types::DurationNanosecondType;
use arrow_array::types::DurationSecondType;
use arrow_array::types::Float16Type;
use arrow_array::types::Float32Type;
use arrow_array::types::Float64Type;
use arrow_array::types::Int8Type;
use arrow_array::types::Int16Type;
use arrow_array::types::Int32Type;
use arrow_array::types::Int64Type;
use arrow_array::types::Time32MillisecondType;
use arrow_array::types::Time32SecondType;
use arrow_array::types::Time64MicrosecondType;
use arrow_array::types::Time64NanosecondType;
use arrow_array::types::TimestampMicrosecondType;
use arrow_array::types::TimestampMillisecondType;
use arrow_array::types::TimestampNanosecondType;
use arrow_array::types::TimestampSecondType;
use arrow_array::types::UInt8Type;
use arrow_array::types::UInt16Type;
use arrow_array::types::UInt32Type;
use arrow_array::types::UInt64Type;
use arrow_ord::sort::SortColumn;
use arrow_ord::sort::lexsort_to_indices;
use arrow_ord::sort::sort_to_indices;
use arrow_schema::DataType;
use arrow_schema::Schema;
use arrow_schema::SortOptions;
use arrow_schema::TimeUnit;
use arrow_select::concat::concat_batches;
use arrow_select::take::take_record_batch;
use hashbrown::HashSet;
use parquet::file::metadata::SortingColumn;
use rustc_hash::FxBuildHasher;

use crate::error::Result;
use crate::error::SteelmanError;
use crate::sort::SortColumnSpec;

/// Maximum number of clustering columns supported by [`cluster_batches_zorder`] and
/// [`cluster_batches_hilbert`].
pub const MAX_CLUSTER_COLUMNS: usize = 8;

/// Maximum number of columns emitted by opportunistic [`detect_sorting_columns`].
const MAX_DETECTED_SORTING_COLUMNS: usize = 4;

/// Maximum number of leading single-leaf columns probed by opportunistic [`detect_sorting_columns`]
/// so wide tables (e.g. 1,000+ columns) incur near-zero overhead during `RowOrder::Preserve`.
const MAX_LEADING_PROBE_COLUMNS: usize = 8;

/// Maximum number of candidate tie-breaker columns probed after a primary sorted column is found.
const MAX_TIE_BREAKER_PROBE_COLUMNS: usize = 8;

/// Number of evenly-spaced sample points used to construct piecewise-linear quantile coordinates.
const QUANTILE_SAMPLE_SIZE: usize = 512;

/// Upper bound of non-null normalized coordinates; `u64::MAX` is reserved exclusively for NULLs.
const MAX_NON_NULL_COORD: u64 = u64::MAX - 1;

/// Float coordinate layout preserving `-Inf < finite < +Inf < NaN < NULL`.
const FLOAT_NEG_INF_COORD: u64 = 0;
const FLOAT_FINITE_MIN_COORD: u64 = 1;
const FLOAT_FINITE_MAX_COORD: u64 = u64::MAX - 3;
const FLOAT_POS_INF_COORD: u64 = u64::MAX - 2;
const FLOAT_NAN_COORD: u64 = u64::MAX - 1;

type FxHashSet<T> = HashSet<T, FxBuildHasher>;

/// Resolve a [`SortColumnSpec`] to its zero-based top-level field index in `schema`.
///
/// Matches by `column_name` when non-empty (ensuring resilience across column swizzling),
/// falling back to `column_index` only when `column_name` is empty.
pub(crate) fn resolve_sort_column_index(schema: &Schema, spec: &SortColumnSpec) -> Result<usize> {
    if !spec.column_name.is_empty() {
        schema.index_of(&spec.column_name).map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "sort column '{}' not found in schema",
                spec.column_name
            ))
        })
    } else if spec.column_index < schema.fields().len() {
        Ok(spec.column_index)
    } else {
        Err(SteelmanError::InvalidArgument(format!(
            "sort column index {} out of bounds for schema with {} columns",
            spec.column_index,
            schema.fields().len()
        )))
    }
}

/// Sort `batches` lexicographically by `specs` using Arrow's `lexsort_to_indices` and
/// `take_record_batch`.
///
/// Validates all column specifications even for empty or single-row inputs.
pub fn sort_batches_lex(
    batches: &[RecordBatch],
    specs: &[SortColumnSpec],
) -> Result<Vec<RecordBatch>> {
    let Some(schema) = batches.first().map(RecordBatch::schema) else {
        return Ok(Vec::new());
    };
    if specs.is_empty() {
        return Ok(batches.to_vec());
    }

    let resolved_indices: Vec<usize> = specs
        .iter()
        .map(|spec| resolve_sort_column_index(&schema, spec))
        .collect::<Result<_>>()?;

    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows <= 1 {
        return Ok(batches.to_vec());
    }

    let combined = combine_batches(&schema, batches)?;
    let sort_columns: Vec<SortColumn> = specs
        .iter()
        .zip(resolved_indices)
        .map(|(spec, col_idx)| SortColumn {
            values: Arc::clone(combined.column(col_idx)),
            options: Some(SortOptions {
                descending: spec.descending,
                nulls_first: spec.nulls_first,
            }),
        })
        .collect();

    let indices = lexsort_to_indices(&sort_columns, None)?;
    let sorted = take_record_batch(&combined, &indices)?;
    Ok(vec![sorted])
}

/// Reorder rows in `batches` along a Morton Z-order space-filling curve over `columns` (`1..=8`).
///
/// Each clustering column is normalized into order-preserving `u64` coordinates (using
/// piecewise-linear quantile mapping for numerics/temporals and prefix or dense rank quantization
/// for strings/binary) before bit-interleaving into a `u128` Morton key.
pub fn cluster_batches_zorder(
    batches: &[RecordBatch],
    columns: &[String],
) -> Result<Vec<RecordBatch>> {
    cluster_batches_sfc(batches, columns, SpaceFillingCurve::ZOrder)
}

/// Reorder rows in `batches` along a multi-dimensional Hilbert space-filling curve over `columns`
/// (`1..=8`) using Skilling's algorithm.
///
/// Preserves multi-dimensional spatial locality without Z-order's diagonal discontinuities,
/// yielding tighter row-group and page min-max zone maps for multi-column range predicates.
pub fn cluster_batches_hilbert(
    batches: &[RecordBatch],
    columns: &[String],
) -> Result<Vec<RecordBatch>> {
    cluster_batches_sfc(batches, columns, SpaceFillingCurve::Hilbert)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpaceFillingCurve {
    ZOrder,
    Hilbert,
}

fn cluster_batches_sfc(
    batches: &[RecordBatch],
    columns: &[String],
    curve: SpaceFillingCurve,
) -> Result<Vec<RecordBatch>> {
    validate_cluster_column_count(columns.len())?;

    let Some(schema) = batches.first().map(RecordBatch::schema) else {
        return Ok(Vec::new());
    };
    let col_indices = resolve_unique_cluster_columns(&schema, columns)?;

    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows <= 1 {
        return Ok(batches.to_vec());
    }

    let combined = combine_batches(&schema, batches)?;
    let num_rows = combined.num_rows();
    let dims = col_indices.len();
    let bits_per_dim = bits_per_dimension(dims);
    let shift = 64 - bits_per_dim;

    let mut dim_coords = Vec::with_capacity(dims);
    for (col_name, col_idx) in columns.iter().zip(col_indices) {
        let coords = array_to_normalized_u64(combined.column(col_idx), col_name)?;
        dim_coords.push(coords);
    }

    let mut keyed_rows: Vec<(u128, u32)> = Vec::with_capacity(num_rows);
    let mut point = [0u64; MAX_CLUSTER_COLUMNS];
    for row_idx in 0..num_rows {
        for (dim, coords) in dim_coords.iter().enumerate() {
            point[dim] = coords[row_idx] >> shift;
        }
        let code = match curve {
            SpaceFillingCurve::ZOrder => morton_encode_grid_unchecked(&point[..dims], bits_per_dim),
            SpaceFillingCurve::Hilbert => {
                hilbert_encode_grid_unchecked(&point[..dims], bits_per_dim)
            }
        };
        let row_u32 = u32::try_from(row_idx).map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "row count {num_rows} exceeds u32::MAX take index limit"
            ))
        })?;
        keyed_rows.push((code, row_u32));
    }

    keyed_rows.sort_unstable();
    let indices = UInt32Array::from_iter_values(keyed_rows.into_iter().map(|(_, row)| row));
    let clustered = take_record_batch(&combined, &indices)?;
    Ok(vec![clustered])
}

/// Number of bits allocated per dimension inside a `u128` space-filling curve index.
pub fn bits_per_dimension(dims: usize) -> u32 {
    if dims == 0 {
        return 0;
    }
    let per_dim = (128 / dims).min(64);
    u32::try_from(per_dim).unwrap_or(64)
}

/// Interleave `1..=8` normalized `u64` coordinates (using the top `bits_per_dimension(dims)` bits
/// of each coordinate) into a `u128` Morton Z-order index.
pub fn morton_encode(coords: &[u64]) -> Result<u128> {
    validate_cluster_column_count(coords.len())?;
    let dims = coords.len();
    let bits_per_dim = bits_per_dimension(dims);
    let shift = 64 - bits_per_dim;
    let mut quantized = [0u64; MAX_CLUSTER_COLUMNS];
    for (dim, &value) in coords.iter().enumerate() {
        quantized[dim] = value >> shift;
    }
    Ok(morton_encode_grid_unchecked(
        &quantized[..dims],
        bits_per_dim,
    ))
}

/// Interleave `1..=8` grid coordinates (each in `0..(1 << bits_per_dim)`) into a `u128` Morton
/// Z-order index.
pub fn morton_encode_grid(coords: &[u64], bits_per_dim: u32) -> Result<u128> {
    validate_grid_params(coords.len(), bits_per_dim)?;
    validate_grid_coords(coords, bits_per_dim)?;
    Ok(morton_encode_grid_unchecked(coords, bits_per_dim))
}

/// Inverse of [`morton_encode_grid`]: decode a `u128` Morton Z-order index back into `dims` grid
/// coordinates of `bits_per_dim` bits each.
pub fn morton_decode_grid(index: u128, dims: usize, bits_per_dim: u32) -> Result<Vec<u64>> {
    validate_grid_params(dims, bits_per_dim)?;
    Ok(deinterleave_bits(index, dims, bits_per_dim))
}

/// Map `1..=8` normalized `u64` coordinates (using the top `bits_per_dimension(dims)` bits of
/// each coordinate) to a `u128` Hilbert curve index via Skilling's algorithm.
pub fn hilbert_encode(coords: &[u64]) -> Result<u128> {
    validate_cluster_column_count(coords.len())?;
    let dims = coords.len();
    let bits_per_dim = bits_per_dimension(dims);
    let shift = 64 - bits_per_dim;
    let mut quantized = [0u64; MAX_CLUSTER_COLUMNS];
    for (dim, &value) in coords.iter().enumerate() {
        quantized[dim] = value >> shift;
    }
    Ok(hilbert_encode_grid_unchecked(
        &quantized[..dims],
        bits_per_dim,
    ))
}

/// Map `1..=8` grid coordinates (each in `0..(1 << bits_per_dim)`) to a `u128` Hilbert curve
/// index via Skilling's algorithm.
pub fn hilbert_encode_grid(coords: &[u64], bits_per_dim: u32) -> Result<u128> {
    validate_grid_params(coords.len(), bits_per_dim)?;
    validate_grid_coords(coords, bits_per_dim)?;
    Ok(hilbert_encode_grid_unchecked(coords, bits_per_dim))
}

/// Inverse of [`hilbert_encode_grid`]: decode a `u128` Hilbert index back into `dims` grid
/// coordinates of `bits_per_dim` bits each via Skilling's `TransposetoAxes`.
pub fn hilbert_decode_grid(index: u128, dims: usize, bits_per_dim: u32) -> Result<Vec<u64>> {
    validate_grid_params(dims, bits_per_dim)?;
    if dims == 1 {
        let mask = coord_mask(bits_per_dim);
        let coord = u64::try_from(index & u128::from(mask)).unwrap_or(0);
        return Ok(vec![coord]);
    }

    let mut axes = deinterleave_bits(index, dims, bits_per_dim);
    transpose_to_axes(&mut axes, bits_per_dim);
    Ok(axes)
}

fn morton_encode_grid_unchecked(coords: &[u64], bits_per_dim: u32) -> u128 {
    match coords.len() {
        1 => u128::from(coords[0]),
        2 => (spread_bits_u64_to_u128(coords[0]) << 1) | spread_bits_u64_to_u128(coords[1]),
        _ => interleave_bits(coords, bits_per_dim),
    }
}

fn hilbert_encode_grid_unchecked(coords: &[u64], bits_per_dim: u32) -> u128 {
    let dims = coords.len();
    if dims == 1 {
        return u128::from(coords[0]);
    }
    let mut transposed = [0u64; MAX_CLUSTER_COLUMNS];
    transposed[..dims].copy_from_slice(coords);
    axes_to_transpose(&mut transposed[..dims], bits_per_dim);
    morton_encode_grid_unchecked(&transposed[..dims], bits_per_dim)
}

/// Skilling's `AxestoTranspose`: transforms `b`-bit coordinates in-place into the transposed
/// Hilbert index representation.
fn axes_to_transpose(coords: &mut [u64], bits_per_dim: u32) {
    let dims = coords.len();
    // Inverse undo rotations/reflections from MSB down to bit 1.
    for shift in (1..bits_per_dim).rev() {
        let bit_mask = 1u64 << shift;
        let low_mask = bit_mask - 1;
        for dim in 0..dims {
            if (coords[dim] & bit_mask) != 0 {
                coords[0] ^= low_mask;
            } else {
                let exchange = (coords[0] ^ coords[dim]) & low_mask;
                coords[0] ^= exchange;
                coords[dim] ^= exchange;
            }
        }
    }

    // Gray encode across dimensions and propagate carries across bit planes.
    for dim in 1..dims {
        coords[dim] ^= coords[dim - 1];
    }
    let mut gray_carry = 0u64;
    for shift in (1..bits_per_dim).rev() {
        let bit_mask = 1u64 << shift;
        if (coords[dims - 1] & bit_mask) != 0 {
            gray_carry ^= bit_mask - 1;
        }
    }
    for coord in coords.iter_mut() {
        *coord ^= gray_carry;
    }
}

/// Skilling's `TransposetoAxes`: exact inverse of [`axes_to_transpose`].
fn transpose_to_axes(coords: &mut [u64], bits_per_dim: u32) {
    let dims = coords.len();
    // Gray decode by H ^ (H >> 1) across transposed bit planes.
    let carry = coords[dims - 1] >> 1;
    for dim in (1..dims).rev() {
        coords[dim] ^= coords[dim - 1];
    }
    coords[0] ^= carry;

    // Undo excess rotations/reflections from bit 1 up to MSB.
    for shift in 1..bits_per_dim {
        let bit_mask = 1u64 << shift;
        let low_mask = bit_mask - 1;
        for dim in (0..dims).rev() {
            if (coords[dim] & bit_mask) != 0 {
                coords[0] ^= low_mask;
            } else {
                let exchange = (coords[0] ^ coords[dim]) & low_mask;
                coords[0] ^= exchange;
                coords[dim] ^= exchange;
            }
        }
    }
}

/// Spread the 64 bits of `value` into the even bit positions `0, 2, 4, ..., 126` of a `u128`.
fn spread_bits_u64_to_u128(value: u64) -> u128 {
    let mut wide = u128::from(value);
    wide = (wide | (wide << 32)) & 0x0000_0000_FFFF_FFFF_0000_0000_FFFF_FFFF;
    wide = (wide | (wide << 16)) & 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF;
    wide = (wide | (wide << 8)) & 0x00FF_00FF_00FF_00FF_00FF_00FF_00FF_00FF;
    wide = (wide | (wide << 4)) & 0x0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F_0F0F;
    wide = (wide | (wide << 2)) & 0x3333_3333_3333_3333_3333_3333_3333_3333;
    wide = (wide | (wide << 1)) & 0x5555_5555_5555_5555_5555_5555_5555_5555;
    wide
}

fn interleave_bits(coords: &[u64], bits_per_dim: u32) -> u128 {
    let mut code = 0u128;
    for bit in (0..bits_per_dim).rev() {
        for &coord in coords {
            code = (code << 1) | u128::from((coord >> bit) & 1);
        }
    }
    code
}

fn deinterleave_bits(index: u128, dims: usize, bits_per_dim: u32) -> Vec<u64> {
    let mut coords = vec![0u64; dims];
    let total_bits = usize::try_from(bits_per_dim).unwrap_or(0) * dims;
    for bit in 0..bits_per_dim {
        let bit_from_msb = usize::try_from(bits_per_dim - 1 - bit).unwrap_or(0);
        for (dim, coord) in coords.iter_mut().enumerate() {
            let pos = total_bits - 1 - (bit_from_msb * dims + dim);
            let extracted = u64::from(((index >> pos) & 1) != 0);
            *coord |= extracted << bit;
        }
    }
    coords
}

fn coord_mask(bits_per_dim: u32) -> u64 {
    if bits_per_dim >= 64 {
        u64::MAX
    } else {
        (1u64 << bits_per_dim) - 1
    }
}

fn validate_cluster_column_count(dims: usize) -> Result<()> {
    if dims == 0 || dims > MAX_CLUSTER_COLUMNS {
        return Err(SteelmanError::InvalidArgument(format!(
            "clustering requires 1..={MAX_CLUSTER_COLUMNS} columns, got {dims}"
        )));
    }
    Ok(())
}

fn validate_grid_params(dims: usize, bits_per_dim: u32) -> Result<()> {
    validate_cluster_column_count(dims)?;
    let max_bits = bits_per_dimension(dims);
    if bits_per_dim == 0 || bits_per_dim > max_bits {
        return Err(SteelmanError::InvalidArgument(format!(
            "bits_per_dim must be in 1..={max_bits} for {dims} dimensions, got {bits_per_dim}"
        )));
    }
    Ok(())
}

fn validate_grid_coords(coords: &[u64], bits_per_dim: u32) -> Result<()> {
    let mask = coord_mask(bits_per_dim);
    for (dim, &coord) in coords.iter().enumerate() {
        if coord > mask {
            return Err(SteelmanError::InvalidArgument(format!(
                "coordinate {coord} in dimension {dim} exceeds {bits_per_dim}-bit maximum {mask}"
            )));
        }
    }
    Ok(())
}

fn resolve_unique_cluster_columns(schema: &Schema, columns: &[String]) -> Result<Vec<usize>> {
    let mut seen = FxHashSet::with_capacity_and_hasher(columns.len(), FxBuildHasher);
    let mut indices = Vec::with_capacity(columns.len());
    for name in columns {
        let col_idx = schema.index_of(name).map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "clustering column '{name}' not found in schema"
            ))
        })?;
        if !seen.insert(col_idx) {
            return Err(SteelmanError::InvalidArgument(format!(
                "duplicate clustering column '{name}'"
            )));
        }
        indices.push(col_idx);
    }
    Ok(indices)
}

fn combine_batches(schema: &Arc<Schema>, batches: &[RecordBatch]) -> Result<RecordBatch> {
    if batches.len() == 1 {
        Ok(batches[0].clone())
    } else {
        Ok(concat_batches(schema, batches)?)
    }
}

/// Normalize an Arrow column into order-preserving `u64` coordinates in `[0, MAX_NON_NULL_COORD]`
/// with `NULL` mapped to `u64::MAX`.
pub(crate) fn array_to_normalized_u64(array: &ArrayRef, col_name: &str) -> Result<Vec<u64>> {
    match array.data_type() {
        DataType::Boolean => Ok(normalize_boolean(array)),
        DataType::Int8 => Ok(normalize_signed_primitive::<Int8Type>(array)),
        DataType::Int16 => Ok(normalize_signed_primitive::<Int16Type>(array)),
        DataType::Int32 => Ok(normalize_signed_primitive::<Int32Type>(array)),
        DataType::Int64 => Ok(normalize_signed_primitive::<Int64Type>(array)),
        DataType::UInt8 => Ok(normalize_unsigned_primitive::<UInt8Type>(array)),
        DataType::UInt16 => Ok(normalize_unsigned_primitive::<UInt16Type>(array)),
        DataType::UInt32 => Ok(normalize_unsigned_primitive::<UInt32Type>(array)),
        DataType::UInt64 => Ok(normalize_unsigned_primitive::<UInt64Type>(array)),
        DataType::Date32 => Ok(normalize_signed_primitive::<Date32Type>(array)),
        DataType::Date64 => Ok(normalize_signed_primitive::<Date64Type>(array)),
        DataType::Time32(TimeUnit::Second) => {
            Ok(normalize_signed_primitive::<Time32SecondType>(array))
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            Ok(normalize_signed_primitive::<Time32MillisecondType>(array))
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            Ok(normalize_signed_primitive::<Time64MicrosecondType>(array))
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            Ok(normalize_signed_primitive::<Time64NanosecondType>(array))
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            Ok(normalize_signed_primitive::<TimestampSecondType>(array))
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => Ok(normalize_signed_primitive::<
            TimestampMillisecondType,
        >(array)),
        DataType::Timestamp(TimeUnit::Microsecond, _) => Ok(normalize_signed_primitive::<
            TimestampMicrosecondType,
        >(array)),
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            Ok(normalize_signed_primitive::<TimestampNanosecondType>(array))
        }
        DataType::Duration(TimeUnit::Second) => {
            Ok(normalize_signed_primitive::<DurationSecondType>(array))
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            Ok(normalize_signed_primitive::<DurationMillisecondType>(array))
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            Ok(normalize_signed_primitive::<DurationMicrosecondType>(array))
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            Ok(normalize_signed_primitive::<DurationNanosecondType>(array))
        }
        DataType::Decimal32(..) => Ok(normalize_signed_primitive::<Decimal32Type>(array)),
        DataType::Decimal64(..) => Ok(normalize_signed_primitive::<Decimal64Type>(array)),
        DataType::Decimal128(..) => Ok(normalize_decimal128(array)),
        DataType::Float16 => Ok(normalize_float16(array)),
        DataType::Float32 => Ok(normalize_float32(array)),
        DataType::Float64 => Ok(normalize_float64(array)),
        DataType::Utf8 => {
            let arr = array.as_string::<i32>();
            normalize_bytes(array, |row| arr.value(row).as_bytes())
        }
        DataType::LargeUtf8 => {
            let arr = array.as_string::<i64>();
            normalize_bytes(array, |row| arr.value(row).as_bytes())
        }
        DataType::Utf8View => {
            let arr = array.as_string_view();
            normalize_bytes(array, |row| arr.value(row).as_bytes())
        }
        DataType::Binary => {
            let arr = array.as_binary::<i32>();
            normalize_bytes(array, |row| arr.value(row))
        }
        DataType::LargeBinary => {
            let arr = array.as_binary::<i64>();
            normalize_bytes(array, |row| arr.value(row))
        }
        DataType::BinaryView => {
            let arr = array.as_binary_view();
            normalize_bytes(array, |row| arr.value(row))
        }
        DataType::FixedSizeBinary(_) => {
            let arr = array.as_fixed_size_binary();
            normalize_bytes(array, |row| arr.value(row))
        }
        DataType::Decimal256(..) => normalize_via_dense_rank_sort(array),
        DataType::Dictionary(key_type, _) => normalize_dictionary(array, key_type, col_name),
        other => Err(SteelmanError::InvalidArgument(format!(
            "column '{col_name}' has type {other} which is not supported for space-filling curve clustering"
        ))),
    }
}

fn normalize_boolean(array: &ArrayRef) -> Vec<u64> {
    let bools = array.as_boolean();
    (0..bools.len())
        .map(|row| {
            if bools.is_null(row) {
                u64::MAX
            } else if bools.value(row) {
                MAX_NON_NULL_COORD
            } else {
                0
            }
        })
        .collect()
}

fn normalize_signed_primitive<T>(array: &ArrayRef) -> Vec<u64>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i64> + Copy,
{
    let prim: &PrimitiveArray<T> = array.as_primitive::<T>();
    let values = prim.values();
    let len = prim.len();
    let mut raw = Vec::with_capacity(len);
    for row in 0..len {
        if prim.is_null(row) {
            raw.push(None);
        } else {
            let signed: i64 = values[row].into();
            raw.push(Some(signed.cast_unsigned() ^ (1u64 << 63)));
        }
    }
    quantile_normalize_u64(&raw, 0, MAX_NON_NULL_COORD)
}

fn normalize_unsigned_primitive<T>(array: &ArrayRef) -> Vec<u64>
where
    T: ArrowPrimitiveType,
    T::Native: Into<u64> + Copy,
{
    let prim: &PrimitiveArray<T> = array.as_primitive::<T>();
    let values = prim.values();
    let len = prim.len();
    let mut raw = Vec::with_capacity(len);
    for row in 0..len {
        if prim.is_null(row) {
            raw.push(None);
        } else {
            raw.push(Some(values[row].into()));
        }
    }
    quantile_normalize_u64(&raw, 0, MAX_NON_NULL_COORD)
}

fn normalize_decimal128(array: &ArrayRef) -> Vec<u64> {
    let prim = array.as_primitive::<Decimal128Type>();
    let values = prim.values();
    let len = prim.len();
    let mut raw = Vec::with_capacity(len);
    for row in 0..len {
        if prim.is_null(row) {
            raw.push(None);
        } else {
            raw.push(Some(values[row].cast_unsigned() ^ (1u128 << 127)));
        }
    }
    quantile_normalize_u128(&raw, 0, MAX_NON_NULL_COORD)
}

/// IEEE-754 total-order mapping for finite `f32` values into strictly ordered `u64`.
fn finite_f32_to_ordered_u64(value: f32) -> u64 {
    let bits = value.to_bits();
    let ordered = if (bits & (1u32 << 31)) != 0 {
        !bits
    } else {
        bits ^ (1u32 << 31)
    };
    u64::from(ordered)
}

/// IEEE-754 total-order mapping for finite `f64` values into strictly ordered `u64`.
fn finite_f64_to_ordered_u64(value: f64) -> u64 {
    let bits = value.to_bits();
    if (bits & (1u64 << 63)) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    }
}

fn normalize_float16(array: &ArrayRef) -> Vec<u64> {
    let prim = array.as_primitive::<Float16Type>();
    normalize_float_iter(prim.len(), |row| {
        if prim.is_null(row) {
            FloatSlot::Null
        } else {
            classify_f32(prim.value(row).to_f32())
        }
    })
}

fn normalize_float32(array: &ArrayRef) -> Vec<u64> {
    let prim = array.as_primitive::<Float32Type>();
    let values = prim.values();
    normalize_float_iter(prim.len(), |row| {
        if prim.is_null(row) {
            FloatSlot::Null
        } else {
            classify_f32(values[row])
        }
    })
}

fn normalize_float64(array: &ArrayRef) -> Vec<u64> {
    let prim = array.as_primitive::<Float64Type>();
    let values = prim.values();
    normalize_float_iter(prim.len(), |row| {
        if prim.is_null(row) {
            FloatSlot::Null
        } else {
            classify_f64(values[row])
        }
    })
}

#[derive(Debug, Clone, Copy)]
enum FloatSlot {
    Null,
    NegInf,
    Finite(u64),
    PosInf,
    Nan,
}

fn classify_f32(value: f32) -> FloatSlot {
    if value.is_nan() {
        FloatSlot::Nan
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            FloatSlot::NegInf
        } else {
            FloatSlot::PosInf
        }
    } else {
        FloatSlot::Finite(finite_f32_to_ordered_u64(value))
    }
}

fn classify_f64(value: f64) -> FloatSlot {
    if value.is_nan() {
        FloatSlot::Nan
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            FloatSlot::NegInf
        } else {
            FloatSlot::PosInf
        }
    } else {
        FloatSlot::Finite(finite_f64_to_ordered_u64(value))
    }
}

fn normalize_float_iter(len: usize, classify: impl Fn(usize) -> FloatSlot) -> Vec<u64> {
    let mut slots = Vec::with_capacity(len);
    let mut finite_raw = Vec::with_capacity(len);
    for row in 0..len {
        let slot = classify(row);
        if let FloatSlot::Finite(ordered) = slot {
            finite_raw.push(Some(ordered));
        } else {
            finite_raw.push(None);
        }
        slots.push(slot);
    }

    let normalized_finite =
        quantile_normalize_u64(&finite_raw, FLOAT_FINITE_MIN_COORD, FLOAT_FINITE_MAX_COORD);
    slots
        .into_iter()
        .enumerate()
        .map(|(row, slot)| match slot {
            FloatSlot::Null => u64::MAX,
            FloatSlot::NegInf => FLOAT_NEG_INF_COORD,
            FloatSlot::Finite(_) => normalized_finite[row],
            FloatSlot::PosInf => FLOAT_POS_INF_COORD,
            FloatSlot::Nan => FLOAT_NAN_COORD,
        })
        .collect()
}

/// Normalize string/binary columns into order-preserving `u64` coordinates.
///
/// Uses a fast 8-byte big-endian suffix mapping after stripping the longest common prefix when
/// all remaining slices fit in 8 bytes without embedded NUL ambiguity; otherwise falls back to
/// exact dense rank-quantization so long URLs, UUIDs, and paths preserve full lexicographic order.
fn normalize_bytes<'a>(
    array: &'a ArrayRef,
    get_bytes: impl Fn(usize) -> &'a [u8],
) -> Result<Vec<u64>> {
    let len = array.len();
    let mut lcp: Option<&'a [u8]> = None;
    let mut max_len = 0usize;
    let mut has_nul = false;

    for row in 0..len {
        if array.is_null(row) {
            continue;
        }
        let slice = get_bytes(row);
        max_len = max_len.max(slice.len());
        lcp = Some(match lcp {
            None => slice,
            Some(prefix) => common_prefix(prefix, slice),
        });
    }

    let Some(prefix) = lcp else {
        return Ok(vec![u64::MAX; len]);
    };
    let lcp_len = prefix.len();
    let max_rem = max_len.saturating_sub(lcp_len);

    if max_rem <= 8 {
        for row in 0..len {
            if array.is_null(row) {
                continue;
            }
            let rem = &get_bytes(row)[lcp_len..];
            if rem.contains(&0) {
                has_nul = true;
                break;
            }
        }
    }

    if max_rem <= 8 && !has_nul {
        let mut raw = Vec::with_capacity(len);
        for row in 0..len {
            if array.is_null(row) {
                raw.push(None);
            } else {
                let rem = &get_bytes(row)[lcp_len..];
                let mut bytes = [0u8; 8];
                bytes[..rem.len()].copy_from_slice(rem);
                raw.push(Some(u64::from_be_bytes(bytes)));
            }
        }
        return Ok(quantile_normalize_u64(&raw, 0, MAX_NON_NULL_COORD));
    }

    // Exact dense rank-quantization handles arbitrary-length suffixes and embedded NUL bytes.
    let indices = sort_to_indices(
        array,
        Some(SortOptions {
            descending: false,
            nulls_first: false,
        }),
        None,
    )?;

    let mut ranks = vec![u64::MAX; len];
    let mut prev_row: Option<usize> = None;
    let mut current_rank = 0u64;
    for sorted_pos in 0..indices.len() {
        let row = usize::try_from(indices.value(sorted_pos)).unwrap_or(0);
        if array.is_null(row) {
            continue;
        }
        if let Some(prev) = prev_row
            && get_bytes(row) != get_bytes(prev)
        {
            current_rank += 1;
        }
        ranks[row] = current_rank;
        prev_row = Some(row);
    }

    rescale_dense_ranks(&mut ranks, current_rank);
    Ok(ranks)
}

fn normalize_dictionary(array: &ArrayRef, key_type: &DataType, col_name: &str) -> Result<Vec<u64>> {
    match key_type {
        DataType::Int8 => normalize_typed_dictionary::<Int8Type>(array, col_name),
        DataType::Int16 => normalize_typed_dictionary::<Int16Type>(array, col_name),
        DataType::Int32 => normalize_typed_dictionary::<Int32Type>(array, col_name),
        DataType::Int64 => normalize_typed_dictionary::<Int64Type>(array, col_name),
        DataType::UInt8 => normalize_typed_dictionary::<UInt8Type>(array, col_name),
        DataType::UInt16 => normalize_typed_dictionary::<UInt16Type>(array, col_name),
        DataType::UInt32 => normalize_typed_dictionary::<UInt32Type>(array, col_name),
        DataType::UInt64 => normalize_typed_dictionary::<UInt64Type>(array, col_name),
        other => Err(SteelmanError::InvalidArgument(format!(
            "column '{col_name}' has unsupported dictionary key type {other}"
        ))),
    }
}

fn normalize_typed_dictionary<K>(array: &ArrayRef, col_name: &str) -> Result<Vec<u64>>
where
    K: ArrowDictionaryKeyType,
    K::Native: TryInto<usize>,
{
    let dict = array.as_dictionary::<K>();
    let values = dict.values();
    let value_coords = array_to_normalized_u64(values, col_name)?;
    let keys = dict.keys();
    let mut raw = Vec::with_capacity(dict.len());
    for row in 0..dict.len() {
        if keys.is_null(row) {
            raw.push(None);
            continue;
        }
        let val_idx = keys.value(row).try_into().map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "column '{col_name}' contains negative or out-of-range dictionary key at row {row}"
            ))
        })?;
        if val_idx >= value_coords.len() || values.is_null(val_idx) {
            raw.push(None);
        } else {
            raw.push(Some(value_coords[val_idx]));
        }
    }
    Ok(quantile_normalize_u64(&raw, 0, MAX_NON_NULL_COORD))
}

fn normalize_via_dense_rank_sort(array: &ArrayRef) -> Result<Vec<u64>> {
    let len = array.len();
    let indices = sort_to_indices(
        array,
        Some(SortOptions {
            descending: false,
            nulls_first: false,
        }),
        None,
    )?;

    let comparator = arrow_ord::cmp::eq;
    let mut ranks = vec![u64::MAX; len];
    let mut prev_row: Option<usize> = None;
    let mut current_rank = 0u64;
    for sorted_pos in 0..indices.len() {
        let row = usize::try_from(indices.value(sorted_pos)).unwrap_or(0);
        if array.is_null(row) {
            continue;
        }
        if let Some(prev) = prev_row {
            let cur_slice = array.slice(row, 1);
            let prev_slice = array.slice(prev, 1);
            let is_eq = comparator(&cur_slice, &prev_slice)?;
            if !is_eq.value(0) {
                current_rank += 1;
            }
        }
        ranks[row] = current_rank;
        prev_row = Some(row);
    }

    rescale_dense_ranks(&mut ranks, current_rank);
    Ok(ranks)
}

fn rescale_dense_ranks(ranks: &mut [u64], max_rank: u64) {
    if max_rank == 0 {
        for slot in ranks.iter_mut() {
            if *slot != u64::MAX {
                *slot = 0;
            }
        }
        return;
    }
    let denom = u128::from(max_rank);
    let target_span = u128::from(MAX_NON_NULL_COORD);
    for slot in ranks.iter_mut() {
        if *slot != u64::MAX {
            let scaled = (u128::from(*slot) * target_span) / denom;
            *slot = u64::try_from(scaled).unwrap_or(MAX_NON_NULL_COORD);
        }
    }
}

fn common_prefix<'a>(left: &'a [u8], right: &[u8]) -> &'a [u8] {
    let shared = left
        .iter()
        .zip(right.iter())
        .take_while(|(lhs, rhs)| lhs == rhs)
        .count();
    &left[..shared]
}

/// Strictly order-preserving piecewise-linear quantile normalization of `Option<u64>` values into
/// `[out_min, out_max]` (with `None` mapped to `u64::MAX`).
///
/// Matches linear min-max scaling on uniform distributions while preventing extreme outliers or
/// skewed distributions from collapsing space-filling curve resolution.
fn quantile_normalize_u64(raw: &[Option<u64>], out_min: u64, out_max: u64) -> Vec<u64> {
    let len = raw.len();
    let mut global_min = u64::MAX;
    let mut global_max = 0u64;
    let mut non_null_count = 0usize;

    for &entry in raw {
        if let Some(value) = entry {
            global_min = global_min.min(value);
            global_max = global_max.max(value);
            non_null_count += 1;
        }
    }

    if non_null_count == 0 {
        return vec![u64::MAX; len];
    }
    if global_min == global_max {
        return raw
            .iter()
            .map(|entry| if entry.is_some() { out_min } else { u64::MAX })
            .collect();
    }

    let step = (len / QUANTILE_SAMPLE_SIZE).max(1);
    let mut sample = Vec::with_capacity(QUANTILE_SAMPLE_SIZE + 2);
    sample.push(global_min);
    sample.push(global_max);
    for idx in (0..len).step_by(step) {
        if let Some(value) = raw[idx] {
            sample.push(value);
        }
    }
    sample.sort_unstable();

    let (landmarks, targets) = build_quantile_table_u64(&sample, out_min, out_max);
    let mut out = Vec::with_capacity(len);
    for &entry in raw {
        let Some(value) = entry else {
            out.push(u64::MAX);
            continue;
        };
        out.push(interpolate_quantile_u64(value, &landmarks, &targets));
    }
    out
}

fn build_quantile_table_u64(sample: &[u64], out_min: u64, out_max: u64) -> (Vec<u64>, Vec<u64>) {
    let total_minus_one = sample.len().saturating_sub(1).max(1);
    let out_span = u128::from(out_max - out_min);

    let mut landmarks = Vec::with_capacity(sample.len());
    let mut targets = Vec::with_capacity(sample.len());
    let mut idx = 0usize;
    while idx < sample.len() {
        let value = sample[idx];
        let first_idx = idx;
        while idx < sample.len() && sample[idx] == value {
            idx += 1;
        }
        // Use midpoint cumulative rank for repeated values so heavy hitters occupy proportional
        // curve space while all identical values map to the exact same coordinate.
        let last_idx = idx - 1;
        let rank_pos = if first_idx == 0 {
            0
        } else if last_idx == total_minus_one {
            total_minus_one
        } else {
            usize::midpoint(first_idx, last_idx)
        };
        let target_offset = (u128::from(u64::try_from(rank_pos).unwrap_or(0)) * out_span)
            / u128::from(u64::try_from(total_minus_one).unwrap_or(1));
        let target = out_min + u64::try_from(target_offset).unwrap_or(0);
        landmarks.push(value);
        targets.push(target);
    }

    if let Some(first) = targets.first_mut() {
        *first = out_min;
    }
    if let Some(last) = targets.last_mut() {
        *last = out_max;
    }
    (landmarks, targets)
}

fn interpolate_quantile_u64(value: u64, landmarks: &[u64], targets: &[u64]) -> u64 {
    match landmarks.binary_search(&value) {
        Ok(pos) => targets[pos],
        Err(insert_pos) => {
            if insert_pos == 0 {
                return targets[0];
            }
            if insert_pos >= landmarks.len() {
                return targets[landmarks.len() - 1];
            }
            let lo_val = landmarks[insert_pos - 1];
            let hi_val = landmarks[insert_pos];
            let lo_target = targets[insert_pos - 1];
            let hi_target = targets[insert_pos];
            let val_span = u128::from(hi_val - lo_val);
            let target_span = u128::from(hi_target - lo_target);
            let delta = (u128::from(value - lo_val) * target_span) / val_span;
            lo_target + u64::try_from(delta).unwrap_or(0)
        }
    }
}

fn quantile_normalize_u128(raw: &[Option<u128>], out_min: u64, out_max: u64) -> Vec<u64> {
    let len = raw.len();
    let mut global_min = u128::MAX;
    let mut global_max = 0u128;
    let mut non_null_count = 0usize;

    for &entry in raw {
        if let Some(value) = entry {
            global_min = global_min.min(value);
            global_max = global_max.max(value);
            non_null_count += 1;
        }
    }

    if non_null_count == 0 {
        return vec![u64::MAX; len];
    }
    if global_min == global_max {
        return raw
            .iter()
            .map(|entry| if entry.is_some() { out_min } else { u64::MAX })
            .collect();
    }

    let step = (len / QUANTILE_SAMPLE_SIZE).max(1);
    let mut sample = Vec::with_capacity(QUANTILE_SAMPLE_SIZE + 2);
    sample.push(global_min);
    sample.push(global_max);
    for idx in (0..len).step_by(step) {
        if let Some(value) = raw[idx] {
            sample.push(value);
        }
    }
    sample.sort_unstable();

    let total_minus_one = sample.len().saturating_sub(1).max(1);
    let out_span = u128::from(out_max - out_min);
    let mut landmarks = Vec::with_capacity(sample.len());
    let mut targets = Vec::with_capacity(sample.len());
    let mut idx = 0usize;
    while idx < sample.len() {
        let value = sample[idx];
        let first_idx = idx;
        while idx < sample.len() && sample[idx] == value {
            idx += 1;
        }
        let last_idx = idx - 1;
        let rank_pos = if first_idx == 0 {
            0
        } else if last_idx == total_minus_one {
            total_minus_one
        } else {
            usize::midpoint(first_idx, last_idx)
        };
        let target_offset = (u128::from(u64::try_from(rank_pos).unwrap_or(0)) * out_span)
            / u128::from(u64::try_from(total_minus_one).unwrap_or(1));
        let target = out_min + u64::try_from(target_offset).unwrap_or(0);
        landmarks.push(value);
        targets.push(target);
    }

    let mut out = Vec::with_capacity(len);
    for &entry in raw {
        let Some(value) = entry else {
            out.push(u64::MAX);
            continue;
        };
        let mapped = match landmarks.binary_search(&value) {
            Ok(pos) => targets[pos],
            Err(insert_pos) => {
                if insert_pos == 0 {
                    targets[0]
                } else if insert_pos >= landmarks.len() {
                    targets[landmarks.len() - 1]
                } else {
                    let lo_val = landmarks[insert_pos - 1];
                    let hi_val = landmarks[insert_pos];
                    let lo_target = targets[insert_pos - 1];
                    let hi_target = targets[insert_pos];
                    let val_span = hi_val - lo_val;
                    let target_span = u128::from(hi_target - lo_target);
                    let delta = mul_div_u128(value - lo_val, target_span, val_span);
                    lo_target + u64::try_from(delta).unwrap_or(0)
                }
            }
        };
        out.push(mapped);
    }
    out
}

/// Compute `floor(lhs * rhs / denom)` without overflow when `lhs <= denom` and `rhs <= u64::MAX`.
fn mul_div_u128(lhs: u128, rhs: u128, denom: u128) -> u128 {
    if denom == 0 {
        return 0;
    }
    if let Some(prod) = lhs.checked_mul(rhs) {
        return prod / denom;
    }
    // Fall back to high/low scaling when `lhs` exceeds 64 bits.
    let shift = 128u32
        .saturating_sub(denom.leading_zeros())
        .saturating_sub(63);
    let scaled_lhs = lhs >> shift;
    let scaled_denom = (denom >> shift).max(1);
    (scaled_lhs.saturating_mul(rhs)) / scaled_denom
}

// ---------------------------------------------------------------------------
// Automatic Parquet `SortingColumn` detection & metadata helpers
// ---------------------------------------------------------------------------

/// Compute the Parquet leaf column start index and leaf count for each top-level Arrow field.
pub(crate) fn top_level_leaf_spans(schema: &Schema) -> Vec<(usize, usize)> {
    let mut spans = Vec::with_capacity(schema.fields().len());
    let mut cursor = 0usize;
    for field in schema.fields() {
        let start = cursor;
        cursor += count_parquet_leaves(field.data_type());
        spans.push((start, cursor));
    }
    spans
}

fn count_parquet_leaves(data_type: &DataType) -> usize {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .map(|child| count_parquet_leaves(child.data_type()))
            .sum(),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child) => count_parquet_leaves(child.data_type()),
        DataType::Map(entries, _) => count_parquet_leaves(entries.data_type()),
        DataType::RunEndEncoded(_, value_field) => count_parquet_leaves(value_field.data_type()),
        _ => 1,
    }
}

/// Convert explicit [`SortColumnSpec`]s into Parquet row-group [`SortingColumn`] metadata using
/// exact Parquet leaf column indices.
///
/// Stops before any non-single-leaf (nested) column because Parquet `SortingColumn` indexes
/// individual leaf columns.
pub fn sorting_columns_for_specs(
    schema: &Schema,
    specs: &[SortColumnSpec],
) -> Result<Option<Vec<SortingColumn>>> {
    if specs.is_empty() {
        return Ok(None);
    }

    let leaf_spans = top_level_leaf_spans(schema);
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let field_idx = resolve_sort_column_index(schema, spec)?;
        let (leaf_start, leaf_end) = leaf_spans[field_idx];
        if leaf_end != leaf_start + 1 {
            break;
        }
        let column_idx = i32::try_from(leaf_start).map_err(|_| {
            SteelmanError::InvalidArgument(format!(
                "Parquet leaf column index {leaf_start} exceeds i32::MAX"
            ))
        })?;
        out.push(SortingColumn {
            column_idx,
            descending: spec.descending,
            nulls_first: spec.nulls_first,
        });
    }

    Ok((!out.is_empty()).then_some(out))
}

/// Compute the longest common prefix of identical [`SortingColumn`]s across multiple row groups.
///
/// Ensures file-level `WriterProperties::set_sorting_columns` is valid for every non-empty row
/// group in the written file.
pub fn common_sorting_columns(
    per_row_group: &[Option<Vec<SortingColumn>>],
) -> Option<Vec<SortingColumn>> {
    let first = per_row_group.first()?.as_ref()?;
    if first.is_empty() {
        return None;
    }

    let mut prefix_len = first.len();
    for entry in &per_row_group[1..] {
        let cols = entry.as_ref()?;
        let shared = first[..prefix_len]
            .iter()
            .zip(cols.iter())
            .take_while(|(lhs, rhs)| lhs == rhs)
            .count();
        prefix_len = shared;
        if prefix_len == 0 {
            return None;
        }
    }

    Some(first[..prefix_len].to_vec())
}

/// Opportunistically detect sorted leading/monotone columns across `batches` and return Parquet
/// [`SortingColumn`] metadata.
///
/// Probes up to 8 leading single-leaf columns using an `O(1)` distant-pair pre-check followed by
/// an exact `O(n)` scan with immediate early exit on unsorted columns. Verifies exact null
/// ordering (`nulls_first` vs `nulls_last`), sort direction (`ascending` vs `descending`), and
/// SQL/Parquet signed-zero consistency. When the primary sorted column contains ties, probes
/// leading tie-breaker columns directly over the sparse tie runs (skipping singleton rows).
pub fn detect_sorting_columns(batches: &[RecordBatch]) -> Option<Vec<SortingColumn>> {
    let non_empty_batches: Vec<&RecordBatch> = batches
        .iter()
        .filter(|batch| batch.num_rows() > 0)
        .collect();
    if non_empty_batches.is_empty() {
        return None;
    }

    let batch_index = BatchIndex::from_batches(&non_empty_batches);
    if batch_index.total_rows < 2 {
        return None;
    }

    let schema = non_empty_batches[0].schema();
    let leaf_spans = top_level_leaf_spans(&schema);
    let mut primary: Option<(usize, SortingColumn, bool)> = None;
    let mut probed_primary = 0usize;

    for (field_idx, field) in schema.fields().iter().enumerate() {
        if probed_primary >= MAX_LEADING_PROBE_COLUMNS {
            break;
        }
        let (leaf_start, leaf_end) = leaf_spans[field_idx];
        if leaf_end != leaf_start + 1 || !is_order_detectable_type(field.data_type()) {
            continue;
        }
        probed_primary += 1;
        let Ok(leaf_i32) = i32::try_from(leaf_start) else {
            continue;
        };
        let columns: Vec<&ArrayRef> = non_empty_batches
            .iter()
            .map(|batch| batch.column(field_idx))
            .collect();
        if let Some(detected) = detect_single_column_order(&columns, &batch_index, None) {
            primary = Some((
                field_idx,
                SortingColumn {
                    column_idx: leaf_i32,
                    descending: detected.descending,
                    nulls_first: detected.nulls_first,
                },
                detected.has_ties,
            ));
            break;
        }
    }

    let (primary_field_idx, primary_sorting, has_ties) = primary?;
    let mut result = vec![primary_sorting];
    if !has_ties {
        return Some(result);
    }

    // Track only contiguous equal-key spans of length >= 2 (avoiding O(n) bool masks and skipping
    // all singleton rows when probing tie-breaker candidates).
    let primary_cols: Vec<&ArrayRef> = non_empty_batches
        .iter()
        .map(|batch| batch.column(primary_field_idx))
        .collect();
    let mut tie_runs = refine_tie_runs(&primary_cols, &batch_index, &[(0, batch_index.total_rows)]);
    if tie_runs.is_empty() {
        return Some(result);
    }

    let mut used_fields =
        FxHashSet::with_capacity_and_hasher(MAX_DETECTED_SORTING_COLUMNS, FxBuildHasher);
    used_fields.insert(primary_field_idx);

    let mut probed_tie_breakers = 0usize;
    for (field_idx, field) in schema.fields().iter().enumerate() {
        if result.len() >= MAX_DETECTED_SORTING_COLUMNS
            || tie_runs.is_empty()
            || probed_tie_breakers >= MAX_TIE_BREAKER_PROBE_COLUMNS
        {
            break;
        }
        if used_fields.contains(&field_idx) {
            continue;
        }
        let (leaf_start, leaf_end) = leaf_spans[field_idx];
        if leaf_end != leaf_start + 1 || !is_order_detectable_type(field.data_type()) {
            continue;
        }
        probed_tie_breakers += 1;
        let Ok(leaf_i32) = i32::try_from(leaf_start) else {
            continue;
        };
        let columns: Vec<&ArrayRef> = non_empty_batches
            .iter()
            .map(|batch| batch.column(field_idx))
            .collect();
        if let Some(detected) = detect_single_column_order(&columns, &batch_index, Some(&tie_runs))
        {
            result.push(SortingColumn {
                column_idx: leaf_i32,
                descending: detected.descending,
                nulls_first: detected.nulls_first,
            });
            used_fields.insert(field_idx);
            tie_runs = refine_tie_runs(&columns, &batch_index, &tie_runs);
        }
    }

    Some(result)
}

/// Cumulative row-offset table mapping global row indices across multiple non-empty batches.
struct BatchIndex {
    starts: Vec<usize>,
    total_rows: usize,
}

impl BatchIndex {
    fn from_batches(batches: &[&RecordBatch]) -> Self {
        let mut starts = Vec::with_capacity(batches.len() + 1);
        let mut cursor = 0usize;
        for batch in batches {
            starts.push(cursor);
            cursor += batch.num_rows();
        }
        starts.push(cursor);
        Self {
            starts,
            total_rows: cursor,
        }
    }

    /// Map a global row index in `0..total_rows` to `(batch_idx, local_row)`.
    fn locate(&self, global_row: usize) -> (usize, usize) {
        if self.starts.len() == 2 {
            return (0, global_row);
        }
        let next = self.starts.partition_point(|&start| start <= global_row);
        let batch_idx = next.saturating_sub(1);
        (batch_idx, global_row - self.starts[batch_idx])
    }

    /// Iterate contiguous `(batch_idx, local_start, local_end)` slices covering `start..end`.
    fn for_each_slice(
        &self,
        start: usize,
        end: usize,
        mut visitor: impl FnMut(usize, usize, usize) -> bool,
    ) -> bool {
        if start >= end {
            return true;
        }
        let (mut batch_idx, mut local_start) = self.locate(start);
        let mut cursor = start;
        while cursor < end {
            let batch_end = self.starts[batch_idx + 1];
            let chunk_end = end.min(batch_end);
            let local_end = local_start + (chunk_end - cursor);
            if !visitor(batch_idx, local_start, local_end) {
                return false;
            }
            cursor = chunk_end;
            batch_idx += 1;
            local_start = 0;
        }
        true
    }
}

/// Distant probe positions used for an `O(1)` monotonicity pre-check before full-scanning.
fn probe_positions(total_rows: usize) -> [usize; 6] {
    [
        0,
        1,
        2,
        total_rows / 3,
        (total_rows / 3) * 2,
        total_rows - 1,
    ]
}

fn is_order_detectable_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Decimal32(_, _)
            | DataType::Decimal64(_, _)
            | DataType::Decimal128(_, _)
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

#[derive(Debug, Clone, Copy)]
struct DetectedOrder {
    descending: bool,
    nulls_first: bool,
    has_ties: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentNullState {
    Empty,
    LeadingNulls,
    Values,
    TrailingNulls,
}

struct OrderAccumulator {
    can_be_asc: bool,
    can_be_desc: bool,
    allow_nulls_first: bool,
    allow_nulls_last: bool,
    has_strict_change: bool,
    has_ties: bool,
    seg_state: SegmentNullState,
    invalid: bool,
}

impl OrderAccumulator {
    fn new() -> Self {
        Self {
            can_be_asc: true,
            can_be_desc: true,
            allow_nulls_first: true,
            allow_nulls_last: true,
            has_strict_change: false,
            has_ties: false,
            seg_state: SegmentNullState::Empty,
            invalid: false,
        }
    }

    fn reset_segment(&mut self) {
        self.seg_state = SegmentNullState::Empty;
    }

    fn push_null(&mut self) -> bool {
        match self.seg_state {
            SegmentNullState::Empty => {
                self.seg_state = SegmentNullState::LeadingNulls;
            }
            SegmentNullState::LeadingNulls => {
                self.has_ties = true;
            }
            SegmentNullState::Values => {
                self.allow_nulls_first = false;
                self.seg_state = SegmentNullState::TrailingNulls;
                if !self.allow_nulls_last {
                    self.invalid = true;
                    return false;
                }
            }
            SegmentNullState::TrailingNulls => {
                self.has_ties = true;
            }
        }
        true
    }

    fn push_value_cmp(&mut self, cmp_with_prev: Option<Ordering>) -> bool {
        self.push_order_step(cmp_with_prev.map(|ord| (ord, false)))
    }

    /// Push a comparison step where `is_tie_under_sql` is `true` for signed-zero pairs (`-0.0` vs
    /// `+0.0`): bit order still constrains `can_be_asc`/`can_be_desc` for Parquet
    /// `TypeDefinedOrder`, while marking `has_ties` instead of `has_strict_change` so SQL engines
    /// that treat `-0.0 == +0.0` never see a broken secondary order or spurious sort direction.
    fn push_order_step(&mut self, step: Option<(Ordering, bool)>) -> bool {
        match self.seg_state {
            SegmentNullState::Empty => {
                self.seg_state = SegmentNullState::Values;
            }
            SegmentNullState::LeadingNulls => {
                self.allow_nulls_last = false;
                if !self.allow_nulls_first {
                    self.invalid = true;
                    return false;
                }
                self.seg_state = SegmentNullState::Values;
            }
            SegmentNullState::TrailingNulls => {
                self.invalid = true;
                return false;
            }
            SegmentNullState::Values => {
                if let Some((ord, is_tie_under_sql)) = step {
                    match ord {
                        Ordering::Less => {
                            self.can_be_desc = false;
                            if is_tie_under_sql {
                                self.has_ties = true;
                            } else {
                                self.has_strict_change = true;
                            }
                        }
                        Ordering::Greater => {
                            self.can_be_asc = false;
                            if is_tie_under_sql {
                                self.has_ties = true;
                            } else {
                                self.has_strict_change = true;
                            }
                        }
                        Ordering::Equal => {
                            self.has_ties = true;
                        }
                    }
                    if !self.can_be_asc && !self.can_be_desc {
                        self.invalid = true;
                        return false;
                    }
                }
            }
        }
        true
    }

    fn finish(self) -> Option<DetectedOrder> {
        if self.invalid || !self.has_strict_change {
            return None;
        }
        let descending = match (self.can_be_asc, self.can_be_desc) {
            (true, false) => false,
            (false, true) => true,
            _ => return None,
        };
        let nulls_first = match (self.allow_nulls_first, self.allow_nulls_last) {
            (_, true) => false,
            (true, false) => true,
            (false, false) => return None,
        };
        Some(DetectedOrder {
            descending,
            nulls_first,
            has_ties: self.has_ties,
        })
    }
}

fn detect_single_column_order(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    tie_runs: Option<&[(usize, usize)]>,
) -> Option<DetectedOrder> {
    let data_type = columns.first()?.data_type();
    match data_type {
        DataType::Boolean => check_order_bool(columns, batch_index, tie_runs),
        DataType::Int8 => check_order_ord_prim::<Int8Type>(columns, batch_index, tie_runs),
        DataType::Int16 => check_order_ord_prim::<Int16Type>(columns, batch_index, tie_runs),
        DataType::Int32 => check_order_ord_prim::<Int32Type>(columns, batch_index, tie_runs),
        DataType::Int64 => check_order_ord_prim::<Int64Type>(columns, batch_index, tie_runs),
        DataType::UInt8 => check_order_ord_prim::<UInt8Type>(columns, batch_index, tie_runs),
        DataType::UInt16 => check_order_ord_prim::<UInt16Type>(columns, batch_index, tie_runs),
        DataType::UInt32 => check_order_ord_prim::<UInt32Type>(columns, batch_index, tie_runs),
        DataType::UInt64 => check_order_ord_prim::<UInt64Type>(columns, batch_index, tie_runs),
        DataType::Date32 => check_order_ord_prim::<Date32Type>(columns, batch_index, tie_runs),
        DataType::Date64 => check_order_ord_prim::<Date64Type>(columns, batch_index, tie_runs),
        DataType::Time32(TimeUnit::Second) => {
            check_order_ord_prim::<Time32SecondType>(columns, batch_index, tie_runs)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            check_order_ord_prim::<Time32MillisecondType>(columns, batch_index, tie_runs)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            check_order_ord_prim::<Time64MicrosecondType>(columns, batch_index, tie_runs)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            check_order_ord_prim::<Time64NanosecondType>(columns, batch_index, tie_runs)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            check_order_ord_prim::<TimestampSecondType>(columns, batch_index, tie_runs)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            check_order_ord_prim::<TimestampMillisecondType>(columns, batch_index, tie_runs)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            check_order_ord_prim::<TimestampMicrosecondType>(columns, batch_index, tie_runs)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            check_order_ord_prim::<TimestampNanosecondType>(columns, batch_index, tie_runs)
        }
        DataType::Duration(TimeUnit::Second) => {
            check_order_ord_prim::<DurationSecondType>(columns, batch_index, tie_runs)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            check_order_ord_prim::<DurationMillisecondType>(columns, batch_index, tie_runs)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            check_order_ord_prim::<DurationMicrosecondType>(columns, batch_index, tie_runs)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            check_order_ord_prim::<DurationNanosecondType>(columns, batch_index, tie_runs)
        }
        DataType::Decimal32(..) => {
            check_order_ord_prim::<Decimal32Type>(columns, batch_index, tie_runs)
        }
        DataType::Decimal64(..) => {
            check_order_ord_prim::<Decimal64Type>(columns, batch_index, tie_runs)
        }
        DataType::Decimal128(..) => {
            check_order_ord_prim::<Decimal128Type>(columns, batch_index, tie_runs)
        }
        DataType::Float16 => check_order_float(columns, batch_index, tie_runs, |arr, row| {
            f64::from(arr.as_primitive::<Float16Type>().value(row).to_f32())
        }),
        DataType::Float32 => check_order_float(columns, batch_index, tie_runs, |arr, row| {
            f64::from(arr.as_primitive::<Float32Type>().value(row))
        }),
        DataType::Float64 => check_order_float(columns, batch_index, tie_runs, |arr, row| {
            arr.as_primitive::<Float64Type>().value(row)
        }),
        DataType::Utf8 => check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
            arr.as_string::<i32>().value(row).as_bytes()
        }),
        DataType::LargeUtf8 => check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
            arr.as_string::<i64>().value(row).as_bytes()
        }),
        DataType::Utf8View => check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
            arr.as_string_view().value(row).as_bytes()
        }),
        DataType::Binary => check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
            arr.as_binary::<i32>().value(row)
        }),
        DataType::LargeBinary => check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
            arr.as_binary::<i64>().value(row)
        }),
        DataType::BinaryView => check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
            arr.as_binary_view().value(row)
        }),
        DataType::FixedSizeBinary(_) => {
            check_order_bytes(columns, batch_index, tie_runs, |arr, row| {
                arr.as_fixed_size_binary().value(row)
            })
        }
        _ => None,
    }
}

fn precheck_ord<V: Ord + Copy>(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    get_value: impl Fn(&ArrayRef, usize) -> V,
) -> bool {
    if batch_index.total_rows < 8 {
        return true;
    }
    let mut acc = OrderAccumulator::new();
    let mut prev: Option<V> = None;
    let mut last_idx = None;
    for global_row in probe_positions(batch_index.total_rows) {
        if last_idx == Some(global_row) {
            continue;
        }
        last_idx = Some(global_row);
        let (batch_idx, local_row) = batch_index.locate(global_row);
        let col = columns[batch_idx];
        if col.is_null(local_row) {
            if !acc.push_null() {
                return false;
            }
        } else {
            let current = get_value(col, local_row);
            if !acc.push_value_cmp(prev.map(|prior| prior.cmp(&current))) {
                return false;
            }
            prev = Some(current);
        }
    }
    !acc.invalid
}

fn check_order_bool(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    tie_runs: Option<&[(usize, usize)]>,
) -> Option<DetectedOrder> {
    if tie_runs.is_none()
        && !precheck_ord(columns, batch_index, |col, row| col.as_boolean().value(row))
    {
        return None;
    }
    let whole = [(0, batch_index.total_rows)];
    let runs = tie_runs.unwrap_or(&whole);

    let mut acc = OrderAccumulator::new();
    for &(run_start, run_end) in runs {
        acc.reset_segment();
        let mut prev: Option<bool> = None;
        let ok = batch_index.for_each_slice(run_start, run_end, |batch_idx, lo, hi| {
            let bools = columns[batch_idx].as_boolean();
            for row in lo..hi {
                if bools.is_null(row) {
                    if !acc.push_null() {
                        return false;
                    }
                } else {
                    let current = bools.value(row);
                    if !acc.push_value_cmp(prev.map(|prior| prior.cmp(&current))) {
                        return false;
                    }
                    prev = Some(current);
                }
            }
            true
        });
        if !ok {
            return None;
        }
    }
    acc.finish()
}

fn check_order_ord_prim<T>(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    tie_runs: Option<&[(usize, usize)]>,
) -> Option<DetectedOrder>
where
    T: ArrowPrimitiveType,
    T::Native: Ord + Copy,
{
    if tie_runs.is_none()
        && !precheck_ord(columns, batch_index, |col, row| {
            col.as_primitive::<T>().value(row)
        })
    {
        return None;
    }
    let whole = [(0, batch_index.total_rows)];
    let runs = tie_runs.unwrap_or(&whole);

    let mut acc = OrderAccumulator::new();
    for &(run_start, run_end) in runs {
        acc.reset_segment();
        let mut prev: Option<T::Native> = None;
        let ok = batch_index.for_each_slice(run_start, run_end, |batch_idx, lo, hi| {
            let prim = columns[batch_idx].as_primitive::<T>();
            let values = prim.values();
            for row in lo..hi {
                if prim.is_null(row) {
                    if !acc.push_null() {
                        return false;
                    }
                } else {
                    let current = values[row];
                    if !acc.push_value_cmp(prev.map(|prior| prior.cmp(&current))) {
                        return false;
                    }
                    prev = Some(current);
                }
            }
            true
        });
        if !ok {
            return None;
        }
    }
    acc.finish()
}

fn check_order_float(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    tie_runs: Option<&[(usize, usize)]>,
    get_value: impl Fn(&ArrayRef, usize) -> f64,
) -> Option<DetectedOrder> {
    if tie_runs.is_none() && batch_index.total_rows >= 8 {
        let mut pre_acc = OrderAccumulator::new();
        let mut prev: Option<f64> = None;
        let mut last_idx = None;
        for global_row in probe_positions(batch_index.total_rows) {
            if last_idx == Some(global_row) {
                continue;
            }
            last_idx = Some(global_row);
            let (batch_idx, local_row) = batch_index.locate(global_row);
            let col = columns[batch_idx];
            if col.is_null(local_row) {
                if !pre_acc.push_null() {
                    return None;
                }
            } else {
                let current = get_value(col, local_row);
                if current.is_nan() {
                    return None;
                }
                let step = prev.map(|prior| {
                    let is_signed_zero = prior == 0.0 && current == 0.0;
                    (prior.total_cmp(&current), is_signed_zero)
                });
                if !pre_acc.push_order_step(step) {
                    return None;
                }
                prev = Some(current);
            }
        }
    }

    let whole = [(0, batch_index.total_rows)];
    let runs = tie_runs.unwrap_or(&whole);

    let mut acc = OrderAccumulator::new();
    for &(run_start, run_end) in runs {
        acc.reset_segment();
        let mut prev: Option<f64> = None;
        let ok = batch_index.for_each_slice(run_start, run_end, |batch_idx, lo, hi| {
            let col = columns[batch_idx];
            for row in lo..hi {
                if col.is_null(row) {
                    if !acc.push_null() {
                        return false;
                    }
                } else {
                    let current = get_value(col, row);
                    // NaN ordering varies across Parquet readers; never emit SortingColumn if NaN appears.
                    if current.is_nan() {
                        return false;
                    }
                    let step = prev.map(|prior| {
                        let is_signed_zero = prior == 0.0 && current == 0.0;
                        (prior.total_cmp(&current), is_signed_zero)
                    });
                    if !acc.push_order_step(step) {
                        return false;
                    }
                    prev = Some(current);
                }
            }
            true
        });
        if !ok {
            return None;
        }
    }
    acc.finish()
}

fn check_order_bytes<'a>(
    columns: &'a [&'a ArrayRef],
    batch_index: &BatchIndex,
    tie_runs: Option<&[(usize, usize)]>,
    get_bytes: impl Fn(&'a ArrayRef, usize) -> &'a [u8],
) -> Option<DetectedOrder> {
    if tie_runs.is_none() && batch_index.total_rows >= 8 {
        let mut pre_acc = OrderAccumulator::new();
        let mut prev: Option<&'a [u8]> = None;
        let mut last_idx = None;
        for global_row in probe_positions(batch_index.total_rows) {
            if last_idx == Some(global_row) {
                continue;
            }
            last_idx = Some(global_row);
            let (batch_idx, local_row) = batch_index.locate(global_row);
            let col = columns[batch_idx];
            if col.is_null(local_row) {
                if !pre_acc.push_null() {
                    return None;
                }
            } else {
                let current = get_bytes(col, local_row);
                if !pre_acc.push_value_cmp(prev.map(|prior| prior.cmp(current))) {
                    return None;
                }
                prev = Some(current);
            }
        }
    }

    let whole = [(0, batch_index.total_rows)];
    let runs = tie_runs.unwrap_or(&whole);

    let mut acc = OrderAccumulator::new();
    for &(run_start, run_end) in runs {
        acc.reset_segment();
        let mut prev: Option<&'a [u8]> = None;
        let ok = batch_index.for_each_slice(run_start, run_end, |batch_idx, lo, hi| {
            let col = columns[batch_idx];
            for row in lo..hi {
                if col.is_null(row) {
                    if !acc.push_null() {
                        return false;
                    }
                } else {
                    let current = get_bytes(col, row);
                    if !acc.push_value_cmp(prev.map(|prior| prior.cmp(current))) {
                        return false;
                    }
                    prev = Some(current);
                }
            }
            true
        });
        if !ok {
            return None;
        }
    }
    acc.finish()
}

/// Partition each `(start, end)` span in `runs` into contiguous equal-value sub-runs of length
/// `>= 2`. Drops all singleton runs so tie-breaker detection never scans non-tied rows.
fn refine_tie_runs(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    runs: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let Some(data_type) = columns.first().map(|col| col.data_type()) else {
        return Vec::new();
    };
    match data_type {
        DataType::Boolean => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_boolean().value(lhs_row) == rhs_arr.as_boolean().value(rhs_row)
            },
        ),
        DataType::Int8 => refine_tie_runs_prim::<Int8Type>(columns, batch_index, runs),
        DataType::Int16 => refine_tie_runs_prim::<Int16Type>(columns, batch_index, runs),
        DataType::Int32 => refine_tie_runs_prim::<Int32Type>(columns, batch_index, runs),
        DataType::Int64 => refine_tie_runs_prim::<Int64Type>(columns, batch_index, runs),
        DataType::UInt8 => refine_tie_runs_prim::<UInt8Type>(columns, batch_index, runs),
        DataType::UInt16 => refine_tie_runs_prim::<UInt16Type>(columns, batch_index, runs),
        DataType::UInt32 => refine_tie_runs_prim::<UInt32Type>(columns, batch_index, runs),
        DataType::UInt64 => refine_tie_runs_prim::<UInt64Type>(columns, batch_index, runs),
        DataType::Date32 => refine_tie_runs_prim::<Date32Type>(columns, batch_index, runs),
        DataType::Date64 => refine_tie_runs_prim::<Date64Type>(columns, batch_index, runs),
        DataType::Time32(TimeUnit::Second) => {
            refine_tie_runs_prim::<Time32SecondType>(columns, batch_index, runs)
        }
        DataType::Time32(TimeUnit::Millisecond) => {
            refine_tie_runs_prim::<Time32MillisecondType>(columns, batch_index, runs)
        }
        DataType::Time64(TimeUnit::Microsecond) => {
            refine_tie_runs_prim::<Time64MicrosecondType>(columns, batch_index, runs)
        }
        DataType::Time64(TimeUnit::Nanosecond) => {
            refine_tie_runs_prim::<Time64NanosecondType>(columns, batch_index, runs)
        }
        DataType::Timestamp(TimeUnit::Second, _) => {
            refine_tie_runs_prim::<TimestampSecondType>(columns, batch_index, runs)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            refine_tie_runs_prim::<TimestampMillisecondType>(columns, batch_index, runs)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            refine_tie_runs_prim::<TimestampMicrosecondType>(columns, batch_index, runs)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            refine_tie_runs_prim::<TimestampNanosecondType>(columns, batch_index, runs)
        }
        DataType::Duration(TimeUnit::Second) => {
            refine_tie_runs_prim::<DurationSecondType>(columns, batch_index, runs)
        }
        DataType::Duration(TimeUnit::Millisecond) => {
            refine_tie_runs_prim::<DurationMillisecondType>(columns, batch_index, runs)
        }
        DataType::Duration(TimeUnit::Microsecond) => {
            refine_tie_runs_prim::<DurationMicrosecondType>(columns, batch_index, runs)
        }
        DataType::Duration(TimeUnit::Nanosecond) => {
            refine_tie_runs_prim::<DurationNanosecondType>(columns, batch_index, runs)
        }
        DataType::Decimal32(..) => {
            refine_tie_runs_prim::<Decimal32Type>(columns, batch_index, runs)
        }
        DataType::Decimal64(..) => {
            refine_tie_runs_prim::<Decimal64Type>(columns, batch_index, runs)
        }
        DataType::Decimal128(..) => {
            refine_tie_runs_prim::<Decimal128Type>(columns, batch_index, runs)
        }
        // Floating-point equality (`==`) intentionally treats `-0.0 == +0.0` as ties so secondary
        // tie-breaker columns remain valid under SQL equality semantics (DuckDB / DataFusion).
        DataType::Float16 => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr
                    .as_primitive::<Float16Type>()
                    .value(lhs_row)
                    .to_f32()
                    == rhs_arr
                        .as_primitive::<Float16Type>()
                        .value(rhs_row)
                        .to_f32()
            },
        ),
        DataType::Float32 => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_primitive::<Float32Type>().value(lhs_row)
                    == rhs_arr.as_primitive::<Float32Type>().value(rhs_row)
            },
        ),
        DataType::Float64 => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_primitive::<Float64Type>().value(lhs_row)
                    == rhs_arr.as_primitive::<Float64Type>().value(rhs_row)
            },
        ),
        DataType::Utf8 => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_string::<i32>().value(lhs_row)
                    == rhs_arr.as_string::<i32>().value(rhs_row)
            },
        ),
        DataType::LargeUtf8 => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_string::<i64>().value(lhs_row)
                    == rhs_arr.as_string::<i64>().value(rhs_row)
            },
        ),
        DataType::Utf8View => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_string_view().value(lhs_row) == rhs_arr.as_string_view().value(rhs_row)
            },
        ),
        DataType::Binary => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_binary::<i32>().value(lhs_row)
                    == rhs_arr.as_binary::<i32>().value(rhs_row)
            },
        ),
        DataType::LargeBinary => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_binary::<i64>().value(lhs_row)
                    == rhs_arr.as_binary::<i64>().value(rhs_row)
            },
        ),
        DataType::BinaryView => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_binary_view().value(lhs_row) == rhs_arr.as_binary_view().value(rhs_row)
            },
        ),
        DataType::FixedSizeBinary(_) => refine_tie_runs_by(
            columns,
            batch_index,
            runs,
            |lhs_arr, lhs_row, rhs_arr, rhs_row| {
                lhs_arr.as_fixed_size_binary().value(lhs_row)
                    == rhs_arr.as_fixed_size_binary().value(rhs_row)
            },
        ),
        _ => Vec::new(),
    }
}

fn refine_tie_runs_prim<T>(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    runs: &[(usize, usize)],
) -> Vec<(usize, usize)>
where
    T: ArrowPrimitiveType,
    T::Native: PartialEq + Copy,
{
    refine_tie_runs_by(
        columns,
        batch_index,
        runs,
        |lhs_arr, lhs_row, rhs_arr, rhs_row| {
            lhs_arr.as_primitive::<T>().value(lhs_row) == rhs_arr.as_primitive::<T>().value(rhs_row)
        },
    )
}

fn refine_tie_runs_by(
    columns: &[&ArrayRef],
    batch_index: &BatchIndex,
    runs: &[(usize, usize)],
    values_eq: impl Fn(&ArrayRef, usize, &ArrayRef, usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut next_runs = Vec::new();
    for &(run_start, run_end) in runs {
        if run_end.saturating_sub(run_start) < 2 {
            continue;
        }
        let mut sub_start = run_start;
        let mut prev: Option<(usize, usize)> = None;
        let mut global_row = run_start;
        batch_index.for_each_slice(run_start, run_end, |batch_idx, lo, hi| {
            let col = columns[batch_idx];
            for row in lo..hi {
                if let Some((prev_batch, prev_row)) = prev {
                    let prev_arr = columns[prev_batch];
                    let both_null = prev_arr.is_null(prev_row) && col.is_null(row);
                    let both_valid_eq = !prev_arr.is_null(prev_row)
                        && !col.is_null(row)
                        && values_eq(prev_arr, prev_row, col, row);
                    if !both_null && !both_valid_eq {
                        if global_row - sub_start >= 2 {
                            next_runs.push((sub_start, global_row));
                        }
                        sub_start = global_row;
                    }
                }
                prev = Some((batch_idx, row));
                global_row += 1;
            }
            true
        });
        if run_end - sub_start >= 2 {
            next_runs.push((sub_start, run_end));
        }
    }
    next_runs
}
