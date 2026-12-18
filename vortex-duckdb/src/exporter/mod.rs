// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

mod all_invalid;
mod bool;
mod cache;
mod canonical;
mod chunked;
mod constant;
mod decimal;
mod dict;
mod extension;
mod fixed_size_list;
mod list;
mod list_view;
mod primitive;
mod rle;
mod run_end;
mod sequence;
mod spatial;
mod struct_;
mod temporal;
mod uuid;
mod validity;
mod varbinview;
mod vector;

pub use cache::ConversionCache;
pub use decimal::precision_to_duckdb_storage_size;
use vortex::array::ArrayRef;
use vortex::array::ExecutionCtx;
use vortex::array::arrays::Chunked;
use vortex::array::arrays::Constant;
use vortex::array::arrays::Dict;
use vortex::array::arrays::List;
use vortex::array::arrays::StructArray;
use vortex::array::arrays::chunked::ChunkedArraySlotsExt;
use vortex::array::arrays::struct_::StructArrayExt;
use vortex::buffer::BitChunks;
use vortex::encodings::fastlanes::RLE;
use vortex::encodings::runend::RunEnd;
use vortex::encodings::sequence::Sequence;
use vortex::error::VortexExpect;
use vortex::error::VortexResult;
use vortex::error::vortex_bail;

use crate::duckdb::DataChunkRef;
use crate::duckdb::ReusableDict;
use crate::duckdb::VectorRef;
use crate::duckdb::duckdb_vector_size;

pub struct ArrayExporter {
    ctx: ExecutionCtx,
    /// Columns DuckDB requested to read from file. If empty, it's a zero-column
    /// projection and should be handled accordingly, see ArrayExporter::export.
    fields: Vec<Box<dyn ColumnExporter>>,
    array_len: usize,
    remaining: usize,
}

impl ArrayExporter {
    pub fn try_new(
        array: &StructArray,
        cache: &ConversionCache,
        mut ctx: ExecutionCtx,
    ) -> VortexResult<Self> {
        #[cfg(debug_assertions)]
        assert!(
            array
                .validity()?
                .execute_mask(array.len(), &mut ctx)?
                .all_true()
        );
        let fields = array
            .iter_unmasked_fields()
            .map(|field| new_array_exporter(field.clone(), cache, &mut ctx))
            .collect::<VortexResult<Vec<_>>>()?;

        Ok(Self {
            ctx,
            fields,
            array_len: array.len(),
            remaining: array.len(),
        })
    }

    /// Export data into current chunk.
    /// Returns true if there is data to be written into next chunk or false if
    /// this exporter is exhausted.
    pub fn export(
        &mut self,
        chunk: &mut DataChunkRef,
        file_row_number_column_pos: Option<usize>,
    ) -> VortexResult<bool> {
        chunk.reset();
        if self.remaining == 0 {
            return Ok(false);
        }

        let zero_projection = self.fields.is_empty();

        // file_row_number column is already populated in scan construction
        let expected_cols = self.fields.len();
        let chunk_cols = chunk.column_count();
        if !zero_projection && chunk_cols != expected_cols {
            vortex_bail!("Expected {expected_cols} columns in output chunk, got {chunk_cols}");
        }

        let position = self.array_len - self.remaining;
        let chunk_len = duckdb_vector_size().min(self.remaining);
        self.remaining -= chunk_len;

        // If DuckDB requests a zero-column projection from read_vortex like count(*),
        // its planner tries to get any column:
        // See duckdb/src/planner/operator/logical_get.cpp#L149
        //
        // If you define COLUMN_IDENTIFIER_EMPTY, planner takes it, otherwise the
        // first column. As we don't want to fill the output chunk and we can leave
        // it uninitialized in this case, we define COLUMN_IDENTIFIER_EMPTY as a
        // virtual column.
        // See virtual_columns in vortex-duckdb/cpp/table_function.cpp
        if zero_projection {
            chunk.set_len(chunk_len);
            return Ok(true);
        }

        let mut fields = self.fields.iter();
        // file_row_number column is the first one if present.
        if let Some(pos) = file_row_number_column_pos {
            let field = fields.next().vortex_expect("field column mismatch");
            field.export(
                position,
                chunk_len,
                chunk.get_vector_mut(pos),
                &mut self.ctx,
            )?;
        }

        for i in 0..chunk_cols {
            // file_row_number column: skip index, already filled
            if let Some(pos) = file_row_number_column_pos
                && i == pos
            {
                continue;
            }

            let field = fields.next().vortex_expect("field count mismatch");
            field.export(position, chunk_len, chunk.get_vector_mut(i), &mut self.ctx)?;
        }

        // Set the chunk cardinality after exporting all columns so constant vectors (whose
        // `duckdb_vector_reference_value` defaults to `STANDARD_VECTOR_SIZE`) are resized to
        // `chunk_len` along with their nested struct children.
        chunk.set_len(chunk_len);

        Ok(true)
    }
}

/// Exporter for a single column of a DuckDB data chunk.
///
/// NOTE(ngates): we could actually convert this into a Vortex compute function that takes
///  the offset, len and `WritableVector` as options. Not sure what it should return though?
///  This would allow Vortex extension authors to plug into the DuckDB exporter system.
pub trait ColumnExporter: 'static {
    /// The dictionary parts of this exporter, if it can export DuckDB dictionary vectors.
    ///
    /// A chunked exporter uses them to export a range across chunks as one dictionary vector.
    fn as_dictionary(&self) -> Option<&dyn DictionaryParts> {
        None
    }

    /// Export the given range of data from the Vortex array to the DuckDB vector.
    fn export(
        &self,
        offset: usize,
        len: usize,
        vector: &mut VectorRef,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<()>;
}

/// The values and codes of an exporter that emits DuckDB dictionary vectors.
///
/// Codes can be generated per request rather than stored for the whole array. This capability also
/// applies when the exporter uses a constant vector for a request contained in one run.
pub trait DictionaryParts {
    /// The DuckDB vector of the dictionary values.
    fn values(&self) -> &ReusableDict;

    /// The identity of the Vortex values array. Exporters with the same key share `values`.
    fn values_key(&self) -> usize;

    /// Write the codes of rows `offset..offset + codes.len()` into `codes`.
    ///
    /// The offset is relative to the exported array, including any slice. The range must lie within
    /// that array, and every code must index [`Self::values`], including codes for null rows.
    ///
    /// Returns an error if a code is not a valid index into the values.
    fn write_codes(&self, offset: usize, codes: &mut [u32]) -> VortexResult<()>;
}

fn new_array_exporter(
    array: ArrayRef,
    cache: &ConversionCache,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Box<dyn ColumnExporter>> {
    new_array_exporter_with_flatten(array, cache, ctx, false)
}

/// Export "values" into a ReusableDict, saving the dictionary in "cache".
fn cached_values_dict(
    values: ArrayRef,
    cache: &ConversionCache,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ReusableDict> {
    let key = values.addr();
    if let Some(entry) = cache.dict_cache.get(&key) {
        return Ok(entry.value().1.clone());
    }
    let mut dict = ReusableDict::new(values.dtype().try_into()?, values.len())?;
    // ReusableDict's values must be flattened. When we call
    // vector.reuse_dictionary() with dict returned from this function, if
    // data is not flat, duckdb's functions like TupleDataScatter read inner
    // storage directly as T. If data inside was SEQUENCE or CONSTANT vectors
    // which don't have a T buffer, we read garbage data.
    new_array_exporter_with_flatten(values.clone(), cache, ctx, true)?.export(
        0,
        values.len(),
        dict.vector(),
        ctx,
    )?;
    cache.dict_cache.insert(key, (values, dict.clone()));
    Ok(dict)
}

/// Whether [`new_array_exporter_with_flatten`] handles `array` with a dedicated exporter instead
/// of falling through to [`canonical::new_exporter`].
pub(crate) fn has_specialized_exporter(array: &ArrayRef, flatten: bool) -> bool {
    if let Some(chunked) = array.as_opt::<Chunked>() {
        return chunked
            .chunks()
            .iter()
            .any(|chunk| has_specialized_exporter(chunk, flatten));
    }

    array.is::<Constant>()
        || array.is::<Sequence>()
        || array.is::<Dict>()
        || array.is::<List>()
        || (!flatten && (array.is::<RunEnd>() || array.is::<RLE>()))
}

/// Create a DuckDB exporter for the given Vortex array.
fn new_array_exporter_with_flatten(
    array: ArrayRef,
    cache: &ConversionCache,
    ctx: &mut ExecutionCtx,
    flatten: bool,
) -> VortexResult<Box<dyn ColumnExporter>> {
    let array = match array.try_downcast::<Constant>() {
        Ok(array) => return constant::new_exporter_with_flatten(array, cache, ctx, flatten),
        Err(array) => array,
    };

    let array = match array.try_downcast::<Sequence>() {
        Ok(array) => return sequence::new_exporter_with_flatten(&array, cache, ctx, flatten),
        Err(array) => array,
    };

    let array = match array.try_downcast::<RunEnd>() {
        Ok(array) => return run_end::new_exporter_with_flatten(array, cache, ctx, flatten),
        Err(array) => array,
    };

    let array = match array.try_downcast::<RLE>() {
        Ok(array) => return rle::new_exporter_with_flatten(array, cache, ctx, flatten),
        Err(array) => array,
    };

    let array = match array.try_downcast::<Dict>() {
        Ok(array) => return dict::new_exporter_with_flatten(&array, cache, ctx, flatten),
        Err(array) => array,
    };

    let array = match array.try_downcast::<Chunked>() {
        Ok(array) => return chunked::new_exporter_with_flatten(array, cache, ctx, flatten),
        Err(array) => array,
    };

    let array = match array.try_downcast::<List>() {
        Ok(array) => return list::new_exporter(array, cache, ctx),
        Err(array) => array,
    };

    canonical::new_exporter(array, cache, ctx)
}

/// Copy the sliced bits from source into target, returning whether all copied bits are zero,
/// all are one, or mixed.
///
/// offset and len are a _bit_ offset and a _bit_ length into `source`.
///
/// target must have at least len.div_ceil(64) elements.
/// Returns the number of ones in copied slice.
fn copy_from_slice(target: &mut [u64], source: &[u8], offset: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }

    let mut ones = 0usize;
    let chunks = BitChunks::new(source, offset, len);
    let chunk_len = chunks.chunk_len();
    let remainder_len = chunks.remainder_len();
    let remainder = chunks.remainder_bits();
    for (slot, chunk) in target.iter_mut().zip(chunks) {
        *slot = chunk;
        ones += chunk.count_ones() as usize;
    }

    if remainder_len > 0 {
        target[chunk_len] = remainder;
        ones += remainder.count_ones() as usize;
    }
    ones
}

#[cfg(test)]
mod tests {
    use vortex::array::IntoArray;
    use vortex::array::VortexSessionExecute;
    use vortex::array::arrays::ConstantArray;
    use vortex::array::arrays::StructArray;
    use vortex::buffer::BitBuffer;
    use vortex::error::VortexResult;
    use vortex::mask::Mask;

    use crate::SESSION;
    use crate::cpp::DUCKDB_TYPE;
    use crate::duckdb::DataChunk;
    use crate::duckdb::LogicalType;
    use crate::duckdb::Vector;
    use crate::exporter::ArrayExporter;
    use crate::exporter::ConversionCache;
    use crate::exporter::copy_from_slice;

    #[test]
    fn test_set_validity_all_true() {
        let logical_type = LogicalType::new(DUCKDB_TYPE::DUCKDB_TYPE_BIGINT);
        let mut vector = Vector::with_capacity(&logical_type, 100);

        unsafe { vector.ensure_validity_bitslice(10) }.fill(false);

        let mask = Mask::AllTrue(10);
        let all_null = unsafe { vector.set_validity_zero_copy(&mask, 0, 10, None) };

        assert!(!all_null);
        for row in 0..10 {
            assert!(!vector.row_is_null(row));
        }
    }

    #[test]
    fn test_set_validity_all_false() {
        let logical_type = LogicalType::new(DUCKDB_TYPE::DUCKDB_TYPE_BIGINT);
        let mut vector = Vector::with_capacity(&logical_type, 100);
        let len = 10;

        let mask = Mask::AllFalse(len);
        let all_null = unsafe { vector.set_validity_zero_copy(&mask, 0, len, None) };

        assert!(all_null);

        vector.flatten();

        for i in 0..10 {
            assert!(vector.row_is_null(i));
        }
    }

    #[test]
    fn test_set_validity_values_mixed() {
        let logical_type = LogicalType::new(DUCKDB_TYPE::DUCKDB_TYPE_BIGINT);
        let mut vector = Vector::with_capacity(&logical_type, 100);

        let bits = vec![
            true, false, true, true, false, false, true, true, false, true,
        ];
        let mask = Mask::from(BitBuffer::from(bits.as_slice()));

        let all_null = unsafe { vector.set_validity_zero_copy(&mask, 0, 10, None) };

        assert!(!all_null);

        let validity = unsafe { vector.validity_bitslice_mut(10).unwrap() };
        for (i, bit) in bits.iter().enumerate() {
            assert_eq!(validity[i], *bit);
        }
    }

    #[test]
    fn test_set_validity_values_with_offset() {
        let logical_type = LogicalType::new(DUCKDB_TYPE::DUCKDB_TYPE_BIGINT);
        let mut vector = Vector::with_capacity(&logical_type, 100);

        let bits = vec![
            false, false, true, true, false, true, false, true, true, false, true, true, false,
        ];
        let mask = Mask::from(BitBuffer::from(bits.as_slice()));

        let all_null = unsafe { vector.set_validity_zero_copy(&mask, 2, 8, None) };

        assert!(!all_null);

        let validity = unsafe { vector.validity_bitslice_mut(8).unwrap() };
        for i in 0..8 {
            assert_eq!(validity[i], bits[i + 2]);
        }
    }

    #[test]
    fn test_set_validity_values_with_bit_buffer_offset() {
        let logical_type = LogicalType::new(DUCKDB_TYPE::DUCKDB_TYPE_BIGINT);
        let mut vector = Vector::with_capacity(&logical_type, 100);

        let bits = (0..80).map(|i| i % 3 == 0).collect::<Vec<_>>();
        let bit_buffer = BitBuffer::from(bits.as_slice()).slice(2..80);
        assert_eq!(bit_buffer.offset(), 2);
        let mask = Mask::from(bit_buffer);

        let all_null = unsafe { vector.set_validity_zero_copy(&mask, 5, 60, None) };

        assert!(!all_null);

        let validity = unsafe { vector.validity_bitslice_mut(60).unwrap() };
        for i in 0..60 {
            assert_eq!(validity[i], bits[i + 2 + 5]);
        }
    }

    #[test]
    fn test_copy_from_slice_empty_to_empty() {
        let target = &mut [];
        let source = Vec::<u8>::new();
        assert_eq!(copy_from_slice(target, &source, 0, 0), 0);
    }

    #[test]
    fn test_copy_from_slice_64_to_empty() {
        let target = &mut [];
        let source = [1u8, 2, 3, 50, 51, 52, 100, 101];
        assert_eq!(copy_from_slice(target, &source, 0, 0), 0);
        assert_eq!(copy_from_slice(target, &source, 5, 0), 0);
        assert_eq!(copy_from_slice(target, &source, 8, 0), 0);
    }

    #[test]
    fn test_copy_from_slice_64_to_64() {
        let mut target = vec![0u64];
        let source = [1u8, 2, 3, 50, 51, 52, 100, 101];
        assert_eq!(copy_from_slice(&mut target, &source, 0, 64), 21);
        assert_eq!(
            target[0], 0x65_64_34_33_32_03_02_01_u64,
            "{:#08x} == {:#08x}",
            target[0], 0x65_64_34_33_32_03_02_01_u64,
        );
    }

    #[test]
    fn test_copy_from_slice_64_ones() {
        let mut target = [0u64];
        let source = [u8::MAX; 8];
        assert_eq!(copy_from_slice(&mut target, &source, 0, 64), 64);
        assert_eq!(target, [u64::MAX]);
    }

    #[test]
    fn test_copy_from_slice_80_to_64_case_2() {
        let mut target = [0u64];
        let source = [1u8, 2, 3, 50, 51, 52, 100, 101, 254, 255];
        assert_eq!(copy_from_slice(&mut target, &source, 8, 64), 27);
        assert_eq!(
            target[0], 0xfe_65_64_34_33_32_03_02_u64,
            "{:#08x} == {:#08x}",
            target[0], 0xfe_65_64_34_33_32_03_02_u64,
        );
    }

    #[test]
    fn test_copy_from_slice_80_to_64_case_4() {
        let mut target = [0u64];
        let source = [1u8, 2, 3, 50, 51, 52, 100, 101, 254, 255];
        assert_eq!(copy_from_slice(&mut target, &source, 10, 64), 28,);
        assert_eq!(
            target[0],
            0xff_99_59_0d_0c_cc_80_c0_u64, /* Python: hex(0xff_fe_65_64_34_33_32_03_02 >> 2), then remove the high two hexits */
            "{:#08x} == {:#08x}",
            target[0],
            0xff_99_59_0d_0c_cc_80_c0_u64
        );
    }

    #[test]
    fn test_copy_from_slice_248_to_128_middle_non_empty() {
        let mut target = [0u64, 0u64];
        let source: [u8; 31] = [
            0x01, 0x02, 0x03, 0x04, 0xff, 0xfe, 0xfd, 0xfc, 0x05, 0x06, 0x07, 0x08, 0xfc, 0xfb,
            0xfa, 0xf9, 0x01, 0x02, 0x03, 0x04, 0xff, 0xfe, 0xfd, 0xfc, 0x05, 0x06, 0x07, 0x08,
            0xfc, 0xfb, 0xfa,
        ];
        // In a span of 248 bits (31 bytes) there should be at least one 8-byte aligned span.
        let (_, middle, _) = unsafe { source.align_to::<u64>() };
        assert!(!middle.is_empty());

        assert_eq!(copy_from_slice(&mut target, &source, 0, 128), 66,);
        assert_eq!(
            target[0], 0xfc_fd_fe_ff_04_03_02_01_u64,
            "{:#08x} == {:#08x}",
            target[0], 0xfc_fd_fe_ff_04_03_02_01_u64,
        );
        assert_eq!(
            target[1], 0xf9_fa_fb_fc_08_07_06_05_u64,
            "{:#08x} == {:#08x}",
            target[1], 0xf9_fa_fb_fc_08_07_06_05_u64,
        );

        assert_eq!(copy_from_slice(&mut target, &source, 8, 128), 66);
        assert_eq!(
            target[0], 0x05_fc_fd_fe_ff_04_03_02_u64,
            "{:#08x} == {:#08x}",
            target[0], 0x05_fc_fd_fe_ff_04_03_02_u64,
        );
        assert_eq!(
            target[1], 0x01_f9_fa_fb_fc_08_07_06_u64,
            "{:#08x} == {:#08x}",
            target[1], 0x01_f9_fa_fb_fc_08_07_06_u64,
        );

        assert_eq!(copy_from_slice(&mut target, &source, 8 * 8, 128), 66,);
        assert_eq!(
            target[0], 0xf9_fa_fb_fc_08_07_06_05_u64,
            "{:#08x} == {:#08x}",
            target[0], 0xf9_fa_fb_fc_08_07_06_05_u64,
        );
        assert_eq!(
            target[1], 0xfc_fd_fe_ff_04_03_02_01_u64,
            "{:#08x} == {:#08x}",
            target[1], 0xfc_fd_fe_ff_04_03_02_01_u64,
        );

        assert_eq!(copy_from_slice(&mut target, &source, 8 * 12, 128), 66,);
        assert_eq!(
            target[0], 0x04_03_02_01_f9_fa_fb_fc_u64,
            "{:#08x} == {:#08x}",
            target[0], 0x04_03_02_01_f9_fa_fb_fc_u64,
        );
        assert_eq!(
            target[1], 0x08_07_06_05_fc_fd_fe_ff_u64,
            "{:#08x} == {:#08x}",
            target[1], 0x08_07_06_05_fc_fd_fe_ff_u64,
        );

        assert_eq!(copy_from_slice(&mut target, &source, 8 * 12 + 4, 128), 66,);
        // Find the 12th byte, skip the first hexit, take the next 32 hexits (i.e. 16 bytesor 128
        // bits).
        assert_eq!(
            target[0], 0xf0_40_30_20_1f_9f_af_bf_u64,
            "{:#08x} == {:#08x}",
            target[0], 0xf0_40_30_20_1f_9f_af_bf_u64,
        );
        assert_eq!(
            target[1], 0xc0_80_70_60_5f_cf_df_ef_u64,
            "{:#08x} == {:#08x}",
            target[1], 0xc0_80_70_60_5f_cf_df_ef_u64,
        );

        // Take the above and shift one bit towards the right-hand-side.
        assert_eq!(
            copy_from_slice(&mut target, &source, 8 * 12 + 4 + 1, 128),
            66,
        );
        assert_eq!(
            target[0], 0xf8_20_18_10_0f_cf_d7_df_u64,
            "{:#08x} == {:#08x}",
            target[0], 0xf8_20_18_10_0f_cf_d7_df_u64,
        );
        assert_eq!(
            target[1], 0xe0_40_38_30_2f_e7_ef_f7_u64,
            "{:#08x} == {:#08x}",
            target[1], 0xe0_40_38_30_2f_e7_ef_f7_u64,
        );
    }

    #[test]
    fn test_array_exporter_constant_vector_size_matches_chunk_len() -> VortexResult<()> {
        let nested = StructArray::from_fields(&[("c", ConstantArray::new(7i32, 5).into_array())])?
            .into_array();
        let table = StructArray::from_fields(&[
            ("k", ConstantArray::new(42i32, 5).into_array()),
            ("s", nested),
        ])?;

        let struct_type = LogicalType::struct_type([LogicalType::int32()], [c"c".to_owned()])?;
        let mut chunk = DataChunk::new([LogicalType::int32(), struct_type]);
        let mut exporter = ArrayExporter::try_new(
            &table,
            &ConversionCache::default(),
            SESSION.create_execution_ctx(),
        )?;

        assert!(exporter.export(&mut chunk, None)?);
        assert_eq!(
            String::try_from(&*chunk)?,
            r#"Chunk - [2 Columns]
- CONSTANT INTEGER: 5 = [ 42]
- FLAT STRUCT(c INTEGER): 5 = [ {'c': 7}, {'c': 7}, {'c': 7}, {'c': 7}, {'c': 7}]
"#
        );
        assert!(!exporter.export(&mut chunk, None)?);
        Ok(())
    }
}
