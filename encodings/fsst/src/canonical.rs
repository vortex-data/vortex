// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::mem::MaybeUninit;
use std::sync::Arc;

use fsst::Decompressor;
use fsst::ESCAPE_CODE;
use num_traits::AsPrimitive;
use num_traits::ToPrimitive;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::Primitive;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex_array::arrays::varbinview::build_views::build_views;
use vortex_array::dtype::DType;
use vortex_array::match_each_integer_ptype;
use vortex_buffer::ByteBuffer;
use vortex_buffer::ByteBufferMut;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_ensure_eq;
use vortex_error::vortex_err;
use vortex_mask::AllOr;
use vortex_mask::Mask;

use crate::FSST;
use crate::FSST_SYMBOL_TABLE_LEN;
use crate::FSSTArraySlotsExt;

/// Decodes an FSST array into a `VarBinViewArray`.
///
/// The codes offsets and uncompressed lengths must already be primitive arrays.
pub(super) fn canonicalize_fsst(
    array: ArrayView<'_, FSST>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let offsets = array.codes_offsets().as_::<Primitive>();
    let lengths = array.uncompressed_lengths().clone().downcast::<Primitive>();
    let plan = FsstDecodePlan::new(array.codes_bytes(), offsets, lengths)?;
    let (uncompressed_bytes, uncompressed_lens) = decode_bytes(
        &array.decompressor(),
        array.padded_symbol_lengths_array(),
        array.max_symbol_shift(),
        plan,
    )?;
    let validity = array.validity()?;
    if matches!(array.dtype(), DType::Utf8(_)) {
        let mask = validity.execute_mask(array.len(), ctx)?;
        validate_utf8_rows(uncompressed_bytes.as_slice(), &uncompressed_lens, &mask)?;
    }
    let (buffers, views) = match_each_integer_ptype!(uncompressed_lens.ptype(), |P| {
        build_views(
            0,
            MAX_BUFFER_LEN,
            uncompressed_bytes.freeze(),
            uncompressed_lens.as_slice::<P>(),
        )
    });

    // SAFETY: `build_views` produces valid views over `buffers`, and for `DType::Utf8` every
    // valid row was validated above.
    Ok(unsafe {
        VarBinViewArray::new_unchecked(views, Arc::from(buffers), array.dtype().clone(), validity)
            .into_array()
    })
}

/// Validates that every valid row in `bytes` (partitioned by `lengths`) is valid UTF-8.
///
/// Caller must ensure `lengths` are non-negative and sum to `bytes.len()`.
pub(crate) fn validate_utf8_rows(
    bytes: &[u8],
    lengths: &PrimitiveArray,
    validity: &Mask,
) -> VortexResult<()> {
    if validity.all_false() || bytes.is_ascii() {
        return Ok(());
    }
    match_each_integer_ptype!(lengths.ptype(), |P| {
        validate_utf8_rows_typed(bytes, lengths.as_slice::<P>(), validity)
    })
}

#[inline]
fn is_char_boundary(byte: u8) -> bool {
    byte & 0b1100_0000 != 0b1000_0000
}

fn validate_utf8_rows_typed<P: AsPrimitive<usize>>(
    bytes: &[u8],
    lengths: &[P],
    validity: &Mask,
) -> VortexResult<()> {
    if simdutf8::basic::from_utf8(bytes).is_ok() {
        let mut offset = 0usize;
        match validity.bit_buffer() {
            AllOr::All => {
                for len in lengths {
                    offset += len.as_();
                    vortex_ensure!(
                        offset == bytes.len() || is_char_boundary(bytes[offset]),
                        "FSST decoded UTF-8 row does not fall on a UTF-8 character boundary"
                    );
                }
            }
            AllOr::None => {}
            AllOr::Some(bits) => {
                for (len, valid) in lengths.iter().zip(bits.iter()) {
                    let end = offset + len.as_();
                    if valid && offset < end {
                        vortex_ensure!(
                            is_char_boundary(bytes[offset])
                                && (end == bytes.len() || is_char_boundary(bytes[end])),
                            "FSST decoded UTF-8 row does not fall on a UTF-8 character boundary"
                        );
                    }
                    offset = end;
                }
            }
        }
        return Ok(());
    }

    match validity.bit_buffer() {
        AllOr::All => vortex_bail!("FSST decoded bytes are not valid UTF-8"),
        AllOr::None => Ok(()),
        AllOr::Some(bits) => {
            let mut offset = 0usize;
            for (len, valid) in lengths.iter().zip(bits.iter()) {
                let end = offset + len.as_();
                if valid && simdutf8::basic::from_utf8(&bytes[offset..end]).is_err() {
                    vortex_bail!("FSST decoded bytes are not valid UTF-8");
                }
                offset = end;
            }
            Ok(())
        }
    }
}

/// Extra headroom that keeps [`Decompressor::decompress_into`] on its fast path.
///
/// It never writes past the slice it is given — every store is bounded by the end of the output —
/// but it emits whole 8-byte symbols, so it can only use the wide-store loop while at least 8
/// bytes remain. Handing it 7 spare bytes lets that loop run through the final value instead of
/// finishing byte at a time. This is a performance knob, not a safety requirement.
///
/// [`Decompressor::decompress_into`]: fsst::Decompressor::decompress_into
pub(crate) const FSST_DECODE_SLACK: usize = 7;

/// Sums the stored per-row uncompressed lengths.
///
/// Only the dtype of the lengths is validated on construction, so a malformed array can carry
/// negative values or values whose sum overflows; both are reported as errors.
pub(crate) fn total_uncompressed_len(lengths: &PrimitiveArray) -> VortexResult<usize> {
    match_each_integer_ptype!(lengths.ptype(), |P| {
        lengths
            .as_slice::<P>()
            .iter()
            .try_fold(0usize, |acc, &x| acc.checked_add(x.to_usize()?))
    })
    .ok_or_else(|| vortex_err!("FSST uncompressed lengths are negative or overflow"))
}

/// The fewest code bytes that [`FsstDecodePlan::decode_into`] hands the decoder in one bounded
/// prefix; it counts the exact decoded length of codes left past that point instead.
const MIN_BOUNDED_PREFIX: usize = 64;

/// Returns whether `codes`, which start at a code, end in an escape code without its literal byte.
///
/// The byte before a trailing run of `ESCAPE_CODE` bytes ends a code, so the run alternates
/// between escape codes and escaped `ESCAPE_CODE` literals, starting with an escape code.
pub(crate) fn ends_in_escape(codes: &[u8]) -> bool {
    codes
        .iter()
        .rev()
        .take_while(|&&code| code == ESCAPE_CODE)
        .count()
        % 2
        == 1
}

/// Returns the number of bytes that [`Decompressor::decompress_into`] writes for `codes`, or
/// `None` if they end in an escape code without its literal byte.
#[inline(never)]
fn decoded_len(codes: &[u8], symbol_lengths: &[u8; FSST_SYMBOL_TABLE_LEN]) -> Option<usize> {
    let mut len = 0usize;
    let mut codes = codes.iter();
    while let Some(&code) = codes.next() {
        let code_len = if code == ESCAPE_CODE {
            codes.next()?;
            1
        } else {
            usize::from(symbol_lengths[usize::from(code)])
        };
        len = len.saturating_add(code_len);
    }
    Some(len)
}

/// Everything needed to bulk-decode an FSST array's values with `decompress_into`.
pub(crate) struct FsstDecodePlan {
    codes: ByteBuffer,
    /// Per-row uncompressed lengths, zero for null rows.
    pub(crate) lengths: PrimitiveArray,
    /// Total decoded size, i.e. the sum of `lengths`.
    pub(crate) total_size: usize,
}

impl FsstDecodePlan {
    /// Builds the plan for an array whose children can still be encoded.
    ///
    /// Builder paths bypass `FSST::execute`, so they execute the codes offsets and uncompressed
    /// lengths here.
    pub(crate) fn execute(
        fsst_array: ArrayView<'_, FSST>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        let offsets = fsst_array
            .codes_offsets()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;
        let lengths = fsst_array
            .uncompressed_lengths()
            .clone()
            .execute::<PrimitiveArray>(ctx)?;

        Self::new(fsst_array.codes_bytes(), offsets.as_view(), lengths)
    }

    /// Builds the plan from the codes bytes and the primitive codes offsets and uncompressed
    /// lengths.
    fn new(
        codes: &ByteBuffer,
        offsets: ArrayView<'_, Primitive>,
        lengths: PrimitiveArray,
    ) -> VortexResult<Self> {
        let (first_offset, last_offset) = match_each_integer_ptype!(offsets.ptype(), |P| {
            let offsets = offsets.as_slice::<P>();
            (
                offsets.first().and_then(ToPrimitive::to_usize),
                offsets.last().and_then(ToPrimitive::to_usize),
            )
        });
        let (first_offset, last_offset) = first_offset.zip(last_offset).ok_or_else(|| {
            vortex_err!("FSST codes offsets are missing, negative or overflow usize")
        })?;
        vortex_ensure!(
            first_offset <= last_offset,
            "FSST first codes offset {first_offset} exceeds last codes offset {last_offset}"
        );
        vortex_ensure!(
            last_offset <= codes.len(),
            "FSST last codes offset {last_offset} exceeds codes bytes length {}",
            codes.len()
        );
        let codes = codes.slice(first_offset..last_offset);

        let total_size = total_uncompressed_len(&lengths)?;

        // Stored lengths size the output buffer, so bound them by the codes:
        // symbols emit 1 to 8 bytes; escapes use two code bytes per output byte.
        vortex_ensure!(
            codes.len().div_ceil(2) <= total_size && total_size <= codes.len().saturating_mul(8),
            "FSST recorded length {total_size} is impossible for {} code bytes",
            codes.len()
        );
        vortex_ensure!(
            total_size.checked_add(FSST_DECODE_SLACK).is_some(),
            "FSST decoded size overflow: {total_size} + {FSST_DECODE_SLACK}"
        );

        Ok(Self {
            codes,
            lengths,
            total_size,
        })
    }

    /// Bulk-decompresses the whole code stream into `out`, which must hold at least
    /// `total_size + FSST_DECODE_SLACK` bytes.
    ///
    /// Kept inlinable so the decoder is not called from behind an extra frame in whichever
    /// codegen unit the caller lands in; see OnPair's equivalent for why that matters.
    #[inline]
    pub(crate) fn decode_into(
        &self,
        decompressor: &Decompressor<'_>,
        symbol_lengths: &[u8; FSST_SYMBOL_TABLE_LEN],
        max_symbol_shift: u8,
        out: &mut [MaybeUninit<u8>],
    ) -> VortexResult<usize> {
        // `decompress_into` panics, rather than failing, if the codes decode past `out` or end in
        // an escape code, and only the stored lengths, which corrupt codes can disagree with,
        // size `out`. No code byte decodes to more than `1 << max_symbol_shift` bytes, so decode
        // in bounded prefixes through a single `decompress_into` call site and decode only the
        // small remaining tail in one checked pass.
        let shift = u32::from(max_symbol_shift.min(3));
        let mut codes = self.codes.as_slice();
        let mut len = 0;
        loop {
            let max_codes = (out.len() - len) >> shift;
            if codes.len() <= max_codes {
                vortex_ensure!(
                    !ends_in_escape(codes),
                    "FSST codes end in an escape code without its literal byte"
                );
                break;
            }
            if max_codes < MIN_BOUNDED_PREFIX {
                let rest_len = decoded_len(codes, symbol_lengths).ok_or_else(|| {
                    vortex_err!("FSST codes end in an escape code without its literal byte")
                })?;
                vortex_ensure!(
                    rest_len <= out.len() - len && codes.len() / 2 <= out.len() - len,
                    "FSST codes decode to more bytes than the uncompressed lengths record"
                );
                break;
            }
            // A prefix that ends in an escape code leaves its literal for the next prefix.
            let prefix_len = max_codes - usize::from(ends_in_escape(&codes[..max_codes]));
            let (prefix, rest) = codes.split_at(prefix_len);
            len += decompressor.decompress_into(prefix, &mut out[len..]);
            codes = rest;
        }
        len += decompressor.decompress_into(codes, &mut out[len..]);
        vortex_ensure_eq!(len, self.total_size, "FSST decoded length mismatch");
        Ok(len)
    }
}

pub(crate) fn fsst_decode_bytes(
    fsst_array: ArrayView<'_, FSST>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<(ByteBufferMut, PrimitiveArray)> {
    let plan = FsstDecodePlan::execute(fsst_array, ctx)?;
    decode_bytes(
        &fsst_array.decompressor(),
        fsst_array.padded_symbol_lengths_array(),
        fsst_array.max_symbol_shift(),
        plan,
    )
}

fn decode_bytes(
    decompressor: &Decompressor<'_>,
    symbol_lengths: &[u8; FSST_SYMBOL_TABLE_LEN],
    max_symbol_shift: u8,
    plan: FsstDecodePlan,
) -> VortexResult<(ByteBufferMut, PrimitiveArray)> {
    let capacity = plan
        .total_size
        .checked_add(FSST_DECODE_SLACK)
        .ok_or_else(|| {
            vortex_err!(
                "FSST decoded size overflow: {} + {FSST_DECODE_SLACK}",
                plan.total_size
            )
        })?;
    let mut uncompressed_bytes = ByteBufferMut::with_capacity(capacity);
    let len = plan.decode_into(
        decompressor,
        symbol_lengths,
        max_symbol_shift,
        uncompressed_bytes.spare_capacity_mut(),
    )?;
    // SAFETY: `decode_into` initialized the first `len` bytes.
    unsafe { uncompressed_bytes.set_len(len) };
    Ok((uncompressed_bytes, plan.lengths))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use fsst::ESCAPE_CODE;
    use fsst::Symbol;
    use hegel::TestCase;
    use hegel::generators as gs;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand::prelude::StdRng;
    use rstest::rstest;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::ChunkedArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::varbin::VarBinArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builders::ArrayBuilder;
    use vortex_array::builders::VarBinBuilder;
    use vortex_array::builders::VarBinViewBuilder;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_buffer::ByteBuffer;
    use vortex_error::VortexExpect;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::FsstDecodePlan;
    use super::decode_bytes;
    use super::fsst_decode_bytes;
    use crate::FSST;
    use crate::FSST_SYMBOL_TABLE_LEN;
    use crate::FSSTArrayExt;
    use crate::FSSTArraySlotsExt;
    use crate::fsst_compress;
    use crate::fsst_train_compressor;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        crate::initialize(&session);
        session
    });

    fn make_data() -> (VarBinArray, Vec<Option<Vec<u8>>>) {
        const STRING_COUNT: usize = 1000;
        let mut rng = StdRng::seed_from_u64(0);
        let mut strings = Vec::with_capacity(STRING_COUNT);

        for _ in 0..STRING_COUNT {
            if rng.random_bool(0.9) {
                strings.push(None)
            } else {
                // Generate a random string with length around `avg_len`. The number of possible
                // characters within the random string is defined by `unique_chars`.
                let len = 10 * rng.random_range(50..=150) / 100;
                strings.push(Some(
                    (0..len)
                        .map(|_| rng.random_range(b'a'..=b'z') as char)
                        .collect::<String>()
                        .into_bytes(),
                ));
            }
        }

        (
            VarBinArray::from_iter(
                strings
                    .clone()
                    .into_iter()
                    .map(|opt_s| opt_s.map(Vec::into_boxed_slice)),
                DType::Binary(Nullability::Nullable),
            ),
            strings,
        )
    }

    fn make_data_chunked() -> (ChunkedArray, Vec<Option<Vec<u8>>>) {
        let mut ctx = SESSION.create_execution_ctx();
        #[expect(clippy::type_complexity)]
        let (arr_vec, data_vec): (Vec<ArrayRef>, Vec<Vec<Option<Vec<u8>>>>) = (0..10)
            .map(|_| {
                let (array, data) = make_data();
                let array = array.into_array();
                let compressor = fsst_train_compressor(&array, &mut ctx).unwrap();
                (
                    fsst_compress(&array, &compressor, &mut ctx)
                        .unwrap()
                        .into_array(),
                    data,
                )
            })
            .unzip();

        (
            ChunkedArray::from_iter(arr_vec),
            data_vec.into_iter().flatten().collect(),
        )
    }

    #[test]
    fn test_to_canonical() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let (chunked_arr, data) = make_data_chunked();

        let mut builder = VarBinViewBuilder::with_capacity_in(
            chunked_arr.dtype().clone(),
            chunked_arr.len(),
            ctx.allocator().clone(),
        );
        chunked_arr
            .clone()
            .into_array()
            .append_to_builder(&mut builder, &mut ctx)?;

        {
            let arr = builder.finish_into_canonical(&mut ctx).into_varbinview();
            let mask = arr.validity()?.execute_mask(arr.len(), &mut ctx)?;
            let res1 = (0..arr.len())
                .map(|i| mask.value(i).then(|| arr.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            assert_eq!(data, res1);
        };

        {
            let arr2 = chunked_arr
                .as_array()
                .clone()
                .execute::<VarBinViewArray>(&mut ctx)?;
            let mask = arr2.validity()?.execute_mask(arr2.len(), &mut ctx)?;
            let res2 = (0..arr2.len())
                .map(|i| mask.value(i).then(|| arr2.bytes_at(i).to_vec()))
                .collect::<Vec<_>>();
            assert_eq!(data, res2)
        };

        {
            let mut builder = VarBinBuilder::<i32>::with_capacity_in(
                chunked_arr.dtype().clone(),
                data.len(),
                ctx.allocator(),
            );
            chunked_arr
                .into_array()
                .append_to_builder(&mut builder, &mut ctx)?;
            let arr = builder.finish_into_varbin();
            let mask = arr.validity()?.execute_mask(arr.len(), &mut ctx)?;
            let actual = (0..arr.len())
                .map(|i| mask.value(i).then(|| arr.bytes_at(i, &mut ctx).to_vec()))
                .collect::<Vec<_>>();
            assert_eq!(data, actual);
        }
        Ok(())
    }

    #[test]
    fn test_append_after_in_progress_buffer() -> VortexResult<()> {
        let dtype = DType::Binary(Nullability::NonNullable);
        let mut builder = VarBinViewBuilder::with_capacity_in(
            dtype.clone(),
            2,
            vortex_buffer::BufferAllocatorRef::statically_allocated(),
        );
        builder.append_value(b"long enough!!!");

        let varbin = VarBinArray::from_iter(
            [Some(b"long enough too".to_vec().into_boxed_slice())],
            dtype,
        )
        .into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let fsst_array = fsst_compress(
            &varbin,
            &fsst_train_compressor(&varbin, &mut ctx)?,
            &mut ctx,
        )?
        .into_array();
        fsst_array.append_to_builder(&mut builder, &mut ctx)?;

        assert_arrays_eq!(
            builder.finish_into_varbinview(),
            VarBinViewArray::from_iter(
                [
                    Some(b"long enough!!!".as_slice()),
                    Some(b"long enough too".as_slice())
                ],
                DType::Binary(Nullability::NonNullable),
            ),
            &mut ctx
        );
        Ok(())
    }

    #[rstest]
    #[case::primitive(false)]
    #[case::chunked(true)]
    fn test_append_sliced_codes_offsets(#[case] chunked_offsets: bool) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = VarBinViewArray::from_iter_str(["alpha", "bravo", "charlie"]).into_array();
        let encoded = fsst_compress(&input, &fsst_train_compressor(&input, &mut ctx)?, &mut ctx)?;
        let offsets = encoded
            .codes_offsets()
            .slice(1..4)?
            .execute::<PrimitiveArray>(&mut ctx)?
            .into_array();
        let offsets = if chunked_offsets {
            ChunkedArray::from_iter([offsets.slice(0..1)?, offsets.slice(1..3)?]).into_array()
        } else {
            offsets
        };
        let codes = VarBinArray::new(
            offsets,
            encoded.codes_bytes().clone(),
            DType::Binary(Nullability::NonNullable),
            Validity::NonNullable,
            &mut ctx,
        );
        let sliced = FSST::try_new_with_symbol_table(
            encoded.dtype().clone(),
            encoded.symbol_table(),
            codes,
            encoded.uncompressed_lengths().slice(1..3)?,
            &mut ctx,
        )?;
        let mut builder =
            VarBinViewBuilder::with_capacity_in(input.dtype().clone(), 2, ctx.allocator().clone());
        sliced
            .into_array()
            .append_to_builder(&mut builder, &mut ctx)?;
        assert_arrays_eq!(
            builder.finish_into_varbinview(),
            input.slice(1..3)?,
            &mut ctx
        );
        Ok(())
    }

    #[test]
    fn test_rejects_out_of_bounds_non_primitive_codes_offsets() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let input = VarBinViewArray::from_iter_str(["alpha"]).into_array();
        let encoded = fsst_compress(&input, &fsst_train_compressor(&input, &mut ctx)?, &mut ctx)?;
        let past_end = u32::try_from(encoded.codes_bytes().len())? + 1;
        let offsets = ChunkedArray::from_iter([
            PrimitiveArray::from_iter([0u32]).into_array(),
            PrimitiveArray::from_iter([past_end]).into_array(),
        ])
        .into_array();
        // SAFETY: the out-of-bounds offset is what FSST validation is expected to reject.
        let codes = unsafe {
            VarBinArray::new_unchecked(
                offsets,
                encoded.codes_bytes().clone(),
                DType::Binary(Nullability::NonNullable),
                Validity::NonNullable,
            )
        };

        assert!(
            FSST::try_new_with_symbol_table(
                encoded.dtype().clone(),
                encoded.symbol_table(),
                codes,
                encoded.uncompressed_lengths().clone(),
                &mut ctx,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_rejects_incorrect_uncompressed_lengths() -> VortexResult<()> {
        let input = VarBinViewArray::from_iter_str(["hello"]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = fsst_compress(&input, &fsst_train_compressor(&input, &mut ctx)?, &mut ctx)?;
        let invalid = FSST::try_new_with_symbol_table(
            encoded.dtype().clone(),
            encoded.symbol_table(),
            encoded.codes(),
            PrimitiveArray::from_iter([4i32]).into_array(),
            &mut ctx,
        )?;

        assert!(fsst_decode_bytes(invalid.as_view(), &mut ctx).is_err());
        Ok(())
    }

    #[test]
    fn test_rejects_impossible_uncompressed_lengths() -> VortexResult<()> {
        let input = VarBinViewArray::from_iter_str(["hello", "world"]).into_array();
        let mut ctx = SESSION.create_execution_ctx();
        let encoded = fsst_compress(&input, &fsst_train_compressor(&input, &mut ctx)?, &mut ctx)?;
        let lengths = [
            PrimitiveArray::from_iter([i32::MAX, 5]).into_array(),
            PrimitiveArray::from_iter([-1i32, 5]).into_array(),
            PrimitiveArray::from_iter([u64::MAX, 1]).into_array(),
            PrimitiveArray::from_iter([0u32, 0]).into_array(),
        ];
        for lengths in lengths {
            let invalid = FSST::try_new_with_symbol_table(
                encoded.dtype().clone(),
                encoded.symbol_table(),
                encoded.codes(),
                lengths,
                &mut ctx,
            )?;
            assert!(fsst_decode_bytes(invalid.as_view(), &mut ctx).is_err());
        }
        Ok(())
    }

    /// The stored lengths size the decode buffer, so codes that decode to more bytes than they
    /// record, or that end in an escape code, must be rejected before decoding.
    #[rstest]
    #[case::decodes_past_lengths(vec![0u8; 16], 8u32, false)]
    #[case::decodes_past_lengths_after_bounded_prefixes(vec![0u8; 1000], 1000u32, false)]
    #[case::unpopulated_codes_after_bounded_prefix(
        [vec![0u8; 125], vec![1u8; 1800]].concat(),
        1000u32,
        false,
    )]
    #[case::trailing_escape(vec![0xFFu8], 1u32, true)]
    fn test_rejects_codes_that_disagree_with_lengths(
        #[case] code_bytes: Vec<u8>,
        #[case] uncompressed_len: u32,
        #[case] expect_scalar_err: bool,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes_len = u32::try_from(code_bytes.len())?;
        let codes = VarBinArray::new(
            PrimitiveArray::from_iter([0u32, codes_len]).into_array(),
            ByteBuffer::from(code_bytes),
            DType::Binary(Nullability::NonNullable),
            Validity::NonNullable,
            &mut ctx,
        );
        let array = FSST::try_new(
            DType::Binary(Nullability::NonNullable),
            Buffer::from(vec![Symbol::from_slice(b"abcdefgh")]),
            Buffer::from(vec![8u8]),
            codes,
            PrimitiveArray::from_iter([uncompressed_len]).into_array(),
            &mut ctx,
        )?
        .into_array();

        assert!(array.clone().execute::<VarBinViewArray>(&mut ctx).is_err());

        let mut view_builder = VarBinViewBuilder::with_capacity_in(
            array.dtype().clone(),
            array.len(),
            ctx.allocator().clone(),
        );
        assert!(
            array
                .append_to_builder(&mut view_builder, &mut ctx)
                .is_err()
        );

        let mut bin_builder = VarBinBuilder::<i32>::with_capacity_in(
            array.dtype().clone(),
            array.len(),
            ctx.allocator(),
        );
        assert!(array.append_to_builder(&mut bin_builder, &mut ctx).is_err());

        if expect_scalar_err {
            assert!(array.execute_scalar(0, &mut ctx).is_err());
        }
        Ok(())
    }

    /// Bounded prefixes of the codes must split them between whole codes, also inside runs of
    /// escape codes and escaped `0xFF` literals.
    #[vortex_hegel::test(test_cases = 20)]
    fn hegel_decodes_escape_runs_across_prefixes(tc: TestCase) {
        let rows: Vec<Vec<u8>> = tc.draw(
            gs::vecs(
                gs::vecs(gs::sampled_from(&[ESCAPE_CODE, ESCAPE_CODE, 0, b'a']))
                    .min_size(300)
                    .max_size(600),
            )
            .min_size(1)
            .max_size(4),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let dtype = DType::Binary(Nullability::NonNullable);
        let expected =
            VarBinViewArray::from_iter(rows.iter().map(|row| Some(row.as_slice())), dtype.clone());

        // Escape every byte, so the codes hold long runs of `ESCAPE_CODE` bytes.
        let mut code_bytes = Vec::new();
        let mut offsets = vec![0u32];
        for row in &rows {
            for &byte in row {
                code_bytes.extend([ESCAPE_CODE, byte]);
            }
            offsets.push(u32::try_from(code_bytes.len()).vortex_expect("codes fit in u32"));
        }
        let codes = VarBinArray::new(
            PrimitiveArray::from_iter(offsets).into_array(),
            ByteBuffer::from(code_bytes),
            dtype.clone(),
            Validity::NonNullable,
            &mut ctx,
        );
        let escaped = FSST::try_new(
            dtype,
            Buffer::empty(),
            Buffer::empty(),
            codes,
            PrimitiveArray::from_iter(
                rows.iter()
                    .map(|row| u32::try_from(row.len()).vortex_expect("row length fits in u32")),
            )
            .into_array(),
            &mut ctx,
        )
        .vortex_expect("valid FSST array");
        assert_arrays_eq!(escaped, expected, &mut ctx);

        let input = expected.clone().into_array();
        let compressor = fsst_train_compressor(&input, &mut ctx).vortex_expect("trains");
        let trained = fsst_compress(&input, &compressor, &mut ctx).vortex_expect("compresses");
        assert_arrays_eq!(trained, expected, &mut ctx);
    }

    fn assert_utf8_err<T>(result: VortexResult<T>) {
        let err = result.err().expect("expected UTF-8 validation error");
        assert!(
            err.to_string().to_ascii_lowercase().contains("utf-8"),
            "unexpected error: {err}"
        );
    }

    fn assert_decode_rejects_invalid_utf8(array: &ArrayRef, ctx: &mut vortex_array::ExecutionCtx) {
        assert_utf8_err(array.clone().execute::<VarBinViewArray>(ctx));

        let mut view_builder = VarBinViewBuilder::with_capacity_in(
            array.dtype().clone(),
            array.len(),
            ctx.allocator().clone(),
        );
        assert_utf8_err(array.append_to_builder(&mut view_builder, ctx));
        assert_eq!(view_builder.len(), 0);

        let mut bin_builder = VarBinBuilder::<i32>::with_capacity_in(
            array.dtype().clone(),
            array.len(),
            ctx.allocator(),
        );
        assert_utf8_err(array.append_to_builder(&mut bin_builder, ctx));
        assert_eq!(bin_builder.len(), 0);
    }

    #[rstest]
    #[case::corrupted_symbol_table(
        vec![Symbol::from_slice(&[0xFF, 0xFE, 0, 0, 0, 0, 0, 0])],
        vec![2u8],
        vec![0u8],
        vec![0u32, 1],
        vec![2u32],
    )]
    #[case::corrupted_escape_byte(
        vec![],
        vec![],
        vec![0xFFu8, 0x80],
        vec![0u32, 2],
        vec![1u32],
    )]
    #[case::split_multibyte_char_boundary(
        vec![Symbol::from_slice(&[0xC3, 0xA9, 0, 0, 0, 0, 0, 0])],
        vec![2u8],
        vec![0u8],
        vec![0u32, 1, 1],
        vec![1u32, 1],
    )]
    fn test_utf8_rejects_corrupted_decoded_bytes(
        #[case] symbols: Vec<Symbol>,
        #[case] symbol_lengths: Vec<u8>,
        #[case] code_bytes: Vec<u8>,
        #[case] code_offsets: Vec<u32>,
        #[case] uncompressed_lengths: Vec<u32>,
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let codes = VarBinArray::new(
            PrimitiveArray::from_iter(code_offsets).into_array(),
            ByteBuffer::from(code_bytes),
            DType::Binary(Nullability::NonNullable),
            Validity::NonNullable,
            &mut ctx,
        );
        let lengths = PrimitiveArray::from_iter(uncompressed_lengths).into_array();

        let utf8_array = FSST::try_new(
            DType::Utf8(Nullability::NonNullable),
            Buffer::from(symbols.clone()),
            Buffer::from(symbol_lengths.clone()),
            codes.clone(),
            lengths.clone(),
            &mut ctx,
        )?
        .into_array();
        assert_decode_rejects_invalid_utf8(&utf8_array, &mut ctx);
        if utf8_array.len() == 1 {
            assert_utf8_err(utf8_array.execute_scalar(0, &mut ctx));
        }

        // The same byte stream remains valid when typed as Binary.
        let binary_array = FSST::try_new(
            DType::Binary(Nullability::NonNullable),
            Buffer::from(symbols),
            Buffer::from(symbol_lengths),
            codes,
            lengths,
            &mut ctx,
        )?
        .into_array();
        binary_array.execute::<VarBinViewArray>(&mut ctx)?;
        Ok(())
    }

    #[test]
    fn test_utf8_allows_valid_multibyte_and_invalid_bytes_in_null_slot() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Row 0: "héllo" (6 bytes), Row 1 (null): invalid [0xFF, 0xFE], Row 2: "🦀" (4 bytes).
        let row0 = "héllo".as_bytes();
        let row1 = &[0xFFu8, 0xFE];
        let row2 = "🦀".as_bytes();

        let mut code_bytes = Vec::new();
        let mut offsets = vec![0u32];
        for row in [row0, row1, row2] {
            for &b in row {
                code_bytes.push(0xFF);
                code_bytes.push(b);
            }
            offsets.push(u32::try_from(code_bytes.len())?);
        }

        let codes = VarBinArray::new(
            PrimitiveArray::from_iter(offsets).into_array(),
            ByteBuffer::from(code_bytes),
            DType::Binary(Nullability::Nullable),
            Validity::from_iter([true, false, true]),
            &mut ctx,
        );
        let array = FSST::try_new(
            DType::Utf8(Nullability::Nullable),
            Buffer::empty(),
            Buffer::empty(),
            codes,
            PrimitiveArray::from_iter([6u32, 2, 4]).into_array(),
            &mut ctx,
        )?
        .into_array();

        let expected = VarBinViewArray::from_iter_nullable_str([Some("héllo"), None, Some("🦀")]);
        assert_arrays_eq!(array, expected, &mut ctx);

        let mut view_builder = VarBinViewBuilder::with_capacity_in(
            array.dtype().clone(),
            array.len(),
            ctx.allocator().clone(),
        );
        array.append_to_builder(&mut view_builder, &mut ctx)?;
        assert_arrays_eq!(view_builder.finish_into_varbinview(), expected, &mut ctx);

        let mut bin_builder = VarBinBuilder::<i32>::with_capacity_in(
            array.dtype().clone(),
            array.len(),
            ctx.allocator(),
        );
        array.append_to_builder(&mut bin_builder, &mut ctx)?;
        assert_arrays_eq!(bin_builder.finish_into_varbin(), expected, &mut ctx);
        Ok(())
    }

    #[rstest]
    #[case::invalid_bytes_in_live_row(
        &[b"ok".as_slice(), &[0xFF, 0xFE], "héllo".as_bytes()],
        [false, true, true],
        &[2u32, 2, 6],
    )]
    #[case::split_multibyte_in_live_row(
        &[&[0xC3u8], &[0xA9u8], b"ok".as_slice()],
        [true, true, false],
        &[1u32, 1, 2],
    )]
    fn test_utf8_rejects_invalid_live_row_in_nullable_batch(
        #[case] rows: &[&[u8]],
        #[case] validity: [bool; 3],
        #[case] uncompressed_lengths: &[u32],
    ) -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let mut code_bytes = Vec::new();
        let mut offsets = vec![0u32];
        for row in rows {
            for &b in *row {
                code_bytes.push(0xFF);
                code_bytes.push(b);
            }
            offsets.push(u32::try_from(code_bytes.len())?);
        }

        let codes = VarBinArray::new(
            PrimitiveArray::from_iter(offsets).into_array(),
            ByteBuffer::from(code_bytes),
            DType::Binary(Nullability::Nullable),
            Validity::from_iter(validity),
            &mut ctx,
        );
        let array = FSST::try_new(
            DType::Utf8(Nullability::Nullable),
            Buffer::empty(),
            Buffer::empty(),
            codes,
            PrimitiveArray::from_iter(uncompressed_lengths.iter().copied()).into_array(),
            &mut ctx,
        )?
        .into_array();

        assert_decode_rejects_invalid_utf8(&array, &mut ctx);
        Ok(())
    }

    #[test]
    fn test_decode_bytes_rejects_total_size_slack_overflow() {
        let symbols = [Symbol::ZERO; FSST_SYMBOL_TABLE_LEN];
        let symbol_lengths = [0u8; FSST_SYMBOL_TABLE_LEN];
        let decompressor = fsst::Decompressor::new(&symbols, &symbol_lengths);
        let plan = FsstDecodePlan {
            codes: ByteBuffer::empty(),
            lengths: PrimitiveArray::empty::<u32>(Nullability::NonNullable),
            total_size: usize::MAX,
        };
        assert!(decode_bytes(&decompressor, &symbol_lengths, 0, plan).is_err());
    }
}
