// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use vortex_buffer::BitBuffer;
use vortex_buffer::BitBufferMut;
use vortex_buffer::BufferMut;
use vortex_buffer::CpuKernel;
use vortex_buffer::get_bit;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_mask::Mask;
use vortex_mask::MaskValues;

use crate::ArrayRef;
use crate::IntoArray;
use crate::array::ArrayView;
use crate::arrays::Bool;
use crate::arrays::BoolArray;
use crate::arrays::bool::BoolArrayExt;
use crate::arrays::filter::FilterReduce;

/// Mixed boolean data uses the sparse path below this density. Mostly-uniform bitmaps
/// switch to word-level extraction earlier because their output often needs no byte lookups.
const SPARSE_DENSITY_THRESHOLD: f64 = 0.05;

impl FilterReduce for Bool {
    fn filter(array: ArrayView<'_, Bool>, mask: &Mask) -> VortexResult<Option<ArrayRef>> {
        if !array.as_ref().is_host() {
            return Ok(None);
        }
        let validity = array.validity()?.filter(mask)?;

        let mask_values = mask
            .values()
            .vortex_expect("AllTrue and AllFalse are handled by filter fn");

        let src = array.to_bit_buffer();
        let density = mask_values.density();
        let sparse = density < SPARSE_DENSITY_THRESHOLD
            && (density < 0.01 || !early_word_extraction() || !mostly_uniform(&src));
        let buffer = if sparse {
            filter_sparse(&src, mask_values, mask.true_count())
        } else {
            filter_bitbuffer_by_mask(&src, mask_values.bit_buffer(), mask.true_count())
        };

        Ok(Some(BoolArray::new(buffer, validity).into_array()))
    }
}

/// Whether mostly-uniform bitmaps should leave the sparse path early.
///
/// Hardware PEXT and the aarch64 software kernel are faster than the sparse path there.
/// The x86 software kernel is slower, so x86 without BMI2 keeps the sparse path.
fn early_word_extraction() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_pext_kernel()
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

#[cfg(target_arch = "x86_64")]
fn has_pext_kernel() -> bool {
    std::arch::is_x86_feature_detected!("bmi2") && std::arch::is_x86_feature_detected!("popcnt")
}

fn filter_sparse(src: &BitBuffer, mask_values: &MaskValues, true_count: usize) -> BitBuffer {
    if let Some(slices) = mask_values.cached_slices() {
        filter_slices(src, true_count, slices.iter().copied())
    } else if let Some(indices) = mask_values.cached_indices() {
        let buffer = src.inner().as_ref();
        let offset = src.offset();
        BitBuffer::collect_bool(indices.len(), |idx| {
            // SAFETY: `collect_bool` calls the closure exactly `indices.len()` times.
            let idx = unsafe { *indices.get_unchecked(idx) };
            get_bit(buffer, offset + idx)
        })
    } else {
        filter_set_bits(src, mask_values.bit_buffer(), true_count)
    }
}

fn filter_slices(
    src: &BitBuffer,
    output_len: usize,
    slices: impl Iterator<Item = (usize, usize)>,
) -> BitBuffer {
    let mut builder = BitBufferMut::with_capacity(output_len);
    for (start, end) in slices {
        builder.append_buffer(&src.slice(start..end));
    }
    builder.freeze()
}

fn filter_set_bits(src: &BitBuffer, mask_buf: &BitBuffer, true_count: usize) -> BitBuffer {
    let buffer = src.inner().as_ref();
    let offset = src.offset();
    let mut indices = mask_buf.set_indices();
    BitBuffer::collect_bool(true_count, |_| {
        // SAFETY: the iterator yields exactly true_count indices.
        let idx = unsafe { indices.next().unwrap_unchecked() };
        get_bit(buffer, offset + idx)
    })
}

/// Extract bits from `src` where corresponding bits in `mask_buf` are set.
///
/// Uses a software PEXT (parallel bit extract) to compact selected bits from
/// each 64-bit word, with a u128 accumulator to simplify overflow handling.
/// Fast paths skip PEXT entirely for all-ones and all-zeros mask words.
pub fn filter_bitbuffer_by_mask(
    src: &BitBuffer,
    mask_buf: &BitBuffer,
    true_count: usize,
) -> BitBuffer {
    type FilterKernel = unsafe fn(&BitBuffer, &BitBuffer, usize) -> BitBuffer;
    static KERNEL: CpuKernel<FilterKernel> = CpuKernel::new(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_pext_kernel() {
                return filter_pext_bmi2;
            }
        }
        filter_pext_fallback
    });
    // SAFETY: the selector only returns kernels that are safe or whose required CPU
    // features were probed before selection.
    unsafe { KERNEL.get()(src, mask_buf, true_count) }
}

/// BMI2-native filter: entire function compiled with BMI2+POPCNT enabled.
///
/// The compiler generates PEXT for bit extraction, SHLX/SHRX for flag-free
/// shifts, and POPCNT for population count — no runtime feature checks in
/// the hot loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,popcnt")]
unsafe fn filter_pext_bmi2(src: &BitBuffer, mask_buf: &BitBuffer, true_count: usize) -> BitBuffer {
    use std::arch::x86_64::_pext_u64;

    filter_inner(src, mask_buf, true_count, |src, mask| _pext_u64(src, mask))
}

/// Software fallback filter using byte-LUT PEXT.
fn filter_pext_fallback(src: &BitBuffer, mask_buf: &BitBuffer, true_count: usize) -> BitBuffer {
    if src.len() - true_count <= src.len() / 50 {
        filter_pext_dense(src, mask_buf, true_count)
    } else if true_count <= src.len() / 16 || mostly_uniform(src) {
        // Below 1/16 density, most mask bytes are zero, so skipping them is cheaper than
        // looking up every byte, even for mixed source data.
        filter_pext_skip_empty(src, mask_buf, true_count)
    } else {
        filter_pext_mixed(src, mask_buf, true_count)
    }
}

// Keep the loops separate so their register allocation does not penalize the all-selected
// word path.
#[inline(never)]
fn filter_pext_skip_empty(src: &BitBuffer, mask_buf: &BitBuffer, true_count: usize) -> BitBuffer {
    filter_inner(src, mask_buf, true_count, pext_fallback)
}

#[inline(never)]
fn filter_pext_mixed(src: &BitBuffer, mask_buf: &BitBuffer, true_count: usize) -> BitBuffer {
    filter_inner(src, mask_buf, true_count, pext_byte_lut::<false>)
}

// Keep byte extraction out of the nearly-full mask loop: inlining it spills the state of
// the much more frequent full-word copy path.
#[inline(never)]
fn filter_pext_dense(src: &BitBuffer, mask_buf: &BitBuffer, true_count: usize) -> BitBuffer {
    filter_inner(src, mask_buf, true_count, pext_dense)
}

#[inline(never)]
fn pext_dense(src: u64, mask: u64) -> u64 {
    pext_byte_lut::<false>(src, mask)
}

fn mostly_uniform(src: &BitBuffer) -> bool {
    // Avoid per-word uniformity branches for mixed boolean data. Sampling affects only which
    // equivalent kernel runs; it need not predict the rest of the bitmap exactly.
    src.len() >= 256 && {
        let sample_ones = src.inner().as_slice()[src.offset() / 8..][..32]
            .iter()
            .map(|byte| byte.count_ones())
            .sum::<u32>();
        !(16..=240).contains(&sample_ones)
    }
}

/// Core filter loop parameterized by the PEXT implementation.
///
/// Extracted so the same logic is shared between the software and hardware paths.
/// Uses raw pointer writes instead of Vec::push to eliminate bounds checks
/// in the hot loop — we know the exact output size from true_count.
#[allow(clippy::inline_always)]
#[inline(always)]
#[allow(clippy::cast_possible_truncation)]
fn filter_inner(
    src: &BitBuffer,
    mask_buf: &BitBuffer,
    true_count: usize,
    pext_fn: impl Fn(u64, u64) -> u64,
) -> BitBuffer {
    debug_assert_eq!(src.len(), mask_buf.len());

    let src_chunks = src.chunks();
    let mask_chunks = mask_buf.chunks();

    let out_u64s = true_count.div_ceil(64);
    let mut output: BufferMut<u64> = BufferMut::with_capacity(out_u64s + 1);
    let out_ptr = output.as_mut_ptr();
    let mut out_idx: usize = 0;

    // u128 accumulator: overflow naturally held in upper 64 bits, eliminating
    // the tricky `extracted >> (popcount - accum_bits)` re-derivation. Just
    // flush low 64 bits and shift down when full.
    let mut accum: u128 = 0;
    let mut accum_bits: u32 = 0;

    for (src_word, mask_word) in src_chunks.iter().zip(mask_chunks.iter()) {
        if mask_word == u64::MAX {
            // All 64 bits selected — copy source word directly, no PEXT needed.
            accum |= (src_word as u128) << accum_bits;
            // A full word always flushes one word and leaves the pending bit count unchanged.
            // SAFETY: each write consumes 64 selected bits, so out_idx stays below out_u64s.
            unsafe { out_ptr.add(out_idx).write(accum as u64) };
            out_idx += 1;
            accum >>= 64;
            continue;
        }

        let popcount = mask_word.count_ones();
        if popcount == 0 {
            continue;
        }

        let extracted = pext_fn(src_word, mask_word);

        accum |= (extracted as u128) << accum_bits;
        accum_bits += popcount;

        if accum_bits >= 64 {
            unsafe { out_ptr.add(out_idx).write(accum as u64) };
            out_idx += 1;
            accum >>= 64;
            accum_bits -= 64;
        }
    }

    let remainder = mask_chunks.remainder_bits();
    if remainder != 0 {
        let src_rem = src_chunks.remainder_bits();
        let popcount = remainder.count_ones();
        if popcount > 0 {
            let extracted = pext_fn(src_rem, remainder);
            accum |= (extracted as u128) << accum_bits;
            accum_bits += popcount;
            if accum_bits >= 64 {
                unsafe { out_ptr.add(out_idx).write(accum as u64) };
                out_idx += 1;
                accum >>= 64;
                accum_bits -= 64;
            }
        }
    }

    if accum_bits > 0 {
        unsafe { out_ptr.add(out_idx).write(accum as u64) };
        out_idx += 1;
    }

    // SAFETY: we wrote exactly out_idx words, which is <= out_u64s + 1 = capacity.
    unsafe { output.set_len(out_idx) };

    let mut bytes = output.into_byte_buffer();
    let byte_len = true_count.div_ceil(8);
    bytes.truncate(byte_len); // removes up to 7 extra bytes
    BitBuffer::new(bytes.freeze(), true_count)
}

/// Byte-level LUT PEXT fallback.
///
/// Processes each byte of the u64 independently using a precomputed 256-entry
/// lookup table per mask byte. Each byte PEXT is a single table lookup with no
/// data dependencies between bytes, making this faster than the parallel-prefix
/// approach (~12ns vs ~18ns per word).
#[allow(clippy::inline_always)]
#[inline(always)]
pub fn pext_fallback(src: u64, mask: u64) -> u64 {
    let selected = src & mask;
    if selected == 0 {
        return 0;
    }
    // Validity bitmaps often select only valid rows. Their packed result is known without
    // looking up each byte, even when the source word contains unselected nulls.
    if selected == mask {
        return u64::MAX >> (64 - mask.count_ones());
    }
    pext_byte_lut::<true>(src, mask)
}

/// Precomputed lookup table for 8-bit PEXT.
///
/// `BYTE_PEXT_LUT[mask_byte]` is a 256-byte table mapping `src_byte` to the
/// extracted bits. Total size: 256 * 256 = 64KB, fits in L1 cache.
#[allow(clippy::cast_possible_truncation)]
static BYTE_PEXT_LUT: &[u8; 256 * 256] = &{
    let mut lut = [0u8; 256 * 256];
    let mut mask: usize = 0;
    while mask < 256 {
        let mut src: usize = 0;
        while src < 256 {
            let mut result = 0u8;
            let mut bit = 0u8;
            // mask and src are always < 256, so truncation to u8 is safe.
            let mut m = mask as u8;
            let s = src as u8;
            let mut pos: u8 = 0;
            while m != 0 {
                if m & 1 != 0 {
                    if s & (1 << pos) != 0 {
                        result |= 1 << bit;
                    }
                    bit += 1;
                }
                m >>= 1;
                pos += 1;
            }
            lut[mask * 256 + src] = result;
            src += 1;
        }
        mask += 1;
    }
    lut
};

/// Byte-level PEXT using precomputed lookup table.
#[allow(clippy::inline_always)]
#[inline(always)]
fn pext_byte_lut<const SKIP_EMPTY: bool>(src: u64, mask: u64) -> u64 {
    let src_bytes = src.to_le_bytes();
    let mask_bytes = mask.to_le_bytes();

    let mut result: u64 = 0;
    let mut bit_offset: u32 = 0;

    // Unroll the byte loop for performance.
    macro_rules! process_byte {
        ($i:expr) => {
            let m = mask_bytes[$i];
            // A zero mask byte already maps to zero. Mixed data avoids unpredictable byte
            // branches; the uniform-source kernel keeps them to reduce register pressure.
            if !SKIP_EMPTY || m != 0 {
                let extracted = BYTE_PEXT_LUT[(m as usize) * 256 + (src_bytes[$i] as usize)];
                result |= (extracted as u64) << bit_offset;
                bit_offset += m.count_ones();
            }
        };
    }

    process_byte!(0);
    process_byte!(1);
    process_byte!(2);
    process_byte!(3);
    process_byte!(4);
    process_byte!(5);
    process_byte!(6);
    process_byte!(7);

    let _ = bit_offset;
    result
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use itertools::Itertools;
    use rstest::rstest;
    use vortex_mask::Mask;
    use vortex_session::VortexSession;

    use super::*;
    use crate::IntoArray;
    use crate::VortexSessionExecute;
    use crate::arrays::BoolArray;
    use crate::assert_arrays_eq;
    use crate::compute::conformance::filter::test_filter_conformance;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn filter_bool_test() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = BoolArray::from_iter([true, true, false]);
        let mask = Mask::from_iter([true, false, true]);

        let filtered = arr.filter(mask).unwrap();
        assert_arrays_eq!(filtered, BoolArray::from_iter([true, false]), &mut ctx);
    }

    #[test]
    fn filter_bool_sparse_index_mask() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = BoolArray::from_iter((0..100).map(|i| i % 2 == 0));
        let mask = Mask::from_indices(100, [0, 99]);

        let filtered = arr.filter(mask).unwrap();
        assert_arrays_eq!(filtered, BoolArray::from_iter([true, false]), &mut ctx);
    }

    #[test]
    fn filter_bool_sparse_slice_mask() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = BoolArray::from_iter((0..100).map(|i| i % 2 == 0));
        let mask = Mask::from_slices(100, vec![(0, 1), (99, 100)]);

        let filtered = arr.filter(mask).unwrap();
        assert_arrays_eq!(filtered, BoolArray::from_iter([true, false]), &mut ctx);
    }

    #[test]
    fn filter_bool_sparse_buffer_mask() {
        let mut ctx = SESSION.create_execution_ctx();
        let arr = BoolArray::from_iter((0..100).map(|i| i % 2 == 0));
        let mask = Mask::from_buffer(BitBuffer::from_iter((0..100).map(|i| i == 0 || i == 99)));

        let filtered = arr.filter(mask).unwrap();
        assert_arrays_eq!(filtered, BoolArray::from_iter([true, false]), &mut ctx);
    }

    #[test]
    fn filter_bool_by_buffer() {
        let arr = BoolArray::from_iter([true, true, false]);

        let filtered =
            filter_bitbuffer_by_mask(&arr.to_bit_buffer(), &BitBuffer::from_indices(3, [0, 2]), 2);
        assert_eq!(vec![true, false], filtered.iter().collect_vec())
    }

    #[rstest]
    #[case(BoolArray::from_iter([true, false, true, true, false]))]
    #[case(BoolArray::from_iter([Some(true), None, Some(false), Some(true), None]))]
    #[case(BoolArray::from_iter([true]))]
    #[case(BoolArray::from_iter([false, false]))]
    #[case(BoolArray::from_iter((0..100).map(|i| i % 2 == 0)))]
    #[case(BoolArray::from_iter((0..1024).map(|i| i % 3 != 0)))]
    #[case(BoolArray::from_iter((0..1024).map(|i| i % 97 != 0)))]
    fn test_filter_bool_conformance(#[case] array: BoolArray) {
        test_filter_conformance(&array.into_array(), &mut SESSION.create_execution_ctx());
    }

    #[rstest]
    fn test_portable_filter_with_sliced_bitmaps(
        #[values(1, 2, 97)] source_period: usize,
        #[values(2, 17, 1000)] selection_period: usize,
        #[values(0, 3)] offset: usize,
        #[values(false, true)] invert_mask: bool,
    ) {
        let len = 2057;
        let source = BitBuffer::from_iter((0..len + offset).map(|i| i % source_period != 0))
            .slice(offset..len + offset);
        let mask = BitBuffer::from_iter(
            (0..len + offset + 2).map(|i| (i % selection_period != 0) ^ invert_mask),
        )
        .slice(offset + 2..len + offset + 2);
        let expected = BitBuffer::from_iter(
            source
                .iter()
                .zip(mask.iter())
                .filter_map(|(value, keep)| keep.then_some(value)),
        );
        assert_eq!(
            filter_pext_fallback(&source, &mask, expected.len()),
            expected
        );
    }

    #[test]
    fn test_pext_fallback_matches_bit_selection() {
        fn selected_bits(src: u64, mask: u64) -> u64 {
            let mut output = 0;
            let mut output_bit = 0;
            for bit in 0..64 {
                if mask & (1 << bit) != 0 {
                    output |= ((src >> bit) & 1) << output_bit;
                    output_bit += 1;
                }
            }
            output
        }
        let test_cases: Vec<(u64, u64)> = vec![
            (0, 0),
            (u64::MAX, u64::MAX),
            (u64::MAX, 0),
            (0, u64::MAX),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
            (0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA),
            (0xDEAD_BEEF_CAFE_BABE, 0xFFFF_0000_FFFF_0000),
            (0x1234_5678_9ABC_DEF0, 0xF0F0_F0F0_F0F0_F0F0),
            (u64::MAX, 1),
            (u64::MAX, 1u64 << 63),
            (0x8000_0000_0000_0001, 0x8000_0000_0000_0001),
        ];
        for (src, mask) in test_cases {
            let sw = pext_fallback(src, mask);
            assert_eq!(
                sw,
                selected_bits(src, mask),
                "src={src:#018x} mask={mask:#018x}"
            );
        }
        let mut rng = 0xDEAD_BEEF_u64;
        for _ in 0..1000 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let src = rng;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mask = rng;
            let sw = pext_fallback(src, mask);
            assert_eq!(
                sw,
                selected_bits(src, mask),
                "src={src:#018x} mask={mask:#018x}"
            );
        }
    }

    #[test]
    fn filter_reduce_defers_for_device_resident_bool_array() -> VortexResult<()> {
        use std::any::Any;
        use std::ops::Range;
        use std::sync::Arc;

        use futures::future::BoxFuture;
        use vortex_buffer::Alignment;
        use vortex_buffer::ByteBuffer;
        use vortex_error::vortex_bail;

        use crate::buffer::BufferHandle;
        use crate::buffer::DeviceBuffer;
        use crate::validity::Validity;

        #[derive(Debug, PartialEq, Eq, Hash)]
        struct DeviceOnlyBuffer(usize);

        impl DeviceBuffer for DeviceOnlyBuffer {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn len(&self) -> usize {
                self.0
            }

            fn alignment(&self) -> Alignment {
                Alignment::of::<u8>()
            }

            fn copy_to_host_sync(&self, _alignment: Alignment) -> VortexResult<ByteBuffer> {
                vortex_bail!("filter reduction must not copy device values")
            }

            fn copy_to_host(
                &self,
                _alignment: Alignment,
            ) -> VortexResult<BoxFuture<'static, VortexResult<ByteBuffer>>> {
                vortex_bail!("filter reduction must not copy device values")
            }

            fn slice(&self, _range: Range<usize>) -> Arc<dyn DeviceBuffer> {
                panic!("filter reduction must not slice device buffer")
            }

            fn aligned(self: Arc<Self>, alignment: Alignment) -> VortexResult<Arc<dyn DeviceBuffer>> {
                assert_eq!(self.alignment(), alignment);
                Ok(self)
            }
        }

        let mask = Mask::from_iter([true, false, true, false, true]);

        // Device-resident payload bits must defer FilterReduce.
        let device_bits = BufferHandle::new_device(Arc::new(DeviceOnlyBuffer(1)));
        let device_bool = BoolArray::try_new_from_handle(device_bits, 0, 5, Validity::AllValid)?;
        assert!(<Bool as FilterReduce>::filter(device_bool.as_ref().as_::<Bool>(), &mask)?.is_none());

        // Host payload bits with a device-resident validity child must also defer FilterReduce.
        let host_bits = BufferHandle::new_host(ByteBuffer::from(vec![0b10101u8]));
        let device_validity = Validity::Array(device_bool.into_array());
        let mixed_bool = BoolArray::try_new_from_handle(host_bits, 0, 5, device_validity)?;
        assert!(<Bool as FilterReduce>::filter(mixed_bool.as_ref().as_::<Bool>(), &mask)?.is_none());

        Ok(())
    }
}
