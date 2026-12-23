// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Sampling utilities for compression ratio estimation.

use std::sync::Arc;

use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::ChunkedArray;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;

use super::cascade::exact_uncompressed_size;
use crate::CascadingCompressor;
use crate::scheme::CompressorContext;
use crate::scheme::EstimateScore;
use crate::scheme::Scheme;
use crate::scheme::SchemeExt;
use crate::stats::ArrayAndStats;
use crate::stats::GenerateStatsOptions;
use crate::trace;

/// The size of each sampled run.
pub const SAMPLE_SIZE: u32 = 64;

/// The number of sampled runs.
///
/// # Warning
///
/// The product of `SAMPLE_SIZE` and `SAMPLE_COUNT` should be (roughly) a multiple of 1024 so that
/// fastlanes bitpacking of sampled vectors does not introduce (large amounts of) padding.
pub const SAMPLE_COUNT: u32 = 16;

/// Fixed seed for the sampling RNG, ensuring deterministic compression output.
const SAMPLE_SEED: u64 = 0;

/// Small deterministic SplitMix64 PRNG for compressor stratification sampling.
struct SplitMix64(u64);

impl SplitMix64 {
    /// Create a generator seeded with `seed`.
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Return the next pseudo-random `u64` value.
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ (mixed >> 31)
    }

    /// Pick a uniform index in `start..stop` without modulo bias.
    fn gen_range(&mut self, start: usize, stop: usize) -> usize {
        debug_assert!(start < stop);
        let span = (stop - start) as u64;
        if span <= 1 {
            return start;
        }
        // Reject values below `2^64 mod span` so the remaining range divides evenly by `span`.
        let zone = span.wrapping_neg() % span;
        loop {
            let value = self.next_u64();
            if value >= zone {
                let offset =
                    usize::try_from(value % span).vortex_expect("sample offset fits in usize");
                return start + offset;
            }
        }
    }
}

/// Samples approximately 1% of the input array for compression ratio estimation.
pub(crate) fn sample(input: &ArrayRef, sample_size: u32, sample_count: u32) -> ArrayRef {
    if input.len() <= (sample_size as usize) * (sample_count as usize) {
        return input.clone();
    }

    let slices = sample_slices(input.len(), sample_size, sample_count);

    // For every slice, grab the relevant slice and repack into a new PrimitiveArray.
    let chunks = slices.into_iter().map(|(start, end)| {
        input
            .slice(start..end)
            .vortex_expect("slice should succeed")
    });
    // SAFETY: all chunks are slices of `input`, so they share its dtype.
    unsafe { ChunkedArray::new_unchecked(chunks, input.dtype().clone()) }.into_array()
}

/// Samples `chunk_count` whole chunks of `chunk_len` rows that start at multiples of
/// `chunk_len`, one from each of `chunk_count` equal partitions of the array's full chunks.
///
/// Use this instead of the default compression sample for schemes that encode each chunk
/// independently, such as the FastLanes encodings with `chunk_len = 1024`. The default sample
/// joins short runs from across the array, so a chunk of it mixes rows that were never adjacent;
/// an aligned chunk here holds exactly the rows the scheme would encode together.
///
/// Returns `None` when the array has no more than `chunk_count` full chunks, in which case the
/// caller should use the whole array. The trailing partial chunk is never sampled. Sampling is
/// deterministic.
///
/// # Panics
///
/// Panics if `chunk_len` or `chunk_count` is zero.
pub fn sample_aligned_chunks(
    input: &ArrayRef,
    chunk_len: usize,
    chunk_count: u32,
) -> Option<ArrayRef> {
    let slices = aligned_chunk_slices(input.len(), chunk_len, chunk_count)?;

    let chunks = slices.into_iter().map(|(start, end)| {
        input
            .slice(start..end)
            .vortex_expect("slice should succeed")
    });
    // SAFETY: all chunks are slices of `input`, so they share its dtype.
    Some(unsafe { ChunkedArray::new_unchecked(chunks, input.dtype().clone()) }.into_array())
}

/// Returns the deterministic ranges [`sample_aligned_chunks`] slices, or `None` when the array
/// has no more than `chunk_count` full chunks.
///
/// # Panics
///
/// Panics if `chunk_len` or `chunk_count` is zero.
pub fn aligned_chunk_slices(
    length: usize,
    chunk_len: usize,
    chunk_count: u32,
) -> Option<Vec<(usize, usize)>> {
    assert!(chunk_len > 0, "chunk_len must be positive");
    assert!(chunk_count > 0, "chunk_count must be positive");

    let full_chunks = length / chunk_len;
    if full_chunks <= chunk_count as usize {
        return None;
    }

    let mut rng = SplitMix64::new(SAMPLE_SEED);
    Some(
        partition_indices(full_chunks, chunk_count)
            .into_iter()
            .map(|(start, stop)| {
                let chunk = rng.gen_range(start, stop);
                (chunk * chunk_len, (chunk + 1) * chunk_len)
            })
            .collect(),
    )
}

/// Returns deterministic stratified sample ranges for an array length.
pub(crate) fn sample_slices(
    length: usize,
    sample_size: u32,
    sample_count: u32,
) -> Vec<(usize, usize)> {
    stratified_slices(
        length,
        sample_size,
        sample_count,
        &mut SplitMix64::new(SAMPLE_SEED),
    )
}

/// Computes the number of sample chunks to cover approximately 1% of `len` elements,
/// with a minimum of `SAMPLE_SIZE * SAMPLE_COUNT` (1024) values.
pub(crate) fn sample_count_approx_one_percent(len: usize) -> u32 {
    let approximately_one_percent =
        (len / 100) / usize::try_from(SAMPLE_SIZE).vortex_expect("SAMPLE_SIZE must fit in usize");
    u32::max(
        u32::next_multiple_of(
            approximately_one_percent
                .try_into()
                .vortex_expect("sample count must fit in u32"),
            16,
        ),
        SAMPLE_COUNT,
    )
}

/// Divides an array into `sample_count` equal partitions and picks one random contiguous
/// slice of `sample_size` elements from each partition.
///
/// This is a stratified sampling strategy: instead of drawing all samples from one region,
/// it spreads them evenly across the array so that every part of the data is represented.
/// Each returned `(start, end)` pair is a half-open range into the original array.
///
/// If the total number of requested samples (`sample_size * sample_count`) is greater than or
/// equal to `length`, a single slice spanning the whole array is returned.
fn stratified_slices(
    length: usize,
    sample_size: u32,
    sample_count: u32,
    rng: &mut SplitMix64,
) -> Vec<(usize, usize)> {
    let total_num_samples: usize = (sample_count as usize) * (sample_size as usize);
    if total_num_samples >= length {
        return vec![(0usize, length)];
    }

    let partitions = partition_indices(length, sample_count);
    let num_samples_per_partition: Vec<usize> = partition_indices(total_num_samples, sample_count)
        .into_iter()
        .map(|(start, stop)| stop - start)
        .collect();

    partitions
        .into_iter()
        .zip(num_samples_per_partition)
        .map(|((start, stop), size)| {
            assert!(
                stop - start >= size,
                "Slices must be bigger than their sampled size"
            );
            let random_start = rng.gen_range(start, stop - size + 1);
            (random_start, random_start + size)
        })
        .collect()
}

/// Splits `[0, length)` into `num_partitions` contiguous, non-overlapping slices of
/// approximately equal size.
///
/// If `length` is not evenly divisible by `num_partitions`, the first
/// `length % num_partitions` slices get one extra element. Each returned `(start, end)` pair
/// is a half-open range.
fn partition_indices(length: usize, num_partitions: u32) -> Vec<(usize, usize)> {
    let num_long_parts = length % num_partitions as usize;
    let short_step = length / num_partitions as usize;
    let long_step = short_step + 1;
    let long_stop = num_long_parts * long_step;

    (0..long_stop)
        .step_by(long_step)
        .map(|off| (off, off + long_step))
        .chain(
            (long_stop..length)
                .step_by(short_step)
                .map(|off| (off, off + short_step)),
        )
        .collect()
}

/// The sample every sampled scheme compresses to estimate its ratio on one array.
///
/// It is built once per array and cached in the array's [`ArrayAndStats`], so the rows are copied,
/// their stats generated and their size measured once, however many schemes sample them.
struct CompressionSample {
    /// The sampled rows and their stats cache.
    data: ArrayAndStats,
    /// The bytes the sampled rows reference.
    before: u64,
    /// Whether every sampled row is null.
    all_invalid: bool,
}

/// Returns `true` when sampling would evaluate every row of `data` without subsampling.
fn uses_whole_input(data: &ArrayAndStats, compress_ctx: &CompressorContext) -> bool {
    compress_ctx.is_sample()
        || data.array().len() <= (SAMPLE_SIZE as usize) * (SAMPLE_COUNT as usize)
}

/// Returns the compression sample of `data`, building and caching it on first use.
///
/// The compressor builds `data` with the merged stats options of every scheme it considers, so
/// the cached sample serves them all. A caller whose scheme needs more stats gets an uncached
/// sample.
fn compression_sample(
    data: &ArrayAndStats,
    scheme_opts: GenerateStatsOptions,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Arc<CompressionSample>> {
    let opts = data.stats_options();
    // When the whole input is used without subsampling, `sample_data` clones `data` and shares
    // its stats cache; caching the sample inside `data` would create a reference cycle.
    if uses_whole_input(data, compress_ctx) || opts.merge(scheme_opts) != opts {
        return build_sample(data, opts.merge(scheme_opts), compress_ctx, exec_ctx).map(Arc::new);
    }
    if let Some(sample) = data.get::<CompressionSample>() {
        return Ok(sample);
    }
    let sample = build_sample(data, opts, compress_ctx, exec_ctx)?;
    Ok(data.get_or_insert_with(|| sample))
}

/// Builds the compression sample of `data` with stats generated using `opts`.
///
/// When already in sample mode or when `data` is small enough not to be subsampled, the array is
/// used whole, sharing the stats cache when the options match.
fn build_sample(
    data: &ArrayAndStats,
    opts: GenerateStatsOptions,
    compress_ctx: &CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<CompressionSample> {
    let whole_input = uses_whole_input(data, compress_ctx);
    let sample_data = if !whole_input {
        // `ArrayAndStats` expects a canonical array (so that it can easily compute lazy stats).
        let canonical: Canonical = sample_rows(data.array()).execute(exec_ctx)?;
        ArrayAndStats::new(canonical.into_array(), opts)
    } else if opts == data.stats_options() {
        data.clone()
    } else {
        ArrayAndStats::new(data.array().clone(), opts)
    };

    // Sampled slices still hold the full array's buffers, so measure what their rows reference.
    let before = exact_uncompressed_size(sample_data.array(), exec_ctx)?;
    let all_invalid = !compress_ctx.is_sample() && sample_data.array().all_invalid(exec_ctx)?;
    Ok(CompressionSample {
        data: sample_data,
        before,
        all_invalid,
    })
}

/// Rows in each chunk of a long array's sample: one FastLanes chunk.
const SAMPLE_CHUNK_LEN: usize = 1024;

/// Fewest chunks a sample takes as aligned chunks. With fewer, a few contiguous chunks cover too
/// little of the array, so the sample takes short runs from across the array instead.
const MIN_SAMPLE_CHUNKS: usize = 8;

/// Selects the rows of `array` that sampled schemes compress: about 1% of them.
///
/// When that 1% spans at least [`MIN_SAMPLE_CHUNKS`] chunks, the sample takes those rows as
/// whole, aligned FastLanes chunks. A sampled chunk then holds the rows the FastLanes encodings
/// would encode together, and the sample is cut from far fewer slices, which matters when slicing
/// is costly, as for an array with compressed validity. Shorter arrays take short runs from
/// across the array.
fn sample_rows(array: &ArrayRef) -> ArrayRef {
    let sample_count = sample_count_approx_one_percent(array.len());
    let chunk_count = sample_count as usize * SAMPLE_SIZE as usize / SAMPLE_CHUNK_LEN;
    if chunk_count >= MIN_SAMPLE_CHUNKS {
        let chunk_count = u32::try_from(chunk_count).vortex_expect("chunk count fits in u32");
        if let Some(sampled) = sample_aligned_chunks(array, SAMPLE_CHUNK_LEN, chunk_count) {
            return sampled;
        }
    }
    sample(array, SAMPLE_SIZE, sample_count)
}

/// Returns the compressed size of a sample once the `fixed` bytes of its `total` are scaled by
/// the ratio of `full_chunks / sample_chunks` and charged at the share that `sample_len` rows make
/// up of `full_len` rows.
///
/// A sample pays in full for bytes that do not grow with the input, such as a symbol table, which
/// makes a scheme look worse than it is at full size. Schemes whose fixed metadata repeats once
/// per physical chunk report `sample_chunks` and `full_chunks` from [`Scheme::fixed_nbytes_chunks`]
/// so the amortized overhead reflects the full column's actual chunk count. The amortized share
/// rounds up, so a non-empty output never becomes a zero-byte one.
pub(super) fn amortize_fixed_nbytes(
    total: u64,
    fixed: u64,
    sample_chunks: usize,
    full_chunks: usize,
    sample_len: usize,
    full_len: usize,
) -> u64 {
    if sample_len >= full_len {
        return total;
    }

    let fixed = fixed.min(total);
    let sample_chunks = sample_chunks.max(1) as u128;
    let full_chunks = full_chunks.max(1) as u128;
    let numerator = u128::from(fixed)
        .saturating_mul(full_chunks)
        .saturating_mul(sample_len as u128);
    let denominator = sample_chunks.saturating_mul(full_len as u128);
    let amortized = numerator.div_ceil(denominator);
    (total - fixed).saturating_add(u64::try_from(amortized).unwrap_or(u64::MAX))
}

/// Estimates a scheme's compression ratio by compressing the array's compression sample.
///
/// The sample is shared by every sampled scheme on the array; see [`compression_sample`].
/// The bytes a scheme reports through [`Scheme::fixed_nbytes`] are amortized over the full array.
///
/// # Errors
///
/// Returns an error if sample compression fails.
pub(crate) fn estimate_compression_ratio_with_sampling(
    compressor: &CascadingCompressor,
    scheme: &dyn Scheme,
    data: &ArrayAndStats,
    compress_ctx: CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<EstimateScore> {
    // The output is discarded, so this is a trial even when it compresses the whole input.
    let trial_ctx = compress_ctx.with_trial();
    Ok(estimate_with_sampling(compressor, scheme, data, trial_ctx, exec_ctx)?.0)
}

/// Like [`estimate_compression_ratio_with_sampling`], and when estimation compresses the full
/// `data` without subsampling also returns that compressed array so the caller can reuse it if
/// this scheme wins instead of compressing `data` a second time.
pub(super) fn estimate_with_sampling(
    compressor: &CascadingCompressor,
    scheme: &dyn Scheme,
    data: &ArrayAndStats,
    compress_ctx: CompressorContext,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<(EstimateScore, Option<ArrayRef>)> {
    let sample = compression_sample(data, scheme.stats_options(), &compress_ctx, exec_ctx)?;

    // A sample of only nulls compresses to almost nothing whatever the scheme, so its ratio says
    // nothing about how the scheme handles the array's values.
    if sample.all_invalid {
        return Ok((EstimateScore::ZeroBytes, None));
    }

    let whole_input = uses_whole_input(data, &compress_ctx);
    // A trial over the whole array that is not itself a subsample measures the real output.
    let exact = whole_input && !compress_ctx.is_sample();
    let error_ctx = trace::enabled_error_context(&compress_ctx);
    // Only mark the trial as a sample when `sample.data` is actually a subsample; otherwise this
    // compresses the full input directly, so schemes and their children should run in normal mode
    // and the winner can be reused without re-encoding.
    let trial_ctx = if whole_input {
        compress_ctx.clone()
    } else {
        compress_ctx.with_sampling()
    };

    let compressed =
        match compressor.compress_with_scheme(scheme, &sample.data, &trial_ctx, exec_ctx) {
            Ok(compressed) => compressed,
            Err(err) => {
                trace::sample_compress_failed(scheme.id(), error_ctx.as_ref(), &err);
                return Err(err);
            }
        };

    let fixed = scheme.fixed_nbytes(&compressed);
    let after = if fixed == 0 || whole_input || sample.data.array().len() >= data.array().len() {
        compressed.nbytes()
    } else {
        let sample_chunks = scheme.fixed_nbytes_chunks(&sample.data, exec_ctx)?;
        let full_chunks = scheme.fixed_nbytes_chunks(data, exec_ctx)?;
        amortize_fixed_nbytes(
            compressed.nbytes(),
            fixed,
            sample_chunks,
            full_chunks,
            sample.data.array().len(),
            data.array().len(),
        )
    };
    let score = if exact && after == 0 && sample.before > 0 {
        // A zero-byte output is then the real result rather than a sample that missed the array's
        // values. No output is smaller, so score it above every other ratio.
        EstimateScore::FiniteCompression(f64::MAX)
    } else {
        EstimateScore::from_sample_sizes(sample.before, after)
    };

    if matches!(score, EstimateScore::ZeroBytes) {
        trace::zero_byte_sample_result(scheme.id(), sample.before);
    }

    // When `whole_input` is true, `sample.data` is the whole `data` and `trial_ctx` equals
    // `compress_ctx`, so `compressed` is already the exact output for `data`.
    let reusable = whole_input.then_some(compressed);
    Ok((score, reusable))
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    use rstest::rstest;
    use vortex_array::ArrayId;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::Chunked;
    use vortex_array::arrays::Constant;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinViewArray;
    use vortex_array::arrays::chunked::ChunkedArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use super::*;
    use crate::scheme::CompressionEstimate;
    use crate::scheme::DeferredEstimate;
    use crate::scheme::Encoded;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    #[test]
    fn sample_is_deterministic() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        // Create a deterministic array with linear-with-noise pattern
        let values: Vec<i64> = (0i64..100_000).map(|i| i + (i * 7 + 3) % 11).collect();

        let array =
            PrimitiveArray::new(Buffer::from_iter(values), Validity::NonNullable).into_array();

        let first = sample(&array, SAMPLE_SIZE, SAMPLE_COUNT);
        for _ in 0..10 {
            let again = sample(&array, SAMPLE_SIZE, SAMPLE_COUNT);
            assert_eq!(first.nbytes(), again.nbytes());
            assert_arrays_eq!(&first, &again, &mut ctx);
        }
        Ok(())
    }

    /// Returns the lengths of the slices a sample joined.
    fn sampled_slice_lens(sampled: &ArrayRef) -> Vec<usize> {
        sampled
            .as_::<Chunked>()
            .iter_chunks()
            .map(|chunk| chunk.len())
            .collect()
    }

    #[rstest]
    // 1% of a million rows is ten chunks, enough to sample as aligned chunks, whatever the dtype.
    #[case::long_ints(PrimitiveArray::from_iter(0..1_000_000u32).into_array(), 1024, 10_240)]
    #[case::long_floats(
        PrimitiveArray::from_iter((0..1_000_000u32).map(|i| i as f32)).into_array(),
        1024,
        10_240
    )]
    // 1% of 200,000 rows is two chunks, too few, so the sample takes short runs.
    #[case::short_ints(PrimitiveArray::from_iter(0..200_000u32).into_array(), 64, 2048)]
    #[case::long_bools(
        BoolArray::from_iter((0..1_000_000).map(|i| i % 3 == 0)).into_array(),
        1024,
        10_240
    )]
    #[case::long_strings(
        VarBinViewArray::from_iter_str((0..1_000_000).map(|i| if i % 2 == 0 { "a" } else { "b" }))
            .into_array(),
        1024,
        10_240
    )]
    #[case::short_bools(
        BoolArray::from_iter((0..200_000).map(|i| i % 3 == 0)).into_array(),
        64,
        2048
    )]
    fn sample_rows_shape(
        #[case] array: ArrayRef,
        #[case] slice_len: usize,
        #[case] sample_len: usize,
    ) {
        let sampled = sample_rows(&array);
        assert_eq!(sampled.len(), sample_len);
        assert!(
            sampled_slice_lens(&sampled)
                .iter()
                .all(|&len| len == slice_len)
        );
    }

    #[test]
    fn aligned_chunk_slices_are_whole_aligned_and_spread() {
        let slices = aligned_chunk_slices(100 * 1024 + 7, 1024, 4).unwrap();
        assert_eq!(slices.len(), 4);
        for (i, &(start, end)) in slices.iter().enumerate() {
            assert_eq!(start % 1024, 0);
            assert_eq!(end - start, 1024);
            // One chunk from each quarter of the 100 full chunks; the partial tail is excluded.
            assert!((i * 25 * 1024..(i + 1) * 25 * 1024).contains(&start));
        }
    }

    #[test]
    fn aligned_chunks_need_more_full_chunks_than_requested() {
        assert!(aligned_chunk_slices(4 * 1024 + 1023, 1024, 4).is_none());
        assert!(aligned_chunk_slices(5 * 1024, 1024, 4).is_some());
    }

    #[test]
    fn sample_aligned_chunks_matches_source_rows() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let len = 64 * 1024;
        let array = PrimitiveArray::new(
            Buffer::from_iter(0..u32::try_from(len)?),
            Validity::NonNullable,
        )
        .into_array();

        let sampled = sample_aligned_chunks(&array, 1024, 4).unwrap();
        assert_eq!(sampled.len(), 4 * 1024);

        let chunks = aligned_chunk_slices(len, 1024, 4)
            .unwrap()
            .into_iter()
            .map(|(start, end)| array.slice(start..end))
            .collect::<VortexResult<Vec<_>>>()?;
        let expected = ChunkedArray::try_new(chunks, array.dtype().clone())?.into_array();
        assert_arrays_eq!(sampled, expected, &mut ctx);
        Ok(())
    }

    #[test]
    fn small_array_reuses_full_input_sample_without_reencoding() -> VortexResult<()> {
        static ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SAW_SAMPLE_CTX: AtomicBool = AtomicBool::new(false);

        #[derive(Debug)]
        struct CountingSampleScheme;

        impl Scheme for CountingSampleScheme {
            fn scheme_name(&self) -> &'static str {
                "vortex.test.counting_sample"
            }

            fn matches(&self, canonical: &Canonical) -> bool {
                canonical.dtype().is_int()
            }

            fn produced_encodings(&self) -> Vec<ArrayId> {
                Vec::new()
            }

            fn expected_compression_ratio(
                &self,
                _data: &ArrayAndStats,
                _compress_ctx: CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> CompressionEstimate {
                CompressionEstimate::Deferred(DeferredEstimate::Sample)
            }

            fn encode(
                &self,
                data: &ArrayAndStats,
                compress_ctx: &CompressorContext,
                _exec_ctx: &mut ExecutionCtx,
            ) -> VortexResult<Encoded> {
                ENCODE_CALLS.fetch_add(1, Ordering::Relaxed);
                if compress_ctx.is_sample() {
                    SAW_SAMPLE_CTX.store(true, Ordering::Relaxed);
                }
                Ok(Encoded::leaf(
                    ConstantArray::new(0u32, data.array().len()).into_array(),
                ))
            }
        }

        let mut ctx = SESSION.create_execution_ctx();
        let compressor = CascadingCompressor::new(vec![&CountingSampleScheme]);

        // Arrays at or below the 1,024-row sample threshold are compressed once directly in normal
        // mode and reused when selected.
        ENCODE_CALLS.store(0, Ordering::Relaxed);
        SAW_SAMPLE_CTX.store(false, Ordering::Relaxed);
        let small = PrimitiveArray::from_iter(0..512u32).into_array();
        let compressed = compressor.compress(&small, &mut ctx)?;
        assert!(compressed.is::<Constant>(), "{}", compressed.encoding_id());
        assert_eq!(ENCODE_CALLS.load(Ordering::Relaxed), 1);
        assert!(!SAW_SAMPLE_CTX.load(Ordering::Relaxed));

        // Larger arrays subsample first (`is_sample = true`) and then encode the full input once.
        ENCODE_CALLS.store(0, Ordering::Relaxed);
        SAW_SAMPLE_CTX.store(false, Ordering::Relaxed);
        let large = PrimitiveArray::from_iter(0..4_096u32).into_array();
        let compressed = compressor.compress(&large, &mut ctx)?;
        assert!(compressed.is::<Constant>(), "{}", compressed.encoding_id());
        assert_eq!(ENCODE_CALLS.load(Ordering::Relaxed), 2);
        assert!(SAW_SAMPLE_CTX.load(Ordering::Relaxed));

        Ok(())
    }
}
