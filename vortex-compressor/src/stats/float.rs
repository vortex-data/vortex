// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Float compression statistics.

use std::hash::Hash;

use num_traits::Float;
use rustc_hash::FxBuildHasher;
use vortex_array::ExecutionCtx;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::primitive::NativeValue;
use vortex_array::dtype::NativePType;
use vortex_array::dtype::PType;
use vortex_array::dtype::half::f16;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_error::vortex_panic;
use vortex_utils::aliases::hash_map::HashMap;

use super::GenerateStatsOptions;
use super::chunks::count_transitions;
use super::chunks::for_each_chunk;

/// Information about the distinct values in a float array.
#[derive(Debug, Clone)]
pub struct DistinctInfo<T> {
    /// The unique values and their occurrences.
    distinct_values: HashMap<NativeValue<T>, u32, FxBuildHasher>,
    /// The count of unique values. This _must_ be non-zero.
    distinct_count: u32,
}

impl<T> DistinctInfo<T> {
    /// Returns a reference to the distinct values map.
    pub fn distinct_values(&self) -> &HashMap<NativeValue<T>, u32, FxBuildHasher> {
        &self.distinct_values
    }
}

/// Typed statistics for a specific float type.
#[derive(Debug, Clone)]
pub struct TypedStats<T> {
    /// Distinct value information, or `None` if not computed.
    distinct: Option<DistinctInfo<T>>,
}

impl<T> TypedStats<T> {
    /// Returns the distinct value information, if computed.
    pub fn distinct(&self) -> Option<&DistinctInfo<T>> {
        self.distinct.as_ref()
    }
}

/// Type-erased container for one of the [`TypedStats`] variants.
#[derive(Debug, Clone)]
pub enum ErasedStats {
    /// Stats for `f16` arrays.
    F16(TypedStats<f16>),
    /// Stats for `f32` arrays.
    F32(TypedStats<f32>),
    /// Stats for `f64` arrays.
    F64(TypedStats<f64>),
}

impl ErasedStats {
    /// Get the count of distinct values, if we have computed it already.
    fn distinct_count(&self) -> Option<u32> {
        match self {
            ErasedStats::F16(x) => x.distinct.as_ref().map(|d| d.distinct_count),
            ErasedStats::F32(x) => x.distinct.as_ref().map(|d| d.distinct_count),
            ErasedStats::F64(x) => x.distinct.as_ref().map(|d| d.distinct_count),
        }
    }
}

/// Implements `From<TypedStats<$T>>` for [`ErasedStats`].
macro_rules! impl_from_typed {
    ($T:ty, $variant:path) => {
        impl From<TypedStats<$T>> for ErasedStats {
            fn from(typed: TypedStats<$T>) -> Self {
                $variant(typed)
            }
        }
    };
}

impl_from_typed!(f16, ErasedStats::F16);
impl_from_typed!(f32, ErasedStats::F32);
impl_from_typed!(f64, ErasedStats::F64);

/// Array of floating-point numbers and relevant stats for compression.
#[derive(Debug, Clone)]
pub struct FloatStats {
    /// Cache for `validity.false_count()`.
    null_count: u32,
    /// Cache for `validity.true_count()`.
    value_count: u32,
    /// The average run length.
    average_run_length: u32,
    /// Type-erased typed statistics.
    erased: ErasedStats,
}

impl FloatStats {
    /// Generates stats, returning an error on failure.
    fn generate_opts_fallible(
        input: &PrimitiveArray,
        opts: GenerateStatsOptions,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Self> {
        match input.ptype() {
            PType::F16 => typed_float_stats::<f16>(input, opts.count_distinct_values, ctx),
            PType::F32 => typed_float_stats::<f32>(input, opts.count_distinct_values, ctx),
            PType::F64 => typed_float_stats::<f64>(input, opts.count_distinct_values, ctx),
            _ => {
                vortex_panic!("cannot generate FloatStats from ptype {}", input.ptype())
            }
        }
    }

    /// Get the count of distinct values, if we have computed it already.
    pub fn distinct_count(&self) -> Option<u32> {
        self.erased.distinct_count()
    }
}

impl FloatStats {
    /// Generates stats with default options.
    pub fn generate(input: &PrimitiveArray, ctx: &mut ExecutionCtx) -> Self {
        Self::generate_opts(input, GenerateStatsOptions::default(), ctx)
    }

    /// Generates stats with provided options.
    pub fn generate_opts(
        input: &PrimitiveArray,
        opts: GenerateStatsOptions,
        ctx: &mut ExecutionCtx,
    ) -> Self {
        Self::generate_opts_fallible(input, opts, ctx)
            .vortex_expect("FloatStats::generate_opts should not fail")
    }

    /// Returns the number of null values.
    pub fn null_count(&self) -> u32 {
        self.null_count
    }

    /// Returns the number of non-null values.
    pub fn value_count(&self) -> u32 {
        self.value_count
    }

    /// Returns the average run length.
    pub fn average_run_length(&self) -> u32 {
        self.average_run_length
    }

    /// Returns the type-erased typed statistics.
    pub fn erased(&self) -> &ErasedStats {
        &self.erased
    }
}

/// Computes typed float statistics for a specific float type.
fn typed_float_stats<T: NativePType + Float>(
    array: &PrimitiveArray,
    count_distinct_values: bool,
    ctx: &mut ExecutionCtx,
) -> VortexResult<FloatStats>
where
    NativeValue<T>: Hash + Eq,
    TypedStats<T>: Into<ErasedStats>,
{
    // Special case: empty array.
    if array.is_empty() {
        return Ok(FloatStats {
            null_count: 0,
            value_count: 0,
            average_run_length: 0,
            erased: TypedStats { distinct: None }.into(),
        });
    }

    if array.all_invalid(ctx)? {
        return Ok(FloatStats {
            null_count: u32::try_from(array.len())?,
            value_count: 0,
            average_run_length: 0,
            erased: TypedStats {
                distinct: Some(DistinctInfo {
                    distinct_values: HashMap::with_capacity_and_hasher(0, FxBuildHasher),
                    distinct_count: 0,
                }),
            }
            .into(),
        });
    }

    let null_count = array
        .statistics()
        .compute_null_count(ctx)
        .ok_or_else(|| vortex_err!("Failed to compute null_count"))?;
    let value_count = u32::try_from(array.len() - null_count)?;
    let null_count = u32::try_from(null_count)?;

    let mut distinct_values = if count_distinct_values {
        HashMap::with_capacity_and_hasher(array.len() / 2, FxBuildHasher)
    } else {
        HashMap::with_hasher(FxBuildHasher)
    };

    let validity = array
        .as_ref()
        .validity()?
        .execute_mask(array.as_ref().len(), ctx)?;

    let mut runs: u32 = 1;
    let head_idx = validity
        .first()
        .vortex_expect("All null masks have been handled before");
    let buff = array.to_buffer::<T>();
    let mut prev = buff[head_idx];

    // The nulls before the head are skipped, so the loop can start at 0.
    for_each_chunk(buff.as_slice(), &validity, |chunk, valid| match valid {
        // All nulls -> no stats to update.
        0 => {}
        u64::MAX => {
            if count_distinct_values {
                for &value in chunk {
                    *distinct_values.entry(NativeValue(value)).or_insert(0) += 1;
                }
            }
            runs += u32::from(count_transitions(&prev, chunk));
            prev = chunk[63];
        }
        // Gather the valid values first so transitions are counted branch-free over valid rows.
        _ => {
            let mut gathered = *chunk;
            let mut n = 0;
            let mut bits = valid;
            while bits != 0 {
                gathered[n] = chunk[bits.trailing_zeros() as usize];
                n += 1;
                bits &= bits - 1;
            }
            let gathered = &gathered[..n];
            if count_distinct_values {
                for &value in gathered {
                    *distinct_values.entry(NativeValue(value)).or_insert(0) += 1;
                }
            }
            runs += u32::from(count_transitions(&prev, gathered));
            prev = gathered[n - 1];
        }
    });

    let distinct = count_distinct_values.then(|| DistinctInfo {
        distinct_count: u32::try_from(distinct_values.len())
            .vortex_expect("more than u32::MAX distinct values"),
        distinct_values,
    });

    Ok(FloatStats {
        null_count,
        value_count,
        average_run_length: value_count / runs,
        erased: TypedStats { distinct }.into(),
    })
}

#[cfg(test)]
mod tests {
    use std::iter;
    use std::sync::LazyLock;

    use hegel::TestCase;
    use hegel::generators as gs;
    use rstest::rstest;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::primitive::NativeValue;
    use vortex_array::dtype::NativePType;
    use vortex_array::validity::Validity;
    use vortex_buffer::BitBuffer;
    use vortex_buffer::Buffer;
    use vortex_buffer::buffer;
    use vortex_error::VortexExpect;
    use vortex_session::VortexSession;
    use vortex_utils::aliases::hash_map::HashMap;

    use super::ErasedStats;
    use super::FloatStats;
    use crate::stats::GenerateStatsOptions;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(VortexSession::empty);

    fn check_float_stats_against_naive(
        values: Vec<f64>,
        valid: Option<Vec<bool>>,
        mask_offset: usize,
        count_distinct_values: bool,
    ) {
        let mut distinct: HashMap<NativeValue<f64>, u32> = HashMap::new();
        let mut runs = 0u32;
        let mut prev: Option<f64> = None;
        let mut value_count = 0u32;
        for (i, &value) in values.iter().enumerate() {
            let is_valid = valid.as_ref().is_none_or(|v| v[i]);
            if !is_valid {
                continue;
            }
            value_count += 1;
            *distinct.entry(NativeValue(value)).or_insert(0) += 1;
            if prev.replace(value).is_none_or(|p| !p.is_eq(value)) {
                runs += 1;
            }
        }
        let null_count = u32::try_from(values.len()).vortex_expect("fits u32") - value_count;

        let validity = match valid {
            None => Validity::NonNullable,
            Some(bits) => Validity::from(
                BitBuffer::from_iter(iter::repeat_n(false, mask_offset).chain(bits))
                    .slice(mask_offset..),
            ),
        };
        let array = PrimitiveArray::new(Buffer::from(values), validity);
        let mut ctx = SESSION.create_execution_ctx();
        let stats = FloatStats::generate_opts(
            &array,
            GenerateStatsOptions {
                count_distinct_values,
            },
            &mut ctx,
        );

        assert_eq!(stats.value_count, value_count);
        assert_eq!(stats.null_count, null_count);
        if value_count > 0 {
            assert_eq!(stats.average_run_length, value_count / runs);
            if count_distinct_values {
                assert_eq!(
                    stats.distinct_count(),
                    Some(u32::try_from(distinct.len()).vortex_expect("fits u32"))
                );
                let ErasedStats::F64(typed) = stats.erased() else {
                    panic!("expected f64 stats");
                };
                let actual: HashMap<NativeValue<f64>, u32> = typed
                    .distinct()
                    .vortex_expect("distinct computed")
                    .distinct_values()
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                assert_eq!(actual, distinct);
            } else {
                assert_eq!(stats.distinct_count(), None);
            }
        } else {
            assert_eq!(stats.average_run_length, 0);
        }
    }

    #[vortex_hegel::test(test_cases = 30, print_blob = true)]
    fn test_float_stats_matches_naive_reference(tc: TestCase) {
        const POOL: [f64; 8] = [
            0.0,
            -0.0,
            1.5,
            -2.25,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
        ];
        let len = match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => tc.draw(gs::integers::<usize>().min_value(1).max_value(16)),
            1 => tc.draw(gs::integers::<usize>().min_value(60).max_value(72)),
            _ => tc.draw(gs::integers::<usize>().min_value(128).max_value(260)),
        };
        let run_len = tc.draw(gs::sampled_from(&[1usize, 3, 64, 100]));
        let values: Vec<f64> = (0..len)
            .map(|i| {
                if tc.draw(gs::integers::<u8>().max_value(7)) == 0 {
                    tc.draw(gs::sampled_from(&POOL))
                } else {
                    POOL[(i / run_len) % POOL.len()]
                }
            })
            .collect();

        let valid = tc.draw(gs::booleans()).then(|| {
            let null_every = tc.draw(gs::sampled_from(&[2usize, 3, 7, 97]));
            let null_chunks = tc.draw(gs::booleans());
            (0..len)
                .map(|i| i % null_every != 0 && !(null_chunks && (64..192).contains(&i)))
                .collect()
        });
        let mask_offset = tc.draw(gs::integers::<usize>().max_value(7));
        let count_distinct = tc.draw(gs::booleans());
        check_float_stats_against_naive(values, valid, mask_offset, count_distinct);
    }

    #[test]
    fn test_float_stats_edge_cases() {
        let mut ctx = SESSION.create_execution_ctx();
        let opts = GenerateStatsOptions {
            count_distinct_values: true,
        };

        // Single NaN and consecutive NaNs must not inflate run count (V2-224).
        let single_nan = PrimitiveArray::new(buffer![f64::NAN], Validity::NonNullable);
        let stats = FloatStats::generate_opts(&single_nan, opts, &mut ctx);
        assert_eq!(stats.value_count, 1);
        assert_eq!(stats.average_run_length, 1);
        assert_eq!(stats.distinct_count(), Some(1));

        let two_nans = PrimitiveArray::new(buffer![f64::NAN, f64::NAN], Validity::NonNullable);
        let stats = FloatStats::generate_opts(&two_nans, opts, &mut ctx);
        assert_eq!(stats.average_run_length, 2);
        assert_eq!(stats.distinct_count(), Some(1));

        // -0.0 and +0.0 stay distinct runs and distinct values.
        let zeros = PrimitiveArray::new(buffer![-0.0f64, 0.0, -0.0], Validity::NonNullable);
        let stats = FloatStats::generate_opts(&zeros, opts, &mut ctx);
        assert_eq!(stats.average_run_length, 1);
        assert_eq!(stats.distinct_count(), Some(2));

        // Empty and all-null arrays hit the early-return branches without inspecting values.
        let empty = PrimitiveArray::new(Buffer::<f64>::empty(), Validity::NonNullable);
        let stats = FloatStats::generate_opts(&empty, opts, &mut ctx);
        assert_eq!(stats.value_count, 0);
        assert_eq!(stats.null_count, 0);
        assert_eq!(stats.average_run_length, 0);
        assert_eq!(stats.distinct_count(), None);

        let all_null = PrimitiveArray::new(buffer![1.0f64, f64::NAN], Validity::AllInvalid);
        let stats = FloatStats::generate_opts(&all_null, opts, &mut ctx);
        assert_eq!(stats.value_count, 0);
        assert_eq!(stats.null_count, 2);
        assert_eq!(stats.average_run_length, 0);
        assert_eq!(stats.distinct_count(), Some(0));

        // Leading null, all-null middle chunk, and mid-byte mask offset.
        let values: Vec<f64> = (0..200)
            .map(|i| if i == 1 { f64::NAN } else { 1.0 })
            .collect();
        let valid: Vec<bool> = (0..200)
            .map(|i| i != 0 && !(64..128).contains(&i))
            .collect();
        check_float_stats_against_naive(values, Some(valid), 5, true);
    }

    /// Checks the chunked loop deterministically at chunk boundaries (`63`, `64`, `65`) and
    /// multi-chunk tail (`64 * 20 + 17`) across run lengths and null patterns.
    #[rstest]
    fn test_float_stats_boundary_lengths(
        #[values(63, 64, 65, 64 * 20 + 17)] len: u32,
        #[values(1, 3, 64, 100)] run_len: u32,
    ) {
        let values: Vec<f64> = (0..len).map(|i| f64::from((i / run_len) % 16)).collect();
        check_float_stats_against_naive(values.clone(), None, 0, true);

        let valid_sparse: Vec<bool> = (0..len).map(|i| i % 97 != 0).collect();
        check_float_stats_against_naive(values.clone(), Some(valid_sparse), 5, true);

        let valid_dense_null_chunks: Vec<bool> = (0..len)
            .map(|i| i % 3 != 0 && !(64..192).contains(&i))
            .collect();
        check_float_stats_against_naive(values, Some(valid_dense_null_chunks), 5, true);
    }
}
