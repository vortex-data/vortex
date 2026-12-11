// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Strided vertical delta compression scheme for integers.

use vortex_array::ArrayId;
use vortex_array::ArrayView;
use vortex_array::Canonical;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VTable;
use vortex_array::arrays::Primitive;
use vortex_array::dtype::NativePType;
use vortex_array::match_each_integer_ptype;
use vortex_compressor::scheme::ChildSelection;
use vortex_compressor::scheme::CompressionEstimate;
use vortex_compressor::scheme::DeferredEstimate;
use vortex_compressor::scheme::DescendantExclusion;
use vortex_compressor::scheme::EstimateVerdict;
use vortex_error::VortexResult;
use vortex_strided::StridedDelta;
use vortex_strided::StridedDeltaArraySlotsExt;
use vortex_strided::strided_delta_encode;

use super::DeltaScheme;
use super::SequenceScheme;
use crate::ArrayAndStats;
use crate::Child;
use crate::CompressorContext;
use crate::Encoded;
use crate::Scheme;
use crate::SchemeExt;

/// Common small periodic strides probed when no structural stride hint is present.
const PROBE_STRIDES: &[usize] = &[2, 3, 4, 7, 8, 12, 16, 24, 32, 60, 64];

/// Maximum number of leading elements inspected by the 1D periodicity probe.
const PROBE_WINDOW: usize = 512;

/// Minimum bit-width reduction (in bits/element) required for the 1D periodicity probe
/// to emit a candidate stride when no structural hint was provided.
const PROBE_MIN_BIT_SAVINGS: f64 = 2.0;

/// Target element count for the stride-preserving contiguous trial sample.
const TARGET_SAMPLE_ELEMS: usize = 16_384;

/// Strided vertical delta encoding for 2D / periodic integer arrays.
///
/// Computes `delta[i] = val[i].wrapping_sub(val[i - stride])` and cascades the residual
/// array through downstream integer schemes (such as ZigZag, BitPacked, FoR, or Pco) while
/// compressing the array's validity independently (e.g. with [`StridedXorScheme`]).
///
/// [`StridedXorScheme`]: crate::schemes::boolean::StridedXorScheme
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct StridedDeltaScheme;

impl Scheme for StridedDeltaScheme {
    fn scheme_name(&self) -> &'static str {
        "vortex.int.strided_delta"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_int()
    }

    fn produced_encodings(&self) -> Vec<ArrayId> {
        vec![StridedDelta.id()]
    }

    /// Children: deltas=0.
    fn num_children(&self) -> usize {
        1
    }

    /// Vertical deltas are not monotonically increasing, so skip sequential delta and sequence
    /// encodings on the residual child.
    fn descendant_exclusions(&self) -> Vec<DescendantExclusion> {
        vec![
            DescendantExclusion {
                excluded: DeltaScheme::new(1.0).id(),
                children: ChildSelection::One(0),
            },
            DescendantExclusion {
                excluded: SequenceScheme.id(),
                children: ChildSelection::One(0),
            },
        ]
    }

    fn expected_compression_ratio(
        &self,
        data: &ArrayAndStats,
        compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        // Vertical deltas have the same byte width as the input until a child scheme compresses
        // them.
        if compress_ctx.finished_cascading() {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        }

        let primitive = data.array_as_primitive();
        let Some(stride) = resolve_int_stride(primitive, &compress_ctx) else {
            return CompressionEstimate::Verdict(EstimateVerdict::Skip);
        };

        let scheme = *self;
        CompressionEstimate::Deferred(DeferredEstimate::Callback(Box::new(
            move |compressor, data, _threshold, compress_ctx, exec_ctx| {
                let len = data.array_len();
                let sample_rows = (TARGET_SAMPLE_ELEMS / stride).clamp(4, 32);
                let sample_len = (sample_rows * stride).min(len);

                let (sample_array, sample_ctx) = if sample_len < len {
                    let sliced = data
                        .array()
                        .slice(0..sample_len)?
                        .execute::<Canonical>(exec_ctx)?
                        .into_array();
                    (sliced, compress_ctx.with_sampling())
                } else {
                    (data.array().clone(), compress_ctx.with_trial())
                };

                let sample_before = sample_array.nbytes();
                if sample_before == 0 {
                    return Ok(EstimateVerdict::Skip);
                }

                let sample_data =
                    ArrayAndStats::new(sample_array, sample_ctx.merged_stats_options());
                let encoded = encode_with_stride(&scheme, &sample_data, stride, exec_ctx)?;
                let compressed =
                    compressor.compress_encoded(scheme.id(), encoded, &sample_ctx, exec_ctx)?;
                let sample_after = compressed.nbytes();
                if sample_after == 0 || sample_after >= sample_before {
                    return Ok(EstimateVerdict::Skip);
                }
                Ok(EstimateVerdict::Ratio(
                    sample_before as f64 / sample_after as f64,
                ))
            },
        )))
    }

    fn encode(
        &self,
        data: &ArrayAndStats,
        compress_ctx: &CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<Encoded> {
        let primitive = data.array_as_primitive();
        let Some(stride) = resolve_int_stride(primitive, compress_ctx) else {
            return Ok(Encoded::leaf(data.array().clone()));
        };
        encode_with_stride(self, data, stride, exec_ctx)
    }
}

fn encode_with_stride(
    scheme: &StridedDeltaScheme,
    data: &ArrayAndStats,
    stride: usize,
    exec_ctx: &mut ExecutionCtx,
) -> VortexResult<Encoded> {
    let primitive = data.array_as_primitive().into_owned();
    let encoded = strided_delta_encode(&primitive, stride, 0, exec_ctx)?;
    let deltas = encoded.deltas().clone();
    let validity = primitive.validity()?;
    let len = primitive.len();
    Ok(Encoded::new(
        vec![Child::new(scheme, 0, deltas)],
        Vec::new(),
        move |children, _exec_ctx| {
            let [deltas] = children.compressed()?;
            let validity = children.validity()?;
            StridedDelta::try_new(deltas, stride, 0, 0, len, validity).map(IntoArray::into_array)
        },
    )
    .with_validity(validity))
}

/// Resolves the candidate stride for `primitive`: uses `compress_ctx.stride_hint()` when
/// available, or runs a fast bounded periodicity probe on flat 1D arrays.
fn resolve_int_stride(
    primitive: ArrayView<'_, Primitive>,
    compress_ctx: &CompressorContext,
) -> Option<usize> {
    let len = primitive.len();
    if let Some(hint) = compress_ctx.stride_hint() {
        return (hint >= 2 && len >= hint.saturating_mul(2)).then_some(hint);
    }

    // Avoid probing during sub-sample trials, on cascaded children (e.g. DecimalByteParts,
    // Dict codes, or List offsets), or on short arrays.
    if compress_ctx.is_sample()
        || !compress_ctx.cascade_history().is_empty()
        || len < PROBE_WINDOW * 2
    {
        return None;
    }

    detect_periodic_int_stride(primitive)
}

/// Probes a small set of common periodic strides on the leading window of `primitive`.
/// Returns `Some(stride)` only if it reduces average ZigZag residual bit-width by at least
/// `PROBE_MIN_BIT_SAVINGS` compared to both raw values and stride-1 deltas.
fn detect_periodic_int_stride(primitive: ArrayView<'_, Primitive>) -> Option<usize> {
    let window = primitive.len().min(PROBE_WINDOW);
    match_each_integer_ptype!(primitive.ptype(), |T| {
        probe_typed::<T>(&primitive.as_slice::<T>()[..window])
    })
}

fn zigzag_bits(val: i128) -> u32 {
    let zz = ((val << 1) ^ (val >> 127)) as u128;
    128 - zz.leading_zeros()
}

fn avg_delta_bits<T: NativePType>(slice: &[T], stride: usize) -> f64
where
    i128: From<T>,
{
    let count = slice.len().saturating_sub(stride);
    if count == 0 {
        return f64::INFINITY;
    }
    let total_bits: u64 = slice[stride..]
        .iter()
        .zip(slice[..count].iter())
        .map(|(&c, &p)| {
            // Compute signed difference in i128 to measure magnitude consistently for both
            // signed and unsigned types.
            let diff = i128::from(c) - i128::from(p);
            u64::from(zigzag_bits(diff))
        })
        .sum();
    total_bits as f64 / count as f64
}

fn probe_typed<T: NativePType>(slice: &[T]) -> Option<usize>
where
    i128: From<T>,
{
    let raw_bits: f64 = slice
        .iter()
        .map(|&v| u64::from(zigzag_bits(i128::from(v))))
        .sum::<u64>() as f64
        / slice.len() as f64;
    let baseline = raw_bits.min(avg_delta_bits(slice, 1));

    let mut best_stride = None;
    let mut best_bits = baseline - PROBE_MIN_BIT_SAVINGS;
    for &stride in PROBE_STRIDES {
        if slice.len() < stride * 3 {
            continue;
        }
        let bits = avg_delta_bits(slice, stride);
        if bits < best_bits {
            best_bits = bits;
            best_stride = Some(stride);
        }
    }
    best_stride
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::FixedSizeList;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::List;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::Struct;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::fixed_size_list::FixedSizeListArraySlotsExt;
    use vortex_array::arrays::list::ListArraySlotsExt;
    use vortex_array::arrays::struct_::StructArrayExt;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::FieldNames;
    use vortex_array::validity::Validity;
    use vortex_buffer::Buffer;
    use vortex_compressor::CascadingCompressor;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;
    use vortex_strided::StridedDelta;
    use vortex_strided::StridedDeltaArrayExt;
    use vortex_strided::StridedDeltaArraySlotsExt;
    use vortex_strided::StridedXor;
    use vortex_strided::StridedXorArrayExt;

    use crate::schemes::boolean::BoolRunEndScheme;
    use crate::schemes::boolean::BoolSparseScheme;
    use crate::schemes::boolean::StridedXorScheme;
    use crate::schemes::integer::BITPACKING_V1;
    use crate::schemes::integer::DeltaScheme;
    use crate::schemes::integer::FOR_V1;
    use crate::schemes::integer::RunEndScheme;
    use crate::schemes::integer::SparseScheme;
    use crate::schemes::integer::StridedDeltaScheme;
    use crate::schemes::integer::ZigZagScheme;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty();
        vortex_fastlanes::initialize(&session);
        vortex_sparse::initialize(&session);
        vortex_strided::initialize(&session);
        vortex_zigzag::initialize(&session);
        session
    });

    fn test_compressor() -> CascadingCompressor {
        static DELTA: DeltaScheme = DeltaScheme::new(1.25);
        CascadingCompressor::new(vec![
            &BoolRunEndScheme,
            &BoolSparseScheme,
            &StridedXorScheme,
            &FOR_V1,
            &ZigZagScheme,
            &BITPACKING_V1,
            &SparseScheme,
            &RunEndScheme,
            &DELTA,
            &StridedDeltaScheme,
        ])
    }

    #[test]
    fn fixed_size_list_uses_strided_delta_and_strided_xor_validity() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let stride = 128usize;
        let rows = 64usize;
        let total = stride * rows;

        // Each column has its own baseline value (0..128000) and tiny vertical jitter (-1..=1),
        // plus column-correlated validity with ~1% vertical flips.
        let values: Vec<Option<i32>> = (0..total)
            .map(|i| {
                let col = i % stride;
                let row = i / stride;
                let base_valid = !col.is_multiple_of(4);
                let flip = (row * 131 + col * 17).is_multiple_of(101);
                (base_valid ^ flip).then(|| {
                    let jitter = ((row * 7 + col * 3) % 3) as i32 - 1;
                    (col as i32) * 1000 + jitter
                })
            })
            .collect();

        let elems = PrimitiveArray::from_option_iter(values).into_array();
        let fsl = FixedSizeListArray::try_new(elems, stride as u32, Validity::NonNullable, rows)?
            .into_array();

        let compressed = test_compressor().compress(&fsl, &mut ctx)?;
        assert_arrays_eq!(compressed, fsl, &mut ctx);

        let fsl_out = compressed.as_::<FixedSizeList>();
        let elems_out = fsl_out.elements();
        assert!(
            elems_out.is::<StridedDelta>(),
            "expected StridedDelta, got {}",
            elems_out.encoding_id()
        );
        let sd = elems_out.as_::<StridedDelta>();
        assert_eq!(sd.stride(), stride);

        let validity = sd.validity_child().expect("expected validity child");
        assert!(
            validity.is::<StridedXor>(),
            "expected StridedXor validity, got {}",
            validity.encoding_id()
        );
        assert_eq!(validity.as_::<StridedXor>().stride(), stride);
        Ok(())
    }

    #[test]
    fn uniform_list_of_struct_chooses_stride_independently_per_child() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let stride = 96usize;
        let rows = 64usize;
        let total = stride * rows;

        // Column A (`dp`): vertically correlated values + vertically correlated validity.
        let dp = PrimitiveArray::from_option_iter((0..total).map(|i| {
            let col = i % stride;
            let row = i / stride;
            let valid = !col.is_multiple_of(3) ^ (row * 97 + col * 13).is_multiple_of(113);
            valid.then_some((col as i32) * 500 + ((row % 3) as i32 - 1))
        }))
        .into_array();

        // Column B (`gt`): sparse values (99% zeros, best at stride-1) + vertically correlated
        // validity (best at stride-K XOR).
        let gt = PrimitiveArray::from_option_iter((0..total).map(|i| {
            let col = i % stride;
            let row = i / stride;
            let valid = !col.is_multiple_of(4) ^ (row * 89 + col * 19).is_multiple_of(127);
            let val = if (row * 31 + col * 7).is_multiple_of(100) {
                1i32
            } else {
                0i32
            };
            valid.then_some(val)
        }))
        .into_array();

        let struct_elems = StructArray::try_new(
            FieldNames::from(["dp", "gt"]),
            vec![dp, gt],
            total,
            Validity::NonNullable,
        )?
        .into_array();
        let offsets = PrimitiveArray::new(
            Buffer::from_iter((0..=rows).map(|r| (r * stride) as u32)),
            Validity::NonNullable,
        )
        .into_array();
        let list = ListArray::try_new(struct_elems, offsets, Validity::NonNullable, &mut ctx)?
            .into_array();

        let compressed = test_compressor().compress(&list, &mut ctx)?;
        assert_arrays_eq!(compressed, list, &mut ctx);

        let list_out = compressed.as_::<List>();
        let struct_out = list_out.elements().as_::<Struct>();
        let dp_out = struct_out.unmasked_field(0);
        let gt_out = struct_out.unmasked_field(1);

        assert!(
            dp_out.is::<StridedDelta>(),
            "expected dp to use StridedDelta, got {}",
            dp_out.encoding_id()
        );
        assert!(
            !gt_out.is::<StridedDelta>(),
            "expected sparse gt values to NOT use StridedDelta"
        );
        // `gt`'s validity should still independently pick StridedXor!
        let Validity::Array(gt_valid) = gt_out.validity()? else {
            panic!("expected array-backed validity on gt");
        };
        assert!(
            gt_valid.is::<StridedXor>(),
            "expected gt validity to independently use StridedXor, got {}",
            gt_valid.encoding_id()
        );
        Ok(())
    }

    #[test]
    fn flat_1d_periodic_arrays_detect_stride_automatically() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let period = 24usize;
        let len = period * 128;

        // Flat 1D hourly integer series with distinct per-hour baselines and small daily drift.
        let int_array = PrimitiveArray::from_iter((0..len).map(|i| {
            let hour = i % period;
            let day = i / period;
            (hour as i32) * 2000 + ((day % 3) as i32 - 1)
        }))
        .into_array();

        let compressed_int = test_compressor().compress(&int_array, &mut ctx)?;
        assert_arrays_eq!(compressed_int, int_array, &mut ctx);
        assert!(
            compressed_int.is::<StridedDelta>(),
            "expected flat periodic int array to use StridedDelta, got {}",
            compressed_int.encoding_id()
        );
        assert_eq!(compressed_int.as_::<StridedDelta>().stride(), period);

        // Flat 1D periodic boolean array with genuine period 24 (not a divisor like 3 or 4).
        let bool_array = BoolArray::from_iter((0..len).map(|i| {
            let hour = i % period;
            let day = i / period;
            let base = matches!(hour, 0 | 1 | 5 | 8 | 11 | 14 | 19 | 22);
            let flip = (day * 37 + hour * 11).is_multiple_of(97);
            base ^ flip
        }))
        .into_array();

        let compressed_bool = test_compressor().compress(&bool_array, &mut ctx)?;
        assert_arrays_eq!(compressed_bool, bool_array, &mut ctx);
        assert!(
            compressed_bool.is::<StridedXor>(),
            "expected flat periodic bool array to use StridedXor, got {}",
            compressed_bool.encoding_id()
        );
        assert_eq!(compressed_bool.as_::<StridedXor>().stride(), period);
        Ok(())
    }
}
