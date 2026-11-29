// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! GPU fuzzer module for testing CUDA decompression.
//!
//! Generates arbitrary instances of GPU-supported compressed encodings across lengths spanning
//! warp and FastLanes tile boundaries (`0..=4096`) with optional slicing, then verifies that GPU
//! decompression matches CPU decompression.

use arbitrary::Arbitrary;
use arbitrary::Result;
use arbitrary::Unstructured;
use vortex_array::ArrayRef;
#[cfg(feature = "cuda")]
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::arrays::arbitrary::ArbitraryArray;
use vortex_array::arrays::arbitrary::ArbitraryArrayConfig;
use vortex_array::arrays::arbitrary::ArbitraryWith;
use vortex_array::arrays::dict::ArbitraryDictArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
#[cfg(feature = "zstd")]
use vortex_btrblocks::schemes::binary;
use vortex_btrblocks::schemes::float::ALPRDScheme;
use vortex_btrblocks::schemes::float::ALPScheme;
use vortex_btrblocks::schemes::integer::BitPackingScheme;
use vortex_btrblocks::schemes::integer::DeltaScheme;
use vortex_btrblocks::schemes::integer::FoRScheme;
use vortex_btrblocks::schemes::integer::RunEndScheme;
use vortex_btrblocks::schemes::integer::SequenceScheme;
use vortex_btrblocks::schemes::integer::ZigZagScheme;
use vortex_btrblocks::schemes::string::FSSTScheme;
use vortex_buffer::Buffer;
#[cfg(feature = "cuda")]
use vortex_cuda::CanonicalCudaExt;
#[cfg(feature = "cuda")]
use vortex_cuda::CudaSession;
#[cfg(feature = "cuda")]
use vortex_cuda::executor::CudaArrayExt;
use vortex_error::VortexExpect;
#[cfg(feature = "cuda")]
use vortex_error::vortex_err;

use crate::SESSION;
#[cfg(feature = "cuda")]
use crate::error::Backtrace;
#[cfg(feature = "cuda")]
use crate::error::VortexFuzzError;
#[cfg(feature = "cuda")]
use crate::error::VortexFuzzResult;

/// Maximum array length generated for GPU decompression fuzzing (crosses 1,024 / 2,048 tile
/// boundaries).
pub const GPU_FUZZ_MAX_LEN: usize = 4096;

/// Tile and warp boundary lengths biased in [`arbitrary_gpu_len`].
const GPU_BOUNDARY_LENS: &[usize] = &[
    0, 1, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096,
];

static BITPACKING_V1: BitPackingScheme = BitPackingScheme::v1();
static FOR_V1: FoRScheme = FoRScheme::v1();
static DELTA: DeltaScheme = DeltaScheme::new(1.0);

/// Which GPU-supported encoding to generate.
#[derive(Debug, Clone, Copy)]
pub enum GpuEncodingKind {
    /// Dictionary encoding with GPU take support.
    Dict,
    /// Dictionary whose nullable codes hold arbitrary values, possibly outside the dictionary,
    /// under null positions.
    DictGarbageNullCodes,
    /// Full CUDA-compatible BtrBlocks cascading compression (`only_cuda_compatible`).
    BtrBlocksCuda,
    /// FSST string compression.
    Fsst,
    /// FastLanes BitPacked (v1).
    BitPacked,
    /// Frame-of-Reference (v1) over BitPacked integers.
    FoR,
    /// ZigZag integer encoding.
    ZigZag,
    /// ALP float encoding.
    Alp,
    /// ALP-RD float encoding.
    AlpRd,
    /// RunEnd integer encoding.
    RunEnd,
    /// Sequence arithmetic progression encoding.
    Sequence,
    /// FastLanes Delta encoding.
    Delta,
    /// Zstd binary encoding (buffer-level or array-level).
    #[cfg(feature = "zstd")]
    Zstd,
}

impl<'a> Arbitrary<'a> for GpuEncodingKind {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        #[cfg(feature = "zstd")]
        let max_variant = 12u8;
        #[cfg(not(feature = "zstd"))]
        let max_variant = 11u8;

        match u.int_in_range(0..=max_variant)? {
            0 => Ok(GpuEncodingKind::Dict),
            1 => Ok(GpuEncodingKind::DictGarbageNullCodes),
            2 => Ok(GpuEncodingKind::BtrBlocksCuda),
            3 => Ok(GpuEncodingKind::Fsst),
            4 => Ok(GpuEncodingKind::BitPacked),
            5 => Ok(GpuEncodingKind::FoR),
            6 => Ok(GpuEncodingKind::ZigZag),
            7 => Ok(GpuEncodingKind::Alp),
            8 => Ok(GpuEncodingKind::AlpRd),
            9 => Ok(GpuEncodingKind::RunEnd),
            10 => Ok(GpuEncodingKind::Sequence),
            11 => Ok(GpuEncodingKind::Delta),
            #[cfg(feature = "zstd")]
            12 => Ok(GpuEncodingKind::Zstd),
            _ => unreachable!(),
        }
    }
}

/// Input for the GPU decompression fuzzer.
#[derive(Debug)]
pub struct FuzzCompressGpu {
    pub array: ArrayRef,
}

impl<'a> Arbitrary<'a> for FuzzCompressGpu {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        let kind: GpuEncodingKind = u.arbitrary()?;
        let array = generate_gpu_array(u, kind)?;
        let array = maybe_slice(u, array)?;
        Ok(FuzzCompressGpu { array })
    }
}

fn generate_gpu_array(u: &mut Unstructured<'_>, kind: GpuEncodingKind) -> Result<ArrayRef> {
    let len = arbitrary_gpu_len(u)?;
    generate_gpu_array_with_len(u, kind, len)
}

fn generate_gpu_array_with_len(
    u: &mut Unstructured<'_>,
    kind: GpuEncodingKind,
    len: usize,
) -> Result<ArrayRef> {
    let mut ctx = SESSION.create_execution_ctx();
    match kind {
        GpuEncodingKind::Dict => {
            let dtype = arbitrary_gpu_primitive_dtype(u)?;
            Ok(ArbitraryDictArray::with_dtype(u, &dtype, Some(len))?
                .0
                .into_array())
        }
        GpuEncodingKind::DictGarbageNullCodes => arbitrary_dict_with_garbage_null_codes(u, len),
        GpuEncodingKind::BtrBlocksCuda => {
            let source = arbitrary_gpu_source_array(u, len)?;
            let compressor = BtrBlocksCompressorBuilder::from_session(&SESSION)
                .only_cuda_compatible()
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("BtrBlocksCuda compression on valid source must succeed"))
        }
        GpuEncodingKind::Fsst => {
            let nullability: Nullability = u.arbitrary()?;
            let source = arbitrary_compressible_strings(u, DType::Utf8(nullability), len)?;
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&FSSTScheme)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("FSST compression on valid source must succeed"))
        }
        GpuEncodingKind::BitPacked => {
            let len_u32 = u32::try_from(len).vortex_expect("GPU fuzz length fits in u32");
            let validity = arbitrary_gpu_validity(u, len)?;
            let max_val = u.int_in_range(1u32..=255)?;
            let stride = u.int_in_range(1u32..=37)?;
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len_u32).map(|i| i.wrapping_mul(stride) % max_val)),
                validity,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("BitPacked compression on valid source must succeed"))
        }
        GpuEncodingKind::FoR => {
            let len_i32 = i32::try_from(len).vortex_expect("GPU fuzz length fits in i32");
            let validity = arbitrary_gpu_validity(u, len)?;
            let base: i32 = u.int_in_range(-100_000..=1_000_000)?;
            let span: i32 = u.int_in_range(1..=255)?;
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len_i32).map(|i| base + ((i * 17) % span))),
                validity,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&FOR_V1)
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("FoR compression on valid source must succeed"))
        }
        GpuEncodingKind::ZigZag => {
            let len_i32 = i32::try_from(len).vortex_expect("GPU fuzz length fits in i32");
            let validity = arbitrary_gpu_validity(u, len)?;
            let span: i32 = u.int_in_range(2..=64)?;
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len_i32).map(|i| ((i * 7) % (2 * span)) - span)),
                validity,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&ZigZagScheme)
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("ZigZag compression on valid source must succeed"))
        }
        GpuEncodingKind::Alp => {
            let validity = arbitrary_gpu_validity(u, len)?;
            let scale = match u.int_in_range(0..=2)? {
                0 => 10.0,
                1 => 100.0,
                _ => 1000.0,
            };
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len).map(|i| ((i % 500) as f64) / scale)),
                validity,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&ALPScheme)
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("ALP compression on valid source must succeed"))
        }
        GpuEncodingKind::AlpRd => {
            let validity = arbitrary_gpu_validity(u, len)?;
            let base: f64 = u.int_in_range(1..=100)? as f64;
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len).map(|i| (base + (i as f64) * 0.000_123_456_789).sqrt())),
                validity,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&ALPRDScheme)
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("ALP-RD compression on valid source must succeed"))
        }
        GpuEncodingKind::RunEnd => {
            let len_i32 = i32::try_from(len).vortex_expect("GPU fuzz length fits in i32");
            let validity = arbitrary_gpu_validity(u, len)?;
            let run_len = u.int_in_range(2i32..=64)?;
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len_i32).map(|i| i / run_len)),
                validity,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&RunEndScheme)
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("RunEnd compression on valid source must succeed"))
        }
        GpuEncodingKind::Sequence => {
            let base: i64 = u.int_in_range(-10_000..=10_000)?;
            let step: i64 = u.int_in_range(1..=16)?;
            let source = PrimitiveArray::new(
                Buffer::from_iter((0..len).map(|i| base + (i as i64) * step)),
                Validity::NonNullable,
            )
            .into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&SequenceScheme)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("Sequence compression on valid source must succeed"))
        }
        GpuEncodingKind::Delta => {
            let len_u32 = u32::try_from(len).vortex_expect("GPU fuzz length fits in u32");
            let validity = arbitrary_gpu_validity(u, len)?;
            let base: u32 = u.int_in_range(0..=100_000)?;
            let mut current = base;
            let step_mod = u.int_in_range(1u32..=15)?;
            let values: Vec<u32> = (0..len_u32)
                .map(|i| {
                    current = current.wrapping_add(1 + (i % step_mod));
                    current
                })
                .collect();
            let source = PrimitiveArray::new(Buffer::from(values), validity).into_array();
            let compressor = BtrBlocksCompressorBuilder::empty()
                .only_cuda_compatible()
                .with_new_scheme(&DELTA)
                .with_new_scheme(&BITPACKING_V1)
                .build();
            Ok(compressor
                .compress(&source, &mut ctx)
                .vortex_expect("Delta compression on valid source must succeed"))
        }
        #[cfg(feature = "zstd")]
        GpuEncodingKind::Zstd => {
            let nullability: Nullability = u.arbitrary()?;
            let source = arbitrary_compressible_strings(u, DType::Binary(nullability), len)?;
            let mut builder = BtrBlocksCompressorBuilder::empty().only_cuda_compatible();
            builder = if u.arbitrary()? {
                builder.with_new_scheme(&binary::ZstdScheme)
            } else {
                builder.with_new_scheme(&binary::ZstdBuffersScheme)
            };
            Ok(builder
                .build()
                .compress(&source, &mut ctx)
                .vortex_expect("Zstd compression on valid source must succeed"))
        }
    }
}

fn maybe_slice(u: &mut Unstructured<'_>, array: ArrayRef) -> Result<ArrayRef> {
    if array.is_empty() || !u.arbitrary::<bool>()? {
        return Ok(array);
    }
    let len = array.len();
    let start = u.int_in_range(0..=len)?;
    let end = u.int_in_range(start..=len)?;
    Ok(array
        .slice(start..end)
        .vortex_expect("GPU fuzzer slice on valid range must succeed"))
}

fn arbitrary_gpu_len(u: &mut Unstructured<'_>) -> Result<usize> {
    if u.arbitrary::<bool>()? {
        let idx = u.int_in_range(0..=GPU_BOUNDARY_LENS.len() - 1)?;
        Ok(GPU_BOUNDARY_LENS[idx])
    } else {
        u.int_in_range(0..=GPU_FUZZ_MAX_LEN)
    }
}

fn arbitrary_gpu_validity(u: &mut Unstructured<'_>, len: usize) -> Result<Validity> {
    if !u.arbitrary::<bool>()? {
        return Ok(Validity::NonNullable);
    }
    if len == 0 {
        return Ok(Validity::AllValid);
    }
    let pattern: u64 = u.arbitrary()?;
    Ok(Validity::from_iter(
        (0..len).map(|i| (pattern >> (i % 64)) & 1 != 0),
    ))
}

fn arbitrary_compressible_strings(
    u: &mut Unstructured<'_>,
    dtype: DType,
    len: usize,
) -> Result<ArrayRef> {
    let nullable = dtype.is_nullable();
    let pattern: u64 = u.arbitrary()?;
    let prefix = match u.int_in_range(0..=2)? {
        0 => "https://vortex.dev/items/",
        1 => "prefix-payload-segment-",
        _ => "record/",
    };
    let array = VarBinViewArray::from_iter(
        (0..len).map(|i| {
            let valid = !nullable || (pattern >> (i % 64)) & 1 != 0;
            valid.then(|| format!("{prefix}{:06}", i % 256).into_bytes())
        }),
        dtype,
    )
    .into_array();
    Ok(array)
}

fn arbitrary_gpu_source_array(u: &mut Unstructured<'_>, len: usize) -> Result<ArrayRef> {
    let dtype = if u.arbitrary()? {
        arbitrary_gpu_string_dtype(u)?
    } else {
        arbitrary_gpu_primitive_dtype(u)?
    };
    if matches!(dtype, DType::Utf8(_) | DType::Binary(_)) {
        return arbitrary_compressible_strings(u, dtype, len);
    }
    Ok(ArbitraryArray::arbitrary_with_config(
        u,
        &ArbitraryArrayConfig {
            dtype: Some(dtype),
            len: len..=len,
        },
    )?
    .0)
}

/// Generate a random UTF-8 or binary DType.
fn arbitrary_gpu_string_dtype(u: &mut Unstructured<'_>) -> Result<DType> {
    let nullability: Nullability = u.arbitrary()?;
    Ok(if u.arbitrary()? {
        DType::Utf8(nullability)
    } else {
        DType::Binary(nullability)
    })
}

/// Generate a dictionary whose codes are in range at valid positions and arbitrary, including far
/// outside the dictionary, at null positions.
fn arbitrary_dict_with_garbage_null_codes(
    u: &mut Unstructured<'_>,
    len: usize,
) -> Result<ArrayRef> {
    let dtype = if u.arbitrary()? {
        arbitrary_gpu_string_dtype(u)?
    } else {
        arbitrary_gpu_primitive_dtype(u)?
    };
    let values_len = u.int_in_range(1..=20)?;
    let values = ArbitraryArray::arbitrary_with_config(
        u,
        &ArbitraryArrayConfig {
            dtype: Some(dtype),
            len: values_len..=values_len,
        },
    )?
    .0;
    let pattern: u64 = u.arbitrary()?;
    let valid: Vec<bool> = (0..len).map(|i| (pattern >> (i % 64)) & 1 != 0).collect();
    let values_len = u32::try_from(values_len).vortex_expect("values_len fits in u32");
    let validity: Validity = valid.iter().copied().collect();
    let codes = match u.int_in_range(0..=2)? {
        0 => PrimitiveArray::new(
            Buffer::from(garbage_codes::<u8>(u, &valid, values_len)?),
            validity,
        ),
        1 => PrimitiveArray::new(
            Buffer::from(garbage_codes::<u16>(u, &valid, values_len)?),
            validity,
        ),
        _ => PrimitiveArray::new(
            Buffer::from(garbage_codes::<u32>(u, &valid, values_len)?),
            validity,
        ),
    };
    let dict = DictArray::try_new(codes.into_array(), values)
        .vortex_expect("DictArray with garbage null codes must be valid");
    Ok(dict.into_array())
}

/// Codes in `0..values_len` at valid positions and any value of `T` at null positions.
fn garbage_codes<'a, T>(u: &mut Unstructured<'a>, valid: &[bool], values_len: u32) -> Result<Vec<T>>
where
    T: Arbitrary<'a> + Copy + TryFrom<u32>,
{
    let stride = u.int_in_range(1u32..=31)?;
    let garbage = u.arbitrary::<T>()?;
    valid
        .iter()
        .enumerate()
        .map(|(idx, &is_valid)| {
            if is_valid {
                let idx_u32 = u32::try_from(idx).map_err(|_| arbitrary::Error::IncorrectFormat)?;
                let code = idx_u32.wrapping_mul(stride) % values_len;
                T::try_from(code).map_err(|_| arbitrary::Error::IncorrectFormat)
            } else {
                Ok(garbage)
            }
        })
        .collect()
}

/// Generate a random primitive DType suitable for GPU operations.
fn arbitrary_gpu_primitive_dtype(u: &mut Unstructured<'_>) -> Result<DType> {
    let nullability: Nullability = u.arbitrary()?;
    let ptype = match u.int_in_range(0..=9)? {
        0 => PType::U8,
        1 => PType::U16,
        2 => PType::U32,
        3 => PType::U64,
        4 => PType::I8,
        5 => PType::I16,
        6 => PType::I32,
        7 => PType::I64,
        8 => PType::F32,
        9 => PType::F64,
        _ => unreachable!(),
    };
    Ok(DType::Primitive(ptype, nullability))
}

/// Run the GPU decompression fuzzer.
///
/// This function:
/// 1. Decompresses the array on CPU (reference)
/// 2. Decompresses the array on GPU
/// 3. Copies GPU result back to host using `CanonicalCudaExt::to_host`
/// 4. Compares the results
///
/// Returns:
/// - `Ok(true)` - test passed, keep in corpus
/// - `Ok(false)` - test skipped (e.g., no CUDA), reject from corpus
/// - `Err(_)` - a bug was found
#[cfg(feature = "cuda")]
#[allow(clippy::result_large_err)]
pub async fn run_compress_gpu(fuzz: FuzzCompressGpu) -> VortexFuzzResult<bool> {
    if !vortex_cuda::cuda_available() {
        return Err(VortexFuzzError::VortexError(
            vortex_err!("no cuda device to run the fuzzer on"),
            Backtrace::capture(),
        ));
    }

    let FuzzCompressGpu { array } = fuzz;
    let mut ctx = SESSION.create_execution_ctx();

    let original_len = array.len();

    let cpu_canonical = match array.clone().execute::<Canonical>(&mut ctx) {
        Ok(c) => c,
        Err(e) => {
            return Err(VortexFuzzError::VortexError(e, Backtrace::capture()));
        }
    };

    let mut cuda_ctx =
        CudaSession::create_execution_ctx(&SESSION).vortex_expect("cannot create session");

    let gpu_canonical = match array.clone().execute_cuda(&mut cuda_ctx).await {
        Ok(c) => c,
        Err(e) => {
            return Err(VortexFuzzError::VortexError(e, Backtrace::capture()));
        }
    };

    let gpu_host_canonical = match gpu_canonical.into_host(&mut ctx).await {
        Ok(c) => c,
        Err(e) => {
            return Err(VortexFuzzError::VortexError(e, Backtrace::capture()));
        }
    };

    let cpu_array = cpu_canonical.into_array();
    let gpu_array = gpu_host_canonical.into_array();

    if cpu_array.dtype() != gpu_array.dtype() {
        return Err(VortexFuzzError::DTypeMismatch(
            cpu_array,
            gpu_array,
            0,
            Backtrace::capture(),
        ));
    }

    if original_len != gpu_array.len() {
        return Err(VortexFuzzError::LengthMismatch(
            original_len,
            gpu_array.len(),
            array,
            gpu_array,
            0,
            Backtrace::capture(),
        ));
    }

    for i in 0..original_len {
        let cpu_scalar = cpu_array
            .execute_scalar(i, &mut ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;
        let gpu_scalar = gpu_array
            .execute_scalar(i, &mut ctx)
            .map_err(|e| VortexFuzzError::VortexError(e, Backtrace::capture()))?;

        if cpu_scalar != gpu_scalar {
            return Err(VortexFuzzError::ArrayNotEqual(
                cpu_scalar,
                gpu_scalar,
                i,
                cpu_array,
                gpu_array,
                0,
                Backtrace::capture(),
            ));
        }
    }

    Ok(true)
}

#[cfg(test)]
mod tests {
    use arbitrary::Unstructured;
    use vortex::encodings::fastlanes::BitPacked;
    use vortex::encodings::fastlanes::BitPackedArrayExt;
    use vortex::encodings::fastlanes::FoR;
    use vortex::encodings::fastlanes::FoRArrayExt;
    use vortex::encodings::fastlanes::FoRReferences;
    use vortex_array::Canonical;
    use vortex_array::VortexSessionExecute;
    use vortex_array::assert_arrays_eq;
    use vortex_error::VortexResult;
    use vortex_error::vortex_err;

    use super::*;

    fn assert_cuda_compatible_tree(array: &ArrayRef, context: &str) {
        if let Some(bitpacked) = array.as_opt::<BitPacked>() {
            assert!(
                bitpacked.bit_widths().is_global(),
                "CUDA requires global bit width for {context}:\n{}",
                array.display_tree(),
            );
        }
        if let Some(for_arr) = array.as_opt::<FoR>() {
            assert!(
                matches!(for_arr.references(), FoRReferences::Global(_)),
                "CUDA requires global reference for {context}:\n{}",
                array.display_tree(),
            );
        }
        for child in array.children() {
            assert_cuda_compatible_tree(&child, context);
        }
    }

    #[test]
    fn gpu_generator_covers_all_encodings_across_tile_boundaries() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let kinds = [
            (GpuEncodingKind::Dict, Some(&["vortex.dict"][..])),
            (
                GpuEncodingKind::DictGarbageNullCodes,
                Some(&["vortex.dict"][..]),
            ),
            (GpuEncodingKind::BtrBlocksCuda, None),
            (GpuEncodingKind::Fsst, Some(&["vortex.fsst"][..])),
            (
                GpuEncodingKind::BitPacked,
                Some(&["fastlanes.bitpacked.v2"][..]),
            ),
            (GpuEncodingKind::FoR, Some(&["fastlanes.for.v2"][..])),
            (GpuEncodingKind::ZigZag, Some(&["vortex.zigzag"][..])),
            (GpuEncodingKind::Alp, Some(&["vortex.alp"][..])),
            (GpuEncodingKind::AlpRd, Some(&["vortex.alprd"][..])),
            (GpuEncodingKind::RunEnd, Some(&["vortex.runend"][..])),
            (GpuEncodingKind::Sequence, Some(&["vortex.sequence"][..])),
            (GpuEncodingKind::Delta, Some(&["fastlanes.delta"][..])),
            #[cfg(feature = "zstd")]
            (
                GpuEncodingKind::Zstd,
                Some(&["vortex.zstd", "vortex.zstd_buffers"][..]),
            ),
        ];

        for &len in &[0usize, 1, 1023, 1024, 1025, 2048, 2049, 4096] {
            for (idx, &(kind, expected_ids)) in kinds.iter().enumerate() {
                let mut seed = [0x5Au8; 256];
                seed[0] = 0; // non-nullable so RunEnd runs are not split by alternating nulls
                seed[1] = u8::try_from(idx)?.wrapping_mul(17);
                let mut u = Unstructured::new(&seed);
                let array = generate_gpu_array_with_len(&mut u, kind, len).map_err(|err| {
                    vortex_err!("gpu generator failed for {kind:?} len={len}: {err}")
                })?;
                assert_eq!(array.len(), len, "length mismatch for {kind:?}");
                assert_cuda_compatible_tree(&array, &format!("{kind:?} len={len}"));
                if len >= 1024
                    && len.is_multiple_of(1024)
                    && let Some(expected) = expected_ids
                {
                    let id = array.encoding_id();
                    assert!(
                        expected.contains(&id.as_ref()),
                        "expected {expected:?} for {kind:?} len={len}, got {id}:\n{}",
                        array.display_tree(),
                    );
                }

                let canonical = array.clone().execute::<Canonical>(&mut ctx)?.into_array();
                if len > 1 {
                    let start = len / 3;
                    let end = (len * 2) / 3;
                    let sliced = array.slice(start..end)?;
                    let expected_slice = canonical.slice(start..end)?;
                    assert_arrays_eq!(sliced, expected_slice, &mut ctx);
                }
            }
        }
        Ok(())
    }
}
